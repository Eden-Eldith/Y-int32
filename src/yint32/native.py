"""Optional compact SIMD + __int128 native execution for P. C. O'Brien's Y-int32."""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import platform
import subprocess
import numpy as np
from .core import Yint32, RADIX


def build(directory) -> Path:
    """Compile the Y-int32 C++17 SIMD kernel for this machine."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    dll = directory / ("yint32.dll" if os.name == "nt" else "yint32.so")
    flags = ["-O3", "-std=c++17", "-shared", "-fno-exceptions", "-fno-rtti"]
    flags += ["-mcpu=native"] if platform.machine().lower() in ("aarch64", "arm64") else ["-march=native"]
    flags += ["-static-libgcc", "-static-libstdc++"] if os.name == "nt" else ["-fPIC"]
    subprocess.run(
        [os.environ.get("CXX", "g++"), *flags, str(Path(__file__).with_name("simd.cpp")), "-o", str(dll)],
        cwd=directory,
        check=True,
    )
    return dll


def library(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    i, i64, p = ct.c_int, ct.c_int64, ct.c_void_p
    lib.y32step.argtypes = []
    lib.y32step.restype = i
    lib.y32.argtypes = [i, i, i, i, i, p, p, p, p, i64, i64, p, p, p, p, p, p]
    lib.y32.restype = i
    return lib


def _pad(t: np.ndarray, k: int) -> np.ndarray:
    t = np.ascontiguousarray(t)
    if t.shape[1] == k:
        return t.copy()
    return np.pad(t, ((0, 0), (0, k - t.shape[1])))


class NativeMatrix32:
    """Static compact INT32, INT64, or Y-int32 weights for native AVX2/__int128 execution."""

    def __init__(self, lib, weights):
        self.lib = lib
        self.step = int(lib.y32step())
        self.n, self.k = weights.shape
        self.stride = ((self.k + self.step - 1) // self.step) * self.step
        self.a = self.b = self.q = self.span = None
        self.bias = 0
        if isinstance(weights, Yint32):
            self.a = _pad(weights.a, self.stride)
            self.b = _pad(weights.b, self.stride)
            self.bias = int(weights.bias)
            self.span = self.b.max(0).astype(np.int64) - self.b.min(0).astype(np.int64)
            self.mode = 2
        elif isinstance(weights, np.ndarray) and weights.dtype == np.int32:
            self.a = _pad(weights, self.stride)
            self.mode = 0
        elif isinstance(weights, np.ndarray) and weights.dtype == np.int64:
            self.q = _pad(weights, self.stride)
            self.mode = 1
        else:
            raise TypeError("expected Yint32, int32, or int64 weights")

    def prepare(self, inputs, *, task: str = "scores", tile: int = 4, two_pass: bool = False, input_peak=None):
        """Bind a private padded copy of int32 inputs (batch, K) outside kernel time."""
        if task not in ("scores", "winner", "fixed") or tile not in (1, 2, 4, 8):
            raise ValueError("invalid task or tile")
        if task == "fixed" and (self.mode != 2 or self.n < 2):
            raise ValueError("fixed certified winner requires Yint32 with >= 2 rows")
        if two_pass and self.mode != 2:
            raise ValueError("two_pass applies only to Yint32")

        x = np.asarray(inputs)
        if x.dtype != np.int32 or x.ndim != 2 or x.shape[1] != self.k or not len(x):
            raise ValueError("expected (batch, K) int32 inputs")
        z = _pad(x, self.stride)
        obs_peak = max(abs(int(z.min())), abs(int(z.max())))
        peak = int(input_peak) if input_peak is not None else obs_peak
        if peak < obs_peak:
            raise ValueError("input_peak must bound the batch")

        # Ensure per-plane int64 partial sums cannot overflow: K * peak * 2^31 < 2^63
        if self.mode in (0, 2) and self.stride * obs_peak * (1 << 31) >= (1 << 63) - 1:
            raise OverflowError("per-plane int64 partial sum bound exceeded")

        mode = 3 if task == "fixed" else (4 if two_pass else self.mode)
        gap_limit = 0
        if task == "fixed":
            gap_limit = (peak * int(self.span.sum(dtype=np.int64))) // RADIX

        out_lo = np.empty((len(z), self.n), dtype=np.uint64) if task == "scores" else None
        out_hi = np.empty((len(z), self.n), dtype=np.int64) if task == "scores" else None
        leaders = np.empty(len(z), dtype=np.int32) if task != "scores" else None
        scratch_a = np.empty(self.n, dtype=np.int64)
        scratch_b = np.empty(self.n, dtype=np.int64)
        scratch_128 = np.empty(2 * self.n, dtype=np.uint64)  # 16 bytes per I128

        def ptr(t):
            return None if t is None else ct.c_void_p(t.ctypes.data)

        args = (
            mode, tile, len(z), self.n, self.stride,
            ptr(z), ptr(self.a), ptr(self.b), ptr(self.q),
            self.bias, gap_limit,
            ptr(out_lo), ptr(out_hi), ptr(leaders),
            ptr(scratch_a), ptr(scratch_b), ptr(scratch_128),
        )

        def call():
            owners = (self, z, out_lo, out_hi, leaders, scratch_a, scratch_b, scratch_128)
            status = owners[0].lib.y32(*args)
            if status < 0:
                raise ValueError("invalid y32 kernel configuration")
            return status

        if task == "scores":
            call.output_lo = out_lo
            call.output_hi = out_hi
            call.exact_scores = lambda: (out_hi.astype(object) * (1 << 64) + out_lo.astype(object))
        else:
            call.output = leaders
        call.gap_limit = gap_limit
        return call

    def run(self, inputs, *, task: str = "scores", tile: int = 4, two_pass: bool = False, input_peak=None):
        fn = self.prepare(inputs, task=task, tile=tile, two_pass=two_pass, input_peak=input_peak)
        fn()
        return fn.exact_scores() if task == "scores" else fn.output
