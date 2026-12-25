"""Y32P seekable Zstandard packets for P. C. O'Brien's Y-int32.

Mirrors Y16P's exact 7 packet kinds ('native', 'words', 'Y', 'shuffle', 'Y_shuffle',
'groups', 'Y_groups') for 64-bit integer codes represented as two signed 32-bit planes.

In grouped packets ('groups', 'Y_groups'), samples are bucketed by the top 16 bits of
their signed 32-bit high word A (65,536 fine buckets grouped into 256 Zstandard residual
pages), keeping the 32-bit high plane A and 32-bit low plane B in separate frames so
threshold count/mask queries decode only the 1-2 boundary residual pages.
"""
from __future__ import annotations

import os
from pathlib import Path
import struct
import numpy as np
from .core import Yint32, code_limits, _integer, split, RADIX, HALF

KINDS = ("native", "words", "Y", "shuffle", "Y_shuffle", "groups", "Y_groups")
HEADER = struct.Struct("<4sB3xI")
MAGIC = b"Y32P"
MAX_VALUES = 100_000_000
HIST_BINS = 65536


def _codec():
    try:
        import zstandard as zstd
    except ImportError as e:
        raise ImportError("install yint32[archive] for Zstandard packets") from e
    return zstd


def encode(data, kind: str | None = None, *, level: int = 3) -> bytes:
    if kind is None:
        kind = "groups" if isinstance(data, Yint32) and data.bias == HALF else "Y_groups"
    if kind not in KINDS:
        raise ValueError(f"unknown packet kind: {kind!r}")
    is_y = kind.startswith("Y")
    bias = 0 if is_y else HALF

    if isinstance(data, Yint32) and data.bias == bias:
        a = data.a.reshape(-1)
        b = data.b.reshape(-1)
        if not is_y:
            b_store = (b.view(np.uint32) ^ np.uint32(HALF)).astype("<u4", copy=False)
        else:
            b_store = b.astype("<i4", copy=False)
    else:
        q = data.codes(exact_object=True) if isinstance(data, Yint32) else _integer(data)
        q = np.asarray(q).reshape(-1)
        a, b = split(q, bias=bias)
        if not is_y:
            b_store = (b.view(np.uint32) ^ np.uint32(HALF)).astype("<u4", copy=False)
        else:
            b_store = b.astype("<i4", copy=False)

    size = a.size
    if not 0 < size <= MAX_VALUES:
        raise ValueError("invalid packet size")
    header = HEADER.pack(MAGIC, KINDS.index(kind), size)
    codec = _codec().ZstdCompressor(level=level)

    if kind in ("native", "shuffle"):
        # Little-endian int64 layout (only for YC/int64)
        q64 = (a.view(np.uint32).astype(np.uint64) << np.uint64(32)) | b_store.astype(np.uint64)
        raw_u8 = q64.astype("<u8", copy=False).view(np.uint8)
        raw = raw_u8.tobytes() if kind == "native" else raw_u8.reshape(-1, 8).T.tobytes()
        return header + codec.compress(raw)

    if kind in ("words", "Y", "Y_shuffle"):
        if kind == "Y_shuffle":
            out = np.empty((8, size), dtype=np.uint8)
            out[:4] = b_store.view(np.uint8).reshape(-1, 4).T
            out[4:] = a.astype("<i4", copy=False).view(np.uint8).reshape(-1, 4).T
            raw = out.tobytes()
        else:
            raw = a.astype("<i4", copy=False).tobytes() + b_store.tobytes()
        return header + codec.compress(raw)

    # Grouped packets ('groups', 'Y_groups'): bucket by top 16 bits of unsigned-shifted A
    a_u = a.view(np.uint32) ^ np.uint32(HALF)  # order-preserving uint32 in [0, 2^32-1]
    top16 = (a_u >> np.uint32(16)).astype(np.int32)
    counts = np.bincount(top16, minlength=HIST_BINS).astype("<u4")
    order = np.argsort(top16, kind="stable")
    grouped_b = b_store[order]

    frames = [
        codec.compress(counts.tobytes()),
        codec.compress(a.astype("<i4", copy=False).tobytes()),
    ]
    start = 0
    for length in counts.reshape(256, 256).sum(axis=1):
        stop = start + int(length)
        frames.append(codec.compress(grouped_b[start:stop].tobytes()) if stop > start else b"")
        start = stop
    return header + np.array([len(x) for x in frames], "<u4").tobytes() + b"".join(frames)


def save(path, data, kind: str | None = None, *, level: int = 3) -> int:
    packet = encode(data, kind, level=level)
    with Path(path).open("xb") as f:
        return f.write(packet)


class Archive:
    """Seekable Y32P packet reader tracking cumulative logical bytes_read."""

    def __init__(self, source):
        self.file = None
        self.buf = None
        self.bytes_read = 0
        if isinstance(source, (bytes, bytearray, memoryview)):
            self.buf = memoryview(source)
            self.size = len(self.buf)
        else:
            self.file = open(source, "rb")
            self.size = os.fstat(self.file.fileno()).st_size
        try:
            magic, kind_idx, n = HEADER.unpack(self._read(0, HEADER.size))
            if magic != MAGIC or kind_idx >= len(KINDS) or not 0 < n <= MAX_VALUES:
                raise ValueError("invalid Y32P header")
            self.kind = KINDS[kind_idx]
            self.samples = n
            self.bias = 0 if self.kind.startswith("Y") else HALF
            self.grouped = self.kind.endswith("groups")
            self.decoder = _codec().ZstdDecompressor()
            if self.grouped:
                lens = np.frombuffer(self._read(HEADER.size, 258 * 4), "<u4")
                self.starts = np.empty(259, np.int64)
                self.starts[0] = HEADER.size + 258 * 4
                self.starts[1:] = self.starts[0] + lens.cumsum(dtype=np.int64)
                if self.starts[-1] != self.size:
                    raise ValueError("invalid frame directory")
                counts = np.frombuffer(self._frame(0, 4 * HIST_BINS), "<u4")
                self.prefix = np.empty(HIST_BINS + 1, np.int64)
                self.prefix[0] = 0
                self.prefix[1:] = counts.cumsum(dtype=np.int64)
                if self.prefix[-1] != n:
                    raise ValueError("invalid histogram")
        except BaseException:
            self.close()
            raise

    def _read(self, start: int, n: int) -> bytes | memoryview:
        if start < 0 or n < 0 or start + n > self.size:
            raise ValueError("invalid packet length")
        self.bytes_read += n
        if self.file is not None:
            self.file.seek(int(start))
            raw = self.file.read(int(n))
            if len(raw) != n:
                raise ValueError("truncated packet")
            return raw
        return self.buf[start : start + n]

    def _decode(self, raw, n: int) -> bytes:
        if _codec().frame_content_size(raw) != n:
            raise ValueError("unexpected uncompressed size")
        return self.decoder.decompress(raw, max_output_size=n, allow_extra_data=False)

    def _frame(self, i: int, n: int) -> bytes:
        pos = int(self.starts[i])
        return self._decode(self._read(pos, int(self.starts[i + 1]) - pos), n)

    def _high(self) -> np.ndarray:
        return np.frombuffer(self._frame(1, 4 * self.samples), "<i4")

    def _page(self, page: int) -> np.ndarray:
        n = int(self.prefix[256 * (page + 1)] - self.prefix[256 * page])
        dt = "<i4" if not self.bias else "<u4"
        if n == 0:
            return np.empty(0, dt)
        return np.frombuffer(self._frame(2 + page, 4 * n), dt)

    def planes(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.samples
        if self.grouped:
            a = self._high().copy()
            a_u = a.view(np.uint32) ^ np.uint32(HALF)
            top16 = (a_u >> np.uint32(16)).astype(np.int32)
            dt = np.int32 if not self.bias else np.uint32
            b_store = np.empty(n, dtype=dt)
            order = np.argsort(top16, kind="stable")
            b_store[order] = np.concatenate([self._page(p) for p in range(256)])
            b = b_store if not self.bias else (b_store ^ np.uint32(HALF)).view(np.int32)
            return a, b
        raw = self._decode(self._read(HEADER.size, self.size - HEADER.size), 8 * n)
        if self.kind in ("shuffle", "Y_shuffle"):
            raw = np.frombuffer(raw, "u1").reshape(8, n).T.tobytes()
        if self.kind in ("native", "shuffle"):
            q64 = np.frombuffer(raw, "<i8")
            return split(q64, bias=HALF)
        if self.kind == "Y_shuffle":
            b_s, a = np.frombuffer(raw, "<i4").reshape(n, 2).T
            return a.copy(), b_s.copy()
        a = np.frombuffer(raw, "<i4", count=n).copy()
        if self.bias:
            b_u = np.frombuffer(raw, "<u4", offset=4 * n)
            b = (b_u ^ np.uint32(HALF)).view(np.int32).copy()
        else:
            b = np.frombuffer(raw, "<i4", offset=4 * n).copy()
        return a, b

    def codes(self, *, exact_object: bool = False) -> np.ndarray:
        a, b = self.planes()
        return Yint32(a, b, bias=self.bias).codes(exact_object=exact_object)

    def array(self, *, scale: float = 1.0, bias: int | None = None) -> Yint32:
        a, b = self.planes()
        if bias is None or bias == self.bias:
            return Yint32(a, b, scale=scale, bias=self.bias)
        return Yint32.encode(Yint32(a, b, bias=self.bias).codes(exact_object=True), scale=scale, bias=bias)

    def _query(self, t: int, mask: bool):
        if not isinstance(t, (int, np.integer)) or int(t) < 1:
            raise ValueError("use a positive integer magnitude")
        t = int(t)
        if not self.grouped:
            c = self.codes(exact_object=True)
            hits = np.array([abs(int(v)) >= t for v in c.flat], dtype=bool)
            return hits if mask else int(hits.sum())

        h = self._high()
        a_u = h.view(np.uint32) ^ np.uint32(HALF)
        top16 = (a_u >> np.uint32(16)).astype(np.int32)
        pages: dict[int, np.ndarray] = {}

        def ge(cut: int):
            lo, hi = code_limits(self.bias)
            if cut <= lo or cut > hi:
                return np.full(self.samples, cut <= lo, bool) if mask else (self.samples if cut <= lo else 0)
            a_cut_arr, b_cut_arr = split(np.array([cut], dtype=object), bias=self.bias)
            a_cut, b_cut = int(a_cut_arr[0]), int(b_cut_arr[0])
            b_cut_store = b_cut if not self.bias else (b_cut ^ (-HALF) if b_cut < 0 else b_cut + HALF) & 0xFFFFFFFF

            if b_cut == -HALF:
                hits = h >= a_cut
                return hits if mask else int(np.count_nonzero(hits))

            tied_mask = h == a_cut
            if not np.any(tied_mask):
                hits = h > a_cut
                return hits if mask else int(np.count_nonzero(hits))

            # Only decode the single page containing top16(a_cut)!
            bucket = ((a_cut & 0xFFFFFFFF) ^ HALF) >> 16
            page = bucket >> 8
            if page not in pages:
                pages[page] = self._page(page)
            page_start = int(self.prefix[page * 256])
            bucket_start = int(self.prefix[bucket])
            bucket_end = int(self.prefix[bucket + 1])
            bucket_b = pages[page][bucket_start - page_start : bucket_end - page_start]
            # Stable argsort order inside the single bucket matches original index order!
            in_bucket_idx = np.flatnonzero(top16 == bucket)
            tied_rel = h[in_bucket_idx] == a_cut
            tied_b = bucket_b[tied_rel]

            if not mask:
                return int(np.count_nonzero(h > a_cut)) + int(np.count_nonzero(tied_b >= b_cut_store))
            hits = h > a_cut
            hits[in_bucket_idx[tied_rel]] = tied_b >= b_cut_store
            return hits

        if mask:
            return ge(t) | ~ge(1 - t)
        return ge(t) + self.samples - ge(1 - t)

    def count(self, t: int) -> int:
        return self._query(t, False)

    def mask(self, t: int) -> np.ndarray:
        return self._query(t, True)

    def bitmap(self, t: int) -> bytes:
        return np.packbits(self.mask(t), bitorder="little").tobytes()

    def close(self):
        if self.file is not None:
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def load(path, *, scale: float = 1.0, bias: int | None = None) -> Yint32:
    with Archive(path) as reader:
        return reader.array(scale=scale, bias=bias)
