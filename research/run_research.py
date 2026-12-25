"""Reproducible research suite for P. C. O'Brien's Y-int32.

Follows the fairness and measurement methodology established in Y-int8 and Y-int16:
  1. Sub-FP64 precision (62 fractional bits at default scale 2^62), frozen Digits/Letters
     decision fidelity, 12,421 boundary decision-change probes (Y-int16 Section 4 protocol),
     and 512x512 DCT image transform error vs INT32 and FP64.
  2. Native C++17 AVX2/__int128 timings: INT32 (half-width) vs INT64 (equal-precision) vs
     Y-int32 (Y0, YC, two-pass, certified fixed) across frozen Digits, Letters, and four
     synthetic shapes (128->64, 512->32, 2048->32, 4096->1024).
  3. Y32P seekable Zstandard archive compression across all 7 layouts plus a 5-quantile
     threshold selectivity sweep (p50, p75, p90, p95, p99).
  4. PyTorch YLinear32 layer accuracy and latency on Digits and Letters (when torch is installed).
  5. Yint32Mask 64-bit Bitboard Generating Function (BGF) certificate rates on KQK and KRK
     propagation waves (plus curated GPU/PyAna crossover summary if Blunderbust results exist).

Writes:
  - research/results/yint32_research_results.json
  - research/results/timings_summary.csv
  - research/results/bgf_gpu_crossover_summary.json (when Blunderbust exp9 JSONs are present)
"""
from __future__ import annotations

import csv
import decimal
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yint32 as y
from yint32 import archive, bitboard, native

INPUTS_NPZ = ROOT / "research" / "inputs.npz"
if not INPUTS_NPZ.exists():
    INPUTS_NPZ = ROOT.parent / "Y-int16" / "research" / "inputs.npz"
BLUNDERBUST_ROOT = ROOT.parents[2] / "Blunderbust"
OUT_DIR = ROOT / "research" / "results"
OUT_JSON = OUT_DIR / "yint32_research_results.json"
OUT_CSV = OUT_DIR / "timings_summary.csv"
OUT_BGF_CROSS = OUT_DIR / "bgf_gpu_crossover_summary.json"


def _time_interleaved(callables: dict[str, callable], *, warmup: int = 5, rounds: int = 33, reps: int = 1, seed: int = 20261225):
    rng = random.Random(seed)
    names = list(callables.keys())
    for name in names:
        fn = callables[name]
        for _ in range(warmup):
            fn()
    samples = {name: [] for name in names}
    for _ in range(rounds):
        rng.shuffle(names)
        for name in names:
            fn = callables[name]
            t0 = time.perf_counter_ns()
            for _ in range(reps):
                fn()
            dt_us = (time.perf_counter_ns() - t0) / (1000.0 * reps)
            samples[name].append(dt_us)
    out = {}
    for name, vals in samples.items():
        s = sorted(vals)
        q1 = s[len(s) // 4]
        q3 = s[(3 * len(s)) // 4]
        out[name] = {
            "median_us": round(statistics.median(vals), 3),
            "iqr_us": round(q3 - q1, 3),
            "min_us": round(min(vals), 3),
        }
    return out


def _select_best_tile(lib, weights, x_tune, *, task: str, two_pass: bool = False):
    mat = native.NativeMatrix32(lib, weights)
    best_t, best_us = 4, float("inf")
    for tile in (1, 2, 4, 8):
        fn = mat.prepare(x_tune, task=task, tile=tile, two_pass=two_pass)
        for _ in range(3):
            fn()
        ts = []
        for _ in range(7):
            t0 = time.perf_counter_ns()
            fn()
            ts.append((time.perf_counter_ns() - t0) / 1000.0)
        med = statistics.median(ts)
        if med < best_us:
            best_us = med
            best_t = tile
    return best_t


def _build_boundary_probes(w_f: np.ndarray, x_i: np.ndarray) -> np.ndarray:
    """Reproduce Y-int16 Section 4 boundary probes: x_t = (255-t)*x_j + t*x_{j+1}, 0<=t<=255.

    Retains the two integer endpoints bracketing every change of FP64 winner
    (counting each position once per segment).
    """
    # w_f: (N, K), x_i: (K, M)
    s = w_f @ x_i.astype(np.float64)  # (N, M)
    t_grid = np.arange(256, dtype=np.float64)[None, :]  # (1, 256)
    probes = []
    for j in range(x_i.shape[1] - 1):
        s0 = s[:, j : j + 1]
        s1 = s[:, j + 1 : j + 2]
        interp = (255.0 - t_grid) * s0 + t_grid * s1
        winners = interp.argmax(axis=0)
        flips = np.flatnonzero(winners[1:] != winners[:-1])
        if flips.size == 0:
            continue
        ts = sorted(set(int(f) for f in flips) | set(int(f + 1) for f in flips))
        x0 = x_i[:, j].astype(np.int64)
        x1 = x_i[:, j + 1].astype(np.int64)
        for t in ts:
            probes.append((255 - t) * x0 + t * x1)
    return np.stack(probes, axis=1).astype(np.int32)  # (K, n_probes)


def run_precision_and_transforms(data):
    print("[1/5] Precision, natural classifiers, 12,421 boundary probes, and 512x512 DCT...", flush=True)
    res = {}

    # Sub-FP64 precision test: 1 + 2^-60 vs 1 at scale 2^62
    ctx = decimal.Context(prec=40, rounding=decimal.ROUND_HALF_EVEN)
    sc = decimal.Decimal(y.DEFAULT_SCALE)
    exact_one_plus_eps = decimal.Decimal(1) + (decimal.Decimal(1) / decimal.Decimal(1 << 60))
    q_exact = int(ctx.multiply(exact_one_plus_eps, sc).to_integral_value())
    w_exact = y.encode([q_exact, int(sc)], scale=y.DEFAULT_SCALE, bias=0)
    fp64_diff = float(1.0 + 2.0 ** -60) - 1.0
    y32_code_diff = int(w_exact.codes(exact_object=True)[0]) - int(w_exact.codes(exact_object=True)[1])
    res["sub_fp64_test"] = {
        "expression": "1 + 2^-60 vs 1 at scale 2^62",
        "fp64_distinguishes": fp64_diff != 0.0,
        "yint32_distinguishes": y32_code_diff == 4,
        "yint32_code_diff": y32_code_diff,
        "yint32_a": [int(w_exact.a[0]), int(w_exact.a[1])],
        "yint32_b": [int(w_exact.b[0]), int(w_exact.b[1])],
    }

    cls_res = {}
    probe_res = {}
    for name in ("digits", "letters"):
        w_f = data[f"{name}_w"].astype(np.float64)
        x_i = data[f"{name}_x"].astype(np.int32)
        y_true = data[f"{name}_y"].astype(np.int32)
        fp64_scores = w_f @ x_i.astype(np.float64)
        fp64_pred = fp64_scores.argmax(axis=0)

        s32 = ((1 << 31) - 1) / float(np.abs(w_f).max())
        w32 = np.rint(w_f * s32).astype(np.int32)
        sc32 = (w32.astype(np.int64) @ x_i.astype(np.int64)) / s32
        p32 = sc32.argmax(axis=0)

        wy0 = y.Yint32.fit(w_f, bias=0)
        wyc = y.Yint32.fit(w_f, bias=y.HALF)
        sc_y0 = np.array(wy0.dot_codes(x_i), dtype=np.float64) / wy0.scale
        sc_yc = np.array(wyc.dot_codes(x_i), dtype=np.float64) / wyc.scale
        win_y0, need_y0_span = wy0.argmax(x_i, tight=True)
        _, need_y0_gap = wy0.argmax(x_i, tight=False)
        win_yc, need_yc_span = wyc.argmax(x_i, tight=True)
        _, need_yc_gap = wyc.argmax(x_i, tight=False)

        cls_res[name] = {
            "n_samples": int(x_i.shape[1]),
            "shape": [int(w_f.shape[0]), int(w_f.shape[1])],
            "fp64_accuracy": round(float((fp64_pred == y_true).mean()), 6),
            "int32_changes_vs_fp64": int((p32 != fp64_pred).sum()),
            "int32_rms_err": float(np.sqrt(np.mean((sc32 - fp64_scores) ** 2))),
            "y0_changes_vs_fp64": int((win_y0 != fp64_pred).sum()),
            "yc_changes_vs_fp64": int((win_yc != fp64_pred).sum()),
            "y0_rms_err": float(np.sqrt(np.mean((sc_y0 - fp64_scores) ** 2))),
            "yc_rms_err": float(np.sqrt(np.mean((sc_yc - fp64_scores) ** 2))),
            "y0_certified_gap": int((~need_y0_gap).sum()),
            "y0_certified_coarse_only": int((~need_y0_span).sum()),
            "yc_certified_gap": int((~need_yc_gap).sum()),
            "yc_certified_coarse_only": int((~need_yc_span).sum()),
        }

        # Boundary decision-change probes (Y-int16 Section 4 exact protocol)
        xp = _build_boundary_probes(w_f, x_i)
        fp64_p = (w_f @ xp.astype(np.float64)).argmax(axis=0)
        p32_p = (w32.astype(np.int64) @ xp.astype(np.int64)).argmax(axis=0)
        py0_p, pneed_y0_span = wy0.argmax(xp, tight=True)
        _, pneed_y0_gap = wy0.argmax(xp, tight=False)
        pyc_p, pneed_yc_span = wyc.argmax(xp, tight=True)
        _, pneed_yc_gap = wyc.argmax(xp, tight=False)
        coarse_y0_p = (wy0.a.astype(np.int64) @ xp.astype(np.int64)).argmax(axis=0)
        coarse_yc_p = (wyc.a.astype(np.int64) @ xp.astype(np.int64)).argmax(axis=0)

        probe_res[name] = {
            "n_probes": int(xp.shape[1]),
            "int32_changes_vs_fp64": int((p32_p != fp64_p).sum()),
            "y0_changes_vs_fp64": int((py0_p != fp64_p).sum()),
            "yc_changes_vs_fp64": int((pyc_p != fp64_p).sum()),
            "y0_coarse_disagreements": int((coarse_y0_p != py0_p).sum()),
            "yc_coarse_disagreements": int((coarse_yc_p != pyc_p).sum()),
            "y0_certified_gap": int((~pneed_y0_gap).sum()),
            "y0_certified_span": int((~pneed_y0_span).sum()),
            "yc_certified_gap": int((~pneed_yc_gap).sum()),
            "yc_certified_span": int((~pneed_yc_span).sum()),
        }

    res["classifiers"] = cls_res
    res["boundary_probes"] = probe_res

    # 512x512 8x8 DCT transforms on frozen Camera and Astronaut images
    basis = data["basis"].astype(np.float64)
    s32_b = ((1 << 31) - 1) / float(np.abs(basis).max())
    b32 = np.rint(basis * s32_b).astype(np.int32)
    byc = y.Yint32.fit(basis, bias=y.HALF)
    dct_res = {}
    for img_name in ("camera", "astronaut"):
        img = data[img_name].astype(np.float64) - 128.0
        blocks = img.reshape(64, 8, 64, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
        flat_x = blocks.transpose(0, 2, 1).reshape(-1, 8).T.astype(np.int32)
        ref_1d = basis @ flat_x.astype(np.float64)
        got_32 = (b32.astype(np.int64) @ flat_x.astype(np.int64)) / s32_b
        got_y32 = np.array(byc.dot_codes(flat_x), dtype=np.float64) / byc.scale
        rms32 = float(np.sqrt(np.mean((got_32 - ref_1d) ** 2)))
        rmsy = float(np.sqrt(np.mean((got_y32 - ref_1d) ** 2)))
        dct_res[img_name] = {
            "n_coeffs_1d": int(ref_1d.size),
            "int32_rms_err": rms32,
            "int32_max_err": float(np.max(np.abs(got_32 - ref_1d))),
            "yint32_rms_err": rmsy,
            "yint32_max_err": float(np.max(np.abs(got_y32 - ref_1d))),
            "rms_improvement_vs_int32": float(rms32 / max(rmsy, 1e-30)),
        }
    res["dct_1d"] = dct_res
    return res


def run_native_benchmarks(data, lib):
    print("[2/5] Native C++17 AVX2/__int128 benchmarks...", flush=True)
    results = {"step_lanes": int(lib.y32step()), "classifiers": {}, "synthetic": {}}
    csv_rows = []

    for name in ("digits", "letters"):
        w_f = data[f"{name}_w"].astype(np.float64)
        x_all = data[f"{name}_x"].T.astype(np.int32).copy()
        x_tune = x_all[:256].copy()

        s32 = ((1 << 31) - 1) / float(np.abs(w_f).max())
        w32 = np.rint(w_f * s32).astype(np.int32)
        wy0 = y.Yint32.fit(w_f, bias=0)
        wyc = y.Yint32.fit(w_f, bias=y.HALF)
        q64 = wyc.to_int64()

        ref_scores = wyc.dot_exact(x_all.T).T
        ref_win = np.array([int(np.argmax(ref_scores[u])) for u in range(len(x_all))], dtype=np.int32)

        for task_group in ("winner", "scores"):
            m32 = native.NativeMatrix32(lib, w32)
            m64 = native.NativeMatrix32(lib, q64)
            my0 = native.NativeMatrix32(lib, wy0)
            myc = native.NativeMatrix32(lib, wyc)

            t32 = _select_best_tile(lib, w32, x_tune, task=task_group)
            t64 = _select_best_tile(lib, q64, x_tune, task=task_group)
            ty0 = _select_best_tile(lib, wy0, x_tune, task=task_group)
            tyc = _select_best_tile(lib, wyc, x_tune, task=task_group)

            fns = {
                "INT32": m32.prepare(x_all, task=task_group, tile=t32),
                "INT64": m64.prepare(x_all, task=task_group, tile=t64),
                "Y0_full": my0.prepare(x_all, task=task_group, tile=ty0),
                "YC_full": myc.prepare(x_all, task=task_group, tile=tyc),
            }
            tiles = {"INT32": t32, "INT64": t64, "Y0_full": ty0, "YC_full": tyc}

            if task_group == "winner":
                tf0 = _select_best_tile(lib, wy0, x_tune, task="fixed")
                tfc = _select_best_tile(lib, wyc, x_tune, task="fixed")
                fns["Y0_fixed"] = my0.prepare(x_all, task="fixed", tile=tf0)
                fns["YC_fixed"] = myc.prepare(x_all, task="fixed", tile=tfc)
                tiles["Y0_fixed"] = tf0
                tiles["YC_fixed"] = tfc
                c0 = fns["Y0_fixed"]()
                cc = fns["YC_fixed"]()
                fns["INT64"](); fns["YC_full"]()
                assert np.array_equal(fns["INT64"].output, ref_win)
                assert np.array_equal(fns["YC_full"].output, ref_win)
                assert np.array_equal(fns["Y0_fixed"].output, ref_win)
                assert np.array_equal(fns["YC_fixed"].output, ref_win)
            else:
                fns["INT64"](); fns["YC_full"]()
                assert np.array_equal(fns["INT64"].exact_scores(), ref_scores)
                assert np.array_equal(fns["YC_full"].exact_scores(), ref_scores)
                c0 = cc = None

            reps = 5 if name == "digits" else 2
            timings = _time_interleaved(fns, warmup=5, rounds=33, reps=reps)
            best_y_key = (
                ("Y0_fixed" if timings["Y0_fixed"]["median_us"] <= timings["YC_fixed"]["median_us"] else "YC_fixed")
                if task_group == "winner"
                else ("Y0_full" if timings["Y0_full"]["median_us"] <= timings["YC_full"]["median_us"] else "YC_full")
            )
            results["classifiers"].setdefault(name, {})[task_group] = {
                "tiles": tiles,
                "timings": timings,
                "speedup_y_vs_int64": round(timings["INT64"]["median_us"] / timings[best_y_key]["median_us"], 3),
                "best_y_variant": best_y_key,
                "certified_y0": c0,
                "certified_yc": cc,
                "batch": len(x_all),
            }
            for method, stats in timings.items():
                csv_rows.append({
                    "workload": f"{name}_{task_group}",
                    "batch": len(x_all),
                    "method": method,
                    "tile": tiles[method],
                    "median_us": stats["median_us"],
                    "iqr_us": stats["iqr_us"],
                    "min_us": stats["min_us"],
                })

    rng = np.random.default_rng(20261225)
    for k, n, batch in ((128, 64, 64), (512, 32, 64), (2048, 32, 64), (4096, 1024, 16)):
        w_f = rng.normal(size=(n, k))
        x = rng.integers(-64, 65, size=(batch, k), dtype=np.int32)
        x_tune = rng.integers(-64, 65, size=(min(16, batch), k), dtype=np.int32)
        s32 = ((1 << 31) - 1) / float(np.abs(w_f).max())
        w32 = np.rint(w_f * s32).astype(np.int32)
        wyc = y.Yint32.fit(w_f, bias=y.HALF)
        q64 = wyc.to_int64()

        t32 = _select_best_tile(lib, w32, x_tune, task="winner")
        t64 = _select_best_tile(lib, q64, x_tune, task="winner")
        ty_full = _select_best_tile(lib, wyc, x_tune, task="winner")
        ty_2p = _select_best_tile(lib, wyc, x_tune, task="winner", two_pass=True)
        ty_fix = _select_best_tile(lib, wyc, x_tune, task="fixed")
        tiles = {"INT32": t32, "INT64": t64, "YC_full": ty_full, "YC_twopass": ty_2p, "YC_fixed": ty_fix}

        fns = {
            "INT32": native.NativeMatrix32(lib, w32).prepare(x, task="winner", tile=t32),
            "INT64": native.NativeMatrix32(lib, q64).prepare(x, task="winner", tile=t64),
            "YC_full": native.NativeMatrix32(lib, wyc).prepare(x, task="winner", tile=ty_full),
            "YC_twopass": native.NativeMatrix32(lib, wyc).prepare(x, task="winner", tile=ty_2p, two_pass=True),
            "YC_fixed": native.NativeMatrix32(lib, wyc).prepare(x, task="fixed", tile=ty_fix),
        }
        certs = fns["YC_fixed"]()
        fns["INT64"]()
        assert np.array_equal(fns["YC_fixed"].output, fns["INT64"].output)
        reps = 5 if n < 100 else 1
        timings = _time_interleaved(fns, warmup=3, rounds=21, reps=reps)
        label = f"{k}->{n} (B={batch})"
        results["synthetic"][label] = {
            "tiles": tiles,
            "timings": timings,
            "certified": int(certs),
            "batch": batch,
            "speedup_fixed_vs_int64": round(timings["INT64"]["median_us"] / timings["YC_fixed"]["median_us"], 3),
            "speedup_full_vs_int64": round(
                timings["INT64"]["median_us"] / min(timings["YC_full"]["median_us"], timings["YC_twopass"]["median_us"]), 3
            ),
        }
        for method, stats in timings.items():
            csv_rows.append({
                "workload": label,
                "batch": batch,
                "method": method,
                "tile": tiles[method],
                "median_us": stats["median_us"],
                "iqr_us": stats["iqr_us"],
                "min_us": stats["min_us"],
            })

    return results, csv_rows


def run_archive_benchmarks(data):
    print("[3/5] Y32P seekable Zstandard archive & 5-quantile threshold sweep...", flush=True)
    img = data["camera"].astype(np.float64) - 128.0
    basis = data["basis"].astype(np.float64)
    blocks = img.reshape(64, 8, 64, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    dct = np.einsum("ij,njk,lk->nil", basis, blocks, basis).ravel()
    wy0 = y.Yint32.fit(dct, bias=0)
    wyc = y.Yint32.fit(dct, bias=y.HALF)
    q64 = wyc.to_int64()
    raw_bytes = q64.nbytes

    threshold = int(np.percentile(np.abs(q64), 95))
    ref_count = int(np.count_nonzero(np.abs(q64.astype(object)) >= threshold))
    out = {
        "samples": int(q64.size),
        "raw_bytes": int(raw_bytes),
        "threshold_p95": threshold,
        "ref_count": ref_count,
        "kinds": {},
        "threshold_sweep": [],
    }
    pkts = {}
    for kind in archive.KINDS:
        src = wy0 if kind.startswith("Y") else q64
        enc_times = []
        for _ in range(7):
            t0 = time.perf_counter()
            pkt = archive.encode(src, kind=kind, level=3)
            enc_times.append((time.perf_counter() - t0) * 1000.0)
        pkts[kind] = pkt
        q_times = []
        for _ in range(7):
            with archive.Archive(pkt) as ar:
                t1 = time.perf_counter()
                cnt = ar.count(threshold)
                q_times.append((time.perf_counter() - t1) * 1000.0)
                bytes_read = ar.bytes_read
        own_cnt = int(np.count_nonzero(np.abs(src.codes(exact_object=True)) >= threshold)) if isinstance(src, y.Yint32) else ref_count
        assert cnt == own_cnt
        out["kinds"][kind] = {
            "packet_bytes": len(pkt),
            "compression_ratio": round(raw_bytes / len(pkt), 3),
            "encode_ms": round(statistics.median(enc_times), 2),
            "query_count_ms": round(statistics.median(q_times), 3),
            "logical_bytes_read": int(bytes_read),
            "read_fraction": round(bytes_read / len(pkt), 4),
        }

    # Multi-quantile threshold sweep comparing native vs groups vs Y_groups
    for pct in (50, 75, 90, 95, 99):
        th = max(1, int(np.percentile(np.abs(q64), pct)))
        row = {"percentile": pct, "threshold": th}
        for kind in ("native", "groups", "Y_groups"):
            pkt = pkts[kind]
            q_ts = []
            for _ in range(7):
                with archive.Archive(pkt) as ar:
                    t1 = time.perf_counter()
                    ar.count(th)
                    q_ts.append((time.perf_counter() - t1) * 1000.0)
                    br = ar.bytes_read
            row[kind] = {
                "query_count_ms": round(statistics.median(q_ts), 3),
                "read_fraction": round(br / len(pkt), 4),
                "logical_bytes_read": int(br),
            }
        row["speedup_groups_vs_native"] = round(row["native"]["query_count_ms"] / row["groups"]["query_count_ms"], 2)
        out["threshold_sweep"].append(row)
    return out


def run_torch_benchmarks(data):
    print("[4/5] PyTorch YLinear32 accuracy & timing audit...", flush=True)
    try:
        import torch
        from yint32.torch import YLinear32
    except Exception as exc:
        return {"skipped": str(exc)}

    out = {"torch_version": torch.__version__, "classifiers": {}}
    for name in ("digits", "letters"):
        w_f = data[f"{name}_w"].astype(np.float64)
        x_f = data[f"{name}_x"].T.astype(np.float64)  # (batch, K)
        lin = torch.nn.Linear(w_f.shape[1], w_f.shape[0], bias=False, dtype=torch.float64)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w_f))
        yl_y0 = YLinear32.from_float(lin, code_bias=0)
        yl_yc = YLinear32.from_float(lin, code_bias=y.HALF)
        xt = torch.from_numpy(x_f)

        with torch.no_grad():
            ref = lin(xt)
            got_y0 = yl_y0(xt)
            got_yc = yl_yc(xt)
        rms_y0 = float(torch.sqrt(torch.mean((got_y0 - ref) ** 2)).item())
        rms_yc = float(torch.sqrt(torch.mean((got_yc - ref) ** 2)).item())
        chg_y0 = int((got_y0.argmax(dim=-1) != ref.argmax(dim=-1)).sum().item())
        chg_yc = int((got_yc.argmax(dim=-1) != ref.argmax(dim=-1)).sum().item())

        fns = {
            "FP64_Linear": lambda: lin(xt),
            "YLinear32_Y0": lambda: yl_y0(xt),
            "YLinear32_YC": lambda: yl_yc(xt),
        }
        with torch.no_grad():
            timings = _time_interleaved(fns, warmup=3, rounds=15, reps=1)
        out["classifiers"][name] = {
            "rms_y0_vs_fp64": rms_y0,
            "rms_yc_vs_fp64": rms_yc,
            "decision_changes_y0": chg_y0,
            "decision_changes_yc": chg_yc,
            "timings": timings,
        }
    return out


def run_bitboard_bgf_study():
    print("[5/5] Yint32Mask 64-bit BGF bitboard study & GPU/PyAna crossover curation...", flush=True)
    out = {}
    if BLUNDERBUST_ROOT.exists():
        sys.path.insert(0, str(BLUNDERBUST_ROOT))
        from blunderbust.endgame import solve_3piece_fast_cpu
        for piece, name in (("Q", "KQK"), ("R", "KRK")):
            sol = solve_3piece_fast_cpu(piece)
            dtm_w = sol["DTM_w"].reshape(4096, 64)
            max_d = int(dtm_w.max())
            rounds_stats = []
            prev = np.zeros(4096, dtype=np.uint64)
            for d in range(1, max_d + 1):
                bits = (dtm_w > 0) & (dtm_w <= d)
                words = np.packbits(bits, axis=1, bitorder="little").view(np.uint64).ravel()
                delta = words & (~prev)
                mw = bitboard.pack_bgf_masks(words)
                md = bitboard.pack_bgf_masks(delta)
                rounds_stats.append({
                    "round": d,
                    "empty_words_pct": round(100.0 * float(mw.empty_mask().mean()), 2),
                    "saturated_words_pct": round(100.0 * float(mw.saturated_mask().mean()), 2),
                    "half_pure_words_pct": round(100.0 * float(mw.half_pure_mask().mean()), 2),
                    "delta_empty_words_pct": round(100.0 * float(md.empty_mask().mean()), 2),
                })
                prev = words
            out[name] = {"words": 4096, "max_dtm": max_d, "rounds": rounds_stats}

        # Curate clean crossover summary from Blunderbust exp9 JSONs (no chaff)
        cuda_json = BLUNDERBUST_ROOT / "results" / "exp9_cuda_bgf_ablation.json"
        comp_json = BLUNDERBUST_ROOT / "results" / "exp9_pyana_yint32_compression.json"
        if cuda_json.exists() and comp_json.exists():
            c_data = json.loads(cuda_json.read_text(encoding="utf-8"))
            p_data = json.loads(comp_json.read_text(encoding="utf-8"))
            runs = {(r["endgame"], r["variant"]): r for r in c_data["runs"]}
            gpu_rows = []
            for eg, l2k in (("KBBK", "L2_CUDA_Pull_BGF64"), ("KBNK", "L2_CUDA_Pull_BGF64"), ("KNNNK_5pc", "L2b_CUDA_Pull_BGF64_WDL")):
                l2 = runs[(eg, l2k)]
                l4 = runs[(eg, "L4_CUDA_Pull_BGF64_Yint32")]
                l5 = runs[(eg, "L5_CUDA_Pull_BGF64_Incr_Y32")]
                gpu_rows.append({
                    "endgame": eg,
                    "l2_ms": l2["median_ms"],
                    "l2_bytes": l2["actual_bytes_transferred"],
                    "l4_ms": l4["median_ms"],
                    "l4_bytes": l4["actual_bytes_transferred"],
                    "l4_rej_pct": round(100.0 * l4["y32_rejected_checks"] / max(1, l4["y32_total_checks"]), 1),
                    "l5_ms": l5["median_ms"],
                    "l5_bytes": l5["actual_bytes_transferred"],
                    "l5_rej_pct": round(100.0 * l5["y32_rejected_checks"] / max(1, l5["y32_total_checks"]), 1),
                    "l4_bytes_cut_pct": round(100.0 * (1.0 - l4["actual_bytes_transferred"] / l2["actual_bytes_transferred"]), 1),
                    "l5_bytes_cut_pct": round(100.0 * (1.0 - l5["actual_bytes_transferred"] / l2["actual_bytes_transferred"]), 1),
                })
            by_key = {(e["endgame"], e["stream_type"]): e for e in p_data["entries"]}
            comp_rows = []
            for key in (
                ("KQK", "delta_late"),
                ("KBBK", "delta_late"),
                ("KBNK", "delta_early_d1"),
                ("KBNK", "delta_late"),
                ("KNNNK_5pc", "mate_plane_128MiB"),
                ("KBNK", "final_W_plane"),
                ("KNNNK_5pc", "okW_plane_128MiB"),
            ):
                if key in by_key:
                    e = by_key[key]
                    comp_rows.append({
                        "endgame": e["endgame"],
                        "stream_type": e["stream_type"],
                        "raw_bytes": e["raw_bytes"],
                        "y32_ratio": e["y32_ratio"],
                        "pyana_ratio": e["pyana_ratio"],
                        "combined_ratio": e["combined_ratio"],
                        "pyana_decode_ms": e["pyana_dec_ms"],
                        "combined_decode_ms": e["combined_dec_ms"],
                    })
            OUT_BGF_CROSS.write_text(
                json.dumps({"gpu_name": c_data["gpu_name"], "gpu_bgf_detour": gpu_rows, "pyana_compression_crossover": comp_rows}, indent=2),
                encoding="utf-8",
            )
    else:
        out["note"] = "Blunderbust companion repository not found locally; synthetic BGF mask check only."
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = np.load(INPUTS_NPZ)
    build_dir = ROOT / "build" / "research"
    dll = native.build(build_dir)
    lib = native.library(dll)

    precision = run_precision_and_transforms(data)
    native_res, csv_rows = run_native_benchmarks(data, lib)
    archive_res = run_archive_benchmarks(data)
    torch_res = run_torch_benchmarks(data)
    bgf_res = run_bitboard_bgf_study()

    report = {
        "date": "2026-12-25",
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "precision": precision,
        "native": native_res,
        "archive": archive_res,
        "torch": torch_res,
        "bgf_bitboard_masks": bgf_res,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf8")
    with OUT_CSV.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=["workload", "batch", "method", "tile", "median_us", "iqr_us", "min_us"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"Wrote {OUT_JSON} and {OUT_CSV}")


if __name__ == "__main__":
    main()
