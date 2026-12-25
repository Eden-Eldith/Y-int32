"""Generate all 3 publication-grade vector PDF figures for the Y-int32 paper from saved JSON results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "research" / "results"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

C_INK = "#173B58"
C_PINE = "#00695B"
C_RUST = "#9E4528"
C_GOLD = "#C28400"
C_SLATE = "#5C6B73"
C_PLUM = "#6A3D9A"


def load_json(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def make_fig1_native_avx2():
    """Fig 1: Native AVX2/__int128 speedups & absolute timings across classifiers and synthetic shapes."""
    d = load_json("yint32_research_results.json")
    nat = d["native"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    labels = ["Digits\n(10×65)", "Letters\n(26×153)", "128→64\n(B=64)", "512→32\n(B=64)", "2048→32\n(B=64)", "4096→1024\n(B=16)"]
    full_sp = [
        nat["classifiers"]["digits"]["scores"]["timings"]["INT64"]["median_us"] / min(
            nat["classifiers"]["digits"]["scores"]["timings"]["Y0_full"]["median_us"],
            nat["classifiers"]["digits"]["scores"]["timings"]["YC_full"]["median_us"],
        ),
        nat["classifiers"]["letters"]["scores"]["timings"]["INT64"]["median_us"] / min(
            nat["classifiers"]["letters"]["scores"]["timings"]["Y0_full"]["median_us"],
            nat["classifiers"]["letters"]["scores"]["timings"]["YC_full"]["median_us"],
        ),
        nat["synthetic"]["128->64 (B=64)"]["speedup_full_vs_int64"],
        nat["synthetic"]["512->32 (B=64)"]["speedup_full_vs_int64"],
        nat["synthetic"]["2048->32 (B=64)"]["speedup_full_vs_int64"],
        nat["synthetic"]["4096->1024 (B=16)"]["speedup_full_vs_int64"],
    ]
    fix_sp = [
        nat["classifiers"]["digits"]["winner"]["timings"]["INT64"]["median_us"] / min(
            nat["classifiers"]["digits"]["winner"]["timings"]["Y0_fixed"]["median_us"],
            nat["classifiers"]["digits"]["winner"]["timings"]["YC_fixed"]["median_us"],
        ),
        nat["classifiers"]["letters"]["winner"]["timings"]["INT64"]["median_us"] / min(
            nat["classifiers"]["letters"]["winner"]["timings"]["Y0_fixed"]["median_us"],
            nat["classifiers"]["letters"]["winner"]["timings"]["YC_fixed"]["median_us"],
        ),
        nat["synthetic"]["128->64 (B=64)"]["speedup_fixed_vs_int64"],
        nat["synthetic"]["512->32 (B=64)"]["speedup_fixed_vs_int64"],
        nat["synthetic"]["2048->32 (B=64)"]["speedup_fixed_vs_int64"],
        nat["synthetic"]["4096->1024 (B=16)"]["speedup_fixed_vs_int64"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, full_sp, w, color=C_INK, edgecolor="#222", lw=0.5, label="Y-int32 Full (128-bit exact)")
    ax1.bar(x + w / 2, fix_sp, w, color=C_PINE, edgecolor="#222", lw=0.5, hatch="//", label="Y-int32 Certified Fixed")
    ax1.axhline(1.0, color=C_RUST, ls="--", lw=1.0, label="INT64 baseline (1.0×)")
    for xi, vf, vx in zip(x, full_sp, fix_sp):
        ax1.text(xi - w / 2, vf + 0.22, f"{vf:.1f}×", ha="center", va="bottom", fontsize=6.6, color=C_INK)
        ax1.text(xi + w / 2, vx + 0.22, f"{vx:.1f}×", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_PINE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylim(0, max(fix_sp) * 1.38)
    ax1.set_ylabel("Speedup over equal-precision INT64 (×)")
    ax1.set_title("(a) AVX2 32×32→64 speedup vs. INT64")
    ax1.legend(loc="upper center", frameon=True, framealpha=0.94, ncol=2, fontsize=6.8)

    t_i32 = [
        nat["classifiers"]["digits"]["winner"]["timings"]["INT32"]["median_us"],
        nat["classifiers"]["letters"]["winner"]["timings"]["INT32"]["median_us"],
        nat["synthetic"]["128->64 (B=64)"]["timings"]["INT32"]["median_us"],
        nat["synthetic"]["512->32 (B=64)"]["timings"]["INT32"]["median_us"],
        nat["synthetic"]["2048->32 (B=64)"]["timings"]["INT32"]["median_us"],
        nat["synthetic"]["4096->1024 (B=16)"]["timings"]["INT32"]["median_us"],
    ]
    t_fix = [
        min(nat["classifiers"]["digits"]["winner"]["timings"]["Y0_fixed"]["median_us"],
            nat["classifiers"]["digits"]["winner"]["timings"]["YC_fixed"]["median_us"]),
        min(nat["classifiers"]["letters"]["winner"]["timings"]["Y0_fixed"]["median_us"],
            nat["classifiers"]["letters"]["winner"]["timings"]["YC_fixed"]["median_us"]),
        nat["synthetic"]["128->64 (B=64)"]["timings"]["YC_fixed"]["median_us"],
        nat["synthetic"]["512->32 (B=64)"]["timings"]["YC_fixed"]["median_us"],
        nat["synthetic"]["2048->32 (B=64)"]["timings"]["YC_fixed"]["median_us"],
        nat["synthetic"]["4096->1024 (B=16)"]["timings"]["YC_fixed"]["median_us"],
    ]
    t_full = [
        min(nat["classifiers"]["digits"]["winner"]["timings"]["Y0_full"]["median_us"],
            nat["classifiers"]["digits"]["winner"]["timings"]["YC_full"]["median_us"]),
        min(nat["classifiers"]["letters"]["winner"]["timings"]["Y0_full"]["median_us"],
            nat["classifiers"]["letters"]["winner"]["timings"]["YC_full"]["median_us"]),
        min(nat["synthetic"]["128->64 (B=64)"]["timings"]["YC_full"]["median_us"],
            nat["synthetic"]["128->64 (B=64)"]["timings"]["YC_twopass"]["median_us"]),
        min(nat["synthetic"]["512->32 (B=64)"]["timings"]["YC_full"]["median_us"],
            nat["synthetic"]["512->32 (B=64)"]["timings"]["YC_twopass"]["median_us"]),
        min(nat["synthetic"]["2048->32 (B=64)"]["timings"]["YC_full"]["median_us"],
            nat["synthetic"]["2048->32 (B=64)"]["timings"]["YC_twopass"]["median_us"]),
        min(nat["synthetic"]["4096->1024 (B=16)"]["timings"]["YC_full"]["median_us"],
            nat["synthetic"]["4096->1024 (B=16)"]["timings"]["YC_twopass"]["median_us"]),
    ]
    t_i64 = [
        nat["classifiers"]["digits"]["winner"]["timings"]["INT64"]["median_us"],
        nat["classifiers"]["letters"]["winner"]["timings"]["INT64"]["median_us"],
        nat["synthetic"]["128->64 (B=64)"]["timings"]["INT64"]["median_us"],
        nat["synthetic"]["512->32 (B=64)"]["timings"]["INT64"]["median_us"],
        nat["synthetic"]["2048->32 (B=64)"]["timings"]["INT64"]["median_us"],
        nat["synthetic"]["4096->1024 (B=16)"]["timings"]["INT64"]["median_us"],
    ]
    ax2.plot(x, t_i64, color=C_RUST, marker="s", ls="--", lw=1.9, markersize=5.5, label="INT64 (64-bit, scalar __int128)")
    ax2.plot(x, t_full, color=C_INK, marker="o", lw=1.9, markersize=5.5, label="Y-int32 Full (64-bit, AVX2)")
    ax2.plot(x, t_fix, color=C_PINE, marker="D", lw=2.1, markersize=5.5, label="Y-int32 Fixed (64-bit certified)")
    ax2.plot(x, t_i32, color=C_SLATE, marker="^", ls=":", lw=1.8, markersize=5.5, label="INT32 (32-bit half-width)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.2)
    ax2.set_ylabel("Median batch latency (µs, log scale)")
    ax2.set_title("(b) Absolute latency: 64-bit accuracy at ~INT32 speed")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.8)

    fig.tight_layout()
    fig.savefig(FIG / "fig1_native_avx2_speedup.pdf")
    plt.close(fig)


def make_fig2_precision_and_archive():
    """Fig 2: Precision gain on 512x512 DCT & classifiers, plus Y32P archive encode/query/threshold sweep."""
    d = load_json("yint32_research_results.json")
    prec = d["precision"]
    arch = d["archive"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.7))

    # Panel (a): RMS error vs FP64
    tasks = ["Digits\nscores", "Letters\nscores", "Camera\n512×512 DCT", "Astronaut\n512×512 DCT"]
    e32 = [
        prec["classifiers"]["digits"]["int32_rms_err"],
        prec["classifiers"]["letters"]["int32_rms_err"],
        prec["dct_1d"]["camera"]["int32_rms_err"],
        prec["dct_1d"]["astronaut"]["int32_rms_err"],
    ]
    ey = [
        prec["classifiers"]["digits"]["yc_rms_err"],
        prec["classifiers"]["letters"]["yc_rms_err"],
        prec["dct_1d"]["camera"]["yint32_rms_err"],
        prec["dct_1d"]["astronaut"]["yint32_rms_err"],
    ]
    x = np.arange(len(tasks))
    w = 0.36
    ax1.bar(x - w / 2, e32, w, color=C_RUST, edgecolor="#222", lw=0.5, label="INT32 (peak-scaled)")
    ax1.bar(x + w / 2, ey, w, color=C_PINE, edgecolor="#222", lw=0.5, hatch="//", label="Y-int32 (64-bit exact)")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-18, 2e-6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=7.0)
    ax1.set_ylabel("RMS error vs. FP64 (log)")
    ax1.set_title("(a) 5–8 orders lower RMS error")
    for xi, r32, ry in zip(x, e32, ey):
        ratio = r32 / max(ry, 1e-30)
        lbl = f"{ratio/1e6:.1f}M×" if ratio >= 1e6 else f"{ratio/1e3:.0f}k×"
        ax1.text(xi + w * 0.56, ry * 2.5, lbl, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_PINE)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.7)

    # Panel (b): Y32P packet kinds — encode ms vs p95 count query ms
    kinds = ["native", "words", "Y", "shuffle", "Y_shuffle", "groups", "Y_groups"]
    enc_ms = [arch["kinds"][k]["encode_ms"] for k in kinds]
    q_ms = [arch["kinds"][k]["query_count_ms"] for k in kinds]
    xk = np.arange(len(kinds))
    wk = 0.36
    ax2.bar(xk - wk / 2, enc_ms, wk, color=C_INK, edgecolor="#222", lw=0.5, label="Encode time (ms)")
    ax2.bar(xk + wk / 2, q_ms, wk, color=C_GOLD, edgecolor="#222", lw=0.5, hatch="//", label="p95 count query (ms)")
    ax2.set_yscale("log")
    ax2.set_ylim(1.2, 340)
    ax2.set_xticks(xk)
    ax2.set_xticklabels(kinds, rotation=24, ha="right", fontsize=7.0)
    ax2.set_ylabel("Median time (ms, log)")
    ax2.set_title("(b) Y32P archive layouts (2 MiB DCT)")
    sp = arch["kinds"]["native"]["query_count_ms"] / arch["kinds"]["groups"]["query_count_ms"]
    ax2.annotate(
        f"{sp:.1f}× faster\n(47.2% bytes)",
        xy=(5 + wk / 2, q_ms[5] * 1.15), xytext=(2.8, 3.2),
        arrowprops=dict(arrowstyle="->", color=C_RUST, lw=1.0),
        fontsize=6.4, fontweight="bold", color=C_RUST, ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_RUST, alpha=0.95),
    )
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.5, ncol=2)

    # Panel (c): 5-quantile threshold sweep (evenly spaced categorical x-axis)
    sw = arch["threshold_sweep"]
    x_q = np.arange(len(sw))
    pcts = [r["percentile"] for r in sw]
    q_nat = [r["native"]["query_count_ms"] for r in sw]
    q_grp = [r["groups"]["query_count_ms"] for r in sw]
    q_ygrp = [r["Y_groups"]["query_count_ms"] for r in sw]
    rf_ygrp = [100.0 * r["Y_groups"]["read_fraction"] for r in sw]

    ax3.plot(x_q, q_nat, color=C_RUST, marker="s", ls="--", lw=1.8, label="native Zstd (100% read)")
    ax3.plot(x_q, q_grp, color=C_INK, marker="o", lw=1.9, label="groups (signed INT64)")
    ax3.plot(x_q, q_ygrp, color=C_PINE, marker="D", ls="-.", lw=1.9, label="Y_groups (Y0 planes)")
    ax3.set_yscale("log")
    ax3.set_xticks(x_q)
    ax3.set_xticklabels([f"p{p}" for p in pcts], fontsize=7.4)
    ax3.set_xlabel("Threshold quantile")
    ax3.set_ylabel("Count query time (ms, log)")
    ax3.set_title("(c) Selective query across quantiles")
    for xi, t, rf in zip(x_q, q_ygrp, rf_ygrp):
        ax3.text(xi, t * 0.65, f"{rf:.1f}%", ha="center", va="top", fontsize=6.3, color=C_PINE, fontweight="bold")
    ax3.set_ylim(1.0, 220)
    ax3.legend(loc="center left", frameon=True, framealpha=0.94, fontsize=6.5)

    fig.tight_layout()
    fig.savefig(FIG / "fig2_precision_and_archive.pdf")
    plt.close(fig)


def make_fig3_bgf_and_crossover():
    """Fig 3: 64-bit BGF mask certificates across chess waves + GPU warp-divergence detour & PyAna compression crossover."""
    d = load_json("yint32_research_results.json")
    cross = load_json("bgf_gpu_crossover_summary.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.7))

    # Panel (a): BGF wave sparsity
    krk = d["bgf_bitboard_masks"]["KRK"]["rounds"]
    kqk = d["bgf_bitboard_masks"]["KQK"]["rounds"]
    ax1.plot([r["round"] for r in krk], [r["delta_empty_words_pct"] for r in krk], color=C_PINE, marker="o", lw=2.0, markersize=4.5, label="KRK delta empty (C=0)")
    ax1.plot([r["round"] for r in krk], [r["empty_words_pct"] for r in krk], color=C_PINE, marker="s", ls="--", lw=1.5, markersize=4.0, alpha=0.8, label="KRK cumul. empty")
    ax1.plot([r["round"] for r in kqk], [r["delta_empty_words_pct"] for r in kqk], color=C_INK, marker="D", lw=1.9, markersize=4.5, label="KQK delta empty (C=0)")
    ax1.set_xlabel("Fixed-point propagation round d")
    ax1.set_ylabel("Words resolved by C = lo | hi == 0 (%)")
    ax1.set_title("(a) BGF 32-bit rejection across rounds")
    ax1.set_ylim(-4, 134)
    ax1.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=6.2, ncol=2, columnspacing=0.8)

    # Panel (b): RTX 5060 Ti BGF GPU detour
    gpu_rows = cross["gpu_bgf_detour"]
    eg_lbls = ["KBBK\n(16.8M)", "KBNK\n(16.8M)", "KNNNK\n(1.07B)"]
    l4_b = [r["l4_bytes"] / r["l2_bytes"] for r in gpu_rows]
    l4_t = [r["l4_ms"] / r["l2_ms"] for r in gpu_rows]
    l5_b = [r["l5_bytes"] / r["l2_bytes"] for r in gpu_rows]
    l5_t = [r["l5_ms"] / r["l2_ms"] for r in gpu_rows]
    xg = np.arange(len(eg_lbls))
    wg = 0.19
    ax2.bar(xg - 1.5 * wg, l4_b, wg, color=C_INK, edgecolor="#222", lw=0.5, label="L4 Bytes (Y32)")
    ax2.bar(xg - 0.5 * wg, l4_t, wg, color=C_INK, edgecolor="#222", lw=0.5, hatch="//", alpha=0.65, label="L4 Time (Y32)")
    ax2.bar(xg + 0.5 * wg, l5_b, wg, color=C_PLUM, edgecolor="#222", lw=0.5, label="L5 Bytes (Incr+Y32)")
    ax2.bar(xg + 1.5 * wg, l5_t, wg, color=C_PLUM, edgecolor="#222", lw=0.5, hatch="xx", alpha=0.65, label="L5 Time (Incr+Y32)")
    ax2.axhline(1.0, color=C_RUST, ls="--", lw=1.0)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(eg_lbls, fontsize=7.3)
    ax2.set_ylim(0, 1.62)
    ax2.set_ylabel("Ratio vs. L2 BGF64 (<1 is better)")
    ax2.set_title("(b) GPU detour: bytes cut vs. warp time")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.0, ncol=2)

    # Panel (c): Storage complementarity
    c_rows = [r for r in cross["pyana_compression_crossover"] if r["stream_type"] != "okW_plane_128MiB"]
    short = {
        ("KQK", "delta_late"): "KQK\ndelta",
        ("KBBK", "delta_late"): "KBBK\ndelta",
        ("KBNK", "delta_early_d1"): "KBNK\nd=1",
        ("KBNK", "delta_late"): "KBNK\ndelta",
        ("KNNNK_5pc", "mate_plane_128MiB"): "KNNNK\n128M",
        ("KBNK", "final_W_plane"): "KBNK\ndense",
    }
    xc = np.arange(len(c_rows))
    wc = 0.26
    ax3.bar(xc - wc, [r["y32_ratio"] for r in c_rows], wc, color=C_GOLD, edgecolor="#222", lw=0.5, label="Y-int32 alone")
    ax3.bar(xc, [r["pyana_ratio"] for r in c_rows], wc, color=C_INK, edgecolor="#222", lw=0.5, hatch="//", label="PyAna alone")
    ax3.bar(xc + wc, [r["combined_ratio"] for r in c_rows], wc, color=C_PINE, edgecolor="#222", lw=0.5, label="Y-int32 + PyAna")
    ax3.set_yscale("log")
    ax3.axhline(1.0, color=C_RUST, ls="--", lw=0.9)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([short[(r["endgame"], r["stream_type"])] for r in c_rows], fontsize=6.5)
    ax3.set_ylim(0.45, 1300)
    ax3.set_ylabel("Lossless compression ratio (×, log)")
    ax3.set_title("(c) Sparse win vs. dense crossover")
    for idx in (1, 3, 4):
        v = c_rows[idx]["combined_ratio"]
        ax3.text(xc[idx] + wc, v * 1.15, f"{v:.0f}×", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_PINE)
    ax3.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=6.0, ncol=3, columnspacing=0.7, handletextpad=0.35)

    fig.tight_layout()
    fig.savefig(FIG / "fig3_bgf_certificates_and_crossover.pdf")
    plt.close(fig)


def main():
    make_fig1_native_avx2()
    make_fig2_precision_and_archive()
    make_fig3_bgf_and_crossover()
    print("Generated all 3 polished vector PDF figures in", FIG)


if __name__ == "__main__":
    main()
