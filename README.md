# Y-int32

**P. C. O'Brien · 0.1.0 · MIT**

Extending [Y-int8](https://github.com/Eden-Eldith/Y-int8) ([PyPI `yint8`](https://pypi.org/project/yint8/)) and [Y-int16](https://github.com/Eden-Eldith/Y-int16) ([PyPI `yint16`](https://pypi.org/project/yint16/)) to two signed 32-bit planes `(A, B)`:

$$q = 2^{32} A + B + \text{bias}, \qquad A, B \in [-2^{31}, 2^{31}-1], \qquad \text{bias} \in \{0, 2^{31}\}$$

Both arrays have dtype `int32` and occupy 8 bytes per element — the exact same footprint as `INT64`, with 62 fractional bits at the default scale $2^{62}$ (9 bits beyond IEEE-754 `float64`'s 53-bit significand). Keeping the coarse 32-bit plane `A` separate from the signed 32-bit residual `B` unlocks four things simultaneously:

1. **Native AVX2 32×32→64 SIMD (`vpmuldq`) vs. scalar `INT64` (`imul`/`__int128`):** x86-64 AVX2 has native 4-wide signed 32×32→64 multiply but lacks native 64×64→128 SIMD. Evaluating two `int32` planes in AVX2 beats equal-precision `INT64` by **3.33×–4.93× on complete 128-bit scores** and **6.80×–10.22× on certified top-1 decisions** — matching or edging half-width `INT32` speed while certifying **5,797/5,797** natural UCI Digits/Letters decisions and all **12,421/12,421** interpolated boundary decision-change probes from coarse plane `A` alone.
2. **Sub-`float64` precision:** At scale $2^{62}$, `Y-int32` separates $1 + 2^{-60}$ from $1$ (`A = 1,073,741,824`, `B = 4` vs `0`) where `float64` collapses them, and cuts 512×512 DCT RMS error versus `INT32` by **525,485×–620,754×** (to $8.36\text{–}9.26\times 10^{-15}$).
3. **Seekable `Y32P` Zstandard archives:** `Y_shuffle` encodes **4.20× faster** than native Zstandard (`4.92 ms` vs `20.65 ms`), and grouped layouts (`groups` / `Y_groups`) answer exact threshold counts **26.1×–31.6× faster** across quantiles p50–p99 while reading only **47.2%** of packet bytes.
4. **Selective-precision 64-bit Bitboard Generating Function (BGF) masks (`Yint32Mask`):** Exact 32-bit rejection ($C = B_{\mathrm{low}} \lor B_{\mathrm{high}}$) and saturation ($D = B_{\mathrm{low}} \land B_{\mathrm{high}}$) certificates lift sparse 4- and 5-piece chess BGF + PyAna compression to **138.7×–181.5×** (1.56×–1.74× faster decode), while honestly documenting the GPU SIMT warp-divergence crossover where per-thread VRAM pre-filtering cuts bytes by 22%–57% yet slows wall time by 4%–35%.

[Read the companion paper (`paper/main.pdf`)](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Research protocol & results](research/README.md)

---

## Headline Measured Results (Ryzen 7 5700X, AVX2, `g++ -O3 -std=c++17 -march=native`)

All native timings are medians in microseconds across 33 shuffled interleaved rounds (21 on synthetic shapes) with independent tile tuning (`tile ∈ {1, 2, 4, 8}`). Every `Y-int32` score and winner matched the exact 128-bit `INT64` reference bit-for-bit. Full data: [`research/results/yint32_research_results.json`](research/results/yint32_research_results.json) · [`research/results/timings_summary.csv`](research/results/timings_summary.csv).

### Native Classifiers (Frozen UCI Digits 1,797 & Letters 4,000)

| Workload | Task | INT32 (half-width) | INT64 (equal-prec.) | Y0 full | YC full | **Y0 fixed** | **YC fixed** | Y vs INT64 | Certified ($A$ only) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Digits (10×65, B=1,797) | Winner | 78.7 µs | 674.9 µs | 171.1 µs | 166.9 µs | 83.8 µs | **81.0 µs** | **8.33×** | 1,797 / 1,797 |
| Digits (10×65, B=1,797) | Full scores | 74.6 µs | 689.4 µs | **145.9 µs** | 158.0 µs | — | — | **4.73×** | — |
| Letters (26×153, B=4,000) | Winner | 791.6 µs | 7,861.7 µs | 1,847.0 µs | 1,790.5 µs | **786.6 µs** | 797.1 µs | **9.99×** | 4,000 / 4,000 |
| Letters (26×153, B=4,000) | Full scores | 765.8 µs | 7,836.5 µs | **1,671.6 µs** | 1,745.0 µs | — | — | **4.69×** | — |

### Native Synthetic Shapes (`INT32` vs `INT64` vs `Y-int32`)

| Shape | INT32 | INT64 | YC full | YC two-pass | **YC fixed** | Fixed vs INT64 | Full vs INT64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 → 64 (B=64) | 27.8 µs | 234.8 µs | **57.1 µs** | 57.2 µs | **28.2 µs** | **8.34×** | **4.11×** |
| 512 → 32 (B=64) | 47.3 µs | 483.7 µs | 104.0 µs | **99.1 µs** | **49.2 µs** | **9.82×** | **4.88×** |
| 2048 → 32 (B=64) | 209.0 µs | 1,915.4 µs | **388.3 µs** | 403.3 µs | **187.5 µs** | **10.22×** | **4.93×** |
| 4096 → 1024 (B=16) | 5,040.1 µs | 47,965.9 µs | **14,391.3 µs** | 15,419.2 µs | **7,056.7 µs** | **6.80×** | **3.33×** |

### Boundary Probes, DCT Precision & `Y32P` Archives

- **12,421 boundary decision-change probes** (3,600 Digits + 8,821 Letters): **12,421/12,421 (100.0%)** certified from coarse plane `A` alone with `0` residual reads and `0` changes vs `FP64`.
- **512×512 DCT transforms:** `Y-int32` cuts RMS error versus `INT32` by **525,485×** (Camera: $9.26\times 10^{-15}$ vs $4.86\times 10^{-9}$) and **620,754×** (Astronaut: $8.36\times 10^{-15}$ vs $5.19\times 10^{-9}$).
- **`Y32P` archive (262,144 64-bit DCT coefficients, 2.0 MiB raw):** `Y_shuffle` encodes in **4.92 ms** (4.20× faster than `native` Zstd `20.65 ms`); `groups` / `Y_groups` answer threshold counts in **2.14–2.55 ms** across p50–p99 (**26.1×–31.6× faster** than `native` `66.3–73.1 ms`) while reading only **47.2%** of packet bytes.

---

## Install & Usage

Requires Python 3.10+ and NumPy. Optional extras: `archive` (`zstandard`), `torch` (`PyTorch`), `test` (`pytest` + `zstandard`), and `all`.

```shell
pip install yint32                  # Core NumPy package (once published to PyPI)
pip install -e ".[all,test]"        # Editable local install with archive, PyTorch & tests
```

```python
import numpy as np
import yint32 as y

# 64-bit fixed-point with 32-bit coarse certification
w = y.quantize([[1e-12, 0.25], [0.125, -0.25]], exact_decimal=True)
x = np.array([[3, -4], [7, 2]], dtype=np.int32)
winner, needed_residuals = w.argmax(x, tight=True)

# Native AVX2 / __int128 execution (C++17 compiler required)
from pathlib import Path
from yint32 import native
lib = native.library(native.build(Path("build") / "local"))
predict = native.NativeMatrix32(lib, w).prepare(x.T.copy(), task="fixed", tile=4)
certified = predict()

# 64-bit BGF bitboard selective-precision masks
ma = y.pack_bgf_masks(np.array([0x000000000000000F, 0x0000000000000000], dtype=np.uint64))
mb = y.pack_bgf_masks(np.array([0x00000000000000F0, 0xFFFFFFFFFFFFFFFF], dtype=np.uint64))
disjoint_cert, residual_reads = ma.certify_disjoint(mb)
```

### Layouts & CLI

| Bias | Name | Minimum code | Maximum code | Typical use |
|---:|---|---:|---:|---|
| 0 | Y0 | $-2^{63} - 2^{31}$ | $2^{63} - 2^{31} - 1$ | Residual centred on coarse `int32` |
| $2^{31}$ | YC | $-2^{63}$ | $2^{63} - 1$ | Exact bijection with signed `INT64` |

```shell
yint32 pack samples.i64 samples.y32 --kind groups
yint32 info samples.y32
yint32 count samples.y32 288624912773670976
yint32 mask samples.y32 288624912773670976 hits.bin
yint32 unpack samples.y32 restored.i64
```

## Reproducing Tests, Research & Paper

```shell
python -B -m pytest -p no:cacheprovider -v
python -B research/run_research.py
python -B research/make_figures.py
```

## Citation & Licences

See [`CITATION.cff`](CITATION.cff).
- **Software, tests, and research scripts:** MIT Licence ([`LICENSE`](LICENSE)).
- **Companion manuscript (`paper/`):** CC BY 4.0.
