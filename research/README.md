# Y-int32 Research Suite

This folder contains the reproducible experimental code, frozen benchmark inputs, saved measurement tables, and figure generator backing the companion paper ([`../paper/main.pdf`](../paper/main.pdf)).

## Contents

| Path | Description |
| --- | --- |
| [`PROTOCOL.md`](PROTOCOL.md) | Pre-registered experimental design, representation specification, and zero-contamination fairness controls |
| [`inputs.npz`](inputs.npz) | Frozen UCI Digits (1,797), UCI Letters (4,000), and 512×512 Camera/Astronaut inputs shared verbatim with Y-int8 and Y-int16 |
| [`run_research.py`](run_research.py) | End-to-end benchmark runner: precision, 12,421 boundary decision-change probes, 512×512 DCT, native AVX2/`__int128` timings, `Y32P` seekable archive sweep, PyTorch `YLinear32`, and `Yint32Mask` BGF wave certificates |
| [`make_figures.py`](make_figures.py) | Programmatically regenerates all three vector PDF figures in `../paper/figures/` from saved JSON results |
| [`results/yint32_research_results.json`](results/yint32_research_results.json) | Complete saved measurements from the Ryzen 7 5700X run |
| [`results/timings_summary.csv`](results/timings_summary.csv) | Flat machine-readable table of all native AVX2/`__int128` timing medians, IQRs, and selected tile widths |
| [`results/bgf_gpu_crossover_summary.json`](results/bgf_gpu_crossover_summary.json) | Curated RTX 5060 Ti BGF GPU warp-divergence and PyAna compression crossover measurements from the companion Blunderbust integration |

## Reproducing All Measurements & Figures

From the repository root:

```shell
python -m pip install -e ".[all,test]"
python -B -m pytest -p no:cacheprovider -v
python -B research/run_research.py
python -B research/make_figures.py
```
