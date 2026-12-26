# Agent Replication Guide: `mistral5-linear-attention`

Exact instructions to verify Gated DeltaProduct (GDP) locally and reproduce the charts and live A100-40GB `llama.cpp` benchmarks for `NemoChonk-Nano-95B-A7B-Preview`.

## Prerequisites & Hardware
- **Local from-scratch tests & chart scripts:** Python 3.10+, CPU only.
- **Live `llama.cpp` GPU benchmarks:** NVIDIA GPU with ≥40 GB VRAM (originally verified on **NVIDIA A100-SXM4-40GB** running `NemoChonk-Nano-95B-A7B-Preview` `UD-IQ2_XXS`, `24.9 GiB`, plus optional `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, `+2.54 GiB`).

## Environment Setup
```bash
pip install numpy matplotlib
```

## 1. Local Verification & Synthetic Experiments (CPU)
```bash
# Run 9/9 unit tests (Basic Linear vs. Gated DeltaNet n_h=1 vs. Gated DeltaProduct n_h=3)
python test_gdp.py

# Run the 3 synthetic experiments and regenerate charts/graph1..3
python run_experiments.py
```

## 2. Regenerate Live A100 Benchmark Charts
```bash
python plot_live_a100.py
python plot_ruler_live.py
python plot_mtp_live.py
```
To re-run the live GPU measurements yourself, build `llama.cpp` with CUDA support, download `NemoChonk-Nano-95B-A7B-Preview` (`UD-IQ2_XXS`) and its `Q8_0` MTP GGUF, and benchmark:
1. Context VRAM at `8,192` vs. `65,536` (`32` recurrent GDP layers + `8` MQA layers).
2. `RULER` (`MK-NIAH` + `VT-Overwrite`) at `4K`, `16K`, and `32K`.
3. MTP speculative decoding (`OFF`, `n=2`, `n=4`) across Code, Math, and Creative Prose.

## Key File Map
- `gated_deltaproduct.py` — From-scratch NumPy implementation of Basic Linear, Gated DeltaNet, and Gated DeltaProduct (`n_h=3`).
- `test_gdp.py` — `9/9` local unit tests.
- `run_experiments.py` — Runs overwrite, 3-edit-per-token, and 1M-context memory scaling experiments (`charts/graph1..3`).
- `plot_live_a100.py`, `plot_ruler_live.py`, `plot_mtp_live.py` — Plotting scripts for the live A100 results (`charts/graph4..6`).
- `charts/` — All 6 PNG benchmark charts.
