# Day 16: Mistral 5 Nano (`NemoChonk-95B-A7B`) — Gated DeltaProduct & Live A100 Benchmarks

Mistral AI + NVIDIA's **Mistral 5 ("NemoChonk")** family pushes 1-million-token context efficiency by replacing most KV-cache attention layers with **Gated DeltaProduct (GDP)** linear attention — a fixed-size recurrent "whiteboard" that erases before writing and chains **3 mini-edits per token**.

This repo contains:
1. **From-scratch implementation (`gated_deltaproduct.py`) + 9/9 unit tests (`test_gdp.py`)** comparing Basic Linear Attention, Gated DeltaNet (`n_h=1`), and Mistral 5's Gated DeltaProduct (`n_h=3`).
2. **Live NVIDIA A100-SXM4-40GB experiments** running **`NemoChonk-Nano-95B-A7B-Preview` (`UD-IQ2_XXS`, `24.9 GiB`)** via `llama.cpp`:
   - Live CUDA VRAM proof (`8K` vs `64K` context)
   - Live **`RULER`** long-context benchmark (`MK-NIAH` + `VT-Overwrite` across `4K → 16K → 32K`)
   - Live **built-in MTP Speculative Decoding** (`n=2` vs `n=4` vs Baseline) across Code, Math, and Creative Prose

---

## 1. From-Scratch Proof: Basic Linear vs. Delta Rule vs. Gated DeltaProduct

Basic Linear Attention only **adds** new values onto its fixed whiteboard — so updating the same fact 10 times piles up to **`69.0`** instead of **`10.0`**.

Mistral 5's **Gated DeltaProduct** fixes this with three mechanisms:
- **Gated (`alpha`):** whole-board fade/wipe dial (`0` to `1`) for topic switches.
- **Delta (`beta`):** peek at the old value in a slot, subtract it, and write only the gap (`v - old`).
- **Product (`n_h = 3`):** chain **3** erase-and-write edits on the same token so one heavy token can update 3 variables cleanly inside the **exact same memory size**.

![Experiment 1: 10 Overwrites](charts/graph1_overwrite.png)

![Experiment 2: 3 Variables in 1 Token](charts/graph2_product_3edits.png)

![Experiment 3: 1M Context Memory Scaling](charts/graph3_memory_1m.png)

---

## 2. Live A100-40GB Proof: `54.19 MiB` Flat Whiteboard vs. 8× 1-KV-Head Layers

Inspecting `NemoChonk-Nano-95B-A7B-Preview` (`40` layers, `512` routed experts, `10` active + `1` shared, `95.19 B` total params) live in `llama.cpp`:
- **`32` layers** have **`0` KV heads** (pure Gated DeltaProduct recurrent state).
- **`8` layers** have **`1` KV head** (`16:1` MQA) + a **Sparse Indexer (`top_k = 2048`)**.

| Buffer in CUDA0 VRAM | 8K Context (`8,192`) | 64K Context (`65,536`, 8×) | Growth |
|---|---:|---:|---:|
| **32 GDP Whiteboards (`RS`, FP32)** | **`54.19 MiB`** | **`54.19 MiB`** | **`0.00 MiB` (Flat!)** |
| **8× 1-KV-Head Cache (`KV`, FP16)** | `64.00 MiB` | `512.00 MiB` | `8.0×` |
| **Sparse Indexer K-Cache (`top_k=2048`)** | `16.00 MiB` | `128.00 MiB` | `8.0×` |
| **Total Context Memory** | **`134.19 MiB`** | **`694.19 MiB` (`0.68 GB`)** | `5.2×` |

![Live A100 VRAM 8K vs 64K](charts/graph4_live_a100_vram.png)

---

## 3. Live `RULER` Benchmark (`4K → 16K → 32K`) on A100-40GB

Even quantized to **2.06 bpw (`24.9 GiB`)**, Mistral 5 Nano scored **`12/12` (`100.0%`)** across Multi-Key Needle (`MK-NIAH`) and 4-hop Variable Tracking with Overwrite (`VT-Overwrite`) — with **nearly flat speed** across an **8×** jump in prompt length:

| Context | `MK-NIAH` Acc | `VT-Overwrite` Acc | Avg Prefill (`tok/s`) | Avg Decode (`tok/s`) |
|---:|---:|---:|---:|---:|
| **4K (~4,000 toks)** | `100%` (2/2) | `100%` (2/2) | `1,826 t/s` | `92.7 t/s` |
| **16K (~15,700 toks)** | `100%` (2/2) | `100%` (2/2) | `1,888 t/s` | `90.2 t/s` |
| **32K (~31,200 toks)** | `100%` (2/2) | `100%` (2/2) | `1,846 t/s` | `87.5 t/s` (`-5.6%`) |

![Live RULER Results](charts/graph5_ruler_live.png)

---

## 4. Live Built-In MTP Speculative Decoding on A100-40GB

Loading Mistral 5 Nano's built-in Multi-Token Prediction head (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, `+2.54 GiB` VRAM) pushed a **95.2B** model to **`132.6 tok/s`** at `n=2`, while `n=4` showed the classic over-drafting slowdown on unpredictable creative prose:

| Task | Baseline (`MTP OFF`) | `MTP n=2` (Sweet Spot) | `MTP n=4` (Over-drafting) |
|---|---:|---:|---:|
| **Code (Python)** | `98.5 t/s` | **`132.6 t/s` (`1.35×`, `73%` acc)** | `118.3 t/s` (`1.20×`, `50%` acc) |
| **Math (Reasoning)** | `99.6 t/s` | **`126.6 t/s` (`1.27×`, `67%` acc)** | `113.7 t/s` (`1.14×`, `45%` acc) |
| **Creative Prose** | `99.8 t/s` | **`118.7 t/s` (`1.19×`, `58%` acc)** | `94.3 t/s` (`0.94×`, `32%` acc) |

![Live MTP Speculative Decoding](charts/graph6_mtp_live.png)

---

## Try It Locally

```bash
python test_gdp.py
python run_experiments.py
```
