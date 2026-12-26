# Day 16: Mistral 5 Nano (`NemoChonk-95B-A7B`) & Gated DeltaProduct

## For Humans

From-scratch **Gated DeltaProduct (GDP)** linear attention plus live **NVIDIA A100-40GB** benchmarks of `NemoChonk-Nano-95B-A7B-Preview` proving flat `54.19 MiB` recurrent state, **`100%` RULER recall to `32K`**, and **`132.6 tok/s`** with built-in MTP speculative decoding.

### Core Intuition
- **Why basic linear attention breaks:** It only *adds* to a fixed memory matrix, so 10 overwrites pile up to `69.0` instead of `10.0`.
- **Mistral 5's Gated DeltaProduct (`32/40` layers):** Combines a fade gate (`alpha`), an erase-before-write delta rule (`beta`), and `n_h = 3` chained mini-edits per token inside a fixed-size whiteboard. Only `8/40` layers keep a `1`-KV-head cache + sparse indexer (`top_k = 2048`).

![Live A100 VRAM 8K vs 64K](charts/graph4_live_a100_vram.png)

![Live RULER Results](charts/graph5_ruler_live.png)

![Live MTP Speculative Decoding](charts/graph6_mtp_live.png)

### Headline A100-40GB Results (`UD-IQ2_XXS`, `24.9 GiB`)

| Benchmark | Key Measurement | Takeaway |
| :--- | :--- | :--- |
| **VRAM (`8K → 64K`)** | `32` GDP whiteboards stayed **`54.19 MiB` (`+0.00 MiB`)** | Total `64K` context memory was just **`694.19 MiB`** (`0.68 GB`) |
| **RULER (`4K → 32K`)** | **`12/12` (`100%`)** on `MK-NIAH` + `VT-Overwrite` | Decode stayed nearly flat: `92.7 → 87.5 tok/s` (`-5.6%` over `8×` length) |
| **Built-In MTP (`+2.54 GiB`)** | **`132.6 tok/s`** Code (`1.35×`), **`126.6`** Math (`1.27×`) | `n=2` was the sweet spot; `n=4` slowed Creative Prose to `0.94×` |

---

## For Agents

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)** for exact hardware prerequisites, install commands, local tests, chart scripts, and file layout.
