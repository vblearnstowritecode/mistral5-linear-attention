## Day 16: Gated DeltaProduct (Mistral 5 Linear Attention) From Scratch

**Mistral 5's Gated DeltaProduct lets a fixed-size memory erase before writing — and make 3 chained edits per token — shrinking 1M-context memory by 44×.**

### Why This Matters

Standard Attention saves a new Key and Value folder for every token. At 1,048,576 tokens, a 44-layer Transformer needs **176 GB** of KV cache for *one* user.

**Linear Attention** replaces that growing filing cabinet with one fixed-size whiteboard (a recurrent state). Memory stays constant forever — at 1K tokens or 1M tokens.

The catch: basic Linear Attention only **adds** new values onto the board. Old facts never get erased, so repeated updates pile up into mush.

```
Before (Basic Linear Attention — add only):
  Slot 1 = 4  ──("now 9")──▶  4 + 9 = 13   (wrong! old 4 is stuck)

After (Delta Rule — erase before writing):
  Slot 1 = 4  ──("now 9")──▶  4 + (9 - 4) = 9   (exact overwrite)

Mistral 5 (Gated DeltaProduct — whole-board gate + 3 chained edits/token):
  One heavy token can wipe/fade the board (alpha) and cleanly update 3 slots at once,
  using the exact same fixed-size memory.
```

### The 3 Experiments

#### 1. Repeated Overwrites (Same Key Updated 10 Times)
Basic Linear Attention piles up to **69.0** (true value = **10.0**). Delta Rule / Gated DeltaProduct tracks the ground truth with **0.000 error**.

![Experiment 1: Repeated Overwrites](charts/graph1_overwrite.png)

#### 2. One Heavy Token Updating 3 Slots at Once
Gated DeltaNet gets **1** edit per token, so updating 3 variables at once leaves large errors (`avg 5.37–12.33`). Mistral 5's Gated DeltaProduct chains **3** edits per token (`n_h = 3`) and hits **0.000 error** on all 3 slots in the same memory size.

![Experiment 2: One Token Updating 3 Variables](charts/graph2_product_3edits.png)

#### 3. Per-User Memory Scaling (1K → 1M Context, BF16)
Mistral 5 Nano pairs **36 Gated DeltaProduct layers** (~14 MB total, flat forever) with **8 Sparse 1-KV-head (MQA) layers** for exact needle-in-a-haystack recall — dropping 1M-context memory from **176.0 GB** to **4.01 GB** (**44× smaller**).

![Experiment 3: Per-User Memory Scaling](charts/graph3_memory_1m.png)

### The Trade-Off

Sliding-Window Hybrids (like Meta's 3:1 SWA) keep lossless local attention inside their last 2,048 tokens but hard-drop older tokens in 75% of layers. Gated DeltaProduct Hybrids keep a live compressed state across all 1M tokens at **2.7× less VRAM** (`4.01 GB` vs `11.06 GB`), relying on 8 Sparse 1-KV-head layers to cover exact verbatim recall.

### Try It

```bash
python test_gdp.py
python run_experiments.py
```

*Question to think about:* When we load Mistral 5 Nano on a live GPU, how fast does its 6.7B active MoE + hybrid linear-attention cache decode compared to a dense model?
