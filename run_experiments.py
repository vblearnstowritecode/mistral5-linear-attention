"""
Part 4A Experiments & White-Background Graphs for Day 16:
  Graph 1: Repeated Overwrites (Basic Linear Attention vs. Gated DeltaNet vs. Gated DeltaProduct)
  Graph 2: Heavy Token Updating 3 Facts at Once (Gated DeltaNet n_h=1 vs. Gated DeltaProduct n_h=3)
  Graph 3: Memory Scaling from 1k -> 1M tokens (Standard 44L vs. 3:1 SWA Hybrid vs. Mistral 5 Nano)
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from gated_deltaproduct import (
    BasicLinearAttention,
    GatedDeltaNet,
    GatedDeltaProduct,
    memory_footprint_mb,
)

OUT_DIR = Path(__file__).parent / "charts"
OUT_DIR.mkdir(exist_ok=True)

# Clean light theme styling
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linestyle": "--",
    "font.size": 11,
})


def run_exp1_overwrite() -> None:
    """Apple count changes 10 times on the same key slot."""
    true_vals = [4, 9, 2, 15, 7, 1, 12, 6, 3, 10]
    k_apples = np.array([1.0, 0.0, 0.0, 0.0])

    basic = BasicLinearAttention(d_k=4, d_v=1)
    gdn = GatedDeltaNet(d_k=4, d_v=1)
    gdp = GatedDeltaProduct(d_k=4, d_v=1, n_h=3)

    basic_reads, gdn_reads, gdp_reads = [], [], []
    for val in true_vals:
        v = np.array([float(val)])
        basic.write(k_apples, v)
        gdn.write(k_apples, v, alpha=1.0, beta=1.0)
        gdp.write([k_apples], [v], alpha=1.0, betas=[1.0])

        basic_reads.append(float(basic.read(k_apples)[0]))
        gdn_reads.append(float(gdn.read(k_apples)[0]))
        gdp_reads.append(float(gdp.read(k_apples)[0]))

    steps = list(range(1, len(true_vals) + 1))
    print("=== Experiment 1: 10 Overwrites on Same Slot ===")
    print(f"Final true value         : {true_vals[-1]:.1f}")
    print(f"Basic Linear Attention   : {basic_reads[-1]:.1f} (error = {abs(basic_reads[-1] - true_vals[-1]):.1f})")
    print(f"Gated DeltaNet (n_h=1)   : {gdn_reads[-1]:.1f} (error = {abs(gdn_reads[-1] - true_vals[-1]):.4f})")
    print(f"Gated DeltaProduct (n=3) : {gdp_reads[-1]:.1f} (error = {abs(gdp_reads[-1] - true_vals[-1]):.4f})")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(steps, true_vals, "k--", linewidth=2.2, label="True Value (Ground Truth)", zorder=4)
    ax.plot(steps, basic_reads, color="#DC2626", marker="o", linewidth=2.4,
            label="Basic Linear Attention (only adds -> piles up!)")
    ax.plot(steps, gdp_reads, color="#059669", marker="s", markersize=7, linewidth=2.2,
            label="Delta Rule / Gated DeltaProduct (exact overwrite)")

    ax.annotate(f"Piles up to {basic_reads[-1]:.0f}!\n(True = {true_vals[-1]})",
                xy=(10, basic_reads[-1]), xytext=(6.6, basic_reads[-1] - 12),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.5),
                fontsize=10, fontweight="bold", color="#DC2626")

    ax.set_title("Experiment 1: Updating the Same Fact 10 Times in Fixed Memory", fontweight="bold", pad=12)
    ax.set_xlabel("Update Step (Same Key: 'apple count')")
    ax.set_ylabel("Value Read Back From Whiteboard")
    ax.set_xticks(steps)
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "graph1_overwrite.png", dpi=160)
    plt.close(fig)


def run_exp2_heavy_token() -> None:
    """
    A single 'heavy' token updates 3 independent variables simultaneously
    (e.g., closing brace '}' resets scope, variable, and indentation).
    Compare:
      - Gated DeltaNet (1 edit per token, so it can only update 1 slot cleanly
        or average them into 1 combined vector — leaving huge error!)
      - Gated DeltaProduct (3 chained edits per token -> exact 0.000 error on all 3!)
    """
    k1 = np.array([1.0, 0.0, 0.0, 0.0])
    k2 = np.array([0.0, 1.0, 0.0, 0.0])
    k3 = np.array([0.0, 0.0, 1.0, 0.0])
    old_vals = [10.0, 20.0, 30.0]
    new_vals = [2.0, 5.0, 8.0]

    # Setup both boards with the same starting state [10, 20, 30]
    gdn = GatedDeltaNet(d_k=4, d_v=1)
    gdp = GatedDeltaProduct(d_k=4, d_v=1, n_h=3)
    for k, v in zip((k1, k2, k3), old_vals):
        gdn.write(k, np.array([v]))
    gdp.write([k1, k2, k3], [np.array([v]) for v in old_vals])

    # Now ONE single token arrives trying to update all 3 slots to [2, 5, 8].
    # Gated DeltaNet only gets ONE rank-1 edit per token (best it can do is pick 1 slot,
    # or blend them into one combined key). Let's test both:
    # (a) GDN updates Slot 1 only -> Slots 2 & 3 stay stale!
    gdn_one = GatedDeltaNet(d_k=4, d_v=1)
    gdn_one.state = gdn.state.copy()
    gdn_one.write(k1, np.array([new_vals[0]]))
    err_gdn_one = [abs(float(gdn_one.read(k)[0]) - t) for k, t in zip((k1, k2, k3), new_vals)]

    # (b) GDN tries to cram all 3 updates into one combined key vector
    k_mix = (k1 + k2 + k3) / np.sqrt(3.0)
    v_mix = np.array([np.mean(new_vals)])
    gdn_mix = GatedDeltaNet(d_k=4, d_v=1)
    gdn_mix.state = gdn.state.copy()
    gdn_mix.write(k_mix, v_mix)
    err_gdn_mix = [abs(float(gdn_mix.read(k)[0]) - t) for k, t in zip((k1, k2, k3), new_vals)]

    # (c) Mistral 5 Gated DeltaProduct (n_h=3): chains 3 mini-edits on that SAME single token
    gdp.write([k1, k2, k3], [np.array([v]) for v in new_vals])
    err_gdp = [abs(float(gdp.read(k)[0]) - t) for k, t in zip((k1, k2, k3), new_vals)]

    print("\n=== Experiment 2: 1 Heavy Token Updating 3 Slots at Once ===")
    print(f"Gated DeltaNet (1 edit -> Slot 1 only) errors : {[round(e, 2) for e in err_gdn_one]} (avg {np.mean(err_gdn_one):.2f})")
    print(f"Gated DeltaNet (1 edit -> blended key) errors : {[round(e, 2) for e in err_gdn_mix]} (avg {np.mean(err_gdn_mix):.2f})")
    print(f"Gated DeltaProduct (3 chained edits)   errors : {[round(e, 4) for e in err_gdp]} (avg {np.mean(err_gdp):.4f})")

    labels = ["Slot 1\n(10 → 2)", "Slot 2\n(20 → 5)", "Slot 3\n(30 → 8)"]
    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x - w, err_gdn_one, width=w, color="#F59E0B", label="Gated DeltaNet (1 edit: picks Slot 1)")
    ax.bar(x, err_gdn_mix, width=w, color="#DC2626", label="Gated DeltaNet (1 edit: blends all 3)")
    ax.bar(x + w, err_gdp, width=w, color="#059669", label="Gated DeltaProduct (3 chained edits → 0.00 error!)")

    for i, e in enumerate(err_gdn_one):
        ax.text(x[i] - w, e + 0.5, f"{e:.1f}", ha="center", fontsize=9, color="#B45309", fontweight="bold")
    for i, e in enumerate(err_gdn_mix):
        ax.text(x[i], e + 0.5, f"{e:.1f}", ha="center", fontsize=9, color="#B91C1C", fontweight="bold")
    for i, e in enumerate(err_gdp):
        ax.text(x[i] + w, e + 0.5, "0.0", ha="center", fontsize=9, color="#047857", fontweight="bold")

    ax.set_title("Experiment 2: One Token Updating 3 Variables at Once\n(Same Fixed Whiteboard Size)", fontweight="bold", pad=10)
    ax.set_ylabel("Retrieval Error (Lower is Better; 0 = Exact)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(err_gdn_one + err_gdn_mix) + 4)
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "graph2_product_3edits.png", dpi=160)
    plt.close(fig)


def run_exp3_memory_scaling() -> None:
    """Compare KV-cache + state VRAM from 1k -> 1M tokens for 1 user (BF16)."""
    lengths = [1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576]
    labels = ["1K", "4K", "16K", "64K", "256K", "1M"]

    std_gb = [memory_footprint_mb(n, "standard_44l") / 1024.0 for n in lengths]
    swa_gb = [memory_footprint_mb(n, "swa_hybrid_3to1") / 1024.0 for n in lengths]
    nano_gb = [memory_footprint_mb(n, "mistral5_nano") / 1024.0 for n in lengths]

    print("\n=== Experiment 3: Per-User Memory at 1M Context (BF16) ===")
    print(f"Standard 44L (8 KV heads)            : {std_gb[-1]:.2f} GB")
    print(f"3:1 Sliding-Window Hybrid (2 KV)     : {swa_gb[-1]:.2f} GB ({std_gb[-1]/swa_gb[-1]:.1f}x smaller)")
    print(f"Mistral 5 Nano (36 GDP + 8×1-KV MQA) : {nano_gb[-1]:.2f} GB ({std_gb[-1]/nano_gb[-1]:.1f}x smaller!)")

    x = np.arange(len(lengths))
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ax.plot(x, std_gb, color="#DC2626", marker="o", linewidth=2.5,
            label=f"Standard 44L Transformer (8 KV heads) → {std_gb[-1]:.1f} GB at 1M")
    ax.plot(x, swa_gb, color="#2563EB", marker="^", linewidth=2.5,
            label=f"3:1 Sliding-Window Hybrid (2 KV heads) → {swa_gb[-1]:.1f} GB at 1M")
    ax.plot(x, nano_gb, color="#059669", marker="s", linewidth=2.8,
            label=f"Mistral 5 Nano (36 GDP + 8×1-KV MQA) → {nano_gb[-1]:.2f} GB at 1M")

    ax.annotate(f"{std_gb[-1]:.1f} GB\n(exceeds 1× 80GB H100!)",
                xy=(5, std_gb[-1]), xytext=(3.65, std_gb[-1] - 48),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.5),
                fontsize=9.5, fontweight="bold", color="#DC2626")
    ax.annotate(f"Only {nano_gb[-1]:.2f} GB!\n({std_gb[-1]/nano_gb[-1]:.0f}× smaller!)",
                xy=(5, nano_gb[-1]), xytext=(3.65, nano_gb[-1] + 24),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.5),
                fontsize=9.5, fontweight="bold", color="#047857")

    ax.set_title("Experiment 3: Per-User Memory Scaling (1K → 1M Context, BF16)", fontweight="bold", pad=12)
    ax.set_xlabel("Context Length (Tokens)")
    ax.set_ylabel("KV Cache + Recurrent State per User (GB)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "graph3_memory_1m.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    run_exp1_overwrite()
    run_exp2_heavy_token()
    run_exp3_memory_scaling()
    print(f"\nSaved 3 white-background charts to: {OUT_DIR}")
