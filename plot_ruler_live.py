"""Generate clean white-background chart of live A100 RULER results (4K -> 16K -> 32K)."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).parent / "charts"
OUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linestyle": "--",
    "font.size": 11,
})

ctx_labels = ["4K\n(~4,000 toks)", "16K\n(~15,700 toks)", "32K\n(~31,200 toks)"]
x = np.arange(len(ctx_labels))

# Exact live averages from Cell 11 on NVIDIA A100-SXM4-40GB
prefill_tps = [1825.9, 1888.3, 1845.9]
decode_tps = [92.65, 90.25, 87.45]
acc_pct = [100.0, 100.0, 100.0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))

# Left panel: Decode speed stays nearly flat across 8x context growth!
bars = ax1.bar(x, decode_tps, width=0.48, color=["#059669", "#10B981", "#34D399"], edgecolor="#065F46", linewidth=1.2)
for i, v in enumerate(decode_tps):
    ax1.text(i, v + 2.5, f"{v:.1f} t/s\n(100% acc)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#065F46")
ax1.set_title("Decode Speed vs. Context Length (8× Growth)", fontweight="bold", pad=10)
ax1.set_ylabel("Decode Throughput (tokens / sec)")
ax1.set_xticks(x)
ax1.set_xticklabels(ctx_labels)
ax1.set_ylim(0, 118)
ax1.annotate("Only -5.6% slower\nat 8× context!", xy=(2, 87.45), xytext=(0.95, 52),
             arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.6),
             fontsize=9.5, fontweight="bold", color="#065F46",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#059669"))

# Right panel: Prefill speed stays completely flat!
ax2.plot(x, prefill_tps, color="#2563EB", marker="o", markersize=9, linewidth=2.6, label="Live Prefill Speed (t/s)")
for i, v in enumerate(prefill_tps):
    ax2.text(i, v + 65, f"{v:,.0f} t/s", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1D4ED8")
ax2.set_title("Prefill Speed vs. Context Length (Linear!)", fontweight="bold", pad=10)
ax2.set_ylabel("Prefill Throughput (tokens / sec)")
ax2.set_xticks(x)
ax2.set_xticklabels(ctx_labels)
ax2.set_ylim(0, 2300)
ax2.annotate("Flat ~1,850 t/s!\n(No O(N²) slowdown)", xy=(2, 1845.9), xytext=(0.65, 1100),
             arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.6),
             fontsize=9.5, fontweight="bold", color="#1D4ED8",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#2563EB"))

fig.suptitle("Live A100-40GB RULER Benchmark: Mistral 5 Nano (95.2B, IQ2_XXS) — 12/12 (100%)", fontweight="bold", fontsize=12.5, y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR / "graph5_ruler_live.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("Saved:", OUT_DIR / "graph5_ruler_live.png")
