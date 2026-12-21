"""Generate clean white-background chart of live A100 MTP Speculative Decoding results."""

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

tasks = ["Code (Python)", "Math (Reasoning)", "Creative Prose"]
x = np.arange(len(tasks))
w = 0.25

# Exact live A100-40GB measurements
base_tps = [98.52, 99.64, 99.84]
mtp2_tps = [132.56, 126.55, 118.74]
mtp4_tps = [118.27, 113.70, 94.26]

mtp2_acc = [72.6, 66.5, 58.3]
mtp4_acc = [50.3, 45.0, 31.8]

fig, ax = plt.subplots(figsize=(9.5, 5.1))
b0 = ax.bar(x - w, base_tps, width=w, color="#6B7280", label="Baseline — MTP OFF (26.1 GB VRAM)")
b1 = ax.bar(x, mtp2_tps, width=w, color="#059669", label="MTP ON, n=2 (28.7 GB VRAM) → Sweet Spot!")
b2 = ax.bar(x + w, mtp4_tps, width=w, color="#F59E0B", label="MTP ON, n=4 (28.7 GB VRAM) → Over-drafting")

for i in range(len(tasks)):
    ax.text(x[i] - w, base_tps[i] + 2, f"{base_tps[i]:.1f}", ha="center", va="bottom",
            fontsize=9, fontweight="bold", color="#374151")
    sp2 = mtp2_tps[i] / base_tps[i]
    ax.text(x[i], mtp2_tps[i] + 2, f"{mtp2_tps[i]:.1f}\n({sp2:.2f}× | {mtp2_acc[i]:.0f}%)",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#047857")
    sp4 = mtp4_tps[i] / base_tps[i]
    ax.text(x[i] + w, mtp4_tps[i] + 2, f"{mtp4_tps[i]:.1f}\n({sp4:.2f}× | {mtp4_acc[i]:.0f}%)",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#B45309")

ax.set_title("Live A100-40GB: Mistral 5 Nano (95.2B) Built-In MTP Speculative Decoding", fontweight="bold", pad=12)
ax.set_ylabel("Decode Throughput (tokens / sec)")
ax.set_xticks(x)
ax.set_xticklabels(tasks)
ax.set_ylim(0, 182)
ax.legend(loc="upper right", frameon=True, facecolor="white", ncol=1)
fig.tight_layout()
fig.savefig(OUT_DIR / "graph6_mtp_live.png", dpi=160)
plt.close(fig)
print("Saved:", OUT_DIR / "graph6_mtp_live.png")
