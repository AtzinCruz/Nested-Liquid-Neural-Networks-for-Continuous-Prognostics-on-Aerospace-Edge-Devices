"""
Generate all paper figures from summary.json and save to paper_overleaf/figures/.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "paper_overleaf" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

with open(ROOT / "runs" / "FD001" / "summary.json") as f:
    S = json.load(f)

MODELS   = ["nested_lnn", "cfc", "lstm", "cnn_lstm"]
LABELS   = ["Nested LNN", "CfC", "LSTM", "CNN-LSTM"]
COLORS   = ["#2166ac", "#f4a582", "#d6604d", "#4dac26"]
EPOCHS   = list(range(1, 51))

# ── style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})

# ─────────────────────────────────────────────────────────────────────────────
# FIG 1  Training loss curves (all models)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
for m, lbl, c in zip(MODELS, LABELS, COLORS):
    loss = S[m]["phase1_history"]["train_loss"]
    ax.plot(EPOCHS, loss, color=c, lw=2, label=lbl)
ax.set_xlabel("Epoch")
ax.set_ylabel("Training Loss (MSE)")
ax.set_title("Phase 1 Training Loss — C-MAPSS FD001")
ax.legend(framealpha=0.8)
ax.set_xlim(1, 50)
fig.tight_layout()
fig.savefig(OUT / "fig_train_loss.pdf")
fig.savefig(OUT / "fig_train_loss.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 2  Validation RMSE curves (all models) — two panels for scale clarity
# ─────────────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# left: all models full scale
for m, lbl, c in zip(MODELS, LABELS, COLORS):
    rmse = S[m]["phase1_history"]["val_rmse"]
    ax1.plot(EPOCHS, rmse, color=c, lw=2, label=lbl)
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Validation RMSE (cycles)")
ax1.set_title("(a) All Models — Full Scale")
ax1.legend(framealpha=0.8); ax1.set_xlim(1, 50)

# right: all models, zoomed into the competitive band
for m, lbl, c in zip(MODELS, LABELS, COLORS):
    rmse = S[m]["phase1_history"]["val_rmse"]
    ax2.plot(EPOCHS, rmse, color=c, lw=2, label=lbl)
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Validation RMSE (cycles)")
ax2.set_title("(b) Zoomed — 10–50 cycles")
ax2.set_ylim(10, 50); ax2.legend(framealpha=0.8); ax2.set_xlim(1, 50)

fig.tight_layout()
fig.savefig(OUT / "fig_val_rmse.pdf")
fig.savefig(OUT / "fig_val_rmse.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 3  Validation R² curves
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
for m, lbl, c in zip(MODELS, LABELS, COLORS):
    r2 = S[m]["phase1_history"]["val_r2"]
    ax.plot(EPOCHS, r2, color=c, lw=2, label=lbl)
ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
ax.axhline(0.8, color="gray", lw=0.8, ls=":", alpha=0.7, label="R²=0.80 threshold")
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation R²")
ax.set_title("Phase 1 Validation R² — C-MAPSS FD001")
ax.legend(framealpha=0.8, fontsize=9); ax.set_xlim(1, 50)
fig.tight_layout()
fig.savefig(OUT / "fig_val_r2.pdf")
fig.savefig(OUT / "fig_val_r2.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 4  RMSE before vs after adaptation (grouped bar)
# ─────────────────────────────────────────────────────────────────────────────
base_rmse = [S[m]["test_base"]["rmse"] for m in MODELS]
post_rmse = [S[m]["test_post"]["rmse"] for m in MODELS]

x = np.arange(len(MODELS))
w = 0.35
fig, ax = plt.subplots(figsize=(8, 4.5))
b1 = ax.bar(x - w/2, base_rmse, w, label="Before adaptation", color=COLORS, alpha=0.9, edgecolor="white")
b2 = ax.bar(x + w/2, post_rmse, w, label="After adaptation",  color=COLORS, alpha=0.5, edgecolor="black", linewidth=1, linestyle="--", hatch="//")
ax.set_xticks(x); ax.set_xticklabels(LABELS)
ax.set_ylabel("Test RMSE (cycles)")
ax.set_title("RMSE Before vs. After Online Adaptation (Phase 2)")
ax.legend(framealpha=0.8)
for bar, v in zip(b1, base_rmse):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
for bar, v in zip(b2, post_rmse):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig_rmse_comparison.pdf")
fig.savefig(OUT / "fig_rmse_comparison.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 5  BWT bar chart
# ─────────────────────────────────────────────────────────────────────────────
bwt = [S[m]["bwt"] for m in MODELS]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(LABELS, bwt, color=COLORS, edgecolor="white", width=0.55)
ax.axhline(0, color="k", lw=1)
ax.set_ylabel("Backward Transfer (cycles, higher is better)")
ax.set_title("Backward Transfer — Catastrophic Forgetting Measure")
for bar, v in zip(bars, bwt):
    yoff = 0.3 if v >= 0 else -1.2
    ax.text(bar.get_x()+bar.get_width()/2, v + yoff, f"{v:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig_bwt.pdf")
fig.savefig(OUT / "fig_bwt.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 6  R² before vs after adaptation
# ─────────────────────────────────────────────────────────────────────────────
base_r2 = [S[m]["test_base"]["r2"] for m in MODELS]
post_r2 = [S[m]["test_post"]["r2"] for m in MODELS]

x = np.arange(len(MODELS))
fig, ax = plt.subplots(figsize=(8, 4.5))
b1 = ax.bar(x - w/2, base_r2, w, label="Before adaptation", color=COLORS, alpha=0.9, edgecolor="white")
b2 = ax.bar(x + w/2, post_r2, w, label="After adaptation",  color=COLORS, alpha=0.5, edgecolor="black", linewidth=1, linestyle="--", hatch="//")
ax.axhline(0.8, color="gray", lw=1, ls=":", label="R²=0.80 threshold")
ax.set_xticks(x); ax.set_xticklabels(LABELS)
ax.set_ylabel("Test R²")
ax.set_title("R² Before vs. After Online Adaptation (Phase 2)")
ax.legend(framealpha=0.8)
for bar, v in zip(b1, base_r2):
    ax.text(bar.get_x()+bar.get_width()/2, max(v,0)+0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
for bar, v in zip(b2, post_r2):
    ax.text(bar.get_x()+bar.get_width()/2, max(v,0)+0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_r2_comparison.pdf")
fig.savefig(OUT / "fig_r2_comparison.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 7  ESP32 inference latency
# ─────────────────────────────────────────────────────────────────────────────
esp_latency = [8.7, 36.0, 87.7, 106.2]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.barh(LABELS[::-1], esp_latency[::-1], color=COLORS[::-1], edgecolor="white", height=0.55)
ax.set_xlabel("Inference Latency (ms)")
ax.set_title("ESP32 @ 240 MHz — Inference Latency (INT8 Weights)")
ax.axvline(100, color="red", lw=1.2, ls="--", alpha=0.7, label="100 ms limit")
ax.legend(fontsize=9)
for bar, v in zip(bars, esp_latency[::-1]):
    ax.text(v + 1.5, bar.get_y()+bar.get_height()/2, f"{v} ms", va="center", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_esp32_latency.pdf")
fig.savefig(OUT / "fig_esp32_latency.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 8  Model size (parameters + INT8 KB)
# ─────────────────────────────────────────────────────────────────────────────
params   = [S[m]["parameters"]["total"] for m in MODELS]
int8_kb  = [S[m]["parameters"]["total"] / 1024 for m in MODELS]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
bars = ax1.bar(LABELS, params, color=COLORS, edgecolor="white", width=0.55)
ax1.set_ylabel("Total Parameters")
ax1.set_title("(a) Parameter Count")
for bar, v in zip(bars, params):
    ax1.text(bar.get_x()+bar.get_width()/2, v+300, f"{v:,}", ha="center", va="bottom", fontsize=9)

bars2 = ax2.bar(LABELS, int8_kb, color=COLORS, edgecolor="white", width=0.55)
ax2.set_ylabel("INT8 Flash Footprint (KB)")
ax2.set_title("(b) INT8 Memory Footprint")
for bar, v in zip(bars2, int8_kb):
    ax2.text(bar.get_x()+bar.get_width()/2, v+0.3, f"{v:.1f} KB", ha="center", va="bottom", fontsize=9)

fig.tight_layout()
fig.savefig(OUT / "fig_model_size.pdf")
fig.savefig(OUT / "fig_model_size.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 9  Efficiency scatter: RMSE (post) vs Parameters
# ─────────────────────────────────────────────────────────────────────────────
# Augment the four base models with the wide Nested variant and the EWC baseline
# (W7) so the log-scale frontier is not visually sparse. The extra two points are
# pulled from the 5-seed dynamics aggregate, which carries params + post-RMSE for
# every model; the four base points keep their single-run summary.json values.
with open(ROOT / "runs_dynamics" / "FD001" / "dynamics_agg.json") as f:
    _DYN = json.load(f)
def _dyn_pts(name):
    p = _DYN[name]["parameters"]
    return (p["total"] if isinstance(p, dict) else p, _DYN[name]["rmse_post_mean"])

fig, ax = plt.subplots(figsize=(7, 5))
for m, lbl, c, pr, po in zip(MODELS, LABELS, COLORS,
                               [S[m]["parameters"]["total"] for m in MODELS],
                               post_rmse):
    ax.scatter(pr, po, color=c, s=120, zorder=5)
    ax.annotate(lbl, (pr, po), textcoords="offset points", xytext=(8, 4), fontsize=10)

# Extra frontier points: Nested LNN (wide) and EWC.
for name, lbl, c, mk in [("nested_lnn_wide", "Nested LNN (wide)", "#5aae61", "D"),
                         ("ewc", "EWC", "#9970ab", "s")]:
    pr, po = _dyn_pts(name)
    ax.scatter(pr, po, color=c, s=110, marker=mk, zorder=5, edgecolor="white")
    ax.annotate(lbl, (pr, po), textcoords="offset points", xytext=(8, 4), fontsize=10)

ax.set_xscale("log")
ax.set_xlabel("Parameter Count (log scale)")
ax.set_ylabel("Post-Adaptation RMSE (cycles)")
ax.set_title("Efficiency Trade-off: Parameters vs. Post-Adaptation RMSE")
# draw arrow from LSTM to Nested LNN showing forgetting dimension
ax.annotate("", xy=(S["nested_lnn"]["parameters"]["total"], S["nested_lnn"]["test_post"]["rmse"]),
            xytext=(S["lstm"]["parameters"]["total"], S["lstm"]["test_post"]["rmse"]),
            arrowprops=dict(arrowstyle="->", color="gray", lw=1.5, linestyle="dashed"))
ax.text(8000, 40, "↑ smaller &\n   stable", fontsize=9, color="#2166ac", style="italic")
fig.tight_layout()
fig.savefig(OUT / "fig_efficiency.pdf")
fig.savefig(OUT / "fig_efficiency.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 10  Radar / spider chart — multi-criteria comparison
# ─────────────────────────────────────────────────────────────────────────────
from matplotlib.patches import FancyArrowPatch

categories = ["Accuracy\n(1/RMSE base)", "Stability\n(1+BWT/20)",
              "Efficiency\n(1/params norm)", "ESP32 Speed\n(1/latency norm)",
              "Memory\n(1/INT8 KB)"]
N = len(categories)

# normalise each axis to [0.08, 1] so the worst model on an axis is not pinned
# to radius 0 (which previously collapsed CfC onto the centre and made it look
# missing from the chart, W7). The floor keeps every polygon visible while
# preserving the ordering.
def norm(vals, floor=0.08):
    arr = np.array(vals, dtype=float)
    mn, mx = arr.min(), arr.max()
    z = (arr - mn) / (mx - mn + 1e-9)
    return floor + (1 - floor) * z

acc   = norm([1/v for v in [S[m]["test_base"]["rmse"] for m in MODELS]])
stab  = norm([1 + S[m]["bwt"]/20 for m in MODELS])
eff   = norm([1/S[m]["parameters"]["total"] for m in MODELS])
speed = norm([1/v for v in esp_latency])
mem   = norm([1/(S[m]["parameters"]["total"]/1024) for m in MODELS])

angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=10)

for i, (m, lbl, c) in enumerate(zip(MODELS, LABELS, COLORS)):
    vals = [acc[i], stab[i], eff[i], speed[i], mem[i]]
    vals += vals[:1]
    ax.plot(angles, vals, color=c, lw=2, marker="o", markersize=4, label=lbl)
    ax.fill(angles, vals, color=c, alpha=0.10)

ax.set_ylim(0, 1)
ax.set_title("Multi-criteria Comparison\n(all axes: higher = better)", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), framealpha=0.8)
fig.tight_layout()
fig.savefig(OUT / "fig_radar.pdf")
fig.savefig(OUT / "fig_radar.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 11  RMSE degradation ratio (post/base) — forgetting magnitude
# ─────────────────────────────────────────────────────────────────────────────
ratio = [S[m]["test_post"]["rmse"] / S[m]["test_base"]["rmse"] for m in MODELS]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(LABELS, ratio, color=COLORS, edgecolor="white", width=0.55)
ax.axhline(1.0, color="green", lw=1.5, ls="--", label="No degradation (ratio=1)")
ax.set_ylabel("RMSE Ratio (Post / Base)")
ax.set_title("RMSE Degradation Ratio After Online Adaptation")
ax.legend(framealpha=0.8)
for bar, v in zip(bars, ratio):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.01, f"×{v:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig_rmse_ratio.pdf")
fig.savefig(OUT / "fig_rmse_ratio.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 12  Combined dashboard: 4-panel summary
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 10))
gs  = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

# top-left: val RMSE baselines zoom
ax = fig.add_subplot(gs[0, 0])
for m, lbl, c in zip(MODELS[1:], LABELS[1:], COLORS[1:]):
    ax.plot(EPOCHS, S[m]["phase1_history"]["val_rmse"], color=c, lw=2, label=lbl)
ax.set_xlabel("Epoch"); ax.set_ylabel("Val RMSE (cycles)")
ax.set_title("(a) Validation RMSE (Baselines)"); ax.legend(fontsize=9); ax.set_xlim(1,50); ax.set_ylim(10,50)

# top-right: RMSE base vs post
ax2 = fig.add_subplot(gs[0, 1])
x   = np.arange(len(MODELS)); w2 = 0.35
ax2.bar(x - w2/2, base_rmse, w2, color=COLORS, alpha=0.9, label="Before", edgecolor="white")
ax2.bar(x + w2/2, post_rmse, w2, color=COLORS, alpha=0.5, label="After",  edgecolor="black", hatch="//")
ax2.set_xticks(x); ax2.set_xticklabels(LABELS, fontsize=9)
ax2.set_ylabel("RMSE (cycles)"); ax2.set_title("(b) RMSE Before/After Adaptation")
ax2.legend(fontsize=9)

# bottom-left: BWT
ax3 = fig.add_subplot(gs[1, 0])
bars3 = ax3.bar(LABELS, bwt, color=COLORS, edgecolor="white", width=0.55)
ax3.axhline(0, color="k", lw=1)
ax3.set_ylabel("BWT (cycles)"); ax3.set_title("(c) Backward Transfer")
for bar, v in zip(bars3, bwt):
    yoff = 0.3 if v >= 0 else -1.2
    ax3.text(bar.get_x()+bar.get_width()/2, v+yoff, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")

# bottom-right: ESP32 latency
ax4 = fig.add_subplot(gs[1, 1])
bars4 = ax4.barh(LABELS[::-1], esp_latency[::-1], color=COLORS[::-1], edgecolor="white", height=0.55)
ax4.set_xlabel("Latency (ms)"); ax4.set_title("(d) ESP32 Inference Latency")
ax4.axvline(100, color="red", lw=1.2, ls="--", alpha=0.7)
for bar, v in zip(bars4, esp_latency[::-1]):
    ax4.text(v+1, bar.get_y()+bar.get_height()/2, f"{v} ms", va="center", fontsize=9)

fig.suptitle("Nested LNN vs. Baselines — C-MAPSS FD001 Summary", fontsize=14, fontweight="bold")
fig.savefig(OUT / "fig_dashboard.pdf")
fig.savefig(OUT / "fig_dashboard.png")
plt.close()

print("All figures saved to", OUT)
for f in sorted(OUT.glob("*.png")):
    print(" ", f.name)
