"""
Generate the Elsevier graphical abstract (single landscape image, ~13x5 cm)
from the saved 5-seed dynamics results. Left panel: forgetting-onset curves
(clean-test RMSE during Phase-2 adaptation); right panel: final Backward
Transfer. Saves to paper_overleaf/figures/graphical_abstract.{pdf,png}.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper_overleaf" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

with open(ROOT / "runs_dynamics" / "FD001" / "dynamics_agg.json") as f:
    D = json.load(f)

MODELS = ["nested_lnn", "cfc", "lstm", "cnn_lstm", "ewc"]
LABELS = ["Nested LNN (ours)", "CfC", "LSTM", "CNN-LSTM", "EWC"]
COLORS = ["#2166ac", "#f4a582", "#d6604d", "#4dac26", "#9970ab"]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 300,
})

# Elsevier GA recommended size: 13 cm wide x 5 cm high.
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13 / 2.54, 5 / 2.54), gridspec_kw={"width_ratios": [1.4, 1]}
)

# Left: clean-test RMSE across Phase-2 adaptation epochs (forgetting onset).
for m, lbl, c in zip(MODELS, LABELS, COLORS):
    curve = D[m]["clean_rmse_mean"]
    std = np.array(D[m]["clean_rmse_std"])
    x = np.arange(len(curve))
    lw = 2.0 if m == "nested_lnn" else 1.2
    ax1.plot(x, curve, color=c, lw=lw, label=lbl)
    ax1.fill_between(x, np.array(curve) - std, np.array(curve) + std,
                     color=c, alpha=0.15)
ax1.set_xlabel("Online adaptation epoch", fontsize=8)
ax1.set_ylabel("Certified-task RMSE (cycles)", fontsize=8)
ax1.set_title("Online adaptation corrupts the certified task\n"
              "— unless forgetting is bounded by construction", fontsize=8)
ax1.tick_params(labelsize=7)
ax1.legend(fontsize=6, loc="lower right", framealpha=0.9)
ax1.annotate("frozen Level-0 base: BWT $\\approx$ 0", xy=(2.5, 54.7),
             xytext=(0.5, 46), fontsize=7, color="#2166ac",
             arrowprops=dict(arrowstyle="->", color="#2166ac", lw=1))

# Right: final Backward Transfer per model.
bwts = [D[m]["bwt_mean"] for m in MODELS]
errs = [D[m]["bwt_std"] for m in MODELS]
ypos = np.arange(len(MODELS))[::-1]
ax2.barh(ypos, bwts, xerr=errs, color=COLORS, alpha=0.85,
         error_kw=dict(lw=0.8, capsize=2))
ax2.axvline(0, color="black", lw=0.8)
ax2.set_yticks(ypos)
ax2.set_yticklabels(LABELS, fontsize=7)
ax2.set_xlabel("Backward Transfer (0 = no forgetting)", fontsize=8)
ax2.set_title("Level-0 frozen in Flash, Level-1 in SRAM\n"
              "$|\\mathrm{BWT}| \\leq s|g|$, validated on ESP32", fontsize=8)
ax2.tick_params(labelsize=7)
ax2.text(-0.4, ypos[0], "0.00 $\\pm$ 0.00", va="center", ha="right",
         fontsize=7, color="#2166ac", fontweight="bold")

fig.tight_layout(pad=0.5)
fig.savefig(OUT / "graphical_abstract.pdf", bbox_inches="tight")
fig.savefig(OUT / "graphical_abstract.png", bbox_inches="tight")
print(f"Wrote {OUT / 'graphical_abstract.pdf'} and .png")
