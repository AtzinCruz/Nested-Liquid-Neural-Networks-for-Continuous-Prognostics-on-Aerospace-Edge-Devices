"""Generate the UQ figure: reliability/calibration curve + interval illustration."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

UQ = ROOT / "runs_dynamics" / "UQ"
agg = json.loads((UQ / "uq_agg.json").read_text())
raw = np.load(UQ / "uq_raw.npz")

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4.0))

# --- (a) reliability diagram, CLEAN test -------------------------------------
ax0.plot([0, 1], [0, 1], "k--", lw=1, label="ideal")
for r, c in zip(agg, ["#1f77b4", "#d62728"]):
    cmae = float(np.mean(np.abs(np.array(r["emp_clean"]) - np.array(r["nominal"]))))
    ax0.plot(r["nominal"], r["emp_clean"], "-o", ms=3, color=c,
             label=f"{r['model']} (cal-MAE {cmae:.3f})")
ax0.set_xlabel("Nominal coverage"); ax0.set_ylabel("Empirical coverage")
ax0.set_title("(a) Reliability diagram, clean test")
ax0.legend(fontsize=8, loc="upper left"); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1)
ax0.grid(alpha=0.3)

# --- (b) reliability diagram, ANOMALY stream (calibration under shift) --------
ax1.plot([0, 1], [0, 1], "k--", lw=1, label="ideal")
for r, c in zip(agg, ["#1f77b4", "#d62728"]):
    cmae = float(np.mean(np.abs(np.array(r["emp_anom"]) - np.array(r["nominal"]))))
    ax1.plot(r["nominal"], r["emp_anom"], "-o", ms=3, color=c,
             label=f"{r['model']} (cal-MAE {cmae:.3f})")
ax1.set_xlabel("Nominal coverage"); ax1.set_ylabel("Empirical coverage")
ax1.set_title("(b) Reliability diagram, anomaly stream")
ax1.legend(fontsize=8, loc="upper left"); ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
ax1.grid(alpha=0.3)

plt.tight_layout()
out = ROOT / "paper_overleaf" / "figures" / "fig_uq.pdf"
plt.savefig(out, bbox_inches="tight"); plt.savefig(str(out).replace(".pdf", ".png"), dpi=130, bbox_inches="tight")
print("wrote", out)
