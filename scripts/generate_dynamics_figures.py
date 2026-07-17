"""
Generate the new forgetting-dynamics figures for the paper upgrade.

Consumes:
    runs_dynamics/<SUBSET>/dynamics_agg.json   (per-dataset, multi-seed)
    runs_dynamics/severity_sweep.json          (FD001 amplitude sweep)

Produces (in paper_overleaf/figures/):
    fig_forgetting_onset      per-epoch clean-test RMSE during Phase 2 (FD001)
    fig_plasticity_stability  anomaly-task RMSE (learns) vs clean RMSE (forgets)
    fig_severity_sweep        forgetting magnitude vs anomaly severity
    fig_multiseed_bwt         BWT with seed error bars
    fig_capacity_ablation     nested vs nested-wide: accuracy gap closed, BWT kept
    fig_cross_dataset         post-RMSE & BWT across FD001-FD004
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs_dynamics"
OUT = ROOT / "paper_overleaf" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Model display config (order matters for legends).
MODELS = ["nested_lnn", "nested_lnn_wide", "cfc", "lstm", "cnn_lstm", "ewc"]
LABELS = {
    "nested_lnn": "Nested LNN", "nested_lnn_wide": "Nested LNN (wide)",
    "cfc": "CfC", "lstm": "LSTM", "cnn_lstm": "CNN-LSTM", "ewc": "LSTM+EWC",
}
COLORS = {
    "nested_lnn": "#2166ac", "nested_lnn_wide": "#5aa0d6", "cfc": "#f4a582",
    "lstm": "#d6604d", "cnn_lstm": "#4dac26", "ewc": "#9970ab",
}

plt.rcParams.update({
    "font.family": "serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
})


def load(subset):
    p = RUNS / subset / "dynamics_agg.json"
    return json.load(open(p)) if p.exists() else None


def present(agg):
    return [m for m in MODELS if m in agg]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("  wrote", name)


# ─────────────────────────────────────────────────────────────────────────────
# FIG A  Forgetting-onset curves (FD001): clean-test RMSE per Phase-2 epoch
# ─────────────────────────────────────────────────────────────────────────────
agg = load("FD001")
if agg:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for m in present(agg):
        mean = np.array(agg[m]["clean_rmse_mean"])
        std = np.array(agg[m]["clean_rmse_std"])
        ep = np.arange(len(mean))
        ax.plot(ep, mean, color=COLORS[m], lw=2, marker="o", ms=3, label=LABELS[m])
        ax.fill_between(ep, mean - std, mean + std, color=COLORS[m], alpha=0.15)
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("Phase-2 adaptation epoch")
    ax.set_ylabel("Clean-test RMSE (cycles)")
    ax.set_title("Onset of Catastrophic Forgetting during Online Adaptation (FD001)")
    ax.legend(fontsize=9, ncol=2, framealpha=0.85)
    fig.tight_layout()
    save(fig, "fig_forgetting_onset")

    # ─────────────────────────────────────────────────────────────────────────
    # FIG B  Plasticity vs stability: anomaly RMSE (down=learning) & clean RMSE
    # ─────────────────────────────────────────────────────────────────────────
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.5))
    for m in present(agg):
        ep = np.arange(len(agg[m]["anomaly_rmse_mean"]))
        axL.plot(ep, agg[m]["anomaly_rmse_mean"], color=COLORS[m], lw=2,
                 marker="s", ms=3, label=LABELS[m])
        axR.plot(ep, agg[m]["clean_rmse_mean"], color=COLORS[m], lw=2,
                 marker="o", ms=3, label=LABELS[m])
    axL.set_xlabel("Phase-2 epoch"); axL.set_ylabel("Anomaly-task RMSE (cycles)")
    axL.set_title("(a) Plasticity — learning the new fault (lower = better)")
    axL.legend(fontsize=8, ncol=2)
    axR.set_xlabel("Phase-2 epoch"); axR.set_ylabel("Clean-test RMSE (cycles)")
    axR.set_title("(b) Stability — retaining the original task (flat = better)")
    axR.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save(fig, "fig_plasticity_stability")

    # ─────────────────────────────────────────────────────────────────────────
    # FIG D  Multi-seed BWT with error bars
    # ─────────────────────────────────────────────────────────────────────────
    ms = present(agg)
    means = [agg[m]["bwt_mean"] for m in ms]
    stds = [agg[m]["bwt_std"] for m in ms]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar([LABELS[m] for m in ms], means, yerr=stds, capsize=5,
                  color=[COLORS[m] for m in ms], edgecolor="white")
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("Backward Transfer (cycles, ↑ better)")
    ax.set_title(f"Backward Transfer across {agg[ms[0]]['n_seeds']} seeds (FD001)")
    ax.tick_params(axis="x", labelrotation=15)
    for b, v, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.4 if v >= 0 else -1.5),
                f"{v:.1f}", ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_multiseed_bwt")

    # ─────────────────────────────────────────────────────────────────────────
    # FIG E  Capacity ablation: nested vs nested-wide
    # ─────────────────────────────────────────────────────────────────────────
    if "nested_lnn" in agg and "nested_lnn_wide" in agg:
        pair = ["nested_lnn", "nested_lnn_wide", "lstm"]
        pair = [m for m in pair if m in agg]
        x = np.arange(len(pair))
        base = [agg[m]["rmse_base_mean"] for m in pair]
        post = [agg[m]["rmse_post_mean"] for m in pair]
        bwt = [agg[m]["bwt_mean"] for m in pair]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
        w = 0.35
        a1.bar(x - w / 2, base, w, label="Offline (base)",
               color=[COLORS[m] for m in pair], alpha=0.9, edgecolor="white")
        a1.bar(x + w / 2, post, w, label="Post-adaptation",
               color=[COLORS[m] for m in pair], alpha=0.5, edgecolor="black", hatch="//")
        a1.set_xticks(x); a1.set_xticklabels([LABELS[m] for m in pair], fontsize=9)
        a1.set_ylabel("Test RMSE (cycles)")
        a1.set_title("(a) Capacity ablation — accuracy")
        a1.legend(fontsize=9)
        b2 = a2.bar([LABELS[m] for m in pair], bwt,
                    color=[COLORS[m] for m in pair], edgecolor="white")
        a2.axhline(0, color="k", lw=1)
        a2.set_ylabel("BWT (cycles)")
        a2.set_title("(b) Forgetting preserved at higher capacity")
        a2.tick_params(axis="x", labelrotation=10)
        for b, v in zip(b2, bwt):
            a2.text(b.get_x() + b.get_width() / 2, v + (0.3 if v >= 0 else -1.5),
                    f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")
        fig.tight_layout()
        save(fig, "fig_capacity_ablation")


# ─────────────────────────────────────────────────────────────────────────────
# FIG C  Severity sweep: forgetting vs anomaly amplitude
# ─────────────────────────────────────────────────────────────────────────────
sweep_path = RUNS / "severity_sweep.json"
if sweep_path.exists():
    sweep = json.load(open(sweep_path))
    amps = sorted(float(k) for k in sweep.keys())
    keys = [f"{a:.2f}" for a in amps]
    sweep_models = [m for m in MODELS if m in sweep[keys[0]]]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for m in sweep_models:
        post = [sweep[k][m]["rmse_post_mean"] for k in keys]
        bwt = [sweep[k][m]["bwt_mean"] for k in keys]
        a1.plot(amps, post, color=COLORS[m], lw=2, marker="o", ms=4, label=LABELS[m])
        a2.plot(amps, bwt, color=COLORS[m], lw=2, marker="s", ms=4, label=LABELS[m])
    a1.set_xlabel("Anomaly severity (sensor amplification ×)")
    a1.set_ylabel("Post-adaptation clean RMSE (cycles)")
    a1.set_title("(a) Forgetting grows with anomaly severity")
    a1.legend(fontsize=8, ncol=2)
    a2.axhline(0, color="k", lw=1)
    a2.set_xlabel("Anomaly severity (sensor amplification ×)")
    a2.set_ylabel("BWT (cycles)")
    a2.set_title("(b) Nested LNN BWT invariant to severity")
    a2.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save(fig, "fig_severity_sweep")


# ─────────────────────────────────────────────────────────────────────────────
# FIG F  Cross-dataset: post-RMSE & BWT across FD001-FD004
# ─────────────────────────────────────────────────────────────────────────────
subsets = [s for s in ["FD001", "FD002", "FD003", "FD004"] if load(s)]
if len(subsets) >= 2:
    aggs = {s: load(s) for s in subsets}
    common = [m for m in MODELS if all(m in aggs[s] for s in subsets)]
    x = np.arange(len(subsets))
    w = 0.8 / max(1, len(common))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, m in enumerate(common):
        post = [aggs[s][m]["rmse_post_mean"] for s in subsets]
        post_e = [aggs[s][m]["rmse_post_std"] for s in subsets]
        bwt = [aggs[s][m]["bwt_mean"] for s in subsets]
        bwt_e = [aggs[s][m]["bwt_std"] for s in subsets]
        off = (i - (len(common) - 1) / 2) * w
        a1.bar(x + off, post, w, yerr=post_e, capsize=2,
               color=COLORS[m], label=LABELS[m], edgecolor="white")
        a2.bar(x + off, bwt, w, yerr=bwt_e, capsize=2,
               color=COLORS[m], label=LABELS[m], edgecolor="white")
    a1.set_xticks(x); a1.set_xticklabels(subsets)
    a1.set_ylabel("Post-adaptation RMSE (cycles)")
    a1.set_title("(a) Post-adaptation accuracy across datasets")
    a1.legend(fontsize=8, ncol=2)
    a2.set_xticks(x); a2.set_xticklabels(subsets)
    a2.axhline(0, color="k", lw=1)
    a2.set_ylabel("BWT (cycles)")
    a2.set_title("(b) Forgetting across datasets")
    a2.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save(fig, "fig_cross_dataset")

# ─────────────────────────────────────────────────────────────────────────────
# FIG G  W1 width Pareto frontier: NCP width vs accuracy, with BWT preserved
# ─────────────────────────────────────────────────────────────────────────────
ws_path = RUNS / "FD001" / "width_sweep_agg.json"
if ws_path.exists():
    ws = json.load(open(ws_path))
    order = sorted(ws.values(), key=lambda v: v["inter"])
    params = [v["parameters"] for v in order]
    rmse = [v["rmse_base_mean"] for v in order]
    rmse_e = [v["rmse_base_std"] for v in order]
    bwt = [v["bwt_mean"] for v in order]
    inters = [v["inter"] for v in order]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    # (a) Pareto: RMSE vs params (log-x), labelled by NCP width.
    a1.errorbar(params, rmse, yerr=rmse_e, fmt="o-", color="#2166ac",
                lw=2, ms=7, capsize=3, zorder=5)
    for p, r, it in zip(params, rmse, inters):
        a1.annotate(f"inter={it}", (p, r), textcoords="offset points",
                    xytext=(6, 6), fontsize=9)
    # LSTM reference line (competitive RMSE band).
    a1.axhline(13.5, color="#d6604d", ls="--", lw=1.5)
    a1.text(params[0], 15.5, "LSTM (13.5)", color="#d6604d", fontsize=9)
    a1.set_xscale("log")
    a1.set_xlabel("Parameter count (log scale)")
    a1.set_ylabel("Offline test RMSE (cycles)")
    a1.set_title("(a) Width Pareto frontier")
    # (b) BWT stays 0 across the whole frontier.
    b = a2.bar([str(i) for i in inters], bwt, color="#2166ac", edgecolor="white")
    a2.axhline(0, color="k", lw=1)
    a2.set_ylim(min(-1.0, min(bwt) - 0.5), max(1.0, max(bwt) + 0.5))
    a2.set_xlabel("NCP inter width")
    a2.set_ylabel("BWT (cycles)")
    a2.set_title("(b) $\\mathrm{BWT}=0$ preserved at every width")
    for bar, v in zip(b, bwt):
        a2.text(bar.get_x() + bar.get_width() / 2, 0.1, f"{v:.2f}",
                ha="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_width_pareto")
else:
    print("  (width_sweep_agg.json not found -- skipping fig_width_pareto)")

print("Dynamics figures done ->", OUT)
