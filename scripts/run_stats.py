"""Reproduce the statistical claims of the paper's 'Statistical significance'
paragraph from the saved multi-seed dynamics results (no training required).

Reads runs_dynamics/<subset>/dynamics_raw.json and reports:
  * per-model 95% confidence intervals (Student's t, n seeds) on Backward
    Transfer,
  * a paired t-test and Wilcoxon signed-rank test on BWT, Nested-LNN vs. each
    fine-tuned baseline (paired by seed),
  * the read-out-head plasticity gain (anomaly-task RMSE, first vs. last
    Phase-2 epoch) with its paired t-test.

Usage:
    python scripts/run_stats.py --run-dir runs_dynamics/FD001
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats


def _by_model(raw):
    out = {}
    for rec in raw:
        out.setdefault(rec["model"], []).append(rec)
    for recs in out.values():
        recs.sort(key=lambda r: r["seed"])
    return out


def ci95(values):
    """Mean and 95% CI half-width (Student's t) of a per-seed sample."""
    v = np.asarray(values, dtype=np.float64)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), half


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", default="runs_dynamics/FD001")
    p.add_argument("--out", default=None,
                   help="Output JSON path (default: <run-dir>/stats.json)")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    raw = json.loads((run_dir / "dynamics_raw.json").read_text())
    models = _by_model(raw)
    results = {"n_seeds": len(next(iter(models.values())))}

    print(f"== 95% CI on BWT (Student's t, n={results['n_seeds']} seeds) ==")
    results["bwt_ci95"] = {}
    for name, recs in models.items():
        mean, half = ci95([r["bwt"] for r in recs])
        results["bwt_ci95"][name] = {"mean": mean, "ci95_half": half}
        print(f"  {name:<22s} {mean:+8.2f} +/- {half:.2f}")

    print("\n== Paired tests on BWT: nested_lnn vs. baseline (paired by seed) ==")
    nested_bwt = np.array([r["bwt"] for r in models["nested_lnn"]])
    results["paired_bwt"] = {}
    for name in ("lstm", "cfc", "cnn_lstm", "ewc", "mir", "hat"):
        if name not in models:
            continue
        base_bwt = np.array([r["bwt"] for r in models[name]])
        t_p = stats.ttest_rel(nested_bwt, base_bwt).pvalue
        w_p = stats.wilcoxon(nested_bwt, base_bwt).pvalue
        results["paired_bwt"][name] = {"ttest_p": t_p, "wilcoxon_p": w_p}
        print(f"  vs {name:<10s} t-test p = {t_p:.2e}   Wilcoxon p = {w_p:.4f}")

    print("\n== Read-out-head plasticity: anomaly RMSE, epoch 0 -> final ==")
    results["plasticity"] = {}
    for name in ("nested_lnn", "nested_lnn_tauonly"):
        first = np.array([r["trajectory"][0]["anomaly_rmse"] for r in models[name]])
        last = np.array([r["trajectory"][-1]["anomaly_rmse"] for r in models[name]])
        t_p = stats.ttest_rel(first, last).pvalue
        gain = 100.0 * (first.mean() - last.mean()) / first.mean()
        results["plasticity"][name] = {
            "anom_rmse_first": first.mean(), "anom_rmse_last": last.mean(),
            "gain_pct": gain, "ttest_p": t_p,
        }
        print(f"  {name:<22s} {first.mean():.1f} -> {last.mean():.1f} cycles "
              f"({gain:+.1f}%)   paired t-test p = {t_p:.2e}")

    out = Path(args.out) if args.out else run_dir / "stats.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
