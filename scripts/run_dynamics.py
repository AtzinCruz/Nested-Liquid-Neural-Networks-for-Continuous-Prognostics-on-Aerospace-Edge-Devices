"""
Forgetting-dynamics experiment driver (paper upgrade).

Beyond the static before/after snapshot in run_experiment.py, this script
captures the *dynamics* of catastrophic forgetting and answers the questions a
reviewer asks of the Nested LNN result:

  1. WHERE do the baselines start to forget?
        -> Per-epoch clean-test RMSE during Phase 2 (forgetting-onset curves).
  2. Does the frozen Nested LNN actually LEARN the new fault, or is BWT=0 just
     a frozen-output tautology?
        -> Per-epoch performance on the anomaly task itself (plasticity).
  3. How does forgetting scale with anomaly severity?
        -> Severity sweep over the perturbation amplification factor.
  4. Are the results stable across seeds and datasets?
        -> Multi-seed runs on FD001-FD004 with mean/std aggregation.
  5. Can a wider Nested LNN close the offline-accuracy gap while keeping BWT=0?
        -> 'nested_lnn_wide' capacity ablation (inter=64, command=32).

All experiments are pure PyTorch; no ESP32 required.

Usage:
    python scripts/run_dynamics.py --subsets FD001 FD002 FD003 FD004 \
        --seeds 0 1 2 3 4 --epochs 50 --phase2-epochs 12 \
        --out-dir runs_dynamics
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CMAPSSDataset, load_cmapss, perturb_phase2
from models import DeltaGradientDescent, NestedLNN, build_model
from utils import (
    compute_fisher,
    count_parameters,
    evaluate,
    phm_score,
    rmse,
    r2,
    set_seed,
    train_offline,
    train_phase2_ewc,
    train_phase2_hat,
    train_phase2_mir,
    train_phase2_tracked,
)

# Models compared. The continual-learning baselines (ewc/mir/hat) all share the
# LSTM backbone but use different Phase-2 strategies. 'nested_lnn' now carries
# the Level-1 read-out head; 'nested_lnn_tauonly' is the pre-redesign ablation.
DEFAULT_MODELS = [
    "nested_lnn", "nested_lnn_tauonly", "nested_lnn_wide",
    "cfc", "lstm", "cnn_lstm", "ewc", "mir", "hat",
]
# Backbone resolution for the strategy-only baselines.
_CL_BACKBONE = {"ewc": "lstm", "mir": "lstm", "hat": "lstm"}


def make_loaders(bundle, batch_size):
    return (
        DataLoader(CMAPSSDataset(bundle["X_train"], bundle["y_train"]),
                   batch_size=batch_size, shuffle=True),
        DataLoader(CMAPSSDataset(bundle["X_val"], bundle["y_val"]),
                   batch_size=batch_size, shuffle=False),
        DataLoader(CMAPSSDataset(bundle["X_test"], bundle["y_test"]),
                   batch_size=batch_size, shuffle=False),
    )


def _eval_with(m, loader, device, adapt_tau):
    """Evaluate, forcing the Nested LNN adaptive pathway on/off explicitly.

    Crucial for the plasticity measurement: the anomaly task must be evaluated
    with adapt_tau=True so the Level-1 read-out head is active, while the clean
    task uses adapt_tau=False to measure the frozen Level-0 base (the BWT=0
    guarantee). Non-Nested models ignore the flag.
    """
    m.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            try:
                yh = m(X, adapt_tau=adapt_tau).cpu().numpy()
            except TypeError:
                yh = m(X).cpu().numpy()
            preds.append(yh)
            trues.append(y.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    return rmse(yt, yp), r2(yt, yp)


def make_eval_fn(model, clean_loader, anomaly_loader, device):
    """Returns a closure evaluating clean-test (forgetting) + anomaly (plasticity).

    For the Nested LNN the anomaly task is evaluated with the Level-1 head
    active (adapt_tau=True); the clean task always uses the frozen base
    (adapt_tau=False). This is what lets the head's online plasticity register
    while keeping the clean-task BWT=0 measurement honest.
    """
    is_nested = isinstance(model, NestedLNN)

    def _eval(m):
        clean_rmse, clean_r2 = _eval_with(m, clean_loader, device, adapt_tau=False)
        anom_rmse, anom_r2 = _eval_with(m, anomaly_loader, device,
                                        adapt_tau=is_nested)
        m.train()
        return {
            "clean_rmse": clean_rmse, "clean_r2": clean_r2,
            "anomaly_rmse": anom_rmse, "anomaly_r2": anom_r2,
        }
    return _eval


def run_one(name, bundle, *, seed, epochs, phase2_epochs, batch_size,
            amplify, device, nested_lr=5e-3):
    """One (model, seed) run -> dict with offline metrics + Phase-2 trajectory."""
    set_seed(seed)
    backbone = _CL_BACKBONE.get(name, name)
    model = build_model(backbone, input_size=bundle["X_train"].shape[-1])
    pcount = count_parameters(model)

    train_loader, val_loader, test_loader = make_loaders(bundle, batch_size)

    history = train_offline(model, train_loader, val_loader,
                            epochs=epochs, device=device, verbose=False)
    rmse_base, r2_base, yt_base, yp_base = evaluate(model, test_loader, device)
    score_base = phm_score(yt_base, yp_base)

    # Build the anomaly stream + a held-out anomaly test split (plasticity).
    X_pert, y_pert = perturb_phase2(
        bundle["X_train"], bundle["y_train"],
        n_samples=500, amplify=amplify, seed=1234 + seed,
    )
    n_tr = int(len(X_pert) * 0.8)
    pert_loader = DataLoader(
        CMAPSSDataset(X_pert[:n_tr], y_pert[:n_tr]), batch_size=batch_size, shuffle=True)
    anomaly_test_loader = DataLoader(
        CMAPSSDataset(X_pert[n_tr:], y_pert[n_tr:]), batch_size=batch_size, shuffle=False)

    eval_fn = make_eval_fn(model, test_loader, anomaly_test_loader, device)

    if isinstance(model, NestedLNN):
        model.freeze_level0()
        # The Level-1 read-out head needs a higher lr than the old tau-only
        # pathway to exercise its (now genuine) output authority. tau-only keeps
        # the original 5e-4 for an apples-to-apples comparison.
        nl_lr = 5e-4 if not model.use_level1_head else nested_lr
        traj = train_phase2_tracked(
            model, pert_loader, epochs=phase2_epochs, lr=nl_lr, device=device,
            optimizer_factory=lambda m: DeltaGradientDescent(
                [p for p in m.parameters() if p.requires_grad], lr=nl_lr, gamma=0.1),
            forward_kwargs={"adapt_tau": True}, eval_fn=eval_fn, verbose=False,
        )
    elif name == "ewc":
        anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
        fisher = compute_fisher(model, train_loader, device, max_batches=50)
        traj = train_phase2_ewc(
            model, pert_loader, epochs=phase2_epochs, lr=5e-4, device=device,
            fisher=fisher, anchor=anchor, ewc_lambda=5000.0,
            eval_fn=eval_fn, verbose=False,
        )
    elif name == "mir":
        # Memory buffer of clean original-task samples for replay.
        mem_n = min(2000, len(bundle["X_train"]))
        mem_idx = np.random.default_rng(seed).choice(
            len(bundle["X_train"]), size=mem_n, replace=False)
        memory_X = torch.tensor(bundle["X_train"][mem_idx], dtype=torch.float32)
        memory_y = torch.tensor(bundle["y_train"][mem_idx], dtype=torch.float32)
        traj = train_phase2_mir(
            model, pert_loader, epochs=phase2_epochs, lr=5e-4, device=device,
            memory_X=memory_X, memory_y=memory_y,
            eval_fn=eval_fn, verbose=False,
        )
    elif name == "hat":
        anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
        importance = compute_fisher(model, train_loader, device, max_batches=50)
        traj = train_phase2_hat(
            model, pert_loader, epochs=phase2_epochs, lr=5e-4, device=device,
            anchor=anchor, importance=importance, s_max=50.0,
            eval_fn=eval_fn, verbose=False,
        )
    else:
        traj = train_phase2_tracked(
            model, pert_loader, epochs=phase2_epochs, lr=5e-4, device=device,
            eval_fn=eval_fn, verbose=False,
        )

    rmse_post, r2_post, yt_post, yp_post = evaluate(model, test_loader, device)
    score_post = phm_score(yt_post, yp_post)
    return {
        "model": name,
        "seed": seed,
        "parameters": pcount,
        "val_rmse_curve": history.val_rmse,
        "val_r2_curve": history.val_r2,
        "train_loss_curve": history.train_loss,
        "test_base": {"rmse": rmse_base, "r2": r2_base, "score": score_base},
        "test_post": {"rmse": rmse_post, "r2": r2_post, "score": score_post},
        "bwt": float(rmse_base - rmse_post),
        "trajectory": traj,  # per-epoch clean + anomaly metrics
        "amplify": amplify,
    }


def aggregate(runs):
    """Mean/std over seeds for the scalar metrics + epoch-wise trajectory."""
    by_model = {}
    for r in runs:
        by_model.setdefault(r["model"], []).append(r)
    out = {}
    for name, rs in by_model.items():
        base = np.array([r["test_base"]["rmse"] for r in rs])
        post = np.array([r["test_post"]["rmse"] for r in rs])
        bwt = np.array([r["bwt"] for r in rs])
        r2p = np.array([r["test_post"]["r2"] for r in rs])
        score_b = np.array([r["test_base"]["score"] for r in rs])
        score_p = np.array([r["test_post"]["score"] for r in rs])
        # Epoch-wise clean RMSE matrix (seeds x epochs).
        clean = np.array([[e["clean_rmse"] for e in r["trajectory"]] for r in rs])
        anom = np.array([[e["anomaly_rmse"] for e in r["trajectory"]] for r in rs])
        out[name] = {
            "parameters": rs[0]["parameters"],
            "n_seeds": len(rs),
            "rmse_base_mean": float(base.mean()), "rmse_base_std": float(base.std()),
            "rmse_post_mean": float(post.mean()), "rmse_post_std": float(post.std()),
            "bwt_mean": float(bwt.mean()), "bwt_std": float(bwt.std()),
            "r2_post_mean": float(r2p.mean()), "r2_post_std": float(r2p.std()),
            "score_base_mean": float(score_b.mean()), "score_base_std": float(score_b.std()),
            "score_post_mean": float(score_p.mean()), "score_post_std": float(score_p.std()),
            "clean_rmse_mean": clean.mean(0).tolist(),
            "clean_rmse_std": clean.std(0).tolist(),
            "anomaly_rmse_mean": anom.mean(0).tolist(),
            "anomaly_rmse_std": anom.std(0).tolist(),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/cmapss")
    p.add_argument("--subsets", nargs="+", default=["FD001"],
                   choices=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--phase2-epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--amplify", type=float, default=2.5,
                   help="Default anomaly severity for the main dynamics run.")
    p.add_argument("--nested-lr", type=float, default=2e-3,
                   help="Phase-2 lr for the Nested LNN read-out-head variant "
                        "(tau-only ablation always uses 5e-4). 2e-3 + grad "
                        "clipping yields ~20%% anomaly-RMSE plasticity with "
                        "BWT=0 preserved; lr>=5e-3 can diverge under DGD.")
    p.add_argument("--severity-sweep", nargs="+", type=float,
                   default=[1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
                   help="Amplification factors for the severity sweep (FD001 only).")
    p.add_argument("--sweep-seeds", nargs="+", type=int, default=[0, 1],
                   help="Fewer seeds for the (expensive) severity sweep.")
    p.add_argument("--skip-sweep", action="store_true",
                   help="Skip the FD001 severity sweep (run main dynamics only).")
    p.add_argument("--out-dir", default="runs_dynamics")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # ---- Main multi-seed dynamics run, per dataset ----------------------
    for subset in args.subsets:
        print(f"\n############ {subset} ############")
        bundle = load_cmapss(args.data_dir, subset=subset)
        runs = []
        for name in args.models:
            for seed in args.seeds:
                print(f"  [{subset}] {name} seed={seed}")
                runs.append(run_one(
                    name, bundle, seed=seed, epochs=args.epochs,
                    phase2_epochs=args.phase2_epochs, batch_size=args.batch_size,
                    amplify=args.amplify, device=device, nested_lr=args.nested_lr))
        agg = aggregate(runs)
        sub_dir = out_root / subset
        sub_dir.mkdir(parents=True, exist_ok=True)
        with open(sub_dir / "dynamics_raw.json", "w") as f:
            json.dump(runs, f, indent=2)
        with open(sub_dir / "dynamics_agg.json", "w") as f:
            json.dump(agg, f, indent=2)
        print(f"  saved -> {sub_dir}")

    # ---- Severity sweep (FD001 only, fewer seeds) ----------------------
    if args.severity_sweep and not args.skip_sweep:
        print(f"\n############ SEVERITY SWEEP (FD001) ############")
        bundle = load_cmapss(args.data_dir, subset="FD001")
        sweep = {}
        for amp in args.severity_sweep:
            sweep[f"{amp:.2f}"] = {}
            for name in args.models:
                runs = [run_one(
                    name, bundle, seed=s, epochs=args.epochs,
                    phase2_epochs=args.phase2_epochs, batch_size=args.batch_size,
                    amplify=amp, device=device, nested_lr=args.nested_lr)
                    for s in args.sweep_seeds]
                post = np.array([r["test_post"]["rmse"] for r in runs])
                base = np.array([r["test_base"]["rmse"] for r in runs])
                bwt = np.array([r["bwt"] for r in runs])
                sweep[f"{amp:.2f}"][name] = {
                    "rmse_base_mean": float(base.mean()),
                    "rmse_post_mean": float(post.mean()),
                    "rmse_post_std": float(post.std()),
                    "bwt_mean": float(bwt.mean()),
                    "ratio_mean": float((post / np.maximum(base, 1e-6)).mean()),
                }
                print(f"  amp={amp:.2f} {name}: post={post.mean():.2f} bwt={bwt.mean():+.2f}")
        with open(out_root / "severity_sweep.json", "w") as f:
            json.dump(sweep, f, indent=2)
        print(f"  saved -> {out_root / 'severity_sweep.json'}")

    print("\nDONE.")


if __name__ == "__main__":
    main()
