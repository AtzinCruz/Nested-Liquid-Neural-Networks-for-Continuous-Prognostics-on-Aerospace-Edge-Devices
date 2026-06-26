"""Real-fault BWT validation on the FEMTO/PRONOSTIA bearing dataset.

Addresses the reviewer concern that the C-MAPSS in-flight fault is synthetic.
FEMTO provides *real* run-to-failure accelerometer data; here the Phase-2
distribution shift is a genuine, physically-measured bearing fault, not a 2.5x
amplification.

Protocol (mirrors the C-MAPSS forgetting experiment):
  Phase 1: train on the FEMTO dev bearings; the held-out test bearings are the
           "clean" original task.
  Phase 2: adapt online on a different, more-degraded test bearing (a real unseen
           fault). Nested LNN freezes Level-0 and adapts Level-1 (+head); the
           baselines fine-tune fully.
  BWT    : change in clean-bearing RMSE after Phase-2 adaptation (forgetting).

If the Nested LNN keeps BWT ~ 0 here while the baselines forget, the structural
guarantee transfers to a real fault, neutralising the "synthetic only" objection.

Usage:
    python scripts/run_femto.py --models nested_lnn lstm cnn_lstm --seeds 0 1 2
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CMAPSSDataset
from data.femto import load_femto
from models import DeltaGradientDescent, NestedLNN, build_model
from utils import (
    count_parameters, evaluate, phm_score, set_seed,
    train_offline, train_phase2_tracked,
)

DEFAULT_MODELS = ["nested_lnn", "nested_lnn_tauonly", "lstm", "cnn_lstm", "cfc"]


def _split_clean_adapt(bundle, rng):
    """Split the held-out FEMTO test bearings into a clean original task and a
    real-fault Phase-2 adaptation bearing. Splitting by *bearing* (not by RUL
    threshold) keeps the adaptation a genuinely unseen run-to-failure unit --
    the real-fault analogue of the synthetic C-MAPSS anomaly."""
    runs = bundle["test_runs"]
    # The adaptation bearing = the run reaching the deepest degradation (lowest
    # min-RUL); the remaining test bearings are the clean original task.
    adapt_idx = int(np.argmin([y.min() for _, y in runs]))
    X_adapt, y_adapt = runs[adapt_idx]
    clean = [r for i, r in enumerate(runs) if i != adapt_idx]
    X_clean = np.concatenate([X for X, _ in clean])
    y_clean = np.concatenate([y for _, y in clean])
    return (X_clean, y_clean), (X_adapt, y_adapt)


def run_one(name, bundle, *, seed, epochs, phase2_epochs, batch_size, device,
            nested_lr):
    set_seed(seed)
    in_size = bundle["X_train"].shape[-1]
    model = build_model(name, input_size=in_size)
    total = count_parameters(model)
    total = total["total"] if isinstance(total, dict) else total

    tr = DataLoader(CMAPSSDataset(bundle["X_train"], bundle["y_train"]),
                    batch_size=batch_size, shuffle=True)
    va = DataLoader(CMAPSSDataset(bundle["X_val"], bundle["y_val"]),
                    batch_size=batch_size, shuffle=False)
    train_offline(model, tr, va, epochs=epochs, device=device, verbose=False)

    (Xc, yc), (Xa, ya) = _split_clean_adapt(bundle, np.random.default_rng(seed))
    clean = DataLoader(CMAPSSDataset(Xc, yc), batch_size=batch_size, shuffle=False)
    adapt = DataLoader(CMAPSSDataset(Xa, ya), batch_size=batch_size, shuffle=True)

    rmse_base, r2_base, ytb, ypb = evaluate(model, clean, device)

    if isinstance(model, NestedLNN):
        model.freeze_level0()
        lr = nested_lr if model.use_level1_head else 5e-4
        train_phase2_tracked(
            model, adapt, epochs=phase2_epochs, lr=lr, device=device,
            optimizer_factory=lambda m: DeltaGradientDescent(
                [p for p in m.parameters() if p.requires_grad], lr=lr, gamma=0.1),
            forward_kwargs={"adapt_tau": True}, verbose=False)
    else:
        train_phase2_tracked(model, adapt, epochs=phase2_epochs, lr=5e-4,
                             device=device, verbose=False)

    rmse_post, r2_post, ytp, ypp = evaluate(model, clean, device)
    return {
        "model": name, "seed": seed, "parameters": total,
        "rmse_base": rmse_base, "rmse_post": rmse_post,
        "bwt": float(rmse_base - rmse_post),
        "score_base": phm_score(ytb, ypb), "score_post": phm_score(ytp, ypp),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fd", type=int, default=1)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--phase2-epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--nested-lr", type=float, default=2e-3)
    p.add_argument("--out-dir", default="runs_dynamics")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading FEMTO FD{args.fd}...", flush=True)
    bundle = load_femto(fd=args.fd)
    print(f"  train {bundle['X_train'].shape}, test {bundle['X_test'].shape}",
          flush=True)

    raw = []
    for name in args.models:
        for seed in args.seeds:
            print(f"[{name} seed={seed}] ...", flush=True)
            r = run_one(name, bundle, seed=seed, epochs=args.epochs,
                        phase2_epochs=args.phase2_epochs,
                        batch_size=args.batch_size, device=device,
                        nested_lr=args.nested_lr)
            print(f"    rmse_base={r['rmse_base']:.2f} rmse_post={r['rmse_post']:.2f} "
                  f"bwt={r['bwt']:+.3f}", flush=True)
            raw.append(r)

    agg = {}
    for name in args.models:
        rs = [r for r in raw if r["model"] == name]
        bwt = np.array([r["bwt"] for r in rs])
        post = np.array([r["rmse_post"] for r in rs])
        base = np.array([r["rmse_base"] for r in rs])
        agg[name] = {
            "parameters": rs[0]["parameters"], "n_seeds": len(rs),
            "rmse_base_mean": float(base.mean()),
            "rmse_post_mean": float(post.mean()), "rmse_post_std": float(post.std()),
            "bwt_mean": float(bwt.mean()), "bwt_std": float(bwt.std()),
        }

    out = Path(args.out_dir) / f"FEMTO{args.fd}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "femto_raw.json").write_text(json.dumps(raw, indent=2))
    (out / "femto_agg.json").write_text(json.dumps(agg, indent=2))
    print(f"\nWrote {out/'femto_agg.json'}")
    for k, v in agg.items():
        print(f"  {k:<20} rmse_post={v['rmse_post_mean']:.2f} "
              f"bwt={v['bwt_mean']:+.3f}±{v['bwt_std']:.3f}")


if __name__ == "__main__":
    main()
