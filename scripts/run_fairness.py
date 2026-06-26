"""Comparison-fairness ablation (reviewer follow-up).

The main CL-baseline table applies EWC/MIR/HAT only to the LSTM backbone, which a
sharp reviewer will flag: is the Nested LNN's BWT=0 a property of the *strategy*
or of the *architecture* (a frozen recurrent base + small adaptable head)?

This script isolates the architectural variable. For both the CfC and the LSTM
baselines we add a "frozen-base" Phase-2 variant that freezes the recurrent body
(CfC cell / LSTM layers + input projection) and adapts only the final read-out
head -- the same freeze/adapt split the Nested LNN uses structurally. If the
BWT collapses toward 0 for these too, the guarantee is architectural, not
specific to the Nested LNN or to any one strategy.

Protocol matches run_dynamics.run_one (50 Phase-1 epochs, 12 Phase-2 epochs).

Usage:
    python scripts/run_fairness.py --seeds 0 1 2 3 4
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

from data import CMAPSSDataset, load_cmapss, perturb_phase2
from models import build_model
from utils import (
    count_parameters,
    evaluate,
    phm_score,
    set_seed,
    train_offline,
    train_phase2_tracked,
)

# variant -> (backbone, "freeze recurrent base and adapt only head?")
VARIANTS = {
    "lstm_full":        ("lstm", False),   # reference: full fine-tune (in paper)
    "lstm_headonly":    ("lstm", True),    # partial-freeze: only last layer trainable
    "cfc_full":         ("cfc",  False),   # reference: full fine-tune (in paper)
    "cfc_frozenbase":   ("cfc",  True),    # frozen recurrent base + head adapt
}


def _freeze_base(model):
    """Freeze everything except the final read-out head (.head)."""
    n_frozen = n_train = 0
    for name, p in model.named_parameters():
        if name.startswith("head."):
            p.requires_grad_(True)
            n_train += p.numel()
        else:
            p.requires_grad_(False)
            n_frozen += p.numel()
    return n_frozen, n_train


def run_one(variant, bundle, *, seed, epochs, phase2_epochs, batch_size,
            amplify, device):
    backbone, freeze_base = VARIANTS[variant]
    set_seed(seed)
    model = build_model(backbone, input_size=bundle["X_train"].shape[-1])
    pc = count_parameters(model)
    total = pc["total"] if isinstance(pc, dict) else pc

    train_loader = DataLoader(
        CMAPSSDataset(bundle["X_train"], bundle["y_train"]),
        batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(
        CMAPSSDataset(bundle["X_val"], bundle["y_val"]),
        batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(
        CMAPSSDataset(bundle["X_test"], bundle["y_test"]),
        batch_size=batch_size, shuffle=False)

    train_offline(model, train_loader, val_loader,
                  epochs=epochs, device=device, verbose=False)
    rmse_base, r2_base, yt_b, yp_b = evaluate(model, test_loader, device)
    score_base = phm_score(yt_b, yp_b)

    X_pert, y_pert = perturb_phase2(
        bundle["X_train"], bundle["y_train"],
        n_samples=500, amplify=amplify, seed=1234 + seed)
    n_tr = int(len(X_pert) * 0.8)
    pert_loader = DataLoader(
        CMAPSSDataset(X_pert[:n_tr], y_pert[:n_tr]),
        batch_size=batch_size, shuffle=True)

    n_train_p = total
    if freeze_base:
        _, n_train_p = _freeze_base(model)

    train_phase2_tracked(
        model, pert_loader, epochs=phase2_epochs, lr=5e-4, device=device,
        verbose=False)

    rmse_post, r2_post, yt_p, yp_p = evaluate(model, test_loader, device)
    return {
        "variant": variant, "backbone": backbone, "frozen_base": freeze_base,
        "seed": seed, "parameters": total, "phase2_trainable": n_train_p,
        "rmse_base": rmse_base, "rmse_post": rmse_post,
        "bwt": float(rmse_base - rmse_post),
        "score_base": score_base, "score_post": phm_score(yt_p, yp_p),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/cmapss")
    p.add_argument("--subset", default="FD001")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--phase2-epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--amplify", type=float, default=2.5)
    p.add_argument("--out-dir", default="runs_dynamics")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_cmapss(args.data_dir, subset=args.subset)

    raw = []
    for variant in args.variants:
        for seed in args.seeds:
            print(f"[{variant} seed={seed}] ...", flush=True)
            r = run_one(variant, bundle, seed=seed, epochs=args.epochs,
                        phase2_epochs=args.phase2_epochs,
                        batch_size=args.batch_size, amplify=args.amplify,
                        device=device)
            print(f"    trainable_P2={r['phase2_trainable']} "
                  f"rmse_base={r['rmse_base']:.2f} rmse_post={r['rmse_post']:.2f} "
                  f"bwt={r['bwt']:+.3f}", flush=True)
            raw.append(r)

    agg = {}
    for variant in args.variants:
        rs = [r for r in raw if r["variant"] == variant]
        bwt = np.array([r["bwt"] for r in rs])
        post = np.array([r["rmse_post"] for r in rs])
        base = np.array([r["rmse_base"] for r in rs])
        agg[variant] = {
            "backbone": rs[0]["backbone"], "frozen_base": rs[0]["frozen_base"],
            "parameters": rs[0]["parameters"],
            "phase2_trainable": rs[0]["phase2_trainable"], "n_seeds": len(rs),
            "rmse_base_mean": float(base.mean()),
            "rmse_post_mean": float(post.mean()), "rmse_post_std": float(post.std()),
            "bwt_mean": float(bwt.mean()), "bwt_std": float(bwt.std()),
        }

    out = Path(args.out_dir) / args.subset
    out.mkdir(parents=True, exist_ok=True)
    (out / "fairness_raw.json").write_text(json.dumps(raw, indent=2))
    (out / "fairness_agg.json").write_text(json.dumps(agg, indent=2))
    print(f"\nWrote {out/'fairness_agg.json'}")
    for k, v in agg.items():
        print(f"  {k:<16} trainableP2={v['phase2_trainable']:>6} "
              f"rmse_post={v['rmse_post_mean']:.2f} "
              f"bwt={v['bwt_mean']:+.3f}±{v['bwt_std']:.3f}")


if __name__ == "__main__":
    main()
