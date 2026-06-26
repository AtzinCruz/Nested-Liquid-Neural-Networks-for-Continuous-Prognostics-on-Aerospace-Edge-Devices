"""W1: NCP width Pareto frontier for the Nested LNN.

Trains the Nested LNN (Level-1 read-out head) at a range of NCP inter/command
widths and records offline RMSE (Phase-1), the Phase-2 BWT, parameter count and
PHM score. This produces the RMSE-vs-parameter-count Pareto frontier requested
by reviewer weakness W1 -- showing where the BWT=0 guarantee begins to cost
accuracy and whether a sweet spot exists.

Protocol is identical to scripts/run_dynamics.py run_one (same epochs, same
Phase-2 adaptation with the read-out head and DeltaGradientDescent), so the
numbers are directly comparable to the main tables.

Usage:
    python scripts/run_width_sweep.py --widths 16 32 48 64 96 --seeds 0 1 2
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
from models import DeltaGradientDescent, NestedLNN
from utils import (
    count_parameters,
    evaluate,
    phm_score,
    set_seed,
    train_offline,
    train_phase2_tracked,
)

# inter:command ratio held at 2:1, matching the base (32:16) and wide (64:32)
# configurations already in the paper.
def _command_for(inter):
    return max(8, inter // 2)


def run_one_width(inter, bundle, *, seed, epochs, phase2_epochs, batch_size,
                  amplify, device, nested_lr):
    set_seed(seed)
    command = _command_for(inter)
    model = NestedLNN(
        input_size=bundle["X_train"].shape[-1],
        inter_size=inter,
        command_size=command,
    )
    pc = count_parameters(model)
    pcount = pc["total"] if isinstance(pc, dict) else pc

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
    rmse_base, r2_base, yt_base, yp_base = evaluate(model, test_loader, device)
    score_base = phm_score(yt_base, yp_base)

    # Identical Phase-2 anomaly stream to run_dynamics.
    X_pert, y_pert = perturb_phase2(
        bundle["X_train"], bundle["y_train"],
        n_samples=500, amplify=amplify, seed=1234 + seed,
    )
    n_tr = int(len(X_pert) * 0.8)
    pert_loader = DataLoader(
        CMAPSSDataset(X_pert[:n_tr], y_pert[:n_tr]),
        batch_size=batch_size, shuffle=True)

    model.freeze_level0()
    train_phase2_tracked(
        model, pert_loader, epochs=phase2_epochs, lr=nested_lr, device=device,
        optimizer_factory=lambda m: DeltaGradientDescent(
            [p for p in m.parameters() if p.requires_grad], lr=nested_lr, gamma=0.1),
        forward_kwargs={"adapt_tau": True}, verbose=False,
    )

    rmse_post, r2_post, yt_post, yp_post = evaluate(model, test_loader, device)
    score_post = phm_score(yt_post, yp_post)
    return {
        "inter": inter, "command": command, "seed": seed,
        "parameters": pcount,
        "rmse_base": rmse_base, "rmse_post": rmse_post,
        "r2_base": r2_base, "r2_post": r2_post,
        "score_base": score_base, "score_post": score_post,
        "bwt": float(rmse_base - rmse_post),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/cmapss")
    p.add_argument("--subset", default="FD001")
    p.add_argument("--widths", nargs="+", type=int, default=[16, 32, 48, 64, 96])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--phase2-epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--amplify", type=float, default=2.5)
    p.add_argument("--nested-lr", type=float, default=2e-3)
    p.add_argument("--out-dir", default="runs_dynamics")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_cmapss(args.data_dir, subset=args.subset)

    raw = []
    for inter in args.widths:
        for seed in args.seeds:
            print(f"[width={inter} seed={seed}] training...", flush=True)
            r = run_one_width(
                inter, bundle, seed=seed, epochs=args.epochs,
                phase2_epochs=args.phase2_epochs, batch_size=args.batch_size,
                amplify=args.amplify, device=device, nested_lr=args.nested_lr)
            print(f"    params={r['parameters']} rmse_base={r['rmse_base']:.2f} "
                  f"bwt={r['bwt']:.3f}", flush=True)
            raw.append(r)

    # Aggregate over seeds per width.
    agg = {}
    for inter in args.widths:
        rs = [r for r in raw if r["inter"] == inter]
        base = np.array([r["rmse_base"] for r in rs])
        post = np.array([r["rmse_post"] for r in rs])
        bwt = np.array([r["bwt"] for r in rs])
        agg[str(inter)] = {
            "inter": inter, "command": rs[0]["command"],
            "parameters": rs[0]["parameters"], "n_seeds": len(rs),
            "rmse_base_mean": float(base.mean()), "rmse_base_std": float(base.std()),
            "rmse_post_mean": float(post.mean()), "rmse_post_std": float(post.std()),
            "bwt_mean": float(bwt.mean()), "bwt_std": float(bwt.std()),
        }

    out = Path(args.out_dir) / args.subset
    out.mkdir(parents=True, exist_ok=True)
    (out / "width_sweep_raw.json").write_text(json.dumps(raw, indent=2))
    (out / "width_sweep_agg.json").write_text(json.dumps(agg, indent=2))
    print(f"\nWrote {out/'width_sweep_agg.json'}")
    for k, v in agg.items():
        print(f"  inter={k:>3} params={v['parameters']:>6} "
              f"rmse={v['rmse_base_mean']:.2f}±{v['rmse_base_std']:.2f} "
              f"bwt={v['bwt_mean']:+.3f}")


if __name__ == "__main__":
    main()
