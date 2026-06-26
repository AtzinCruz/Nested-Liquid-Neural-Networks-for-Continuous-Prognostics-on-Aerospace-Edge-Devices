"""
End-to-end experiment driver.

Runs:
  Phase 1 (offline pre-training, 50 epochs, all params, Adam + cosine annealing)
  Phase 2 (online in-flight adaptation, asymmetric protocol)
  Evaluation on clean test split BEFORE and AFTER Phase 2 -> BWT

Usage:
    python scripts/run_experiment.py --subset FD001 \
        --models nested_lnn lstm cnn_lstm cfc \
        --data-dir ./data/cmapss \
        --epochs 50 --phase2-epochs 5 --phase2-lstm-epochs 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make project root importable when running this script directly.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CMAPSSDataset, load_cmapss, perturb_phase2
from models import DeltaGradientDescent, NestedLNN, build_model
from utils import (
    bwt_two_tasks,
    count_parameters,
    evaluate,
    phm_score,
    set_seed,
    train_offline,
    train_phase2,
)


def make_loaders(bundle: dict, batch_size: int) -> tuple:
    train_ds = CMAPSSDataset(bundle["X_train"], bundle["y_train"])
    val_ds = CMAPSSDataset(bundle["X_val"], bundle["y_val"])
    test_ds = CMAPSSDataset(bundle["X_test"], bundle["y_test"])
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )


def run_for_model(
    name: str,
    bundle: dict,
    *,
    epochs: int,
    phase2_epochs_nl: int,
    phase2_epochs_baseline: int,
    batch_size: int,
    device: torch.device,
    out_dir: Path,
) -> dict:
    print(f"\n========== {name.upper()} ==========")
    set_seed(42)
    model = build_model(name, input_size=bundle["X_train"].shape[-1])
    pcount = count_parameters(model)
    print(f"  parameters: {pcount['total']:,} (FP32 ~ {pcount['fp32_kb']:.1f} KB)")

    train_loader, val_loader, test_loader = make_loaders(bundle, batch_size)

    # --- Phase 1: offline pre-training ----------------------------------
    print(f"  Phase 1: offline pre-training ({epochs} epochs)")
    history = train_offline(
        model, train_loader, val_loader, epochs=epochs, device=device, verbose=True
    )

    # Evaluate on test BEFORE Phase 2 (baseline performance on clean task).
    rmse_base_test, r2_base_test, yt_base, yp_base = evaluate(model, test_loader, device)
    score_base_test = phm_score(yt_base, yp_base)
    print(f"  [base, clean test] RMSE = {rmse_base_test:.3f} | R^2 = {r2_base_test:.3f}"
          f" | Score = {score_base_test:.1f}")

    # --- Phase 2: online in-flight adaptation ---------------------------
    print(f"  Phase 2: online adaptation on perturbed stream")
    X_pert, y_pert = perturb_phase2(
        bundle["X_train"], bundle["y_train"], n_samples=500, seed=1234
    )
    pert_loader = DataLoader(
        CMAPSSDataset(X_pert, y_pert), batch_size=batch_size, shuffle=True
    )

    if isinstance(model, NestedLNN):
        # Asymmetric protocol: freeze Level-0, update only Level-1 via DGD.
        model.freeze_level0()
        train_phase2(
            model,
            pert_loader,
            epochs=phase2_epochs_nl,
            lr=5e-4,
            device=device,
            optimizer_factory=lambda m: DeltaGradientDescent(
                [p for p in m.parameters() if p.requires_grad],
                lr=5e-4,
                gamma=0.1,
            ),
            forward_kwargs={"adapt_tau": True},
        )
    else:
        # Baseline: unrestricted full fine-tuning.
        train_phase2(
            model,
            pert_loader,
            epochs=phase2_epochs_baseline,
            lr=5e-4,
            device=device,
        )

    # Evaluate AFTER Phase 2 on the original clean test set -> measures forgetting.
    rmse_post_test, r2_post_test, yt_post, yp_post = evaluate(model, test_loader, device)
    score_post_test = phm_score(yt_post, yp_post)
    bwt = bwt_two_tasks(rmse_base_test, rmse_post_test)
    print(f"  [post, clean test] RMSE = {rmse_post_test:.3f} | R^2 = {r2_post_test:.3f}"
          f" | Score = {score_post_test:.1f}")
    print(f"  BWT = {bwt:+.3f}  (>=0 means no forgetting)")

    # --- Save checkpoint + metrics -------------------------------------
    model_dir = out_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")

    metrics = {
        "model": name,
        "parameters": pcount,
        "phase1_history": {
            "train_loss": history.train_loss,
            "val_rmse": history.val_rmse,
            "val_r2": history.val_r2,
        },
        "test_base": {"rmse": rmse_base_test, "r2": r2_base_test,
                      "score": score_base_test},
        "test_post": {"rmse": rmse_post_test, "r2": r2_post_test,
                      "score": score_post_test},
        "bwt": bwt,
        "r2_per_kparam": r2_post_test / max(1.0, pcount["total"] / 1000.0),
    }
    with open(model_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/cmapss")
    p.add_argument("--subset", default="FD001",
                   choices=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument(
        "--models",
        nargs="+",
        default=["nested_lnn", "lstm", "cnn_lstm", "cfc"],
        choices=["nested_lnn", "lstm", "cnn_lstm", "cfc"],
    )
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--phase2-epochs", type=int, default=5,
                   help="Phase 2 epochs for Nested LNN.")
    p.add_argument("--phase2-lstm-epochs", type=int, default=10,
                   help="Phase 2 epochs for unrestricted-fine-tuning baselines.")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")

    print(f"Loading C-MAPSS {args.subset} from {args.data_dir}")
    bundle = load_cmapss(args.data_dir, subset=args.subset)
    print(f"  X_train: {bundle['X_train'].shape}")
    print(f"  X_val:   {bundle['X_val'].shape}")
    print(f"  X_test:  {bundle['X_test'].shape}")

    out_dir = Path(args.out_dir) / args.subset
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = {}
    for name in args.models:
        all_metrics[name] = run_for_model(
            name,
            bundle,
            epochs=args.epochs,
            phase2_epochs_nl=args.phase2_epochs,
            phase2_epochs_baseline=args.phase2_lstm_epochs,
            batch_size=args.batch_size,
            device=device,
            out_dir=out_dir,
        )

    with open(out_dir / "summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    # --- Final summary table ------------------------------------------
    print("\n================ SUMMARY ================")
    print(f"{'model':<14}{'params':>10}{'RMSE base':>12}{'RMSE post':>12}"
          f"{'R2 post':>10}{'Score post':>12}{'BWT':>10}")
    print("-" * 80)
    for name, m in all_metrics.items():
        print(
            f"{name:<14}{m['parameters']['total']:>10,}"
            f"{m['test_base']['rmse']:>12.3f}"
            f"{m['test_post']['rmse']:>12.3f}"
            f"{m['test_post']['r2']:>10.3f}"
            f"{m['test_post']['score']:>12.1f}"
            f"{m['bwt']:>+10.3f}"
        )


if __name__ == "__main__":
    main()
