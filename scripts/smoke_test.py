"""
Smoke test: runs the full pipeline on a small synthetic dataset that mimics
the shape and statistics of C-MAPSS, with no need for the real dataset on disk.

Run from project root:
    python scripts/smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CMAPSSDataset, perturb_phase2
from models import DeltaGradientDescent, NestedLNN, build_model
from utils import bwt_two_tasks, evaluate, set_seed, train_offline, train_phase2


def synthesize_cmapss(n_engines: int = 30, window: int = 30, n_feats: int = 17,
                      seed: int = 0):
    """Generate synthetic engine trajectories with a degradation signal."""
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []
    for _ in range(n_engines):
        life = rng.integers(120, 200)
        # Latent degradation signal: monotone with noise.
        t = np.linspace(0, 1, life).astype(np.float32)
        degr = np.power(t, 1.5)
        sensors = (
            rng.normal(0, 0.05, size=(life, n_feats)).astype(np.float32)
            + degr[:, None] * rng.uniform(0.2, 1.0, size=(1, n_feats)).astype(np.float32)
        )
        sensors = (sensors - sensors.min(axis=0)) / (
            sensors.max(axis=0) - sensors.min(axis=0) + 1e-8
        )
        rul = np.clip((life - 1) - np.arange(life), 0, 125).astype(np.float32)
        for s in range(0, life - window + 1):
            X_list.append(sensors[s : s + window])
            y_list.append(rul[s + window - 1])
    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    return X, y


def main():
    set_seed(0)
    device = torch.device("cpu")  # smoke test stays CPU

    print("Synthesizing toy C-MAPSS-shaped data...")
    X, y = synthesize_cmapss(n_engines=30)
    n = len(X)
    idx = np.random.permutation(n)
    n_tr = int(0.7 * n)
    n_val = int(0.15 * n)
    tr = idx[:n_tr]; vl = idx[n_tr : n_tr + n_val]; te = idx[n_tr + n_val :]
    X_tr, y_tr = X[tr], y[tr]
    X_vl, y_vl = X[vl], y[vl]
    X_te, y_te = X[te], y[te]
    print(f"  train {X_tr.shape}  val {X_vl.shape}  test {X_te.shape}")

    bs = 64
    tr_loader = DataLoader(CMAPSSDataset(X_tr, y_tr), batch_size=bs, shuffle=True)
    vl_loader = DataLoader(CMAPSSDataset(X_vl, y_vl), batch_size=bs)
    te_loader = DataLoader(CMAPSSDataset(X_te, y_te), batch_size=bs)

    for name in ["nested_lnn", "lstm", "cnn_lstm", "cfc"]:
        print(f"\n--- {name} ---")
        set_seed(0)
        model = build_model(name)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  params: {n_params:,}")
        train_offline(model, tr_loader, vl_loader, epochs=3, device=device,
                      verbose=False)
        rmse_base, r2_base, _, _ = evaluate(model, te_loader, device)
        print(f"  base: RMSE={rmse_base:.2f}  R2={r2_base:.3f}")

        X_p, y_p = perturb_phase2(X_tr, y_tr, n_samples=200, seed=11)
        p_loader = DataLoader(CMAPSSDataset(X_p, y_p), batch_size=bs, shuffle=True)

        if isinstance(model, NestedLNN):
            model.freeze_level0()
            train_phase2(
                model, p_loader, epochs=2, lr=5e-4, device=device,
                optimizer_factory=lambda m: DeltaGradientDescent(
                    [p for p in m.parameters() if p.requires_grad],
                    lr=5e-4, gamma=0.1,
                ),
                forward_kwargs={"adapt_tau": True},
                verbose=False,
            )
        else:
            train_phase2(model, p_loader, epochs=2, lr=5e-4, device=device,
                         verbose=False)

        rmse_post, r2_post, _, _ = evaluate(model, te_loader, device)
        bwt = bwt_two_tasks(rmse_base, rmse_post)
        print(f"  post: RMSE={rmse_post:.2f}  R2={r2_post:.3f}  BWT={bwt:+.2f}")

    print("\nSmoke test OK.")


if __name__ == "__main__":
    main()
