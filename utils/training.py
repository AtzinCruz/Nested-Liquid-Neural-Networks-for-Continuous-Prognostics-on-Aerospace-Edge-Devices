"""
Generic training and evaluation utilities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import r2, rmse


@dataclass
class TrainHistory:
    train_loss: list = field(default_factory=list)
    val_rmse: list = field(default_factory=list)
    val_r2: list = field(default_factory=list)


def _model_forward(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Forward that gracefully handles models with an adapt_tau flag."""
    try:
        return model(x, adapt_tau=False)
    except TypeError:
        return model(x)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            y_hat = _model_forward(model, X).cpu().numpy()
            preds.append(y_hat)
            trues.append(y.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    return rmse(y_true, y_pred), r2(y_true, y_pred), y_true, y_pred


def train_offline(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> TrainHistory:
    """Phase 1: full offline pre-training. All parameters updated.

    Uses Adam + cosine annealing as specified in the project methodology.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.MSELoss()
    history = TrainHistory()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        pbar = tqdm(train_loader, disable=not verbose, leave=False,
                    desc=f"epoch {epoch:02d}")
        for X, y in pbar:
            X = X.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            y_hat = _model_forward(model, X)
            loss = loss_fn(y_hat, y)
            loss.backward()
            # Gradient clipping helps the LSTM (consistent with the offline-curve note
            # about gradient instability spikes).
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        scheduler.step()

        val_rmse, val_r2, _, _ = evaluate(model, val_loader, device)
        history.train_loss.append(epoch_loss / max(1, n_batches))
        history.val_rmse.append(val_rmse)
        history.val_r2.append(val_r2)
        if verbose:
            print(
                f"  epoch {epoch:02d} | train MSE {history.train_loss[-1]:.3f} "
                f"| val RMSE {val_rmse:.3f} | val R2 {val_r2:.3f}"
            )
    return history


def train_phase2(
    model: nn.Module,
    perturbed_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    optimizer_factory: Callable[[nn.Module], torch.optim.Optimizer] | None = None,
    forward_kwargs: dict | None = None,
    verbose: bool = True,
) -> None:
    """Phase 2: online in-flight adaptation.

    Caller controls which parameters are trainable (by calling
    model.freeze_level0() beforehand for Nested LNN, or leaving everything
    open for LSTM/CNN-LSTM/CfC baselines).

    optimizer_factory: if provided, used to build the optimizer (e.g.
    DeltaGradientDescent for Level-1 updates).
    """
    model.to(device).train()
    forward_kwargs = forward_kwargs or {}

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters during Phase 2.")
    if optimizer_factory is None:
        optimizer = torch.optim.Adam(trainable, lr=lr)
    else:
        optimizer = optimizer_factory(model)

    loss_fn = nn.MSELoss()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        n = 0
        for X, y in perturbed_loader:
            X = X.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            try:
                y_hat = model(X, **forward_kwargs)
            except TypeError:
                y_hat = model(X)
            loss = loss_fn(y_hat, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item()
            n += 1
        if verbose:
            print(f"  phase2 epoch {epoch:02d} | loss {epoch_loss / max(1, n):.4f}")


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "fp32_kb": total * 4 / 1024}


# ----------------------------------------------------------------------------
# Elastic Weight Consolidation (EWC) -- a real continual-learning baseline.
# ----------------------------------------------------------------------------
def compute_fisher(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int = 50,
) -> dict:
    """Diagonal Fisher information of each parameter on the *original* task.

    Approximated as the mean squared gradient of the MSE loss over a sample of
    the original training/validation data. Used by ``train_phase2_ewc`` to
    penalise drift away from the pre-adaptation weights.
    """
    # cuDNN requires train() mode for RNN backward; Fisher is an approximation
    # so the minor dropout noise is acceptable.
    model.to(device).train()
    loss_fn = nn.MSELoss()
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    n_seen = 0
    for i, (X, y) in enumerate(loader):
        if i >= max_batches:
            break
        X, y = X.to(device), y.to(device)
        model.zero_grad()
        y_hat = _model_forward(model, X)
        loss = loss_fn(y_hat, y)
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.detach() ** 2
        n_seen += 1
    if n_seen > 0:
        for n in fisher:
            fisher[n] /= n_seen
    return fisher


def train_phase2_ewc(
    model: nn.Module,
    perturbed_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    fisher: dict,
    anchor: dict,
    ewc_lambda: float = 5000.0,
    eval_fn: Callable[[nn.Module], dict] | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Phase 2 with an EWC penalty pulling weights back toward ``anchor``.

    loss = MSE(anomaly) + (lambda/2) * sum_i F_i (theta_i - theta*_i)^2

    Returns a per-epoch list of eval dicts (if ``eval_fn`` is given) for
    forgetting-onset tracking.
    """
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history: list[dict] = []
    if eval_fn is not None:
        history.append({"epoch": 0, **eval_fn(model)})

    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in perturbed_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            y_hat = _model_forward(model, X)
            task_loss = loss_fn(y_hat, y)
            ewc_loss = 0.0
            for n, p in model.named_parameters():
                if n in fisher:
                    ewc_loss = ewc_loss + (fisher[n] * (p - anchor[n]) ** 2).sum()
            loss = task_loss + 0.5 * ewc_lambda * ewc_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        if eval_fn is not None:
            history.append({"epoch": epoch, **eval_fn(model)})
        if verbose:
            print(f"  ewc phase2 epoch {epoch:02d} | task {task_loss.item():.4f}")
    return history


def train_phase2_tracked(
    model: nn.Module,
    perturbed_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    optimizer_factory: Callable[[nn.Module], torch.optim.Optimizer] | None = None,
    forward_kwargs: dict | None = None,
    eval_fn: Callable[[nn.Module], dict] | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Phase 2 that evaluates ``eval_fn`` after every epoch (epoch 0 = before).

    Same update semantics as ``train_phase2`` but returns the per-epoch
    forgetting/plasticity trajectory, which is what the dynamics figures need.
    """
    model.to(device).train()
    forward_kwargs = forward_kwargs or {}
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters during Phase 2.")
    optimizer = (
        torch.optim.Adam(trainable, lr=lr)
        if optimizer_factory is None
        else optimizer_factory(model)
    )
    loss_fn = nn.MSELoss()

    history: list[dict] = []
    if eval_fn is not None:
        history.append({"epoch": 0, **eval_fn(model)})

    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in perturbed_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            try:
                y_hat = model(X, **forward_kwargs)
            except TypeError:
                y_hat = model(X)
            loss = loss_fn(y_hat, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
            optimizer.step()
        if eval_fn is not None:
            history.append({"epoch": epoch, **eval_fn(model)})
        if verbose and eval_fn is not None:
            print(f"  phase2 epoch {epoch:02d} | clean RMSE {history[-1].get('clean_rmse', float('nan')):.3f}")
    return history


# ----------------------------------------------------------------------------
# MIR -- Maximally Interfered Retrieval (Aljundi et al., NeurIPS 2019).
# Replay-based continual learning: from a memory buffer of original-task
# samples, replay precisely those whose loss would increase the most under a
# virtual update on the new (anomaly) batch -- the maximally interfered ones.
# ----------------------------------------------------------------------------
def train_phase2_mir(
    model: nn.Module,
    perturbed_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    memory_X: torch.Tensor,
    memory_y: torch.Tensor,
    mir_candidates: int = 256,
    mir_replay: int = 64,
    eval_fn: Callable[[nn.Module], dict] | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Phase 2 with MIR replay against catastrophic forgetting.

    ``memory_X/memory_y`` is a buffer of *original-task* (clean) samples. Each
    step: (1) take the anomaly-loss gradient and form a virtual one-step-ahead
    copy of the model; (2) score a random candidate subset of the buffer by the
    *increase* in loss under the virtual model (interference); (3) replay the
    top-``mir_replay`` most-interfered samples jointly with the anomaly batch.

    Returns the per-epoch trajectory (epoch 0 = before adaptation).
    """
    import copy

    model.to(device).train()
    memory_X = memory_X.to(device)
    memory_y = memory_y.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    loss_fn_none = nn.MSELoss(reduction="none")

    history: list[dict] = []
    if eval_fn is not None:
        history.append({"epoch": 0, **eval_fn(model)})

    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in perturbed_loader:
            X, y = X.to(device), y.to(device)

            # (1) Virtual update on the anomaly batch only.
            optimizer.zero_grad()
            loss_new = loss_fn(_model_forward(model, X), y)
            grads = torch.autograd.grad(
                loss_new, [p for p in model.parameters() if p.requires_grad],
                retain_graph=False, allow_unused=True)
            virtual = copy.deepcopy(model)
            with torch.no_grad():
                for p_v, g in zip(
                        [p for p in virtual.parameters() if p.requires_grad], grads):
                    if g is not None:
                        p_v -= lr * g

            # (2) Score buffer candidates by interference (loss increase).
            n_buf = memory_X.shape[0]
            cand = torch.randperm(n_buf, device=device)[:min(mir_candidates, n_buf)]
            with torch.no_grad():
                mb_X, mb_y = memory_X[cand], memory_y[cand]
                l_before = loss_fn_none(_model_forward(model, mb_X), mb_y)
                l_after = loss_fn_none(_model_forward(virtual, mb_X), mb_y)
                interference = l_after - l_before
                k = min(mir_replay, cand.shape[0])
                top = torch.topk(interference, k).indices
                rep_X, rep_y = mb_X[top], mb_y[top]
            del virtual

            # (3) Real update: anomaly batch + replayed interfered samples.
            optimizer.zero_grad()
            loss = loss_fn(_model_forward(model, X), y) \
                + loss_fn(_model_forward(model, rep_X), rep_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        if eval_fn is not None:
            history.append({"epoch": epoch, **eval_fn(model)})
        if verbose:
            print(f"  mir phase2 epoch {epoch:02d} | loss {loss.item():.4f}")
    return history


# ----------------------------------------------------------------------------
# HAT -- Hard Attention to the Task (Serra et al., ICML 2018).
# Parameter-isolation: a learned per-feature attention mask, gated by an
# annealed sigmoid, protects units important to the original task by masking
# the gradient that would otherwise overwrite them.
# ----------------------------------------------------------------------------
def train_phase2_hat(
    model: nn.Module,
    perturbed_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    anchor: dict,
    importance: dict,
    s_max: float = 50.0,
    eval_fn: Callable[[nn.Module], dict] | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Phase 2 with HAT-style hard-attention gradient masking.

    ``importance`` is a per-parameter attention logit (here derived from the
    original-task Fisher information, a standard proxy for unit importance).
    Gradients are attenuated by ``(1 - a)`` where ``a = sigmoid(s * importance)``
    is the hard-attention mask and ``s`` is annealed from ~0 to ``s_max`` across
    training so the mask sharpens toward a hard 0/1 gate. Parameters deemed
    important to the original task are thereby frozen (gradient ~0), isolating
    the new task into the remaining capacity -- the parameter-isolation analogue
    of the Nested LNN's *structural* Level-0 mask.

    ``anchor`` (pre-adaptation weights) is unused for the update but kept in the
    signature for symmetry with EWC and to support a regularised variant.
    """
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    # Normalise importance to [0,1] per tensor for a stable attention logit.
    att_logit = {}
    for n, imp in importance.items():
        mx = imp.max()
        att_logit[n] = imp / mx if mx > 0 else imp

    history: list[dict] = []
    if eval_fn is not None:
        history.append({"epoch": 0, **eval_fn(model)})

    total_steps = max(1, epochs * len(perturbed_loader))
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in perturbed_loader:
            X, y = X.to(device), y.to(device)
            # Anneal s from ~0 -> s_max so the mask hardens over training.
            s = (s_max - 1.0 / s_max) * step / total_steps + 1.0 / s_max
            optimizer.zero_grad()
            loss = loss_fn(_model_forward(model, X), y)
            loss.backward()
            # Hard-attention gradient mask: shrink updates to important units.
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.grad is not None and n in att_logit:
                        a = torch.sigmoid(s * att_logit[n])
                        p.grad.mul_(1.0 - a)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            step += 1
        if eval_fn is not None:
            history.append({"epoch": epoch, **eval_fn(model)})
        if verbose:
            print(f"  hat phase2 epoch {epoch:02d} | task {loss.item():.4f}")
    return history
