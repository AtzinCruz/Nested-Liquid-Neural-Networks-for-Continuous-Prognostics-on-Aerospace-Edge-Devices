"""Uncertainty quantification for the Nested LNN at Level-1.

RESS revision Item 1. The Level-0/Level-1 split makes UQ almost free and keeps
the BWT-safeguard intact: the frozen certified Level-0 base is SHARED; only the
small SRAM-resident Level-1 read-out head carries the uncertainty machinery.

Method (heteroscedastic + ensemble)
-----------------------------------
An initial attempt with a *pure deep ensemble* over M independent Level-1 heads
gave near-zero interval width (member std ~2e-5): the frozen base plus the
bounded head suppress member diversity, so an epistemic-only ensemble has no
usable spread for this architecture. We therefore use a HETEROSCEDASTIC Level-1
head that outputs (mu, log var) trained with the Gaussian NLL, capturing the
ALEATORY (sensor-noise) uncertainty directly; an M-member ensemble of such heads
adds the EPISTEMIC term, and total predictive variance = aleatory + epistemic
(law of total variance). Intervals: mu +/- z*sqrt(var_total).

Reports PICP (coverage) and MPIW (mean width) on the CLEAN test set and the
ANOMALY stream, plus a reliability curve. Baseline: heteroscedastic LSTM.

Outputs runs_dynamics/UQ/uq_agg.json (+ raw arrays for figures).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CMAPSSDataset, load_cmapss, perturb_phase2
from models import NestedLNN, build_model
from utils import evaluate, rmse, set_seed, train_offline

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Z90 = 1.6448536269514722  # standard-normal 0.95 quantile -> two-sided 90% PI


def _loaders(bundle, bs=256):
    return (
        DataLoader(CMAPSSDataset(bundle["X_train"], bundle["y_train"]), batch_size=bs, shuffle=True),
        DataLoader(CMAPSSDataset(bundle["X_val"], bundle["y_val"]), batch_size=bs, shuffle=False),
        DataLoader(CMAPSSDataset(bundle["X_test"], bundle["y_test"]), batch_size=bs, shuffle=False),
    )


def _predict(model, loader):
    model.eval()
    out, true = [], []
    with torch.no_grad():
        for X, y in loader:
            out.append(model(X.to(DEVICE)).cpu().numpy().reshape(-1))
            true.append(y.numpy().reshape(-1))
    return np.concatenate(out), np.concatenate(true)


class HeteroHead(torch.nn.Module):
    """Heteroscedastic Level-1 head on a FROZEN Nested base.

    Re-runs the base's (frozen) sensory->CfC recurrence to obtain the final
    command-layer hidden state h, then a small SRAM-resident head outputs
    (mu_residual, log_var). Predicted RUL = frozen Level-0 output + bounded
    residual; predicted aleatory variance = softplus head. Only the head params
    are trainable, so the certified Level-0 base is untouched (BWT safeguard).
    """
    def __init__(self, base: NestedLNN, scale=40.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)            # freeze the entire certified base
        c = base.command_size
        self.mu = torch.nn.Linear(c, 1)
        self.logvar = torch.nn.Linear(c, 1)
        torch.nn.init.zeros_(self.mu.weight); torch.nn.init.zeros_(self.mu.bias)
        self.gate = torch.nn.Parameter(torch.zeros(1))   # 0 at init -> y = y0
        self.register_buffer("scale", torch.tensor(float(scale)))

    def _hidden(self, seq):
        B, T, _ = seq.shape
        h = seq.new_zeros(B, self.base.command_size)
        for t in range(T):
            x_t = self.base.sensory_to_inter(seq[:, t, :])
            h = self.base.cfc(x_t, h)
        return h

    def forward(self, seq):
        with torch.no_grad():
            h = self._hidden(seq)
            y0 = (self.base.output_scale
                  * self.base.command_to_motor(h)).squeeze(-1)  # frozen Level-0 RUL
        resid = self.scale * self.gate * torch.tanh(self.mu(h)).squeeze(-1)
        mu = y0 + resid
        logvar = self.logvar(h).squeeze(-1)
        return mu, logvar


def _gaussian_nll(mu, logvar, y):
    return (0.5 * (logvar + (y - mu) ** 2 / torch.exp(logvar))).mean()


def _train_hetero_head(head: HeteroHead, train_loader, epochs=30, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    head.to(DEVICE).train()
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(epochs):
        for X, y in train_loader:
            opt.zero_grad()
            mu, logvar = head(X.to(DEVICE))
            loss = _gaussian_nll(mu, logvar, y.to(DEVICE).reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()


def _predict_hetero(head: HeteroHead, loader):
    """Returns per-sample mu, aleatory variance (exp logvar), and y_true."""
    head.eval()
    mus, avars, true = [], [], []
    with torch.no_grad():
        for X, y in loader:
            mu, logvar = head(X.to(DEVICE))
            mus.append(mu.cpu().numpy().reshape(-1))
            avars.append(torch.exp(logvar).cpu().numpy().reshape(-1))
            true.append(y.numpy().reshape(-1))
    return np.concatenate(mus), np.concatenate(avars), np.concatenate(true)


def _calibrate_scale(mean, std, y_true, target=0.90, z=Z90):
    """Post-hoc variance scaling: find scalar s so that PICP(s) == target on
    this (validation) set. Standard recalibration; returns s*."""
    resid = np.abs(y_true - mean)
    lo, hi = 0.05, 20.0
    for _ in range(40):
        s = 0.5 * (lo + hi)
        picp = float(np.mean(resid <= z * s * std))
        if picp < target:
            lo = s
        else:
            hi = s
    return 0.5 * (lo + hi)


def _interval_metrics(mean, std, y_true, z=Z90):
    """PICP (coverage), MPIW (mean width), and a calibration curve."""
    lo, hi = mean - z * std, mean + z * std
    picp = float(np.mean((y_true >= lo) & (y_true <= hi)))
    mpiw = float(np.mean(hi - lo))
    # reliability: empirical coverage at a sweep of nominal levels
    nominal = np.linspace(0.05, 0.95, 19)
    emp = []
    for p in nominal:
        zz = float(np.sqrt(2) * torch.erfinv(torch.tensor(p)).item())  # half-level
        l, h = mean - zz * std, mean + zz * std
        emp.append(float(np.mean((y_true >= l) & (y_true <= h))))
    return picp, mpiw, nominal.tolist(), emp


def _total_var(mus, avars):
    """Law of total variance over ensemble members: aleatory mean + epistemic var.

    mus, avars: (M, N) arrays. Returns predictive mean and total std (N,).
    """
    mu = mus.mean(0)
    aleatory = avars.mean(0)            # E[var]
    epistemic = mus.var(0)             # Var[mu]
    return mu, np.sqrt(aleatory + epistemic)


def ensemble_nested(bundle, M=5, base_seed=0):
    train_loader, val_loader, test_loader = _loaders(bundle)

    # 1) train ONE shared, certified base (Phase 1)
    set_seed(base_seed)
    base = build_model("nested_lnn", input_size=bundle["X_train"].shape[-1]).to(DEVICE)
    train_offline(base, train_loader, val_loader, epochs=50, device=DEVICE, verbose=False)

    Xp, yp = perturb_phase2(bundle["X_train"], bundle["y_train"], n_samples=500, seed=1234 + base_seed)
    anom_loader = DataLoader(CMAPSSDataset(Xp, yp), batch_size=256, shuffle=False)

    # 2) M heteroscedastic Level-1 heads on the SHARED frozen base
    cmus, cav, amus, aav, vmus, vav = [], [], [], [], [], []
    y_clean = y_anom = y_val = None
    for m in range(M):
        head = HeteroHead(base)                       # base frozen inside
        _train_hetero_head(head, train_loader, epochs=30, lr=3e-3, seed=100 + m)
        mc, vc, y_clean = _predict_hetero(head, test_loader)
        ma, va, y_anom = _predict_hetero(head, anom_loader)
        mv, vv, y_val = _predict_hetero(head, val_loader)
        cmus.append(mc); cav.append(vc); amus.append(ma); aav.append(va)
        vmus.append(mv); vav.append(vv)
    cmean, cstd = _total_var(np.stack(cmus), np.stack(cav))
    amean, astd = _total_var(np.stack(amus), np.stack(aav))
    vmean, vstd = _total_var(np.stack(vmus), np.stack(vav))
    # post-hoc variance recalibration: scale chosen on the VALIDATION set
    s = _calibrate_scale(vmean, vstd, y_val, target=0.90)
    return dict(clean_mean=cmean, clean_std=cstd * s, y_clean=y_clean,
                anom_mean=amean, anom_std=astd * s, y_anom=y_anom)


class HeteroLSTM(torch.nn.Module):
    """Heteroscedastic LSTM baseline: (mu, log var) head, trained end-to-end."""
    def __init__(self, input_size):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size, 64, num_layers=2, batch_first=True)
        self.mu = torch.nn.Linear(64, 1)
        self.logvar = torch.nn.Linear(64, 1)

    def forward(self, seq):
        h, _ = self.lstm(seq)
        h = h[:, -1, :]
        return self.mu(h).squeeze(-1), self.logvar(h).squeeze(-1)


def ensemble_lstm(bundle, M=5):
    train_loader, val_loader, test_loader = _loaders(bundle)
    Xp, yp = perturb_phase2(bundle["X_train"], bundle["y_train"], n_samples=500, seed=999)
    anom_loader = DataLoader(CMAPSSDataset(Xp, yp), batch_size=256, shuffle=False)
    cmus, cav, amus, aav, vmus, vav = [], [], [], [], [], []
    y_clean = y_anom = y_val = None
    for m in range(M):
        torch.manual_seed(200 + m)
        net = HeteroLSTM(bundle["X_train"].shape[-1]).to(DEVICE)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        net.train()
        for ep in range(50):
            # MSE warm-up for the first 20 epochs so the mean head fits before
            # the NLL is allowed to trade accuracy for variance (otherwise NLL
            # inflates sigma and ignores mu -> RMSE collapses).
            for X, y in train_loader:
                opt.zero_grad()
                mu, logvar = net(X.to(DEVICE))
                yt = y.to(DEVICE).reshape(-1)
                loss = ((mu - yt) ** 2).mean() if ep < 20 else _gaussian_nll(mu, logvar, yt)
                loss.backward(); opt.step()
        net.eval()
        def _pred(loader):
            mus, avars, true = [], [], []
            with torch.no_grad():
                for X, y in loader:
                    mu, lv = net(X.to(DEVICE))
                    mus.append(mu.cpu().numpy().reshape(-1))
                    avars.append(torch.exp(lv).cpu().numpy().reshape(-1))
                    true.append(y.numpy().reshape(-1))
            return np.concatenate(mus), np.concatenate(avars), np.concatenate(true)
        mc, vc, y_clean = _pred(test_loader)
        ma, va, y_anom = _pred(anom_loader)
        mv, vv, y_val = _pred(val_loader)
        cmus.append(mc); cav.append(vc); amus.append(ma); aav.append(va)
        vmus.append(mv); vav.append(vv)
    cmean, cstd = _total_var(np.stack(cmus), np.stack(cav))
    amean, astd = _total_var(np.stack(amus), np.stack(aav))
    vmean, vstd = _total_var(np.stack(vmus), np.stack(vav))
    s = _calibrate_scale(vmean, vstd, y_val, target=0.90)
    cstd, astd = cstd * s, astd * s
    return dict(clean_mean=cmean, clean_std=cstd, y_clean=y_clean,
                anom_mean=amean, anom_std=astd, y_anom=y_anom)


def summarise(name, e):
    picp_c, mpiw_c, nom, emp_c = _interval_metrics(e["clean_mean"], e["clean_std"], e["y_clean"])
    picp_a, mpiw_a, _, emp_a = _interval_metrics(e["anom_mean"], e["anom_std"], e["y_anom"])
    return dict(
        model=name,
        clean=dict(rmse=rmse(e["y_clean"], e["clean_mean"]), picp90=picp_c, mpiw90=mpiw_c),
        anomaly=dict(rmse=rmse(e["y_anom"], e["anom_mean"]), picp90=picp_a, mpiw90=mpiw_a),
        nominal=nom, emp_clean=emp_c, emp_anom=emp_a,
    )


def main():
    out = ROOT / "runs_dynamics" / "UQ"
    out.mkdir(parents=True, exist_ok=True)
    bundle = load_cmapss(ROOT / "data" / "cmapss", subset="FD001")

    print(f"[UQ] device={DEVICE}  training Nested-LNN Level-1 ensemble (M=5)...")
    e_nested = ensemble_nested(bundle, M=5)
    print(f"[UQ] training LSTM ensemble baseline (M=5)...")
    e_lstm = ensemble_lstm(bundle, M=5)

    results = [summarise("Nested-LNN (L1 ensemble)", e_nested),
               summarise("LSTM ensemble", e_lstm)]
    (out / "uq_agg.json").write_text(json.dumps(results, indent=2))

    # raw arrays for the figure (representative-engine interval + calibration)
    np.savez(out / "uq_raw.npz",
             nested_clean_mean=e_nested["clean_mean"], nested_clean_std=e_nested["clean_std"],
             y_clean=e_nested["y_clean"],
             nested_anom_mean=e_nested["anom_mean"], nested_anom_std=e_nested["anom_std"],
             y_anom=e_nested["y_anom"])
    for r in results:
        print(f"  {r['model']:28s} clean PICP={r['clean']['picp90']:.3f} "
              f"MPIW={r['clean']['mpiw90']:.1f}  | anom PICP={r['anomaly']['picp90']:.3f} "
              f"MPIW={r['anomaly']['mpiw90']:.1f}")
    print(f"[UQ] wrote {out/'uq_agg.json'}")


if __name__ == "__main__":
    main()
