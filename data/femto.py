"""FEMTO / PRONOSTIA bearing dataset loader (real run-to-failure faults).

Provides a real-fault counterpart to the synthetic C-MAPSS anomaly, addressing
the reviewer concern that the in-flight fault is simulated. The raw FEMTO data
are accelerometer run-to-failure recordings (IEEE PHM 2012 challenge); we use the
`rul_datasets` package (tilman151/rul_datasets) to download and split them, then
extract standard time- and frequency-domain bearing features so the data feed the
same sequence-model pipeline as C-MAPSS.

Raw windows are (2560, 2): 2,560 accelerometer samples x 2 channels (horizontal,
vertical; temperature is dropped as it is missing in the test runs). For each
window we compute 8 features per channel (16 total), then assemble length-`seq_len`
sequences of consecutive windows, matching the C-MAPSS (N, seq_len, n_features)
convention. RUL is capped at `max_rul` (default 125) exactly as for C-MAPSS.

Returns the same bundle dict shape as data.load_cmapss so the existing models,
training loops and metrics work unchanged.
"""
from __future__ import annotations

import numpy as np


# 8 time/frequency features per channel — a standard bearing-degradation set.
def _window_features(win: np.ndarray) -> np.ndarray:
    """win: (samples, channels) -> (channels * 8,) feature vector."""
    x = win.astype(np.float64)                      # (S, C)
    rms = np.sqrt(np.mean(x ** 2, axis=0))
    peak = np.max(np.abs(x), axis=0)
    std = np.std(x, axis=0)
    mean_abs = np.mean(np.abs(x), axis=0)
    # higher-order shape statistics (sensitive to incipient bearing faults)
    mu = np.mean(x, axis=0)
    var = np.var(x, axis=0) + 1e-12
    kurt = np.mean((x - mu) ** 4, axis=0) / var ** 2
    skew = np.mean((x - mu) ** 3, axis=0) / var ** 1.5
    crest = peak / (rms + 1e-12)                     # crest factor
    # spectral energy in the upper half-band (defect frequencies live high)
    spec = np.abs(np.fft.rfft(x, axis=0))
    hi = spec[spec.shape[0] // 2:].sum(axis=0) / (spec.sum(axis=0) + 1e-12)
    feats = np.stack([rms, peak, std, mean_abs, kurt, skew, crest, hi], axis=0)  # (8, C)
    return feats.T.reshape(-1)                        # (C*8,)


def _runs_to_sequences(feat_runs, rul_runs, seq_len):
    """Per-run feature matrices -> stacked (N, seq_len, F) windows + RUL labels."""
    Xs, ys = [], []
    for feats, ruls in zip(feat_runs, rul_runs):
        # feats: (T, F) per-window features for one bearing, in time order.
        if len(feats) < seq_len:
            continue
        for i in range(len(feats) - seq_len + 1):
            Xs.append(feats[i:i + seq_len])
            ys.append(ruls[i + seq_len - 1])          # RUL at the window's end
    return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def _extract_run(feat_run):
    """(T, 2560, 2) raw -> (T, 16) per-window features."""
    return np.stack([_window_features(w) for w in feat_run], axis=0)


def load_femto(fd: int = 1, seq_len: int = 30, max_rul: int = 125):
    """Load FEMTO sub-dataset `fd` (operating condition 1/2/3) as a C-MAPSS-style
    bundle. Requires `rul_datasets` and a one-time data download (~3.6 GB)."""
    from rul_datasets import FemtoReader

    reader = FemtoReader(fd=fd, max_rul=max_rul)
    reader.prepare_data()

    def build(split):
        feat_runs, rul_runs = reader.load_split(split)
        feat_runs = [_extract_run(r) for r in feat_runs]
        seqs = [_runs_to_sequences([f], [r], seq_len)
                for f, r in zip(feat_runs, rul_runs)]
        return seqs  # list of (X_run, y_run), one per bearing

    train_runs = build("dev")
    val_runs = build("val")
    test_runs = build("test")

    def cat(runs):
        return (np.concatenate([X for X, _ in runs]),
                np.concatenate([y for _, y in runs]))

    X_train, y_train = cat(train_runs)
    X_val, y_val = cat(val_runs)
    X_test, y_test = cat(test_runs)

    # Standardise features using train statistics only (no leakage).
    mu = X_train.reshape(-1, X_train.shape[-1]).mean(0)
    sigma = X_train.reshape(-1, X_train.shape[-1]).std(0) + 1e-8

    def norm(arr):
        return (arr - mu) / sigma

    X_train, X_val, X_test = norm(X_train), norm(X_val), norm(X_test)
    test_runs = [(norm(X), y) for X, y in test_runs]

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "test_runs": test_runs,    # per-bearing (X, y) for clean/fault splitting
        "feature_cols": [f"f{i}" for i in range(X_train.shape[-1])],
        "scaler": (mu, sigma),
    }
