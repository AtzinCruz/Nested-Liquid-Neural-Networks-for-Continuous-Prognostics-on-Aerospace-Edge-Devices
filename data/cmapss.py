"""
NASA C-MAPSS dataset loader.

Implements the preprocessing pipeline described in the project scope:
  - Drop 7 near-zero-variance sensors (s1, s5, s6, s10, s16, s18, s19)
  - 17 input features: 3 operational settings + 14 retained sensors
  - Min-Max scaling fit EXCLUSIVELY on the training split (no leakage)
  - Sliding window W = 30, piece-wise linear RUL labels clipped at 125
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# Per project scope: discard near-zero-variance sensors.
DROPPED_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
WINDOW_SIZE = 30
RUL_CLIP = 125

_SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
_OP_COLS = ["os1", "os2", "os3"]
_COLS = ["unit_id", "time_cycle"] + _OP_COLS + _SENSOR_COLS


@dataclass
class CMAPSSScaler:
    """Min-Max scaler fit on training data only."""
    feature_min: np.ndarray
    feature_max: np.ndarray
    feature_cols: list

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        denom = np.where(
            (self.feature_max - self.feature_min) > 1e-8,
            self.feature_max - self.feature_min,
            1.0,
        )
        out[self.feature_cols] = (
            df[self.feature_cols].values - self.feature_min
        ) / denom
        return out


def _read_cmapss_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    # Some C-MAPSS distributions ship 26 columns, others 28 (trailing NaNs).
    df = df.iloc[:, : len(_COLS)]
    df.columns = _COLS
    return df


def _compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Piece-wise linear RUL with clipping at 125 cycles."""
    df = df.copy()
    max_cycle = df.groupby("unit_id")["time_cycle"].transform("max")
    df["RUL"] = (max_cycle - df["time_cycle"]).clip(upper=RUL_CLIP)
    return df


def _make_windows(
    df: pd.DataFrame,
    feature_cols: list,
    window: int = WINDOW_SIZE,
    test_mode: bool = False,
    test_rul: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sliding window segmentation.

    Training mode: every consecutive window (N, W, d) -> per-step RUL of last step.
    Test mode (C-MAPSS): one window per engine (the last `window` cycles) ->
                          per-engine ground-truth RUL from RUL_FDxxx.txt.
    """
    X_list, y_list = [], []
    for i, (uid, g) in enumerate(df.groupby("unit_id", sort=True)):
        feats = g[feature_cols].values.astype(np.float32)
        n = len(feats)
        if test_mode:
            if n < window:
                # Pad short engines at the front (rare).
                pad = np.tile(feats[0:1], (window - n, 1))
                w = np.concatenate([pad, feats], axis=0)
            else:
                w = feats[-window:]
            X_list.append(w)
            assert test_rul is not None
            y_list.append(min(float(test_rul[i]), RUL_CLIP))
        else:
            rul = g["RUL"].values.astype(np.float32)
            for s in range(0, n - window + 1):
                X_list.append(feats[s : s + window])
                y_list.append(rul[s + window - 1])

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    return X, y


def load_cmapss(
    data_dir: str | Path,
    subset: str = "FD001",
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict:
    """Full pipeline: load -> drop sensors -> RUL -> scale -> window.

    Returns a dict with X_train, y_train, X_val, y_val, X_test, y_test,
    feature_cols, scaler.
    """
    data_dir = Path(data_dir)
    train_path = data_dir / f"train_{subset}.txt"
    test_path = data_dir / f"test_{subset}.txt"
    rul_path = data_dir / f"RUL_{subset}.txt"

    for p in (train_path, test_path, rul_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing C-MAPSS file: {p}. See data/README.md for download instructions."
            )

    df_train = _read_cmapss_file(train_path)
    df_test = _read_cmapss_file(test_path)
    test_rul = np.loadtxt(rul_path).flatten()

    # Per scope: drop 7 sensors -> 17 features (14 retained sensors + 3 op settings).
    retained_sensors = [s for s in _SENSOR_COLS if s not in DROPPED_SENSORS]
    feature_cols = _OP_COLS + retained_sensors
    assert len(feature_cols) == 17, f"Expected 17 features, got {len(feature_cols)}"

    df_train = _compute_rul(df_train)

    # Min-Max scaler FIT ONLY ON TRAIN.
    feat = df_train[feature_cols].values
    scaler = CMAPSSScaler(
        feature_min=feat.min(axis=0),
        feature_max=feat.max(axis=0),
        feature_cols=feature_cols,
    )
    df_train = scaler.transform(df_train)
    df_test = scaler.transform(df_test)

    # Engine-level train/val split (prevents leakage across windows of same engine).
    rng = np.random.default_rng(seed)
    unit_ids = df_train["unit_id"].unique()
    rng.shuffle(unit_ids)
    n_val = max(1, int(len(unit_ids) * val_fraction))
    val_ids = set(unit_ids[:n_val].tolist())
    train_ids = set(unit_ids[n_val:].tolist())

    df_tr = df_train[df_train["unit_id"].isin(train_ids)]
    df_val = df_train[df_train["unit_id"].isin(val_ids)]

    X_train, y_train = _make_windows(df_tr, feature_cols)
    X_val, y_val = _make_windows(df_val, feature_cols)
    X_test, y_test = _make_windows(
        df_test, feature_cols, test_mode=True, test_rul=test_rul
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "scaler": scaler,
        "subset": subset,
    }


class CMAPSSDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]
