"""
Evaluation metrics for RUL prediction and continual-learning forgetting.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def phm_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Asymmetric C-MAPSS prognostics 'Score' (Saxena et al., PHM 2008).

    The standard domain metric for the C-MAPSS RUL challenge. With the
    prediction error d_i = y_pred_i - y_true_i, the score penalises *late*
    predictions (d > 0, over-estimating remaining life -- the unsafe
    direction) more harshly than *early* ones:

        s = sum_i  exp(-d_i / 13) - 1      if d_i <  0   (early)
                   exp( d_i / 10) - 1      if d_i >= 0   (late)

    Lower is better; a perfect predictor scores 0. Unlike RMSE the score is
    unbounded above and dominated by the worst late predictions, which is why
    it is reported alongside RMSE/R^2 for comparability with the PHM
    literature.
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    early = d < 0
    s = np.where(early, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(s))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def backward_transfer(
    rmse_matrix: Sequence[Sequence[float]],
) -> float:
    """Backward Transfer index (Lopez-Paz & Ranzato, 2017), adapted for RMSE.

    R_{i,j} is the *negative* RMSE on task j after learning through task i,
    so that higher is better (consistent with the original accuracy-based BWT).

        BWT = (1 / (T-1)) * sum_{i=1}^{T-1} ( R_{T,i} - R_{i,i} )

    A value of 0 means no forgetting; strongly negative means catastrophic
    forgetting. In our protocol T = 2 (baseline task + anomaly task), so BWT
    reduces to R_{2,1} - R_{1,1} = -RMSE_post_on_clean + RMSE_base_on_clean.
    """
    R = np.asarray(rmse_matrix, dtype=float)
    # Convert RMSE to negative-accuracy convention.
    Rneg = -R
    T = R.shape[0]
    if T < 2:
        return 0.0
    vals = [Rneg[T - 1, i] - Rneg[i, i] for i in range(T - 1)]
    return float(np.mean(vals))


def bwt_two_tasks(rmse_base_on_clean: float, rmse_post_on_clean: float) -> float:
    """Convenience for the standard two-task protocol used in this project.

    Returns rmse_base_on_clean - rmse_post_on_clean. Equal to 0 means no
    forgetting; strongly negative means accuracy dropped after adaptation.
    """
    return float(rmse_base_on_clean - rmse_post_on_clean)
