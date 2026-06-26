"""
Adversarial perturbations for Phase 2 (online in-flight adaptation).

Simulates unseen fault signatures not present in the offline pre-training set:
  - Sensor channel amplification (mechanical wear / sensor drift)
  - Gaussian noise injection (thermal turbulence, electrical interference)
  - RUL label compression (accelerated degradation regime)

These perturbations enforce the Sim-to-Real Anomaly requirement from project rules.
"""
from __future__ import annotations

import numpy as np


# Indices in the 17-feature vector:
#   [0:3]  = os1, os2, os3 (operational settings)
#   [3:17] = retained sensors (s2, s3, s4, s7, s8, s9, s11, ..., s21)
# Sensor channels s2..s8 are at positions 3..8 in the feature vector
# (s2=idx3, s3=idx4, s4=idx5, s7=idx6, s8=idx7  -- after dropping s5, s6).
# We apply the perturbation on the first block of retained sensors.
PERTURBED_FEATURE_RANGE = slice(3, 8)


def perturb_phase2(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_samples: int = 500,
    amplify: float = 2.5,
    noise_std: float = 0.15,
    rul_compression: float = 0.30,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the Phase 2 anomaly stream.

    Parameters
    ----------
    X : (N, W, d) clean windows
    y : (N,) clean RUL targets
    n_samples : number of perturbed samples to draw
    amplify : multiplicative factor on selected sensor channels
    noise_std : Gaussian noise std (in normalized space)
    rul_compression : fractional reduction of the RUL target (sim accelerated wear)

    Returns
    -------
    X_pert : (n_samples, W, d) perturbed windows
    y_pert : (n_samples,) compressed RUL targets
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_samples, len(X)), replace=False)
    X_pert = X[idx].copy()
    y_pert = y[idx].copy()

    # Sensor channel amplification.
    X_pert[:, :, PERTURBED_FEATURE_RANGE] *= amplify
    # Gaussian noise (in normalized [0,1] space, so std=0.15 is meaningful).
    X_pert += rng.normal(0.0, noise_std, size=X_pert.shape).astype(np.float32)
    # RUL compression -> simulates accelerated degradation.
    y_pert = (y_pert * (1.0 - rul_compression)).astype(np.float32)

    return X_pert.astype(np.float32), y_pert
