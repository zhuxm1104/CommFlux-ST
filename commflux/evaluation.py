"""Evaluation metrics for distribution-level state transition predictions."""

from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel


def mmd_rbf(X: np.ndarray, Y: np.ndarray, gamma: float | None = None) -> float:
    """Compute biased maximum mean discrepancy with an RBF kernel.

    Parameters
    ----------
    X, Y:
        Two sample matrices with the same feature dimension.
    gamma:
        RBF kernel coefficient. Defaults to ``1 / n_features``.
    """

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must be 2D arrays with the same feature dimension.")
    if gamma is None:
        gamma = 1.0 / max(X.shape[1], 1)

    kxx = rbf_kernel(X, X, gamma=gamma).mean()
    kyy = rbf_kernel(Y, Y, gamma=gamma).mean()
    kxy = rbf_kernel(X, Y, gamma=gamma).mean()
    return float(kxx + kyy - 2.0 * kxy)


def mean_correlation(X: np.ndarray, Y: np.ndarray) -> float:
    """Correlate per-dimension means between predicted and target distributions."""

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must be 2D arrays with the same feature dimension.")

    mx = X.mean(axis=0)
    my = Y.mean(axis=0)
    if np.std(mx) < 1e-12 or np.std(my) < 1e-12:
        return float(1.0 if np.allclose(mx, my) else 0.0)
    return float(np.corrcoef(mx, my)[0, 1])


def pseudotime_direction_score(
    H0: np.ndarray,
    H_pred: np.ndarray,
    tau0: np.ndarray,
    tau_target_mean: float,
) -> float:
    """Score whether predictions move closer to a high-pseudotime state center.

    The target center is estimated from observed states whose pseudotime is at
    least ``tau_target_mean``. The score is the fraction of cells for which the
    predicted state is closer to that center than the original state.
    """

    H0 = np.asarray(H0, dtype=np.float64)
    H_pred = np.asarray(H_pred, dtype=np.float64)
    tau0 = np.asarray(tau0, dtype=np.float64).reshape(-1)
    if H0.shape != H_pred.shape:
        raise ValueError("H0 and H_pred must have the same shape.")
    if H0.shape[0] != tau0.shape[0]:
        raise ValueError("tau0 length must match number of states.")

    target_mask = tau0 >= float(tau_target_mean)
    if not np.any(target_mask):
        target_mask = tau0 >= np.quantile(tau0, 0.75)
    target_center = H0[target_mask].mean(axis=0)
    before = np.linalg.norm(H0 - target_center[None, :], axis=1)
    after = np.linalg.norm(H_pred - target_center[None, :], axis=1)
    return float(np.mean(after < before))
