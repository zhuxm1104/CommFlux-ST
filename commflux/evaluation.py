"""Evaluation metrics for distribution-level state transition predictions."""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance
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


def wasserstein_distance_mean(X: np.ndarray, Y: np.ndarray) -> float:
    """Average one-dimensional Wasserstein distance across features."""

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must be 2D arrays with the same feature dimension.")
    distances = [wasserstein_distance(X[:, dim], Y[:, dim]) for dim in range(X.shape[1])]
    return float(np.mean(distances))


def variance_correlation(X: np.ndarray, Y: np.ndarray) -> float:
    """Correlate per-feature variances between two distributions."""

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must be 2D arrays with the same feature dimension.")
    vx = X.var(axis=0)
    vy = Y.var(axis=0)
    if np.std(vx) < 1e-12 or np.std(vy) < 1e-12:
        return float(1.0 if np.allclose(vx, vy) else 0.0)
    return float(np.corrcoef(vx, vy)[0, 1])


def velocity_cosine_similarity(
    H0: np.ndarray,
    H_pred: np.ndarray,
    H_target: np.ndarray,
) -> float:
    """Mean cosine similarity between predicted and target distribution shifts."""

    H0 = np.asarray(H0, dtype=np.float64)
    H_pred = np.asarray(H_pred, dtype=np.float64)
    H_target = np.asarray(H_target, dtype=np.float64)
    if H0.shape != H_pred.shape:
        raise ValueError("H0 and H_pred must have the same shape.")
    if H_target.ndim != 2 or H_target.shape[1] != H0.shape[1]:
        raise ValueError("H_target must be 2D with the same feature dimension.")
    target_shift = H_target.mean(axis=0, keepdims=True) - H0
    pred_shift = H_pred - H0
    numerator = np.sum(pred_shift * target_shift, axis=1)
    denominator = np.linalg.norm(pred_shift, axis=1) * np.linalg.norm(target_shift, axis=1)
    valid = denominator > 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.mean(numerator[valid] / denominator[valid]))


def deg_recovery_rate(
    X_pred: np.ndarray,
    X_target: np.ndarray,
    X_reference: np.ndarray | None = None,
    top_k: int = 50,
) -> float:
    """Recover top differential-expression genes by mean expression shift.

    If ``X_reference`` is given, DE genes are ranked by absolute target-vs-
    reference mean shift and prediction-vs-reference mean shift. Otherwise,
    genes are ranked by absolute mean expression in ``X_target`` and
    ``X_pred``. The score is top-k set overlap divided by ``top_k``.
    """

    X_pred = np.asarray(X_pred, dtype=np.float64)
    X_target = np.asarray(X_target, dtype=np.float64)
    if X_pred.ndim != 2 or X_target.ndim != 2 or X_pred.shape[1] != X_target.shape[1]:
        raise ValueError("X_pred and X_target must be 2D arrays with the same feature dimension.")
    if X_reference is not None:
        X_reference = np.asarray(X_reference, dtype=np.float64)
        if X_reference.ndim != 2 or X_reference.shape[1] != X_pred.shape[1]:
            raise ValueError("X_reference must be 2D with the same feature dimension.")
        pred_stat = np.abs(X_pred.mean(axis=0) - X_reference.mean(axis=0))
        target_stat = np.abs(X_target.mean(axis=0) - X_reference.mean(axis=0))
    else:
        pred_stat = np.abs(X_pred.mean(axis=0))
        target_stat = np.abs(X_target.mean(axis=0))
    k = min(max(int(top_k), 1), X_pred.shape[1])
    pred_top = set(np.argsort(pred_stat)[::-1][:k].tolist())
    target_top = set(np.argsort(target_stat)[::-1][:k].tolist())
    return float(len(pred_top.intersection(target_top)) / k)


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
