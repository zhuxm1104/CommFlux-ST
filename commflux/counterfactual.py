"""Counterfactual perturbations for communication-conditioned predictions."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from anndata import AnnData


def remove_lr(model, lr_pair_name: str, cells: Iterable[int] | np.ndarray | None = None, n_steps: int = 100) -> np.ndarray:
    """Predict future states after setting one retained LR condition to zero."""

    return _predict_with_lr_column(model, lr_pair_name, value="zero", cells=cells, n_steps=n_steps)


def amplify_lr(
    model,
    lr_pair_name: str,
    factor: float = 2.0,
    cells: Iterable[int] | np.ndarray | None = None,
    n_steps: int = 100,
) -> np.ndarray:
    """Predict future states after multiplying one retained LR condition."""

    if factor < 0:
        raise ValueError("factor must be non-negative.")
    return _predict_with_lr_column(model, lr_pair_name, value=float(factor), cells=cells, n_steps=n_steps)


def shuffle_lr(
    model,
    cells: Iterable[int] | np.ndarray | None = None,
    n_steps: int = 100,
    seed: int | None = None,
) -> np.ndarray:
    """Predict future states after permuting retained LR condition columns across cells."""

    from commflux.flow import sample_future_state

    model._require_model()
    idx = model._normalize_cells(cells)
    if not model.lr_condition_columns:
        raise ValueError("No retained LR condition columns are available to shuffle.")
    rng = np.random.default_rng(seed)
    C_cf = model.C[idx].copy()
    lr_cols = np.asarray(sorted(model.lr_condition_columns.values()), dtype=np.int64)
    perm = rng.permutation(C_cf.shape[0])
    C_cf[:, lr_cols] = C_cf[perm][:, lr_cols]
    return sample_future_state(model.model, model.H[idx], C_cf, n_steps=n_steps, device=model.device)


def shuffle_spatial(adata: AnnData, seed: int | None = None) -> AnnData:
    """Return a copy of AnnData with spatial coordinates permuted across cells."""

    if "spatial" not in adata.obsm:
        raise ValueError('AnnData must contain adata.obsm["spatial"].')
    rng = np.random.default_rng(seed)
    out = adata.copy()
    perm = rng.permutation(out.n_obs)
    out.obsm["spatial"] = np.asarray(out.obsm["spatial"])[perm].copy()
    return out


def _predict_with_lr_column(
    model,
    lr_pair_name: str,
    value: str | float,
    cells: Iterable[int] | np.ndarray | None,
    n_steps: int,
) -> np.ndarray:
    from commflux.flow import sample_future_state

    model._require_model()
    if lr_pair_name not in model.lr_condition_columns:
        if model.valid_lr_pairs is not None and lr_pair_name in set(model.valid_lr_pairs["pair_name"].astype(str)):
            raise ValueError(
                f'LR pair "{lr_pair_name}" is valid but was not retained in the condition matrix.'
            )
        raise ValueError(f'LR pair "{lr_pair_name}" is not present in valid ligand-receptor pairs.')

    idx = model._normalize_cells(cells)
    C_cf = model.C[idx].copy()
    col = model.lr_condition_columns[lr_pair_name]
    if value == "zero":
        C_cf[:, col] = 0.0
    else:
        C_cf[:, col] *= float(value)
    return sample_future_state(model.model, model.H[idx], C_cf, n_steps=n_steps, device=model.device)
