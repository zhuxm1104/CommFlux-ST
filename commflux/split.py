"""Train/validation/test split utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData


def split_indices(
    n_cells: int,
    obs: pd.DataFrame | None = None,
    strategy: str = "random",
    sample_key: str | None = None,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Create train/validation/test cell indices.

    Parameters
    ----------
    strategy:
        ``"random"`` splits cells directly. ``"sample"`` splits unique sample
        labels from ``obs[sample_key]`` and assigns all cells from a sample to
        the same partition.
    """

    if n_cells <= 0:
        raise ValueError("n_cells must be positive.")
    if train_frac <= 0 or val_frac < 0 or test_frac < 0:
        raise ValueError("Fractions must be non-negative and train_frac must be positive.")
    total = train_frac + val_frac + test_frac
    if total <= 0:
        raise ValueError("At least one split fraction must be positive.")

    train_frac = train_frac / total
    val_frac = val_frac / total
    rng = np.random.default_rng(seed)

    if strategy == "random":
        labels = np.arange(n_cells)
        units = labels.copy()
        unit_to_indices = {int(idx): np.asarray([idx], dtype=np.int64) for idx in range(n_cells)}
    elif strategy == "sample":
        if obs is None or sample_key is None or sample_key not in obs:
            raise ValueError('strategy="sample" requires obs and a valid sample_key.')
        sample_labels = np.asarray(obs[sample_key].astype(str))
        units = np.unique(sample_labels)
        unit_to_indices = {
            str(unit): np.flatnonzero(sample_labels == unit).astype(np.int64) for unit in units
        }
    else:
        raise ValueError('strategy must be "random" or "sample".')

    shuffled_units = np.asarray(units).copy()
    rng.shuffle(shuffled_units)
    n_units = len(shuffled_units)
    n_train = max(1, int(round(train_frac * n_units)))
    n_val = int(round(val_frac * n_units))
    if n_train + n_val >= n_units and n_units > 1:
        n_val = max(0, n_units - n_train - 1)
    if n_train >= n_units and n_units > 1:
        n_train = n_units - 1

    train_units = shuffled_units[:n_train]
    val_units = shuffled_units[n_train : n_train + n_val]
    test_units = shuffled_units[n_train + n_val :]

    def collect(selected_units: np.ndarray) -> np.ndarray:
        if len(selected_units) == 0:
            return np.asarray([], dtype=np.int64)
        chunks = [unit_to_indices[unit.item() if hasattr(unit, "item") else unit] for unit in selected_units]
        return np.sort(np.concatenate(chunks).astype(np.int64))

    return {
        "train": collect(train_units),
        "val": collect(val_units),
        "test": collect(test_units),
    }


def split_adata(
    adata: AnnData,
    strategy: str = "random",
    sample_key: str | None = None,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Create train/validation/test indices for an AnnData object."""

    return split_indices(
        n_cells=adata.n_obs,
        obs=adata.obs,
        strategy=strategy,
        sample_key=sample_key,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
    )
