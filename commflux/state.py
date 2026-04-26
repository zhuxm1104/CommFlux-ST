"""State representations, condition construction, and transition sampling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


class PCAStateEncoder:
    """Encode expression matrices into low-dimensional PCA states."""

    def __init__(self, n_components: int = 50) -> None:
        self.n_components = int(n_components)
        self.n_components_: int | None = None
        self.model_: PCA | None = None

    def fit_transform(self, X: np.ndarray | sparse.spmatrix) -> np.ndarray:
        """Fit PCA and return state matrix ``Z``.

        Sparse inputs are densified for this minimal research prototype.
        """

        if sparse.issparse(X):
            X_arr = X.toarray()
        else:
            X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError("X must have shape (n_cells, n_genes).")

        n_cells, n_genes = X_arr.shape
        n_components = min(self.n_components, n_cells, n_genes)
        if n_components < 1:
            raise ValueError("X must contain at least one cell and one gene.")

        model = PCA(n_components=n_components)
        Z = model.fit_transform(X_arr.astype(np.float32, copy=False))
        self.n_components_ = int(n_components)
        self.model_ = model
        return Z.astype(np.float32, copy=False)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Map PCA states back to the original expression feature space."""

        if self.model_ is None:
            raise RuntimeError("PCAStateEncoder must be fitted before inverse_transform.")
        Z = np.asarray(Z, dtype=np.float32)
        if Z.ndim != 2:
            raise ValueError("Z must have shape (n_cells, n_components).")
        X = self.model_.inverse_transform(Z)
        return X.astype(np.float32, copy=False)


def build_condition_matrix(
    lr_score: np.ndarray,
    tau: np.ndarray,
    cell_type: np.ndarray | pd.Series | list[str] | None = None,
    max_lr_features: int = 200,
    include_lr: bool = True,
    include_cell_type: bool = True,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Build standardized conditioning features for flow matching.

    The condition matrix contains top-variance ligand-receptor scores, one
    pseudotime column, and optional cell-type one-hot columns.
    """

    lr_score = np.asarray(lr_score, dtype=np.float32)
    tau = np.asarray(tau, dtype=np.float32).reshape(-1)
    if lr_score.ndim != 2:
        raise ValueError("lr_score must have shape (n_cells, n_lr_pairs).")
    if lr_score.shape[0] != tau.shape[0]:
        raise ValueError("lr_score and tau must have the same number of cells.")

    n_cells, n_lr = lr_score.shape
    n_keep = min(max(int(max_lr_features), 0), n_lr) if include_lr else 0
    if n_keep > 0:
        variances = np.var(lr_score, axis=0)
        selected_lr = np.argsort(variances)[::-1][:n_keep]
        lr_part = lr_score[:, selected_lr]
    else:
        selected_lr = np.asarray([], dtype=np.int64)
        lr_part = np.empty((n_cells, 0), dtype=np.float32)

    parts = [lr_part, tau[:, None]]
    info: dict[str, Any] = {
        "selected_lr_indices": selected_lr.astype(np.int64),
        "lr_feature_columns": {int(lr_idx): int(pos) for pos, lr_idx in enumerate(selected_lr)},
        "tau_column": int(n_keep),
        "cell_type_columns": {},
        "cell_type_categories": [],
    }

    if cell_type is not None and include_cell_type:
        ct = pd.Series(np.asarray(cell_type).astype(str), name="cell_type")
        if len(ct) != n_cells:
            raise ValueError("cell_type length must match number of cells.")
        one_hot_df = pd.get_dummies(ct, dtype=np.float32)
        start = n_keep + 1
        info["cell_type_columns"] = {
            str(category): int(start + offset) for offset, category in enumerate(one_hot_df.columns)
        }
        info["cell_type_categories"] = [str(category) for category in one_hot_df.columns]
        parts.append(one_hot_df.to_numpy(dtype=np.float32))

    C_raw = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    scaler = StandardScaler()
    C = scaler.fit_transform(C_raw).astype(np.float32, copy=False)
    info["scaler"] = scaler
    info["raw_dim"] = int(C_raw.shape[1])

    if return_info:
        return C, info
    return C


class TransitionDataset(Dataset):
    """Sample adjacent-pseudotime state-transition pairs for flow matching."""

    def __init__(
        self,
        H: np.ndarray,
        C: np.ndarray,
        tau: np.ndarray,
        cell_type: np.ndarray | pd.Series | list[str] | None = None,
        n_bins: int = 5,
        pairs_per_epoch: int = 20000,
        same_cell_type: bool = True,
    ) -> None:
        self.H = np.asarray(H, dtype=np.float32)
        self.C = np.asarray(C, dtype=np.float32)
        self.tau = np.asarray(tau, dtype=np.float32).reshape(-1)
        if self.H.ndim != 2 or self.C.ndim != 2:
            raise ValueError("H and C must be two-dimensional arrays.")
        if not (self.H.shape[0] == self.C.shape[0] == self.tau.shape[0]):
            raise ValueError("H, C, and tau must contain the same number of cells.")

        self.n_cells = self.H.shape[0]
        self.pairs_per_epoch = int(pairs_per_epoch)
        self.same_cell_type = bool(same_cell_type and cell_type is not None)
        self.cell_type = None if cell_type is None else np.asarray(cell_type).astype(str)
        if self.cell_type is not None and len(self.cell_type) != self.n_cells:
            raise ValueError("cell_type length must match number of cells.")

        effective_bins = min(max(int(n_bins), 2), self.n_cells)
        order = np.argsort(self.tau, kind="mergesort")
        self.bins = [np.asarray(chunk, dtype=np.int64) for chunk in np.array_split(order, effective_bins)]
        self.bins = [chunk for chunk in self.bins if len(chunk) > 0]
        if len(self.bins) < 2:
            raise ValueError("At least two non-empty pseudotime bins are required.")

        self.type_to_bin_indices: list[dict[str, np.ndarray]] = []
        if self.cell_type is not None:
            for bin_indices in self.bins:
                by_type: dict[str, list[int]] = {}
                for idx in bin_indices:
                    by_type.setdefault(str(self.cell_type[idx]), []).append(int(idx))
                self.type_to_bin_indices.append(
                    {key: np.asarray(values, dtype=np.int64) for key, values in by_type.items()}
                )
        self.rng = np.random.default_rng()

    def __len__(self) -> int:
        return self.pairs_per_epoch

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        del idx
        k = int(self.rng.integers(0, len(self.bins) - 1))
        source_bin = self.bins[k]
        target_bin = self.bins[k + 1]

        source_idx = int(self.rng.choice(source_bin))
        candidates = target_bin
        if self.same_cell_type and self.cell_type is not None:
            source_type = str(self.cell_type[source_idx])
            typed_candidates = self.type_to_bin_indices[k + 1].get(source_type)
            if typed_candidates is not None and len(typed_candidates) > 0:
                candidates = typed_candidates
        target_idx = int(self.rng.choice(candidates))

        return {
            "h0": torch.as_tensor(self.H[source_idx], dtype=torch.float32),
            "h1": torch.as_tensor(self.H[target_idx], dtype=torch.float32),
            "cond": torch.as_tensor(self.C[source_idx], dtype=torch.float32),
        }
