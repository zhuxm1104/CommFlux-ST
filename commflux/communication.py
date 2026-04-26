"""Ligand-receptor communication scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse
from sklearn.preprocessing import StandardScaler


class LRScorer:
    """Compute spatially weighted ligand-receptor scores.

    For receiver cell ``i`` and pair ``(l, r)``, the score is
    ``sum_j w(i, j) * expr(j, l) * expr(i, r)`` over sender neighbors ``j``.
    This is an original minimal implementation inspired by CCC-style spatial
    communication scoring and does not call external communication packages.
    """

    def __init__(self, lr_table: pd.DataFrame, standardize: str = "zscore") -> None:
        required = {"ligand", "receptor"}
        missing = required.difference(lr_table.columns)
        if missing:
            raise ValueError(f"lr_table is missing required columns: {sorted(missing)}")

        table = lr_table.copy()
        if "pair_name" not in table.columns:
            table["pair_name"] = table["ligand"].astype(str) + "_" + table["receptor"].astype(str)

        self.lr_table = table.reset_index(drop=True)
        self.standardize = standardize
        self.valid_lr_pairs_: pd.DataFrame | None = None

    def fit_transform(
        self,
        adata: AnnData,
        edge_index: np.ndarray,
        edge_weight: np.ndarray,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Score valid ligand-receptor pairs for all cells.

        Parameters
        ----------
        adata:
            AnnData with expression matrix ``adata.X`` and gene names in
            ``adata.var_names``.
        edge_index:
            Array with shape ``(2, n_edges)`` where row 0 is receiver and row 1
            is sender.
        edge_weight:
            Edge weights with shape ``(n_edges,)``.
        """

        if edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape (2, n_edges).")
        if edge_index.shape[1] != len(edge_weight):
            raise ValueError("edge_index and edge_weight have inconsistent edge counts.")

        n_cells = adata.n_obs
        gene_to_idx = {str(gene): idx for idx, gene in enumerate(adata.var_names.astype(str))}

        valid_mask = self.lr_table["ligand"].astype(str).isin(gene_to_idx) & self.lr_table[
            "receptor"
        ].astype(str).isin(gene_to_idx)
        valid = self.lr_table.loc[valid_mask].copy().reset_index(drop=True)
        if valid.empty:
            raise ValueError(
                "No valid ligand-receptor pairs were found in adata.var_names. "
                "Check lr_table ligand/receptor names and preprocessing gene retention."
            )

        ligands = valid["ligand"].astype(str).to_numpy()
        receptors = valid["receptor"].astype(str).to_numpy()
        unique_ligands = pd.Index(ligands).drop_duplicates().to_list()
        unique_receptors = pd.Index(receptors).drop_duplicates().to_list()

        ligand_indices = np.asarray([gene_to_idx[g] for g in unique_ligands], dtype=np.int64)
        receptor_indices = np.asarray([gene_to_idx[g] for g in unique_receptors], dtype=np.int64)
        ligand_pos = {gene: pos for pos, gene in enumerate(unique_ligands)}
        receptor_pos = {gene: pos for pos, gene in enumerate(unique_receptors)}

        X = adata.X
        if sparse.issparse(X):
            X_cols = X.tocsc()
            ligand_expr = X_cols[:, ligand_indices].toarray().astype(np.float32, copy=False)
            receptor_expr = X_cols[:, receptor_indices].toarray().astype(np.float32, copy=False)
        else:
            X_arr = np.asarray(X, dtype=np.float32)
            ligand_expr = X_arr[:, ligand_indices]
            receptor_expr = X_arr[:, receptor_indices]

        receivers = np.asarray(edge_index[0], dtype=np.int64)
        senders = np.asarray(edge_index[1], dtype=np.int64)
        weights = np.asarray(edge_weight, dtype=np.float32)
        W = sparse.csr_matrix((weights, (receivers, senders)), shape=(n_cells, n_cells))
        weighted_ligands = W @ ligand_expr

        lr_score = np.empty((n_cells, len(valid)), dtype=np.float32)
        for pair_idx, (ligand, receptor) in enumerate(zip(ligands, receptors)):
            l_col = ligand_pos[str(ligand)]
            r_col = receptor_pos[str(receptor)]
            lr_score[:, pair_idx] = weighted_ligands[:, l_col] * receptor_expr[:, r_col]

        if self.standardize == "zscore":
            mean = lr_score.mean(axis=0, keepdims=True)
            std = lr_score.std(axis=0, keepdims=True)
            std[std < 1e-8] = 1.0
            lr_score = (lr_score - mean) / std
        elif self.standardize == "log1p":
            lr_score = np.log1p(np.maximum(lr_score, 0.0))
        elif self.standardize in {"none", None}:
            pass
        else:
            raise ValueError('standardize must be one of "zscore", "log1p", or "none".')

        self.valid_lr_pairs_ = valid
        return lr_score.astype(np.float32, copy=False), valid


class TFActivityEstimator:
    """Estimate transcription-factor activity from target gene sets.

    The minimal implementation computes per-cell mean expression of available
    target genes for each TF, then z-scores each TF activity across cells.
    """

    def __init__(self, tf_targets: dict[str, list[str]]) -> None:
        if not tf_targets:
            raise ValueError("tf_targets must contain at least one TF target set.")
        self.tf_targets = {str(tf): [str(g) for g in genes] for tf, genes in tf_targets.items()}
        self.valid_targets_: dict[str, list[str]] = {}
        self.tf_names_: list[str] = []

    def fit_transform(self, adata: AnnData) -> tuple[np.ndarray, pd.DataFrame]:
        """Return z-scored TF activities with shape ``(n_cells, n_valid_tfs)``."""

        scores, names, valid_targets = _score_gene_sets(adata, self.tf_targets)
        self.tf_names_ = names
        self.valid_targets_ = valid_targets
        meta = pd.DataFrame({"tf": names, "n_targets": [len(valid_targets[name]) for name in names]})
        return scores, meta


class TargetModuleScorer:
    """Score named target modules by mean target expression z-score."""

    def __init__(self, modules: dict[str, list[str]]) -> None:
        if not modules:
            raise ValueError("modules must contain at least one target module.")
        self.modules = {str(name): [str(g) for g in genes] for name, genes in modules.items()}
        self.valid_targets_: dict[str, list[str]] = {}
        self.module_names_: list[str] = []

    def fit_transform(self, adata: AnnData) -> tuple[np.ndarray, pd.DataFrame]:
        """Return z-scored module scores with shape ``(n_cells, n_valid_modules)``."""

        scores, names, valid_targets = _score_gene_sets(adata, self.modules)
        self.module_names_ = names
        self.valid_targets_ = valid_targets
        meta = pd.DataFrame({"module": names, "n_targets": [len(valid_targets[name]) for name in names]})
        return scores, meta


def _score_gene_sets(
    adata: AnnData,
    gene_sets: dict[str, list[str]],
) -> tuple[np.ndarray, list[str], dict[str, list[str]]]:
    gene_to_idx = {str(gene): idx for idx, gene in enumerate(adata.var_names.astype(str))}
    X = adata.X.tocsc() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    names: list[str] = []
    columns: list[np.ndarray] = []
    valid_targets: dict[str, list[str]] = {}
    for name, genes in gene_sets.items():
        valid = [gene for gene in genes if gene in gene_to_idx]
        if not valid:
            continue
        idx = np.asarray([gene_to_idx[gene] for gene in valid], dtype=np.int64)
        if sparse.issparse(X):
            values = np.asarray(X[:, idx].mean(axis=1)).reshape(-1)
        else:
            values = X[:, idx].mean(axis=1)
        names.append(name)
        columns.append(values.astype(np.float32, copy=False))
        valid_targets[name] = valid
    if not columns:
        raise ValueError("No target genes from the provided gene sets were found in adata.var_names.")
    raw = np.column_stack(columns).astype(np.float32, copy=False)
    scores = StandardScaler().fit_transform(raw).astype(np.float32, copy=False)
    return scores, names, valid_targets
