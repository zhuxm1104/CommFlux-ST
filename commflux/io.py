"""Input and preprocessing utilities for spatial transcriptomics data."""

from __future__ import annotations

from pathlib import Path

from anndata import AnnData


def load_h5ad(path: str) -> AnnData:
    """Load an AnnData object from an ``.h5ad`` file.

    Parameters
    ----------
    path:
        Path to the input h5ad file.

    Returns
    -------
    AnnData
        Loaded AnnData object.
    """

    import scanpy as sc

    return sc.read_h5ad(Path(path))


def preprocess_adata(
    adata: AnnData,
    min_genes: int = 100,
    min_cells: int = 5,
    target_sum: float = 1e4,
    n_hvg: int = 2000,
) -> AnnData:
    """Apply minimal single-cell preprocessing while preserving gene names.

    The returned object keeps the full post-filtered gene set and annotates
    highly variable genes without subsetting them. This matters because ligand
    and receptor genes may be required downstream even when they are not selected
    as highly variable.
    """

    import scanpy as sc

    if "spatial" not in adata.obsm:
        raise ValueError('AnnData must contain spatial coordinates in adata.obsm["spatial"].')

    out = adata.copy()
    if "cell_type" not in out.obs:
        out.obs["cell_type"] = "unknown"

    out.var["gene_name_original"] = out.var_names.astype(str)

    sc.pp.filter_cells(out, min_genes=min_genes)
    sc.pp.filter_genes(out, min_cells=min_cells)
    if out.n_obs == 0 or out.n_vars == 0:
        raise ValueError("Preprocessing removed all cells or genes; relax filtering thresholds.")

    sc.pp.normalize_total(out, target_sum=target_sum)
    sc.pp.log1p(out)
    out.raw = out.copy()

    if n_hvg > 0:
        n_top = min(int(n_hvg), out.n_vars)
        sc.pp.highly_variable_genes(out, n_top_genes=n_top, subset=False)
    else:
        out.var["highly_variable"] = False

    return out
