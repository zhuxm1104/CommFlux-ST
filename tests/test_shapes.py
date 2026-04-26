from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy import sparse

from commflux.communication import LRScorer
from commflux.flow import ConditionalVectorField
from commflux.pseudotime import PseudotimeEstimator
from commflux.spatial import SpatialGraph
from commflux.state import TransitionDataset


def make_small_adata() -> AnnData:
    rng = np.random.default_rng(3)
    X = rng.poisson(2.0, size=(30, 8)).astype(np.float32)
    adata = AnnData(X=sparse.csr_matrix(X))
    adata.var_names = ["L1", "R1", "L2", "R2", "G1", "G2", "G3", "G4"]
    adata.obsm["spatial"] = rng.normal(size=(30, 2)).astype(np.float32)
    adata.obs["cell_type"] = rng.choice(["a", "b"], size=30)
    return adata


def test_spatial_graph_shape_and_no_self_loop() -> None:
    adata = make_small_adata()
    edge_index, edge_weight = SpatialGraph(k=4).fit(adata.obsm["spatial"])
    assert edge_index.shape[0] == 2
    assert edge_index.shape[1] == edge_weight.shape[0]
    assert not np.any(edge_index[0] == edge_index[1])
    assert np.all(edge_weight > 0)


def test_lr_scorer_shape() -> None:
    adata = make_small_adata()
    edge_index, edge_weight = SpatialGraph(k=3).fit(adata.obsm["spatial"])
    lr_table = pd.DataFrame(
        {
            "ligand": ["L1", "L2", "missing"],
            "receptor": ["R1", "R2", "R1"],
            "pair_name": ["L1_R1", "L2_R2", "missing_R1"],
        }
    )
    score, valid = LRScorer(lr_table).fit_transform(adata, edge_index, edge_weight)
    assert score.shape == (adata.n_obs, 2)
    assert valid.shape[0] == 2


def test_pseudotime_range() -> None:
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(40, 5))
    tau = PseudotimeEstimator(n_neighbors=6).fit_transform(Z)
    assert tau.shape == (40,)
    assert tau.min() >= 0.0
    assert tau.max() <= 1.0


def test_transition_dataset_shapes() -> None:
    rng = np.random.default_rng(5)
    H = rng.normal(size=(50, 6)).astype(np.float32)
    C = rng.normal(size=(50, 4)).astype(np.float32)
    tau = np.linspace(0, 1, 50)
    cell_type = np.where(tau < 0.5, "a", "b")
    dataset = TransitionDataset(H, C, tau, cell_type=cell_type, n_bins=5, pairs_per_epoch=100)
    item = dataset[0]
    assert set(item) == {"h0", "h1", "cond"}
    assert item["h0"].shape == (6,)
    assert item["h1"].shape == (6,)
    assert item["cond"].shape == (4,)
    assert item["h0"].dtype == torch.float32


def test_conditional_vector_field_output_shape() -> None:
    model = ConditionalVectorField(state_dim=7, cond_dim=5, hidden_dim=16, n_layers=2, time_embed_dim=8)
    h = torch.randn(11, 7)
    t = torch.rand(11, 1)
    c = torch.randn(11, 5)
    out = model(h, t, c)
    assert out.shape == h.shape
