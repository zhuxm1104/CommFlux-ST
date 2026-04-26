"""End-to-end CommFlux-ST pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from anndata import AnnData

from commflux.communication import LRScorer
from commflux.counterfactual import amplify_lr, remove_lr, shuffle_lr
from commflux.flow import ConditionalVectorField, FlowMatchingTrainer, sample_future_state
from commflux.pseudotime import PseudotimeEstimator
from commflux.spatial import SpatialGraph
from commflux.split import split_indices
from commflux.state import PCAStateEncoder, TransitionDataset, build_condition_matrix


class CommFluxST:
    """Minimal spatial communication-conditioned flow matching pipeline."""

    def __init__(
        self,
        lr_table: pd.DataFrame,
        n_state_components: int = 50,
        spatial_k: int = 20,
        pseudotime_neighbors: int = 20,
        max_lr_features: int = 200,
        hidden_dim: int = 256,
        device: str | torch.device | None = None,
    ) -> None:
        self.lr_table = lr_table
        self.n_state_components = int(n_state_components)
        self.spatial_k = int(spatial_k)
        self.pseudotime_neighbors = int(pseudotime_neighbors)
        self.max_lr_features = int(max_lr_features)
        self.hidden_dim = int(hidden_dim)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.H: np.ndarray | None = None
        self.C: np.ndarray | None = None
        self.tau: np.ndarray | None = None
        self.lr_score: np.ndarray | None = None
        self.valid_lr_pairs: pd.DataFrame | None = None
        self.edge_index: np.ndarray | None = None
        self.edge_weight: np.ndarray | None = None
        self.cell_type: np.ndarray | None = None
        self.condition_info: dict | None = None
        self.lr_condition_columns: dict[str, int] = {}
        self.model: ConditionalVectorField | None = None
        self.trainer: FlowMatchingTrainer | None = None
        self.training_history: list[float] = []
        self.final_training_loss: float | None = None
        self.encoder: PCAStateEncoder | None = None
        self.splits: dict[str, np.ndarray] = {}

    def fit_frontend(self, adata: AnnData) -> "CommFluxST":
        """Run state encoding, spatial LR scoring, pseudotime, and conditions."""

        if "spatial" not in adata.obsm:
            raise ValueError('AnnData must contain spatial coordinates in adata.obsm["spatial"].')

        cell_type = (
            np.asarray(adata.obs["cell_type"].astype(str))
            if "cell_type" in adata.obs
            else np.asarray(["unknown"] * adata.n_obs)
        )
        time_labels = adata.obs["time"] if "time" in adata.obs else None

        encoder = PCAStateEncoder(n_components=self.n_state_components)
        H = encoder.fit_transform(adata.X)

        spatial_graph = SpatialGraph(method="knn", k=self.spatial_k)
        edge_index, edge_weight = spatial_graph.fit(np.asarray(adata.obsm["spatial"]))

        lr_scorer = LRScorer(self.lr_table)
        lr_score, valid_lr_pairs = lr_scorer.fit_transform(adata, edge_index, edge_weight)

        pseudo = PseudotimeEstimator(n_neighbors=self.pseudotime_neighbors)
        tau = pseudo.fit_transform(H, time_labels=time_labels)

        C, condition_info = build_condition_matrix(
            lr_score,
            tau,
            cell_type=cell_type,
            max_lr_features=self.max_lr_features,
            return_info=True,
        )

        self.H = H
        self.C = C
        self.tau = tau
        self.lr_score = lr_score
        self.valid_lr_pairs = valid_lr_pairs
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        self.cell_type = cell_type
        self.condition_info = condition_info
        self.lr_condition_columns = self._build_lr_condition_columns(valid_lr_pairs, condition_info)
        self.encoder = encoder
        return self

    def make_splits(
        self,
        strategy: str = "random",
        sample_key: str | None = None,
        obs: pd.DataFrame | None = None,
        train_frac: float = 0.7,
        val_frac: float = 0.15,
        test_frac: float = 0.15,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        """Create and store train/validation/test cell splits."""

        self._require_frontend()
        assert self.H is not None
        self.splits = split_indices(
            n_cells=self.H.shape[0],
            obs=obs,
            strategy=strategy,
            sample_key=sample_key,
            train_frac=train_frac,
            val_frac=val_frac,
            test_frac=test_frac,
            seed=seed,
        )
        return self.splits

    def fit_flow(
        self,
        epochs: int = 50,
        batch_size: int = 256,
        lr: float = 1e-3,
        n_bins: int = 5,
        pairs_per_epoch: int = 20000,
        verbose: bool = True,
        train_indices: Iterable[int] | np.ndarray | None = None,
    ) -> "CommFluxST":
        """Train the conditional flow matching backend."""

        self._require_frontend()
        assert self.H is not None and self.C is not None and self.tau is not None

        train_idx = self._split_or_indices(train_indices, split_name="train")
        dataset = TransitionDataset(
            H=self.H[train_idx],
            C=self.C[train_idx],
            tau=self.tau[train_idx],
            cell_type=None if self.cell_type is None else self.cell_type[train_idx],
            n_bins=n_bins,
            pairs_per_epoch=pairs_per_epoch,
            same_cell_type=True,
        )
        model = ConditionalVectorField(
            state_dim=self.H.shape[1],
            cond_dim=self.C.shape[1],
            hidden_dim=self.hidden_dim,
        )
        trainer = FlowMatchingTrainer(model=model, lr=lr, device=self.device)
        self.training_history = trainer.fit(dataset, epochs=epochs, batch_size=batch_size, verbose=verbose)
        self.final_training_loss = self.training_history[-1] if self.training_history else None
        self.model = trainer.model
        self.trainer = trainer
        return self

    def predict_future(self, cells: Iterable[int] | np.ndarray | None = None, n_steps: int = 100) -> np.ndarray:
        """Predict future states for selected cells."""

        self._require_model()
        assert self.H is not None and self.C is not None and self.model is not None
        idx = self._normalize_cells(cells)
        return sample_future_state(self.model, self.H[idx], self.C[idx], n_steps=n_steps, device=self.device)

    def inverse_transform_state(self, H: np.ndarray) -> np.ndarray:
        """Map state coordinates back to expression space with the fitted encoder."""

        if self.encoder is None:
            raise RuntimeError("fit_frontend must be called before inverse_transform_state.")
        return self.encoder.inverse_transform(H)

    def counterfactual_remove_lr(
        self,
        lr_pair_name: str,
        cells: Iterable[int] | np.ndarray | None = None,
        n_steps: int = 100,
    ) -> np.ndarray:
        """Set one retained LR condition feature to zero and predict future state."""

        return remove_lr(self, lr_pair_name=lr_pair_name, cells=cells, n_steps=n_steps)

    def counterfactual_amplify_lr(
        self,
        lr_pair_name: str,
        factor: float = 2.0,
        cells: Iterable[int] | np.ndarray | None = None,
        n_steps: int = 100,
    ) -> np.ndarray:
        """Amplify one retained LR condition feature and predict future state."""

        return amplify_lr(self, lr_pair_name=lr_pair_name, factor=factor, cells=cells, n_steps=n_steps)

    def counterfactual_shuffle_lr(
        self,
        cells: Iterable[int] | np.ndarray | None = None,
        n_steps: int = 100,
        seed: int | None = None,
    ) -> np.ndarray:
        """Shuffle retained LR condition features across selected cells."""

        return shuffle_lr(self, cells=cells, n_steps=n_steps, seed=seed)

    def save(self, path: str | Path) -> None:
        """Save fitted frontend state and trained flow model to disk."""

        payload = {
            "init": {
                "lr_table": self.lr_table,
                "n_state_components": self.n_state_components,
                "spatial_k": self.spatial_k,
                "pseudotime_neighbors": self.pseudotime_neighbors,
                "max_lr_features": self.max_lr_features,
                "hidden_dim": self.hidden_dim,
            },
            "arrays": {
                "H": self.H,
                "C": self.C,
                "tau": self.tau,
                "lr_score": self.lr_score,
                "edge_index": self.edge_index,
                "edge_weight": self.edge_weight,
                "cell_type": self.cell_type,
            },
            "valid_lr_pairs": self.valid_lr_pairs,
            "condition_info": self.condition_info,
            "lr_condition_columns": self.lr_condition_columns,
            "training_history": self.training_history,
            "final_training_loss": self.final_training_loss,
            "encoder": self.encoder,
            "splits": self.splits,
            "model_state": None if self.model is None else self.model.state_dict(),
            "model_dims": None
            if self.model is None
            else {
                "state_dim": self.model.state_dim,
                "cond_dim": self.model.cond_dim,
                "hidden_dim": self.hidden_dim,
            },
        }
        torch.save(payload, Path(path))

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device | None = None) -> "CommFluxST":
        """Load a model saved by :meth:`save`."""

        payload = torch.load(Path(path), map_location=device or "cpu", weights_only=False)
        init = payload["init"]
        obj = cls(**init, device=device)
        arrays = payload["arrays"]
        obj.H = arrays["H"]
        obj.C = arrays["C"]
        obj.tau = arrays["tau"]
        obj.lr_score = arrays["lr_score"]
        obj.edge_index = arrays["edge_index"]
        obj.edge_weight = arrays["edge_weight"]
        obj.cell_type = arrays["cell_type"]
        obj.valid_lr_pairs = payload["valid_lr_pairs"]
        obj.condition_info = payload["condition_info"]
        obj.lr_condition_columns = payload["lr_condition_columns"]
        obj.training_history = payload["training_history"]
        obj.final_training_loss = payload["final_training_loss"]
        obj.encoder = payload["encoder"]
        obj.splits = payload.get("splits", {})
        model_dims = payload["model_dims"]
        if model_dims is not None and payload["model_state"] is not None:
            obj.model = ConditionalVectorField(
                state_dim=model_dims["state_dim"],
                cond_dim=model_dims["cond_dim"],
                hidden_dim=model_dims["hidden_dim"],
            ).to(obj.device)
            obj.model.load_state_dict(payload["model_state"])
        return obj

    def _build_lr_condition_columns(
        self,
        valid_lr_pairs: pd.DataFrame,
        condition_info: dict,
    ) -> dict[str, int]:
        selected = condition_info["selected_lr_indices"]
        feature_columns = condition_info["lr_feature_columns"]
        mapping: dict[str, int] = {}
        for lr_idx in selected:
            pair_name = str(valid_lr_pairs.iloc[int(lr_idx)]["pair_name"])
            mapping[pair_name] = int(feature_columns[int(lr_idx)])
        return mapping

    def _normalize_cells(self, cells: Iterable[int] | np.ndarray | None) -> np.ndarray:
        self._require_frontend()
        assert self.H is not None
        if cells is None:
            return np.arange(self.H.shape[0], dtype=np.int64)
        idx = np.asarray(list(cells) if not isinstance(cells, np.ndarray) else cells, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError("cells must be a one-dimensional index array.")
        return idx

    def _split_or_indices(
        self,
        indices: Iterable[int] | np.ndarray | None,
        split_name: str,
    ) -> np.ndarray:
        if indices is not None:
            return np.asarray(list(indices) if not isinstance(indices, np.ndarray) else indices, dtype=np.int64)
        if split_name in self.splits and len(self.splits[split_name]) > 0:
            return self.splits[split_name]
        assert self.H is not None
        return np.arange(self.H.shape[0], dtype=np.int64)

    def _require_frontend(self) -> None:
        if self.H is None or self.C is None or self.tau is None:
            raise RuntimeError("fit_frontend must be called before this operation.")

    def _require_model(self) -> None:
        self._require_frontend()
        if self.model is None:
            raise RuntimeError("fit_flow must be called before prediction.")
