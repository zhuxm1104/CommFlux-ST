"""Pseudotime estimation on a state-space kNN graph."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


class PseudotimeEstimator:
    """Estimate normalized graph-distance pseudotime from a root cell."""

    def __init__(
        self,
        n_neighbors: int = 20,
        root_strategy: str = "first_time_or_min_pc1",
    ) -> None:
        self.n_neighbors = int(n_neighbors)
        self.root_strategy = root_strategy
        self.root_index_: int | None = None

    def fit_transform(self, Z: np.ndarray, time_labels: np.ndarray | pd.Series | None = None) -> np.ndarray:
        """Estimate pseudotime in ``[0, 1]``.

        Parameters
        ----------
        Z:
            State matrix with shape ``(n_cells, latent_dim)``.
        time_labels:
            Optional time labels. If provided, the first cell from the earliest
            label is used as the root.
        """

        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim != 2:
            raise ValueError("Z must have shape (n_cells, latent_dim).")
        n_cells = Z.shape[0]
        if n_cells == 0:
            raise ValueError("Z must contain at least one cell.")
        if n_cells == 1:
            self.root_index_ = 0
            return np.zeros(1, dtype=np.float32)

        root = self._select_root(Z, time_labels)
        self.root_index_ = int(root)

        n_neighbors = min(max(self.n_neighbors, 1) + 1, n_cells)
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
        nn.fit(Z)
        distances, indices = nn.kneighbors(Z)

        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for i in range(n_cells):
            for dist, j in zip(distances[i], indices[i]):
                if int(j) == i:
                    continue
                rows.append(i)
                cols.append(int(j))
                data.append(float(dist))

        graph = sparse.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))
        graph = graph.maximum(graph.T)

        dist = dijkstra(csgraph=graph, directed=False, indices=root)
        finite = np.isfinite(dist)
        if not finite.any():
            dist = np.zeros_like(dist)
        else:
            max_finite = float(np.max(dist[finite]))
            dist[~finite] = max_finite

        min_dist = float(np.min(dist))
        max_dist = float(np.max(dist))
        if max_dist <= min_dist:
            tau = np.zeros(n_cells, dtype=np.float32)
        else:
            tau = ((dist - min_dist) / (max_dist - min_dist)).astype(np.float32)
        return tau

    def _select_root(self, Z: np.ndarray, time_labels: np.ndarray | pd.Series | None) -> int:
        if time_labels is not None:
            labels = np.asarray(time_labels)
            if len(labels) != Z.shape[0]:
                raise ValueError("time_labels length must match number of cells.")
            series = pd.Series(labels)
            earliest = sorted(series.dropna().unique().tolist())[0]
            return int(np.flatnonzero(series.to_numpy() == earliest)[0])

        if Z.shape[1] == 1:
            pc1 = Z[:, 0]
        else:
            pc1 = PCA(n_components=1).fit_transform(Z)[:, 0]
        return int(np.argmin(pc1))
