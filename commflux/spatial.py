"""Spatial neighborhood graph construction."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


class SpatialGraph:
    """Build a weighted spatial neighborhood graph.

    The edge convention is ``edge_index[0] = receiver`` and
    ``edge_index[1] = sender``.
    """

    def __init__(
        self,
        method: str = "knn",
        k: int = 20,
        radius: float | None = None,
        sigma: float | None = None,
    ) -> None:
        self.method = method
        self.k = int(k)
        self.radius = radius
        self.sigma = sigma
        self.sigma_: float | None = None

    def fit(self, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Construct a kNN spatial graph from 2D coordinates.

        Parameters
        ----------
        coords:
            Array with shape ``(n_cells, 2)``.

        Returns
        -------
        edge_index:
            Integer array with shape ``(2, n_edges)``.
        edge_weight:
            Gaussian distance-kernel weights with shape ``(n_edges,)``.
        """

        if self.method != "knn":
            raise NotImplementedError('SpatialGraph currently only implements method="knn".')

        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("coords must have shape (n_cells, 2).")
        n_cells = coords.shape[0]
        if n_cells < 2:
            raise ValueError("At least two cells are required to build a spatial graph.")
        if self.k < 1:
            raise ValueError("k must be positive.")

        n_neighbors = min(self.k + 1, n_cells)
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
        nn.fit(coords)
        distances, indices = nn.kneighbors(coords)

        receivers: list[int] = []
        senders: list[int] = []
        dists: list[float] = []
        for receiver in range(n_cells):
            for dist, sender in zip(distances[receiver], indices[receiver]):
                if int(sender) == receiver:
                    continue
                receivers.append(receiver)
                senders.append(int(sender))
                dists.append(float(dist))

        if not dists:
            raise ValueError("No non-self spatial edges were constructed.")

        dist_array = np.asarray(dists, dtype=np.float64)
        sigma = self.sigma
        if sigma is None:
            sigma = float(np.median(dist_array))
        if sigma <= 0:
            sigma = 1.0
        self.sigma_ = float(sigma)

        weights = np.exp(-(dist_array**2) / (2.0 * float(sigma) ** 2)).astype(np.float32)
        edge_index = np.vstack(
            [
                np.asarray(receivers, dtype=np.int64),
                np.asarray(senders, dtype=np.int64),
            ]
        )
        return edge_index, weights
