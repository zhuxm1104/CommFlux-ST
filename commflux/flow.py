"""Conditional flow matching model and training utilities."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding for scalar flow time ``t``."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        if dim < 2:
            raise ValueError("time embedding dim must be at least 2.")
        self.dim = int(dim)
        half = self.dim // 2
        frequencies = torch.exp(torch.linspace(0.0, np.log(1000.0), half))
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t[:, None]
        if t.ndim != 2 or t.shape[1] != 1:
            raise ValueError("t must have shape (batch,) or (batch, 1).")
        angles = t * self.frequencies[None, :]
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if emb.shape[1] < self.dim:
            emb = torch.nn.functional.pad(emb, (0, self.dim - emb.shape[1]))
        return emb


class MLP(nn.Module):
    """Simple ReLU MLP."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1.")
        layers: list[nn.Module] = []
        dim = input_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(nn.ReLU())
            dim = hidden_dim
        layers.append(nn.Linear(dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConditionalVectorField(nn.Module):
    """Neural vector field ``v_theta(h_t, t | c)``."""

    def __init__(
        self,
        state_dim: int,
        cond_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 3,
        time_embed_dim: int = 32,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.cond_dim = int(cond_dim)
        self.time_embedding = TimeEmbedding(time_embed_dim)
        self.net = MLP(
            input_dim=self.state_dim + self.cond_dim + time_embed_dim,
            output_dim=self.state_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        )

    def forward(self, h_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if h_t.ndim != 2 or cond.ndim != 2:
            raise ValueError("h_t and cond must have shape (batch, dim).")
        t_emb = self.time_embedding(t.to(dtype=h_t.dtype, device=h_t.device))
        x = torch.cat([h_t, t_emb, cond], dim=-1)
        return self.net(x)


class FlowMatchingTrainer:
    """Train a conditional vector field with linear interpolation flow matching."""

    def __init__(
        self,
        model: ConditionalVectorField,
        lr: float = 1e-3,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_history: list[float] = []

    def train_epoch(self, loader: Iterable[dict[str, torch.Tensor]]) -> float:
        """Run one training epoch and return mean loss."""

        self.model.train()
        losses: list[float] = []
        for batch in loader:
            h0 = batch["h0"].to(self.device)
            h1 = batch["h1"].to(self.device)
            cond = batch["cond"].to(self.device)
            t = torch.rand(h0.shape[0], 1, device=self.device)

            h_t = (1.0 - t) * h0 + t * h1
            target_velocity = h1 - h0
            pred_velocity = self.model(h_t, t, cond)
            loss = torch.mean((pred_velocity - target_velocity) ** 2)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.detach().cpu()))

        epoch_loss = float(np.mean(losses)) if losses else float("nan")
        self.loss_history.append(epoch_loss)
        return epoch_loss

    def fit(
        self,
        dataset: Dataset,
        epochs: int = 50,
        batch_size: int = 256,
        num_workers: int = 0,
        verbose: bool = True,
    ) -> list[float]:
        """Fit the vector field on a transition dataset."""

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        iterator = range(int(epochs))
        if verbose:
            iterator = tqdm(iterator, desc="flow matching", leave=False)
        for _ in iterator:
            loss = self.train_epoch(loader)
            if verbose:
                iterator.set_postfix(loss=f"{loss:.4f}")
        return self.loss_history


@torch.no_grad()
def sample_future_state(
    model: ConditionalVectorField,
    H0: np.ndarray | torch.Tensor,
    C: np.ndarray | torch.Tensor,
    n_steps: int = 100,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Integrate the learned vector field from ``t=0`` to ``t=1`` with Euler steps."""

    model_device = next(model.parameters()).device
    use_device = torch.device(device) if device is not None else model_device
    model = model.to(use_device)
    model.eval()

    h = torch.as_tensor(H0, dtype=torch.float32, device=use_device).clone()
    cond = torch.as_tensor(C, dtype=torch.float32, device=use_device)
    if h.ndim != 2 or cond.ndim != 2:
        raise ValueError("H0 and C must have shape (n_cells, dim).")
    if h.shape[0] != cond.shape[0]:
        raise ValueError("H0 and C must have the same number of cells.")

    steps = max(int(n_steps), 1)
    dt = 1.0 / steps
    for step in range(steps):
        t_value = torch.full((h.shape[0], 1), step / steps, dtype=torch.float32, device=use_device)
        h = h + dt * model(h, t_value, cond)
    return h.detach().cpu().numpy()
