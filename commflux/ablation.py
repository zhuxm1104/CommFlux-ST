"""Ablation experiments for CommFlux-ST."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from anndata import AnnData

from commflux.counterfactual import shuffle_spatial
from commflux.evaluation import (
    deg_recovery_rate,
    mean_correlation,
    mmd_rbf,
    pseudotime_direction_score,
    variance_correlation,
    velocity_cosine_similarity,
    wasserstein_distance_mean,
)
from commflux.pipeline import CommFluxST
from commflux.state import build_condition_matrix


@dataclass
class AblationResult:
    """Container returned by ``run_ablation_suite``."""

    table: pd.DataFrame
    models: dict[str, CommFluxST]


def run_ablation_suite(
    adata: AnnData,
    lr_table: pd.DataFrame,
    model_kwargs: dict | None = None,
    flow_kwargs: dict | None = None,
    split_indices: dict[str, np.ndarray] | None = None,
    n_steps: int = 25,
    max_eval_cells: int = 120,
    seed: int = 0,
) -> AblationResult:
    """Train and evaluate five ablation variants.

    Variants are ``full``, ``no_lr``, ``pseudotime_only``, ``random_lr``, and
    ``random_spatial``.
    """

    model_kwargs = dict(model_kwargs or {})
    flow_kwargs = dict(flow_kwargs or {})
    flow_kwargs.setdefault("epochs", 2)
    flow_kwargs.setdefault("batch_size", 128)
    flow_kwargs.setdefault("lr", 1e-3)
    flow_kwargs.setdefault("n_bins", 5)
    flow_kwargs.setdefault("pairs_per_epoch", 1024)
    flow_kwargs.setdefault("verbose", False)

    rng = np.random.default_rng(seed)
    variants = ["full", "no_lr", "pseudotime_only", "random_lr", "random_spatial"]
    models: dict[str, CommFluxST] = {}
    rows: list[dict[str, float | str]] = []

    for variant in variants:
        variant_adata = shuffle_spatial(adata, seed=seed + 17) if variant == "random_spatial" else adata
        model = CommFluxST(lr_table=lr_table, **model_kwargs)
        model.fit_frontend(variant_adata)
        if split_indices is not None:
            model.splits = {key: np.asarray(value, dtype=np.int64) for key, value in split_indices.items()}

        _apply_condition_ablation(model, variant=variant, rng=rng)
        train_indices = None if split_indices is None else split_indices.get("train")
        model.fit_flow(train_indices=train_indices, **flow_kwargs)

        eval_cells = _select_eval_cells(model, split_indices=split_indices, max_eval_cells=max_eval_cells)
        future = model.predict_future(cells=eval_cells, n_steps=n_steps)
        row = _evaluate_variant(model, future=future, eval_cells=eval_cells, variant=variant)
        rows.append(row)
        models[variant] = model

    table = pd.DataFrame(rows)
    return AblationResult(table=table, models=models)


def _apply_condition_ablation(model: CommFluxST, variant: str, rng: np.random.Generator) -> None:
    assert model.lr_score is not None and model.tau is not None
    if variant in {"full", "random_spatial"}:
        return
    if variant == "no_lr":
        C, info = build_condition_matrix(
            model.lr_score,
            model.tau,
            cell_type=model.cell_type,
            max_lr_features=0,
            include_lr=False,
            include_cell_type=True,
            return_info=True,
        )
        model.C = C
        model.condition_info = info
        model.lr_condition_columns = {}
        return
    if variant == "pseudotime_only":
        C, info = build_condition_matrix(
            model.lr_score,
            model.tau,
            cell_type=None,
            max_lr_features=0,
            include_lr=False,
            include_cell_type=False,
            return_info=True,
        )
        model.C = C
        model.condition_info = info
        model.lr_condition_columns = {}
        return
    if variant == "random_lr":
        lr_random = model.lr_score.copy()
        for col in range(lr_random.shape[1]):
            lr_random[:, col] = lr_random[rng.permutation(lr_random.shape[0]), col]
        C, info = build_condition_matrix(
            lr_random,
            model.tau,
            cell_type=model.cell_type,
            max_lr_features=model.max_lr_features,
            include_lr=True,
            include_cell_type=True,
            return_info=True,
        )
        model.lr_score = lr_random
        model.C = C
        model.condition_info = info
        assert model.valid_lr_pairs is not None
        model.lr_condition_columns = model._build_lr_condition_columns(model.valid_lr_pairs, info)
        return
    raise ValueError(f"Unknown ablation variant: {variant}")


def _select_eval_cells(
    model: CommFluxST,
    split_indices: dict[str, np.ndarray] | None,
    max_eval_cells: int,
) -> np.ndarray:
    assert model.H is not None
    if split_indices is not None and len(split_indices.get("test", [])) > 0:
        candidates = np.asarray(split_indices["test"], dtype=np.int64)
    else:
        candidates = np.arange(model.H.shape[0], dtype=np.int64)
    return candidates[: min(max_eval_cells, len(candidates))]


def _evaluate_variant(
    model: CommFluxST,
    future: np.ndarray,
    eval_cells: np.ndarray,
    variant: str,
) -> dict[str, float | str]:
    assert model.H is not None and model.tau is not None
    high_tau_cutoff = float(np.quantile(model.tau, 0.8))
    high_tau_mask = model.tau >= high_tau_cutoff
    target_high = model.H[high_tau_mask]
    current = model.H[eval_cells]

    row: dict[str, float | str] = {
        "variant": variant,
        "final_loss": float(model.final_training_loss or np.nan),
        "mmd_rbf": mmd_rbf(future, target_high),
        "wasserstein": wasserstein_distance_mean(future, target_high),
        "mean_corr": mean_correlation(future, target_high),
        "var_corr": variance_correlation(future, target_high),
        "velocity_cosine": velocity_cosine_similarity(current, future, target_high),
        "pseudotime_direction": pseudotime_direction_score(current, future, model.tau[eval_cells], high_tau_cutoff),
    }

    if model.encoder is not None:
        X_pred = model.inverse_transform_state(future)
        X_target = model.inverse_transform_state(target_high)
        X_ref = model.inverse_transform_state(current)
        row["deg_recovery"] = deg_recovery_rate(X_pred, X_target, X_reference=X_ref, top_k=50)
    else:
        row["deg_recovery"] = np.nan
    return row
