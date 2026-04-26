"""Run a minimal CommFlux-ST demo on synthetic or user-provided data."""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores.*",
    category=UserWarning,
    module="joblib.externals.loky.backend.context",
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from anndata import AnnData

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from commflux.evaluation import mean_correlation, mmd_rbf, pseudotime_direction_score
from commflux.io import load_h5ad, preprocess_adata
from commflux.pipeline import CommFluxST


def make_synthetic_adata(
    n_cells: int = 800,
    n_genes: int = 300,
    n_lr_pairs: int = 5,
    seed: int = 7,
) -> tuple[AnnData, pd.DataFrame]:
    """Create a toy spatial transcriptomics dataset with LR-pseudotime signal."""

    rng = np.random.default_rng(seed)
    tau_true = np.sort(rng.uniform(0.0, 1.0, size=n_cells))
    rng.shuffle(tau_true)
    coords = np.column_stack(
        [
            12.0 * tau_true + rng.normal(0.0, 0.45, size=n_cells),
            3.0 * np.sin(2.0 * np.pi * tau_true) + rng.normal(0.0, 0.55, size=n_cells),
        ]
    ).astype(np.float32)

    cell_type = np.where(
        tau_true < 0.34,
        "early",
        np.where(tau_true < 0.68, "intermediate", "late"),
    )
    type_shift = {"early": -0.25, "intermediate": 0.0, "late": 0.25}

    lr_genes = []
    for idx in range(n_lr_pairs):
        lr_genes.extend([f"LIG{idx}", f"REC{idx}"])
    other_genes = [f"GENE{idx}" for idx in range(n_genes - len(lr_genes))]
    gene_names = np.asarray(lr_genes + other_genes)

    log_mu = rng.normal(-0.35, 0.35, size=(n_cells, n_genes))
    dynamic_weights = rng.normal(0.0, 0.9, size=min(40, len(other_genes)))
    for offset, weight in enumerate(dynamic_weights):
        gene_idx = len(lr_genes) + offset
        log_mu[:, gene_idx] += weight * (tau_true - 0.5)

    for pair_idx in range(n_lr_pairs):
        ligand_idx = 2 * pair_idx
        receptor_idx = 2 * pair_idx + 1
        direction = 1.0 if pair_idx < 3 else -0.6
        log_mu[:, ligand_idx] += 1.0 + direction * 2.4 * tau_true
        log_mu[:, receptor_idx] += 0.8 + direction * 1.8 * tau_true
        log_mu[:, ligand_idx] += np.asarray([type_shift[x] for x in cell_type])
        log_mu[:, receptor_idx] += np.asarray([type_shift[x] for x in cell_type])

    counts = rng.poisson(np.exp(log_mu)).astype(np.float32)
    adata = AnnData(X=counts)
    adata.var_names = gene_names
    adata.obs_names = [f"cell_{idx}" for idx in range(n_cells)]
    adata.obsm["spatial"] = coords
    adata.obs["cell_type"] = cell_type
    adata.obs["time"] = pd.Categorical(cell_type, categories=["early", "intermediate", "late"], ordered=True)
    adata.obs["tau_true"] = tau_true

    lr_table = pd.DataFrame(
        {
            "ligand": [f"LIG{idx}" for idx in range(n_lr_pairs)],
            "receptor": [f"REC{idx}" for idx in range(n_lr_pairs)],
            "pair_name": [f"LIG{idx}_REC{idx}" for idx in range(n_lr_pairs)],
        }
    )
    return adata, lr_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CommFlux-ST demo.")
    parser.add_argument("--h5ad", type=str, default=None, help="Optional input h5ad file.")
    parser.add_argument("--lr-table", type=str, default=None, help="Optional CSV with ligand,receptor,pair_name.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "demo.yaml"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results" / "demo_outputs"))
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args()


def load_config(path: str) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def infer_lr_table(adata: AnnData) -> pd.DataFrame:
    ligands = [gene for gene in adata.var_names.astype(str) if gene.upper().startswith("LIG")]
    receptors = [gene for gene in adata.var_names.astype(str) if gene.upper().startswith("REC")]
    n_pairs = min(len(ligands), len(receptors), 5)
    if n_pairs == 0:
        genes = list(adata.var_names.astype(str))
        n_pairs = min(len(genes) // 2, 5)
        if n_pairs == 0:
            raise ValueError("Cannot infer ligand-receptor pairs from fewer than two genes.")
        ligands = genes[:n_pairs]
        receptors = genes[n_pairs : 2 * n_pairs]
    return pd.DataFrame(
        {
            "ligand": ligands[:n_pairs],
            "receptor": receptors[:n_pairs],
            "pair_name": [f"{l}_{r}" for l, r in zip(ligands[:n_pairs], receptors[:n_pairs])],
        }
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.h5ad:
        adata = load_h5ad(args.h5ad)
        adata = preprocess_adata(
            adata,
            min_genes=int(config.get("min_genes", 100)),
            min_cells=int(config.get("min_cells", 5)),
            target_sum=float(config.get("target_sum", 1e4)),
            n_hvg=int(config.get("n_hvg", 2000)),
        )
        if args.lr_table:
            lr_table = pd.read_csv(args.lr_table)
        else:
            lr_table = infer_lr_table(adata)
    else:
        synthetic = config.get("synthetic", {})
        adata, lr_table = make_synthetic_adata(
            n_cells=int(synthetic.get("n_cells", 800)),
            n_genes=int(synthetic.get("n_genes", 300)),
            n_lr_pairs=int(synthetic.get("n_lr_pairs", 5)),
            seed=int(synthetic.get("seed", 7)),
        )
        adata = preprocess_adata(
            adata,
            min_genes=int(config.get("min_genes", 10)),
            min_cells=int(config.get("min_cells", 3)),
            target_sum=float(config.get("target_sum", 1e4)),
            n_hvg=int(config.get("n_hvg", 200)),
        )

    flow_config = config.get("flow", {})
    model = CommFluxST(
        lr_table=lr_table,
        n_state_components=int(config.get("n_state_components", 20)),
        spatial_k=int(config.get("spatial_k", 15)),
        pseudotime_neighbors=int(config.get("pseudotime_neighbors", 20)),
        max_lr_features=int(config.get("max_lr_features", 50)),
        hidden_dim=int(config.get("hidden_dim", 128)),
    )
    model.fit_frontend(adata)
    model.fit_flow(
        epochs=int(args.epochs or flow_config.get("epochs", 3)),
        batch_size=int(flow_config.get("batch_size", 128)),
        lr=float(flow_config.get("lr", 1e-3)),
        n_bins=int(flow_config.get("n_bins", 5)),
        pairs_per_epoch=int(flow_config.get("pairs_per_epoch", 2048)),
        verbose=False,
    )

    n_predict = min(int(config.get("n_predict", 120)), adata.n_obs)
    cells = np.arange(n_predict)
    future = model.predict_future(cells=cells, n_steps=int(config.get("n_steps", 25)))
    cf_pair = str(model.valid_lr_pairs.iloc[0]["pair_name"])
    future_cf = model.counterfactual_remove_lr(cf_pair, cells=cells, n_steps=int(config.get("n_steps", 25)))

    assert model.H is not None and model.C is not None and model.lr_score is not None and model.tau is not None
    high_tau_mask = model.tau >= np.quantile(model.tau, 0.8)
    target_high = model.H[high_tau_mask]
    mmd = mmd_rbf(future, target_high)
    corr = mean_correlation(future, target_high)
    direction = pseudotime_direction_score(model.H[cells], future, model.tau[cells], float(np.quantile(model.tau, 0.8)))

    np.save(out_dir / "H.npy", model.H)
    np.save(out_dir / "C.npy", model.C)
    np.save(out_dir / "lr_score.npy", model.lr_score)
    np.save(out_dir / "tau.npy", model.tau)
    np.save(out_dir / "future.npy", future)
    np.save(out_dir / "future_counterfactual.npy", future_cf)
    model.valid_lr_pairs.to_csv(out_dir / "valid_lr_pairs.csv", index=False)

    coords = np.asarray(adata.obsm["spatial"])
    plt.figure(figsize=(6, 4.5))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=model.tau, s=12, cmap="viridis")
    plt.colorbar(scatter, label="estimated pseudotime")
    plt.xlabel("spatial x")
    plt.ylabel("spatial y")
    plt.tight_layout()
    plt.savefig(out_dir / "spatial_pseudotime.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 4.5))
    plt.scatter(model.H[cells, 0], model.H[cells, 1], s=15, alpha=0.45, label="current")
    plt.scatter(future[:, 0], future[:, 1], s=15, alpha=0.65, label="predicted future")
    plt.xlabel("state PC1")
    plt.ylabel("state PC2")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "future_state_pc_scatter.png", dpi=160)
    plt.close()

    print(f"H shape: {model.H.shape}")
    print(f"C shape: {model.C.shape}")
    print(f"lr_score shape: {model.lr_score.shape}")
    print(f"tau min/max: {model.tau.min():.4f}/{model.tau.max():.4f}")
    print(f"final training loss: {model.final_training_loss:.6f}")
    print(f"future state shape: {future.shape}")
    print(f"counterfactual future state shape: {future_cf.shape}")
    print(f"demo MMD to high-pseudotime states: {mmd:.6f}")
    print(f"demo mean correlation to high-pseudotime states: {corr:.6f}")
    print(f"demo pseudotime direction score: {direction:.6f}")
    print(f"outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
