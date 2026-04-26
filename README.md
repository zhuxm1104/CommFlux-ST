# CommFlux-ST

CommFlux-ST is a minimal research prototype for spatial-transcriptomics cell-state transition modeling. It combines a self-implemented CCCvelo-style communication frontend with a CellFlux-style conditional flow matching backend.

This repository does not copy or call CCCvelo, CellChat, CellPhoneDB, NicheNet, CellFlux, or other original communication/flow packages.

## Install

```bash
cd CommFlux-ST
python -m pip install -e ".[dev]"
```

Python 3.10+ is required.

## Run Demo

```bash
python scripts/run_demo.py
```

The default demo generates synthetic spatial transcriptomics data, trains the full pipeline, saves arrays and figures to `results/demo_outputs/`, and prints:

- `H shape`
- `C shape`
- `lr_score shape`
- `tau min/max`
- `final training loss`
- `future state shape`
- `counterfactual future state shape`

You can also pass an input file:

```bash
python scripts/run_demo.py --h5ad path/to/input.h5ad --lr-table path/to/lr_table.csv
```

## Input Data Format

The expected input is an `AnnData` object where:

- `adata.X` is a cells by genes expression matrix.
- `adata.obsm["spatial"]` stores 2D spatial coordinates.
- `adata.obs["cell_type"]` is optional; missing values are treated as `unknown`.
- Optional `adata.obs["time"]` can guide the pseudotime root.

The ligand-receptor table is a CSV/DataFrame with columns:

- `ligand`
- `receptor`
- `pair_name` optional; if missing, it is generated as `ligand_receptor`.

## Method Flow

1. Encode expression states with PCA.
2. Build a spatial kNN graph with Gaussian distance weights.
3. Compute spatially weighted ligand-receptor scores:
   `sum_j weight(i,j) * ligand_expr(j) * receptor_expr(i)`.
4. Estimate graph-distance pseudotime in PCA state space.
5. Build condition features from top-variance LR scores, pseudotime, and optional cell type.
6. Sample adjacent pseudotime-bin transitions.
7. Train a conditional vector field with flow matching.
8. Predict future states and LR-removal counterfactual states.

## Added Prototype Utilities

- Train/validation/test splitting by random cells or by `obs[sample_key]`.
- Five ablations: full model, no LR, pseudotime only, random LR, random spatial graph.
- Counterfactuals: remove LR, amplify LR, shuffle LR, and shuffled spatial coordinates.
- Minimal TF activity and target module scores using mean target expression z-scores.
- Extra evaluation metrics: Wasserstein distance, variance correlation, velocity-direction cosine similarity, and DEG recovery.
- PCA state inverse transform and model `save`/`load`.

The demo writes `ablation_comparison.csv` and prints the comparison table.

## Tests

```bash
pytest
```

## Current Limits

This is a research prototype, not a production biological inference package.

- It models expression-state distribution migration only.
- It does not implement image generation or histology image modules.
- Communication counterfactuals are model-based perturbation predictions, not strict causal proof.
- The LR scorer is intentionally simple and should be validated against domain-specific controls before scientific use.
- Sparse inputs are supported for scoring, but PCA densifies matrices in this minimal version.
