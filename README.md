# DDI_ML_Project – Drug-Drug Interaction Prediction

Machine learning toolkit for predicting drug-drug interactions (DDIs) from Kaggle DrugBank data. The repo ships with two pipelines:
- **Random Forest feature pipeline** (main entrypoint) that merges datasets, engineers chemical/clinical features, trains, evaluates, and generates clinician-friendly explanations.
- **Graph Neural Network baseline** in `ddi_gnn_project/` for edge prediction on the DDI graph.

Sample outputs from a full run are already stored in `results/`.

## What’s here
- `main.py`: Orchestrates the 4-step Random Forest pipeline (`process` → `train` → `evaluate` → `explain`).
- `config.py` / `config_fast.py`: Toggle paths, sampling size, feature flags, and model hyperparameters.
- `data/`, `features/`, `models/`, `explanations/`, `utils/`: Loading, fuzzy merging, feature engineering, model code, and explanation generator.
- `ddi_gnn_project/`: Cold-start GNN trainer (`train_gnn.py`) plus graph builder/splitter modules.
- `analyze_features.py`: Quick EDA on engineered features.

## Setup
1) Python 3.10+ recommended.  
2) Create an environment and install deps:
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
   - RDKit may need conda on macOS/Windows: `conda install -c conda-forge rdkit`. If you skip RDKit, set `USE_MOLECULAR_FEATURES = False` in `config.py`.
3) Place required datasets in `data/raw/`:
   - `drug_ddi.csv` with columns `Drug 1`, `Drug 2`, `Interaction Description`
   - `drug_bank.csv` with columns `drugbank-id`, `name`, `atc-codes`, `average-mass`, `description`
   Update column names in `config.py` if your files differ.

## Quickstart: Random Forest pipeline
Run from the repo root. The commands below write outputs to `results/` (the same path the GNN config expects):
```
# 1) Merge + engineer features + cold-start splits
python main.py --mode process --sample 1500 --output results

# 2) Train Random Forest
python main.py --mode train --output results

# 3) Evaluate on held-out drugs
python main.py --mode evaluate --output results

# 4) Generate clinician-friendly explanations for sample predictions
python main.py --mode explain --output results
```
Key outputs (all under `results/`):
- `merged_drugs.csv`, `drug_features.csv`
- `train_test_data/y_train.csv`, `y_test.csv`, `label_encoder.pkl` (large `X_train`/`X_test` are regenerated locally to keep the repo light)
- `models/ddi_rf_model.pkl` (regenerated in Step 2; omitted from git for size)
- `feature_importances.csv`, `evaluation_report.txt`, `clinical_explanations.txt`, plus plotted importance PNGs

## GNN baseline
Requires the engineered features produced by Step 1 (`results/drug_features.csv`). Install extras and train:
```
pip install -r ddi_gnn_project/requirements_gnn.txt
python ddi_gnn_project/train_gnn.py
```
Control behavior in `ddi_gnn_project/config.py`:
- `BINARY_LINK_PREDICTION` toggles multi-class vs. binary link prediction.
- `COLD_START` enforces node-level splits so test drugs are unseen during training.
- `MODEL_TYPE` selects `edgegnn`, `gat`, or `link` (auto-set when binary).

## Configuration notes
- Adjust dataset paths, sampling size, fingerprint bits, and RF hyperparameters in `config.py` (or use `config_fast.py` for quicker experiments).
- Lower `similarity_threshold` in `data/merger.py` if fuzzy matching between DrugBank and DDI names is too strict.
- Use `--output output_dir` to keep artifacts separate for different experiments.

## Project structure
```
.
├── main.py
├── config.py
├── data/                # loaders, fuzzy merger, samplers
├── features/            # drug + pair feature engineering
├── models/              # Random Forest model + evaluator
├── explanations/        # explanation templates/generator
├── ddi_gnn_project/     # GNN training pipeline and config
├── results/             # example outputs (feature CSVs, model, plots)
└── utils/               # helpers
```

## Tips and troubleshooting
- File errors: ensure both CSVs exist in `data/raw/` and column names match `config.py`.
- Low match rate: relax `similarity_threshold` in `DataMerger`, or normalize naming in your CSVs.
- Performance/memory: reduce `--sample`, lower `FINGERPRINT_SIZE`, or set `USE_MOLECULAR_FEATURES = False`.
- Explanations depend on the saved label encoder; rerun `process` → `train` if it’s missing.
