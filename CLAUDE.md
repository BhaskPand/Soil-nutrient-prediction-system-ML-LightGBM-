# CLAUDE.md — soil-nutrients-v1

Collaboration reference for Claude Code.  Read this before touching any file.

---

## Project Overview

NIR spectroscopy → soil nutrient regression system.
Given 21 spectral reflectance bands (200–940 nm), predict 12 soil nutrients
(N, P₂O₅, K, OC, Ca, Mg, S, Fe, Mn, Zn, Cu, B) and classify each as
LOW / MEDIUM / HIGH with agronomic fertiliser advice.

Single entry point: `python predict.py`

---

## Directory Layout

```
soil-nutrients-v1/
├── predict.py                  # Main entry point — trains, predicts, saves results
├── configs/
│   └── config.yaml             # ALL hyperparameters, thresholds, paths, GPU flags
├── src/
│   ├── data_loader.py          # Config loading, column normalisation, data loading
│   ├── preprocessing.py        # SNVTransformer, SavitzkyGolayTransformer, pipeline builder
│   ├── models.py               # LightGBM / XGBoost / RandomForest definitions (GPU-aware)
│   ├── train.py                # CV training, leaderboard, pipeline save/load
│   ├── gpu_utils.py            # CUDA detection, per-model GPU flag resolution
│   └── visualise.py            # 51 figures (distributions, spectra, per-nutrient plots)
├── data/
│   ├── raw/
│   │   ├── File1_220K.xlsx     # 220 K labelled training samples (106 MB)
│   │   └── karnatakatest.csv   # Prediction target file
│   └── processed/
│       └── cleaned_data.csv    # Pre-cleaned copy (used by notebook)
├── models/
│   └── saved_models/           # {nutrient}_pipeline.joblib (preprocessing + best model)
├── reports/
│   ├── figures/                # Training visualisations
│   └── predictions.csv         # Final prediction output
└── notebooks/
    └── 01_eda_and_exploration.ipynb
```

---

## Config-First Design

**All tuneable values live in `configs/config.yaml`.**  Do not hard-code numbers
in source files.  The config is loaded once in `predict.py` via
`src.data_loader.load_config()` and passed through every function as `cfg`.

Key sections:

| Section | Purpose |
|---------|---------|
| `project.random_seed` | Seed for train/test split, KFold, and all estimators |
| `data.max_samples` | Downsample cap (50 000 default) |
| `data.test_size` | Train/test fraction (0.2 default) |
| `preprocessing.*` | Toggle SNV, Savitzky-Golay, StandardScaler |
| `evaluation.cv_folds` | K for KFold CV |
| `evaluation.target_r2_*` | Warning thresholds (min 0.70, ideal 0.75) |
| `gpu.*` | GPU master switch + per-model flags |
| `paths.*` | Output directories |
| `data.nutrients[].{low,high}` | Agronomic classification thresholds |

---

## GPU Acceleration

Implemented in `src/gpu_utils.py`.  Toggle with `configs/config.yaml`:

```yaml
gpu:
  enabled: true     # master switch; set false to force CPU everywhere
  lgbm_gpu: true    # LightGBM  device='gpu'
  xgb_gpu:  true    # XGBoost   device='cuda' (or 'gpu_hist' for xgb < 2.0)
  rf_gpu:   true    # RandomForest via RAPIDS cuML (see cuML install below)
```

**Fallback policy:** if `enabled: true` but `nvidia-smi` is not found, all
models silently revert to CPU.  No code changes required when moving between
GPU and CPU machines.

**cuML (GPU RandomForest):**

```bash
# conda install — pick the right CUDA version at https://rapids.ai/start.html
conda install -c rapidsai -c conda-forge -c nvidia \
    cuml=24.10 python=3.11 cuda-version=12.0
```

If cuML is not installed, `rf_gpu: true` is ignored and sklearn CPU is used.

**CV note:** When any GPU model is active, `cross_val_score` runs with
`n_jobs=1`.  Multi-process CV would spawn workers that each try to acquire the
same CUDA context — this deadlocks.  Single-process CV is the correct
behaviour for GPU gradient boosting.

---

## Models

Three regressors compete per nutrient; best Test R² wins.

| Model | Key params | GPU param |
|-------|-----------|-----------|
| LightGBM | n_estimators=1000, lr=0.05, max_depth=7, num_leaves=63 | `device='gpu'` |
| XGBoost | n_estimators=1000, lr=0.05, max_depth=6 | `device='cuda'` (xgb≥2.0) |
| RandomForest | n_estimators=500, max_features=0.7 | cuML `RandomForestRegressor` |

To change hyperparameters: edit `src/models.py`.  Do not add config.yaml keys
for model hyperparameters — they are intentionally fixed per the project brief.

---

## Preprocessing Pipeline

Applied in fixed order per nutrient (fit on train, transform both splits):

1. **SNV** — row-wise normalisation; removes scatter/moisture baseline
2. **Savitzky-Golay 1st derivative** — sharpens spectral peaks
3. **StandardScaler** — zero mean, unit variance per feature

Toggle each step in `config.yaml → preprocessing`.  All three are on by default.

---

## Training Flow

```
run_training(cfg)
  └─ for each nutrient:
       train_nutrient(nutrient, X_train_raw, X_test_raw, y_train, y_test, cfg)
         1. fit preprocessing pipeline on X_train_raw
         2. 5-fold CV on each of 3 models (n_jobs=1 if GPU active)
         3. final .fit() on full train set
         4. evaluate on test set → R², RMSE, MAE
         5. select best model by Test R²
         6. print leaderboard + warnings
         7. save {preprocessing, model} as {nutrient}_pipeline.joblib
```

---

## Adding a New Model

1. Add it to `src/models.py → get_models()`.
2. Ensure `feature_importances_` attribute exists (or update
   `get_feature_importances` to handle it).
3. If it has a GPU variant, add a flag to `configs/config.yaml → gpu` and
   handle it in `src/gpu_utils.py → get_gpu_config()`.

---

## Adding a New Nutrient

1. Add an entry to `configs/config.yaml → data.nutrients` (name, unit, low,
   high, advice strings).
2. Ensure the training data file has a matching column.  Column detection is
   alias-based — see `src/data_loader.py → detect_nutrient_columns()`.

---

## Column Name Conventions

**Spectral columns** are auto-detected by regex `^[a-z]\(\d+nm\)$`.
Raw variants (`X(700)`, `X(700NM)`, `X(700nmn)`) are normalised on load.

**Nutrient columns** are matched by alias (e.g. `"n"`, `"nitrogen"`,
`"N(kg/ha)"`, `"n_kg_ha"` all map to nutrient `"n"`).

---

## Saved Pipelines

Each `.joblib` file contains a plain Python dict:

```python
{"preprocessing": sklearn.Pipeline, "model": fitted_estimator}
```

Load with `src.train.load_pipeline(nutrient)`.  The preprocessing pipeline
was fitted only on train data — applying it to new samples correctly avoids
data leakage.

---

## Output Files

| File | Contents |
|------|---------|
| `models/saved_models/{nutrient}_pipeline.joblib` | Fitted preprocessing + best model |
| `reports/predictions.csv` | predicted value, range (LOW/MED/HIGH), advice per sample |
| `reports/figures/` | 51 PNG figures (3 shared + 4 per nutrient) |

---

## Coding Conventions

- All source files are in `src/`; `predict.py` is the only top-level script.
- Type hints use the `dict | None` union syntax (Python 3.10+).
- Logging via `logging.getLogger(__name__)` — not `print()` — inside `src/`.
- `print()` is acceptable inside `train.py` for user-facing leaderboard output.
- No global state; everything flows through `cfg` dict.
- Random seed propagated from `cfg["project"]["random_seed"]` — never hard-coded.

---

## Known Constraints

- **CPU deployment (Milestone 2):** The system must run on a Raspberry Pi.
  Set `gpu.enabled: false` in config.yaml before deploying.  All sklearn/lgbm/xgb
  models work identically on CPU.
- **max_samples: 50000** — The 220 K dataset is subsampled for speed.  Increase
  this cautiously; training time scales roughly linearly.
- **cuML max_depth:** cuML's `RandomForestRegressor` does not accept
  `max_depth=None`.  It is set to `16` when running GPU mode.  This may produce
  slightly different results vs sklearn's unlimited-depth trees.
- **XGBoost version check:** `gpu_utils` checks `xgboost.__version__` at runtime
  to pick `device='cuda'` (≥2.0) vs `tree_method='gpu_hist'` (<2.0).
