# CENG 463 Take-Home Midterm: reproducible experiment code

Datasets (downloaded automatically into `data/` on the first run):
- **Adult / Census Income** (OpenML id 1590). Binary classification for Q1, Q2, Q4 and Q5.
- **California Housing** (scikit-learn). Regression for Q3.

## Setup

Use Python 3.11 or newer.

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows
# .venv/bin/pip install -r requirements.txt        # Linux / macOS
```

## Reproduce

Run every command from the project root.

```bash
python run_all.py                # Q1-Q4 and Q5(a-d); the classification test set is not touched
python -m src.q5_final_test      # Q5(e): the single final test evaluation (refuses to run twice)
```

To run one question on its own, use `python -m src.q1_data_leakage`, `src.q2_classification`,
`src.q3_regression`, `src.q4_trees_ensembles` or `src.q5_selection`. Q2 must run before Q4, and Q4 before Q5,
because the later scripts read `results/best_params.json`.

Total run time is about 15 minutes on a 16-core laptop CPU. No GPU is needed.

## Layout

| Path | Contents |
|---|---|
| `src/common.py` | Seed (42), split fractions, data loading, the fixed 60/20/20 stratified split, preprocessing pipelines, model factory, metrics, table and figure writers |
| `src/q1_*.py` to `src/q5_*.py` | One script per exam question |
| `src/env_info.py` | Hardware and software summary |
| `results/tables/` | Every table as `.csv` and as a LaTeX `.tex` file |
| `results/figures/` | Every figure as `.pdf` and `.png` |
| `results/best_params.json` | Tuned hyperparameters (validation Macro-F1) |
| `results/frozen_config.json` | Frozen candidates, weights and the selected model, written before the test run |
| `data/adult_split_indices.npz` | The exact train/val/test row indices |
| `report/main.tex` | LaTeX report that `\input`s the generated tables and figures |

## Protocol

- Exact duplicate rows are removed before splitting. The split is then made once (seed 42) and reused everywhere.
- All imputation, scaling, encoding, binning and target encoding run inside scikit-learn pipelines, so they are
  fitted on training (fold) rows only.
- Hyperparameters are chosen on the validation set (Macro-F1). Ridge and Lasso use 5-fold CV on the training set.
- The test set is used once, after `frozen_config.json` is written.

To run a smaller, consistent version of the study, set `CLASSIF_SUBSAMPLE` in `src/common.py` (for example
`20000`). This reduces the data size without dropping any comparisons.
