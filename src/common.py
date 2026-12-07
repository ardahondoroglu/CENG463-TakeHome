"""Shared configuration, data loading, splitting, preprocessing, models and I/O.

Every script imports from here so that all questions use the same seed,
the same fixed partitions and the same preprocessing definitions.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.datasets import fetch_california_housing, fetch_openml  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid, train_test_split  # noqa: E402
from sklearn.naive_bayes import GaussianNB, MultinomialNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import (  # noqa: E402
    KBinsDiscretizer,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.preprocessing._discretization")
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------- config ---
SEED = 42
TEST_FRAC = 0.20          # fraction of all rows held out as the locked test set
VAL_FRAC = 0.20           # fraction of all rows used as the validation set
CV_FOLDS = 5
N_BOOTSTRAP = 2000
# Set to an int (e.g. 20000) to run the classification study on a fixed,
# stratified subsample. None = use every (de-duplicated) row.
CLASSIF_SUBSAMPLE: int | None = None
MIN_CAT_FREQ = 20         # categories rarer than this (in training data) are merged
N_JOBS = -1

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES = ROOT / "results"
TAB = RES / "tables"
FIG = RES / "figures"
for _d in (DATA_DIR, RES, TAB, FIG):
    _d.mkdir(parents=True, exist_ok=True)

# Adult (Census Income) schema
TARGET = "class"
POS_LABEL = ">50K"
CLASS_NAMES = ["<=50K", ">50K"]
NUM_COLS = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CAT_COLS = ["workclass", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]
# 'education' is a 1:1 relabelling of 'education-num' (verified in Q1), so it is dropped.
DROP_COLS = ["education"]


# ------------------------------------------------------------------ data ---
def load_adult_raw() -> pd.DataFrame:
    """Adult dataset exactly as downloaded (OpenML id 1590, '?' already -> NaN)."""
    df = fetch_openml("adult", version=2, as_frame=True, data_home=str(DATA_DIR), parser="auto").frame
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype) or df[c].dtype == object:
            df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
            df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v).astype(object)
    return df


def load_adult() -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Cleaned feature frame X, binary target y (1 = '>50K') and a log of what was removed."""
    raw = load_adult_raw()
    n_raw = len(raw)
    df = raw.drop_duplicates().reset_index(drop=True)
    info = {"n_raw": n_raw, "n_exact_duplicates_removed": n_raw - len(df)}
    if CLASSIF_SUBSAMPLE is not None and CLASSIF_SUBSAMPLE < len(df):
        df, _ = train_test_split(df, train_size=CLASSIF_SUBSAMPLE, stratify=df[TARGET], random_state=SEED)
        df = df.reset_index(drop=True)
        info["subsample"] = CLASSIF_SUBSAMPLE
    y = (df[TARGET] == POS_LABEL).astype(int).to_numpy()
    X = df.drop(columns=[TARGET] + DROP_COLS)
    info["n_used"] = len(df)
    return X, y, info


def split_indices(y: np.ndarray, seed: int = SEED, stratify: bool = True, strat_labels=None):
    """Two-stage split into train / validation / test index arrays (60/20/20 by default)."""
    labels = y if strat_labels is None else strat_labels
    idx = np.arange(len(y))
    dev, test = train_test_split(idx, test_size=TEST_FRAC, random_state=seed,
                                 stratify=labels if stratify else None)
    tr, va = train_test_split(dev, test_size=VAL_FRAC / (1 - TEST_FRAC), random_state=seed,
                              stratify=labels[dev] if stratify else None)
    return np.sort(tr), np.sort(va), np.sort(test)


_SPLIT_CACHE: dict = {}


def get_classification_data() -> dict:
    """Fixed stratified partitions of Adult, shared by Q1, Q2, Q4 and Q5."""
    if "adult" in _SPLIT_CACHE:
        return _SPLIT_CACHE["adult"]
    X, y, info = load_adult()
    tr, va, te = split_indices(y)
    np.savez(DATA_DIR / "adult_split_indices.npz", train=tr, val=va, test=te)
    d = {
        "X": X, "y": y, "info": info,
        "idx": {"train": tr, "val": va, "test": te},
        "X_train": X.iloc[tr].reset_index(drop=True), "y_train": y[tr],
        "X_val": X.iloc[va].reset_index(drop=True), "y_val": y[va],
        "X_test": X.iloc[te].reset_index(drop=True), "y_test": y[te],
    }
    d["X_dev"] = pd.concat([d["X_train"], d["X_val"]], ignore_index=True)
    d["y_dev"] = np.concatenate([d["y_train"], d["y_val"]])
    _SPLIT_CACHE["adult"] = d
    return d


def get_regression_data() -> dict:
    """California Housing with fixed 60/20/20 partitions stratified on target deciles."""
    ds = fetch_california_housing(as_frame=True, data_home=str(DATA_DIR))
    X, y = ds.data.copy(), ds.target.to_numpy()
    bins = pd.qcut(y, 10, labels=False, duplicates="drop")
    tr, va, te = split_indices(y, strat_labels=np.asarray(bins))
    return {
        "X": X, "y": y, "target_name": ds.target.name,
        "X_train": X.iloc[tr].reset_index(drop=True), "y_train": y[tr],
        "X_val": X.iloc[va].reset_index(drop=True), "y_val": y[va],
        "X_test": X.iloc[te].reset_index(drop=True), "y_test": y[te],
    }


# --------------------------------------------------------- preprocessing ---
def make_preprocessor(kind: str = "scale", n_bins: int = 10, num_cols=None, cat_cols=None,
                      extra: list | None = None) -> ColumnTransformer:
    """Leakage-safe column preprocessing; every statistic is learned in .fit() only.

    kind='scale'  : median imputation + standardisation (linear models, k-NN, Gaussian NB)
    kind='tree'   : median imputation only (trees are invariant to monotone scaling)
    kind='binned' : median imputation + quantile binning to one-hot (Multinomial NB)
    Categoricals  : 'Missing' as its own level + one-hot; rare/unseen levels -> 'infrequent'.
    """
    num_cols = NUM_COLS if num_cols is None else num_cols
    cat_cols = CAT_COLS if cat_cols is None else cat_cols
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CAT_FREQ,
                                 sparse_output=False)),
    ])
    if kind == "scale":
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    elif kind == "tree":
        num = Pipeline([("impute", SimpleImputer(strategy="median"))])
    elif kind == "binned":
        num = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("bin", KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense", strategy="quantile",
                                                 quantile_method="averaged_inverted_cdf"))])
    else:
        raise ValueError(kind)
    transformers = [("num", num, num_cols), ("cat", cat, cat_cols)] + (extra or [])
    return ColumnTransformer(transformers)


# ---------------------------------------------------------------- models ---
def build_classifier(name: str, params: dict | None = None) -> Pipeline:
    """Single factory so that Q2, Q4 and Q5 rebuild identical models from saved params."""
    p = dict(params or {})
    if name == "dummy":
        return Pipeline([("pre", make_preprocessor("scale")),
                         ("clf", DummyClassifier(strategy="most_frequent"))])
    if name == "logreg":
        return Pipeline([("pre", make_preprocessor("scale")),
                         ("clf", LogisticRegression(C=p.get("C", 1.0), class_weight=p.get("class_weight"),
                                                    max_iter=5000, random_state=SEED))])
    if name == "nb":
        if p.get("rep", "gaussian") == "gaussian":
            return Pipeline([("pre", make_preprocessor("scale")),
                             ("clf", GaussianNB(var_smoothing=p.get("var_smoothing", 1e-9)))])
        return Pipeline([("pre", make_preprocessor("binned", n_bins=p.get("n_bins", 10))),
                         ("clf", MultinomialNB(alpha=p.get("alpha", 1.0)))])
    if name == "knn":
        return Pipeline([("pre", make_preprocessor("scale")),
                         ("clf", KNeighborsClassifier(n_neighbors=p.get("n_neighbors", 15),
                                                      weights=p.get("weights", "uniform"), n_jobs=N_JOBS))])
    if name == "dt":
        return Pipeline([("pre", make_preprocessor("tree")),
                         ("clf", DecisionTreeClassifier(criterion=p.get("criterion", "gini"),
                                                        max_depth=p.get("max_depth"),
                                                        min_samples_leaf=p.get("min_samples_leaf", 1),
                                                        ccp_alpha=p.get("ccp_alpha", 0.0),
                                                        random_state=SEED))])
    if name == "rf":
        return Pipeline([("pre", make_preprocessor("tree")),
                         ("clf", RandomForestClassifier(n_estimators=p.get("n_estimators", 300),
                                                        max_depth=p.get("max_depth"),
                                                        max_features=p.get("max_features", "sqrt"),
                                                        min_samples_leaf=p.get("min_samples_leaf", 1),
                                                        n_jobs=N_JOBS, random_state=SEED))])
    if name == "ada":
        return Pipeline([("pre", make_preprocessor("tree")),
                         ("clf", AdaBoostClassifier(n_estimators=p.get("n_estimators", 100),
                                                    learning_rate=p.get("learning_rate", 1.0),
                                                    random_state=SEED))])
    if name == "gb":
        return Pipeline([("pre", make_preprocessor("tree")),
                         ("clf", GradientBoostingClassifier(n_estimators=p.get("n_estimators", 100),
                                                            learning_rate=p.get("learning_rate", 0.1),
                                                            max_depth=p.get("max_depth", 3),
                                                            random_state=SEED))])
    raise ValueError(name)


MODEL_LABELS = {"dummy": "Majority dummy", "logreg": "Logistic Regression", "nb": "Naive Bayes",
                "knn": "k-NN", "dt": "Decision Tree", "rf": "Random Forest", "ada": "AdaBoost",
                "gb": "Gradient Boosting"}


def scores_of(model, X) -> np.ndarray:
    """Positive-class score: probability when available, else decision function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def fit_timed(model, X, y):
    t0 = time.perf_counter()
    model.fit(X, y)
    return model, time.perf_counter() - t0


def predict_timed(model, X):
    t0 = time.perf_counter()
    pred = model.predict(X)
    return pred, time.perf_counter() - t0


# --------------------------------------------------------------- metrics ---
def classif_metrics(y_true, y_pred, y_score=None) -> dict:
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0)}
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    for k, cname in enumerate(CLASS_NAMES):
        out[f"precision[{cname}]"] = p[k]
        out[f"recall[{cname}]"] = r[k]
        out[f"f1[{cname}]"] = f[k]
    return out


def per_class_table(y_true, y_pred) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return pd.DataFrame({"class": CLASS_NAMES, "precision": p, "recall": r, "f1": f, "support": s})


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def tune_on_validation(name: str, grid, X_tr, y_tr, X_va, y_va, train_eval_n: int = 5000,
                       verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Fit every grid point on training data, score on validation (selection metric: Macro-F1).

    Training Macro-F1 is computed on a fixed random subset of the training rows (to keep
    k-NN affordable); it is only used to diagnose over/under-fitting, never for selection.
    """
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(y_tr), size=min(train_eval_n, len(y_tr)), replace=False)
    rows = []
    for params in ParameterGrid(grid):
        model, t_fit = fit_timed(build_classifier(name, params), X_tr, y_tr)
        pred_va = model.predict(X_va)
        pred_tr = model.predict(X_tr.iloc[sub])
        row = {**{k: _jsonable(v) for k, v in params.items()},
               "train_macro_f1": macro_f1(y_tr[sub], pred_tr),
               "val_macro_f1": macro_f1(y_va, pred_va),
               "val_accuracy": accuracy_score(y_va, pred_va),
               "fit_time_s": t_fit}
        rows.append(row)
        if verbose:
            print(f"  [{name}] {params} -> val Macro-F1 {row['val_macro_f1']:.4f}")
    df = pd.DataFrame(rows)
    best_i = int(df["val_macro_f1"].idxmax())
    param_keys = [k for k in df.columns if k not in ("train_macro_f1", "val_macro_f1", "val_accuracy", "fit_time_s")]
    best = {k: _from_cell(df.loc[best_i, k]) for k in param_keys if not _is_nan(df.loc[best_i, k])}
    return df, best


def _jsonable(v):
    if v is None:
        return "None"
    return v


def _is_nan(v):
    return isinstance(v, float) and np.isnan(v)


def _from_cell(v):
    if v == "None":
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return int(f) if f.is_integer() and abs(f) >= 1 else f
    return v


# ------------------------------------------------------------------- I/O ---
def update_json(path: Path, new: dict):
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(new)
    path.write_text(json.dumps(data, indent=2, default=_json_default))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


BEST_PARAMS = RES / "best_params.json"


def _latex_escape(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}"),
                 ("<", r"$<$"), (">", r"$>$")]:
        s = s.replace(a, b)
    return s


def save_table(df: pd.DataFrame, name: str, caption: str, digits: int = 4, index: bool = False):
    """Write results/tables/<name>.csv and a booktabs LaTeX table <name>.tex."""
    df = df.reset_index() if index else df
    df.to_csv(TAB / f"{name}.csv", index=False)

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "--"
            if float(v).is_integer() and abs(v) < 1e6:
                return str(int(v))
            if v != 0 and (abs(v) < 10 ** (-digits) or abs(v) >= 1e6):
                return f"{v:.2e}"
            return f"{v:.{digits}f}"
        return _latex_escape(v)

    cols = list(df.columns)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}",
             r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule",
             " & ".join(_latex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(fmt(v) for v in row.tolist()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    return df


def savefig(fig, name: str):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)


def plot_confusion(ax, y_true, y_pred, title: str):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    return cm


def banner(text: str):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)
