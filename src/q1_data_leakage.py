"""Question 1 - Data preparation, leakage control and experimental design (Adult dataset).

Outputs (results/tables, results/figures):
  q1_audit, q1_class_distribution, q1_anomalies, q1_split_sizes,
  q1_strat_vs_random, q1_leakage_demo  (+ figures q1_strat_vs_random, q1_protocol_diagram)
The test partition is never used in this script except to report its size and class mix.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

from src.common import (CAT_COLS, CV_FOLDS, NUM_COLS, POS_LABEL, RES, SEED, TARGET, banner,
                        get_classification_data, load_adult_raw, make_preprocessor, save_table,
                        savefig, split_indices, update_json)

# Columns concatenated into a high-cardinality key for the target-encoding leakage demo.
LEAK_KEY_COLS = ["age", "occupation", "hours-per-week", "education-num", "workclass"]


# ------------------------------------------------------------ (a) audit ---
def audit(raw: pd.DataFrame) -> dict:
    banner("Q1(a) Dataset audit")
    rows = []
    for c in raw.columns:
        s = raw[c]
        is_num = pd.api.types.is_numeric_dtype(s)
        row = {"feature": c, "type": "numeric" if is_num else "categorical",
               "n_missing": int(s.isna().sum()), "pct_missing": 100 * s.isna().mean(),
               "n_unique": int(s.nunique())}
        notes = []
        if is_num:
            row.update({"min": s.min(), "median": s.median(), "max": s.max(), "skew": s.skew(),
                        "top_value": "", "top_pct": np.nan})
            zero = (s == 0).mean()
            if zero > 0.5:
                notes.append(f"{100 * zero:.1f}% zeros")
            n_at_max = int((s == s.max()).sum())
            if n_at_max > 20 and s.nunique() > 50:
                notes.append(f"{n_at_max} rows at max (cap?)")
            if abs(row["skew"]) > 2:
                notes.append("heavy skew")
        else:
            vc = s.value_counts(normalize=True)
            row.update({"min": np.nan, "median": np.nan, "max": np.nan, "skew": np.nan,
                        "top_value": vc.index[0], "top_pct": 100 * vc.iloc[0]})
            rare = int((s.value_counts() < 20).sum())
            if rare:
                notes.append(f"{rare} levels with <20 rows")
            if vc.iloc[0] > 0.85:
                notes.append("dominant level")
        if row["n_missing"]:
            notes.append("missing values")
        row["notes"] = "; ".join(notes)
        rows.append(row)
    audit_df = pd.DataFrame(rows)
    save_table(audit_df, "q1_audit", "Dataset audit of the raw Adult data (before de-duplication).", digits=2)

    y = raw[TARGET]
    cd = y.value_counts().rename_axis("class").reset_index(name="count")
    cd["pct"] = 100 * cd["count"] / cd["count"].sum()
    save_table(cd, "q1_class_distribution", "Class distribution of the raw Adult data.", digits=2)

    feats = raw.drop(columns=[TARGET])
    n_dup = int(raw.duplicated().sum())
    n_feat_dup = int(feats.duplicated().sum())
    conflicting = int(raw[feats.duplicated(keep=False)].groupby(list(feats.columns), dropna=False)[TARGET]
                      .nunique().gt(1).sum())
    edu_one_to_one = bool(raw.groupby("education")["education-num"].nunique().max() == 1
                          and raw.groupby("education-num")["education"].nunique().max() == 1)
    anomalies = pd.DataFrame([
        {"check": "exact duplicate rows (features + label)", "value": n_dup},
        {"check": "duplicate feature vectors", "value": n_feat_dup},
        {"check": "duplicate feature groups with conflicting labels", "value": conflicting},
        {"check": "capital-gain == 99999 (top-coded)", "value": int((raw["capital-gain"] == 99999).sum())},
        {"check": "hours-per-week == 99", "value": int((raw["hours-per-week"] == 99).sum())},
        {"check": "age == 90 (top-coded)", "value": int((raw["age"] == 90).sum())},
        {"check": "rows with any missing value", "value": int(raw.isna().any(axis=1).sum())},
        {"check": "education <-> education-num one-to-one", "value": str(edu_one_to_one)},
    ])
    save_table(anomalies, "q1_anomalies", "Duplicate, anomaly and redundancy checks.")
    print(anomalies.to_string(index=False))
    return {"n_exact_duplicates": n_dup, "education_one_to_one": edu_one_to_one}


# -------------------------------------------------- (b) split comparison ---
def split_report(d: dict):
    banner("Q1(b) Fixed partitions")
    rows = []
    for part in ["train", "val", "test"]:
        yy = d["y"][d["idx"][part]]
        rows.append({"partition": part, "n": len(yy), "pct_of_total": 100 * len(yy) / len(d["y"]),
                     f"pct_{POS_LABEL}": 100 * yy.mean()})
    rows.append({"partition": "all", "n": len(d["y"]), "pct_of_total": 100.0, f"pct_{POS_LABEL}": 100 * d["y"].mean()})
    df = pd.DataFrame(rows)
    save_table(df, "q1_split_sizes", f"Exact partition sizes (seed {SEED}, stratified 60/20/20).", digits=3)
    print(df.to_string(index=False))


def strat_vs_random(y: np.ndarray, n_seeds: int = 200):
    """Max absolute deviation of the positive-class share in any partition from the sampled data."""
    banner("Q1(b) Stratified vs ordinary random splitting")
    rng = np.random.default_rng(SEED)
    rows, plot_data = [], []
    for n in [len(y), 2000, 300]:
        for s in range(n_seeds):
            sub = np.arange(len(y)) if n == len(y) else rng.choice(len(y), n, replace=False)
            ys = y[sub]
            for strat in (True, False):
                tr, va, te = split_indices(ys, seed=s, stratify=strat)
                dev = [abs(ys[p].mean() - ys.mean()) for p in (tr, va, te)]
                rows.append({"n": n, "seed": s, "method": "stratified" if strat else "random",
                             "max_abs_dev_pp": 100 * max(dev), "min_val_positives": int(ys[va].sum())})
    df = pd.DataFrame(rows)
    summ = (df.groupby(["n", "method"])
            .agg(mean_max_dev_pp=("max_abs_dev_pp", "mean"),
                 p95_max_dev_pp=("max_abs_dev_pp", lambda v: np.percentile(v, 95)),
                 worst_max_dev_pp=("max_abs_dev_pp", "max"),
                 min_val_positives=("min_val_positives", "min"))
            .reset_index().sort_values(["n", "method"], ascending=[False, True]))
    save_table(summ, "q1_strat_vs_random",
               f"Class-proportion deviation (percentage points) of train/val/test from the sampled data, "
               f"over {n_seeds} random seeds per setting. Smaller $n$ are random subsamples of Adult.", digits=3)
    print(summ.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    for ax, n in zip(axes, [len(y), 2000, 300]):
        sub = df[df.n == n]
        ax.boxplot([sub[sub.method == "stratified"].max_abs_dev_pp, sub[sub.method == "random"].max_abs_dev_pp],
                   tick_labels=["stratified", "random"])
        ax.set_title(f"n = {n}")
        ax.set_ylabel("max |deviation| of %>50K (pp)")
    savefig(fig, "q1_strat_vs_random")


# --------------------------------------------------- (d) leakage demo ---
def _key(X: pd.DataFrame) -> pd.Series:
    return X[LEAK_KEY_COLS].astype(object).fillna("NA").astype(str).agg("|".join, axis=1).astype(object)


def leakage_demo(d: dict):
    banner("Q1(d) Controlled leakage demonstration")
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    lr = lambda: LogisticRegression(C=1.0, max_iter=5000, random_state=SEED)  # noqa: E731
    rows = []

    def record(procedure, label, cv_scores, val_pred, val_score):
        rows.append({"procedure": procedure, "status": label,
                     "cv_macro_f1_mean": np.mean(cv_scores), "cv_macro_f1_sd": np.std(cv_scores),
                     "val_macro_f1": f1_score(yva, val_pred, average="macro"),
                     "val_roc_auc": roc_auc_score(yva, val_score)})
        print(f"  {label:8s} {procedure}: CV {np.mean(cv_scores):.4f}  val {rows[-1]['val_macro_f1']:.4f}")

    # A. Scaling / imputation / encoding statistics
    pipe = Pipeline([("pre", make_preprocessor("scale")), ("clf", lr())])
    s = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1_macro")
    pipe.fit(Xtr, ytr)
    record("A: preprocessing fit inside each training fold", "VALID", s, pipe.predict(Xva), pipe.predict_proba(Xva)[:, 1])

    pre_all = make_preprocessor("scale").fit(pd.concat([Xtr, Xva]))  # INVALID: sees validation rows
    Ztr, Zva = pre_all.transform(Xtr), pre_all.transform(Xva)
    s = cross_val_score(lr(), Ztr, ytr, cv=cv, scoring="f1_macro")
    m = lr().fit(Ztr, ytr)
    record("A: preprocessing fit on all development rows", "INVALID", s, m.predict(Zva), m.predict_proba(Zva)[:, 1])

    # B. Target-derived feature: mean target per high-cardinality key
    ktr, kva = _key(Xtr), _key(Xva)
    vc = ktr.value_counts()
    print(f"  key has {len(vc)} distinct values in train, {int((vc == 1).sum())} singletons")
    Xtr_k, Xva_k = Xtr.assign(key=ktr), Xva.assign(key=kva)

    te_pipe = Pipeline([("pre", make_preprocessor("scale", extra=[
        ("te", Pipeline([("enc", TargetEncoder(target_type="binary", cv=CV_FOLDS, random_state=SEED)),
                         ("sc", StandardScaler())]), ["key"])])), ("clf", lr())])
    s = cross_val_score(te_pipe, Xtr_k, ytr, cv=cv, scoring="f1_macro")
    te_pipe.fit(Xtr_k, ytr)
    record("B: cross-fitted target encoding, training fold only", "VALID", s,
           te_pipe.predict(Xva_k), te_pipe.predict_proba(Xva_k)[:, 1])

    def with_map(X, keys, mapping, prior):
        return X.assign(key_te=keys.map(mapping).astype(float).fillna(prior).to_numpy())

    num_te = NUM_COLS + ["key_te"]
    plain = lambda: Pipeline([("pre", make_preprocessor("scale", num_cols=num_te)), ("clf", lr())])  # noqa: E731

    # B-invalid-1: encoding computed once on train (no cross-fitting) - leaks across CV folds
    mp = pd.Series(ytr).groupby(ktr.to_numpy()).mean()
    Atr, Ava = with_map(Xtr, ktr, mp, ytr.mean()), with_map(Xva, kva, mp, ytr.mean())
    s = cross_val_score(plain(), Atr, ytr, cv=cv, scoring="f1_macro")
    m = plain().fit(Atr, ytr)
    record("B: target mean per key on all training rows (no cross-fitting)", "INVALID", s,
           m.predict(Ava), m.predict_proba(Ava)[:, 1])

    # B-invalid-2: encoding computed on train + validation labels
    kall = pd.concat([ktr, kva], ignore_index=True)
    yall = np.concatenate([ytr, yva])
    mp_all = pd.Series(yall).groupby(kall.to_numpy()).mean()
    Btr, Bva = with_map(Xtr, ktr, mp_all, yall.mean()), with_map(Xva, kva, mp_all, yall.mean())
    s = cross_val_score(plain(), Btr, ytr, cv=cv, scoring="f1_macro")
    m = plain().fit(Btr, ytr)
    record("B: target mean per key on train+validation rows", "INVALID", s, m.predict(Bva), m.predict_proba(Bva)[:, 1])

    df = pd.DataFrame(rows)
    save_table(df, "q1_leakage_demo",
               "Controlled leakage demonstration (Logistic Regression, C=1). Rows marked INVALID are "
               "deliberately wrong procedures used only to show the effect of leakage; the test set is not used.")
    update_json(RES / "q1_summary.json", {"leak_key_cols": LEAK_KEY_COLS, "leak_key_train_distinct": int(len(vc)),
                                          "leak_key_train_singletons": int((vc == 1).sum())})


# ----------------------------------------------- (e) protocol diagram ---
def protocol_diagram(d: dict):
    n = {k: len(v) for k, v in d["idx"].items()}
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="black", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

    def arrow(x1, y1, x2, y2, text=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.1, text, fontsize=7, ha="center")

    box(0.1, 3.4, 1.8, 0.9, f"Raw Adult\n{d['info']['n_raw']} rows", "#eeeeee")
    box(2.3, 3.4, 1.9, 0.9, f"Drop {d['info']['n_exact_duplicates_removed']} exact\nduplicates, drop\n'education'", "#eeeeee")
    box(4.6, 3.4, 2.0, 0.9, f"Stratified split\nseed {SEED}, 60/20/20", "#eeeeee")
    box(7.2, 3.6, 1.6, 0.6, f"Train {n['train']}", "#cfe2f3")
    box(7.2, 2.7, 1.6, 0.6, f"Validation {n['val']}", "#d9ead3")
    box(7.2, 1.8, 1.6, 0.6, f"Test {n['test']}\n(locked)", "#f4cccc")
    arrow(1.9, 3.85, 2.3, 3.85)
    arrow(4.2, 3.85, 4.6, 3.85)
    arrow(6.6, 3.85, 7.2, 3.9)
    arrow(6.6, 3.85, 7.2, 3.0)
    arrow(6.6, 3.85, 7.2, 2.1)
    box(9.1, 3.5, 1.8, 0.8, "Fit imputer, scaler,\nencoder, model\n(training rows only)", "#cfe2f3")
    box(9.1, 2.5, 1.8, 0.8, "Tune hyper-params\n(val Macro-F1);\nerror analysis", "#d9ead3")
    box(9.1, 1.4, 1.8, 0.8, "Freeze configs\n+ selection rule;\nCV on train+val", "#fff2cc")
    box(9.1, 0.2, 1.8, 0.8, "ONE final test\nevaluation of all\nfrozen candidates", "#f4cccc")
    arrow(8.8, 3.9, 9.1, 3.9)
    arrow(8.8, 3.0, 9.1, 2.9)
    arrow(10.0, 3.5, 10.0, 3.3)
    arrow(10.0, 2.5, 10.0, 2.2)
    arrow(10.0, 1.4, 10.0, 1.0)
    ax.annotate("", xy=(9.1, 0.6), xytext=(8.0, 1.8), arrowprops=dict(arrowstyle="->", lw=1, ls="--", color="red"))
    ax.text(7.0, 0.9, "test rows enter only\nafter freezing", fontsize=7, color="red")
    ax.text(0.1, 2.6, "Leakage controls:\n- all statistics learned in .fit() on training (fold) rows\n"
            "- unseen / rare categories -> 'infrequent' level\n- missing categorical -> 'Missing' level\n"
            "- target encoding only cross-fitted inside training folds\n- one fixed seed for every split / model",
            fontsize=7.5, va="top", family="monospace")
    savefig(fig, "q1_protocol_diagram")


def main():
    raw = load_adult_raw()
    a = audit(raw)
    d = get_classification_data()
    split_report(d)
    strat_vs_random(d["y"])
    leakage_demo(d)
    protocol_diagram(d)
    update_json(RES / "q1_summary.json", {**a, **d["info"], "partition_sizes": {k: len(v) for k, v in d["idx"].items()}})
    print("Q1 done.")


if __name__ == "__main__":
    main()
