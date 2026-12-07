"""Question 2 - Classification algorithms and error analysis (Adult dataset).

Protocol: every candidate is fitted on the training partition and scored on the validation
partition; the selection metric is validation Macro-F1. The test partition is not touched.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (PrecisionRecallDisplay, RocCurveDisplay, f1_score,
                             precision_recall_curve)

from src.common import (BEST_PARAMS, CLASS_NAMES, MODEL_LABELS, RES, SEED, banner, build_classifier,
                        classif_metrics, get_classification_data, plot_confusion, save_table, savefig,
                        scores_of, tune_on_validation, update_json)

GRIDS = {
    "logreg": {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "class_weight": [None, "balanced"]},
    # Two representations: Gaussian NB on standardised numeric + one-hot columns, and
    # Multinomial NB on quantile-binned numerics + one-hot categoricals (count-like features).
    "nb": [{"rep": ["gaussian"], "var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1]},
           {"rep": ["multinomial"], "n_bins": [5, 10, 20], "alpha": [0.01, 0.1, 1.0, 10.0]}],
    "knn": {"n_neighbors": [1, 5, 15, 31, 51, 101], "weights": ["uniform", "distance"]},
}


def random_oversample(X: pd.DataFrame, y: np.ndarray, seed: int = SEED):
    """Training-only random oversampling of the minority class up to a 1:1 ratio."""
    rng = np.random.default_rng(seed)
    minority = np.flatnonzero(y == 1)
    extra = rng.choice(minority, size=int((y == 0).sum() - len(minority)), replace=True)
    idx = np.concatenate([np.arange(len(y)), extra])
    return X.iloc[idx].reset_index(drop=True), y[idx]


def main():
    d = get_classification_data()
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]

    # ------------------------------------------------ (a,b) tuning ---
    banner("Q2(a,b) Hyper-parameter tuning on validation")
    best = {"dummy": {}}
    for name, grid in GRIDS.items():
        res, best[name] = tune_on_validation(name, grid, Xtr, ytr, Xva, yva)
        save_table(res.sort_values("val_macro_f1", ascending=False), f"q2_tuning_{name}",
                   f"Validation tuning grid for {MODEL_LABELS[name]} (sorted by validation Macro-F1).")
        print(f"  best {name}: {best[name]}")
    update_json(BEST_PARAMS, {k: v for k, v in best.items() if k != "dummy"})

    # ------------------------------------------------ (c) metrics ---
    banner("Q2(c) Validation metrics of tuned models")
    models, rows, scores, preds = {}, [], {}, {}
    for name in ["dummy", "logreg", "nb", "knn"]:
        m = build_classifier(name, best[name]).fit(Xtr, ytr)
        models[name] = m
        preds[name] = m.predict(Xva)
        scores[name] = scores_of(m, Xva)
        rows.append({"model": MODEL_LABELS[name], "params": str(best[name]),
                     **classif_metrics(yva, preds[name], scores[name])})
    met = pd.DataFrame(rows)
    save_table(met[["model", "params", "accuracy", "macro_f1", "roc_auc", "pr_auc"]], "q2_val_metrics",
               "Validation metrics of the tuned classifiers (positive class: $>$50K).")
    pc = met[["model"] + [c for c in met.columns if c.startswith(("precision[", "recall[", "f1["))]]
    save_table(pc, "q2_val_per_class", "Per-class validation precision, recall and F1.")
    print(met[["model", "accuracy", "macro_f1", "roc_auc", "pr_auc"]].to_string(index=False))

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, name in zip(axes, preds):
        plot_confusion(ax, yva, preds[name], MODEL_LABELS[name])
    savefig(fig, "q2_confusion_matrices")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in ["logreg", "nb", "knn", "dummy"]:
        RocCurveDisplay.from_predictions(yva, scores[name], name=MODEL_LABELS[name], ax=axes[0])
        PrecisionRecallDisplay.from_predictions(yva, scores[name], name=MODEL_LABELS[name], ax=axes[1])
    axes[0].set_title("ROC (validation)")
    axes[1].set_title("Precision-Recall (validation)")
    savefig(fig, "q2_roc_pr_curves")

    # Decision-threshold sensitivity of logistic regression (diagnostic only, threshold stays 0.5)
    p, r, t = precision_recall_curve(yva, scores["logreg"])
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    thr = np.linspace(0.05, 0.95, 91)
    mf1 = [f1_score(yva, (scores["logreg"] >= th).astype(int), average="macro") for th in thr]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(t, p[:-1], label="precision (>50K)")
    ax.plot(t, r[:-1], label="recall (>50K)")
    ax.plot(t, f1[:-1], label="F1 (>50K)")
    ax.plot(thr, mf1, "k--", label="Macro-F1")
    ax.axvline(0.5, color="grey", lw=0.8)
    ax.set_xlabel("decision threshold on P(>50K)")
    ax.legend(fontsize=8)
    ax.set_title("Logistic Regression: threshold sensitivity (validation)")
    savefig(fig, "q2_threshold_logreg")

    # ------------------------------------------------ (d) imbalance ---
    banner("Q2(d) Class-imbalance interventions")
    Xos, yos = random_oversample(Xtr, ytr)
    lr_base = {**best["logreg"]}
    variants = [
        ("Logistic Regression", "no reweighting", "logreg", {**lr_base, "class_weight": None}, False),
        ("Logistic Regression", "class_weight=balanced", "logreg", {**lr_base, "class_weight": "balanced"}, False),
        ("Logistic Regression", "random oversampling (train only)", "logreg", {**lr_base, "class_weight": None}, True),
        ("k-NN", "none", "knn", best["knn"], False),
        ("k-NN", "random oversampling (train only)", "knn", best["knn"], True),
        ("Naive Bayes", "none", "nb", best["nb"], False),
        ("Naive Bayes", "random oversampling (train only)", "nb", best["nb"], True),
    ]
    rows = []
    for label, interv, name, params, os_ in variants:
        m = build_classifier(name, params).fit(*(Xos, yos) if os_ else (Xtr, ytr))
        pr = m.predict(Xva)
        met_ = classif_metrics(yva, pr, scores_of(m, Xva))
        fn = int(((pr == 0) & (yva == 1)).sum())
        fp = int(((pr == 1) & (yva == 0)).sum())
        rows.append({"model": label, "intervention": interv, "accuracy": met_["accuracy"],
                     "macro_f1": met_["macro_f1"], "recall[<=50K]": met_["recall[<=50K]"],
                     "recall[>50K]": met_["recall[>50K]"], "precision[>50K]": met_["precision[>50K]"],
                     "FN (missed >50K)": fn, "FP": fp})
    imb = pd.DataFrame(rows)
    save_table(imb, "q2_imbalance", f"Effect of class-imbalance interventions on validation "
               f"(training: {len(ytr)} rows, {100 * ytr.mean():.1f}\\% $>$50K; oversampled to {len(yos)} rows).")
    print(imb.to_string(index=False))

    # ------------------------------------------------ (e) error analysis ---
    banner("Q2(e) Error analysis of the finalised Q2 candidate")
    cand = max(["logreg", "nb", "knn"], key=lambda n: f1_score(yva, preds[n], average="macro"))
    print(f"  finalised candidate: {cand}")
    sc, pr = scores[cand], preds[cand]
    E = Xva.copy()
    E["true"] = np.array(CLASS_NAMES)[yva]
    E["pred"] = np.array(CLASS_NAMES)[pr]
    E["p_>50K"] = sc
    E["error_type"] = np.where((pr == 1) & (yva == 0), "FP", np.where((pr == 0) & (yva == 1), "FN", "correct"))
    errs = E[E.error_type != "correct"].copy()
    errs["confidence"] = np.where(errs.error_type == "FP", errs["p_>50K"], 1 - errs["p_>50K"])
    sel = pd.concat([
        errs[errs.error_type == "FP"].nlargest(8, "confidence").assign(selection="confident FP"),
        errs[errs.error_type == "FN"].nlargest(8, "confidence").assign(selection="confident FN"),
        errs.assign(dist=(errs["p_>50K"] - 0.5).abs()).nsmallest(6, "dist").drop(columns="dist")
        .assign(selection="borderline"),
    ])
    cols = ["selection", "error_type", "p_>50K", "age", "education-num", "marital-status", "occupation",
            "relationship", "sex", "hours-per-week", "capital-gain", "capital-loss", "workclass"]
    sel.to_csv(RES / "tables" / "q2_error_examples_full.csv")
    save_table(sel[cols], "q2_error_examples",
               f"Misclassified validation examples of the finalised {MODEL_LABELS[cand]} "
               f"(8 most confident FP, 8 most confident FN, 6 closest to the 0.5 threshold).", digits=3)

    def grp(series, name):
        g = pd.DataFrame({"group": pd.Series(np.asarray(series, dtype=object)).fillna("Missing").astype(str), "y": yva, "err": pr != yva,
                          "fn": (pr == 0) & (yva == 1), "fp": (pr == 1) & (yva == 0)})
        out = g.groupby("group").agg(n=("err", "size"), pct_pos=("y", "mean"), error_rate=("err", "mean"),
                                     fn_rate=("fn", "mean"), fp_rate=("fp", "mean")).reset_index()
        out.insert(0, "feature", name)
        return out[out.n >= 50]

    sub = pd.concat([
        grp(Xva["marital-status"], "marital-status"),
        grp(Xva["sex"], "sex"),
        grp(pd.cut(Xva["education-num"], [0, 8, 9, 10, 12, 13, 16], labels=["<=8", "9 (HS)", "10", "11-12", "13 (BSc)", "14-16"]), "education-num"),
        grp(np.where(Xva["capital-gain"] > 0, "gain>0", "gain=0"), "capital-gain"),
        grp(pd.cut(Xva["hours-per-week"], [0, 34, 40, 50, 99], labels=["<35", "35-40", "41-50", ">50"]), "hours-per-week"),
        grp(Xva["occupation"].isna().map({True: "occupation missing", False: "occupation present"}), "missingness"),
    ], ignore_index=True)
    for c in ["pct_pos", "error_rate", "fn_rate", "fp_rate"]:
        sub[c] = 100 * sub[c]
    save_table(sub, "q2_error_by_group", f"Validation error rates (\\%) of {MODEL_LABELS[cand]} by subgroup "
               "(groups with at least 50 rows).", digits=2)
    print(sub.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for lab, c in [(0, "tab:blue"), (1, "tab:orange")]:
        ax.hist(sc[yva == lab], bins=40, alpha=0.6, color=c, label=f"true {CLASS_NAMES[lab]}")
    ax.axvline(0.5, color="k", lw=0.8)
    ax.set_xlabel("predicted P(>50K)")
    ax.set_ylabel("validation rows")
    ax.legend()
    ax.set_title(f"{MODEL_LABELS[cand]}: score distribution by true class")
    savefig(fig, "q2_score_hist")

    update_json(RES / "q2_summary.json", {"best_params": best, "finalised_candidate": cand,
                                          "val_macro_f1": {n: f1_score(yva, preds[n], average="macro") for n in preds}})
    print("Q2 done.")


if __name__ == "__main__":
    main()
