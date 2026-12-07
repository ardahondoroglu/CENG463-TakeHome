"""Question 4 - Decision trees, bagging and boosting (Adult dataset, same split as Q1/Q2).

All tuning uses training-partition fits scored on validation Macro-F1. No test data is used.
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from src.common import (BEST_PARAMS, CAT_COLS, MODEL_LABELS, NUM_COLS, RES, SEED, banner,
                        build_classifier, fit_timed, get_classification_data, macro_f1,
                        make_preprocessor, predict_timed, read_json, save_table, savefig,
                        tune_on_validation, update_json)

DT_GRID = {"criterion": ["gini", "entropy"], "max_depth": [2, 4, 6, 8, 10, 14, None],
           "min_samples_leaf": [1, 5, 20, 50], "ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3]}
RF_GRID = {"n_estimators": [50, 150, 300], "max_depth": [8, 16, None], "max_features": ["sqrt", 0.3, None]}
BOOST_STAGES = [25, 50, 100, 200, 300, 400, 500, 750, 1000]
ADA_LR = [0.1, 0.5, 1.0]
GB_LR = [0.05, 0.1, 0.2]


def raw_feature_of(name: str) -> str:
    """Map a transformed column name (e.g. 'cat__occupation_Sales') back to its input column."""
    body = name.split("__", 1)[1]
    if name.startswith("num__"):
        return body
    for c in sorted(CAT_COLS, key=len, reverse=True):
        if body.startswith(c + "_"):
            return c
    return body


def staged_curves(name, lrs, Xtr, ytr, Xva, yva):
    """Fit once per learning rate with the max number of stages; score every stage."""
    rows, curves = [], {}
    pre = make_preprocessor("tree").fit(Xtr)
    Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
    for lr in lrs:
        clf = build_classifier(name, {"n_estimators": max(BOOST_STAGES), "learning_rate": lr})[-1]
        t0 = time.perf_counter()
        clf.fit(Ztr, ytr)
        t = time.perf_counter() - t0
        va = [macro_f1(yva, p) for p in clf.staged_predict(Zva)]
        tr = [macro_f1(ytr, p) for p in clf.staged_predict(Ztr)]
        curves[lr] = (np.arange(1, len(va) + 1), np.array(tr), np.array(va))
        for n in BOOST_STAGES:
            if n <= len(va):
                rows.append({"learning_rate": lr, "n_estimators": n, "train_macro_f1": tr[n - 1],
                             "val_macro_f1": va[n - 1]})
        print(f"  [{name}] lr={lr}: fit {t:.1f}s, best val Macro-F1 {max(va):.4f} at {int(np.argmax(va)) + 1} stages")
    df = pd.DataFrame(rows)
    b = df.loc[df.val_macro_f1.idxmax()]
    return df, {"n_estimators": int(b.n_estimators), "learning_rate": float(b.learning_rate)}, curves


def main():
    d = get_classification_data()
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    best = {}

    # ------------------------------------------------ (b) single tree ---
    banner("Q4(b) Decision tree: criterion and complexity controls")
    dt_tab, best["dt"] = tune_on_validation("dt", DT_GRID, Xtr, ytr, Xva, yva, verbose=False)
    save_table(dt_tab.sort_values("val_macro_f1", ascending=False).head(15), "q4_tuning_dt",
               f"Decision tree: top 15 of {len(dt_tab)} validation configurations.")
    print(f"  best dt: {best['dt']}")
    crit = (dt_tab.assign(max_depth=dt_tab.max_depth.astype(str))
            .groupby(["criterion", "max_depth"], sort=False)[["train_macro_f1", "val_macro_f1"]].max().reset_index())
    save_table(crit.pivot(index="max_depth", columns="criterion", values="val_macro_f1").reset_index(),
               "q4_gini_vs_entropy", "Best validation Macro-F1 per max depth for Gini vs entropy "
               "(maximised over min\\_samples\\_leaf and ccp\\_alpha).")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for c, ls in [("gini", "-"), ("entropy", "--")]:
        s = crit[crit.criterion == c]
        ax.plot(s.max_depth, s.train_macro_f1, ls, marker="o", label=f"{c} train")
        ax.plot(s.max_depth, s.val_macro_f1, ls, marker="s", label=f"{c} validation")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("Macro-F1 (best over other params)")
    ax.legend(fontsize=8)
    ax.set_title("Decision tree: Gini vs entropy")
    savefig(fig, "q4_dt_criterion_depth")

    # small interpretable tree + three decision paths
    pre = make_preprocessor("tree").fit(Xtr)
    names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]
    Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
    small = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=SEED).fit(Ztr, ytr)
    fig, ax = plt.subplots(figsize=(16, 6))
    plot_tree(small, feature_names=names, class_names=["<=50K", ">50K"], filled=True, impurity=True,
              proportion=True, fontsize=7, ax=ax)
    savefig(fig, "q4_small_tree")
    (RES / "tables" / "q4_small_tree.txt").write_text(export_text(small, feature_names=names), encoding="utf-8")
    print(f"  small tree (depth 3) val Macro-F1 {macro_f1(yva, small.predict(Zva)):.4f}")

    leaves = small.apply(Zva)
    node_ind = small.decision_path(Zva)
    t = small.tree_
    path_rows = []
    for leaf in pd.Series(leaves).value_counts().index[:3]:
        i = int(np.flatnonzero(leaves == leaf)[0])
        rules = []
        for node in node_ind.indices[node_ind.indptr[i]:node_ind.indptr[i + 1]]:
            if t.children_left[node] == -1:
                continue
            f, thr = t.feature[node], t.threshold[node]
            rules.append(f"{names[f]} {'<=' if Zva[i, f] <= thr else '>'} {thr:.2f}")
        frac = t.value[leaf][0]
        path_rows.append({"example_val_row": i, "leaf": int(leaf), "rule": " AND ".join(rules),
                          "leaf_train_n": int(t.n_node_samples[leaf]), "leaf_pct_>50K": 100 * frac[1] / frac.sum(),
                          "val_rows_in_leaf": int((leaves == leaf).sum()), "true_label": ["<=50K", ">50K"][yva[i]]})
    save_table(pd.DataFrame(path_rows), "q4_decision_paths",
               "Three decision paths of the depth-3 tree (the three most populated leaves on validation).", digits=2)

    # ------------------------------------------------ (c) random forest ---
    banner("Q4(c) Random forest")
    rf_tab, best["rf"] = tune_on_validation("rf", RF_GRID, Xtr, ytr, Xva, yva)
    save_table(rf_tab.sort_values("val_macro_f1", ascending=False), "q4_tuning_rf",
               "Random forest: validation grid (training Macro-F1 on a 5000-row training subset).")
    print(f"  best rf: {best['rf']}")
    rows = []
    for mf in ["sqrt", 0.3, None]:
        rf = build_classifier("rf", {**best["rf"], "n_estimators": 100, "max_features": mf}).fit(Xtr, ytr)
        Zv = rf[:-1].transform(Xva)
        P = np.array([tr.predict_proba(Zv)[:, 1] for tr in rf[-1].estimators_])
        C = np.corrcoef(P)
        rows.append({"max_features": str(mf), "mean_pairwise_tree_corr": C[np.triu_indices_from(C, 1)].mean(),
                     "mean_single_tree_val_macro_f1": np.mean([macro_f1(yva, (p >= 0.5).astype(int)) for p in P]),
                     "forest_val_macro_f1": macro_f1(yva, rf.predict(Xva))})
    corr_df = pd.DataFrame(rows)
    save_table(corr_df, "q4_rf_tree_correlation", "Random forest (100 trees): correlation between individual "
               "trees' validation probabilities vs. max\\_features (None = plain bagging).")
    print(corr_df.to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for mf, ls in [("sqrt", "-"), ("0.3", "--"), ("None", ":")]:
        for md in ["8", "16", "None"]:
            s = rf_tab[(rf_tab.max_features.astype(str) == mf) & (rf_tab.max_depth.astype(str) == md)]
            axes[0].plot(s.n_estimators, s.val_macro_f1, ls, marker="o", label=f"mf={mf}, depth={md}")
    axes[0].set_xlabel("n_estimators")
    axes[0].set_ylabel("validation Macro-F1")
    axes[0].legend(fontsize=6, ncol=3)
    axes[0].set_title("RF: validation Macro-F1")
    s = rf_tab[rf_tab.n_estimators == best["rf"]["n_estimators"]].copy()
    s["cfg"] = "mf=" + s.max_features.astype(str) + ", d=" + s.max_depth.astype(str)
    x = np.arange(len(s))
    axes[1].bar(x - 0.2, s.train_macro_f1, 0.4, label="train")
    axes[1].bar(x + 0.2, s.val_macro_f1, 0.4, label="validation")
    axes[1].set_xticks(x, s.cfg, rotation=60, fontsize=7)
    axes[1].set_ylim(0.6, 1.0)
    axes[1].legend()
    axes[1].set_title(f"RF train vs validation (n_estimators={best['rf']['n_estimators']})")
    savefig(fig, "q4_rf_behaviour")

    # ------------------------------------------------ (d) boosting ---
    banner("Q4(d) AdaBoost and Gradient Boosting")
    ada_tab, best["ada"], ada_curves = staged_curves("ada", ADA_LR, Xtr, ytr, Xva, yva)
    gb_tab, best["gb"], gb_curves = staged_curves("gb", GB_LR, Xtr, ytr, Xva, yva)
    best["gb"]["max_depth"] = 3
    save_table(ada_tab, "q4_tuning_ada", "AdaBoost (decision stumps): Macro-F1 by number of estimators and learning rate.")
    save_table(gb_tab, "q4_tuning_gb", "Gradient Boosting (depth-3 trees): Macro-F1 by number of estimators and learning rate.")
    print(f"  best ada: {best['ada']}\n  best gb: {best['gb']}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, curves, title in [(axes[0], ada_curves, "AdaBoost"), (axes[1], gb_curves, "Gradient Boosting")]:
        for lr, (n, tr, va) in curves.items():
            line, = ax.plot(n, va, label=f"lr={lr} validation")
            ax.plot(n, tr, ls=":", color=line.get_color(), label=f"lr={lr} train")
        ax.set_xlabel("number of estimators (boosting stages)")
        ax.set_ylabel("Macro-F1")
        ax.set_title(title)
        ax.legend(fontsize=7)
    savefig(fig, "q4_boosting_curves")
    update_json(BEST_PARAMS, best)

    # ------------------------------------------------ (e) comparison ---
    banner("Q4(e) Comparison and feature importance")
    ref = read_json(RES / "q2_summary.json")["finalised_candidate"]
    all_best = read_json(BEST_PARAMS)
    rows, fitted = [], {}
    for name in ["dt", "rf", "ada", "gb", ref]:
        m, t_fit = fit_timed(build_classifier(name, all_best[name]), Xtr, ytr)
        pv, t_inf = predict_timed(m, Xva)
        fitted[name] = m
        rows.append({"model": MODEL_LABELS[name] + (" (Q2 reference)" if name == ref else ""),
                     "params": str(all_best[name]), "train_macro_f1": macro_f1(ytr, m.predict(Xtr)),
                     "val_macro_f1": macro_f1(yva, pv), "val_accuracy": accuracy_score(yva, pv),
                     "train_time_s": t_fit, "inference_time_ms_per_1k": 1000 * t_inf / len(yva) * 1000})
    comp = pd.DataFrame(rows)
    save_table(comp, "q4_comparison", f"Tree/ensemble comparison on validation ({len(yva)} rows). Times are "
               "wall-clock on the machine in the environment table.")
    print(comp.drop(columns="params").to_string(index=False))

    imp_rows = []
    for name in ["dt", "rf", "gb"]:
        m = fitted[name]
        mdi = pd.Series(m[-1].feature_importances_, index=m[:-1].get_feature_names_out())
        mdi = mdi.groupby(mdi.index.map(raw_feature_of)).sum()
        perm = permutation_importance(m, Xva, yva, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=1)
        for j, c in enumerate(Xva.columns):
            imp_rows.append({"model": MODEL_LABELS[name], "feature": c, "MDI (impurity, train)": mdi.get(c, 0.0),
                             "permutation (val Macro-F1 drop)": perm.importances_mean[j],
                             "permutation_sd": perm.importances_std[j]})
    imp = pd.DataFrame(imp_rows)
    save_table(imp, "q4_feature_importance", "Built-in impurity importance (aggregated over one-hot columns) vs. "
               "permutation importance on validation (10 repeats).")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, name in zip(axes, ["Decision Tree", "Random Forest", "Gradient Boosting"]):
        s = imp[imp.model == name].set_index("feature")
        s = s.sort_values("permutation (val Macro-F1 drop)")
        y_ = np.arange(len(s))
        ax.barh(y_ - 0.2, s["MDI (impurity, train)"] / s["MDI (impurity, train)"].sum(), 0.4, label="MDI (normalised)")
        ax.barh(y_ + 0.2, s["permutation (val Macro-F1 drop)"] / max(s["permutation (val Macro-F1 drop)"].abs().sum(), 1e-12),
                0.4, xerr=s["permutation_sd"] / max(s["permutation (val Macro-F1 drop)"].abs().sum(), 1e-12),
                label="permutation (normalised)")
        ax.set_yticks(y_, s.index, fontsize=8)
        ax.set_title(name)
        ax.legend(fontsize=7)
    savefig(fig, "q4_feature_importance")
    update_json(RES / "q4_summary.json", {"best_params": best})
    print("Q4 done.")


if __name__ == "__main__":
    main()
