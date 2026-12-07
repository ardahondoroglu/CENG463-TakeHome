"""Question 5 (a-d) - Robustness, statistical comparison and multi-criteria model selection.

Uses only training/validation data. At the end the hyper-parameters, the selection rule and
the selected model are written to results/frozen_config.json; the single test evaluation is
done separately by q5_final_test.py.
"""
from __future__ import annotations

import datetime as dt
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.common import (BEST_PARAMS, CV_FOLDS, MODEL_LABELS, N_BOOTSTRAP, NUM_COLS, RES, SEED, banner,
                        build_classifier, fit_timed, get_classification_data, macro_f1, predict_timed,
                        read_json, save_table, savefig)

CANDIDATES = ["logreg", "nb", "knn", "dt", "rf", "ada", "gb"]
NOISE_SEVERITIES = [0.0, 0.1, 0.25, 0.5, 1.0]      # Gaussian noise SD as a multiple of the training SD
MISSING_RATES = [0.0, 0.1, 0.2, 0.4]               # fraction of feature cells set to missing

# Criteria weights (sum to 1). Change them here and justify them in the report.
WEIGHTS = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15, "cost": 0.15, "complexity": 0.10}
# Ordinal judgements on a 1-5 scale (5 = best). These are the author's judgement calls,
# NOT measurements: review, adjust and justify them in the report.
INTERPRETABILITY = {"logreg": 5, "nb": 4, "knn": 2, "dt": 4, "rf": 2, "ada": 2, "gb": 1}
IMPL_SIMPLICITY = {"logreg": 5, "nb": 5, "knn": 4, "dt": 4, "rf": 3, "ada": 3, "gb": 2}


def perturb_noise(X: pd.DataFrame, sev: float, train_sd: pd.Series, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    Z = X.copy()
    for c in NUM_COLS:
        Z[c] = Z[c].astype(float) + rng.normal(0, sev * train_sd[c], len(Z))
    return Z


def perturb_missing(X: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    Z = X.copy()
    for c in Z.columns:
        mask = rng.random(len(Z)) < rate
        if c in NUM_COLS:
            Z[c] = Z[c].astype(float)
        Z.loc[mask, c] = np.nan
    return Z


def paired_bootstrap(y, pa, pb, n=N_BOOTSTRAP, seed=SEED):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for b in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs[b] = macro_f1(y[i], pa[i]) - macro_f1(y[i], pb[i])
    return diffs


def minmax(s: pd.Series) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0 + 1


def main():
    d = get_classification_data()
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    params = read_json(BEST_PARAMS)

    # ------------------------------------------------ (a) CV comparison ---
    banner("Q5(a) 5-fold stratified CV on train+validation (frozen hyper-parameters)")
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    rows, fold_scores = [], {}
    for name in CANDIDATES:
        r = cross_validate(build_classifier(name, params[name]), d["X_dev"], d["y_dev"], cv=cv,
                           scoring=["f1_macro", "accuracy"], n_jobs=1)
        fold_scores[name] = r["test_f1_macro"]
        rows.append({"model": MODEL_LABELS[name], "cv_macro_f1_mean": r["test_f1_macro"].mean(),
                     "cv_macro_f1_sd": r["test_f1_macro"].std(ddof=1), "cv_accuracy_mean": r["test_accuracy"].mean(),
                     "cv_accuracy_sd": r["test_accuracy"].std(ddof=1), "mean_fit_time_s": r["fit_time"].mean()})
        print(f"  {name}: {r['test_f1_macro'].mean():.4f} +- {r['test_f1_macro'].std(ddof=1):.4f}")
    cv_df = pd.DataFrame(rows)
    save_table(cv_df, "q5_cv", f"{CV_FOLDS}-fold stratified CV (seed {SEED}) on the {len(d['y_dev'])} train+validation "
               "rows; SD uses ddof=1 across folds.")
    pd.DataFrame(fold_scores).to_csv(RES / "tables" / "q5_cv_folds.csv", index_label="fold")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.boxplot([fold_scores[n] for n in CANDIDATES], tick_labels=[MODEL_LABELS[n] for n in CANDIDATES])
    for k, n in enumerate(CANDIDATES):
        ax.scatter(np.full(CV_FOLDS, k + 1), fold_scores[n], s=10, color="k", zorder=3)
    ax.set_ylabel("fold Macro-F1")
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title("Cross-validation Macro-F1 per fold")
    savefig(fig, "q5_cv_boxplot")

    # ------------------------------------------------ fit on train once ---
    fitted, cost, val_pred = {}, {}, {}
    for name in CANDIDATES:
        m, t_fit = fit_timed(build_classifier(name, params[name]), Xtr, ytr)
        p, t_inf = predict_timed(m, Xva)
        fitted[name], val_pred[name] = m, p
        cost[name] = {"train_time_s": t_fit, "inference_time_s": t_inf}

    # ------------------------------------------------ (b) robustness ---
    banner("Q5(b) Robustness on validation")
    train_sd = Xtr[NUM_COLS].std()
    rob_rows = []
    for scen, levels, fn in [("numeric Gaussian noise", NOISE_SEVERITIES, lambda s, k: perturb_noise(Xva, s, train_sd, SEED + k)),
                             ("missing feature values", MISSING_RATES, lambda s, k: perturb_missing(Xva, s, SEED + 100 + k))]:
        for k, sev in enumerate(levels):
            Xp = fn(sev, k)  # one perturbed copy per severity, shared by every model
            for name in CANDIDATES:
                rob_rows.append({"scenario": scen, "severity": sev, "model": MODEL_LABELS[name],
                                 "macro_f1": macro_f1(yva, fitted[name].predict(Xp))})
    rob = pd.DataFrame(rob_rows)
    wide = rob.pivot_table(index=["scenario", "severity"], columns="model", values="macro_f1").reset_index()
    save_table(wide, "q5_robustness", "Validation Macro-F1 under controlled corruption. Noise severity = noise SD "
               "as a multiple of each numeric feature's training SD; missing rate = fraction of cells blanked.")
    print(wide.to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, scen in zip(axes, ["numeric Gaussian noise", "missing feature values"]):
        for name in CANDIDATES:
            s = rob[(rob.scenario == scen) & (rob.model == MODEL_LABELS[name])]
            ax.plot(s.severity, s.macro_f1, marker="o", label=MODEL_LABELS[name])
        ax.set_xlabel("severity (noise SD multiple)" if "noise" in scen else "missing-cell rate")
        ax.set_ylabel("validation Macro-F1")
        ax.set_title(scen)
    axes[1].legend(fontsize=7)
    savefig(fig, "q5_robustness")

    # ------------------------------------------------ (c) paired bootstrap ---
    banner("Q5(c) Paired bootstrap on validation predictions")
    ranked = sorted(CANDIDATES, key=lambda n: macro_f1(yva, val_pred[n]), reverse=True)
    pairs = [(ranked[0], ranked[1]), (ranked[0], "logreg")] if ranked[0] != "logreg" else [(ranked[0], ranked[1])]
    bs_rows, bs_store = [], {}
    for a, b in pairs:
        diffs = paired_bootstrap(yva, val_pred[a], val_pred[b])
        bs_store[f"{a}-{b}"] = diffs
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        bs_rows.append({"model_A": MODEL_LABELS[a], "model_B": MODEL_LABELS[b],
                        "observed_diff": macro_f1(yva, val_pred[a]) - macro_f1(yva, val_pred[b]),
                        "boot_mean": diffs.mean(), "ci95_low": lo, "ci95_high": hi,
                        "pct_resamples_A_better": 100 * (diffs > 0).mean()})
    bs = pd.DataFrame(bs_rows)
    save_table(bs, "q5_bootstrap", f"Paired bootstrap of the Macro-F1 difference (A $-$ B). Sampling unit: one "
               f"validation example ({len(yva)} rows); {N_BOOTSTRAP} resamples; percentile 95\\% CI.")
    print(bs.to_string(index=False))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for k, v in bs_store.items():
        ax.hist(v, bins=50, alpha=0.6, label=k)
    ax.axvline(0, color="k")
    ax.set_xlabel("bootstrap Macro-F1 difference (A - B)")
    ax.legend()
    savefig(fig, "q5_bootstrap")

    # ------------------------------------------------ (d) multi-criteria ---
    banner("Q5(d) Multi-criteria selection")
    # Robustness = share of clean validation Macro-F1 that a model keeps under corruption,
    # averaged over every non-zero severity of both scenarios. Using a ratio keeps clean
    # accuracy out of this criterion (it is already counted under 'performance').
    def retention(label):
        r = rob[rob.model == label]
        out = []
        for scen in r.scenario.unique():
            s = r[r.scenario == scen].set_index("severity").macro_f1
            out.append((s[s.index > 0] / s.loc[0.0]).mean())
        return float(np.mean(out))

    raw = pd.DataFrame({
        "model": CANDIDATES,
        "cv_macro_f1": [cv_df.set_index("model").loc[MODEL_LABELS[n], "cv_macro_f1_mean"] for n in CANDIDATES],
        "robust_retention": [retention(MODEL_LABELS[n]) for n in CANDIDATES],
        "train_plus_infer_s": [cost[n]["train_time_s"] + cost[n]["inference_time_s"] for n in CANDIDATES],
        "interpretability_1to5": [INTERPRETABILITY[n] for n in CANDIDATES],
        "impl_simplicity_1to5": [IMPL_SIMPLICITY[n] for n in CANDIDATES],
    })
    norm = pd.DataFrame({
        "performance": minmax(raw.cv_macro_f1),
        "robustness": minmax(raw.robust_retention),
        "interpretability": minmax(raw.interpretability_1to5.astype(float)),
        "cost": 1 - minmax(np.log10(raw.train_plus_infer_s)),
        "complexity": minmax(raw.impl_simplicity_1to5.astype(float)),
    })
    # Alternative normalisation for the sensitivity check: value / best value (no stretching of
    # small gaps to the full 0-1 range). Cost uses fastest / own time.
    norm_ratio = pd.DataFrame({
        "performance": raw.cv_macro_f1 / raw.cv_macro_f1.max(),
        "robustness": raw.robust_retention / raw.robust_retention.max(),
        "interpretability": raw.interpretability_1to5 / 5.0,
        "cost": raw.train_plus_infer_s.min() / raw.train_plus_infer_s,
        "complexity": raw.impl_simplicity_1to5 / 5.0,
    })

    def score(w, nrm=None):
        nrm = norm if nrm is None else nrm
        return sum(nrm[k] * w[k] for k in w) / sum(w.values())

    raw["weighted_score"] = score(WEIGHTS)
    raw["rank"] = raw.weighted_score.rank(ascending=False).astype(int)
    table = pd.concat([raw[["model"]].assign(model=raw.model.map(MODEL_LABELS)),
                       raw.drop(columns="model"), norm.add_prefix("norm_")], axis=1).sort_values("rank")
    save_table(table, "q5_mcda", "Multi-criteria table. Robustness = mean share of clean validation Macro-F1 retained "
               "over all non-zero corruption severities of both scenarios. Raw criteria, min-max normalised criteria "
               "(1 = best; cost uses log10 seconds) and the weighted score with weights " +
               ", ".join(f"{k}={v}" for k, v in WEIGHTS.items()) + ".", digits=3)
    winner = raw.loc[raw.weighted_score.idxmax(), "model"]
    print(table.to_string(index=False))
    print(f"  selected: {winner}")

    sens = []
    for k in WEIGHTS:
        for f in [0.0, 0.5, 1.5, 2.0]:
            w = {**WEIGHTS, k: WEIGHTS[k] * f}
            sens.append({"perturbation": f"{k} x{f}", "winner": MODEL_LABELS[CANDIDATES[int(np.argmax(score(w)))]]})
    sens.append({"perturbation": "equal weights", "winner": MODEL_LABELS[CANDIDATES[int(np.argmax(score({k: 1 for k in WEIGHTS})))]]})
    sens.append({"perturbation": "performance only", "winner": MODEL_LABELS[CANDIDATES[int(np.argmax(norm.performance))]]})
    sens.append({"perturbation": "ratio-to-best normalisation, chosen weights",
                 "winner": MODEL_LABELS[CANDIDATES[int(np.argmax(score(WEIGHTS, norm_ratio)))]]})
    sens.append({"perturbation": "ratio-to-best normalisation, measured criteria only (perf, robust, cost)",
                 "winner": MODEL_LABELS[CANDIDATES[int(np.argmax(score(
                     {"performance": WEIGHTS["performance"], "robustness": WEIGHTS["robustness"],
                      "cost": WEIGHTS["cost"]}, norm_ratio)))]]})
    save_table(pd.DataFrame(sens), "q5_sensitivity_oat", "One-at-a-time weight sensitivity (weight multiplied by the factor, "
               "then renormalised).")
    rng = np.random.default_rng(SEED)
    keys = list(WEIGHTS)
    draws = rng.dirichlet(np.array([WEIGHTS[k] for k in keys]) * 20, size=5000)
    wins = pd.Series([CANDIDATES[int(np.argmax(score(dict(zip(keys, w)))))] for w in draws]).map(MODEL_LABELS)
    dir_df = (100 * wins.value_counts(normalize=True)).rename_axis("model").reset_index(name="pct_of_draws_winning")
    save_table(dir_df, "q5_sensitivity_dirichlet", "Share of 5000 random weight vectors (Dirichlet centred on the chosen "
               "weights, concentration 20) under which each model wins.", digits=2)
    print(dir_df.to_string(index=False))

    frozen = {"frozen_at": dt.datetime.now().isoformat(timespec="seconds"), "seed": SEED,
              "candidates": {n: params[n] for n in CANDIDATES}, "selection_metric": "weighted multi-criteria score",
              "weights": WEIGHTS, "interpretability": INTERPRETABILITY, "impl_simplicity": IMPL_SIMPLICITY,
              "selected_model": winner, "refit_for_test": "train+validation", "threshold": 0.5}
    # Once the test set has been used, the frozen configuration must never change again: a rerun
    # writes its result next to it instead (timings, and therefore the cost criterion, vary per run).
    target = RES / ("frozen_config_rerun.json" if (RES / "TEST_SET_USED.json").exists() else "frozen_config.json")
    target.write_text(json.dumps(frozen, indent=2))
    print(f"Configuration written to {target.relative_to(RES.parent)}. Q5(a-d) done.")


if __name__ == "__main__":
    main()
