"""Question 3 - Numerical regression, regularisation and generalisation (California Housing).

Target: median house value of a census block group, in units of $100,000.
Protocol: fixed 60/20/20 split stratified on target deciles; Ridge/Lasso alpha chosen by
5-fold CV on the training partition; tree models tuned on validation. The test partition is
used once, in the final section, after all configurations are frozen.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.common import CV_FOLDS, N_JOBS, RES, SEED, banner, get_regression_data, save_table, savefig

UNIT = 100_000  # target unit in USD
RIDGE_ALPHAS = np.logspace(-3, 4, 15)
LASSO_ALPHAS = np.logspace(-4, 0, 13)
DT_GRID = {"max_depth": [2, 4, 6, 8, 10, 12, 15, None], "min_samples_leaf": [1, 5, 20, 50]}
RF_GRID = {"n_estimators": [300], "max_depth": [10, 20, None], "min_samples_leaf": [1, 5],
           "max_features": [1.0, 0.5, "sqrt"]}


def reg_metrics(y, p) -> dict:
    return {"MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mean_squared_error(y, p)), "R2": r2_score(y, p)}


def scaled(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def audit(d):
    banner("Q3(a) Audit")
    X, y = d["X"], d["y"]
    rows = []
    for c in X.columns:
        s = X[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        rows.append({"feature": c, "n_missing": int(s.isna().sum()), "mean": s.mean(), "std": s.std(),
                     "min": s.min(), "median": s.median(), "max": s.max(), "skew": s.skew(),
                     "n_beyond_3IQR": int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum())})
    ys = pd.Series(y)
    rows.append({"feature": "TARGET MedHouseVal", "n_missing": int(ys.isna().sum()), "mean": ys.mean(),
                 "std": ys.std(), "min": ys.min(), "median": ys.median(), "max": ys.max(), "skew": ys.skew(),
                 "n_beyond_3IQR": int((ys >= 5.0).sum())})
    save_table(pd.DataFrame(rows), "q3_audit",
               f"California Housing audit ({len(y)} block groups). For the target the last column counts "
               "values at the 5.0 cap ($\\geq$\\$500k) instead of 3$\\times$IQR outliers.", digits=3)

    corr = pd.concat([X, ys.rename("MedHouseVal")], axis=1).corr()
    pairs = [{"feature_a": a, "feature_b": b, "pearson_r": corr.loc[a, b]}
             for i, a in enumerate(X.columns) for b in X.columns[i + 1:] if abs(corr.loc[a, b]) > 0.5]
    pairs += [{"feature_a": c, "feature_b": "MedHouseVal (target)", "pearson_r": corr.loc[c, "MedHouseVal"]}
              for c in X.columns]
    save_table(pd.DataFrame(pairs).sort_values("pearson_r", key=abs, ascending=False), "q3_correlations",
               "Predictor pairs with $|r|>0.5$ and each predictor's correlation with the target.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(y, bins=60, color="tab:blue")
    axes[0].set_xlabel("MedHouseVal ($100k)")
    axes[0].set_ylabel("block groups")
    axes[0].set_title(f"Target distribution ({int((y >= 5.0).sum())} rows at cap 5.0)")
    im = axes[1].imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    axes[1].set_yticks(range(len(corr)), corr.columns, fontsize=7)
    for i in range(len(corr)):
        for j in range(len(corr)):
            axes[1].text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=axes[1])
    axes[1].set_title("Pearson correlation")
    savefig(fig, "q3_target_and_correlation")

    sizes = pd.DataFrame([{"partition": p, "n": len(d[f"y_{p}"]), "target_mean": d[f"y_{p}"].mean(),
                           "target_std": d[f"y_{p}"].std()} for p in ["train", "val", "test"]])
    save_table(sizes, "q3_split_sizes", f"Regression partitions (seed {SEED}, stratified on target deciles).", digits=3)


def main():
    d = get_regression_data()
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    audit(d)
    cv = KFold(CV_FOLDS, shuffle=True, random_state=SEED)

    # ------------------------------------------------ (d) regularisation ---
    banner("Q3(d) Ridge / Lasso alpha by 5-fold CV on training data")
    gs_r = GridSearchCV(scaled(Ridge()), {"model__alpha": RIDGE_ALPHAS}, cv=cv,
                        scoring="neg_root_mean_squared_error").fit(Xtr, ytr)
    gs_l = GridSearchCV(scaled(Lasso(max_iter=50000)), {"model__alpha": LASSO_ALPHAS}, cv=cv,
                        scoring="neg_root_mean_squared_error").fit(Xtr, ytr)
    a_r, a_l = gs_r.best_params_["model__alpha"], gs_l.best_params_["model__alpha"]
    print(f"  Ridge alpha={a_r:.4g}, Lasso alpha={a_l:.4g}")
    cvtab = pd.concat([
        pd.DataFrame({"model": "Ridge", "alpha": RIDGE_ALPHAS, "cv_RMSE": -gs_r.cv_results_["mean_test_score"],
                      "cv_RMSE_sd": gs_r.cv_results_["std_test_score"]}),
        pd.DataFrame({"model": "Lasso", "alpha": LASSO_ALPHAS, "cv_RMSE": -gs_l.cv_results_["mean_test_score"],
                      "cv_RMSE_sd": gs_l.cv_results_["std_test_score"]})])
    save_table(cvtab, "q3_ridge_lasso_cv", "5-fold CV RMSE (\\$100k) on the training partition over the alpha grids.")

    # coefficient paths and sparsity
    path_r, path_l = [], []
    for a in RIDGE_ALPHAS:
        path_r.append(scaled(Ridge(alpha=a)).fit(Xtr, ytr)[-1].coef_)
    for a in LASSO_ALPHAS:
        path_l.append(scaled(Lasso(alpha=a, max_iter=50000)).fit(Xtr, ytr)[-1].coef_)
    path_r, path_l = np.array(path_r), np.array(path_l)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for j, c in enumerate(Xtr.columns):
        axes[0].plot(RIDGE_ALPHAS, path_r[:, j], label=c)
        axes[1].plot(LASSO_ALPHAS, path_l[:, j], label=c)
    for ax, a, t in [(axes[0], a_r, "Ridge"), (axes[1], a_l, "Lasso")]:
        ax.set_xscale("log")
        ax.axvline(a, color="k", ls="--", lw=0.8)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_xlabel("alpha")
        ax.set_ylabel("standardised coefficient")
        ax.set_title(f"{t} coefficient path (CV choice dashed)")
    axes[1].legend(fontsize=7)
    savefig(fig, "q3_coef_paths")
    save_table(pd.DataFrame({"lasso_alpha": LASSO_ALPHAS, "n_zero_coefs": (np.abs(path_l) < 1e-10).sum(1)}),
               "q3_lasso_sparsity", "Number of exactly-zero Lasso coefficients (of 8) per alpha.")

    ols = scaled(LinearRegression()).fit(Xtr, ytr)
    coefs = pd.DataFrame({"feature": Xtr.columns, "OLS": ols[-1].coef_,
                          f"Ridge (a={a_r:.3g})": gs_r.best_estimator_[-1].coef_,
                          f"Lasso (a={a_l:.3g})": gs_l.best_estimator_[-1].coef_})
    save_table(coefs, "q3_coefficients", "Standardised coefficients (\\$100k per training SD of the feature).")

    # Controlled correlated-predictor experiment: add a noisy copy of MedInc, bootstrap the training set
    rng = np.random.default_rng(SEED)
    Xc = Xtr.assign(MedInc_copy=Xtr["MedInc"] + rng.normal(0, 0.05 * Xtr["MedInc"].std(), len(Xtr)))
    boot = {"OLS": [], "Ridge": [], "Lasso": []}
    for _ in range(100):
        b = rng.integers(0, len(Xc), len(Xc))
        for nm, mdl in [("OLS", LinearRegression()), ("Ridge", Ridge(alpha=a_r)), ("Lasso", Lasso(alpha=a_l, max_iter=50000))]:
            m = scaled(mdl).fit(Xc.iloc[b], ytr[b])[-1]
            boot[nm].append(m.coef_[[list(Xc.columns).index("MedInc"), list(Xc.columns).index("MedInc_copy")]])
    rows = []
    for nm, arr in boot.items():
        arr = np.array(arr)
        rows.append({"model": nm, "coef_MedInc_mean": arr[:, 0].mean(), "coef_MedInc_sd": arr[:, 0].std(),
                     "coef_copy_mean": arr[:, 1].mean(), "coef_copy_sd": arr[:, 1].std(),
                     "sum_mean": arr.sum(1).mean(), "pct_copy_zero": 100 * (np.abs(arr[:, 1]) < 1e-10).mean()})
    save_table(pd.DataFrame(rows), "q3_correlated_copy",
               "Controlled experiment: a near-duplicate of MedInc (r$\\approx$0.999) is added; standardised "
               "coefficients over 100 bootstrap resamples of the training set.")
    print(pd.DataFrame(rows).to_string(index=False))

    # ------------------------------------------------ (b) models ---
    banner("Q3(b) Tree models tuned on validation")

    def tune(make, grid):
        best, best_rmse, rows = None, np.inf, []
        for p in ParameterGrid(grid):
            m = make(p).fit(Xtr, ytr)
            r = np.sqrt(mean_squared_error(yva, m.predict(Xva)))
            rows.append({**{k: str(v) for k, v in p.items()}, "val_RMSE": r})
            if r < best_rmse:
                best, best_rmse = p, r
        return best, pd.DataFrame(rows).sort_values("val_RMSE")

    dt_best, dt_tab = tune(lambda p: DecisionTreeRegressor(random_state=SEED, **p), DT_GRID)
    rf_best, rf_tab = tune(lambda p: RandomForestRegressor(random_state=SEED, n_jobs=N_JOBS, **p), RF_GRID)
    save_table(dt_tab.head(10), "q3_tuning_dt", "Decision-tree regressor: top 10 validation configurations.")
    save_table(rf_tab, "q3_tuning_rf", "Random-forest regressor: validation tuning grid.")
    print(f"  DT best {dt_best}\n  RF best {rf_best}")

    makers = {
        "Dummy (mean)": lambda: DummyRegressor(strategy="mean"),
        "OLS": lambda: scaled(LinearRegression()),
        "Ridge": lambda: scaled(Ridge(alpha=a_r)),
        "Lasso": lambda: scaled(Lasso(alpha=a_l, max_iter=50000)),
        "Decision Tree": lambda: DecisionTreeRegressor(random_state=SEED, **dt_best),
        "Random Forest": lambda: RandomForestRegressor(random_state=SEED, n_jobs=N_JOBS, **rf_best),
    }
    fitted, rows = {}, []
    for nm, mk in makers.items():
        m = mk().fit(Xtr, ytr)
        fitted[nm] = m
        tr, va = reg_metrics(ytr, m.predict(Xtr)), reg_metrics(yva, m.predict(Xva))
        rows.append({"model": nm, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()},
                     "val_MAE_USD": va["MAE"] * UNIT, "val_RMSE_USD": va["RMSE"] * UNIT})
    met = pd.DataFrame(rows)
    save_table(met, "q3_metrics", "Regression metrics on train and validation (MAE/RMSE in \\$100k unless marked USD).", digits=3)
    print(met.to_string(index=False))

    # ------------------------------------------------ (c) complexity curves ---
    banner("Q3(c) Complexity curves")
    deg_rows = []
    for deg in range(1, 6):
        m = Pipeline([("poly", PolynomialFeatures(deg, include_bias=False)), ("scale", StandardScaler()),
                      ("model", LinearRegression())]).fit(Xtr, ytr)
        deg_rows.append({"degree": deg, "n_features": m[0].n_output_features_,
                         "train_RMSE": np.sqrt(mean_squared_error(ytr, m.predict(Xtr))),
                         "val_RMSE": np.sqrt(mean_squared_error(yva, m.predict(Xva)))})
    depth_rows = []
    for depth in range(1, 26):
        m = DecisionTreeRegressor(max_depth=depth, random_state=SEED).fit(Xtr, ytr)
        depth_rows.append({"max_depth": depth, "train_RMSE": np.sqrt(mean_squared_error(ytr, m.predict(Xtr))),
                           "val_RMSE": np.sqrt(mean_squared_error(yva, m.predict(Xva)))})
    deg_df, depth_df = pd.DataFrame(deg_rows), pd.DataFrame(depth_rows)
    save_table(deg_df, "q3_poly_degree", "OLS on polynomial features: training vs validation RMSE (\\$100k).")
    save_table(depth_df, "q3_tree_depth", "Decision-tree regressor: training vs validation RMSE by max depth.")
    print(deg_df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(deg_df.degree, deg_df.train_RMSE, "o-", label="train")
    axes[0].plot(deg_df.degree, deg_df.val_RMSE, "s-", label="validation")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("polynomial degree")
    axes[0].set_ylabel("RMSE ($100k, log scale)")
    axes[0].set_title("OLS complexity curve")
    axes[1].plot(depth_df.max_depth, depth_df.train_RMSE, "o-", label="train")
    axes[1].plot(depth_df.max_depth, depth_df.val_RMSE, "s-", label="validation")
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("RMSE ($100k)")
    axes[1].set_title("Decision-tree complexity curve")
    for ax in axes:
        ax.legend()
    savefig(fig, "q3_complexity_curves")

    # ------------------------------------------------ (e) diagnostics ---
    banner("Q3(e) Residual diagnostics on validation")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for col, nm in enumerate(["OLS", "Random Forest"]):
        p = fitted[nm].predict(Xva)
        axes[0, col].scatter(yva, p, s=3, alpha=0.3)
        axes[0, col].plot([0, 5.2], [0, 5.2], "k--", lw=0.8)
        axes[0, col].set_xlabel("actual ($100k)")
        axes[0, col].set_ylabel("predicted ($100k)")
        axes[0, col].set_title(f"{nm}: predicted vs actual (validation)")
        axes[1, col].scatter(p, yva - p, s=3, alpha=0.3)
        axes[1, col].axhline(0, color="k", lw=0.8)
        axes[1, col].set_xlabel("predicted ($100k)")
        axes[1, col].set_ylabel("residual = actual - predicted")
        axes[1, col].set_title(f"{nm}: residuals vs predicted")
    savefig(fig, "q3_residual_plots")

    best_nm = met.loc[met.val_RMSE.idxmin(), "model"]
    p = fitted[best_nm].predict(Xva)
    R = Xva.assign(actual=yva, predicted=p, residual=yva - p, abs_residual=np.abs(yva - p),
                   ols_predicted=fitted["OLS"].predict(Xva))
    top = R.nlargest(10, "abs_residual")
    save_table(top, "q3_large_residuals", f"Ten largest validation residuals of the {best_nm} (\\$100k).", digits=2)
    print(top.to_string())

    # ------------------------------------------------ final test (frozen) ---
    banner("Q3 final: frozen models evaluated once on the test partition")
    frozen = {"ridge_alpha": a_r, "lasso_alpha": a_l, "dt": dt_best, "rf": rf_best,
              "selected_by_validation": best_nm, "refit_on": "train+validation"}
    (RES / "q3_frozen_config.json").write_text(json.dumps(frozen, indent=2, default=str))
    Xdev = pd.concat([Xtr, Xva], ignore_index=True)
    ydev = np.concatenate([ytr, yva])
    rows = []
    for nm, mk in makers.items():
        m = mk().fit(Xdev, ydev)
        te = reg_metrics(d["y_test"], m.predict(d["X_test"]))
        rows.append({"model": nm, **{f"test_{k}": v for k, v in te.items()}, "test_RMSE_USD": te["RMSE"] * UNIT})
    save_table(pd.DataFrame(rows), "q3_test_metrics",
               "Final test-set metrics of the frozen regression models (refitted on train+validation).", digits=3)
    print(pd.DataFrame(rows).to_string(index=False))
    print("Q3 done.")


if __name__ == "__main__":
    main()
