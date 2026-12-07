"""Question 5(e) - The single final evaluation of all frozen candidates on the untouched test set.

Reads results/frozen_config.json (written by q5_selection.py). Refuses to run twice unless
--force is given, so that the test set really is used once.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

from src.common import (MODEL_LABELS, RES, banner, build_classifier, classif_metrics, get_classification_data,
                        per_class_table, plot_confusion, save_table, savefig, scores_of)

MARKER = RES / "TEST_SET_USED.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-run even though the test set was already used")
    args = ap.parse_args()
    if MARKER.exists() and not args.force:
        raise SystemExit(f"The test set was already evaluated ({MARKER.read_text().strip()}). Use --force to re-run.")

    frozen = json.loads((RES / "frozen_config.json").read_text())
    d = get_classification_data()
    banner("Q5(e) Final test evaluation of frozen candidates")
    rows, models = [], {}
    for name, params in frozen["candidates"].items():
        m = build_classifier(name, params).fit(d["X_dev"], d["y_dev"])
        models[name] = m
        p, s = m.predict(d["X_test"]), scores_of(m, d["X_test"])
        rows.append({"model": MODEL_LABELS[name] + (" [SELECTED]" if name == frozen["selected_model"] else ""),
                     **classif_metrics(d["y_test"], p, s)})
    df = pd.DataFrame(rows)
    save_table(df[["model", "accuracy", "macro_f1", "roc_auc", "pr_auc", "recall[>50K]", "precision[>50K]"]],
               "q5_test_metrics", f"Final test-set results ({len(d['y_test'])} rows) of all frozen candidates, "
               "refitted on train+validation. Evaluated once; not used for any decision.")
    print(df[["model", "accuracy", "macro_f1", "roc_auc", "pr_auc"]].to_string(index=False))

    sel = frozen["selected_model"]
    ps = models[sel].predict(d["X_test"])
    save_table(per_class_table(d["y_test"], ps), "q5_test_selected_per_class",
               f"Per-class test metrics of the selected model ({MODEL_LABELS[sel]}).")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    plot_confusion(axes[0], d["y_test"], ps, f"{MODEL_LABELS[sel]} (test)")
    for name, m in models.items():
        s = scores_of(m, d["X_test"])
        RocCurveDisplay.from_predictions(d["y_test"], s, name=MODEL_LABELS[name], ax=axes[1])
        PrecisionRecallDisplay.from_predictions(d["y_test"], s, name=MODEL_LABELS[name], ax=axes[2])
    axes[1].set_title("ROC (test)")
    axes[2].set_title("Precision-Recall (test)")
    for ax in axes[1:]:
        ax.legend(fontsize=6)
    savefig(fig, "q5_test_curves")
    MARKER.write_text(json.dumps({"evaluated_at": dt.datetime.now().isoformat(timespec="seconds")}))
    print("Q5(e) done.")


if __name__ == "__main__":
    main()
