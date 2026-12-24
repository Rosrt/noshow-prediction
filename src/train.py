"""Train, select and evaluate. Run from the repo root: python -m src.train"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import FEATURES, build, load


def models():
    numeric = [f for f in FEATURES if f != "neighbourhood"]
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="constant", fill_value=0), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["neighbourhood"]),
    ])
    return {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(prep, LogisticRegression(max_iter=2000)),
        "gradient_boosting": HistGradientBoostingClassifier(
            categorical_features="from_dtype", learning_rate=0.03, max_iter=300,
            max_leaf_nodes=15, min_samples_leaf=100, random_state=42),
    }


def score(y, p):
    top = np.argsort(-p, kind="stable")[: int(0.2 * len(p))]
    y = np.asarray(y)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 3),
        "pr_auc": round(float(average_precision_score(y, p)), 3),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "precision_top20": round(float(y[top].mean()), 3),
        "recall_top20": round(float(y[top].sum() / y.sum()), 3),
    }


def main():
    df = build(load("data/KaggleV2-May-2016.csv"))
    # Split by date: the model is always judged on appointments later than its training data.
    d1, d2 = df["appt_date"].quantile([0.6, 0.8])
    train = df[df.appt_date <= d1]
    valid = df[(df.appt_date > d1) & (df.appt_date <= d2)]
    test = df[df.appt_date > d2]

    results = {"rows": {"train": len(train), "valid": len(valid), "test": len(test)},
               "validation": {}}
    for name, m in models().items():
        m.fit(train[FEATURES], train.no_show)
        results["validation"][name] = score(valid.no_show, m.predict_proba(valid[FEATURES])[:, 1])

    best = max(results["validation"], key=lambda n: results["validation"][n]["pr_auc"])
    full = df[df.appt_date <= d2]
    model = models()[best].fit(full[FEATURES], full.no_show)
    p = model.predict_proba(test[FEATURES])[:, 1]
    results["selected"] = best
    results["test"] = score(test.no_show, p)
    results["test_no_show_rate"] = round(float(test.no_show.mean()), 3)
    base = models()["baseline"].fit(full[FEATURES], full.no_show)
    results["test_baseline"] = score(test.no_show, base.predict_proba(test[FEATURES])[:, 1])

    checked = test.assign(p=p, flagged=p >= np.quantile(p, 0.8),
                          age_group=np.where(test.age < 18, "under 18", np.where(test.age < 60, "18-59", "60+")))
    results["fairness"] = {
        col: {str(k): {"n": len(g), "no_show_rate": round(float(g.no_show.mean()), 3),
                       "flag_rate": round(float(g.flagged.mean()), 3),
                       "roc_auc": round(float(roc_auc_score(g.no_show, g.p)), 3)}
              for k, g in checked.groupby(col)}
        for col in ["gender", "welfare", "age_group"]}

    imp = permutation_importance(model, test[FEATURES], test.no_show, scoring="average_precision",
                                 n_repeats=5, random_state=42)
    order = np.argsort(imp.importances_mean)
    plt.figure(figsize=(8, 5))
    plt.barh(np.array(FEATURES)[order], imp.importances_mean[order])
    plt.xlabel("Drop in PR-AUC when shuffled")
    plt.tight_layout()
    plt.savefig("reports/feature_importance.png", dpi=150)
    plt.close()
    CalibrationDisplay.from_predictions(test.no_show, p, n_bins=10, strategy="quantile")
    plt.tight_layout()
    plt.savefig("reports/calibration.png", dpi=150)

    with open("reports/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    joblib.dump(model, "reports/model.joblib")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
