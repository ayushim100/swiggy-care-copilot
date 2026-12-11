"""Part B tasks 2-9: split, baselines, ensembles, cross-validation, tuning, threshold, interpretation,
fairness and versioning of the refund-risk model.

Run from the repository root:  python -m src.train
Prints every table used in docs/modelling_report.md (also saved to models/train_output.md) and writes
models/model_v1.pkl, models/model_v2.pkl, models/feature_meta.json and models/metrics.json.
"""
import datetime as dt
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, \
    train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.predict import FEATURE_META, MODEL_FILES, model_matrix
from src.segments import ORDERS_MODEL

RS = 42
TARGET = "refund_requested"
TUNING_SCORING = "average_precision"
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
COST_FP_INR, COST_FN_INR = 15, 120
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
OUT_LINES = []


def out(*parts):
    line = " ".join(str(p) for p in parts)
    print(line)
    OUT_LINES.append(line)


def table(df, index=True):
    out(df.round(4).to_markdown(index=index))
    out("")


def clean_params(params):
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in params.items()}


def load_split():
    df = pd.read_csv(ORDERS_MODEL)
    X, y = model_matrix(df), df[TARGET].astype(int)
    tier2 = df["city_tier_Tier-2"].astype(int)
    X_tr, X_te, y_tr, y_te, t_tr, t_te = train_test_split(X, y, tier2, test_size=0.2, stratify=y, random_state=RS)
    return X_tr, X_te, y_tr, y_te, t_te


def test_metrics(model, X_te, y_te, threshold=0.5):
    p = model.predict_proba(X_te)[:, 1]
    pred = (p >= threshold).astype(int)
    return {"precision": precision_score(y_te, pred, zero_division=0), "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, p)}


def cm_table(y, pred):
    cm = confusion_matrix(y, pred)
    return pd.DataFrame(cm, index=["actual 0 (no refund)", "actual 1 (refund)"],
                        columns=["predicted 0", "predicted 1"])


def main():
    X_tr, X_te, y_tr, y_te, tier2_te = load_split()
    feature_cols = list(X_tr.columns)
    out("## Split")
    split = pd.DataFrame({"rows": [len(y_tr), len(y_te)], "no refund (0)": [(y_tr == 0).sum(), (y_te == 0).sum()],
                          "refund (1)": [(y_tr == 1).sum(), (y_te == 1).sum()],
                          "refund rate %": [y_tr.mean() * 100, y_te.mean() * 100]}, index=["train", "test"])
    table(split)
    out("number of model features:", len(feature_cols))
    out("")

    # ---------------------------------------------------------------- baselines
    out("## Always-no-refund baseline")
    acc0 = accuracy_score(y_te, np.zeros_like(y_te))
    out(f"accuracy on test: {acc0:.4f}")
    out("")

    models = {
        "Logistic regression": Pipeline([("scaler", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=5000, random_state=RS))]),
        "Random forest": RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RS, n_jobs=-1),
        "XGBoost": XGBClassifier(random_state=RS, eval_metric="logloss", n_jobs=4),
    }
    rows, fitted = [], {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        fitted[name] = m
        tm = test_metrics(m, X_te, y_te)
        cv = cross_val_score(m, X_tr, y_tr, cv=CV, scoring="roc_auc")
        train_auc = roc_auc_score(y_tr, m.predict_proba(X_tr)[:, 1])
        rows.append({"model": name, **{f"test {k}": v for k, v in tm.items()},
                     "CV ROC AUC mean": cv.mean(), "CV ROC AUC std": cv.std(),
                     "train ROC AUC": train_auc, "train - CV gap": train_auc - cv.mean()})
        if name == "Logistic regression":
            out("## Logistic regression (threshold 0.5): confusion matrix on test")
            table(cm_table(y_te, (m.predict_proba(X_te)[:, 1] >= 0.5).astype(int)))
            out("metrics:", json.dumps({k: round(v, 4) for k, v in tm.items()}))
            out("")
    base = pd.DataFrame(rows).set_index("model")
    out("## Untuned models: test metrics (threshold 0.5) and 5-fold stratified CV on the training part")
    table(base)
    for name, m in fitted.items():
        if name != "Logistic regression":
            out(f"### {name}: confusion matrix on test (threshold 0.5)")
            table(cm_table(y_te, (m.predict_proba(X_te)[:, 1] >= 0.5).astype(int)))
    v1_name = base["CV ROC AUC mean"].idxmax()
    out(f"best untuned baseline by CV ROC AUC: {v1_name}")
    out("")

    # ---------------------------------------------------------------- tuning
    rf_grid = {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 10],
               "max_features": ["sqrt", 0.5], "class_weight": [None, "balanced_subsample"]}
    gs = GridSearchCV(RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RS, n_jobs=-1),
                      rf_grid, scoring=TUNING_SCORING, cv=CV, n_jobs=1)
    gs.fit(X_tr, y_tr)
    xgb_space = {"n_estimators": randint(100, 600), "max_depth": randint(2, 7),
                 "learning_rate": uniform(0.01, 0.2), "subsample": uniform(0.6, 0.4),
                 "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 10),
                 "scale_pos_weight": [1, 3, 8.4]}
    N_ITER = 30
    rs = RandomizedSearchCV(XGBClassifier(random_state=RS, eval_metric="logloss", n_jobs=4), xgb_space,
                            n_iter=N_ITER, scoring=TUNING_SCORING, cv=CV, random_state=RS, n_jobs=1)
    rs.fit(X_tr, y_tr)
    n_grid = len(gs.cv_results_["params"])
    out("## Tuning (5-fold stratified CV on the training part, scoring =", TUNING_SCORING + ")")
    tune_rows = []
    for name, search in [("Random forest (GridSearchCV)", gs), ("XGBoost (RandomizedSearchCV)", rs)]:
        tm = test_metrics(search.best_estimator_, X_te, y_te)
        cv_auc = cross_val_score(search.best_estimator_, X_tr, y_tr, cv=CV, scoring="roc_auc")
        tune_rows.append({"model": name, "combinations evaluated": len(search.cv_results_["params"]),
                          f"CV {TUNING_SCORING}": search.best_score_, "CV ROC AUC mean": cv_auc.mean(),
                          "CV ROC AUC std": cv_auc.std(), **{f"test {k}": v for k, v in tm.items()}})
        out(f"{name} best_params_: {clean_params(search.best_params_)}")
    out(f"grid combinations = {n_grid} (x5 folds = {n_grid * 5} fits); randomized n_iter = {N_ITER} "
        f"(x5 folds = {N_ITER * 5} fits)")
    out("")
    tuned = pd.DataFrame(tune_rows).set_index("model")
    table(tuned)
    champ_key = tuned[f"CV {TUNING_SCORING}"].idxmax()
    champion = gs.best_estimator_ if champ_key.startswith("Random") else rs.best_estimator_
    out(f"champion by cross-validated {TUNING_SCORING}: {champ_key}")
    out("")

    # ---------------------------------------------------------------- threshold & cost
    p_te = champion.predict_proba(X_te)[:, 1]
    th_rows = []
    for t in THRESHOLDS:
        pred = (p_te >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        th_rows.append({"threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                        "precision": precision_score(y_te, pred, zero_division=0),
                        "recall": recall_score(y_te, pred), "F1": f1_score(y_te, pred),
                        "cost FP (INR)": fp * COST_FP_INR, "cost FN (INR)": fn * COST_FN_INR,
                        "total cost (INR)": fp * COST_FP_INR + fn * COST_FN_INR})
    th = pd.DataFrame(th_rows)
    out("## Decision threshold and cost (champion, test set)")
    table(th, index=False)
    best_t = float(th.loc[th["total cost (INR)"].idxmin(), "threshold"])
    out("cheapest threshold:", best_t)
    out("")

    # ---------------------------------------------------------------- regularization
    # scikit-learn 1.10 replaced penalty= / C= with l1_ratio= / alpha= (alpha = 1 / C):
    # l1_ratio = 0 is pure L2, l1_ratio = 1 is pure L1; alpha = 10 is the old C = 0.1.
    # The default lbfgs solver cannot do L1, so both fits use saga (supports L1 and L2).
    out("## L1 vs L2 logistic regression (solver saga, alpha = 10 i.e. C = 0.1, standardised features)")
    reg = {}
    for pen, ratio in [("l2", 0.0), ("l1", 1.0)]:
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(l1_ratio=ratio, alpha=10.0, solver="saga", max_iter=20000,
                                                    tol=1e-6, random_state=RS))]).fit(X_tr, y_tr)
        coef = pd.Series(pipe.named_steps["clf"].coef_[0], index=feature_cols)
        reg[pen] = (pipe, coef)
        tm = test_metrics(pipe, X_te, y_te)
        out(f"{pen.upper()}: zero coefficients = {(coef == 0).sum()} of {len(coef)}; test ROC AUC = {tm['roc_auc']:.4f}")
    removed = list(reg["l1"][1][reg["l1"][1] == 0].index)
    out("features removed by L1 (coefficient exactly 0):", removed)
    out("")
    coef_tab = pd.DataFrame({"L2 coef": reg["l2"][1], "L1 coef": reg["l1"][1]})
    coef_tab = coef_tab.reindex(coef_tab["L2 coef"].abs().sort_values(ascending=False).index)
    table(coef_tab)

    # ---------------------------------------------------------------- RF interpretation
    rf = fitted["Random forest"]
    out(f"## Random forest (untuned, 300 trees) out-of-bag score (accuracy): {rf.oob_score_:.4f}")
    if hasattr(gs.best_estimator_, "oob_score_"):
        out(f"tuned random forest out-of-bag score (accuracy): {gs.best_estimator_.oob_score_:.4f}")
    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False).head(10)
    perm = permutation_importance(rf, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=RS, n_jobs=1)
    perm_s = pd.DataFrame({"perm mean": perm.importances_mean, "perm std": perm.importances_std},
                          index=feature_cols)
    imp_tab = pd.DataFrame({"impurity importance": imp}).join(perm_s)
    out("## Top-10 impurity importance and test-set permutation importance (scoring = roc_auc)")
    table(imp_tab)

    # ---------------------------------------------------------------- fairness
    pred = (p_te >= best_t).astype(int)
    fair = []
    for label, mask in [("Metro", tier2_te.values == 0), ("Tier-2", tier2_te.values == 1)]:
        yt, yp = y_te.values[mask], pred[mask]
        fair.append({"group": label, "test orders": int(mask.sum()), "positives": int(yt.sum()),
                     "predicted risky share": yp.mean(), "recall": recall_score(yt, yp),
                     "precision": precision_score(yt, yp, zero_division=0)})
    fair = pd.DataFrame(fair).set_index("group")
    out(f"## Fairness by city_tier (champion at threshold {best_t})")
    table(fair)
    gaps = (fair.loc["Metro"] - fair.loc["Tier-2"]).abs()[["predicted risky share", "recall", "precision"]]
    out("absolute gaps:", json.dumps({k: round(float(v), 4) for k, v in gaps.items()}))
    out("")
    # extra groups (reporting only): membership level, weather and customer segment
    groups = {"membership": X_te["membership_level_code"].map({0: "Basic", 1: "Silver", 2: "Gold"}),
              "weather": X_te["weather_Rain"].map({0: "Clear", 1: "Rain"}),
              "segment": X_te[[f"segment_{k}" for k in range(3)]].values.argmax(1)}
    extra = []
    for gname, gvals in groups.items():
        gvals = np.asarray(gvals)
        for g in sorted(set(gvals), key=str):
            mask = gvals == g
            yt, yp = y_te.values[mask], pred[mask]
            extra.append({"attribute": gname, "group": g, "test orders": int(mask.sum()), "positives": int(yt.sum()),
                          "predicted risky share": yp.mean(), "recall": recall_score(yt, yp, zero_division=0),
                          "precision": precision_score(yt, yp, zero_division=0)})
    out(f"## Fairness by other groups (champion at threshold {best_t}, reporting only)")
    table(pd.DataFrame(extra), index=False)

    # ---------------------------------------------------------------- versioning
    v1 = fitted[v1_name]
    joblib.dump(v1, MODEL_FILES["v1"])
    joblib.dump(champion, MODEL_FILES["v2"])
    with open(FEATURE_META, "w", encoding="utf-8") as f:
        json.dump({"feature_columns": feature_cols}, f, indent=1)
    v1m, v2m = test_metrics(v1, X_te, y_te), test_metrics(champion, X_te, y_te)
    v2t = test_metrics(champion, X_te, y_te, threshold=best_t)
    metrics = {"date": dt.date.today().isoformat(), "risk_threshold": best_t,
               "v1": {"name": v1_name, **v1m, "params": str(v1.get_params() if not hasattr(v1, "named_steps")
                                                              else v1.named_steps["clf"].get_params())},
               "v2": {"name": champ_key, **v2m, "f1_at_threshold": v2t["f1"],
                      "precision_at_threshold": v2t["precision"], "recall_at_threshold": v2t["recall"],
                      "params": clean_params(gs.best_params_ if champ_key.startswith("Random") else rs.best_params_)}}
    with open(os.path.join("models", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1, default=float)
    out("## Saved models")
    out(json.dumps(metrics, indent=1, default=float))
    with open(os.path.join("models", "train_output.md"), "w", encoding="utf-8") as f:
        f.write("# Output of `python -m src.train`\n\n" + "\n".join(OUT_LINES) + "\n")


if __name__ == "__main__":
    main()
