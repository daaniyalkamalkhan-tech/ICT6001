"""Train, tune and calibrate the three models.

Run:  python -m phishx.train      (from the repo root, with src/ on PYTHONPATH)

Steps
1. Load PhiUSIIL, de-duplicate, group by registered domain, split 70/15/15.
2. Fit the feature builder on the training split only.
3. Tune Decision Tree, Random Forest and XGBoost with 5-fold
   StratifiedGroupKFold on the training split.
4. Calibrate each tuned model with isotonic regression on the validation split.
5. Train a "full URL" XGBoost too, to measure the PhiUSIIL shortcut.
"""

from __future__ import annotations

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .data import PROCESSED, ROOT, SEED, build_external, clean, grouped_split, load_phiusiil
from .features import FULL_FEATURES, HOST_FEATURES, FeatureBuilder

MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")
TUNE_ROWS = 60_000


def model_grid():
    return {
        "decision_tree": (DecisionTreeClassifier(random_state=SEED),
                          {"max_depth": [8, 12, 16, 24], "min_samples_leaf": [5]}),
        "random_forest": (RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=SEED),
                          {"max_depth": [16, None], "min_samples_leaf": [1, 5]}),
        "xgboost": (XGBClassifier(n_estimators=300, learning_rate=0.1, subsample=0.9,
                                  colsample_bytree=0.9, tree_method="hist", n_jobs=2,
                                  random_state=SEED, eval_metric="logloss"),
                    {"max_depth": [4, 6, 8], "min_child_weight": [1, 5]}),
    }


def tune(name, est, grid, X, y, groups):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    gs = GridSearchCV(est, grid, scoring="average_precision", cv=cv, n_jobs=1, refit=False)
    gs.fit(X, y, groups=groups)
    return gs.best_params_, float(gs.best_score_)


def main():
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PROCESSED, exist_ok=True)
    t0 = time.time()

    phi, clean_stats = clean(load_phiusiil())
    phi = grouped_split(phi)
    split_stats = {s: {"rows": int((phi.split == s).sum()),
                       "phishing": int(phi[phi.split == s].y.sum()),
                       "domains": int(phi[phi.split == s].group.nunique())}
                   for s in ("train", "val", "test")}
    overlap = {f"{a}&{b}": len(set(phi[phi.split == a].group) & set(phi[phi.split == b].group))
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    phi.to_csv(os.path.join(PROCESSED, "phiusiil_split.csv.gz"), index=False)

    ext_sets, ext_stats = build_external(phi)
    for name, df in ext_sets.items():
        df.to_csv(os.path.join(PROCESSED, f"{name}.csv"), index=False)

    tr, va = phi[phi.split == "train"], phi[phi.split == "val"]
    rng = np.random.RandomState(SEED)
    tune_groups = rng.permutation(tr.group.unique())
    sub = tr[tr.group.isin(set(tune_groups[: int(len(tune_groups) * TUNE_ROWS / len(tr))]))]

    report = {"cleaning": clean_stats, "splits": split_stats, "domain_overlap_between_splits": overlap,
              "external": ext_stats, "models": {}}

    for feature_set, feats in (("host", HOST_FEATURES), ("full", FULL_FEATURES)):
        builder = FeatureBuilder(feats).fit(tr.url, tr.y)
        Xtr, Xva = builder.transform(tr.url), builder.transform(va.url)
        Xsub = builder.transform(sub.url)
        names = ["decision_tree", "random_forest", "xgboost"] if feature_set == "host" else ["xgboost"]
        for name in names:
            est, grid = model_grid()[name]
            params, cv_ap = tune(name, est, grid, Xsub, sub.y, sub.group)
            est.set_params(**params)
            est.fit(Xtr, tr.y)
            cal = CalibratedClassifierCV(FrozenEstimator(est), method="isotonic")
            cal.fit(Xva, va.y)
            tag = f"{name}_{feature_set}"
            joblib.dump({"builder": builder, "raw": est, "calibrated": cal, "band": (0.30, 0.70),
                         "feature_set": feature_set, "params": params},
                        os.path.join(MODELS, f"{tag}.joblib"), compress=3)
            report["models"][tag] = {"params": params, "cv_average_precision": round(cv_ap, 4)}
            print(f"{tag}: {params} cv AP={cv_ap:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    # the app uses the host-feature XGBoost
    os.replace(os.path.join(MODELS, "xgboost_host.joblib"), os.path.join(MODELS, "phishx_xgb.joblib"))
    report["app_model"] = "models/phishx_xgb.joblib (xgboost, host features)"
    report["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(RESULTS, "training.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
