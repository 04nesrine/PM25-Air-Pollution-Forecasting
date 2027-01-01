"""Étapes 3 et 4 : réglage des hyperparamètres + évaluation sur les 3 schémas."""
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from common import (FEATURES, GRID, OUT, inner_splits, load_data, load_folds,
                    make_model, metrics)

df = load_data()
results, params = [], []

for scheme in ["temporal", "spatial", "standard"]:
    for i, (tr, va) in enumerate(load_folds(scheme)):
        train, val = df.loc[tr], df.loc[va]

        search = GridSearchCV(make_model(), GRID, cv=inner_splits(train, scheme),
                              scoring="neg_root_mean_squared_error", n_jobs=-1, refit=False)
        t0 = time.perf_counter()
        search.fit(train[FEATURES], train["target"])
        search_time = time.perf_counter() - t0

        cv = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
        best = cv.iloc[0]["params"]
        model = clone(make_model()).set_params(**best)

        t0 = time.perf_counter()
        model.fit(train[FEATURES], train["target"])
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = model.predict(val[FEATURES])
        pred_time = time.perf_counter() - t0

        results.append({"model": "KNN", "scheme": scheme, "fold": i,
                        **metrics(val["target"], pred),
                        "search_time_s": search_time, "fit_time_s": fit_time,
                        "inference_time_s": pred_time, "n_val": len(val),
                        "size_mb": len(pickle.dumps(model)) / 1e6})
        # les 3 meilleures configurations
        for rank, (_, r) in enumerate(cv.head(3).iterrows(), start=1):
            params.append({"model": "KNN", "scheme": scheme, "fold": i, "rank": rank,
                           "n_neighbors": r["param_knn__n_neighbors"],
                           "weights": r["param_knn__weights"], "p": r["param_knn__p"],
                           "inner_rmse": -r["mean_test_score"]})
        print(scheme, i, best, round(results[-1]["rmse"], 3))

results = pd.DataFrame(results)
results.to_csv(OUT / "results.csv", index=False)
pd.DataFrame(params).to_csv(OUT / "hyperparameters.csv", index=False)

# moyenne ± écart-type + IC 95 % bootstrap
rng = np.random.default_rng(42)
summary = []
for scheme, g in results.groupby("scheme"):
    for m in ["rmse", "mae", "r2"]:
        v = g[m].to_numpy()
        boot = rng.choice(v, size=(10000, len(v))).mean(axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        summary.append({"scheme": scheme, "metric": m, "mean": v.mean(),
                        "std": v.std(ddof=1), "ci_low": low, "ci_high": high})
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "summary.csv", index=False)
print(summary.round(3).to_string(index=False))

rmse = results.groupby("scheme")["rmse"].mean()
print("Gap aléatoire - temporel :", round(rmse["standard"] - rmse["temporal"], 3))
print("Gap aléatoire - spatial  :", round(rmse["standard"] - rmse["spatial"], 3))
