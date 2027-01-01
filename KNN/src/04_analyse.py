"""Étape 5 : taille du train + importance des variables (folds temporels)."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from common import FEATURES, OUT, load_data, load_folds, make_model, metrics

df = load_data()
hp = pd.read_csv(OUT / "hyperparameters.csv")
hp = hp[(hp.scheme == "temporal") & (hp["rank"] == 1)].set_index("fold")

sizes, importances = [], []
for i, (tr, va) in enumerate(load_folds("temporal")):
    best = {"knn__n_neighbors": int(hp.loc[i, "n_neighbors"]),
            "knn__weights": hp.loc[i, "weights"], "knn__p": int(hp.loc[i, "p"])}
    val = df.loc[va]
    for frac in [0.10, 0.25, 0.50, 0.75, 1.00]:
        sub = tr[-int(len(tr) * frac):]  # les données les plus récentes
        model = make_model().set_params(**best).fit(df.loc[sub, FEATURES], df.loc[sub, "target"])
        score = metrics(val["target"], model.predict(val[FEATURES]))
        sizes.append({"fold": i, "fraction": frac, **score})

    # ici model est entraîné sur 100 % du train du fold
    imp = permutation_importance(model, val[FEATURES], val["target"], n_repeats=5,
                                 scoring="neg_root_mean_squared_error",
                                 random_state=42, n_jobs=-1)
    for f, v in zip(FEATURES, imp.importances_mean):
        importances.append({"model": "KNN", "fold": i, "feature": f, "importance": v})

sizes = pd.DataFrame(sizes)
sizes.to_csv(OUT / "training_size.csv", index=False)
print(sizes.groupby("fraction")["rmse"].mean().round(3))

imp = pd.DataFrame(importances)
imp["rank"] = imp.groupby("fold")["importance"].rank(ascending=False).astype(int)
imp.to_csv(OUT / "feature_importance.csv", index=False)
print(imp.groupby("feature")["importance"].mean().sort_values(ascending=False).round(3))
