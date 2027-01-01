"""Étape 2 : référence (moyenne du train) et KNN par défaut (k=5)."""
import pandas as pd
from sklearn.dummy import DummyRegressor
from common import FEATURES, OUT, load_data, load_folds, make_model, metrics

df = load_data()
rows = []
for name, build in [("Moyenne", lambda: DummyRegressor()), ("KNN_defaut", make_model)]:
    for i, (tr, va) in enumerate(load_folds("temporal")):
        model = build().fit(df.loc[tr, FEATURES], df.loc[tr, "target"])
        pred = model.predict(df.loc[va, FEATURES])
        rows.append({"model": name, "fold": i, **metrics(df.loc[va, "target"], pred)})

res = pd.DataFrame(rows)
res.to_csv(OUT / "baseline.csv", index=False)
print(res.groupby("model")[["rmse", "mae", "r2"]].mean().round(3))
