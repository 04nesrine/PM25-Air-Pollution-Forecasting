"""Étape 6 : test final 2025-2026. À lancer UNE SEULE FOIS, à la fin."""
import pandas as pd
from sklearn.model_selection import GridSearchCV
from common import (FEATURES, GRID, OUT, inner_splits, load_data, make_model, metrics)

df = load_data()
dev, test = df[df["set"] != "test"], df[df["set"] == "test"].copy()

search = GridSearchCV(make_model(), GRID, cv=inner_splits(dev, "temporal"),
                      scoring="neg_root_mean_squared_error", n_jobs=-1)
search.fit(dev[FEATURES], dev["target"])
test["pred"] = search.predict(test[FEATURES])

print("Hyperparamètres :", search.best_params_)
print("Test global :", metrics(test["target"], test["pred"]))

monthly = pd.DataFrame([{"month": str(m), "n": len(g), **metrics(g["target"], g["pred"])}
                        for m, g in test.groupby(test["date"].dt.to_period("M"))])
monthly.to_csv(OUT / "test_monthly.csv", index=False)
test[["row_id", "date", "id", "target", "pred"]].to_csv(OUT / "test_predictions.csv", index=False)
print(monthly.round(3).to_string(index=False))
