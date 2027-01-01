"""Étape 7 : robustesse, statistiques, stabilité, cas locaux, métadonnées."""
import hashlib
import platform
from datetime import datetime
from importlib.metadata import version
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, wilcoxon
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from common import (FEATURES, GRID, OUT, ROOT, inner_splits, load_data, load_folds,
                    make_model, metrics)

SCHEMES = ["temporal", "spatial", "standard"]
df = load_data()
hp = pd.read_csv(OUT / "hyperparameters.csv")


def params(k, w, p):
    return {"knn__n_neighbors": int(k), "knn__weights": w, "knn__p": int(p)}


def best_params(scheme, fold):
    r = hp[(hp.scheme == scheme) & (hp.fold == fold) & (hp["rank"] == 1)].iloc[0]
    return params(r.n_neighbors, r.weights, r.p)


# 1. Robustesse des 3 meilleures configurations (sur le TRAIN uniquement)
print("1/5 robustesse...")
STEPS = [3, 5, 7, 10, 15, 20, 25]  # 25 sert seulement au test de robustesse
rows = []
for fold, (tr, _) in enumerate(load_folds("temporal")):
    train = df.loc[tr]
    splits = inner_splits(train, "temporal")
    cache = {}

    def score(k, w, p):
        if (k, w, p) not in cache:
            values = []
            for a, b in splits:
                m = make_model().set_params(**params(k, w, p))
                m.fit(train.iloc[a][FEATURES], train.iloc[a]["target"])
                values.append(metrics(train.iloc[b]["target"],
                                      m.predict(train.iloc[b][FEATURES]))["rmse"])
            cache[(k, w, p)] = float(np.mean(values))
        return cache[(k, w, p)]

    for _, r in hp[(hp.scheme == "temporal") & (hp.fold == fold)].iterrows():
        k, w, p = int(r.n_neighbors), r.weights, int(r.p)
        i = STEPS.index(k)
        near = [(STEPS[j], w, p) for j in (i - 1, i + 1) if 0 <= j < len(STEPS)]
        near += [(k, "distance" if w == "uniform" else "uniform", p), (k, w, 3 - p)]
        base = score(k, w, p)
        worst = max(score(*c) for c in near)
        change = 100 * (worst - base) / base
        rows.append({"fold": fold, "rank": r["rank"], "n_neighbors": k, "weights": w, "p": p,
                     "rmse": base, "worst_neighbour_rmse": worst, "degradation_pct": change,
                     "verdict": "stable" if change < 5 else "unstable"})
robust = pd.DataFrame(rows)
robust.to_csv(OUT / "robustness.csv", index=False)

# 2. Comparaisons statistiques : KNN réglé contre 2 références
print("2/5 statistiques...")
knn = pd.read_csv(OUT / "results.csv")
refs = []
for scheme in SCHEMES:
    for name, build in [("Mean", DummyRegressor), ("KNN_default", make_model)]:
        for fold, (tr, va) in enumerate(load_folds(scheme)):
            m = build().fit(df.loc[tr, FEATURES], df.loc[tr, "target"])
            refs.append({"model": name, "scheme": scheme, "fold": fold,
                         **metrics(df.loc[va, "target"], m.predict(df.loc[va, FEATURES]))})
refs = pd.DataFrame(refs)
refs.to_csv(OUT / "results_references.csv", index=False)

rng = np.random.default_rng(42)
signs = np.array([[1 if (n >> i) & 1 else -1 for i in range(5)] for n in range(32)])
comp = []
for scheme in SCHEMES:
    a = knn[knn.scheme == scheme].sort_values("fold")["rmse"].to_numpy()
    for name in ["Mean", "KNN_default"]:
        b = refs[(refs.scheme == scheme) & (refs.model == name)].sort_values("fold")["rmse"].to_numpy()
        d = a - b  # négatif = KNN réglé meilleur
        p = wilcoxon(a, b).pvalue
        boot = rng.choice(d, size=(10000, 5)).mean(axis=1)
        comp.append({"scheme": scheme, "model_a": "KNN_tuned", "model_b": name, "metric": "rmse",
                     "mean_diff": d.mean(), "ci_low": np.percentile(boot, 2.5),
                     "ci_high": np.percentile(boot, 97.5), "p_wilcoxon": p,
                     "p_permutation": np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12),
                     "effect_size_r": norm.isf(p / 2) / np.sqrt(5)})
comp = pd.DataFrame(comp)
order = comp.p_wilcoxon.sort_values().index  # correction de Holm-Bonferroni
adjusted = np.maximum.accumulate(comp.p_wilcoxon[order].to_numpy() * np.arange(len(comp), 0, -1))
comp.loc[order, "p_holm"] = np.minimum(adjusted, 1)
comp.to_csv(OUT / "comparisons.csv", index=False)

# 3. Stabilité du classement des variables
print("3/5 stabilité des variables...")
imp = {"temporal": pd.read_csv(OUT / "feature_importance.csv")
       .pivot(index="feature", columns="fold", values="importance")}
for scheme in ["spatial", "standard"]:
    cols = {}
    for fold, (tr, va) in enumerate(load_folds(scheme)):
        m = make_model().set_params(**best_params(scheme, fold))
        m.fit(df.loc[tr, FEATURES], df.loc[tr, "target"])
        r = permutation_importance(m, df.loc[va, FEATURES], df.loc[va, "target"], n_repeats=5,
                                   scoring="neg_root_mean_squared_error", random_state=42, n_jobs=-1)
        cols[fold] = pd.Series(r.importances_mean, index=FEATURES)
    imp[scheme] = pd.DataFrame(cols)


def compare(x, y):
    top = lambda s, n: set(s.nlargest(n).index)
    jac = lambda n: len(top(x, n) & top(y, n)) / len(top(x, n) | top(y, n))
    return {"spearman": spearmanr(x, y.reindex(x.index))[0],
            "jaccard_top3": jac(3), "jaccard_top5": jac(5)}


stab = [{"level": "folds", "a": f"{s}_fold{i}", "b": f"{s}_fold{j}", **compare(t[i], t[j])}
        for s, t in imp.items() for i, j in combinations(range(5), 2)]
stab += [{"level": "schemes", "a": s, "b": t, **compare(imp[s].mean(axis=1), imp[t].mean(axis=1))}
         for s, t in combinations(SCHEMES, 2)]
stab = pd.DataFrame(stab)
stab.to_csv(OUT / "ranking_stability.csv", index=False)

# 4. Cas locaux (modèle final : k=20, p=1, uniform)
print("4/5 cas locaux...")
dev = df[df["set"] != "test"]
final = make_model().set_params(**params(20, "uniform", 1)).fit(dev[FEATURES], dev["target"])
test = df[df["set"] == "test"].copy()
test["pred"] = final.predict(test[FEATURES])
test["abs_error"] = (test["pred"] - test["target"]).abs()
cases = []
for label, low, high in [("low", 0, 10), ("medium", 10, 25), ("high", 25, 50), ("extreme", 50, np.inf)]:
    group = test[(test.target >= low) & (test.target < high)].sort_values("abs_error")
    if len(group):
        cases.append((label, group.iloc[len(group) // 2]))  # cas d'erreur médiane
cases.append(("largest_error", test.loc[test.abs_error.idxmax()]))
local = []
for label, row in cases:
    x = final[:-1].transform(row[FEATURES].to_frame().T.astype(float))
    neighbours = dev["target"].to_numpy()[final[-1].kneighbors(x)[1][0]]
    local.append({"case": label, "date": row["date"].date(), "station": row["sensor_name"],
                  "observed": row["target"], "predicted": row["pred"],
                  "neighbours_min": neighbours.min(), "neighbours_max": neighbours.max(),
                  **{f: row[f] for f in FEATURES[:8]}})
local = pd.DataFrame(local)
local.to_csv(OUT / "local_cases.csv", index=False)

# 5. Métadonnées et versions exactes
print("5/5 métadonnées...")
libs = {n: version(n) for n in ["numpy", "pandas", "scikit-learn", "scipy"]}
(ROOT / "requirements.txt").write_text("".join(f"{n}=={v}\n" for n, v in libs.items()))
config = str(GRID) + str(FEATURES)
pd.DataFrame([{"date": datetime.now().isoformat(timespec="seconds"), "model": "KNN", "seed": 42,
               "python": platform.python_version(), **libs, "os": platform.platform(),
               "processor": platform.processor(),
               "config_hash": hashlib.sha256(config.encode()).hexdigest()[:12]}]
             ).to_csv(OUT / "experiments.csv", index=False)

print("\n--- Robustesse ---\n", robust.verdict.value_counts(), "\ndégradation max (%) :",
      round(robust.degradation_pct.max(), 2))
print("\n--- Comparaisons ---\n", comp[["scheme", "model_b", "mean_diff", "p_wilcoxon", "p_holm"]].round(3).to_string(index=False))
print("\n--- Stabilité ---\n", stab.groupby("level")[["spearman", "jaccard_top3", "jaccard_top5"]].mean().round(3))
print("\n--- Cas locaux ---\n", local[["case", "date", "observed", "predicted", "neighbours_min", "neighbours_max"]].round(2).to_string(index=False))
