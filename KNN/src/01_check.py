"""Étape 1 : vérifier les données et les folds."""
from common import load_data, load_folds

df = load_data()
print(df.shape)
print(df.groupby("set")["date"].agg(["size", "min", "max"]))
print("\nValeurs manquantes :\n", df.isna().sum()[lambda s: s > 0])

test_ids = set(df.index[df["set"] == "test"])
for scheme in ["temporal", "spatial", "standard"]:
    print(f"\n--- {scheme} ---")
    for i, (tr, va) in enumerate(load_folds(scheme)):
        assert not set(tr) & set(va), "lignes communes train/validation"
        assert not (set(tr) | set(va)) & test_ids, "le test est dans un fold"
        common = len(set(df.loc[tr, "id"]) & set(df.loc[va, "id"]))
        print(f"fold {i}: train={len(tr)} val={len(va)} stations communes={common}")
