"""Fonctions partagées par tous les scripts KNN."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 42

# id, latitude, longitude, sensor_name, set, fold, row_id ne sont PAS des variables d'entrée
FEATURES = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v",
            "NO2", "CO", "O3", "AOD", "doy_sin", "doy_cos"]

# 6 x 2 x 2 = 24 combinaisons (espace de recherche de l'énoncé)
GRID = {"knn__n_neighbors": [3, 5, 7, 10, 15, 20],
        "knn__weights": ["uniform", "distance"],
        "knn__p": [1, 2]}


def load_data():
    df = pd.read_csv(DATA / "shared_cleaned_dataset.csv", parse_dates=["date"])
    assert (df["row_id"] == df.index).all(), "Ne pas retrier le CSV : les folds en dépendent"
    angle = 2 * np.pi * df["date"].dt.dayofyear / 365.25
    df["doy_sin"], df["doy_cos"] = np.sin(angle), np.cos(angle)
    return df


def load_folds(scheme):
    with open(DATA / f"folds_{scheme}.json") as f:
        return [(np.array(k["train_indices"]), np.array(k["validation_indices"]))
                for k in json.load(f)]


def make_model():
    # imputation et scaling appris sur le train seulement, grâce au Pipeline
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsRegressor()),
    ])


def inner_splits(train, scheme):
    """Découpage interne (pour choisir les hyperparamètres), DANS le train uniquement."""
    if scheme == "temporal":
        # on découpe les DATES, pas les lignes
        dates = np.sort(train["date"].unique())
        cv = TimeSeriesSplit(n_splits=3, gap=1)
        return [(np.flatnonzero(train["date"].isin(dates[a])),
                 np.flatnonzero(train["date"].isin(dates[b]))) for a, b in cv.split(dates)]
    if scheme == "spatial":
        return list(GroupKFold(n_splits=3).split(train, groups=train["id"]))
    return list(KFold(n_splits=3, shuffle=True, random_state=SEED).split(train))


def metrics(y, pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred))}
