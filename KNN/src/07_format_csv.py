"""Convertit les résultats KNN au format du PDF All_files_CSV (sans réentraînement)."""
import hashlib
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from common import FEATURES, GRID, OUT, load_data, metrics

DEST = OUT / "format_prof"
DEST.mkdir(exist_ok=True)
ID = {"model_id": "knn_pm25", "model_group": "G4"}
HW = f"{platform.processor() or platform.machine()}; {platform.system()}"
SCHEME = {"temporal": "temporal", "spatial": "spatial", "standard": "random_diagnostic"}


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def save(name, rows, columns):
    pd.DataFrame(rows).reindex(columns=columns.split()).to_csv(DEST / f"{name}.csv", index=False,
                                                               encoding="utf-8")
    print(name, len(rows), "lignes")


def boot_ci(v):
    means = np.random.default_rng(42).choice(v, size=(2000, len(v))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


knn, refs = read("results"), read("results_references")


# ---------- results.csv ----------
def row(scheme, fold, metric, value, **extra):
    return {**ID, "model_family": "kernel", "dataset_split": "validation",
            "cv_scheme": SCHEME[scheme],
            "cv_purpose": "diagnostic" if scheme == "standard" else
                          "generalization" if scheme == "spatial" else "selection",
            "cv_repetition": 0, "cv_fold": fold, "niveau": "fold" if fold >= 0 else "global",
            "metric": metric, "is_primary": metric == "rmse", "value": value, "train_size": 1.0,
            "horizon_step": 0, "random_state": 42, "hardware": HW, "n_features": len(FEATURES),
            "fold_file": f"folds_{scheme}.json", **extra}


rows = []
base_ids = {"Mean": {"model_id": "mean_baseline", "model_group": "baseline", "model_family": "baseline"},
            "KNN_default": {"model_id": "knn_default_pm25"}}
for m in ["rmse", "mae", "r2"]:
    for scheme in SCHEME:
        g = knn[knn.scheme == scheme]
        for _, r in g.iterrows():
            rows.append(row(scheme, int(r.fold), m, r[m], n_samples=r.n_val,
                            fit_time_sec=r.fit_time_s, search_time_sec=r.search_time_s,
                            inference_time_sec=r.inference_time_s, model_size_mb=r.size_mb))
        low, high = boot_ci(g[m].to_numpy())
        rows.append(row(scheme, -1, m, g[m].mean(), std=g[m].std(), ci_lower=low, ci_upper=high,
                        n_samples=g.n_val.sum()))
        for name, extra in base_ids.items():
            for _, r in refs[(refs.scheme == scheme) & (refs.model == name)].iterrows():
                rows.append(row(scheme, int(r.fold), m, r[m], **extra))
    for _, r in read("training_size").iterrows():
        rows.append(row("temporal", int(r.fold), m, r[m], train_size=r.fraction,
                        notes="training-size sensitivity (most recent data)"))

test = read("test_predictions")
for m, v in metrics(test.target, test.pred).items():
    rows.append(row("temporal", -1, m, v, dataset_split="future_test", cv_purpose="generalization",
                    n_samples=len(test), notes="final test 2025-2026"))
for _, r in read("robustness").iterrows():
    rows.append(row("temporal", int(r.fold), "rmse", r.rmse, config_rank=int(r["rank"]),
                    robustness_variant="reference", cv_purpose="selection",
                    notes=f"inner CV; worst neighbour RMSE={r.worst_neighbour_rmse:.3f}; {r.verdict}"))
save("results", rows, "model_id model_group model_family dataset_split cv_scheme cv_purpose "
     "cv_repetition cv_fold niveau metric is_primary value std ci_lower ci_upper n_samples "
     "train_size horizon_step forecast_origin baseline_metric_value config_rank robustness_variant "
     "delta_vs_reference random_state seed_group fit_time_sec search_time_sec inference_time_sec "
     "model_size_mb n_parameters n_trees hardware n_features fold_file notes")

# ---------- hyperparameters.csv et feature_importance.csv (folds temporels) ----------
hp = read("hyperparameters")
rows = [{**ID, "cv_repetition": 0, "cv_fold": int(r.fold), "config_rank": int(r["rank"]),
         "is_selected": r["rank"] == 1, "hyperparameter": h, "value": str(r[h])}
        for _, r in hp[hp.scheme == "temporal"].iterrows() for h in ["n_neighbors", "weights", "p"]]
rows += [{**ID, "cv_repetition": 0, "cv_fold": -1, "config_rank": 1, "is_selected": True,
          "hyperparameter": h, "value": v}
         for h, v in [("n_neighbors", "20"), ("weights", "uniform"), ("p", "1")]]
save("hyperparameters", rows, "model_id model_group cv_repetition cv_fold config_rank "
     "is_selected hyperparameter value")

rows = [{**ID, "cv_repetition": 0, "cv_fold": int(r.fold), "method": "permutation",
         "is_mandatory": True, "feature": r.feature, "importance": r.importance, "rank": int(r["rank"])}
        for _, r in read("feature_importance").iterrows()]
save("feature_importance", rows, "model_id model_group cv_repetition cv_fold method "
     "is_mandatory feature importance rank")

# ---------- comparisons.csv ----------
means = knn.groupby("scheme").rmse.mean()
ref_means = refs.groupby(["scheme", "model"]).rmse.mean()
rows = []
for i, r in read("comparisons").iterrows():
    b = base_ids[r.model_b]["model_id"]
    common = {**ID, "model_a": "knn_pm25", "model_b": b, "metric": "rmse", "is_primary_metric": True,
              "train_size": 1.0, "mean_a": means[r.scheme], "mean_b": ref_means[(r.scheme, r.model_b)],
              "delta": r.mean_diff, "delta_ci_lower": r.ci_low, "delta_ci_upper": r.ci_high,
              "bootstrap_n": 10000, "practically_relevant_threshold": 0.05,
              "practically_relevant": abs(r.mean_diff) >= 0.05 * ref_means[(r.scheme, r.model_b)],
              "is_baseline_comparison": r.model_b == "Mean", "notes": f"cv_scheme={SCHEME[r.scheme]}"}
    rows.append({**common, "comparison_id": f"W.{i + 1}", "comparison_type": "paired_wilcoxon",
                 "test_used": "wilcoxon", "effect_size_type": "wilcoxon_r",
                 "effect_size": r.effect_size_r, "p_value": r.p_wilcoxon,
                 "p_value_corrected": r.p_holm, "correction_method": "holm",
                 "significant": r.p_holm < 0.05})
    rows.append({**common, "comparison_id": f"P.{i + 1}", "comparison_type": "permutation",
                 "test_used": "permutation", "p_value": r.p_permutation, "n_permutations": 32,
                 "notes": common["notes"] + "; exact sign-flip test (32 permutations)"})
for other in ["temporal", "spatial"]:
    rows.append({**ID, "comparison_id": f"G.{other}", "model_a": "knn_pm25", "model_b": "knn_pm25",
                 "metric": "rmse", "is_primary_metric": True,
                 "comparison_type": f"optimism_gap_{other}", "mean_a": means["standard"],
                 "mean_b": means[other], "delta": means["standard"] - means[other],
                 "notes": f"random - {other}"})
save("comparisons", rows, "model_id model_group comparison_id binome_id model_a model_b metric "
     "is_primary_metric comparison_type horizon_step train_size mean_a mean_b delta delta_ci_lower "
     "delta_ci_upper effect_size_type effect_size p_value p_value_corrected correction_method "
     "test_used n_permutations bootstrap_n significant practically_relevant "
     "practically_relevant_threshold is_baseline_comparison plateau_reached notes")

# ---------- experiments.csv ----------
exp = read("experiments").iloc[0]
libs = {n: version(n) for n in ["numpy", "pandas", "scikit-learn", "scipy"]}
save("experiments", [{**ID, "description": "KNN, 10 features, same-day estimation, no PM2.5 lags",
                      "pipeline_hash": hashlib.sha256((str(GRID) + str(FEATURES)).encode()).hexdigest()[:12],
                      "library_versions": json.dumps(libs), "python_version": exp.python,
                      "hardware": HW, "search_strategy": "grid", "n_trials": 24,
                      "search_space_id": "G4_v1", "fold_file": "folds_temporal.json",
                      "end_time": exp.date}],
     "model_id model_group description pipeline_hash library_versions python_version hardware "
     "search_strategy n_trials search_space_id fold_file start_time end_time git_commit notes")

# ---------- ranking_stability.csv ----------
rows = [{"model_group": "G4", "model_a": "knn_pm25", "model_b": "knn_pm25",
         "comparison_axis": "across_folds" if r.level == "folds" else "across_schemes",
         "spearman_rho": r.spearman, "jaccard_top5": r.jaccard_top5,
         "rho_threshold_met": r.spearman > 0.8, "jaccard_threshold_met": r.jaccard_top5 > 0.6,
         "notes": f"{r.a} vs {r.b}"} for _, r in read("ranking_stability").iterrows()]
save("ranking_stability", rows, "model_group model_a model_b comparison_axis spearman_rho "
     "jaccard_top5 rho_threshold_met jaccard_threshold_met notes")
