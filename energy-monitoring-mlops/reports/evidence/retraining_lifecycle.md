# Retraining Lifecycle and Champion Promotion

Registry state checked November 30, 2026 against the local `mlflow.db` using a read-only query. This document describes the two retained model versions. No training or model registration was run for this update.

## 1. Drift trigger

Drift monitoring compares inputs and predictions against the training reference. Retraining is considered when dataset drift coincides with performance degradation: a failed release quality gate or RMSE at least 10% above the baseline. Drift reports can be refreshed independently of the model registry and do not create versions.

## 2. Candidate evaluation and quality gates

Every new candidate is registered and evaluated on validation and test data. The gates require MAE ? 35 Wh, RMSE ? 65 Wh, R? ? 0.50, and RMSE no worse than the persistence baseline on the same split. Passing candidates receive `@staging`. A candidate becomes `@champion` only when its validation RMSE is strictly lower than the incumbent's. Test data is a release check, not the selection criterion.

## 3. Live registry audit

The local registry contains exactly **two versions** of `energy-forecaster`:

| Version | Model | Quality gate | Validation RMSE (Wh) | Test RMSE (Wh) | Alias |
|---|---|---|---|---|---|
| v1 | Two-stage hurdle | passed | 59.6618 | 62.5553 | `@champion` |
| v2 | Retrained two-stage hurdle | passed | 59.6986 | 63.1637 | `@staging` |

Version counts and aliases were read from `model_versions` and `registered_model_aliases`. Gate outcomes and metrics above are recorded model results, not a new evaluation. v2 has higher validation RMSE, so v1 remains the champion.

| Version | Training run ID |
|---|---|
| v1 | `e78a36504a434cfa832213de713c6278` |
| v2 | `e2f2af48b7dc4f0a8fbc68252b5fd7c3` |

## 4. Promotion policy

A passing candidate with better validation RMSE becomes champion. A passing candidate with equal or worse validation RMSE remains staging. A failing candidate receives no serving alias. These rules are implemented in `src/models/registry.py`; running `run_registry.py` or `run_zenml.py` evaluates and registers new candidates.

## 5. Export and serving

The current `models/champion/serving_metadata.json` identifies **v1**, alias `champion`, run `e78a36504a434cfa832213de713c6278`, exported `2026-11-30T08:52:38.213079+00:00`. `registered_model_meta` also identifies v1.

`python scripts/export_champion.py` copies the selected champion into `models/champion/` and updates its metadata. It does not train or create a model version. Skip it when the existing export is available and the selected champion has not changed.

Compose mounts the exported bundle into the API. After replacing it with a new export, restart the API with `docker compose restart api`. Standalone images include the bundle at build time and require a rebuild and redeployment to update that bundled copy. Check `/health` or `/model-info` for the version actually loaded.

## 6. Routine startup without creating versions

Run commands from `energy-monitoring-mlops/`:

```powershell
# Inspect existing experiments and the two registered versions.
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

In a separate terminal, start the existing API and monitoring stack:

```powershell
docker compose up -d
```

Neither command creates model versions. `docker compose ps` is an optional status check. Drift report generation is also optional and does not create model versions. To retain only the current two versions, avoid running training/registration commands unless a new candidate is intended.
