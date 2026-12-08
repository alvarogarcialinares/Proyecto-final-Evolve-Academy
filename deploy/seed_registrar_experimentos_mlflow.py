"""Importación retrospectiva de los cinco candidatos Component X.
Ejecutar desde el entorno MLflow. No deserializa, entrena ni modifica modelos.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from portable_paths import resolve_model_path

GOLD = ROOT / "data/processed/scania_mvp"
FEATURES = ROOT / "data/processed/scania_mvp_features_v1"
VAL = ROOT / "results/machine_learning_mvp_v2"
TEST = ROOT / "results/machine_learning_mvp_test"
EXPERIMENT = "Component X - Comparacion MVP"
POLICY = "precision_recall40"
MODELS = [
    "Random_Forest_v2", "LightGBM_base", "LightGBM_temporal",
    "LightGBM_temporal_profundo", "LightGBM_temporal_regularizado"
]
METRICS = ("threshold", "AP", "ROC_AUC", "precision", "recall", "F2",
           "alert_rate", "TP", "FP", "FN", "TN")
COMMON = dict(objective="binary", colsample_bytree=0.8, n_jobs=2,
              random_state=42, deterministic=True, force_col_wise=True,
              histogram_pool_size=256, verbosity=-1)
BASE = dict(COMMON, n_estimators=180, learning_rate=0.07, num_leaves=31,
            min_child_samples=80, max_bin=63, reg_lambda=1.0)
OPT = dict(BASE, learning_rate=0.05)
PARAMS = {
    "Random_Forest_v2": dict(n_estimators=100, max_depth=14, min_samples_leaf=10,
                            class_weight="balanced", random_state=42, n_jobs=2),
    "LightGBM_base": BASE,
    "LightGBM_temporal": BASE,
    "LightGBM_temporal_profundo": dict(OPT, n_estimators=450, num_leaves=63),
    "LightGBM_temporal_regularizado": dict(OPT, n_estimators=400,
        min_child_samples=160, max_bin=127, reg_lambda=5.0),
}
def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10)

def index_rows(rows):
    indexed = {}
    for row in rows:
        key = (row["model"], row["policy"])
        require(key not in indexed, f"Fila duplicada: {key}")
        indexed[key] = row
    return indexed

def numeric_metrics(row, keys):
    result = {}
    for key in keys:
        v = float(row[key])
        require(math.isfinite(v), f"Metrica no finita: {key}")
        result[key] = v
    return result

def preflight():
    """Verificar todos los archivos antes de registrar una sola ejecución."""
    selection_path = VAL / "selection.json"
    evaluation_path = TEST / "evaluation.json"
    val_path = VAL / "validation_all_thresholds.csv"
    test_path = TEST / "test_metrics.csv"
    vehicle_path = TEST / "test_vehicle_metrics.csv"
    selection = read_json(selection_path)
    evaluation = read_json(evaluation_path)
    features = read_json(FEATURES / "manifest.json")
    partition_sha = sha(GOLD / "partitions.csv")
    require(selection["partition_sha256"] == evaluation["partition_sha256"] ==
            partition_sha, "Las particiones no coinciden")
    require(evaluation["selection_sha256"] == sha(selection_path),
            "La selección ha cambiado después de la evaluación")
    require(selection["test_evaluated"] is False and evaluation["test_evaluated"] is True,
            "Estado inesperado de la evaluación")
    require(selection["model"] == evaluation["model"] and
            selection["policy"] == evaluation["policy"] == POLICY and
            close(selection["threshold"], evaluation["threshold"]), "Selección inconsistente")
    require(set(selection["candidate_artifacts"]) == set(MODELS), "Candidatos inesperados")
    require(set(selection["artifact_sha256"]) == set(MODELS), "Huellas incompletas")
    require(features["prediction_horizon"] == evaluation["prediction_horizon"] == 48,
            "Horizonte inconsistente")
    val = index_rows(read_csv(val_path))
    test = index_rows(read_csv(test_path))
    vehicle = index_rows(read_csv(vehicle_path))
    require(set(n for n, _ in val) == set(MODELS), "Validación incompleta")
    require(set(test) == set(vehicle), "Test por lectura y vehículo no coinciden")
    require(set(n for n, _ in test) == {selection["model"], "Random_Forest_v2"},
            "Modelos de test inesperados")
    require(set(test) == set(index_rows(evaluation["test_metrics"])),
            "Test CSV y JSON no coinciden")
    require(set(vehicle) == set(index_rows(evaluation["vehicle_metrics"])),
            "Test por vehículo CSV y JSON no coinciden")
    vehicle_keys = ("vehicles_evaluable", "vehicles_with_positive_reading",
        "vehicles_detected_in_horizon", "vehicles_alerted", "vehicle_detection_recall")
    for key, row in index_rows(evaluation["test_metrics"]).items():
        require(all(close(row[k], test[key][k]) for k in METRICS),
                f"Test CSV y JSON difieren: {key}")
    for key, row in index_rows(evaluation["vehicle_metrics"]).items():
        require(all(close(row[k], vehicle[key][k]) for k in vehicle_keys),
                f"Test por vehículo CSV y JSON difieren: {key}")
    winner = selection["model"]
    require(close(val[winner, POLICY]["threshold"], selection["threshold"]),
            "Umbral de selección distinto a CSV")
    require(close(val[winner, POLICY]["threshold"], test[winner, POLICY]["threshold"]),
            "Umbral de test distinto a validación")
    require(evaluation["artifact"] == selection["artifact"] ==
            selection["candidate_artifacts"][winner], "Artefacto seleccionado distinto")
    require(evaluation["artifact_sha256"] == selection["artifact_sha256"][winner],
            "Huella del ganador distinta")
    counts = {r["partition"]: r for r in read_csv(FEATURES / "summary.csv")}
    common_files = [selection_path, val_path, FEATURES / "manifest.json",
                    FEATURES / "summary.csv"]
    plans = []
    for name in MODELS:
        artifact = resolve_model_path(ROOT, selection["candidate_artifacts"][name])
        require(artifact.is_relative_to(ROOT / "models") and artifact.is_file(),
                f"Modelo local no encontrado: {artifact}")
        digest = sha(artifact)
        require(digest == selection["artifact_sha256"][name], f"Huella incorrecta: {name}")
        row = val[name, POLICY]
        require(float(row["recall"]) >= float(selection["minimum_recall"]),
                f"Recall de validación inferior al mínimo: {name}")
        params = dict(PARAMS[name])
        params.update(feature_count=114 if name in MODELS[:2] else 326,
                      prediction_horizon=48, selection_policy=POLICY,
                      minimum_validation_recall=selection["minimum_recall"],
                      alert_threshold=float(row["threshold"]),
                      training_source="muestra_original_5000" if name == MODELS[0] else "train_mvp")
        if name != MODELS[0]:
            params.update(train_rows=int(counts["train"]["known"]),
                          train_vehicles=int(counts["train"]["vehicles"]))
        metrics = {}
        for (n, policy), values in val.items():
            if n == name:
                prefix = "val" if policy == POLICY else "val_" + policy
                metrics.update({prefix + "_" + k: v for k, v in numeric_metrics(values, METRICS).items()})
        if name != MODELS[0]:
            metrics["fit_seconds"] = numeric_metrics(row, ("fit_seconds",))["fit_seconds"]
        files = list(common_files)
        for (n, policy), values in test.items():
            if n == name:
                prefix = "test" if policy == POLICY else "test_" + policy
                metrics.update({prefix + "_" + k: v for k, v in numeric_metrics(values, METRICS).items()})
                metrics.update({prefix + "_" + k: v for k, v in
                                numeric_metrics(vehicle[n, policy], vehicle_keys).items()})
                require(close(values["threshold"], val[n, policy]["threshold"]),
                        f"Umbral modificado en test: {n} {policy}")
        if any(n == name for n, _ in test):
            files += [evaluation_path, test_path, vehicle_path]
            files += [TEST / f for f in ("precision_recall_test.png", "confusion_comparison_test.png")
                      if (TEST / f).is_file()]
        fingerprint = hashlib.sha256(json.dumps({
            "schema": 1, "model": name, "artifact_sha256": digest, "params": params,
            "metrics": metrics, "sources": {f.relative_to(ROOT).as_posix(): sha(f) for f in files}
        }, sort_keys=True).encode()).hexdigest()
        plans.append(dict(name=name, artifact=artifact, digest=digest, params=params,
            metrics=metrics, files=files, fingerprint=fingerprint,
            selected=name == winner, partition_sha=partition_sha))
    return plans

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    parser.add_argument("--check-only", action="store_true", help="Validar archivos sin conectar a MLflow")
    args = parser.parse_args()
    plans = preflight()
    print("Preflight correcto: cinco modelos y huellas verificadas.")
    if args.check_only:
        for plan in plans:
            print(plan["name"], "precision validacion:", plan["metrics"]["val_precision"])
        return
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    exp = mlflow.set_experiment(EXPERIMENT)
    for plan in plans:
        matching = client.search_runs([exp.experiment_id],
            filter_string=f"tags.import_fingerprint = '{plan['fingerprint']}'",
            max_results=100)
        finished = [r for r in matching if r.info.status == "FINISHED" and
                    r.data.tags.get("import_complete") == "true"]
        if finished:
            print("Ya registrado:", plan["name"], finished[0].info.run_id, flush=True)
            continue
        with mlflow.start_run(experiment_id=exp.experiment_id, run_name=plan["name"]) as run:
            mlflow.set_tags({
                "import_type": "retrospective", "import_fingerprint": plan["fingerprint"],
                "artifact_sha256": plan["digest"], "partition_sha256": plan["partition_sha"],
                "selected_for_mvp": str(plan["selected"]).lower(),
                "test_evaluated": str("test_precision" in plan["metrics"]).lower(),
                "score_kind": "uncalibrated_risk_score", "usage": "historical_demo_only",
                "parameter_source": "notebooks_02_v2_05_06", "import_complete": "false"})
            mlflow.log_params(plan["params"])
            mlflow.log_metrics(plan["metrics"])
            mlflow.log_artifact(str(plan["artifact"]), artifact_path="model_bundle")
            for f in plan["files"]:
                mlflow.log_artifact(str(f), artifact_path="evidence/" + f.parent.name)
            mlflow.set_tag("import_complete", "true")
            print("Registrado:", plan["name"], run.info.run_id, flush=True)
    print("Importación terminada. No se ha entrenado ni modificado ningún modelo.")
    print("MLflow:", args.tracking_uri)

if __name__ == "__main__":
    main()
