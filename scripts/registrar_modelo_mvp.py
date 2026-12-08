"""Publica el modelo seleccionado en MLflow sin entrenar ni cambiar el modelo local."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from registrar_experimentos_mlflow import preflight, ROOT, EXPERIMENT, require, sha

NAME = 'ComponentX_Risk'
ALIAS = 'demo'
CODE = [ROOT / 'src' / name for name in ['component_x_mlflow_loader.py', 'inference.py', 'feature_engineering.py']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracking-uri', default='http://127.0.0.1:5000')
    parser.add_argument('--runtime-python', default='python', help='Python original, no el entorno MLflow')
    args = parser.parse_args()
    plan, = [p for p in preflight() if p['selected']]
    evaluation_path = ROOT / 'results/machine_learning_mvp_test/evaluation.json'
    evaluation = json.loads(evaluation_path.read_text(encoding='utf-8'))
    demo_path = ROOT / 'data/processed/scania_demo_v1/manifest.json'
    demo = json.loads(demo_path.read_text(encoding='utf-8'))
    require(demo['artifact_sha256'] == plan['digest'] and demo['model'] == plan['name'] and
            demo['evaluation_sha256'] == sha(evaluation_path) and demo['threshold'] == evaluation['threshold'],
            'La demo no corresponde al modelo evaluado')
    requirements = [s.strip() for s in (ROOT / 'requirements-runtime.txt').read_text(encoding='utf-8').splitlines()
                    if s.strip() and not s.startswith('#')]
    # El modelo no depende de la interfaz Streamlit ni de matplotlib.
    model_reqs = ['mlflow==3.18.0'] + [s for s in requirements if not s.startswith(('streamlit==','matplotlib=='))]
    fingerprint = hashlib.sha256(json.dumps({'model':plan['digest'], 'evaluation':sha(evaluation_path),
        'code':{p.name:sha(p) for p in CODE}, 'requirements':model_reqs}, sort_keys=True).encode()).hexdigest()
    import mlflow
    from mlflow.tracking import MlflowClient
    require(mlflow.__version__ == '3.18.0', 'Se requiere MLflow 3.18.0')
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_registry_uri(args.tracking_uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    require(exp is not None, 'Registrar primero los cinco experimentos')
    runs = client.search_runs([exp.experiment_id], filter_string=f"tags.import_fingerprint = '{plan['fingerprint']}'")
    finished = [r for r in runs if r.info.status == 'FINISHED' and r.data.tags.get('import_complete') == 'true']
    require(bool(finished), 'No se encuentra la ejecucion retrospectiva del ganador')
    run_id = finished[0].info.run_id
    existing = [v for v in client.search_model_versions(f"name = '{NAME}'")
                if v.tags.get('package_fingerprint') == fingerprint and v.status == 'READY']
    require(len(existing) <= 1, 'Hay varias versiones del mismo paquete; revisar registro')
    tags = {'package_fingerprint':fingerprint, 'artifact_sha256':plan['digest'],
            'usage':'historical_demo_only', 'source_run_id':run_id,
            'score_kind':'uncalibrated_risk_score', 'validation_status':'pending_runtime_check'}
    if existing:
        mv = existing[0]
        uri = f'models:/{NAME}/{mv.version}'
        print('Version existente:', mv.version, flush=True)
    else:
        print('Empaquetando modelo sin deserializarlo en el entorno MLflow...', flush=True)
        with mlflow.start_run(run_id=run_id):
            info = mlflow.pyfunc.log_model(name='component_x_risk', loader_module='component_x_mlflow_loader',
                data_path=str(plan['artifact']), code_paths=[str(p) for p in CODE],
                pip_requirements=model_reqs,
                metadata={'model_name':plan['name'], 'artifact_sha256':plan['digest'],
                    'threshold':float(demo['threshold']), 'prediction_horizon':48,
                    'input_contract':'complete available history per vehicle; raw operational and specification columns',
                    'output_contract':'one row per reading, sorted by vehicle_id and time_step; score not calibrated'})
        uri = info.model_uri
        print('Modelo MLflow:', uri, flush=True)
        mv = None
    # Descargar el paquete real y comprobar sus predicciones con el Python de entrenamiento.
    with tempfile.TemporaryDirectory(prefix='componentx_registry_') as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=tmp))
        require((local/'MLmodel').is_file(), 'Paquete MLflow incompleto')
        subprocess.run([args.runtime_python, str(ROOT/'scripts/verificar_modelo_registry.py'),
                        '--package',str(local),'--artifact-name',plan['artifact'].name], check=True)
    if mv is None:
        mv = mlflow.register_model(uri, NAME, tags=tags, await_registration_for=120)
    require(mv.status == 'READY', f'Version no disponible: {mv.status}')
    client.set_model_version_tag(NAME, mv.version, 'validation_status', 'downloaded_loader_reference_verified')
    client.update_model_version(NAME, mv.version, description='Modelo experimental de Component X. Evaluacion independiente completada; autorizado exclusivamente para demo historica supervisada. No es un diagnostico ni un sistema de produccion.')
    client.set_registered_model_alias(NAME, ALIAS, mv.version)
    print(f'Registro: {NAME}, version {mv.version}, alias @{ALIAS}')
    print('URI:', f'models:/{NAME}@{ALIAS}')
    print('SHA-256:', plan['digest'])
    print('No se han modificado los modelos locales ni los datos.')

if __name__ == '__main__':
    main()
