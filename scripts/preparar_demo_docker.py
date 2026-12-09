"""Crea una copia mínima, verificable y autónoma del MVP para Docker."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from portable_paths import model_relative_path, resolve_model_path

DEMO = Path('data/processed/scania_demo_v1')
EVAL = Path('results/machine_learning_mvp_test/evaluation.json')
FILES = [
    'app/streamlit_app.py', '.streamlit/config.toml',
    'src/feature_engineering.py', 'src/inference.py', 'src/inspection_store.py',
    'src/planning.py', 'src/portable_paths.py', 'tests/test_portable_paths.py',
    'tests/test_inspection_store.py', 'tests/test_planning.py',
    'tests/test_inspection_notes.py',
    'docs/Manual_de_usuario_ComponentX_v1.0.1.pdf',
    'requirements-runtime.txt', 'requirements-mlflow.txt',
    'deploy/Dockerfile', 'deploy/Dockerfile.mlflow', 'deploy/compose.yaml',
    'deploy/.dockerignore', 'deploy/README_DOCKER.md',
    str(DEMO/'manifest.json'), str(DEMO/'history.parquet'),
    str(DEMO/'snapshot_reference.parquet'), str(DEMO/'vehicles.csv'), str(EVAL),
    'results/planning_mvp/coverage.csv', 'results/planning_mvp/strategy_metrics.csv',
    'results/planning_mvp/strategy_summary.csv', 'results/planning_mvp/manifest.json',
    'docs/06_comparacion_planificacion.md',
]

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def prepare(root, output):
    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f'Ya existe {output}. Usa --output con otra carpeta; no se sobrescribe.')
    if output.is_relative_to(root):
        raise ValueError('El destino debe estar fuera del repositorio para evitar subir datos por error.')
    demo = json.loads((root/DEMO/'manifest.json').read_text(encoding='utf-8'))
    report = json.loads((root/EVAL).read_text(encoding='utf-8'))
    model = model_relative_path(demo['artifact'])
    resolve_model_path(root, demo['artifact'])
    if not report['test_evaluated'] or report['artifact_sha256'] != demo['artifact_sha256'] or model_relative_path(report['artifact']) != model or report['threshold'] != demo['threshold']:
        raise ValueError('Modelo de demo y evaluación no coinciden')
    checks = {model:demo['artifact_sha256'], DEMO/'history.parquet':demo['history_sha256'],
              DEMO/'snapshot_reference.parquet':demo['snapshot_reference_sha256'], EVAL:demo['evaluation_sha256']}
    for path, digest in checks.items():
        if sha(root/path) != digest:
            raise ValueError(f'Huella incorrecta: {path}')
    files = [Path(p) for p in FILES] + [model]
    for path in files:
        if not (root/path).is_file():
            raise FileNotFoundError(root/path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='componentx_pack_', dir=output.parent) as tmp:
        stage = Path(tmp)/'bundle'
        stage.mkdir()
        for path in files:
            target = stage/(path.name if path.parts[0]=='deploy' else path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/path, target)
            if sha(root/path) != sha(target):
                raise ValueError(f'Copia incorrecta: {path}')
        manifest = {p.relative_to(stage).as_posix():sha(p) for p in sorted(stage.rglob('*')) if p.is_file()}
        (stage/'bundle_sha256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        stage.rename(output)
    return len(manifest),sum(p.stat().st_size for p in output.rglob('*') if p.is_file())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT.parent/'ComponentX_Demo_Docker')
    args=p.parse_args()
    n,size=prepare(ROOT,args.output)
    print('Integridad y copia verificadas.')
    print(f'Paquete: {args.output.resolve()} | {n} archivos | {size/1024**2:.2f} MiB')
    print('No incluye datos de entrenamiento, órdenes previas ni otros modelos.')
    print('No se han modificado los archivos originales.')

if __name__=='__main__':
    main()
