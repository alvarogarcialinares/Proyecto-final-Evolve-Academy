"""Verifica el paquete descargado con el Python original, sin instalar MLflow en él."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--artifact-name', required=True)
    args = p.parse_args()
    for line in (ROOT / 'requirements-runtime.txt').read_text(encoding='utf-8').splitlines():
        if '==' in line and not line.startswith('#'):
            name, expected = line.split('==', 1)
            if version(name) != expected:
                raise RuntimeError(f'{name}: se requiere {expected}, instalado {version(name)}')
    import pandas as pd
    import numpy as np
    demo = ROOT / 'data/processed/scania_demo_v1'
    manifest = json.loads((demo / 'manifest.json').read_text(encoding='utf-8'))
    package = args.package.resolve()
    artifact = package / 'data' / args.artifact_name
    if sha(artifact) != manifest['artifact_sha256']:
        raise ValueError('Huella del modelo descargado incorrecta')
    for name in ['component_x_mlflow_loader.py', 'inference.py', 'feature_engineering.py']:
        if sha(package / 'code' / name) != sha(ROOT / 'src' / name):
            raise ValueError(f'Codigo descargado distinto: {name}')
    if sha(demo / 'history.parquet') != manifest['history_sha256'] or sha(demo / 'snapshot_reference.parquet') != manifest['snapshot_reference_sha256']:
        raise ValueError('Demo modificada')
    sys.path.insert(0, str(package / 'code'))
    from component_x_mlflow_loader import _load_pyfunc
    from inference import make_snapshot
    model = _load_pyfunc(str(artifact))
    meta = model.bundle['metadata']
    if meta['model_name'] != manifest['model'] or model.threshold != manifest['threshold'] or meta['feature_version'] != manifest['feature_version']:
        raise ValueError('Metadatos del paquete incompatibles')
    history = pd.read_parquet(demo / 'history.parquet')
    ref = pd.read_parquet(demo / 'snapshot_reference.parquet')
    scored = model.predict(history)
    if len(scored) != manifest['history_rows']:
        raise ValueError('Numero de lecturas incorrecto')
    got = make_snapshot(scored, model.threshold, manifest['cutoff'])
    keys = ['vehicle_id', 'time_step']
    a = got.sort_values(keys).reset_index(drop=True)
    b = ref.sort_values(keys).reset_index(drop=True)
    if len(a) != manifest['vehicles']:
        raise ValueError('Numero de vehiculos incorrecto')
    pd.testing.assert_frame_equal(a[keys], b[keys], check_dtype=False)
    for col in ['score', 'previous_score']:
        np.testing.assert_allclose(a[col], b[col], rtol=1e-6, atol=1e-8, equal_nan=True)
    for col in ['alert', 'alert_type', 'consecutive_alerts']:
        np.testing.assert_array_equal(a[col], b[col])
    print(f'Equivalencia verificada: {len(a)} vehiculos, {int(a.alert.sum())} alertas, {len(scored)} lecturas.')
    print('El adaptador del paquete descargado funciona en el entorno original.')

if __name__ == '__main__':
    main()
