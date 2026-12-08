"""Genera carpeta y ZIP autónomos de la demo, con inicializador de MLflow."""
from pathlib import Path
import argparse
import json
import shutil
import tempfile
import zipfile

from preparar_demo_docker import ROOT, prepare, sha, DEMO
from registrar_experimentos_mlflow import preflight, GOLD

SEED_SERVICE = '''  mlflow-init:
    profiles: ["mlops-init"]
    build:
      context: .
      dockerfile: Dockerfile.seed
    network_mode: "service:mlflow"
    depends_on:
      - mlflow
    volumes:
      - ./mlflow_seed:/seed:ro
'''


def copy(root, stage, relative):
    source = root / relative
    destination = stage / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if sha(source) != sha(destination):
        raise ValueError(f'Copia incorrecta: {relative}')


def build(output):
    output = output.resolve()
    archive = output.with_suffix('.zip')
    if output.exists() or archive.exists():
        raise FileExistsError('La carpeta o ZIP de destino ya existe. Elige otro --output.')
    if output.is_relative_to(ROOT):
        raise ValueError('Destino fuera del repositorio para proteger artefactos.')
    plans = preflight()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='componentx_release_', dir=output.parent) as tmp:
        stage = Path(tmp) / 'bundle'
        prepare(ROOT, stage)
        seed = stage / 'mlflow_seed'
        paths = {p.relative_to(ROOT) for plan in plans for p in [plan['artifact'], *plan['files']]}
        paths.add((GOLD/'partitions.csv').relative_to(ROOT))
        paths.update(map(Path, [str(DEMO/'manifest.json'), str(DEMO/'history.parquet'),
            str(DEMO/'snapshot_reference.parquet'), 'src/feature_engineering.py',
            'src/inference.py', 'src/portable_paths.py', 'src/component_x_mlflow_loader.py',
            'scripts/registrar_modelo_mvp.py', 'scripts/verificar_modelo_registry.py',
            'requirements-runtime.txt', 'requirements-mlflow.txt']))
        for path in sorted(paths):
            copy(ROOT, seed, path)
        for source, target in [
            ('deploy/seed_registrar_experimentos_mlflow.py', 'scripts/registrar_experimentos_mlflow.py'),
            ('deploy/inicializar_mlflow.py', 'scripts/inicializar_mlflow.py')]:
            shutil.copy2(ROOT/source, seed/target)
        for source, target in [('Dockerfile.seed', 'Dockerfile.seed'),
                               ('README_ENTREGA.md','README_DOCKER.md'),
                               ('DATA_LICENSE.md','DATA_LICENSE.md')]:
            shutil.copy2(ROOT/'deploy'/source, stage/target)
        compose = stage/'compose.yaml'
        config = compose.read_text(encoding='utf-8')
        if 'name: component-x-demo\n' not in config or config.count('\nvolumes:\n') != 1:
            raise ValueError('Compose base distinto del esperado')
        config = config.replace('name: component-x-demo\n','name: component-x-delivery\n',1)
        config = config.replace('\nvolumes:\n', '\n'+SEED_SERVICE+'volumes:\n',1)
        compose.write_text(config, encoding='utf-8')
        ignore = stage/'.dockerignore'
        with ignore.open('a', encoding='utf-8') as f:
            f.write('\nmlflow_seed/\n')
        manifest_path = stage/'bundle_sha256.json'
        inventory = {p.relative_to(stage).as_posix(): sha(p) for p in sorted(stage.rglob('*'))
                     if p.is_file() and p != manifest_path}
        manifest_path.write_text(json.dumps(inventory, indent=2), encoding='utf-8')
        zip_tmp = Path(tmp)/'bundle.zip'
        with zipfile.ZipFile(zip_tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
            for p in sorted(stage.rglob('*')):
                if p.is_file():
                    z.write(p, (Path(output.name)/p.relative_to(stage)).as_posix())
        with zipfile.ZipFile(zip_tmp) as z:
            if z.testzip() is not None:
                raise ValueError('ZIP incorrecto')
        stage.rename(output)
        zip_tmp.rename(archive)
    print(f'Carpeta: {output}')
    print(f'ZIP: {archive} ({archive.stat().st_size/1024**2:.2f} MiB)')
    print(f'Archivos verificados: {len(inventory)} (+ inventario)')
    print('No incluye bases de datos ni datos completos de entrenamiento.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT.parent/'ComponentX_Entrega')
    build(parser.parse_args().output)


if __name__ == '__main__':
    main()
