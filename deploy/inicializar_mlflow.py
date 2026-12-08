"""Inicialización reproducible del tracking; no entrena modelos."""
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URI = 'http://127.0.0.1:5000'
for attempt in range(90):
    try:
        with urllib.request.urlopen(URI + '/health', timeout=2) as response:
            if response.status == 200:
                break
    except OSError:
        pass
    time.sleep(2)
else:
    raise SystemExit('MLflow no responde. Consultar docker compose logs mlflow.')
for script, extra in [('registrar_experimentos_mlflow.py', []),
                      ('registrar_modelo_mvp.py', ['--runtime-python', '/usr/local/bin/python'])]:
    subprocess.run([sys.executable, str(ROOT/'scripts'/script), '--tracking-uri', URI, *extra], check=True, cwd=ROOT)
print('Inicialización MLflow completada; no se ha entrenado ningún modelo.')
