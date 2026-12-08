"""Adaptador PyFunc. Entrada: historial completo disponible por vehículo.
Salida: una fila por lectura, ordenada por vehículo e instante, con score no calibrado.
No se deben dividir los historiales de un mismo vehículo entre llamadas.
"""
import re
import joblib
from inference import score_history


class ComponentXModel:
    def __init__(self, bundle):
        self.bundle = bundle
        meta = bundle['metadata']
        self.ops = [c for c in meta['feature_columns'] if re.fullmatch(r'\d+_\d+', c)]
        self.cats = meta['categorical_columns']
        self.threshold = float(meta['threshold'])
        if not self.ops or not 0 <= self.threshold <= 1:
            raise ValueError('Metadatos incompatibles')

    def predict(self, model_input, params=None):
        result = score_history(model_input, self.bundle, self.ops, self.cats)
        result['alert'] = result['score'].ge(self.threshold)
        return result


def _load_pyfunc(data_path):
    # Solo cargar artefactos propios y verificados; joblib puede ejecutar código.
    return ComponentXModel(joblib.load(data_path))
