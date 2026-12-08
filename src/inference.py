"""Inferencia de Component X a partir de lecturas históricas, sin etiquetas."""
import numpy as np
import pandas as pd
from feature_engineering import build_features, FEATURE_VERSION


def score_features(features, bundle, chunk_size=20000):
    meta = bundle['metadata']
    columns = meta['feature_columns']
    cats = meta['categorical_columns']
    numeric = [c for c in columns if c not in cats]
    if meta['feature_version'] != FEATURE_VERSION:
        raise ValueError('Versión de variables incompatible')
    X = pd.DataFrame(features[numeric].to_numpy(dtype=np.float32, na_value=np.nan, copy=True), columns=numeric)
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    for c in cats:
        v = features[c].astype(object)
        X[c] = v.where(v.notna(), np.nan)
    model = bundle['pipeline']
    positive = list(model.classes_).index(1)
    if X.empty:
        return np.empty(0, dtype=float)
    scores = np.concatenate([model.predict_proba(X.iloc[i:i+chunk_size])[:,positive]
                             for i in range(0,len(X),chunk_size)])
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError('Puntuaciones inválidas')
    return scores


def score_history(readings, bundle, operational_columns, categorical_columns):
    features = build_features(readings, operational_columns, categorical_columns)
    result = features[['vehicle_id','time_step','history_count','previous_gap']].copy()
    result['score'] = score_features(features, bundle)
    result['missing_operational_fraction'] = features[operational_columns].isna().mean(axis=1)
    result['missing_predictor_fraction'] = features[bundle['metadata']['feature_columns']].isna().mean(axis=1)
    return result


def make_snapshot(scored, threshold, cutoff):
    if not 0 <= threshold <= 1:
        raise ValueError('Umbral inválido')
    s = scored.sort_values(['vehicle_id','time_step']).copy()
    if s.empty or s.duplicated(['vehicle_id','time_step']).any():
        raise ValueError('Historial vacío o claves duplicadas')
    if not np.isfinite(s['score']).all() or not s['score'].between(0,1).all():
        raise ValueError('Puntuaciones inválidas')
    if s['time_step'].gt(cutoff).any():
        raise ValueError('Lecturas posteriores al corte')
    s['alert'] = s['score'].ge(threshold)
    s['previous_score'] = s.groupby('vehicle_id')['score'].shift()
    # Cada lectura bajo umbral interrumpe la racha de alerta.
    block = (~s['alert']).groupby(s['vehicle_id']).cumsum()
    s['consecutive_alerts'] = s['alert'].astype(int).groupby([s['vehicle_id'],block]).cumsum()
    s['alert_type'] = np.select([
        s['alert'] & s['previous_score'].isna(),
        s['alert'] & s['previous_score'].lt(threshold),
        s['alert'] & s['previous_score'].ge(threshold)
    ], ['Sin lectura previa','Nueva','Persistente'], default='Sin alerta')
    snapshot = s.groupby('vehicle_id',sort=False).tail(1).copy()
    snapshot['age_at_cutoff'] = cutoff - snapshot['time_step']
    return snapshot.sort_values(['score','vehicle_id'],ascending=[False,True]).reset_index(drop=True)
