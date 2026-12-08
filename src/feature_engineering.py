"""Variables causales de Component X, compartidas por entrenamiento e inferencia."""
import numpy as np
import pandas as pd

FEATURE_VERSION = "causal_v1"
WINDOW = 3


def build_features(readings, operational_cols, categorical_cols):
    """Una fila por lectura. No consulta etiquetas ni datos posteriores al instante.

    La entrada debe contener el historial disponible de los vehículos incluidos.
    Las tasas se calculan en float64 antes de convertir las variables del modelo
    a float32. Una tasa ausente no equivale a una tasa cero.
    """
    keys = ["vehicle_id", "time_step"]
    cols = keys + list(operational_cols) + list(categorical_cols)
    if len(set(cols)) != len(cols):
        raise ValueError("Columnas de entrada repetidas")
    missing = set(cols) - set(readings.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {sorted(missing)}")
    df = readings.loc[:, cols].copy().sort_values(keys).reset_index(drop=True)
    if df["vehicle_id"].isna().any() or df.duplicated(keys).any():
        raise ValueError("Identificadores ausentes o claves repetidas")
    df["time_step"] = pd.to_numeric(df["time_step"], errors="raise").astype("float64")
    if not np.isfinite(df["time_step"]).all() or df["time_step"].lt(0).any():
        raise ValueError("Tiempo de lectura inválido")
    ids = df["vehicle_id"]
    values = df[list(operational_cols)].astype("float64").replace([np.inf, -np.inf], np.nan)
    gap = df.groupby("vehicle_id", sort=False)["time_step"].diff()
    if gap.dropna().le(0).any():
        raise ValueError("El historial no es estrictamente creciente")
    count = df.groupby("vehicle_id", sort=False).cumcount()
    # Diferencia con la lectura inmediatamente anterior del mismo vehículo.
    rates = values.groupby(ids, sort=False).diff().div(gap, axis=0)
    rates = rates.replace([np.inf, -np.inf], np.nan)
    # Media de hasta tres tasas recientes (incluida la actual). No usa el futuro.
    smooth = (rates.groupby(ids, sort=False).rolling(WINDOW, min_periods=1)
              .mean().reset_index(level=0, drop=True).reindex(df.index))
    # Si la tasa actual es desconocida, tampoco informamos una media actual.
    smooth = smooth.where(rates.notna())
    rates.columns = [f"rate__{c}" for c in operational_cols]
    smooth.columns = [f"rate_mean3__{c}" for c in operational_cols]
    history = pd.DataFrame({"history_count": count, "previous_gap": gap})
    # float32 reduce memoria; diferencias y medias ya se calcularon en float64.
    numeric = pd.concat([values, rates, smooth, history], axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        compact = numeric.astype("float32")
    if np.isinf(compact.to_numpy()).any():
        raise ValueError("Desbordamiento al convertir a float32; revisar escala")
    return pd.concat([df[keys + list(categorical_cols)], compact], axis=1)
