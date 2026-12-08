"""Priorización determinista; no usa etiquetas ni modifica puntuaciones."""
def propose_plan(fleet, capacity):
    if capacity < 1:
        raise ValueError('La capacidad debe ser positiva.')
    pending = fleet.inspection_status.eq('Pendiente')
    busy = fleet.inspection_status.isin(['Programada','En curso'])
    closed = fleet['closed_same_reading'].fillna(False) if 'closed_same_reading' in fleet else fleet.inspection_status.isin(['Realizada','Cancelada'])
    eligible = fleet.loc[(pending | (fleet.alert & ~closed)) & ~busy].copy()
    # La puntuación activa ordena; el identificador resuelve empates.
    return eligible.sort_values(['score','vehicle_id'], ascending=[False,True]).head(capacity)
