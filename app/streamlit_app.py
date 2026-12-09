"""Component X — versión 3 operativa, inferencia real sobre historial."""
from pathlib import Path
import hashlib
import json
import sys
import os
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from inference import score_history, make_snapshot
from portable_paths import resolve_model_path
from feature_engineering import FEATURE_VERSION
from inspection_store import list_orders, create_order, update_order, OPEN, RESULTS, TRANSITIONS, schedule_batch
from planning import propose_plan

DEMO = ROOT / 'data/processed/scania_demo_v1'
EVAL = ROOT / 'results/machine_learning_mvp_test/evaluation.json'
DB = Path(os.environ.get('COMPONENT_X_DB', str(ROOT/'data/local/inspections.sqlite3')))
st.set_page_config(page_title='Component X | Fleet Maintenance Intelligence', layout='wide', page_icon='🚛')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Huella incorrecta: {path.name}')


@st.cache_data(show_spinner='Calculando las puntuaciones con el modelo activo…')
def load_fleet(manifest_text, signatures):
    # signatures invalida la caché si cambia un artefacto local.
    m = json.loads(manifest_text)
    model_path = resolve_model_path(ROOT, m['artifact'])
    verify(model_path, m['artifact_sha256'])
    verify(DEMO/'history.parquet', m['history_sha256'])
    verify(DEMO/'snapshot_reference.parquet', m['snapshot_reference_sha256'])
    verify(EVAL, m['evaluation_sha256'])
    bundle = joblib.load(model_path)  # Solo artefacto local propio y verificado.
    meta = bundle['metadata']
    if meta['threshold'] != m['threshold'] or meta['model_name'] != m['model'] or meta['feature_version'] != FEATURE_VERSION or m['feature_version'] != FEATURE_VERSION:
        raise ValueError('Modelo, umbral o versión de variables incompatibles.')
    history = pd.read_parquet(DEMO/'history.parquet')
    required = ['vehicle_id', 'time_step'] + m['operational_columns'] + m['categorical_columns']
    if set(history.columns) != set(required):
        raise ValueError('El esquema del historial no coincide con el manifiesto.')
    if len(history) != m['history_rows'] or history.vehicle_id.nunique() != m['vehicles']:
        raise ValueError('Cobertura distinta al manifiesto.')
    if history.time_step.gt(m['cutoff']).any():
        raise ValueError('Lecturas posteriores al corte.')
    keys = ['vehicle_id','time_step']
    if history[keys].isna().any().any() or history.duplicated(keys).any():
        raise ValueError('Identificadores/tiempos ausentes o claves duplicadas.')
    if not all(pd.api.types.is_numeric_dtype(history[c]) for c in keys + m['operational_columns']):
        raise ValueError('Tipos numéricos incompatibles en el historial.')
    if not np.isfinite(history['time_step'].to_numpy(dtype=float)).all() or history.time_step.lt(0).any():
        raise ValueError('Tiempos inválidos.')
    scored = score_history(history, bundle, m['operational_columns'], m['categorical_columns'])
    snapshot = make_snapshot(scored, m['threshold'], m['cutoff'])
    ref = pd.read_parquet(DEMO/'snapshot_reference.parquet').sort_values('vehicle_id').reset_index(drop=True)
    actual = snapshot.sort_values('vehicle_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[['vehicle_id','time_step','alert_type','consecutive_alerts']], ref[['vehicle_id','time_step','alert_type','consecutive_alerts']], check_dtype=False)
    np.testing.assert_allclose(actual.score, ref.score, rtol=1e-6, atol=1e-8)
    quality = {
        'rows':len(history), 'vehicles':history.vehicle_id.nunique(),
        'missing_operational':int(history[m['operational_columns']].isna().sum().sum()),
        'operational_cells':len(history)*len(m['operational_columns']),
        'missing_categorical':int(history[m['categorical_columns']].isna().sum().sum()),
        'first_reading_only':int(snapshot.previous_score.isna().sum()),
        'missing_by_variable':history[m['operational_columns']+m['categorical_columns']].isna().sum().sort_values(ascending=False).to_dict(),
        'scored_rows':len(scored), 'feature_count':len(meta['feature_columns']),
    }
    return snapshot, m, quality


RESULT_COLORS = {
    'Sin anomalías detectadas': '#6FCDA3',
    'Requiere seguimiento': '#F4B65D',
    'Requiere intervención': '#F49A98',
    'Resultado no concluyente': '#A6B8CF',
}


def inspection_result(order):
    """Resultado de la misma orden que se muestra como estado de inspección."""
    if order is None:
        return 'Sin inspección'
    if order['status'] in OPEN:
        return 'Resultado pendiente'
    if order['status'] == 'Cancelada':
        return 'Sin resultado (cancelada)'
    return order.get('result') or 'Sin resultado registrado'


def result_style(value):
    color = RESULT_COLORS.get(value, '#A6B8CF')
    return f'color: {color}; font-weight: 600' if value in RESULT_COLORS else f'color: {color}'


def result_detail(value):
    color = RESULT_COLORS.get(value, '#A6B8CF')
    st.markdown(f'<div style="margin:6px 0 10px"><strong>Resultado de inspección:</strong> '
                f'<span style="color:{color};font-weight:650">{html.escape(str(value))}</span></div>',
                unsafe_allow_html=True)


ALERT_DISPLAY_COLORS = {'Persistente': '#F49A98', 'Nueva': '#F4B65D',
                'Sin alerta': '#6FCDA3', 'Sin lectura previa': '#D4C0F2'}
REVIEWED_SUFFIX = ' · ya inspeccionada'
ALERT_HELP = ('Alerta histórica del modelo, no diagnóstico ni estado del taller. '
              'El gris con «ya inspeccionada» indica que la orden mostrada terminó '
              'sin anomalías en esta misma lectura. La predicción sigue vigente '
              'para esa lectura; no implica ausencia de riesgo.')


def reviewed_without_anomalies(order, reading_time):
    """Solo atenúa una alerta por una inspección de la misma lectura."""
    return bool(order is not None and order['status'] == 'Realizada'
                and order.get('result') == 'Sin anomalías detectadas'
                and order.get('component') == 'Component X'
                and float(order['reading_time']) == float(reading_time))


def alert_label(kind, reviewed):
    if reviewed and kind in ('Persistente', 'Nueva', 'Sin lectura previa'):
        return kind + REVIEWED_SUFFIX
    return kind


def alert_color(label):
    return '#A6B8CF' if label.endswith(REVIEWED_SUFFIX) else ALERT_DISPLAY_COLORS.get(label, '#EDF3FA')


def compact_table_height(row_count, expanded=False):
    """Cinco filas visibles como máximo; no recorta los datos de la tabla.

    La altura automática permite que el fullscreen nativo use el espacio
    disponible, a diferencia de una altura fija en píxeles.
    """
    return 'auto' if expanded else 38 + 35 * max(1, min(5, row_count))


def table_view(frame, show_result=False, table_height=None, **selection_options):
    cols = {'vehicle_id':'Vehículo','score':'Puntuación','alert_type':'Alerta del modelo','time_step':'Última lectura','age_at_cutoff':'Antigüedad','consecutive_alerts':'Racha de alertas','inspection_status':'Inspección'}
    if show_result:
        cols['inspection_result'] = 'Resultado de inspección'
    view = frame[list(cols)].rename(columns=cols)
    if show_result:
        view['Alerta del modelo'] = [alert_label(kind, reviewed) for kind, reviewed in
                                    zip(frame['alert_type'], frame['reviewed_without_anomalies'])]
    styled=view.style.map(lambda x: f'color: {alert_color(x)}; font-weight: 600', subset=['Alerta del modelo'])
    if show_result:
        styled = styled.map(result_style, subset=['Resultado de inspección'])
    return st.dataframe(styled, hide_index=True, use_container_width=True, height=table_height if table_height is not None else min(340, 38 + 35*max(1,len(view))), row_height=35, column_config={
        'Vehículo': st.column_config.NumberColumn(format='%d'),
        'Alerta del modelo': st.column_config.TextColumn(help=ALERT_HELP),
        'Puntuación': st.column_config.ProgressColumn(min_value=0., max_value=1., format='%.4f', help='Puntuación no calibrada; no es una probabilidad.'),
        'Última lectura': st.column_config.NumberColumn(format='%.2f'),
        'Antigüedad': st.column_config.NumberColumn(format='%.2f', help='Unidades del dataset respecto al corte histórico.'),
        **({'Resultado de inspección': st.column_config.TextColumn(width='medium', help='Resultado de la orden mostrada: abierta si existe; en otro caso, la última registrada. No cambia la predicción.')} if show_result else {})}, **selection_options)


def detail(row):
    st.subheader(f"Vehículo {int(row.vehicle_id)}")
    a,b,c,d=st.columns(4)
    a.metric('Puntuación', f'{row.score:.4f}', border=True, help='Puntuación de riesgo del modelo. Un valor mayor indica mayor prioridad predictiva; no es una probabilidad calibrada de avería.')
    b.metric('Última lectura', f'{row.time_step:.2f}', border=True, help='Instante de la última observación disponible, en unidades temporales del dataset.')
    c.metric('Antigüedad', f'{row.age_at_cutoff:.2f}', border=True, help='Diferencia entre el corte histórico y la última lectura del vehículo (no son horas ni días).')
    d.metric('Racha de alertas', int(row.consecutive_alerts), border=True, help='Número de lecturas consecutivas con puntuación igual o superior al umbral, no una duración física.')
    prev = 'No disponible' if pd.isna(row.previous_score) else f'{row.previous_score:.4f}'
    label = alert_label(row.alert_type, row.reviewed_without_anomalies)
    st.markdown(f'<div><strong>Alerta del modelo:</strong> '
                f'<span style="color:{alert_color(label)};font-weight:650">{html.escape(label)}</span>'
                f' · <strong>Inspección:</strong> {html.escape(str(row.inspection_status))}'
                f' · <strong>Puntuación anterior:</strong> {html.escape(prev)}</div>', unsafe_allow_html=True)
    result_detail(row.inspection_result)
    st.caption('Instantes y antigüedad en unidades del dataset. Una alerta no confirma una avería. El resultado de la inspección no modifica la predicción.')

# Estilo local: no requiere recursos web ni fuentes externas.
st.markdown("""<style>
.block-container {padding-top:3.9rem; padding-bottom:1.5rem;}
.cx-kpi-help {min-height:15px;}
[data-testid="stCaptionContainer"] {color:#b6c7d9;}
[data-testid="stSidebar"] button[kind="primary"] {color:#111d2c;font-weight:650;}
[data-testid="stSidebar"] [data-testid="stButton"] button {justify-content:flex-start;text-align:left;}
[data-testid="stSidebar"] [data-testid="stButton"] button p {text-align:left;}
.cx-notes {background:#292e34;border:1px solid #62523b;border-left:4px solid #f4b65d;border-radius:8px;padding:12px 16px;margin:6px 0 16px;}
.cx-notes-title {color:#f4b65d;font-size:14px;font-weight:650;margin-bottom:6px;}
.cx-notes-body {color:#edf3fa;white-space:pre-wrap;overflow-wrap:anywhere;}
.cx-next {color:#83b5e8;font-size:14px;font-weight:600;margin:6px 0 4px;line-height:1.45;}
.cx-alert-legend {display:flex;flex-wrap:wrap;gap:6px 20px;margin:7px 0 3px;color:#d9e5f2;font-size:13px;}
.cx-alert-legend-item {display:inline-flex;align-items:center;gap:7px;}
.cx-alert-dot {display:inline-block;width:10px;height:10px;border-radius:3px;flex-shrink:0;}
[data-testid="stMain"] button[kind="primary"] {color:#111d2c;font-weight:650;}
.cx-chart {background:#1c2c40;border:1px solid #33475e;padding:16px;border-radius:10px;margin-bottom:8px;}
.cx-chart-title {font-weight:650;color:#edf3fa;margin-bottom:10px;}
.cx-bar-label {display:flex;justify-content:space-between;gap:12px;font-size:13px;color:#d9e5f2;margin:8px 0 4px;}
.cx-bar-track {height:13px;border-radius:5px;background:#33475e;overflow:hidden;}
.cx-bar-fill {height:100%;border-radius:5px;}
.cx-brand {display:flex;align-items:center;gap:12px;margin:12px 0 22px;}
.cx-mark {display:grid;place-items:center;width:42px;height:42px;border-radius:10px;background:#83b5e8;color:#111d2c;font-weight:900;font-size:30px;}
.cx-word {font-weight:750;letter-spacing:.07em;color:#edf3fa;font-size:17px;}
.cx-sub {color:#a6b8cf;font-size:10px;letter-spacing:.04em;}
.cx-kpi {background:#1c2c40;border:1px solid #33475e;border-radius:10px;padding:11px 15px;min-height:100px;box-sizing:border-box;}
.cx-kpi-label {color:#b6c7d9;font-size:13px;font-weight:600;}
.cx-kpi-value {font-size:28px;font-weight:700;line-height:1.4;}
.cx-kpi-help {color:#a6b8cf;font-size:11px;}
</style>""",unsafe_allow_html=True)

def kpi(container,label,value,color='#83B5E8',help_text=''):
    container.markdown(f'<div class="cx-kpi"><div class="cx-kpi-label">{html.escape(str(label))}</div><div class="cx-kpi-value" style="color:{color}">{html.escape(str(value))}</div><div class="cx-kpi-help">{html.escape(str(help_text))}</div></div>',unsafe_allow_html=True)

def compare_bars(container, title, values, maximum, fmt):
    rows=[]
    for label,value,color in values:
        width=max(0.,min(100.,100*float(value)/maximum)) if maximum else 0.
        rows.append(f'<div class="cx-bar-label"><span>{html.escape(label)}</span><strong>{html.escape(fmt(value))}</strong></div><div class="cx-bar-track"><div class="cx-bar-fill" style="width:{width:.4f}%;background:{color}"></div></div>')
    container.markdown('<div class="cx-chart"><div class="cx-chart-title">'+html.escape(title)+'</div>'+''.join(rows)+'</div>',unsafe_allow_html=True)


def notes_preview(value, limit=65):
    """Resumen de visualización; no modifica el texto almacenado ni exportado."""
    compact = ' '.join(str(value or '').split())
    if not compact:
        return '—'
    return compact if len(compact) <= limit else compact[:limit-1].rstrip() + '…'


def notes_detail(value, title):
    """HTML escapado: las notas del usuario se muestran como texto literal."""
    note = str(value or '')
    if not note.strip():
        st.caption(f'{title}: Sin observaciones')
        return
    st.markdown('<div class="cx-notes"><div class="cx-notes-title">'+html.escape(title)+'</div>'
                '<div class="cx-notes-body">'+html.escape(note)+'</div></div>', unsafe_allow_html=True)


def order_notes_summary(order):
    if order['status'] == 'Realizada' and order.get('review_notes') is not None:
        return order['review_notes']
    if order.get('initial_notes') is not None:
        return order['initial_notes']
    old = order.get('notes') or ''
    return 'Anterior: ' + old if old.strip() else ''


def initial_notes_detail(order):
    if order.get('initial_notes') is None:
        notes_detail(order.get('notes'), 'Observaciones anteriores (sin separar)')
    else:
        notes_detail(order['initial_notes'], 'Observaciones iniciales')


# Categorías estables, incluso cuando una de ellas no tiene casos en la demo.
ALERT_TYPES = ('Nueva', 'Persistente', 'Sin lectura previa')
ALERT_COLORS = ('#F4B65D', '#F49A98', '#D4C0F2')


def alert_counts(alerts):
    return {kind: int(alerts['alert_type'].eq(kind).sum()) for kind in ALERT_TYPES}


def alert_composition(alerts):
    counts = alert_counts(alerts)
    total = len(alerts)
    st.markdown(f'**Composición de las alertas:** {total} vehículos con alerta')
    if not total:
        st.caption('No hay vehículos con alerta en el corte histórico.')
    parts = [(kind, counts[kind], color, 100*counts[kind]/total if total else 0.0)
             for kind, color in zip(ALERT_TYPES, ALERT_COLORS)]
    if total:
        bar = ''.join(f'<div style="width:{pct:.8f}%;background:{color}"></div>'
                      for _, _, color, pct in parts)
        st.markdown('<div style="display:flex;height:8px;border-radius:4px;overflow:hidden;background:#33475e">'+bar+'</div>',unsafe_allow_html=True)
    legend = ''.join(f'<span class="cx-alert-legend-item"><span class="cx-alert-dot" style="background:{color}"></span>'
                     f'{html.escape(kind)}: {n} · '+f'{pct:.2f}'.replace('.', ',')+'%</span>'
                     for kind, n, color, pct in parts)
    st.markdown('<div class="cx-alert-legend">'+legend+'</div>',unsafe_allow_html=True)
    st.caption('Reparto de las alertas predictivas, no de las órdenes de inspección.')


def next_hint(message):
    st.markdown('<div class="cx-next">Siguiente paso: '+html.escape(message)+'</div>', unsafe_allow_html=True)


NAV_ICONS = {
    'Monitor de flota': ':material/dashboard:',
    'Centro de alertas': ':material/notifications:',
    'Planificación': ':material/calendar_month:',
    'Órdenes de inspección': ':material/assignment:',
    'Calidad de datos': ':material/fact_check:',
    'Información del sistema': ':material/info:',
}


FLEET_TABLE_KEY = 'cx_fleet_table'
FLEET_VEHICLE_KEY = 'cx_fleet_vehicle'
ALERT_TABLE_KEY = 'cx_alert_table'
ALERT_VEHICLE_KEY = 'alert_vehicle'
ORDER_TABLE_KEY = 'cx_order_table'
ORDER_ID_KEY = 'cx_order_id'


def select_row(ids, table_key, selector_key):
    """Callback: las posiciones pertenecen a la vista anterior al rerun."""
    rows = st.session_state.get(table_key, {}).get('selection', {}).get('rows', [])
    selected = rows[0] if rows else None
    st.session_state[selector_key] = (
        int(ids[selected]) if selected is not None and 0 <= selected < len(ids) else None
    )


def sync_selection(ids, table_key, selector_key, requested=None):
    """Sincroniza ficha y tabla antes de crear los widgets; no elige por defecto."""
    selected = requested if requested is not None else st.session_state.get(selector_key)
    if selected not in ids:
        selected = None
    st.session_state[selector_key] = selected
    rows = [] if selected is None else [ids.index(selected)]
    current = st.session_state.get(table_key, {}).get('selection', {}).get('rows', [])
    if list(current) != rows:
        # Mismo mecanismo de selección ya probado en el monitor (Streamlit >= 1.56).
        st.session_state[table_key] = {'selection': {'rows': rows}}
    return selected


def navigate(name, vehicle=None, order_id=None):
    st.session_state.cx_page=name
    if name == 'Centro de alertas':
        st.session_state[ALERT_VEHICLE_KEY] = None
        if vehicle is not None:
            st.session_state['cx_requested_alert']=int(vehicle)
            st.session_state['alert_types']=[]
        else:
            st.session_state.pop('cx_requested_alert',None)
    elif name == 'Monitor de flota':
        st.session_state[FLEET_VEHICLE_KEY] = None
        if vehicle is not None:
            st.session_state['cx_requested_vehicle']=int(vehicle)
        else:
            st.session_state.pop('cx_requested_vehicle', None)
    elif name == 'Órdenes de inspección':
        st.session_state[ORDER_ID_KEY] = None
        if order_id is not None:
            st.session_state['cx_requested_order']=int(order_id)
        else:
            st.session_state.pop('cx_requested_order',None)

st.session_state.setdefault('cx_page','Monitor de flota')
st.sidebar.markdown('<div class="cx-brand"><span class="cx-mark">X</span><div><div class="cx-word">COMPONENT X</div><div class="cx-sub">FLEET MAINTENANCE INTELLIGENCE</div></div></div>',unsafe_allow_html=True)
for section, pages in [('ÁREA OPERATIVA',['Monitor de flota','Centro de alertas','Planificación','Órdenes de inspección']),('ÁREA TÉCNICA',['Calidad de datos','Información del sistema'])]:
    st.sidebar.caption(section)
    for name in pages:
        st.sidebar.button(name,key='nav_'+name,type='primary' if st.session_state.cx_page==name else 'secondary',icon=NAV_ICONS[name],use_container_width=True,on_click=navigate,args=(name,))
    st.sidebar.divider()
page=st.session_state.cx_page
st.sidebar.caption('MVP v3 · Revisión UX · DEMO HISTÓRICA · NO CONECTADA')
if msg:=st.session_state.pop('notice',None): st.success(msg)
try:
    text=(DEMO/'manifest.json').read_text(encoding='utf-8')
    manifest=json.loads(text)
    paths=[resolve_model_path(ROOT, manifest['artifact']), DEMO/'history.parquet', DEMO/'snapshot_reference.parquet', EVAL]
    signatures=tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
    fleet,m,quality=load_fleet(text,signatures)
    orders=list_orders(DB)
except Exception as exc:
    st.error('No se puede iniciar la demo. Verifica los archivos y el entorno de Python.')
    st.exception(exc)
    st.stop()
open_orders={r['vehicle_id']:r for r in orders if r['status'] in OPEN}
latest={}
for order in orders: latest.setdefault(order['vehicle_id'],order)
displayed_orders=[open_orders.get(int(v)) or latest.get(int(v)) for v in fleet.vehicle_id]
fleet['inspection_status']=[o['status'] if o else 'Sin orden' for o in displayed_orders]
fleet['inspection_result']=[inspection_result(o) for o in displayed_orders]
fleet['reviewed_without_anomalies']=[reviewed_without_anomalies(o,t) for o,t in zip(displayed_orders,fleet.time_step)]
closed_keys={(int(o['vehicle_id']),float(o['reading_time'])) for o in orders if o['status'] in ('Realizada','Cancelada') and o['component']=='Component X'}
fleet['closed_same_reading']=[(int(v),float(t)) in closed_keys for v,t in zip(fleet.vehicle_id,fleet.time_step)]
alerts=fleet.loc[fleet.alert].copy()
with st.sidebar.expander('Contexto de la demostración'):
    st.caption(f"Corte histórico: {m['cutoff']:g}")
    st.caption(f"Horizonte: {m['prediction_horizon']} unidades del dataset")
    st.caption(f"Umbral: {m['threshold']:.6f}")
    st.caption('No conectado a una flota real. Las unidades no son horas ni días.')

if page=='Monitor de flota':
    st.title('Monitor de flota')
    a,b,c,d=st.columns(4)
    kpi(a,'Vehículos monitorizados',f'{len(fleet):,}'.replace(',','.'),help_text='Flota histórica')
    kpi(b,'Vehículos con alerta',len(alerts),'#F4B65D',f'{len(alerts)/len(fleet):.1%} de la flota')
    kpi(c,'Alertas persistentes',int(fleet.alert_type.eq('Persistente').sum()),'#F49A98','Lecturas consecutivas sobre umbral')
    kpi(d,'Órdenes abiertas',len(open_orders),help_text='Seguimiento del taller')
    st.caption('Alertas históricas sobre la última lectura disponible. En gris: ya inspeccionada sin anomalías en esa lectura; la predicción no cambia.')
    alert_composition(alerts)
    st.subheader('Estado de los vehículos')
    a,b,c=st.columns([1,2,2])
    requested_vehicle=st.session_state.pop('cx_requested_vehicle',None)
    if requested_vehicle is not None and fleet.vehicle_id.eq(requested_vehicle).any():
        st.session_state['cx_fleet_query']=str(requested_vehicle)
        st.session_state['cx_fleet_states']=[]
    query=a.text_input('Buscar vehículo',placeholder='Ej. 24247',key='cx_fleet_query')
    states=b.multiselect('Alerta del modelo',sorted(fleet.alert_type.unique()),placeholder='Todos los estados',key='cx_fleet_states',help=ALERT_HELP)
    sorting=c.selectbox('Ordenar por',['Mayor puntuación','Menor puntuación','Mayor antigüedad','Menor antigüedad','Identificador del vehículo'])
    view=fleet.copy()
    if query.strip(): view=view[view.vehicle_id.astype(str).str.contains(query.strip(),regex=False)]
    if states: view=view[view.alert_type.isin(states)]
    key,asc={'Mayor puntuación':('score',False),'Menor puntuación':('score',True),'Mayor antigüedad':('age_at_cutoff',False),'Menor antigüedad':('age_at_cutoff',True),'Identificador del vehículo':('vehicle_id',True)}[sorting]
    view=view.sort_values([key,'vehicle_id'] if key!='vehicle_id' else [key],ascending=[asc,True] if key!='vehicle_id' else asc)
    vehicle_ids = tuple(int(vid) for vid in view.vehicle_id)
    sync_selection(vehicle_ids, FLEET_TABLE_KEY, FLEET_VEHICLE_KEY, requested_vehicle)
    a,b=st.columns([3,1])
    a.caption(f'{len(view)} de {len(fleet)} vehículos · Selecciona una fila o utiliza el selector inferior.')
    expanded=b.toggle('Vista ampliada', key='cx_fleet_expanded', help='Activa esta vista y pulsa el icono de pantalla completa de la tabla para aprovechar la altura de la pantalla.')
    table_view(view, show_result=True, table_height=compact_table_height(len(view), expanded), key=FLEET_TABLE_KEY, selection_mode='single-row',
               on_select=lambda ids=vehicle_ids: select_row(ids, FLEET_TABLE_KEY, FLEET_VEHICLE_KEY))
    v = st.selectbox('Consultar ficha del vehículo', vehicle_ids, index=None,
                     key=FLEET_VEHICLE_KEY, placeholder='Selecciona o escribe el identificador de un vehículo',
                     disabled=not vehicle_ids)
    if not vehicle_ids:
        st.info('No hay vehículos que coincidan con los filtros.')
    elif v is None:
        st.caption('Selecciona un vehículo para consultar su ficha.')
    else:
        row = view.loc[view.vehicle_id.eq(v)].iloc[0]
        detail(row)
        if bool(row.alert):
            if row.reviewed_without_anomalies:
                next_hint('consulta la alerta histórica y el resultado registrado; una nueva inspección requiere justificación.')
            else:
                next_hint('consulta la alerta del vehículo y valora la necesidad de una inspección.')
            st.button('Gestionar alertas',type='primary',icon=NAV_ICONS['Centro de alertas'],on_click=navigate,args=('Centro de alertas',int(v)))

elif page=='Centro de alertas':
    st.title('Centro de alertas')
    a,b,c=st.columns(3)
    kpi(a,'Alertas nuevas',int(alerts.alert_type.eq('Nueva').sum()),'#F4B65D','Cruce del umbral')
    kpi(b,'Alertas persistentes',int(alerts.alert_type.eq('Persistente').sum()),'#F49A98','Continúan sobre umbral')
    kpi(c,'Sin lectura previa',int(alerts.alert_type.eq('Sin lectura previa').sum()),help_text='Evolución no determinable')
    st.caption('Las alertas no generan órdenes automáticamente. En gris: ya inspeccionada sin anomalías en esa lectura; la predicción no cambia.')
    counts=alert_counts(alerts)
    types=st.multiselect('Tipo de alerta',list(ALERT_TYPES),format_func=lambda kind: f'{kind} ({counts[kind]})',placeholder='Todos los tipos',key='alert_types')
    view=alerts[alerts.alert_type.isin(types)] if types else alerts
    choices=tuple(int(vid) for vid in view.vehicle_id)
    requested_alert=st.session_state.pop('cx_requested_alert',None)
    sync_selection(choices, ALERT_TABLE_KEY, ALERT_VEHICLE_KEY, requested_alert)
    a,b=st.columns([3,1])
    a.caption(f'{len(view)} de {len(alerts)} alertas · Selecciona una fila o utiliza el selector inferior.')
    expanded=b.toggle('Vista ampliada', key='cx_alert_expanded', help='Activa esta vista y pulsa el icono de pantalla completa de la tabla para aprovechar la altura de la pantalla.')
    table_view(view, show_result=True, table_height=compact_table_height(len(view), expanded), key=ALERT_TABLE_KEY, selection_mode='single-row',
               on_select=lambda ids=choices: select_row(ids, ALERT_TABLE_KEY, ALERT_VEHICLE_KEY))
    v=st.selectbox('Seleccionar vehículo',choices,index=None,key=ALERT_VEHICLE_KEY,
                   placeholder='Selecciona o escribe el identificador de un vehículo',disabled=not choices)
    if view.empty:
        st.info('No hay alertas con estos filtros.')
    elif v is None:
        st.caption('Selecciona un vehículo para gestionar su alerta.')
    else:
        row=view.loc[view.vehicle_id.eq(v)].iloc[0]
        detail(row)
        if int(v) in open_orders:
            existing=open_orders[int(v)]
            st.info(f"Ya existe la orden abierta #{existing['id']} · {existing['status']}.")
            if existing['status']=='Pendiente':
                next_hint('la orden está pendiente. Organiza el trabajo según la capacidad del taller.')
                st.button('Ir a planificación',type='primary',icon=NAV_ICONS['Planificación'],on_click=navigate,args=('Planificación',))
            else:
                next_hint('consulta la orden existente y continúa su seguimiento.')
                st.button('Consultar orden de inspección',type='primary',icon=NAV_ICONS['Órdenes de inspección'],on_click=navigate,args=('Órdenes de inspección',None,existing['id']))
        else:
            repeat=bool(row.closed_same_reading)
            if repeat:
                st.warning('Ya existe una orden cerrada para esta lectura. El riesgo permanece; una nueva inspección requiere justificación.')
            next_hint('si procede una inspección, confirma y crea una orden pendiente.')
            with st.form(f'create_{v}'):
                notes=st.text_area('Motivo de la nueva inspección (obligatorio)' if repeat else 'Observaciones iniciales (opcional)')
                confirm=st.checkbox('Confirmo la creación manual de la orden de inspección.')
                if st.form_submit_button('Crear orden pendiente',type='primary'):
                    if not confirm: st.warning('Marca la confirmación antes de crear la orden.')
                    else:
                        try:
                            oid=create_order(DB,row,m['model']+' · '+m['artifact_sha256'][:12],notes)
                            st.session_state.notice=f'Orden #{oid} creada correctamente.'
                            st.rerun()
                        except ValueError as exc: st.error(str(exc))

elif page=='Planificación':
    st.title('Planificación de inspecciones')
    st.caption('Propuesta de trabajo por puntuación descendente. No hay asignaciones automáticas ni calendario.')
    eligible=propose_plan(fleet,len(fleet))
    a,b,c=st.columns(3)
    kpi(a,'Candidatos disponibles',len(eligible),'#F4B65D')
    kpi(b,'Órdenes pendientes',sum(r['status']=='Pendiente' for r in orders))
    kpi(c,'Programadas o en curso',sum(r['status'] in ('Programada','En curso') for r in orders))
    st.caption(f'{int((fleet.alert & fleet.closed_same_reading & ~fleet.inspection_status.isin(OPEN)).sum())} alertas con orden cerrada sobre la misma lectura excluidas de la propuesta automática.')
    last_batch=st.session_state.get('cx_last_batch',[])
    active_batch=[oid for oid in last_batch if any(o['id']==oid and o['status'] in OPEN for o in orders)]
    if active_batch:
        next_hint('consulta las órdenes del último lote programado. Puedes iniciar una inspección desde su ficha.')
        st.button('Consultar órdenes de inspección',type='primary',icon=NAV_ICONS['Órdenes de inspección'],on_click=navigate,args=('Órdenes de inspección',None,active_batch[0]))
    capacity=st.number_input('Capacidad de inspección del lote',min_value=1,max_value=max(1,len(fleet)),value=min(5,max(1,len(fleet))),step=1,help='Número máximo de vehículos que puede inspeccionar el taller en este lote.')
    plan=propose_plan(fleet,int(capacity))
    if plan.empty:
        st.info('No hay candidatos disponibles. Los ya programados o en curso se excluyen.')
    else:
        st.subheader(f'Propuesta: {len(plan)} vehículos')
        st.caption('Incluye alertas sin orden abierta ni orden cerrada sobre la misma lectura, y órdenes pendientes. La confirmación reutiliza las pendientes o crea nuevas programadas.')
        table_view(plan)
        st.download_button('Exportar propuesta CSV',plan[['vehicle_id','score','alert_type','time_step','age_at_cutoff','consecutive_alerts','inspection_status']].to_csv(index=False).encode('utf-8-sig'),'plan_propuesto.csv','text/csv')
        next_hint('revisa la propuesta y confirma el lote si se ajusta a los recursos disponibles.')
        with st.form('confirm_plan'):
            confirm=st.checkbox('Confirmo la programación de todos los vehículos de esta propuesta.')
            if st.form_submit_button('Programar lote',type='primary'):
                if not confirm: st.warning('Confirma la propuesta antes de programar.')
                else:
                    try:
                        ids=schedule_batch(DB,plan.to_dict('records'),m['model']+' · '+m['artifact_sha256'][:12])
                        st.session_state['cx_last_batch']=list(ids)
                        st.session_state.notice=f'{len(ids)} órdenes programadas correctamente.'
                        st.rerun()
                    except ValueError as exc: st.error(str(exc))

elif page=='Órdenes de inspección':
    st.title('Órdenes de inspección')
    st.caption('Registros propios del MVP. No son eventos de reparación del dataset.')
    cols=st.columns(5)
    for c,label,color in zip(cols,['Pendiente','Programada','En curso','Realizada','Cancelada'],['#F4B65D','#83B5E8','#83B5E8','#6FCDA3','#A6B8CF']):
        kpi(c,label,sum(r['status']==label for r in orders),color)
    if not orders:
        st.info('Todavía no hay órdenes. Crea una desde el Centro de alertas o confirma un lote en Planificación.')
        st.button('Ir al Centro de alertas',on_click=navigate,args=('Centro de alertas',),type='primary')
    else:
        frame=pd.DataFrame(orders)
        display_frame=frame.copy()
        display_frame['result']=[inspection_result(o) for o in orders]
        for col in ['created_at','updated_at']:
            display_frame[col]=pd.to_datetime(display_frame[col],utc=True).dt.strftime('%d/%m/%Y %H:%M:%S')
        display_frame['notes_preview']=[notes_preview(order_notes_summary(o)) for o in orders]
        order_table=display_frame[['id','vehicle_id','status','result','score','created_at','updated_at','notes_preview']].rename(columns={'id':'Orden','vehicle_id':'Vehículo','status':'Estado','result':'Resultado','score':'Puntuación inicial','created_at':'Creación UTC','updated_at':'Actualización UTC','notes_preview':'Observaciones'})
        order_style=order_table.style.map(lambda x: 'color: #A6B8CF' if x=='—' else 'color: #F4B65D; font-weight: 600', subset=['Observaciones'])
        order_style=order_style.map(result_style,subset=['Resultado'])
        order_ids=tuple(int(oid) for oid in frame.id)
        requested_order=st.session_state.pop('cx_requested_order',None)
        sync_selection(order_ids, ORDER_TABLE_KEY, ORDER_ID_KEY, requested_order)
        a,b=st.columns([3,1])
        a.caption(f'{len(order_ids)} órdenes · Selecciona una fila o utiliza el selector inferior.')
        expanded=b.toggle('Vista ampliada', key='cx_order_expanded', help='Activa esta vista y pulsa el icono de pantalla completa de la tabla para aprovechar la altura de la pantalla.')
        st.dataframe(order_style,hide_index=True,use_container_width=True,height=compact_table_height(len(order_ids),expanded),row_height=35,column_config={
            'Observaciones':st.column_config.TextColumn(width='medium',help='Conclusiones de la revisión si está realizada; observaciones iniciales si está abierta. Las notas antiguas se identifican como anteriores.'),
            'Resultado':st.column_config.TextColumn(width='medium')},
            key=ORDER_TABLE_KEY,selection_mode='single-row',
            on_select=lambda ids=order_ids: select_row(ids, ORDER_TABLE_KEY, ORDER_ID_KEY))
        st.download_button('Exportar órdenes CSV',frame.to_csv(index=False).encode('utf-8-sig'),'inspecciones.csv','text/csv')
        labels={int(o['id']):f"Orden #{o['id']} · Vehículo {o['vehicle_id']}" for o in orders}
        oid=st.selectbox('Consultar orden',order_ids,index=None,key=ORDER_ID_KEY,
                         format_func=lambda value: labels[value],placeholder='Selecciona o busca una orden o vehículo')
        if oid is None:
            st.caption('Selecciona una orden para consultar sus detalles.')
        else:
            order=next(r for r in orders if r['id']==oid)
            st.subheader(f"Orden #{oid} · Vehículo {order['vehicle_id']}")
            st.write('**Estado de inspección:**',order['status'])
            result_detail(inspection_result(order))
            if order['status']=='Realizada' and order.get('review_notes') is not None:
                notes_detail(order['review_notes'], 'Observaciones de la revisión')
                with st.expander('Observaciones iniciales y antecedentes'):
                    initial_notes_detail(order)
            else:
                initial_notes_detail(order)
                if order['status']=='Realizada':
                    st.caption('Orden anterior a la actualización: no se dispone de conclusiones separadas.')
            with st.expander('Información técnica de la orden'):
                st.write('Lectura de referencia:',order['reading_time'])
                st.write('Puntuación inicial:',f"{order['score']:.4f}")
                model, sep, digest = order['model_version'].partition(' · ')
                st.write('Modelo predictivo:',model)
                if sep:
                    st.write('Huella SHA-256 abreviada:',digest)
            options=TRANSITIONS[order['status']]
            if options:
                hints={
                    'Pendiente':'programa la orden o iníciala si el técnico ya está disponible.',
                    'Programada':'cuando comience el trabajo, selecciona En curso y guarda la modificación.',
                    'En curso':'cuando termine la inspección, selecciona Realizada, registra un resultado y guarda.'}
                next_hint(hints[order['status']])
                target=st.selectbox('Nuevo estado',options,key=f'status_{oid}_{order["status"]}')
                with st.form(f'update_{oid}_{target}'):
                    result=st.selectbox('Resultado de inspección',['Seleccionar resultado']+list(RESULTS)) if target=='Realizada' else None
                    notes=''
                    if target=='Realizada':
                        notes=st.text_area('Observaciones de la revisión (obligatorias)', value='',
                            placeholder='Describe qué has revisado, qué has encontrado y las actuaciones realizadas…',
                            key=f'review_notes_{oid}')
                        st.caption('Introduce las conclusiones de tu revisión. No se copian las observaciones iniciales.')
                    confirm=st.checkbox('Confirmo la modificación de esta orden.')
                    if st.form_submit_button('Finalizar inspección' if target=='Realizada' else 'Guardar modificación',type='primary'):
                        if not confirm: st.warning('Confirma la modificación.')
                        else:
                            try:
                                update_order(DB,oid,order['status'],target,result,notes)
                                st.session_state.notice=f'Orden #{oid} actualizada.'
                                st.rerun()
                            except ValueError as exc: st.error(str(exc))
            else:
                next_hint('la orden está cerrada. Vuelve al monitor para comprobar el estado de inspección del vehículo.')
                st.button('Volver al monitor de flota',type='primary',icon=NAV_ICONS['Monitor de flota'],on_click=navigate,args=('Monitor de flota',order['vehicle_id']))

elif page=='Calidad de datos':
    st.title('Calidad de datos')
    st.caption('Comprobaciones sobre la flota histórica cargada; no representan una monitorización de datos en tiempo real.')
    a,b,c=st.columns(3)
    kpi(a,'Lecturas verificadas',f"{quality['rows']:,}".replace(',','.'))
    kpi(b,'Vehículos evaluados',quality['vehicles'],'#6FCDA3')
    kpi(c,'Cobertura de inferencia',f"{quality['scored_rows']/quality['rows']:.1%}",'#6FCDA3')
    st.subheader('Controles de integridad')
    checks=[('Huellas de artefactos','Correcto','Modelo, historial, referencia y evaluación coinciden.'),('Esquema y tipos','Correcto','Columnas esperadas y variables operativas numéricas.'),('Claves vehículo / instante','Correcto','Sin claves repetidas o ausentes.'),('Rango temporal','Correcto','Tiempos válidos y no posteriores al corte.'),('Puntuaciones y referencia','Correcto','Inferencia finita, en rango y equivalente al snapshot de referencia.'),('Valores operativos ausentes','Aviso' if quality['missing_operational'] else 'Correcto',f"{quality['missing_operational']:,} de {quality['operational_cells']:,} celdas operativas ({quality['missing_operational']/quality['operational_cells']:.2%}); el modelo admite ausencias.".replace(',','.')),('Especificaciones ausentes','Aviso' if quality['missing_categorical'] else 'Correcto',str(quality['missing_categorical'])+' celdas categóricas ausentes.'),('Sin lectura anterior','Aviso' if quality['first_reading_only'] else 'Correcto',str(quality['first_reading_only'])+' vehículos sin puntuación previa.')]
    checks_frame=pd.DataFrame(checks,columns=['Control','Estado','Detalle'])
    st.dataframe(checks_frame.style.map(lambda x: 'color: #6FCDA3; font-weight: 600' if x=='Correcto' else 'color: #F4B65D; font-weight: 600',subset=['Estado']),hide_index=True,use_container_width=True)
    st.caption('Si falla un control bloqueante de integridad, el arranque se detiene y muestra el error. Las ausencias no equivalen a ausencia de riesgo.')
    st.subheader('Antigüedad de las últimas lecturas')
    a,b,c=st.columns(3)
    a.metric('Mediana',f"{fleet.age_at_cutoff.median():.2f}",border=True)
    b.metric('Máxima',f"{fleet.age_at_cutoff.max():.2f}",border=True)
    c.metric('Sin lectura anterior',quality['first_reading_only'],border=True)
    st.caption('Unidades temporales del dataset. No se dispone de una regla validada de caducidad.')
    with st.expander('Ausencias por variable'):
        missing=pd.Series(quality['missing_by_variable'],name='Valores ausentes').rename_axis('Variable').reset_index()
        st.dataframe(missing,hide_index=True,use_container_width=True)

elif page=='Información del sistema':
    st.title('Información del sistema')
    report=json.loads(EVAL.read_text(encoding='utf-8'))
    st.subheader('Modelo activo')
    a,b,c=st.columns(3)
    kpi(a,'Horizonte',m['prediction_horizon'],help_text='Unidades del dataset')
    kpi(b,'Umbral',f"{m['threshold']:.6f}")
    kpi(c,'Variables predictoras',quality['feature_count'])
    st.write('**Corte histórico:**',f"{m['cutoff']:g} unidades del dataset")
    st.write('**Modelo:**',m['model'])
    st.write('**Versión de variables:**',m['feature_version'])
    st.write('**Vehículos reservados para test:**',report['test_vehicles_reserved'])
    st.write('**Lecturas etiquetadas de test:**',report['test_rows'])
    st.subheader('Evaluación independiente')
    metrics=pd.DataFrame(report['test_metrics'])
    vehicles=pd.DataFrame(report['vehicle_metrics'])
    selected=metrics[(metrics.model==m['model']) & (metrics.policy=='precision_recall40')].iloc[0]
    baseline=metrics[(metrics.model=='Random_Forest_v2') & (metrics.policy=='precision_recall40')].iloc[0]
    vehicle_selected=vehicles[(vehicles.model==m['model']) & (vehicles.policy=='precision_recall40')].iloc[0]
    a,b,c,d=st.columns(4)
    percent=lambda x:f'{float(x):.2%}'.replace('.',',')
    reduction=1-selected.FP/baseline.FP if baseline.FP else 0
    kpi(a,'Precisión',percent(selected.precision),'#6FCDA3','Alertas correctas por lectura')
    kpi(b,'Recall',percent(selected.recall),'#83B5E8','Lecturas positivas detectadas')
    kpi(c,'Reducción de falsos positivos',percent(reduction),'#6FCDA3','Frente a RF v2, mismo criterio')
    kpi(d,'Detección por vehículo',percent(vehicle_selected.vehicle_detection_recall),'#83B5E8','Dentro del horizonte')
    st.caption('Umbrales fijados en validación. El recall real en test difiere entre modelos.')
    a,b=st.columns(2)
    compare_bars(a,'Precisión por lectura · escala 0–100 %', [('RF v2',baseline.precision,'#8394aa'),('LightGBM temporal',selected.precision,'#83b5e8')],1,percent)
    compare_bars(b,'Falsos positivos · número de lecturas', [('RF v2',baseline.FP,'#8394aa'),('LightGBM temporal',selected.FP,'#83b5e8')],max(baseline.FP,selected.FP),lambda x:f'{int(x):,}'.replace(',','.'))
    names={'model':'Modelo','policy':'Criterio','threshold':'Umbral','AP':'Precisión media (AP)','ROC_AUC':'ROC-AUC','precision':'Precisión','recall':'Sensibilidad','F2':'F2','alert_rate':'Tasa de alertas','TP':'VP','FP':'FP','FN':'FN','TN':'VN'}
    policy={'precision_recall40':'Precisión con recall ≥ 40 % en validación','original':'Umbral original'}
    models={'Random_Forest_v2':'Random Forest v2',m['model']:'LightGBM temporal regularizado'}
    with st.expander('Métricas completas por lectura',expanded=True):
        display_metrics=metrics.assign(model=metrics.model.replace(models),policy=metrics.policy.replace(policy)).rename(columns=names)
        st.dataframe(display_metrics,hide_index=True,use_container_width=True)
    st.subheader('Evaluación por vehículo')
    vnames={'model':'Modelo','policy':'Criterio','vehicles_evaluable':'Vehículos evaluables','vehicles_with_positive_reading':'Vehículos positivos','vehicles_detected_in_horizon':'Detectados en horizonte','vehicles_alerted':'Vehículos alertados','vehicle_detection_recall':'Tasa de detección'}
    st.dataframe(vehicles.assign(model=vehicles.model.replace(models),policy=vehicles.policy.replace(policy)).rename(columns=vnames),hide_index=True,use_container_width=True)
    st.warning('Modelo experimental para priorizar inspecciones con supervisión humana. La puntuación no es una probabilidad calibrada, no confirma una avería y no sustituye al diagnóstico. El recall mínimo fijado en validación no está garantizado en test ni en producción.')
    with st.expander('Trazabilidad y entorno'):
        st.json({k:m[k] for k in ['demo_version','source_partition','seed','cutoff','selection_rule','artifact','artifact_sha256','partition_sha256','history_sha256','evaluation_sha256']})
        st.json({k:report[k] for k in ['python','scikit_learn','lightgbm','evaluated_at_utc']})
