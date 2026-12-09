"""Persistencia local de inspecciones. No altera predicciones ni etiquetas."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

OPEN = ('Pendiente', 'Programada', 'En curso')
RESULTS = ('Sin anomalías detectadas', 'Requiere seguimiento', 'Requiere intervención', 'Resultado no concluyente')
TRANSITIONS = {'Pendiente': ('Programada', 'En curso', 'Cancelada'), 'Programada': ('En curso', 'Pendiente', 'Cancelada'), 'En curso': ('Realizada', 'Cancelada'), 'Realizada': (), 'Cancelada': ()}

@contextmanager
def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            conn.execute('''CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT, vehicle_id INTEGER NOT NULL,
                component TEXT NOT NULL, reading_time REAL NOT NULL, score REAL NOT NULL,
                alert_type TEXT NOT NULL, model_version TEXT NOT NULL, created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL, status TEXT NOT NULL, result TEXT, notes TEXT NOT NULL DEFAULT ''
            )''')
            conn.execute("""CREATE UNIQUE INDEX IF NOT EXISTS one_open_per_component
                ON inspections(vehicle_id,component) WHERE status IN ('Pendiente','Programada','En curso')""")
            # Migración aditiva: conserva las notas anteriores sin atribuirles un origen desconocido.
            conn.execute('BEGIN IMMEDIATE')
            columns = {r['name'] for r in conn.execute('PRAGMA table_info(inspections)')}
            for name in ('initial_notes', 'review_notes'):
                if name not in columns:
                    conn.execute(f'ALTER TABLE inspections ADD COLUMN {name} TEXT')
            conn.commit()
            yield conn
    finally:
        conn.close()

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def list_orders(path):
    with connect(path) as conn:
        return [dict(r) for r in conn.execute('SELECT * FROM inspections ORDER BY id DESC')]

def closed_for_reading(conn, row):
    return conn.execute('''SELECT id FROM inspections
        WHERE vehicle_id=? AND component='Component X' AND reading_time=?
        AND status IN ('Realizada','Cancelada') LIMIT 1''',
        (int(row['vehicle_id']), float(row['time_step']))).fetchone() is not None


def create_order(path, row, model_version, notes=''):
    if not bool(row['alert']):
        raise ValueError('Solo se crean órdenes desde una alerta.')
    stamp = now()
    try:
        with connect(path) as conn:
            conn.execute('BEGIN IMMEDIATE')
            if closed_for_reading(conn, row) and not str(notes or '').strip():
                raise ValueError('Justifica la nueva inspección sobre una lectura ya revisada o cancelada.')
            cur = conn.execute('''INSERT INTO inspections
                (vehicle_id,component,reading_time,score,alert_type,model_version,created_at,updated_at,status,notes,initial_notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                (int(row['vehicle_id']), 'Component X', float(row['time_step']), float(row['score']),
                 str(row['alert_type']), str(model_version), stamp, stamp, 'Pendiente', str(notes or ''), str(notes or '')))
            return cur.lastrowid
    except sqlite3.IntegrityError as e:
        raise ValueError('Ya existe una orden abierta para este vehículo y componente.') from e

def update_order(path, order_id, expected_status, status, result=None, notes=''):
    if status not in TRANSITIONS.get(expected_status, ()):
        raise ValueError('Transición de estado no permitida.')
    if status == 'Realizada' and result not in RESULTS:
        raise ValueError('Es obligatorio registrar un resultado de inspección.')
    review = str(notes or '').strip() if status == 'Realizada' else None
    if status == 'Realizada' and not review:
        raise ValueError('Es obligatorio registrar las observaciones de la revisión.')
    with connect(path) as conn:
        cur = conn.execute('''UPDATE inspections SET status=?, result=?, review_notes=?, updated_at=?
            WHERE id=? AND status=?''', (status, result if status=='Realizada' else None,
            review, now(), int(order_id), expected_status))
        if cur.rowcount != 1:
            raise ValueError('La orden ha cambiado. Actualiza la vista.')


def schedule_batch(path, rows, model_version):
    """Planifica un lote confirmado, de forma atómica; no duplica órdenes."""
    rows = list(rows)
    ids = [int(row['vehicle_id']) for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Selecciona un lote no vacío y sin vehículos repetidos.')
    stamp = now()
    scheduled = []
    with connect(path) as conn:
        conn.execute('BEGIN IMMEDIATE')
        for row, vid in zip(rows, ids):
            existing = conn.execute('''SELECT id,status FROM inspections
                WHERE vehicle_id=? AND component='Component X'
                AND status IN ('Pendiente','Programada','En curso')''', (vid,)).fetchone()
            if existing:
                if existing['status'] != 'Pendiente':
                    raise ValueError(f'El vehículo {vid} ya está programado o en curso. Actualiza el plan.')
                conn.execute('UPDATE inspections SET status=?, updated_at=? WHERE id=?',
                             ('Programada',stamp,existing['id']))
                scheduled.append(existing['id'])
            else:
                if not bool(row['alert']):
                    raise ValueError(f'El vehículo {vid} no tiene alerta ni orden pendiente.')
                if closed_for_reading(conn, row):
                    raise ValueError(f'El vehículo {vid} ya tiene una orden cerrada para esta lectura. Requiere revisión manual justificada.')
                cur = conn.execute('''INSERT INTO inspections
                    (vehicle_id,component,reading_time,score,alert_type,model_version,created_at,updated_at,status,notes,initial_notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                    (vid,'Component X',float(row['time_step']),float(row['score']),str(row['alert_type']),
                     str(model_version),stamp,stamp,'Programada','',''))
                scheduled.append(cur.lastrowid)
    return scheduled
