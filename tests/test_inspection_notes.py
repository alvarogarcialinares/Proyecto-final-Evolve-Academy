import ast
from contextlib import closing
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from inspection_store import create_order, list_orders, update_order, schedule_batch


def row(vid=24247):
    return dict(vehicle_id=vid, time_step=99., score=.3614, alert_type='Persistente', alert=True)


class NotesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / 'orders.db'

    def test_initial_and_review_separate(self):
        oid = create_order(self.db, row(), 'model', 'Revisar por alerta persistente')
        update_order(self.db, oid, 'Pendiente', 'Programada')
        update_order(self.db, oid, 'Programada', 'En curso')
        current = list_orders(self.db)[0]
        self.assertEqual(current['initial_notes'], 'Revisar por alerta persistente')
        self.assertIsNone(current['review_notes'])
        update_order(self.db, oid, 'En curso', 'Realizada', 'Sin anomalías detectadas', '  Componente revisado. Sin anomalías.  ')
        current = list_orders(self.db)[0]
        self.assertEqual(current['initial_notes'], 'Revisar por alerta persistente')
        self.assertEqual(current['review_notes'], 'Componente revisado. Sin anomalías.')
        self.assertEqual(current['notes'], 'Revisar por alerta persistente')

    def test_empty_review_rejected_without_state_change(self):
        oid = create_order(self.db, row(), 'model', 'Motivo inicial')
        update_order(self.db, oid, 'Pendiente', 'En curso')
        for value in ('', ' \n\t ', None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'observaciones de la revisión'):
                update_order(self.db, oid, 'En curso', 'Realizada', 'Sin anomalías detectadas', value)
        current = list_orders(self.db)[0]
        self.assertEqual(current['status'], 'En curso')
        self.assertIsNone(current['result'])
        self.assertIsNone(current['review_notes'])

    def test_cancel_does_not_require_review(self):
        oid = create_order(self.db, row(), 'model', 'Motivo inicial')
        update_order(self.db, oid, 'Pendiente', 'Cancelada')
        current = list_orders(self.db)[0]
        self.assertEqual(current['initial_notes'], 'Motivo inicial')
        self.assertIsNone(current['review_notes'])

    def test_batch_keeps_existing_initial_and_new_empty(self):
        oid = create_order(self.db, row(), 'model', 'Motivo inicial')
        ids = schedule_batch(self.db, [row(), row(23766)], 'model')
        self.assertEqual(ids[0], oid)
        records = {o['id']: o for o in list_orders(self.db)}
        self.assertEqual(records[oid]['initial_notes'], 'Motivo inicial')
        self.assertEqual(records[ids[1]]['initial_notes'], '')
        self.assertIsNone(records[ids[1]]['review_notes'])

    def test_old_db_migrates_without_inventing_notes(self):
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute('''CREATE TABLE inspections (id INTEGER PRIMARY KEY AUTOINCREMENT, vehicle_id INTEGER NOT NULL,
                component TEXT NOT NULL, reading_time REAL NOT NULL, score REAL NOT NULL, alert_type TEXT NOT NULL,
                model_version TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, status TEXT NOT NULL,
                result TEXT, notes TEXT NOT NULL DEFAULT '')''')
            for vid, status, result in [(24247, 'Realizada', 'Sin anomalías detectadas'), (23766, 'En curso', None)]:
                c.execute('INSERT INTO inspections (vehicle_id,component,reading_time,score,alert_type,model_version,created_at,updated_at,status,result,notes) VALUES (?,?,?,?,?,?,?,?,?,?,?)', (vid,'Component X',99,.3,'Persistente','model','2026-12-09','2026-12-09',status,result,'Nota antigua sin separar'))
        old = list_orders(self.db)
        self.assertEqual(old, list_orders(self.db))
        self.assertTrue(all(o['initial_notes'] is None and o['review_notes'] is None for o in old))
        self.assertTrue(all(o['notes']=='Nota antigua sin separar' for o in old))
        update_order(self.db, old[0]['id'], 'En curso', 'Realizada', 'Requiere seguimiento', 'Conclusión nueva')
        current = list_orders(self.db)
        self.assertEqual(current[0]['notes'], 'Nota antigua sin separar')
        self.assertEqual(current[0]['review_notes'], 'Conclusión nueva')
        self.assertEqual(current[1], old[1])

    def test_summary_prefers_actual_review_and_labels_legacy(self):
        tree = ast.parse((ROOT / 'app/streamlit_app.py').read_text(encoding='utf-8'))
        f = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'order_notes_summary')
        ns = {}
        exec(compile(ast.Module(body=[f], type_ignores=[]), '<summary>', 'exec'), ns)
        summary = ns['order_notes_summary']
        self.assertEqual(summary(dict(status='Realizada',initial_notes='Inicial',review_notes='Final',notes='Inicial')), 'Final')
        self.assertEqual(summary(dict(status='En curso',initial_notes='Inicial',review_notes=None,notes='Inicial')), 'Inicial')
        self.assertEqual(summary(dict(status='Realizada',initial_notes=None,review_notes=None,notes='Antigua')), 'Anterior: Antigua')
        self.assertEqual(summary(dict(status='Realizada',initial_notes=None,review_notes='Nueva',notes='Antigua')), 'Nueva')

if __name__ == '__main__':
    unittest.main()
