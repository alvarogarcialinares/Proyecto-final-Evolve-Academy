import sys
from pathlib import Path
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from inspection_store import create_order, list_orders, update_order

class StoreTest(unittest.TestCase):
    def test_lifecycle_and_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'orders.db'
            row={'vehicle_id':24247,'time_step':99.,'score':.3614,'alert_type':'Persistente','alert':True}
            oid=create_order(db,row,'model-test')
            with self.assertRaises(ValueError): create_order(db,row,'model-test')
            update_order(db,oid,'Pendiente','Programada')
            update_order(db,oid,'Programada','En curso')
            with self.assertRaises(ValueError): update_order(db,oid,'En curso','Realizada')
            update_order(db,oid,'En curso','Realizada','Requiere seguimiento','Revisado; pendiente de seguimiento.')
            self.assertEqual(list_orders(db)[0]['result'],'Requiere seguimiento')
            with self.assertRaises(ValueError): create_order(db,row,'model-test')
            self.assertNotEqual(create_order(db,row,'model-test','Seguimiento justificado'),oid)
    def test_non_alert(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): create_order(Path(d)/'orders.db',{'alert':False},'test')
