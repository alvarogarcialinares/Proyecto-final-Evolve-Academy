import sys
from pathlib import Path
import tempfile
import unittest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from inspection_store import create_order, list_orders, schedule_batch, update_order
from planning import propose_plan


def row(vid, score=.2, alert=True):
    return {'vehicle_id':vid,'time_step':99.,'score':score,'alert_type':'Persistente' if alert else 'Sin alerta','alert':alert}

class PlanTest(unittest.TestCase):
    def test_priority_and_capacity(self):
        data=pd.DataFrame([row(1,.9),row(2,.8),row(3,.7),row(4,.6,False),row(5,.5,False),row(6,.7)])
        data['inspection_status']=['Programada','En curso','Sin orden','Pendiente','Sin orden','Sin orden']
        self.assertEqual(propose_plan(data,2).vehicle_id.tolist(),[3,6])
        self.assertEqual(propose_plan(data,10).vehicle_id.tolist(),[3,6,4])
    def test_schedule_existing_and_new(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'db.sqlite3'
            oid=create_order(db,row(1),'original','nota inicial')
            scheduled=schedule_batch(db,[row(1),row(2)],'active')
            self.assertEqual(scheduled[0],oid)
            orders=list_orders(db)
            self.assertEqual(len(orders),2)
            self.assertTrue(all(o['status']=='Programada' for o in orders))
            self.assertEqual(orders[1]['notes'],'nota inicial')
            self.assertEqual(orders[1]['model_version'],'original')
    def test_rollback_on_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'db.sqlite3'
            schedule_batch(db,[row(2)],'active')
            with self.assertRaises(ValueError): schedule_batch(db,[row(1),row(2)],'active')
            self.assertEqual([o['vehicle_id'] for o in list_orders(db)],[2])
    def test_reject_non_alert(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'db.sqlite3'
            with self.assertRaises(ValueError): schedule_batch(db,[row(1,alert=False)],'active')
            self.assertEqual(list_orders(db),[])

    def test_closed_reading_excluded_and_later_reading_eligible(self):
        data=pd.DataFrame([row(1,.9),row(2,.8),row(3,.7),row(4,.6)])
        data['inspection_status']=['Realizada','Realizada','Pendiente','Cancelada']
        data['closed_same_reading']=[True,False,True,True]
        self.assertEqual(propose_plan(data,4).vehicle_id.tolist(),[2,3])

    def test_repeat_batch_blocked_and_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'db.sqlite3'
            oid=create_order(db,row(2),'active')
            update_order(db,oid,'Pendiente','En curso')
            update_order(db,oid,'En curso','Realizada','Sin anomalías detectadas','Revisión completada sin anomalías.')
            with self.assertRaises(ValueError): schedule_batch(db,[row(1),row(2)],'active')
            self.assertEqual(len(list_orders(db)),1)
            newer=dict(row(2),time_step=100.)
            self.assertEqual(len(schedule_batch(db,[newer],'active')),1)
