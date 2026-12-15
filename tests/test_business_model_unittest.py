"""Hồi quy profile nghiệp vụ thật: không chặn tất cả, bất biến serialization, CUSUM và audit."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from contextlib import closing
from fastapi.testclient import TestClient
from alpha.model import load_serving
from alpha.app import create_app
from research.business_protocol import corpus


class BusinessModelTests(unittest.TestCase):
    """Dùng artifact nghiệp vụ thật, không fixture quyết định hoặc tên kịch bản."""
    @classmethod
    def setUpClass(cls):
        """Nạp đúng một lần cho các kiểm thử normal/anomaly độc lập."""
        cls.model,cls.receipt=load_serving()

    def test_normal_and_anomaly_discrimination(self):
        """Normal test phải không bị chặn, anomaly test phải được đo riêng, không all-block."""
        groups=corpus()
        self.assertTrue(all(self.model.score(r)[0]<=self.model.threshold for r in groups['test']))
        self.assertTrue(all(self.model.score(r)[0]>self.model.threshold for r in groups['attack_test']))

    def test_json_and_transport_invariance(self):
        """ID/số lượng dương, JSON spacing/key order và header vận chuyển không đổi score."""
        a=dict(method='POST',url='/orders',body='{"product_id":1,"quantity":7}',headers={'content-type':'application/json'})
        b=dict(method='POST',url='/orders',body=' { "quantity":99, "product_id":2 } ',headers={'Content-Type':'application/json; charset=utf-8','host':'localhost:9999','user-agent':'Chrome'})
        self.assertEqual(self.model.score(a),self.model.score(b))
        a['label']=1;a['kind']='malicious-name';self.assertEqual(self.model.score(a),self.model.score(b))

    def test_schema_type_anomaly_is_not_masked(self):
        """Chuỗi giả placeholder không được nhầm với kiểu integer đã học."""
        row=dict(method='POST',url='/orders',body='{"product_id":1,"quantity":"<positive-int>"}',headers={'content-type':'application/json'})
        self.assertGreater(self.model.score(row)[0],self.model.threshold)

    def test_lab_block_crud_and_no_forward_on_attack(self):
        """CRUD hợp lệ qua LabBlock thật; payload bất thường bị chặn trước backend."""
        with tempfile.TemporaryDirectory() as folder,TestClient(create_app(self.model,Path(folder)/'audit.sqlite3','lab-block')) as c:
            created=c.post('/gateway/orders',json=dict(product_id=1,quantity=3)).json()
            self.assertEqual((created['action'],created['backend_status']),('ALLOW',201))
            oid=created['backend_data']['id']
            self.assertEqual(c.patch(f'/gateway/orders/{oid}',json={'quantity':4}).json()['backend_status'],200)
            before=c.get('/api/backend').json()
            attack=c.post('/gateway/orders',json=dict(product_id=1,quantity="' OR 1=1--")).json()
            self.assertEqual(attack['action'],'BLOCK');self.assertIsNone(attack['backend_status'])
            self.assertEqual(c.get('/api/backend').json(),before)
            self.assertEqual(c.delete(f'/gateway/orders/{oid}').json()['backend_status'],200)
            event=c.get('/api/events').json()['events'][0]
            self.assertEqual(json.loads(event['diagnostics'])['fused'],event['risk'])

    def test_repeated_normal_and_client_isolation(self):
        """Chuỗi normal không gây tích lũy; anomaly tích lũy riêng và CUSUM chỉ cảnh báo."""
        with tempfile.TemporaryDirectory() as folder,TestClient(create_app(self.model,Path(folder)/'audit.sqlite3','lab-block')) as c:
            for _ in range(30):
                r=c.get('/gateway/products',headers={'x-demo-client':'normal'}).json()
                self.assertEqual(r['action'],'ALLOW');self.assertFalse(r['behavior_alert'])
            for _ in range(10):r=c.get('/gateway/novel-local-path',headers={'x-demo-client':'abnormal'}).json()
            self.assertTrue(r['behavior_alert'])
            # VI: Risk lịch sử có thể còn cảnh báo nhưng không được chặn request normal bằng CUSUM lab chưa xác thực.
            r=c.get('/gateway/products',headers={'x-demo-client':'abnormal'}).json()
            self.assertEqual(r['action'],'ALLOW')
            for _ in range(4):r=c.get('/gateway/products',headers={'x-demo-client':'abnormal'}).json()
            self.assertEqual(r['behavior_score'],0)
            r=c.get('/gateway/products',headers={'x-demo-client':'normal'}).json()
            self.assertFalse(r['behavior_alert']);self.assertEqual(r['behavior_score'],0)

    def test_audit_migration_preserves_existing_events(self):
        """DB cũ còn event sau migration và profile/version mới được ghi riêng."""
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'audit.sqlite3'
            with TestClient(create_app(self.model,path)) as c:c.get('/gateway/products')
            with closing(sqlite3.connect(path)) as db,db:db.execute('ALTER TABLE security_events DROP COLUMN diagnostics')
            with TestClient(create_app(self.model,path)) as c:
                self.assertEqual(c.get('/api/events').json()['summary']['requests'],1)
                c.get('/gateway/products')
                self.assertEqual(c.get('/api/events').json()['summary']['requests'],2)
                self.assertEqual(c.get('/api/status').json()['model'],self.model.meta['version'])


if __name__=='__main__':unittest.main(verbosity=2)
