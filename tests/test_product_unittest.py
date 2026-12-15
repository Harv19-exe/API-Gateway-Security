"""Kiểm thử model thật portable, CUSUM, trạng thái DB và phục hồi ý định chuyển tiếp."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from alpha.model import fit_verified,ROOT
from alpha.portable_model import PortableHybrid,ngrams
from alpha.app import create_app
from research.cusum_behavior import CUSUM


class ProductModelTests(unittest.TestCase):
    """Dùng trọng số thật trong source, không thay bằng fixture."""
    @classmethod
    def setUpClass(cls):
        """Nạp một lần, giống vòng đời server; không fit trong từng request."""
        cls.model,cls.receipt=fit_verified()

    def test_real_trained_artifact_and_calibration(self):
        """Loss train thực giảm; threshold chỉ lấy calibration và checksum khớp."""
        self.assertTrue(self.receipt['loaded_from_artifact'])
        self.assertFalse(self.receipt['test_used_for_fit'])
        self.assertLess(self.model.meta['ft_training_losses'][-1],self.model.meta['ft_training_losses'][0])
        self.assertLess(self.model.meta['ae_training_losses'][-1],self.model.meta['ae_training_losses'][0])
        self.assertLessEqual(self.receipt['cal_fpr'],.01)
        self.assertEqual(self.receipt['weights_sha256'],hashlib.sha256((ROOT/'models/hybrid/weights.npz').read_bytes()).hexdigest())

    def test_batch_single_risk_parity(self):
        """Cùng request phải có cùng score dù chấm batch hay online; không sửa test bằng tolerance lớn."""
        rows=[dict(method='GET',url='/tienda1/publico/caracteristicas.jsp?id='+str(i),headers={},body='') for i in range(30)]
        batch=self.model.fuse(self.model.raw(rows))
        np.testing.assert_array_equal(batch,[self.model.score(row)[0] for row in rows])

    def test_exact_cosine_reference(self):
        """Truy hồi exact dùng partition phải khớp toàn bộ sắp xếp cosine baseline."""
        vectors=self.model.reference[:20]
        distance=np.clip(1-vectors@self.model.reference.T,0,2)
        optimized=np.partition(distance,2,axis=1)[:,:3].mean(1)
        baseline=np.sort(distance,axis=1)[:,:3].mean(1)
        np.testing.assert_array_equal(optimized,baseline)

    def test_oov_embedding_is_finite_and_deterministic(self):
        """Từ mới dùng learned subword, kết quả ổn định và không điều khiển nhãn."""
        token='unseen-local-lab-token'
        a=self.model.word(token).copy();self.model.cache.clear()
        np.testing.assert_array_equal(a,self.model.word(token))
        self.assertTrue(np.isfinite(a).all());self.assertEqual(a.shape,(100,))

    def test_weights_tampering_rejected(self):
        """Không nạp NPZ khi byte trọng số khác SHA đã công bố."""
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);shutil.copyfile(ROOT/'models/hybrid/manifest.json',folder/'manifest.json')
            (folder/'weights.npz').write_bytes(b'not a trusted model')
            with self.assertRaises(ValueError):PortableHybrid.load(folder)

    def test_real_gateway_and_business(self):
        """Model thật quyết định; Monitor cho tạo, Lab Block từ chối và không mutation."""
        with tempfile.TemporaryDirectory() as directory:
            app=create_app(self.model,Path(directory)/'audit.sqlite3')
            with TestClient(app) as client:
                allowed=client.post('/gateway/orders',json={'product_id':1,'quantity':1}).json()
                self.assertEqual((allowed['action'],allowed['backend_status']),('ALLOW',201))
                before=client.get('/api/backend').json()
                client.post('/api/mode',json={'mode':'lab-block'})
                blocked=client.post('/gateway/orders',json={'product_id':1,'quantity':1}).json()
                self.assertEqual(blocked['action'],'BLOCK');self.assertTrue(blocked['ml_alert'])
                self.assertEqual(client.get('/api/backend').json(),before)
                self.assertEqual(client.get('/api/events').json()['totals'],{'ALLOW':1,'BLOCK':1})
                self.assertTrue(client.get('/api/behavior').json()['clients'])


class ContextRecoveryTests(unittest.TestCase):
    """Cơ chế context/DB kiểm tra độc lập model bằng fixture nhỏ đúng mục đích unit test."""
    def test_cusum_gap_and_order(self):
        """Tích lũy, reset sau idle và từ chối thời gian đảo thứ tự/điểm sai."""
        value=CUSUM(.25,1.2)
        self.assertFalse(value.update(.7,0));self.assertFalse(value.update(.7,1))
        self.assertTrue(value.update(.7,2));self.assertFalse(value.update(.1,70));self.assertEqual(value.score,0)
        with self.assertRaises(ValueError):value.update(.1,69)
        for bad in [float('nan'),-1,2]:
            with self.assertRaises(ValueError):value.update(bad,71)

    def test_raw_host_validation_before_url_parsing(self):
        """Malformed/duplicate Host không được lọt qua request.url của Starlette 1.0."""
        with tempfile.TemporaryDirectory() as directory:
            model,_=fit_verified()
            with TestClient(create_app(model,Path(directory)/'audit.sqlite3')) as client:
                for host in ['127.0.0.1/abc?bar=','localhost#fragment','localhost:99999','127.0.0.1@outside.invalid','localhost\\outside','127.0.0.1:80/path']:
                    self.assertEqual(client.get('/api/status',headers={'host':host}).status_code,400,host)
                self.assertEqual(client.get('/api/status',headers=[('host','127.0.0.1'),('host','outside.invalid')]).status_code,400)
                self.assertEqual(client.get('/api/status',headers={'host':'localhost:8765'}).status_code,200)

    def test_cusum_invalid_configuration(self):
        """Cấu hình không hữu hạn/âm không được đi vào pipeline."""
        for drift,threshold in [(float('nan'),1),(-1,1),(.1,-1)]:
            with self.assertRaises(ValueError):CUSUM(drift,threshold)

    def test_pending_recovery(self):
        """Crash giữa forward được công bố ERROR/unknown, giữ cùng ID và không mất sự kiện."""
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'audit.sqlite3';model,_=fit_verified();create_app(model,path)
            with closing(sqlite3.connect(path)) as conn,conn:
                conn.execute("INSERT INTO security_events(action,reason) VALUES ('PENDING','forward_started')")
            with TestClient(create_app(model,path)) as client:
                event=client.get('/api/events').json()['events'][0]
                self.assertEqual(event['action'],'ERROR');self.assertEqual(event['reason'],'recovery_incomplete')

    def test_audit_write_denied_prevents_mutation(self):
        """SELECT vẫn thành công nhưng INSERT audit bị từ chối phải ngăn gọi nghiệp vụ."""
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'audit.sqlite3';model,_=fit_verified();app=create_app(model,path)
            original=sqlite3.connect
            def guarded(filename,*args,**kwargs):
                """Authorizer mô phỏng lỗi ghi SQLite thật, không dùng exception model để thay thế."""
                conn=original(filename,*args,**kwargs)
                if Path(filename)==path:
                    conn.set_authorizer(lambda action,table,*rest: sqlite3.SQLITE_DENY if action==sqlite3.SQLITE_INSERT and table=='security_events' else sqlite3.SQLITE_OK)
                return conn
            with TestClient(app) as client,patch('alpha.app.sqlite3.connect',side_effect=guarded):
                self.assertEqual(client.get('/api/status').status_code,200)
                result=client.post('/gateway/orders',json={'product_id':1,'quantity':1})
                self.assertEqual(result.status_code,503)
                self.assertEqual(client.get('/api/backend').json()['order_count'],0)
                self.assertEqual(app.state.forwarded,0)


if __name__=='__main__':unittest.main(verbosity=2)
