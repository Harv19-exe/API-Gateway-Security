"""Kiểm thử nghiệp vụ/biên bảo mật bằng fixture, không phải bằng chứng chất lượng ML."""
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import threading
import asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from alpha.app import create_app
from alpha.business import BusinessStore


class FixtureModel:
    """Điểm xác định cho unit test policy, tuyệt đối không sử dụng để phục vụ sản phẩm."""
    threshold = .9
    drift = .25
    behavior_threshold = 1.2

    def score(self, row):
        """Gán điểm cao theo header fixture để kiểm tra BLOCK không thay đổi nghiệp vụ."""
        if row['headers'].get('x-fixture-score') == 'error':
            raise RuntimeError('private-model-details')
        return (.95 if row['headers'].get('x-fixture-score') == 'high' else .1), {}


class ReleaseTests(unittest.TestCase):
    """Kiểm tra transaction, forward, lọc/phân trang và ranh giới localhost."""

    def setUp(self):
        """Tạo database riêng từng ca, tránh dùng dữ liệu người chạy."""
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'events.sqlite3'
        self.app = create_app(FixtureModel(), self.path)
        self.client = TestClient(self.app)

    def tearDown(self):
        """Đóng tài nguyên trước khi xóa thư mục tạm trên Windows."""
        self.client.close()
        self.temp.cleanup()

    def test_business_crud_and_persistence(self):
        """CRUD thật qua Gateway, đối chiếu SQLite sau tạo app mới."""
        self.assertEqual(len(self.client.get('/gateway/products').json()['backend_data']), 3)
        created = self.client.post('/gateway/orders', json={'product_id': 1, 'quantity': 2}).json()
        self.assertEqual(created['backend_status'], 201)
        order_id = created['backend_data']['id']
        self.assertEqual(self.client.patch(f'/gateway/orders/{order_id}', json={'quantity': 4}).json()['backend_data']['quantity'], 4)
        other = TestClient(create_app(FixtureModel(), self.path))
        self.assertEqual(other.get('/api/backend').json()['orders'][0]['quantity'], 4)
        self.assertEqual(other.get('/api/events').json()['summary']['requests'], 3)
        other.close()
        self.assertEqual(self.client.delete(f'/gateway/orders/{order_id}').json()['backend_data'], {'deleted': order_id})
        self.assertEqual(self.client.get('/api/backend').json()['order_count'], 0)

    def test_block_no_mutation_and_monitor_forward(self):
        """Một request cùng điểm fixture phải forward trong Monitor, không forward trong Lab Block."""
        headers = {'x-fixture-score': 'high', 'x-demo-client': 'fixture-high'}
        response = self.client.post('/gateway/orders', json={'product_id': 1, 'quantity': 1}, headers=headers).json()
        self.assertEqual((response['action'], response['recommendation']), ('ALLOW', 'BLOCK'))
        self.assertEqual(self.client.post('/api/mode', json={'mode': 'lab-block'}).status_code, 200)
        before = self.client.get('/api/backend').json()
        forwarded = self.app.state.forwarded
        blocked = self.client.post('/gateway/orders', json={'product_id': 1, 'quantity': 1}, headers=headers)
        self.assertEqual(blocked.status_code, 403)
        self.assertEqual(before, self.client.get('/api/backend').json())
        self.assertEqual(forwarded, self.app.state.forwarded)
        self.assertEqual(self.client.get('/api/events').json()['totals'], {'ALLOW': 1, 'BLOCK': 1})

    def test_validation_and_error_not_forwarded(self):
        """Giới hạn và model lỗi không chạm nghiệp vụ; DB không lưu chuỗi nhạy cảm."""
        self.assertEqual(self.client.post('/gateway/orders', content=b'x' * 65537).status_code, 413)
        response = self.client.get('/gateway/products', headers={'x-fixture-score': 'error', 'authorization': 'secret-token'})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn('private-model-details', response.text)
        self.assertEqual(self.app.state.forwarded, 0)
        for path in self.path.parent.glob('*.sqlite3*'):
            self.assertNotIn(b'secret-token', path.read_bytes())

    def test_strict_business_schema(self):
        """Số lượng không hợp lệ/PII bị từ chối ở backend, không được lưu vào đơn."""
        for order in [{'product_id': 1, 'quantity': True}, {'product_id': 1, 'quantity': 101},
                      {'product_id': 999, 'quantity': 1}, {'product_id': 1, 'quantity': 1, 'email': 'private'}]:
            response = self.client.post('/gateway/orders', json=order).json()
            self.assertEqual(response['backend_status'], 422)
            self.assertNotIn('backend_data', response)
        self.assertEqual(self.client.get('/api/backend').json()['order_count'], 0)

    def test_filter_page_summary(self):
        """Bộ lọc/phân trang giữ tổng toàn cục; tham số sai không chèn vào SQL."""
        for i in range(5):
            self.client.get('/gateway/products', headers={'x-demo-client': f'fixture-{i}'})
        self.client.post('/gateway/orders', content=b'x' * 65537)
        page = self.client.get('/api/events?limit=2&offset=2&action=ALLOW').json()
        self.assertEqual([row['id'] for row in page['events']], [3, 2])
        self.assertEqual(page['matched'], 5)
        self.assertEqual(page['summary']['requests'], 6)
        self.assertEqual(self.client.get('/api/events?action=BLOCK').json()['matched'], 1)
        for query in ['limit=101', 'offset=-1', 'action=INVALID', 'client=%27OR%201=1', 'alert=invalid']:
            self.assertEqual(self.client.get('/api/events?' + query).status_code, 422)

    def test_origin_and_host(self):
        """Chặn origin khác/Host lạ, không mở CORS; JSON mode có giới hạn byte."""
        self.assertEqual(self.client.post('/api/mode', headers={'origin': 'https://outside.invalid'}, json={'mode': 'lab-block'}).status_code, 403)
        self.assertEqual(self.client.get('/api/status', headers={'host': 'outside.invalid'}).status_code, 400)
        self.assertEqual(self.client.post('/api/mode', content='mode=lab-block').status_code, 415)
        self.assertEqual(self.client.post('/api/mode', json={'mode': 'invalid'}).status_code, 422)
        self.assertEqual(self.client.post('/api/mode', headers={'content-type': 'application/json'}, content=b'x'*129).status_code, 413)
        self.assertEqual(self.client.get('/api/status').json()['mode'], 'monitor')

    def test_database_failure_before_business(self):
        """Bảng audit hỏng trước request phải ngăn ghi nghiệp vụ."""
        with sqlite3.connect(self.path) as conn:
            conn.execute('DROP TABLE security_events')
        self.assertEqual(self.client.post('/gateway/orders', json={'product_id': 1, 'quantity': 1}).status_code, 503)
        self.assertEqual(self.client.get('/api/backend').json()['order_count'], 0)
        self.assertEqual(self.client.get('/api/events').status_code, 503)

    def test_assets_and_security_headers(self):
        """Asset allowlist và CSP cùng origin bảo vệ DOM; không nhận đường dẫn file tùy ý."""
        response = self.client.get('/')
        self.assertIn('Security Events', response.text)
        self.assertIn("script-src 'self'", response.headers['content-security-policy'])
        self.assertEqual(self.client.get('/assets/dashboard.js').status_code, 200)
        self.assertEqual(self.client.get('/assets/secrets.txt').status_code, 404)
        self.assertNotIn('innerHTML', self.client.get('/assets/dashboard.js').text)

    def test_business_concurrent_transactions(self):
        """Tạo đồng thời đơn và đối chiếu ID duy nhất, không mất ghi."""
        store = BusinessStore(self.path.with_name('concurrent.sqlite3'))
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            orders = list(pool.map(lambda _: store.create(1, 1), range(36)))
        self.assertEqual(len({order['id'] for order in orders}), 36)
        self.assertEqual(store.snapshot()['order_count'], 36)

    def test_mode_snapshot_during_inflight_request(self):
        """Đổi mode giữa request không làm lệch policy, response và audit của request đó."""
        started, release = threading.Event(), threading.Event()

        class SlowFixture(FixtureModel):
            """Giữ suy luận để thử race đổi mode một cách xác định."""
            def score(self, row):
                """Thông báo đã bắt đầu rồi chờ ca kiểm thử đổi mode."""
                started.set()
                if not release.wait(5):
                    raise TimeoutError('fixture synchronization')
                return .95, {}

        client = TestClient(create_app(SlowFixture(), self.path.with_name('mode.sqlite3')))
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(client.get, '/gateway/products')
                self.assertTrue(started.wait(5))
                client.post('/api/mode', json={'mode': 'lab-block'})
                release.set()
                response = pending.result(timeout=5).json()
            self.assertEqual((response['mode'], response['action']), ('monitor', 'ALLOW'))
            event = client.get('/api/events').json()['events'][0]
            self.assertEqual((event['mode'], event['action']), ('monitor', 'ALLOW'))
        finally:
            release.set(); client.close()

    def test_backend_timeout_is_audited(self):
        """ASGI backend treo bị timeout thật; lỗi không trả nội dung nội bộ ra client."""
        backend = FastAPI()

        @backend.get('/slow')
        async def slow():
            """Fixture trì hoãn để xác nhận wait_for hủy request sau ba giây."""
            await asyncio.sleep(4)
            return {'private': 'not-returned'}

        client = TestClient(create_app(FixtureModel(), self.path.with_name('timeout.sqlite3'), backend_app=backend))
        try:
            response = client.get('/gateway/slow')
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()['reason'], 'backend_error')
            self.assertNotIn('not-returned', response.text)
            self.assertEqual(client.get('/api/events').json()['totals'], {'ERROR': 1})
        finally:
            client.close()


class LegacyGatewayTests(unittest.TestCase):
    """Thực thi nguyên ca regression cũ không cần pytest runner; giữ nguyên 20 file gốc."""

    def test_legacy_gateway_functions(self):
        """Chạy 11 hàm kiểm thử Alpha cũ bằng fixture tmp_path độc lập."""
        for filename in ['test_alpha.py', 'test_alpha_hardening.py']:
            path = Path(__file__).with_name(filename)
            spec = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for name in sorted(vars(module)):
                if name.startswith('test_'):
                    with self.subTest(test=name), tempfile.TemporaryDirectory() as folder:
                        getattr(module, name)(Path(folder))


if __name__ == '__main__':
    unittest.main(verbosity=2)
