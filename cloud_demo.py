"""Password-free, restricted public demonstration. Local app/model remain unchanged."""
import os
import re
import tempfile
import time
from collections import deque
from pathlib import Path
from threading import Lock
import httpx
from alpha.app import create_app
from alpha.model import load_serving
from starlette.responses import HTMLResponse, JSONResponse, Response

ROOT = Path(__file__).resolve().parent
READ_PATHS = {'/', '/assets/dashboard.css', '/assets/dashboard.js', '/api/status',
              '/api/behavior', '/api/backend', '/api/events'}
SAMPLES = {'/gateway/products', '/gateway/novel-local-path'}
SECURITY = {'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
            'Referrer-Policy': 'no-referrer', 'X-Frame-Options': 'DENY',
            'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"}


def public_html():
    html = (ROOT / 'alpha/index.html').read_text(encoding='utf-8')
    changes = {
        'LOCAL LAB': 'PUBLIC DEMO',
        'Phạm vi localhost được phép.<br>Không kết nối upstream ngoài.': 'Demo công khai · dữ liệu giả lập.<br>Không kết nối upstream ngoài.',
        '<span class="local-host">127.0.0.1</span>': '<span class="local-host">HTTPS DEMO</span>',
        'LOCAL REQUEST LAB': 'PUBLIC REQUEST LAB',
        'Chọn mẫu rồi chỉnh đường dẫn tương đối. Request chỉ đi đến backend ASGI nội bộ.': 'Chọn một trong hai mẫu cố định. Model thật xử lý request. Không cho sửa dữ liệu hoặc đổi policy trong demo công khai.',
        '<option value="order">Nghiệp vụ · tạo đơn hàng</option>': '',
        '<option value="normal">CSIC · cấu trúc normal minh họa</option>': '',
        '<option value="anomalous">CSIC · nội dung anomalous minh họa</option>': '<option value="anomalous">Nghiệp vụ · đường dẫn lạ (ML)</option>',
        '<option value="limit">Quy tắc · body vượt 64 KiB</option>': '',
        '<select id="method"><option>GET</option><option>POST</option><option>PATCH</option><option>DELETE</option></select>': '<select id="method" disabled><option>GET</option></select>',
        '<input id="client" value="console-local"': '<input id="client" readonly value="public-demo"',
        '<input id="path" value="/products"': '<input id="path" readonly value="/products"',
        '<textarea id="body" rows="4"': '<textarea id="body" readonly rows="4"',
        'Ví dụ /products hoặc /orders. Không nhập URL, token hay dữ liệu cá nhân.': 'Đường dẫn mẫu cố định. Không nhập dữ liệu cá nhân.',
        '<select id="mode">': '<select id="mode" disabled>',
        '<button id="apply-mode" type="button"': '<button id="apply-mode" disabled type="button"',
        'Monitor vẫn ALLOW khi ML/CUSUM cảnh báo. Giới hạn đầu vào vẫn có thể từ chối. Lab Block chỉ dùng để thực nghiệm; model CSIC có thể cảnh báo nhầm nghiệp vụ mới.': 'Demo công khai cố định Lab Block. ML quyết định chặn, CUSUM chỉ cảnh báo. Chế độ Monitor và CRUD đầy đủ dùng bản local.',
        'Lịch sử được bảo toàn qua đổi profile. Tổng/biểu đồ gồm mọi phiên bản trong DB; xem model của từng sự kiện trong Chi tiết.': 'Sự kiện mẫu do model xử lý thật và thao tác demo, dùng chung trong phiên server. Dữ liệu reset khi khởi động lại.',
        'Đọc /orders · tạo POST /orders · sửa PATCH /orders/{id} · xóa DELETE /orders/{id} qua Gateway.': 'Demo online chỉ đọc danh mục; tạo/sửa/xóa đơn hàng dùng bản local.',
        'Đơn hàng và sự kiện tồn tại sau restart. Bộ đếm forward chỉ tính từ lúc server khởi động.': 'SQLite demo tạm thời, reset khi server khởi động lại. Bộ đếm và sự kiện chỉ thuộc phiên demo này.',
        'UI01 · LOCALHOST / UTC+7': 'PUBLIC DEMO / UTC+7',
    }
    for old, new in changes.items():
        if old not in html:
            raise RuntimeError('Dashboard template mismatch')
        html = html.replace(old, new)
    return html


def public_js():
    js = (ROOT / 'alpha/dashboard.js').read_text(encoding='utf-8')
    changes = {
        '/tienda1/publico/anadir.jsp?id=1%20OR%201%3D1&nombre=%3Cscript%3Elab%3C%2Fscript%3E': '/novel-local-path',
        "$('body').readOnly = $('sample').value === 'limit'": "$('body').readOnly = true",
        'Chỉ dùng localhost.': 'Demo công khai, chỉ request mẫu cố định.',
        'Reset; sự kiện vẫn còn trong SQLite': 'Reset CUSUM và SQLite demo tạm thời khi restart',
        'Không hoàn tất request. Kiểm tra kết nối và Security Events trước khi thử lại.': 'Không hoàn tất request. Có thể đã đạt giới hạn demo; chờ một phút rồi thử lại.',
    }
    for old, new in changes.items():
        if old not in js:
            raise RuntimeError('Dashboard script mismatch')
        js = js.replace(old, new)
    return js


class DemoBoundary:
    def __init__(self, app, hostname, directory):
        if not re.fullmatch(r'[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?\.onrender\.com', hostname):
            raise ValueError('Set a valid RENDER_EXTERNAL_HOSTNAME')
        self.app = app
        self.directory = directory
        self.host = hostname.encode('ascii')
        self.origin = b'https://' + self.host
        self.html = public_html()
        self.js = public_js()
        self.read_times = deque()
        self.sample_times = deque()
        self.sample_count = 0
        self.lock = Lock()

    def quota(self, sample):
        # Global process limits, not per-user identity or a production DoS defense.
        now = time.monotonic()
        with self.lock:
            bucket, limit = (self.sample_times, 12) if sample else (self.read_times, 240)
            while bucket and bucket[0] <= now - 60:
                bucket.popleft()
            if len(bucket) >= limit or (sample and self.sample_count >= 2000):
                return False
            bucket.append(now)
            if sample:
                self.sample_count += 1
            return True

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'lifespan':
            async def startup_receive():
                message = await receive()
                if message['type'] == 'lifespan.startup':
                    # Real model inference, not fabricated dashboard counts.
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                                  base_url='http://127.0.0.1') as client:
                        for path, expected in [('/gateway/products', 'ALLOW'), ('/gateway/novel-local-path', 'BLOCK')]:
                            result = await client.get(path, headers={'X-Demo-Client': 'public-demo'})
                            if result.json().get('action') != expected:
                                raise RuntimeError('Public demo startup sample failed')
                return message
            return await self.app(scope, startup_receive, send)
        if scope['type'] != 'http':
            return await send({'type': 'websocket.close', 'code': 1008})
        headers = scope.get('headers', [])
        def values(name):
            return [v for k, v in headers if k.lower() == name]
        async def reply(code, detail, extra=None):
            await JSONResponse({'detail': detail}, status_code=code,
                               headers={**SECURITY, **(extra or {})})(scope, receive, send)
        path, method = scope['path'], scope['method']
        if path == '/healthz' and method == 'GET':
            return await reply(200, 'ready')
        if values(b'host') != [self.host]:
            return await reply(400, 'invalid_host')
        if values(b'origin') not in ([], [self.origin]):
            return await reply(403, 'invalid_origin')
        if method != 'GET' or path not in READ_PATHS | SAMPLES:
            return await reply(403, 'public_demo_read_and_fixed_samples_only')
        if scope.get('raw_path', path.encode()) != path.encode():
            return await reply(403, 'canonical_path_required')
        query = scope.get('query_string', b'')
        if len(query) > 256 or (query and path != '/api/events'):
            return await reply(400, 'invalid_query')
        if values(b'transfer-encoding') or values(b'content-length') not in ([], [b'0']):
            return await reply(400, 'body_not_allowed')
        sample = path in SAMPLES
        if sample and (values(b'x-demo-client') != [b'public-demo'] or
                       values(b'sec-fetch-site') not in ([], [b'same-origin'])):
            return await reply(403, 'use_public_demo_console')
        if not self.quota(sample):
            return await reply(429, 'public_demo_limit', {'Retry-After': '60'})
        if path == '/':
            return await HTMLResponse(self.html, headers=SECURITY)(scope, receive, send)
        if path == '/assets/dashboard.js':
            return await Response(self.js, media_type='application/javascript', headers=SECURITY)(scope, receive, send)
        # Supply only fixed safe headers; never pass cookies, tokens, IPs or user data to inference.
        adapted = [(b'host', b'127.0.0.1')]
        if sample:
            adapted.append((b'x-demo-client', b'public-demo'))
        inner = dict(scope, headers=adapted, scheme='http', server=('127.0.0.1', 80))
        async def empty_body():
            return {'type': 'http.request', 'body': b'', 'more_body': False}
        return await self.app(inner, empty_body if sample else receive, send)


def build_app():
    hostname = os.environ.get('RENDER_EXTERNAL_HOSTNAME', '')
    directory = tempfile.TemporaryDirectory(prefix='api-gateway-public-')
    model, receipt = load_serving('business')
    app = create_app(model, Path(directory.name) / 'demo.sqlite3', 'lab-block')
    app.state.model_receipt = receipt
    return DemoBoundary(app, hostname, directory)
