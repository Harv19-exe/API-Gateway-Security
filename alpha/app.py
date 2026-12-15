# VI: API Gateway FastAPI: kiểm tra giới hạn request, tính điểm Hybrid/CUSUM, thực thi policy, chuyển tiếp backend nghiệp vụ ASGI nội bộ và ghi SQLite.
"""Local-only alpha. Monitor by default; lab block must be explicitly enabled."""
import hashlib
import math
import sqlite3
import time
from collections import OrderedDict
from contextlib import closing
from pathlib import Path
from threading import Lock
from datetime import datetime, timezone
import httpx
from fastapi import FastAPI, Request, Query
from starlette.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from research.cusum_behavior import CUSUM
from alpha.metadata import VERSION, PRODUCT_VERSION
from alpha.business import BusinessStore, create_business
from typing import Literal
import asyncio
import re
import json


# VI: Tạo ứng dụng Gateway với model được truyền vào, SQLite và chế độ monitor/lab-block; khai báo các route và trạng thái cục bộ.
def create_app(model, db_path, mode='monitor', *, backend_app=None):
    # VI: Định danh theo artifact thực, không gán phiên bản CSIC cho profile nghiệp vụ.
    model_version=getattr(model,'meta',{}).get('version',VERSION)
    if mode not in ('monitor', 'lab-block'):
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('invalid mode')
    # VI: Xác định đường dẫn db_path.
    db_path = Path(db_path)
    # VI: Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # VI: Mở kết nối SQLite mới cho từng thao tác; dùng Row để truy cập cột theo tên.
    # VI: WAL + synchronous=NORMAL là chế độ an toàn được SQLite khuyến nghị cho WAL; khóa ghi trong tiến trình tránh SQLITE_BUSY backoff ở tải đồng thời.
    audit_write_lock = Lock()
    def db():
        conn = sqlite3.connect(db_path, timeout=10)
        # VI: Tính conn.row_factory từ sqlite3.Row.
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA synchronous=NORMAL')
        return conn
    with closing(db()) as conn, conn:
        # VI: Bật WAL để hỗ trợ đọc/ghi SQLite đồng thời; không thay thế cơ chế xử lý lỗi.
        conn.execute('PRAGMA journal_mode=WAL')
        # VI: Tạo bảng Security Event với điểm, quyết định đề xuất/thực thi, trạng thái backend và độ trễ.
        conn.execute('''CREATE TABLE IF NOT EXISTS security_events (
            id INTEGER PRIMARY KEY, timestamp TEXT, model TEXT, mode TEXT, method TEXT,
            route_hash TEXT, client_hash TEXT, risk REAL, threshold REAL, ml_alert INTEGER,
            behavior_score REAL, behavior_alert INTEGER, recommendation TEXT, action TEXT,
            backend_status INTEGER, latency_ms REAL, reason TEXT)''')
        # VI: Ý định forward chưa hoàn tất khi process dừng được giữ lại, không biến mất khỏi audit.
        conn.execute("UPDATE security_events SET action='ERROR', reason='recovery_incomplete' WHERE action='PENDING'")
        # VI: Migration bổ sung, bảo toàn toàn bộ event/đơn của phiên bản cũ.
        if 'diagnostics' not in {r[1] for r in conn.execute('PRAGMA table_info(security_events)')}:
            conn.execute('ALTER TABLE security_events ADD COLUMN diagnostics TEXT')
    # VI: Lưu trạng thái CUSUM theo client dạng có thứ tự để giới hạn bộ nhớ bằng loại bỏ phần tử cũ.
    states = OrderedDict()
    # VI: Tuần tự hóa truy cập model và trạng thái CUSUM giữa các request đồng thời.
    lock = Lock()
    # VI: Backend nghiệp vụ bền vững nằm trong cùng process, không có upstream Internet.
    store = BusinessStore(db_path.with_name(db_path.stem + '.business.sqlite3'))
    backend = create_business(store)
    # VI: Tạo ứng dụng Gateway công khai trên localhost với phiên bản Alpha.
    app = FastAPI(title='API Gateway Security', version=PRODUCT_VERSION,
                  docs_url=None, redoc_url=None)
    # VI: Đặt giá trị ban đầu/cấu hình app.state.forwarded = 0.
    app.state.forwarded = 0
    app.state.model_receipt = {}

    @app.middleware('http')
    async def local_boundary(request: Request, call_next):
        """Chặn DNS rebinding/cross-origin trong trình duyệt; không có CORS mở."""
        # VI: TestClient không mở socket; ngoại lệ testserver chỉ dành client trong process.
        test_client = request.client and request.client.host == 'testclient'
        # VI: Kiểm raw Host trước request.url để giảm rủi ro CVE-2026-48710 của Starlette cache 1.0.
        hosts=[value for key,value in request.scope['headers'] if key.lower()==b'host']
        allowed=rb'(localhost|127\.0\.0\.1|testserver)' if test_client else rb'(localhost|127\.0\.0\.1)'
        if len(hosts)!=1 or re.fullmatch(allowed+rb'(?::[0-9]{1,5})?',hosts[0].lower()) is None:
            return JSONResponse({'detail': 'localhost_only'}, status_code=400)
        if b':' in hosts[0] and not 1<=int(hosts[0].rsplit(b':',1)[1])<=65535:
            return JSONResponse({'detail':'invalid_host_port'},status_code=400)
        origin = request.headers.get('origin')
        if origin and origin != str(request.base_url).rstrip('/'):
            return JSONResponse({'detail': 'same_origin_required'}, status_code=403)
        response = await call_next(request)
        # VI: Chính sách tài nguyên chỉ dùng file cục bộ; không cho nhúng từ site khác.
        response.headers.update({
            'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer',
            'Cache-Control': 'no-store'})
        return response

    @app.exception_handler(sqlite3.Error)
    async def database_failure(request: Request, exc):
        """Trả lỗi an toàn khi đọc SQLite thất bại; không lộ đường dẫn hay câu SQL."""
        return JSONResponse({'action': 'ERROR', 'reason': 'database_unavailable'}, status_code=503)

    @app.get('/assets/{name}')
    def asset(name: str):
        """Chỉ phục vụ hai tài nguyên UI đã biết, ngăn đọc file tùy ý."""
        if name not in ('dashboard.css', 'dashboard.js'):
            return JSONResponse({'detail': 'not_found'}, status_code=404)
        return FileResponse(Path(__file__).with_name(name))

    @app.get('/api/status')
    def status():
        """Cung cấp cấu hình model thật và giới hạn vận hành, không gán metric lịch sử vào live."""
        try:
            with closing(db()) as conn:
                event_count=conn.execute('SELECT COUNT(*) FROM security_events').fetchone()[0]
            database=dict(status='ready',events=event_count)
        except sqlite3.Error:
            database=dict(status='error',events=None)
        return dict(status='ready' if database['status']=='ready' else 'degraded', database=database,
                    mode=mode, model=model_version, version=PRODUCT_VERSION,
                    threshold=model.threshold, behavior_drift=model.drift,
                    behavior_threshold=model.behavior_threshold,
                    behavior_scope=getattr(model,'meta',{}).get('behavior_scope','Synthetic calibration; chưa có trace hành vi thực'),
                    behavior_policy=getattr(model,'meta',{}).get('behavior_policy','lab-block'),
                    model_domain=getattr(model,'meta',{}).get('domain','csic'),
                    lab_evaluation=getattr(model,'meta',{}).get('lab_evaluation'),
                    backend='local ASGI business', forwarded_since_start=app.state.forwarded,
                    receipt=app.state.model_receipt, cusum_clients=len(states),
                    evaluation=getattr(model,'meta',{}).get('evaluation_summary'),
                    inference_backend='NumPy CPU / trained weights',
                    limits=dict(body_bytes=65536, url_characters=8192, clients=256),
                    model_scope='MRG prototype + FastText CBOW / cosine exact; không phải tái hiện paper',
                    restart_semantics='Sự kiện và đơn hàng bền vững; CUSUM và bộ đếm forward reset khi khởi động')

    @app.get('/api/behavior')
    def behavior_snapshot():
        """Trả điểm CUSUM thật trong RAM; xóa client hết hạn theo đồng hồ đơn điệu."""
        now=time.monotonic()
        with lock:
            expired=[key for key,value in states.items() if value.last_time is not None and now-value.last_time>value.max_gap]
            for key in expired:del states[key]
            rows=[dict(client_hash=key,score=float(value.score),threshold=float(value.threshold),
                       alert=bool(value.score>value.threshold),age_seconds=now-value.last_time)
                  for key,value in reversed(states.items())]
        return dict(clients=rows,scope='In-memory client lab context; reset after 60s inactivity/restart',
                    expired_now=len(expired),drift=model.drift,threshold=model.behavior_threshold)

    @app.post('/api/mode')
    async def change_mode(request: Request):
        """Đổi policy trong lab bằng JSON same-origin, model và ngưỡng giữ nguyên."""
        nonlocal mode
        if request.headers.get('content-type', '').split(';')[0] != 'application/json':
            return JSONResponse({'detail': 'json_required'}, status_code=415)
        # VI: Giới hạn body trước parse để không đọc không giới hạn qua endpoint quản trị.
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > 128:
                return JSONResponse({'detail': 'body_limit'}, status_code=413)
        import json
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeError):
            return JSONResponse({'detail': 'invalid_json'}, status_code=400)
        if not isinstance(body, dict) or set(body) != {'mode'} or body['mode'] not in ('monitor', 'lab-block'):
            return JSONResponse({'detail': 'invalid_mode'}, status_code=422)
        mode = body['mode']
        return {'mode': mode, 'scope': 'localhost lab only'}

    @app.get('/api/backend')
    def backend_snapshot():
        """Cho phép quan sát nghiệp vụ; mọi thay đổi phải đi qua Gateway."""
        return store.snapshot()

    # VI: Đọc giao diện HTML đi kèm module và trả về cho trình duyệt.
    @app.get('/', response_class=HTMLResponse)
    def dashboard():
        return Path(__file__).with_name('index.html').read_text(encoding='utf-8')

    # VI: Lấy sự kiện gần nhất cùng tổng số theo action trong một lần đọc database.
    @app.get('/api/events')
    def events(action: Literal['ALLOW', 'BLOCK', 'ERROR', 'PENDING'] | None = None,
               alert: Literal['ml', 'behavior', 'any'] | None = None,
               limit: int = Query(100, ge=1, le=100), offset: int = Query(0, ge=0),
               client: str = Query('', max_length=64, pattern='^[0-9a-f]*$')):
        """Lọc/phân trang bằng tham số SQL; tổng live độc lập với bộ lọc."""
        clauses, values = [], []
        if action:
            clauses.append('action=?'); values.append(action)
        if alert:
            clauses.append({'ml': 'ml_alert=1', 'behavior': 'behavior_alert=1',
                            'any': '(ml_alert=1 OR behavior_alert=1)'}[alert])
        if client:
            clauses.append('client_hash LIKE ?'); values.append(client + '%')
        where = ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        with closing(db()) as conn:
            conn.execute('BEGIN')
            rows = conn.execute('SELECT * FROM security_events' + where + ' ORDER BY id DESC LIMIT ? OFFSET ?',
                                (*values, limit, offset)).fetchall()
            matched = conn.execute('SELECT COUNT(*) FROM security_events' + where, values).fetchone()[0]
            counts = conn.execute('SELECT action, COUNT(*) n FROM security_events GROUP BY action').fetchall()
            summary = dict(conn.execute('''SELECT count(*) AS requests,
                coalesce(sum(ml_alert),0) AS ml_alerts, coalesce(sum(behavior_alert),0) AS behavior_alerts,
                coalesce(sum(recommendation='BLOCK'),0) AS block_recommendations,
                avg(latency_ms) AS latency_avg_ms, max(latency_ms) AS latency_max_ms,
                avg(risk) AS risk_avg FROM security_events''').fetchone())
            trend = [dict(x) for x in conn.execute('''SELECT substr(timestamp,1,16) AS minute_utc,
                count(*) AS requests, sum(action='BLOCK') AS blocked,
                sum(ml_alert=1 OR behavior_alert=1) AS alerts FROM security_events
                GROUP BY substr(timestamp,1,16) ORDER BY minute_utc DESC LIMIT 12''')][::-1]
        return {'mode': mode, 'model': model_version, 'events': [dict(x) for x in rows],
                'totals': {x['action']: x['n'] for x in counts}, 'summary': summary,
                'trend': trend, 'matched': matched, 'limit': limit, 'offset': offset}

    # VI: Ghi sự kiện và latency vào SQLite bằng tham số SQL; trả mã sự kiện đã lưu, không lưu payload thô.
    def save_event(*, started, method, route, key, risk=None, ml=False, bs=None, ba=False,
                   recommendation='BLOCK', action='BLOCK', backend_status=None, reason, event_mode=None, event_id=None,diagnostics=None):
        diag_json = json.dumps(diagnostics)
        with closing(db()) as conn:
            with audit_write_lock, conn:
                if event_id is not None:
                    # VI: Hoàn tất cùng event ID đã ghi trước forwarding, không tạo bản ghi trùng.
                    conn.execute('''UPDATE security_events SET risk=?,ml_alert=?,behavior_score=?,
                        behavior_alert=?,recommendation=?,action=?,backend_status=?,latency_ms=?,reason=?,diagnostics=? WHERE id=?''',
                        (risk,int(ml),bs,int(ba),recommendation,action,backend_status,
                         (time.perf_counter()-started)*1000,reason,diag_json,event_id))
                    return event_id
                cur = conn.execute("INSERT INTO security_events(timestamp,model,mode,method,route_hash,client_hash,risk,threshold,ml_alert,behavior_score,behavior_alert,recommendation,action,backend_status,latency_ms,reason,diagnostics) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (datetime.now(timezone.utc).isoformat(), model_version, event_mode or mode, method, route, key, risk, model.threshold, int(ml), bs, int(ba), recommendation, action, backend_status, (time.perf_counter()-started)*1000, reason, diag_json))
                return cur.lastrowid

    # VI: Khóa truy cập mô hình và trạng thái, xác thực risk, cập nhật CUSUM riêng theo client và trả hai cờ cảnh báo.
    def assess(row, key):
        # Serialize model/state access, but do not block the ASGI event loop.
        with lock:
            # VI: Context hết hạn không được tái dùng dù client khác vừa hoạt động.
            now=time.monotonic()
            for old in [name for name,value in states.items() if value.last_time is not None and now-value.last_time>value.max_gap]:
                del states[old]
            # VI: Tính risk Hybrid; bỏ điểm chi tiết ở bước quyết định này.
            diagnostics=model.explain(row) if hasattr(model,'explain') else None
            risk=diagnostics['fused'] if diagnostics else model.score(row)[0]
            if not math.isfinite(risk) or not 0 <= risk <= 1:
                # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
                raise ValueError('invalid score')
            # VI: Cảnh báo ML chỉ bật nếu risk lớn hơn ngưỡng đã hiệu chỉnh.
            ml = risk > model.threshold
            if key not in states:
                # VI: Giới hạn 256 client; bỏ trạng thái ít được dùng gần đây trước khi thêm client mới.
                if len(states) >= 256:
                    states.popitem(last=False)
                # VI: Tạo trạng thái hành vi riêng, sử dụng drift và ngưỡng của model.
                states[key] = CUSUM(model.drift, model.behavior_threshold)
            # VI: Lấy phần dữ liệu states[key] đưa vào state.
            state = states[key]
            # VI: Đánh dấu client vừa hoạt động để quản lý trạng thái theo thứ tự sử dụng.
            states.move_to_end(key)
            # VI: Cập nhật CUSUM bằng risk và đồng hồ đơn điệu; lưu cờ cảnh báo hành vi.
            ba = bool(state.update(risk, time.monotonic()))
            return float(risk), ml, float(state.score), ba,diagnostics

    # VI: Nhận HTTP, giới hạn đầu vào, trích request, đánh giá ML/CUSUM, áp policy, chuyển tiếp backend nội bộ và ghi sự kiện.
    @app.api_route('/gateway/{path:path}', methods=['GET','POST','PUT','PATCH','DELETE','HEAD','OPTIONS'])
    async def gateway(path: str, request: Request):
        # VI: Ghi mốc bắt đầu để đo latency toàn bộ luồng.
        started = time.perf_counter()
        # VI: Chốt policy tại thời điểm nhận để đổi mode không làm lệch sự kiện đang xử lý.
        request_mode = mode
        # VI: Lấy định danh client demo từ header, không phải cơ chế xác thực.
        client = request.headers.get('x-demo-client', 'local')
        # VI: Băm định danh client trước khi dùng làm khóa và lưu audit.
        key = hashlib.sha256(client.encode()).hexdigest()
        # VI: Băm đường dẫn để tránh lưu URL thô trong Security Event.
        route = hashlib.sha256(request.scope.get('raw_path', b'').split(b'?',1)[0].removeprefix(b'/gateway') or b'/').hexdigest()
        # VI: Ghi sự kiện từ chối trước bước AI; nếu audit không khả dụng thì trả lỗi 503.
        async def reject(status, reason):
            # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
            try:
                # VI: Ghi Security Event ngoài event loop; nếu lỗi SQLite thì trả audit_unavailable.
                eid = await run_in_threadpool(save_event, started=started, method=request.method, route=route, key=key, reason=reason, event_mode=request_mode)
            except sqlite3.Error:
                return JSONResponse({'action':'ERROR','reason':'audit_unavailable'}, status_code=503)
            return JSONResponse({'event_id':eid,'mode':request_mode,'action':'BLOCK',
                'recommendation':'BLOCK','reason':reason,'decision_source':'validation_rule',
                'risk':None,'backend_status':None}, status_code=status)
        # VI: Từ chối client demo không phải ASCII hoặc vượt giới hạn 64 ký tự.
        if not client.isascii() or not 1 <= len(client) <= 64:
            return await reject(400, 'invalid_demo_client')
        # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
        try:
            raw_path = request.scope.get('raw_path', b'').decode('ascii', 'strict')
            query = request.scope['query_string'].decode('ascii', 'strict')
        except UnicodeError:
            return await reject(400, 'invalid_url_encoding')
        # VI: Tính target từ raw_path.removeprefix('/gateway') or '/'.
        target = raw_path.removeprefix('/gateway') or '/'
        # VI: Giới hạn URL ở 8192 ký tự để giảm rủi ro đầu vào quá lớn.
        if len(target)+len(query)>8192:
            return await reject(414, 'url_limit')
        # VI: Dùng bộ đệm byte để thu body theo luồng, chưa đưa dữ liệu vào model.
        body = bytearray()
        async for chunk in request.stream():
            # VI: Giới hạn body ở 65536 byte, từ chối ngay khi vượt ngưỡng.
            if len(body)+len(chunk)>65536:
                return await reject(413, 'body_limit')
            # VI: Nối chunk hợp lệ vào bộ đệm.
            body.extend(chunk)
        # VI: Tính url từ target + ('?' + query if query else '').
        url = target + ('?' + query if query else '')
        # VI: Chuẩn hóa tên header về chữ thường và bỏ header định danh demo khỏi đầu vào ML.
        headers = {k.lower():v for k,v in request.headers.items() if k.lower() != 'x-demo-client'}
        # VI: Đóng gói method, URL, header và body thành định dạng model nhận.
        row = {'method': request.method, 'url': url, 'headers':headers, 'body':bytes(body).decode('latin-1')}
        # VI: Băm định danh client trước khi dùng làm khóa và lưu audit.
        key = hashlib.sha256(client.encode()).hexdigest()
        # VI: Băm đường dẫn để tránh lưu URL thô trong Security Event.
        route = hashlib.sha256(target.encode()).hexdigest()
        # VI: Đặt giá trị ban đầu/cấu hình risk, bs = None.
        risk = bs = None
        # VI: Đặt giá trị ban đầu/cấu hình ml, ba = False.
        ml = ba = False
        # VI: Đặt giá trị ban đầu/cấu hình recommendation, action = 'ERROR'.
        recommendation = action = 'ERROR'
        # VI: Đặt giá trị ban đầu/cấu hình reason = 'model_error'.
        reason = 'model_error'
        # VI: Đặt giá trị ban đầu/cấu hình backend_status = None.
        backend_status = None
        pending_event_id = None
        diagnostics=None
        # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
        try:
            # VI: Đưa suy luận và cập nhật CUSUM sang threadpool để không chặn event loop.
            risk, ml, bs, ba,diagnostics = await run_in_threadpool(assess, row, key)
            # VI: Đề xuất BLOCK nếu ML hoặc CUSUM cảnh báo; ngược lại đề xuất ALLOW.
            behavior_blocks=getattr(model,'meta',{}).get('behavior_policy')!='alert-only'
            recommendation = 'BLOCK' if ml or (ba and behavior_blocks) else 'ALLOW'
            # VI: Lab-block thực thi đề xuất; monitor chỉ ghi cảnh báo và vẫn ALLOW.
            action = recommendation if request_mode == 'lab-block' else 'ALLOW'
            # VI: Ghi rõ nguồn cảnh báo: ML, hành vi, cả hai hoặc normal.
            reason = 'ml+behavior' if ml and ba else 'ml' if ml else 'behavior' if ba else 'normal'
        except Exception:
            # Do not expose raw data or exception internals in response/audit.
            # VI: Đặt giá trị ban đầu/cấu hình risk = None.
            risk = None
        # VI: Chỉ chuyển tiếp request được phép; request BLOCK/ERROR không đi vào backend.
        if action == 'ALLOW':
            # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
            try:
                # VI: Kiểm tra khả năng audit trước thao tác nghiệp vụ để tránh ghi khi DB đã hỏng.
                # VI: Phải ghi được ý định trước side effect; kiểm tra SELECT đơn thuần không đủ.
                pending_event_id = await run_in_threadpool(save_event,started=started,
                    method=request.method,route=route,key=key,risk=risk,ml=ml,bs=bs,ba=ba,
                    recommendation=recommendation,action='PENDING',reason='forward_started',event_mode=request_mode,diagnostics=diagnostics)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=backend if backend_app is None else backend_app), base_url='http://local-business') as upstream:
                    # Fixed mock target; do not forward client authorization or cookies.
                    # VI: Cố định đích mock nội bộ; không lấy host bên ngoài từ đầu vào.
                    fixed_url = httpx.URL('http://local-business').copy_with(raw_path=url.encode('ascii'))
                    # VI: Chỉ chuyển tiếp Content-Type, không chuyển cookie hay authorization.
                    safe_headers = {k:v for k,v in headers.items() if k == 'content-type'}
                    # VI: Gửi HTTP qua ASGI transport tới backend nội bộ.
                    # VI: wait_for áp timeout thật cho ASGI, không dựa timeout socket của httpx.
                    app.state.forwarded += 1
                    res = await asyncio.wait_for(upstream.request(request.method, fixed_url,
                        content=bytes(body), headers=safe_headers), timeout=3)
                    # VI: Tính backend_status từ res.status_code.
                    backend_status = res.status_code
                    # VI: Backend trả 5xx thì đánh dấu ERROR thay vì báo ALLOW thành công.
                    if backend_status >= 500:
                        # VI: Khởi tạo cấu trúc dữ liệu (action, reason) chứa các trường hoặc phần tử dùng bên dưới.
                        action, reason = 'ERROR', 'backend_error'
            except Exception:
                # VI: Khởi tạo cấu trúc dữ liệu (action, reason) chứa các trường hoặc phần tử dùng bên dưới.
                action, reason = 'ERROR', 'backend_error'
        # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
        try:
            # VI: Ghi Security Event ngoài event loop; nếu lỗi SQLite thì trả audit_unavailable.
            eid = await run_in_threadpool(save_event, started=started, method=request.method, route=route, key=key, risk=risk, ml=ml, bs=bs, ba=ba, recommendation=recommendation, action=action, backend_status=backend_status, reason=reason, event_mode=request_mode,event_id=pending_event_id,diagnostics=diagnostics)
        except sqlite3.Error:
            # A previously forwarded request cannot be rolled back. Do not claim an audit event exists.
            return JSONResponse({'action':'ERROR','reason':'audit_unavailable'},status_code=503)
        # VI: Trả JSON quyết định: 403 nếu BLOCK, 503 nếu ERROR, 200 nếu ALLOW.
        # VI: Chỉ trả dữ liệu nghiệp vụ đã qua schema; không phản chiếu payload/lỗi backend tùy ý.
        result = {'event_id':eid,'mode':request_mode,'risk':risk,'threshold':model.threshold,
                  'ml_alert':ml,'behavior_alert':ba,'behavior_score':bs,
                  'recommendation':recommendation,'action':action,'backend_status':backend_status,
                  'reason':reason, 'diagnostics':diagnostics, 'latency_ms':(time.perf_counter()-started)*1000}
        if action == 'ALLOW' and backend_app is None and backend_status is not None and backend_status < 400:
            result['backend_data'] = res.json()
        return JSONResponse(result, status_code=403 if action=='BLOCK' else 503 if action=='ERROR' else 200)
    return app
