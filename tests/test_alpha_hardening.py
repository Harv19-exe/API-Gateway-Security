# VI: Bộ kiểm thử tự động của alpha_hardening; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp sqlite3 để sử dụng các kiểu/hàm cần thiết.
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from alpha.app import create_app

# VI: Model giả lập cho unit test để kiểm tra luồng mà không huấn luyện mô hình thật.
class Model:
    # VI: Đặt giá trị ban đầu/cấu hình threshold = 0.9.
    threshold=.9
    # VI: Đặt giá trị ban đầu/cấu hình drift = 0.25.
    drift=.25
    # VI: Đặt giá trị ban đầu/cấu hình behavior_threshold = 1.2.
    behavior_threshold=1.2
    # VI: Tính điểm cho request/nhóm request theo mô hình đã học; không huấn luyện lại bằng request đang đánh giá.
    def score(self,row):
        # VI: Trả (0.95 if row['url'].startswith('/high') else 0.1, {}) cho nơi gọi.
        return (.95 if row['url'].startswith('/high') else .1), {}

# VI: Ca kiểm thử: request bị từ chối được ghi audit. Đối chiếu bằng các assert bên dưới.
def test_rejections_audited(tmp_path):
    # VI: Gọi create_app và lưu kết quả vào app. Gọi TestClient và lưu kết quả vào c.
    app=create_app(Model(),tmp_path/'db'); c=TestClient(app)
    # VI: Khởi tạo cấu trúc dữ liệu rs chứa các trường hoặc phần tử dùng bên dưới.
    rs=[c.get('/gateway/low',headers={'x-demo-client':'x'*65}),c.post('/gateway/low',content='a'*65537),c.get('/gateway/low?q='+'a'*8192)]
    # VI: Xác minh điều kiện [r.status_code for r in rs] == [400, 413, 414]; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert [r.status_code for r in rs]==[400,413,414]
    # VI: Xác minh điều kiện len({r.json()['event_id'] for r in rs}) == 3; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert len({r.json()['event_id'] for r in rs})==3
    # VI: Gọi c.get('/api/events').json và lưu kết quả vào d.
    d=c.get('/api/events').json()
    # VI: Xác minh điều kiện d['totals'] == {'BLOCK': 3} and app.state.forwarded == 0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert d['totals']=={'BLOCK':3} and app.state.forwarded==0
    # VI: Xác minh điều kiện {r['reason'] for r in d['events']} == {'invalid_demo_client', 'body_limit', 'url_limit'}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert {r['reason'] for r in d['events']}=={'invalid_demo_client','body_limit','url_limit'}
    # VI: Xác minh điều kiện all((r['risk'] is None and r['backend_status'] is None for r in d['events'])); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert all(r['risk'] is None and r['backend_status'] is None for r in d['events'])

# VI: Ca kiểm thử: backend lỗi được ghi audit. Đối chiếu bằng các assert bên dưới.
def test_upstream_failure_audited(tmp_path):
    # VI: Gọi FastAPI và lưu kết quả vào upstream.
    upstream=FastAPI()
    # VI: Xử lý bước failed với các đối số khai báo; kết quả được dùng trong quy trình của module.
    @upstream.get('/low')
    def failed(): return JSONResponse({'internal':'not for client'},status_code=500)
    # VI: Gọi TestClient và lưu kết quả vào c.
    c=TestClient(create_app(Model(),tmp_path/'db',backend_app=upstream))
    # VI: Gọi c.get và lưu kết quả vào r. Xác minh điều kiện r.status_code == 503; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    r=c.get('/gateway/low'); assert r.status_code==503
    # VI: Xác minh điều kiện r.json()['reason'] == 'backend_error' and r.json()['backend_status'] == 500; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert r.json()['reason']=='backend_error' and r.json()['backend_status']==500
    # VI: Xác minh điều kiện 'not for client' not in r.text; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert 'not for client' not in r.text
    # VI: Xác minh điều kiện c.get('/api/events').json()['totals'] == {'ERROR': 1}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert c.get('/api/events').json()['totals']=={'ERROR':1}

# VI: Ca kiểm thử: database lỗi tường minh. Đối chiếu bằng các assert bên dưới.
def test_db_error_explicit(tmp_path):
    # VI: Tính p từ tmp_path / 'db'. Gọi create_app và lưu kết quả vào app. Gọi TestClient và lưu kết quả vào c.
    p=tmp_path/'db'; app=create_app(Model(),p); c=TestClient(app)
    # VI: Quản lý tài nguyên/ngữ cảnh sqlite3.connect(p); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with sqlite3.connect(p) as db: db.execute('DROP TABLE security_events')
    # VI: Gọi c.get và lưu kết quả vào r.
    r=c.get('/gateway/high',headers={'x-demo-client':'x'*65})
    # VI: Xác minh điều kiện r.status_code == 503 and r.json() == {'action': 'ERROR', 'reason': 'audit_unavailable'}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert r.status_code==503 and r.json()=={'action':'ERROR','reason':'audit_unavailable'}
    # VI: Xác minh điều kiện app.state.forwarded == 0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert app.state.forwarded==0

# VI: Ca kiểm thử: đồng thời sự kiện. Đối chiếu bằng các assert bên dưới.
def test_concurrent_events(tmp_path):
    # VI: Gọi create_app và lưu kết quả vào app.
    app=create_app(Model(),tmp_path/'db','lab-block')
    # VI: Quản lý tài nguyên/ngữ cảnh TestClient(app); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with TestClient(app) as c:
        # VI: Thực hiện một lượt gọi HTTP hoặc thao tác kiểm thử.
        def call(i):
            # VI: Trả c.get('/gateway/' + ('high' if i % 2 else 'low'), headers={'x-demo-client': f'id-{i}'}).json() cho nơi gọi.
            return c.get('/gateway/'+('high' if i%2 else 'low'),headers={'x-demo-client':f'id-{i}'}).json()
        # VI: Quản lý tài nguyên/ngữ cảnh ThreadPoolExecutor(max_workers=8); tự kết thúc ngữ cảnh khi ra khỏi khối.
        with ThreadPoolExecutor(max_workers=8) as pool: rows=list(pool.map(call,range(48)))
        # VI: Xác minh điều kiện len({r['event_id'] for r in rows}) == 48; nếu sai, dừng kiểm thử hoặc thí nghiệm.
        assert len({r['event_id'] for r in rows})==48
        # VI: Xác minh điều kiện c.get('/api/events').json()['totals'] == {'ALLOW': 24, 'BLOCK': 24}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
        assert c.get('/api/events').json()['totals']=={'ALLOW':24,'BLOCK':24}
        # VI: Xác minh điều kiện app.state.forwarded == 24; nếu sai, dừng kiểm thử hoặc thí nghiệm.
        assert app.state.forwarded==24
