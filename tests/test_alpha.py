# VI: Bộ kiểm thử tự động của alpha; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp TestClient từ fastapi.testclient để sử dụng các kiểu/hàm cần thiết.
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
    def score(self, row):
        # VI: Kiểm tra row['url'] == '/error' để chọn nhánh xử lý tương ứng.
        if row['url']=='/error': raise RuntimeError('sensitive details')
        # VI: Tính risk từ 0.95 if row['url'].startswith('/high') else 0.7 if row['url'].startswith('/medium') else 0.1.
        risk = .95 if row['url'].startswith('/high') else .7 if row['url'].startswith('/medium') else .1
        # VI: Trả (risk, {}) cho nơi gọi.
        return risk, {}

# VI: Ca kiểm thử: monitor. Đối chiếu bằng các assert bên dưới.
def test_monitor(tmp_path):
    # VI: Gọi create_app và lưu kết quả vào app. Gọi TestClient và lưu kết quả vào c.
    app=create_app(Model(),tmp_path/'db'); c=TestClient(app)
    # VI: Gọi c.get và lưu kết quả vào r. Xác minh điều kiện r.status_code == 200 and r.json()['recommendation'] == 'BLOCK' and (app.state.forwarded == 1); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    r=c.get('/gateway/high'); assert r.status_code==200 and r.json()['recommendation']=='BLOCK' and app.state.forwarded==1
    # VI: Xác minh điều kiện c.get('/api/events').json()['totals'] == {'ALLOW': 1}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert c.get('/api/events').json()['totals']=={'ALLOW':1}

# VI: Ca kiểm thử: lab-block. Đối chiếu bằng các assert bên dưới.
def test_lab(tmp_path):
    # VI: Gọi create_app và lưu kết quả vào app. Gọi TestClient và lưu kết quả vào c.
    app=create_app(Model(),tmp_path/'db','lab-block'); c=TestClient(app)
    # VI: Xác minh điều kiện c.get('/gateway/high').status_code == 403; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert c.get('/gateway/high').status_code==403
    # VI: Xác minh điều kiện c.get('/gateway/low').status_code == 200; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert c.get('/gateway/low').status_code==200
    # VI: Xác minh điều kiện app.state.forwarded == 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert app.state.forwarded==1
    # VI: Xác minh điều kiện c.get('/api/events').json()['totals'] == {'ALLOW': 1, 'BLOCK': 1}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert c.get('/api/events').json()['totals']=={'ALLOW':1,'BLOCK':1}

# VI: Ca kiểm thử: hành vi. Đối chiếu bằng các assert bên dưới.
def test_behavior(tmp_path):
    # VI: Gọi create_app và lưu kết quả vào app. Gọi TestClient và lưu kết quả vào c.
    app=create_app(Model(),tmp_path/'db','lab-block'); c=TestClient(app)
    # VI: Duyệt range(2) theo từng _; thực hiện khối bên dưới cho mỗi phần tử.
    for _ in range(2): assert c.get('/gateway/medium',headers={'x-demo-client':'a'}).status_code==200
    # VI: Gọi c.get và lưu kết quả vào a. Xác minh điều kiện a.status_code == 403 and (not a.json()['ml_alert']) and a.json()['behavior_alert']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    a=c.get('/gateway/medium',headers={'x-demo-client':'a'}); assert a.status_code==403 and not a.json()['ml_alert'] and a.json()['behavior_alert']
    # VI: Xác minh điều kiện c.get('/gateway/medium', headers={'x-demo-client': 'b'}).status_code == 200; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert c.get('/gateway/medium',headers={'x-demo-client':'b'}).status_code==200

# VI: Ca kiểm thử: riêng tư lưu bền. Đối chiếu bằng các assert bên dưới.
def test_privacy_persist(tmp_path):
    # VI: Tính p từ tmp_path / 'db'. Gọi TestClient và lưu kết quả vào c. Thực hiện c.post để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    p=tmp_path/'db'; c=TestClient(create_app(Model(),p)); c.post('/gateway/low?token=secret-value',headers={'Authorization':'private-secret','x-demo-client':'client-secret'},content='body-secret')
    # VI: Gọi TestClient và lưu kết quả vào c. Xác minh điều kiện c.get('/api/events').json()['totals'] == {'ALLOW': 1}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    c=TestClient(create_app(Model(),p)); assert c.get('/api/events').json()['totals']=={'ALLOW':1}
    # VI: Xác minh điều kiện all((s not in p.read_bytes() for s in [b'secret-value', b'private-secret', b'client-secret', b'body-secr…; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert all(s not in p.read_bytes() for s in [b'secret-value',b'private-secret',b'client-secret',b'body-secret'])

# VI: Ca kiểm thử: lỗi. Đối chiếu bằng các assert bên dưới.
def test_error(tmp_path):
    # VI: Gọi create_app và lưu kết quả vào app. Gọi TestClient và lưu kết quả vào c.
    app=create_app(Model(),tmp_path/'db'); c=TestClient(app)
    # VI: Gọi c.get và lưu kết quả vào r. Xác minh điều kiện r.status_code == 503 and app.state.forwarded == 0 and ('sensitive' not in r.text); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    r=c.get('/gateway/error'); assert r.status_code==503 and app.state.forwarded==0 and 'sensitive' not in r.text
    # VI: Xác minh điều kiện c.get('/api/events').json()['totals'] == {'ERROR': 1}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert c.get('/api/events').json()['totals']=={'ERROR':1}

# VI: Ca kiểm thử: giới hạn. Đối chiếu bằng các assert bên dưới.
def test_limit(tmp_path):
    # VI: Gọi create_app và lưu kết quả vào app. Gọi TestClient và lưu kết quả vào c.
    app=create_app(Model(),tmp_path/'db'); c=TestClient(app)
    # VI: Xác minh điều kiện c.post('/gateway/low', content='x' * 65537).status_code == 413; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert c.post('/gateway/low',content='x'*65537).status_code==413
    # VI: Xác minh điều kiện app.state.forwarded == 0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert app.state.forwarded==0

# VI: Ca kiểm thử: Dashboard. Đối chiếu bằng các assert bên dưới.
def test_dashboard(tmp_path):
    # VI: Gọi TestClient và lưu kết quả vào c. Xác minh điều kiện 'Security Events' in c.get('/').text; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    c=TestClient(create_app(Model(),tmp_path/'db')); assert 'Security Events' in c.get('/').text
