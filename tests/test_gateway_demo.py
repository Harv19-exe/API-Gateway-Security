# VI: Bộ kiểm thử tự động của gateway_demo; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp Path từ pathlib để sử dụng các kiểu/hàm cần thiết.
from pathlib import Path
import sqlite3
import pytest
from fastapi.testclient import TestClient
from gateway_demo import app as m

# VI: Tạo HTTP test client phục vụ kiểm thử.
@pytest.fixture
def client(tmp_path,monkeypatch):
    # VI: Thực hiện monkeypatch.setattr để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại. Thực hiện m.init_db để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    monkeypatch.setattr(m,'DB',tmp_path/'events.sqlite3'); m.init_db()
    # VI: Trả TestClient(m.app) cho nơi gọi.
    return TestClient(m.app)

# VI: Ca kiểm thử: Dashboard. Đối chiếu bằng các assert bên dưới.
def test_dashboard(client):
    # VI: Xác minh điều kiện client.get('/').status_code == 200; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert client.get('/').status_code==200
    # VI: Xác minh điều kiện set(client.get('/api/metrics').json()) == {'S0', 'S1'}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert set(client.get('/api/metrics').json())=={'S0','S1'}

# VI: Ca kiểm thử: replay cả hai action and log. Đối chiếu bằng các assert bên dưới.
def test_replay_both_actions_and_logs(client):
    # VI: Gọi set và lưu kết quả vào actions.
    actions=set()
    # VI: Duyệt ('normal', 'SQL Injection') theo từng category; thực hiện khối bên dưới cho mỗi phần tử.
    for category in ('normal','SQL Injection'):
        # VI: Gọi client.get('/api/samples', params={'category': category}).json và lưu kết quả vào rows.
        rows=client.get('/api/samples',params={'category':category}).json()
        # VI: Xác minh điều kiện len(rows) == 12; nếu sai, dừng kiểm thử hoặc thí nghiệm.
        assert len(rows)==12
        # VI: Duyệt rows theo từng row; thực hiện khối bên dưới cho mỗi phần tử.
        for row in rows:
            # VI: Gọi client.post và lưu kết quả vào res.
            res=client.post('/api/replay',json={'row_id':row['row_id'],'model':'S1'})
            # VI: Gọi res.json và lưu kết quả vào r. Bổ sung dữ liệu vào cấu trúc bằng actions.add. Xác minh điều kiện (res.status_code == 403) == (r['action'] == 'BLOCK'); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            r=res.json();actions.add(r['action']);assert (res.status_code==403)==(r['action']=='BLOCK')
            # VI: Xác minh điều kiện r['mock_backend_called'] == (r['action'] == 'ALLOW'); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert r['mock_backend_called']==(r['action']=='ALLOW')
            # VI: Xác minh điều kiện r['expected'] == row['label']; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện 0 <= r['score'] <= 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert r['expected']==row['label'];assert 0<=r['score']<=1
    # VI: Xác minh điều kiện actions == {'ALLOW', 'BLOCK'}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert actions=={'ALLOW','BLOCK'}
    # VI: Gọi client.get('/api/events').json và lưu kết quả vào events. Xác minh điều kiện len(events['events']) == 24; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    events=client.get('/api/events').json();assert len(events['events'])==24
    # VI: Xác minh điều kiện sum(events['totals'].values()) == 24; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert sum(events['totals'].values())==24

# VI: Ca kiểm thử: từ chối không test dòng. Đối chiếu bằng các assert bên dưới.
def test_reject_non_test_row(client):
    # VI: Xác minh điều kiện client.post('/api/replay', json={'row_id': m.SPLIT['split_indices']['train'][0]}).status_code == 400; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert client.post('/api/replay',json={'row_id':m.SPLIT['split_indices']['train'][0]}).status_code==400
    # VI: Xác minh điều kiện client.post('/api/replay', json={'row_id': -1}).status_code == 422; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert client.post('/api/replay',json={'row_id':-1}).status_code==422

# VI: Ca kiểm thử: trực tiếp HTTP. Đối chiếu bằng các assert bên dưới.
def test_live_http(client):
    # VI: Gọi client.get và lưu kết quả vào r. Gọi r.json và lưu kết quả vào d.
    r=client.get('/gateway/orders/123?model=S0');d=r.json()
    # VI: Xác minh điều kiện r.status_code in (200, 403); nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện d['mode'] == 'local HTTP mock backend'; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện d['expected'] is None; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert r.status_code in (200,403);assert d['mode']=='local HTTP mock backend';assert d['expected'] is None
    # VI: Xác minh điều kiện d['features']['endpoint_category'] == 'orders'; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện d['features']['query_param_count'] == 0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert d['features']['endpoint_category']=='orders';assert d['features']['query_param_count']==0
    # VI: Xác minh điều kiện ('backend' in d) == (r.status_code == 200); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert ('backend' in d)==(r.status_code==200)

# VI: Ca kiểm thử: giới hạn and mô hình. Đối chiếu bằng các assert bên dưới.
def test_limit_and_model(client):
    # VI: Xác minh điều kiện client.post('/gateway/orders', content='a' * 65537).status_code == 413; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert client.post('/gateway/orders',content='a'*65537).status_code==413
    # VI: Xác minh điều kiện client.get('/gateway/orders?model=unknown').status_code == 400; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert client.get('/gateway/orders?model=unknown').status_code==400

# VI: Ca kiểm thử: khởi động lại lưu bền. Đối chiếu bằng các assert bên dưới.
def test_restart_persistence(client):
    # VI: Thực hiện client.get để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại. Thực hiện m.init_db để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại. Xác minh điều kiện len(client.get('/api/events').json()['events']) == 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    client.get('/gateway/orders');m.init_db();assert len(client.get('/api/events').json()['events'])==1

# VI: Ca kiểm thử: mô phỏng backend chỉ ALLOW. Đối chiếu bằng các assert bên dưới.
def test_mock_backend_only_allow(client,monkeypatch):
    # VI: Khởi tạo cấu trúc dữ liệu calls chứa các trường hoặc phần tử dùng bên dưới.
    calls=[]
    # VI: Thực hiện monkeypatch.setattr để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    monkeypatch.setattr(m,'mock_backend',lambda endpoint: calls.append(endpoint) or {'status':'mock'})
    # VI: Duyệt ('normal', 'SQL Injection') theo từng category; thực hiện khối bên dưới cho mỗi phần tử.
    for category in ('normal','SQL Injection'):
        # VI: Lấy phần dữ liệu client.get('/api/samples', params={'category': category}).json()[0] đưa vào row.
        row=client.get('/api/samples',params={'category':category}).json()[0]
        # VI: Gọi len và lưu kết quả vào prior. Gọi client.post('/api/replay', json={'row_id': row['row_id'], 'model': 'S1'}).json và lưu kết quả vào r.
        prior=len(calls);r=client.post('/api/replay',json={'row_id':row['row_id'],'model':'S1'}).json()
        # VI: Xác minh điều kiện len(calls) - prior == int(r['action'] == 'ALLOW'); nếu sai, dừng kiểm thử hoặc thí nghiệm.
        assert len(calls)-prior==int(r['action']=='ALLOW')
