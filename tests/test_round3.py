# VI: Bộ kiểm thử tự động của round3; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp flatten, ep, fixtures, Retrieval từ research.round3_hybrid để sử dụng các kiểu/hàm cần thiết.
from research.round3_hybrid import flatten,ep,fixtures,Retrieval
import numpy as np

# VI: Ca kiểm thử: lồng nhau JSON. Đối chiếu bằng các assert bên dưới.
def test_nested_json():
    # VI: Xác minh điều kiện 'key_color' in flatten('{"outer":"{\\"color\\":\\"blue\\"}"}'); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert 'key_color' in flatten('{"outer":"{\\"color\\":\\"blue\\"}"}')

# VI: Ca kiểm thử: độ sâu giới hạn. Đối chiếu bằng các assert bên dưới.
def test_depth_limit():
    # VI: Đặt giá trị ban đầu/cấu hình x = 'leaf'.
    x='leaf'
    # VI: Duyệt range(12) theo từng _; thực hiện khối bên dưới cho mỗi phần tử.
    for _ in range(12):x=[x]
    # VI: Xác minh điều kiện flatten(x) == ['depth_limit']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert flatten(x)==['depth_limit']

# VI: Ca kiểm thử: fixture phân vùng. Đối chiếu bằng các assert bên dưới.
def test_fixture_partitions():
    # VI: Gọi fixtures và lưu kết quả vào (tr, va, te). Tạo sets bằng cách duyệt và biến đổi dữ liệu đầu vào theo biểu thức. Xác minh điều kiện all((not sets[i] & sets[j] for i, j in [(0, 1), (0, 2), (1, 2)])); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    tr,va,te=fixtures();sets=[{r['url'] for r in p} for p in (tr,va,[r for _,r,_ in te])];assert all(not sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)])
    # VI: Xác minh điều kiện len(te) == 320 and sum((y for _, _, y in te)) == 192; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert len(te)==320 and sum(y for _,_,y in te)==192

# VI: Ca kiểm thử: endpoint chuẩn hóa. Đối chiếu bằng các assert bên dưới.
def test_endpoint_normalization():
    # VI: Xác minh điều kiện ep({'method': 'POST', 'url': '/orders/123?page=1'}) == ('POST', '/orders/{id}'); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert ep({'method':'POST','url':'/orders/123?page=1'})==('POST','/orders/{id}')

# VI: Ca kiểm thử: gần đúng truy hồi. Đối chiếu bằng các assert bên dưới.
def test_approx_retrieval():
    # VI: Gọi fixtures và lưu kết quả vào (tr, va, te). Gọi Retrieval và lưu kết quả vào m. Thực hiện m.fit để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại. Xác minh điều kiện m.detect(te[128][1]); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    tr,va,te=fixtures();m=Retrieval(False);m.fit(tr,va);assert m.detect(te[128][1]);r=te[0][1];assert np.isfinite(m.score(r));assert m.score(r)<=1.2*m.score(r,0)+1e-8
