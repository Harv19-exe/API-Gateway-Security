# VI: Bộ kiểm thử tự động của raw_pilot; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp numpy để sử dụng các kiểu/hàm cần thiết.
import numpy as np
from research.raw_pilot import clean, tokens, ep, metric

# VI: Ca kiểm thử: exclude chú thích nhãn and thay đổi theo phiên trường. Đối chiếu bằng các assert bên dưới.
def test_exclude_annotation_and_volatile_fields():
    # VI: Gọi clean và lưu kết quả vào r.
    r=clean({'method':'GET','url':'/item/2?q=sample','headers':{'Attack_Tag':'XSS','X-Attack-Tag':'XSS','Date':'sample','Host':'localhost','Accept':'text/plain'},'body':''})
    # VI: Xác minh điều kiện set(r['headers']) == {'accept'} and 'Attack_Tag' not in r; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert set(r['headers'])=={'accept'} and 'Attack_Tag' not in r
    # VI: Xác minh điều kiện 'sample' in tokens(r) and 'xss' not in tokens(r); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert 'sample' in tokens(r) and 'xss' not in tokens(r)

# VI: Ca kiểm thử: endpoint phân kiểu. Đối chiếu bằng các assert bên dưới.
def test_endpoint_typing():
    # VI: Khởi tạo cấu trúc dữ liệu a chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu b chứa các trường hoặc phần tử dùng bên dưới.
    a={'method':'GET','url':'/item/2'}; b={'method':'GET','url':'/item/3'}
    # VI: Xác minh điều kiện ep(a) == ep(b); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert ep(a)==ep(b)

# VI: Ca kiểm thử: chỉ số. Đối chiếu bằng các assert bên dưới.
def test_metric():
    # VI: Gọi metric và lưu kết quả vào m.
    m=metric(np.array([0,0,1,1]),np.array([False,True,True,False]),np.array(['','','LOG4J','LOG4J']))
    # VI: Xác minh điều kiện m['fpr'] == 0.5 and m['by_attack']['LOG4J']['recall'] == 0.5; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert m['fpr']==.5 and m['by_attack']['LOG4J']['recall']==.5
