# VI: Bộ kiểm thử tự động của refinement; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp numpy để sử dụng các kiểu/hàm cần thiết.
import numpy as np
import pytest
from research.refine_hybrid import SoftStructure, normalize_text, payload, fingerprint, choose_threshold

# VI: Tạo hoặc xử lý dữ liệu trung gian cho quy trình/ca kiểm thử này.
def request(url='/orders/1?page=1',method='GET',headers=None,body=''):
    # VI: Trả {'method': method, 'url': url, 'headers': headers or {}, 'body': body} cho nơi gọi.
    return {'method':method,'url':url,'headers':headers or {},'body':body}

# VI: Ca kiểm thử: mềm cấu trúc đã gặp and mới. Đối chiếu bằng các assert bên dưới.
def test_soft_structure_known_and_novel():
    # VI: Học hoặc biến đổi dữ liệu bằng SoftStructure().fit; lưu kết quả vào m.
    m=SoftStructure().fit([request(),request('/orders/2?page=2')])
    # VI: Tính dự đoán/điểm bằng m.score; lưu vào known. Tính dự đoán/điểm bằng m.score; lưu vào unknown.
    known=m.score(request('/orders/3?page=4')); unknown=m.score(request('/unseen/3?other=4'))
    # VI: Xác minh điều kiện known[:3] == [0.0, 0.0, 0.0] and unknown[0] == 1 and (unknown[1] > 0) and (unknown[2] == 1); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert known[:3]==[0.,0.,0.] and unknown[0]==1 and unknown[1]>0 and unknown[2]==1
    # VI: Xác minh điều kiện m.score(request(method='POST'))[-1] == 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert m.score(request(method='POST'))[-1]==1

# VI: Ca kiểm thử: chuẩn hóa có giới hạn and sai định dạng. Đối chiếu bằng các assert bên dưới.
def test_normalization_bounded_and_malformed():
    # VI: Xác minh điều kiện 'hello world' in normalize_text('hello%2520world', True); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert 'hello world' in normalize_text('hello%2520world',True)
    # VI: Xác minh điều kiện 'sample text' in normalize_text('{"a":{"b":"sample%20text"}}', True); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert 'sample text' in normalize_text('{"a":{"b":"sample%20text"}}',True)
    # VI: Xác minh điều kiện normalize_text('{malformed', True) == '{malformed'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert normalize_text('{malformed',True)=='{malformed'
    # VI: Xác minh điều kiện len(normalize_text('x' * 100000, True)) <= 8192; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert len(normalize_text('x'*100000,True))<=8192

# VI: Ca kiểm thử: payload does not use thay đổi theo phiên or nhãn header. Đối chiếu bằng các assert bên dưới.
def test_payload_does_not_use_volatile_or_label_headers():
    # VI: Gọi request và lưu kết quả vào a.
    a=request(headers={'host':'one','date':'one','attack_tag':'label','cookie':'sample'})
    # VI: Gọi request và lưu kết quả vào b.
    b=request(headers={'host':'two','date':'two','attack_tag':'other','cookie':'sample'})
    # VI: Xác minh điều kiện payload(a) == payload(b) and fingerprint(a) == fingerprint(b); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert payload(a)==payload(b) and fingerprint(a)==fingerprint(b)
    # VI: Xác minh điều kiện 'label' not in payload(a); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert 'label' not in payload(a)

# VI: Ca kiểm thử: ngưỡng nghiêm ngặt đồng hạng and ngân sách. Đối chiếu bằng các assert bên dưới.
def test_threshold_strict_ties_and_budget():
    # VI: Tạo hoặc biến đổi dữ liệu số y bằng np.array. Tạo hoặc biến đổi dữ liệu số s bằng np.array.
    y=np.array([0]*100+[1]*3);s=np.array(list(range(98))+[100,100]+[101,102,103])
    # VI: Gọi choose_threshold và lưu kết quả vào th.
    th=choose_threshold(y,s,.01)
    # VI: Xác minh điều kiện th == 100 and np.mean(s[~y.astype(bool)] > th) <= 0.01; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert th==100 and np.mean(s[~y.astype(bool)]>th)<=.01
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):choose_threshold([0,0],[0,1])

# VI: Ca kiểm thử: ngưỡng một sai dương được phép. Đối chiếu bằng các assert bên dưới.
def test_threshold_one_false_positive_allowed():
    # VI: Tạo hoặc biến đổi dữ liệu số y bằng np.array. Tạo hoặc biến đổi dữ liệu số s bằng np.arange.
    y=np.array([0]*100+[1]);s=np.arange(101)
    # VI: Gọi choose_threshold và lưu kết quả vào th.
    th=choose_threshold(y,s,.01)
    # VI: Xác minh điều kiện th == 98 and np.sum(s[:100] > th) == 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert th==98 and np.sum(s[:100]>th)==1
