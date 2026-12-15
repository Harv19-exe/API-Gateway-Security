# VI: Bộ kiểm thử tự động của hierarchy_study; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp numpy để sử dụng các kiểu/hàm cần thiết.
import numpy as np
import pytest
from research.hierarchy_study import RoutingIndex, TailCalibrator, tail

# VI: Tạo khóa nhóm từ đầu vào kiểm thử.
def key(*p):return ('GET',tuple(('static',s) for s in p))

# VI: Ca kiểm thử: tiền tố lùi cấp and method cô lập. Đối chiếu bằng các assert bên dưới.
def test_prefix_backoff_and_method_isolation():
    # VI: Tạo keys bằng cách duyệt và biến đổi dữ liệu đầu vào theo biểu thức.
    keys=[key('a','b',str(i)) for i in range(24)]
    # VI: Gọi RoutingIndex và lưu kết quả vào x.
    x=RoutingIndex(keys)
    # VI: Xác minh điều kiện x.route(key('a', 'b', 'new'))[0] == 'prefix2'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert x.route(key('a','b','new'))[0]=='prefix2'
    # VI: Xác minh điều kiện x.route(key('a', 'c'))[0] == 'prefix1'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert x.route(key('a','c'))[0]=='prefix1'
    # VI: Xác minh điều kiện x.route(key('z'))[0] == 'method'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert x.route(key('z'))[0]=='method'
    # VI: Xác minh điều kiện x.route(('POST', key('z')[1]))[0] == 'global'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert x.route(('POST',key('z')[1]))[0]=='global'
    # VI: Xác minh điều kiện x.route(keys[0], mode='full')[0] == 'full'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert x.route(keys[0],mode='full')[0]=='full'

# VI: Ca kiểm thử: đầy đủ số mẫu hỗ trợ and giới hạn. Đối chiếu bằng các assert bên dưới.
def test_full_support_and_cap():
    # VI: Gọi RoutingIndex và lưu kết quả vào x.
    x=RoutingIndex([key('a')]*121)
    # VI: Xác minh điều kiện x.route(key('a'))[0] == 'full'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert x.route(key('a'))[0]=='full'
    # VI: Tạo hoặc biến đổi dữ liệu số ref bằng np.tile. Tính dự đoán/điểm bằng x.score; lưu vào (s, r).
    ref=np.tile([1.,0.],(121,1));s,r=x.score(ref,np.array([[1.,0.],[0.,1.]]),[key('a'),key('b')],'hierarchy')
    # VI: Thực hiện np.testing.assert_allclose để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    np.testing.assert_allclose(s,[0.,1.],atol=1e-6)

# VI: Ca kiểm thử: phân phối đuôi đơn điệu and đồng hạng. Đối chiếu bằng các assert bên dưới.
def test_tail_monotone_and_ties():
    # VI: Thực hiện np.testing.assert_allclose để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    np.testing.assert_allclose(tail([0.,1.,1.],[0.,1.,2.]),[1.,.75,.25])
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):tail([], [0])

# VI: Ca kiểm thử: hiệu chỉnh loại bỏ tấn công and falls back. Đối chiếu bằng các assert bên dưới.
def test_calibration_excludes_attack_and_falls_back():
    # VI: Khởi tạo cấu trúc dữ liệu a chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu b chứa các trường hoặc phần tử dùng bên dưới. Gọi TailCalibrator và lưu kết quả vào c. Xác minh điều kiện c.all.tolist() == [0.0, 1.0]; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    a=('full','GET',());b=('method','POST',());c=TailCalibrator([0.,1.,100.],[a,a,a],np.array([True,True,False]));assert c.all.tolist()==[0.,1.]
    # VI: Thực hiện np.testing.assert_allclose để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    np.testing.assert_allclose(c.transform([2.,2.],[a,b]),[2/3,2/3])

# VI: Ca kiểm thử: shrinkage is có giới hạn and sử dụng nhóm. Đối chiếu bằng các assert bên dưới.
def test_shrink_is_bounded_and_uses_group():
    # VI: Khởi tạo cấu trúc dữ liệu a chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu b chứa các trường hoặc phần tử dùng bên dưới. Gọi TailCalibrator và lưu kết quả vào c.
    a=('full','GET',());b=('full','POST',());c=TailCalibrator([0.,1.,10.,11.],[a,a,b,b],np.ones(4,bool),tau=2)
    # VI: Lấy phần dữ liệu c.transform([2.0], [a], False)[0] đưa vào pooled. Lấy phần dữ liệu c.transform([2.0], [a])[0] đưa vào shrunk. Xác minh điều kiện 0 <= pooled < shrunk <= 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    pooled=c.transform([2.],[a],False)[0];shrunk=c.transform([2.],[a])[0];assert 0<=pooled<shrunk<=1
