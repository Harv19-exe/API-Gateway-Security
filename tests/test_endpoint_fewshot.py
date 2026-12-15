# VI: Bộ kiểm thử tự động của endpoint_fewshot; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp numpy để sử dụng các kiểu/hàm cần thiết.
import numpy as np
import pytest
from research.endpoint_fewshot import CosineIndex, nested_support, group_indices, endpoint_scores, calibrated_thresholds, predict

# VI: Ca kiểm thử: cosine thang đo and thứ tự. Đối chiếu bằng các assert bên dưới.
def test_cosine_scale_and_order():
    # VI: Gọi CosineIndex và lưu kết quả vào idx.
    idx=CosineIndex([[2,0],[0,7],[-2,0]])
    # VI: Gọi idx.query và lưu kết quả vào (ids, d).
    ids,d=idx.query([[9,0]],3)
    # VI: Xác minh điều kiện ids.tolist() == [[0, 1, 2]]; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert ids.tolist()==[[0,1,2]]
    # VI: Thực hiện np.testing.assert_allclose để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    np.testing.assert_allclose(d,[[0,1,2]],atol=1e-6)

# VI: Ca kiểm thử: ít số mẫu hỗ trợ and chưa gặp fallback. Đối chiếu bằng các assert bên dưới.
def test_small_support_and_unknown_fallback():
    # VI: Tạo hoặc biến đổi dữ liệu số ref bằng np.array.
    ref=np.array([[1.,0.],[0.,1.]])
    # VI: Khởi tạo cấu trúc dữ liệu keys chứa các trường hoặc phần tử dùng bên dưới. Gọi nested_support và lưu kết quả vào order.
    keys=['a','b'];order=nested_support(group_indices(keys))
    # VI: Gọi endpoint_scores và lưu kết quả vào (s, known, n).
    s,known,n=endpoint_scores(ref,ref,['a','b'],['a','unknown'],order,5)
    # VI: Xác minh điều kiện known.tolist() == [True, False] and n == 2; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert known.tolist()==[True,False] and n==2
    # VI: Thực hiện np.testing.assert_allclose để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    np.testing.assert_allclose(s,[0,.5])

# VI: Ca kiểm thử: lồng nhau số mẫu hỗ trợ. Đối chiếu bằng các assert bên dưới.
def test_nested_support():
    # VI: Gọi nested_support và lưu kết quả vào x. Xác minh điều kiện set(x['a'][:5]) <= set(x['a'][:20]) <= set(x['a'][:100]); nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện len(set(x['a'])) == 120; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    x=nested_support({'a':list(range(120))});assert set(x['a'][:5]) <= set(x['a'][:20]) <= set(x['a'][:100]);assert len(set(x['a']))==120

# VI: Ca kiểm thử: endpoint hiệu chỉnh ngân sách and fallback. Đối chiếu bằng các assert bên dưới.
def test_endpoint_calibration_budget_and_fallback():
    # VI: Tạo hoặc biến đổi dữ liệu số y bằng np.array. Lấy phần dữ liệu np.r_[np.linspace(0, 1, 200), np.linspace(2, 3, 200), 4] đưa vào s. Tính keys từ ['a'] * 200 + ['b'] * 200 + ['c']. Gọi calibrated_thresholds và lưu kết quả vào (g, t).
    y=np.array([False]*400+[True]);s=np.r_[np.linspace(0,1,200),np.linspace(2,3,200),4];keys=['a']*200+['b']*200+['c'];g,t=calibrated_thresholds(y,s,keys)
    # VI: Xác minh điều kiện set(t) == {'a', 'b'}; nếu sai, dừng kiểm thử hoặc thí nghiệm. Tính dự đoán/điểm bằng predict; lưu vào p. Xác minh điều kiện p[:200].sum() == 1 and p[200:400].sum() == 1 and p[-1]; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert set(t)=={'a','b'};p=predict(s,keys,g,t);assert p[:200].sum()==1 and p[200:400].sum()==1 and p[-1]

# VI: Ca kiểm thử: không hợp lệ chỉ mục. Đối chiếu bằng các assert bên dưới.
def test_invalid_index():
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):CosineIndex([])
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):CosineIndex([[float('nan')]])

# VI: Ca kiểm thử: HNSW if khả dụng. Đối chiếu bằng các assert bên dưới.
def test_hnsw_if_available():
    # VI: Thực hiện pytest.importorskip để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại. Tạo hoặc biến đổi dữ liệu số x bằng np.eye. Gọi CosineIndex(x, 'hnsw').query và lưu kết quả vào (a, d). Xác minh điều kiện a[:, 0].tolist() == list(range(5)); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    pytest.importorskip('hnswlib');x=np.eye(5,dtype=np.float32);a,d=CosineIndex(x,'hnsw').query(x,1);assert a[:,0].tolist()==list(range(5));np.testing.assert_allclose(d,0,atol=1e-5)
