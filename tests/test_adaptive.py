# VI: Bộ kiểm thử tự động của adaptive; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp numpy để sử dụng các kiểu/hàm cần thiết.
import numpy as np
import pytest
from research.adaptive_fusion import adaptive_score,support_gate,choose_weight,paired_ci
from research.map_reduce_schema import MapReduceSchema

# VI: Tạo hoặc xử lý dữ liệu trung gian cho quy trình/ca kiểm thử này.
def req(url,method='GET'):return {'url':url,'method':method,'headers':{},'body':''}

# VI: Ca kiểm thử: chưa gặp endpoint is chính xác đối chứng anchor. Đối chiếu bằng các assert bên dưới.
def test_unknown_endpoint_is_exact_anchor():
    # VI: Tạo hoặc biến đổi dữ liệu số a bằng np.array. Xác minh điều kiện np.array_equal(adaptive_score(a, [100.0, -100.0, 0.0], [0, 0, 0]), a); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    a=np.array([-3.,2.,7.]); assert np.array_equal(adaptive_score(a,[100.,-100.,0.],[0,0,0]),a)

# VI: Ca kiểm thử: giới hạn and đơn điệu số mẫu hỗ trợ. Đối chiếu bằng các assert bên dưới.
def test_bound_and_monotonic_support():
    # VI: Tạo hoặc biến đổi dữ liệu số c bằng np.array. Tính dự đoán/điểm bằng adaptive_score; lưu vào z.
    c=np.array([0,1,50,5000]);z=adaptive_score(np.zeros(4),np.full(4,10.),c,.5)
    # VI: Xác minh điều kiện np.all(np.diff(z) > 0) and np.all(z <= 0.5) and (support_gate([50])[0] == 0.5); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert np.all(np.diff(z)>0) and np.all(z<=.5) and support_gate([50])[0]==.5
    # VI: Xác minh điều kiện np.array_equal(adaptive_score([1, 2], [3, 4], [5, 6], 0), [1, 2]); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert np.array_equal(adaptive_score([1,2],[3,4],[5,6],0),[1,2])

# VI: Ca kiểm thử: không hợp lệ số lượng. Đối chiếu bằng các assert bên dưới.
@pytest.mark.parametrize('count',[-1,float('nan'),float('inf')])
def test_invalid_count(count):
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):support_gate(count)

# VI: Ca kiểm thử: no cải thiện lựa chọn đối chứng anchor. Đối chiếu bằng các assert bên dưới.
def test_no_improvement_selects_anchor():
    # VI: Tạo hoặc biến đổi dữ liệu số y bằng np.array. Tạo hoặc biến đổi dữ liệu số s bằng np.arange. Tạo hoặc biến đổi dữ liệu số typ bằng np.array.
    y=np.array([False]*300+[True]*3);s=np.arange(len(y),dtype=float);typ=np.array(['']*300+['LOG4J']*3)
    # VI: Gọi choose_weight và lưu kết quả vào (w, _). Xác minh điều kiện w == 0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    w,_=choose_weight(y,typ,s,s,np.ones(len(y))*50);assert w==0

# VI: Ca kiểm thử: bootstrap giống nhau dự đoán. Đối chiếu bằng các assert bên dưới.
def test_bootstrap_identical_predictions():
    # VI: Tạo hoặc biến đổi dữ liệu số y bằng np.array. Tạo hoặc biến đổi dữ liệu số p bằng np.array. Gọi paired_ci và lưu kết quả vào z. Xác minh điều kiện z['fpr']['ci95'] == [0.0, 0.0] and z['log4j_recall']['delta'] == 0.0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    y=np.array([False,True]);p=np.array([False,True]);z=paired_ci(y,p,p,np.array(['','LOG4J']));assert z['fpr']['ci95']==[0.,0.] and z['log4j_recall']['delta']==0.

# VI: Ca kiểm thử: tách riêng Map Reduce and metadata. Đối chiếu bằng các assert bên dưới.
def test_separate_map_reduce_and_metadata():
    # VI: Gọi MapReduceSchema().map và lưu kết quả vào m. Xác minh điều kiện len(m.literal.children['users'].children) == 2; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    m=MapReduceSchema().map([req('/users/1/items?x=2'),req('/users/2/items?x=3')]);assert len(m.literal.children['users'].children)==2
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(RuntimeError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(RuntimeError):m.check(req('/users/7/items?x=5'))
    # VI: Thực hiện m.reduce để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại. Xác minh điều kiện m.check(req('/users/7/items?x=5'))[0]; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện m.stats()['reduced_nodes'] < m.stats()['literal_nodes']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    m.reduce();assert m.check(req('/users/7/items?x=5'))[0];assert m.stats()['reduced_nodes']<m.stats()['literal_nodes']
    # VI: Lấy phần dữ liệu m.reduced.children['literal', 'users'].children['typed', 'integer'] đưa vào n. Xác minh điều kiện (n.distinct, n.min_length, n.max_length, n.count) == (2, 1, 1, 2); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    n=m.reduced.children[('literal','users')].children[('typed','integer')];assert (n.distinct,n.min_length,n.max_length,n.count)==(2,1,1,2)

# VI: Ca kiểm thử: ngữ cảnh and kiểu kiểm tra. Đối chiếu bằng các assert bên dưới.
def test_context_and_type_check():
    # VI: Học hoặc biến đổi dữ liệu bằng MapReduceSchema().fit; lưu kết quả vào m. Xác minh điều kiện m.check(req('/mail/b@example.org'))[0]; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    m=MapReduceSchema().fit([req('/users/1/items?x=2'),req('/orders/2/list'),req('/mail/a@example.org')]);assert m.check(req('/mail/b@example.org'))[0]
    # VI: Duyệt [req('/users/1/list'), req('/users/text/items'), req('/users/1/items?x=text'), req('/users/1/items', 'PO… theo từng r; thực hiện khối bên dưới cho mỗi phần tử.
    for r in [req('/users/1/list'),req('/users/text/items'),req('/users/1/items?x=text'),req('/users/1/items','POST')]:assert not m.check(r)[0]

# VI: Ca kiểm thử: độ hiếm is tường minh. Đối chiếu bằng các assert bên dưới.
def test_rarity_is_explicit():
    # VI: Học hoặc biến đổi dữ liệu bằng MapReduceSchema(2).fit; lưu kết quả vào m. Xác minh điều kiện m.check(req('/orders/3'))[0] and (not m.check(req('/rare'))[0]); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    m=MapReduceSchema(2).fit([req('/orders/1'),req('/orders/2'),req('/rare')]);assert m.check(req('/orders/3'))[0] and not m.check(req('/rare'))[0]

# VI: Nạp CUSUM, scores, empirical_threshold từ research.cusum_behavior để sử dụng các kiểu/hàm cần thiết.
from research.cusum_behavior import CUSUM, scores, empirical_threshold

# VI: Ca kiểm thử: CUSUM tích lũy and không hoạt động đặt lại. Đối chiếu bằng các assert bên dưới.
def test_cusum_accumulation_and_idle_reset():
    # VI: Gọi CUSUM và lưu kết quả vào c. Xác minh điều kiện not c.update(0.45, 1); nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện not c.update(0.45, 2); nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện c.update(0.45, 3); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    c=CUSUM(.25,.4,max_gap=10);assert not c.update(.45,1);assert not c.update(.45,2);assert c.update(.45,3);assert not c.update(.45,20)
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):c.update(.1,19)
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):c.update(1.1,21)

# VI: Ca kiểm thử: CUSUM batch khớp luồng. Đối chiếu bằng các assert bên dưới.
def test_cusum_batch_matches_stream():
    # VI: Tạo hoặc biến đổi dữ liệu số row bằng np.array. Gọi scores và lưu kết quả vào s. Gọi CUSUM và lưu kết quả vào c. Khởi tạo cấu trúc dữ liệu a chứa các trường hoặc phần tử dùng bên dưới.
    row=np.array([[.1,.5,.3,.2,.1]]);s=scores(row,.25);c=CUSUM(.25,10);a=[]
    # VI: Duyệt enumerate(row[0]) theo từng (i, x); thực hiện khối bên dưới cho mỗi phần tử. Bổ sung dữ liệu vào cấu trúc bằng c.update. Bổ sung dữ liệu vào cấu trúc bằng a.append.
    for i,x in enumerate(row[0]):c.update(x,i);a.append(c.score)
    # VI: Xác minh điều kiện np.allclose(a, s[0]); nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện empirical_threshold(np.array([[0, 1], [0, 2], [0, 3]]), 1 / 3) == 2; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert np.allclose(a,s[0]);assert empirical_threshold(np.array([[0,1],[0,2],[0,3]]),1/3)==2
