# VI: Bộ kiểm thử tự động của csic_stability; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp numpy để sử dụng các kiểu/hàm cần thiết.
import numpy as np
from research.csic_stability import summarize, paired, compare_metrics, NAMES, content_key

# VI: Ca kiểm thử: nhóm con phân vùng confusion matrix. Đối chiếu bằng các assert bên dưới.
def test_subgroups_partition_confusion():
    # VI: Tạo hoặc biến đổi dữ liệu số y bằng np.array. Tạo hoặc biến đổi dữ liệu số p bằng np.array. Tạo hoặc biến đổi dữ liệu số m bằng np.array.
    y=np.array([0,0,1,1],bool);p=np.array([0,1,1,0],bool);m=np.array([1,0,1,0],bool)
    # VI: Tạo (a, b, c) bằng cách duyệt và biến đổi dữ liệu đầu vào theo biểu thức.
    a,b,c=[summarize(y,p,z) for z in [m,~m,m|~m]]
    # VI: Xác minh điều kiện all((a[k] + b[k] == c[k] for k in ('tn', 'fp', 'fn', 'tp', 'n'))); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert all(a[k]+b[k]==c[k] for k in ('tn','fp','fn','tp','n'))
# VI: Ca kiểm thử: no lớp trả về None. Đối chiếu bằng các assert bên dưới.
def test_no_class_returns_none():assert summarize([0],[0],np.array([True]))['recall'] is None
# VI: Ca kiểm thử: ghép cặp chiều. Đối chiếu bằng các assert bên dưới.
def test_paired_direction():
    # VI: Gọi paired và lưu kết quả vào d. Xác minh điều kiện d['candidate_only_correct'] == 2 and d['baseline_only_correct'] == 0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    d=paired([0,1,1],[0,1,1],[1,0,1],np.ones(3,bool));assert d['candidate_only_correct']==2 and d['baseline_only_correct']==0
# VI: Ca kiểm thử: giống nhau dự đoán. Đối chiếu bằng các assert bên dưới.
def test_identical_predictions():assert paired([1],[1],[1],np.ones(1,bool))['mcnemar_exact_p_descriptive']==1
# VI: Ca kiểm thử: nội dung loại bỏ method not văn bản. Đối chiếu bằng các assert bên dưới.
def test_content_excludes_method_not_text():
    # VI: Khởi tạo cấu trúc dữ liệu a chứa các trường hoặc phần tử dùng bên dưới. Xác minh điều kiện content_key(a) == content_key(dict(a, method='POST')); nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện content_key(a) != content_key(dict(a, body='other')); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    a={'method':'GET','url':'/x','headers':{},'body':''};assert content_key(a)==content_key(dict(a,method='POST'));assert content_key(a)!=content_key(dict(a,body='other'))
# VI: Ca kiểm thử: replay đối chiếu confusion matrix. Đối chiếu bằng các assert bên dưới.
def test_replay_checks_confusion():
    # VI: Tạo x bằng cách duyệt và biến đổi dữ liệu đầu vào theo biểu thức. Xác minh điều kiện all((v['confusion_equal'] for v in compare_metrics(x, x).values())); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    x={k:{'threshold':.2,'test':{'tn':1,'fp':2,'fn':3,'tp':4,'pr_auc':.5}} for k in NAMES};assert all(v['confusion_equal'] for v in compare_metrics(x,x).values())
