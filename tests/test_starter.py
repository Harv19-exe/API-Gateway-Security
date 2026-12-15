# VI: Bộ kiểm thử tự động của starter; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp sys để sử dụng các kiểu/hàm cần thiết.
import sys
from pathlib import Path
# VI: Thực hiện sys.path.insert để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
# VI: Nạp make_sample từ make_demo để sử dụng các kiểu/hàm cần thiết.
from make_demo import make_sample
from inventory import inventory
from profile_csv import profile
from train_baseline import train

# VI: Ca kiểm thử: demo to metrics. Đối chiếu bằng các assert bên dưới.
def test_demo_to_metrics(tmp_path):
    # VI: Gọi make_sample và lưu kết quả vào p.
    p=make_sample(tmp_path/'demo.csv',seed=44,n=480)
    # VI: Gọi inventory và lưu kết quả vào inv.
    inv=inventory(tmp_path)
    # VI: Xác minh điều kiện inv['file_count'] == 1 and len(inv['files'][0]['sha256']) == 64; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert inv['file_count']==1 and len(inv['files'][0]['sha256'])==64
    # VI: Gọi profile và lưu kết quả vào pf.
    pf=profile(p,'label')
    # VI: Xác minh điều kiện pf['rows'] == 480 and len(pf['label_distribution']) == 2; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert pf['rows']==480 and len(pf['label_distribution'])==2
    # VI: Gọi train và lưu kết quả vào (_, result).
    _,result=train(p,'label','attack',['request_bytes','http_method','endpoint_category'],group_col='client_group')
    # VI: Xác minh điều kiện result['status'] == 'EXPERIMENTAL_BASELINE_NOT_PAPER_REPLICATION'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert result['status']=='EXPERIMENTAL_BASELINE_NOT_PAPER_REPLICATION'
    # VI: Xác minh điều kiện sum(result['samples'].values()) == 480; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert sum(result['samples'].values())==480
    # VI: Xác minh điều kiện 0 <= result['test']['recall'] <= 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert 0<=result['test']['recall']<=1
    # VI: Xác minh điều kiện 0 <= result['test']['false_positive_rate'] <= 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert 0<=result['test']['false_positive_rate']<=1
