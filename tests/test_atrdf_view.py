# VI: Bộ kiểm thử tự động của atrdf_view; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp Path từ pathlib để sử dụng các kiểu/hàm cần thiết.
from pathlib import Path
import sys
import pandas as pd
import pytest
# VI: Thực hiện sys.path.insert để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
# VI: Nạp build từ build_dataset4_view để sử dụng các kiểu/hàm cần thiết.
from build_dataset4_view import build

# VI: Ca kiểm thử: tập con loại bỏ khác dataset. Đối chiếu bằng các assert bên dưới.
def test_view_excludes_other_dataset(tmp_path):
    # VI: Tính src từ tmp_path / 'source.csv'. Tính dst từ tmp_path / 'out.csv'.
    src=tmp_path/'source.csv';dst=tmp_path/'out.csv'
    # VI: Thực hiện pd.DataFrame([{'source_dataset': 'dataset_1', 'label': 'normal', 'request_bytes': 3}, {'source_dataset':… để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    pd.DataFrame([{'source_dataset':'dataset_1','label':'normal','request_bytes':3},
                  {'source_dataset':'dataset_4','label':'normal','request_bytes':5},
                  {'source_dataset':'dataset_4','label':'attack','request_bytes':7}]).to_csv(src,index=False)
    # VI: Xác minh điều kiện build(src, dst) == 2; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert build(src,dst)==2
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào frame bằng pd.read_csv.
    frame=pd.read_csv(dst)
    # VI: Xác minh điều kiện frame.label.tolist() == ['normal', 'attack']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert frame.label.tolist()==['normal','attack']
    # VI: Xác minh điều kiện 'source_dataset' not in frame; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert 'source_dataset' not in frame

# VI: Ca kiểm thử: rỗng nguồn tập con is bị từ chối. Đối chiếu bằng các assert bên dưới.
def test_empty_source_view_is_rejected(tmp_path):
    # VI: Tính src từ tmp_path / 'source.csv'.
    src=tmp_path/'source.csv'
    # VI: Lưu đầu ra/bằng chứng bằng pd.DataFrame([{'source_dataset': 'dataset_1', 'label': 'normal'}]).to_csv.
    pd.DataFrame([{'source_dataset':'dataset_1','label':'normal'}]).to_csv(src,index=False)
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):build(src,tmp_path/'out.csv')
