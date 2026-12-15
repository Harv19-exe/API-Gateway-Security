# VI: Bộ kiểm thử tự động của atrdf_prepare; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp sys để sử dụng các kiểu/hàm cần thiết.
import sys
from pathlib import Path
import json
import pytest
# VI: Thực hiện sys.path.insert để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
# VI: Nạp stream_array, derive, prepare từ prepare_atrdf để sử dụng các kiểu/hàm cần thiết.
from prepare_atrdf import stream_array,derive,prepare


# VI: Ca kiểm thử: luồng JSON trải qua chunk. Đối chiếu bằng các assert bên dưới.
def test_stream_json_spanning_chunks(tmp_path):
    # VI: Tính f từ tmp_path / 'a.json'. Lưu đầu ra/bằng chứng bằng f.write_text.
    f=tmp_path/'a.json';f.write_text('[{"request":{"body":"é;{ }\\\""}}, {"request":{"body":"b"}}]',encoding='utf-8')
    # VI: Xác minh điều kiện len(list(stream_array(f, block_size=9))) == 2; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert len(list(stream_array(f,block_size=9))) == 2


# VI: Ca kiểm thử: no Attack_Tag or response rò rỉ. Đối chiếu bằng các assert bên dưới.
def test_no_attacktag_or_response_leakage():
    # VI: Khởi tạo cấu trúc dữ liệu row chứa các trường hoặc phần tử dùng bên dưới.
    row={'request':{'method':'GET','url':'http://localhost/a?q=1','body':'','headers':{'A':'bbb'},'Attack_Tag':'LOG4J'},'response':{'status_code':500}}
    # VI: Gọi derive và lưu kết quả vào expected.
    expected=derive(row)
    # VI: Thực hiện row['request'].pop để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại. Đặt giá trị ban đầu/cấu hình row['response']['status_code'] = 200.
    row['request'].pop('Attack_Tag');row['response']['status_code']=200
    # VI: Xác minh điều kiện derive(row) == expected; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert derive(row)==expected


# VI: Ca kiểm thử: challenge validation not in huấn luyện. Đối chiếu bằng các assert bên dưới.
def test_challenge_val_not_in_training(tmp_path):
    # VI: Tính src từ tmp_path / 'raw'. Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    src=tmp_path/'raw';src.mkdir()
    # VI: Duyệt range(1, 5) theo từng i; thực hiện khối bên dưới cho mỗi phần tử.
    for i in range(1,5):
        # VI: Duyệt ('train', 'val') theo từng split; thực hiện khối bên dưới cho mỗi phần tử.
        for split in ('train','val'):
            # VI: Khởi tạo cấu trúc dữ liệu req chứa các trường hoặc phần tử dùng bên dưới.
            req={'method':'GET','url':'http://localhost/api','body':'','headers':{}}
            # VI: Kiểm tra split == 'train' để chọn nhánh xử lý tương ứng.
            if split=='train':req['Attack_Tag']='XSS'
            # VI: Tính path từ src / f'dataset_{i}_{split}.json'.
            path=src/f'dataset_{i}_{split}.json'
            # VI: Lưu đầu ra/bằng chứng bằng path.write_text.
            path.write_text(json.dumps([{'request':req,'response':{'status_code':200}}]),encoding='utf-8')
    # VI: Gọi prepare và lưu kết quả vào result.
    result=prepare(src,tmp_path/'out.csv',tmp_path/'audit.json')
    # VI: Xác minh điều kiện result['counts']['labeled_training_rows'] == 4; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert result['counts']['labeled_training_rows']==4
    # VI: Xác minh điều kiện result['counts']['challenge_validation_rows'] == 4; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert result['counts']['challenge_validation_rows']==4
    # VI: Xác minh điều kiện len((tmp_path / 'out.csv').read_text().splitlines()) == 5; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert len((tmp_path/'out.csv').read_text().splitlines())==5


# VI: Ca kiểm thử: thiếu JSON tệp phát sinh lỗi. Đối chiếu bằng các assert bên dưới.
def test_missing_json_files_raises(tmp_path):
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError, match='eight'); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError,match='eight'):
        # VI: Thực hiện prepare để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
        prepare(tmp_path,tmp_path/'out.csv',tmp_path/'audit.json')
