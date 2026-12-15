# VI: Bộ kiểm thử tự động của external_protocol; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp numpy để sử dụng các kiểu/hàm cần thiết.
import numpy as np
import pytest
from research.external_protocol import parse_dump,split_rows,digest,threshold,ranks,run_models,load_verified

# VI: Tạo hoặc xử lý dữ liệu trung gian cho quy trình/ca kiểm thử này.
def row(i):return {'method':'GET','url':f'/catalog/{i}?page={i}','headers':{'host':'example.test'},'body':''}
# VI: Ca kiểm thử: phân tích cú pháp. Đối chiếu bằng các assert bên dưới.
def test_parse():
    # VI: Gọi parse_dump và lưu kết quả vào r. Xác minh điều kiện len(r) == 2 and r[1]['body'] == 'hello'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    r=parse_dump(b'GET /catalog HTTP/1.1\r\nHost: example.test\r\n\r\nPOST /form HTTP/1.1\r\nHost: example.test\r\n\r\nhello\r\n');assert len(r)==2 and r[1]['body']=='hello'
# VI: Ca kiểm thử: từ chối. Đối chiếu bằng các assert bên dưới.
def test_reject():
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):parse_dump(b'<html>error</html>')
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):parse_dump(b'GET / HTTP/1.1\nnot-a-header\n\n')
# VI: Ca kiểm thử: chia tập. Đối chiếu bằng các assert bên dưới.
def test_split():
    # VI: Gọi split_rows và lưu kết quả vào (sp, y, m). Xác minh điều kiện y.tolist() == [0, 1] and m['conflicts'] == 1 and (m['train_overlap'] == 1); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    sp,y,m=split_rows([row(i) for i in range(12)],[row(0),row(20),row(20),row(21)],[row(21),row(30)],4,2,2);assert y.tolist()==[0,1] and m['conflicts']==1 and m['train_overlap']==1
    # VI: Tạo ids bằng cách duyệt và biến đổi dữ liệu đầu vào theo biểu thức. Xác minh điều kiện len(ids) == len(set(ids)); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    ids=[digest(r) for v in sp.values() for r in v];assert len(ids)==len(set(ids))
# VI: Ca kiểm thử: ngưỡng. Đối chiếu bằng các assert bên dưới.
def test_threshold():
    # VI: Tạo hoặc biến đổi dữ liệu số s bằng np.arange. Xác minh điều kiện (s > threshold(s)).sum() == 1 and threshold(np.ones(100)) == 1; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện ranks([0, 1, 2], [0, 2]).tolist() == [0.0, 2 / 3]; nếu sai, dừng kiểm thử hoặc thí nghiệm. Xác minh điều kiện ranks([0, 0, 0], [0, 1]).tolist() == [0.0, 1.0]; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    s=np.arange(100);assert (s>threshold(s)).sum()==1 and threshold(np.ones(100))==1;assert ranks([0,1,2],[0,2]).tolist()==[0.,2/3];assert ranks([0,0,0],[0,1]).tolist()==[0.,1.]
# VI: Ca kiểm thử: nguồn gốc. Đối chiếu bằng các assert bên dưới.
def test_provenance(tmp_path):
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(FileNotFoundError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(FileNotFoundError):load_verified(tmp_path)
    # VI: Lưu đầu ra/bằng chứng bằng (tmp_path / 'normalTrafficTraining.txt').write_text.
    (tmp_path/'normalTrafficTraining.txt').write_text('not verified')
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError, match='MD5 mismatch'); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError,match='MD5 mismatch'):load_verified(tmp_path)
# VI: Ca kiểm thử: fixture đầu/cuối to đầu/cuối. Đối chiếu bằng các assert bên dưới.
def test_fixture_end_to_end():
    # VI: Gọi split_rows và lưu kết quả vào (sp, y, _). Gọi run_models và lưu kết quả vào out.
    sp,y,_=split_rows([row(i) for i in range(40)],[row(i) for i in range(50,60)],[dict(row(i),url=f'/other/{i}') for i in range(60,70)],24,8,8);out=run_models(sp,y)
    # VI: Xác minh điều kiện set(out) == {'char', 'ft', 'mrg', 'mrg_ft'}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert set(out)=={'char','ft','mrg','mrg_ft'}
    # VI: Duyệt out.values() theo từng v; thực hiện khối bên dưới cho mỗi phần tử.
    for v in out.values():
        # VI: Lấy phần dữ liệu v['test'] đưa vào z. Xác minh điều kiện z['tn'] + z['fp'] == 10 and z['tp'] + z['fn'] == 10 and (v['cal_fpr'] <= 0.01); nếu sai, dừng kiểm thử hoặc thí nghiệm.
        z=v['test'];assert z['tn']+z['fp']==10 and z['tp']+z['fn']==10 and v['cal_fpr']<=.01
