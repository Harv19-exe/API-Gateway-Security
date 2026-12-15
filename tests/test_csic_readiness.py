# VI: Bộ kiểm thử tự động của csic_readiness; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp hashlib để sử dụng các kiểu/hàm cần thiết.
import hashlib
from zipfile import ZipFile
import pytest
from scripts.fetch_csic import acquire,PINS
from research.external_gate import assess,wilson
from research.external_protocol import FILES


# VI: Ca kiểm thử: checksum khóa. Đối chiếu bằng các assert bên dưới.
def test_pins():
    # VI: Xác minh điều kiện PINS == {k: v[1] for k, v in FILES.items()}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert PINS=={k:v[1] for k,v in FILES.items()}

# VI: Ca kiểm thử: đã xác minh fixture. Đối chiếu bằng các assert bên dưới.
def test_verified_fixture(tmp_path):
    # VI: Đặt giá trị ban đầu/cấu hình raw = b'fixture only'. Khởi tạo cấu trúc dữ liệu pins chứa các trường hoặc phần tử dùng bên dưới.
    raw=b'fixture only'; pins={'one.txt':hashlib.md5(raw).hexdigest()}
    # VI: Gọi acquire và lưu kết quả vào r.
    r=acquire(tmp_path,pins,('https://example.test/',),lambda _:raw)
    # VI: Xác minh điều kiện r['archive_created'] and ZipFile(tmp_path / 'CSIC2010.zip').read('one.txt') == raw; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert r['archive_created'] and ZipFile(tmp_path/'CSIC2010.zip').read('one.txt')==raw
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(FileExistsError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(FileExistsError):acquire(tmp_path,pins,(),lambda _:raw)

# VI: Ca kiểm thử: từ chối fixture. Đối chiếu bằng các assert bên dưới.
def test_reject_fixture(tmp_path):
    # VI: Gọi acquire và lưu kết quả vào r.
    r=acquire(tmp_path,{'one.txt':hashlib.md5(b'expected').hexdigest()},('https://example.test/',),lambda _:b'<html>')
    # VI: Xác minh điều kiện not r['archive_created'] and (not (tmp_path / 'one.txt').exists()); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert not r['archive_created'] and not (tmp_path/'one.txt').exists()

# VI: Ca kiểm thử: no ghi đè. Đối chiếu bằng các assert bên dưới.
def test_no_overwrite(tmp_path):
    # VI: Tính p từ tmp_path / 'one.txt'. Lưu đầu ra/bằng chứng bằng p.write_bytes.
    p=tmp_path/'one.txt';p.write_bytes(b'other')
    # VI: Gọi acquire và lưu kết quả vào r.
    r=acquire(tmp_path,{'one.txt':hashlib.md5(b'expected').hexdigest()},(),lambda _:b'expected')
    # VI: Xác minh điều kiện not r['all_verified'] and p.read_bytes() == b'other'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert not r['all_verified'] and p.read_bytes()==b'other'

# VI: Ca kiểm thử: Wilson. Đối chiếu bằng các assert bên dưới.
def test_wilson():
    # VI: Gọi wilson và lưu kết quả vào (lo, hi). Xác minh điều kiện lo == 0 and 0 < hi < 0.01; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    lo,hi=wilson(0,3000);assert lo==0 and 0<hi<.01
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):wilson(1,0)

# VI: Tạo dữ liệu hoặc đối tượng kiểm thử cố định.
def fixture():
    # VI: Tạo fps bằng cách duyệt và biến đổi dữ liệu đầu vào theo biểu thức.
    fps={k:[f'{k}-{i}' for i in range(n)] for k,n in [('reference',6000),('rank',3000),('cal',3000),('test',200)]}
    # VI: Tạo hoặc xử lý dữ liệu trung gian cho quy trình/ca kiểm thử này.
    def m(tp,fp):return {'threshold':.5,'cal_fpr':.01,'test':{'tn':100-fp,'fp':fp,'fn':100-tp,'tp':tp,'fpr':fp/100,'recall':tp/100,'f1':2*tp/(100+tp+fp),'precision':tp/(tp+fp)}}
    # VI: Khởi tạo cấu trúc dữ liệu r chứa các trường hoặc phần tử dùng bên dưới.
    r={'seed':42,'backend':'exact','input':{k:{'md5':v[1],'count':v[0]} for k,v in FILES.items()},'models':{k:m(60 if k=='mrg_ft' else 50,1) for k in ('char','ft','mrg','mrg_ft')}}
    # VI: Trả (r, {'fingerprints': fps, 'test_counts': [100, 100]}) cho nơi gọi.
    return r,{'fingerprints':fps,'test_counts':[100,100]}

# VI: Ca kiểm thử: danh nghĩa not phát hành. Đối chiếu bằng các assert bên dưới.
def test_nominal_not_release():
    # VI: Gọi fixture và lưu kết quả vào (r, s). Gọi assess và lưu kết quả vào x. Xác minh điều kiện x['hybrid_passes_nominal_screen'] and (not x['hybrid_fpr_upper_ci_at_most_1pct']) and (x['gateway_releas…; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    r,s=fixture();x=assess(r,s);assert x['hybrid_passes_nominal_screen'] and not x['hybrid_fpr_upper_ci_at_most_1pct'] and x['gateway_release']=='NO_GO'

# VI: Ca kiểm thử: từ chối chồng lấn. Đối chiếu bằng các assert bên dưới.
def test_reject_overlap():
    # VI: Gọi fixture và lưu kết quả vào (r, s). Lấy phần dữ liệu s['fingerprints']['cal'][0] đưa vào s['fingerprints']['test'][0].
    r,s=fixture();s['fingerprints']['test'][0]=s['fingerprints']['cal'][0]
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError, match='overlap'); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError,match='overlap'):assess(r,s)

# VI: Ca kiểm thử: từ chối sai metrics. Đối chiếu bằng các assert bên dưới.
def test_reject_wrong_metrics():
    # VI: Gọi fixture và lưu kết quả vào (r, s). Đặt giá trị ban đầu/cấu hình r['models']['char']['test']['recall'] = 0.99.
    r,s=fixture();r['models']['char']['test']['recall']=.99
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError, match='metric inconsistent'); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError,match='metric inconsistent'):assess(r,s)
