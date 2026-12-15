# VI: Bộ kiểm thử tự động của csic_session_diagnostic; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp session_key từ research.csic_session_diagnostic để sử dụng các kiểu/hàm cần thiết.
from research.csic_session_diagnostic import session_key

# VI: Ca kiểm thử: bỏ qua phiên header but giữ payload. Đối chiếu bằng các assert bên dưới.
def test_ignore_session_headers_but_preserve_payload():
    # VI: Khởi tạo cấu trúc dữ liệu a chứa các trường hoặc phần tử dùng bên dưới.
    a={'method':'GET','url':'/x?a=1','headers':{'cookie':'a','authorization':'b'},'body':''}
    # VI: Khởi tạo cấu trúc dữ liệu b chứa các trường hoặc phần tử dùng bên dưới.
    b={**a,'headers':{'cookie':'other','authorization':'different'}}
    # VI: Xác minh điều kiện session_key(a) == session_key(b); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert session_key(a)==session_key(b)
    # VI: Xác minh điều kiện session_key(a) != session_key(dict(b, url='/x?a=2')); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert session_key(a)!=session_key(dict(b,url='/x?a=2'))
