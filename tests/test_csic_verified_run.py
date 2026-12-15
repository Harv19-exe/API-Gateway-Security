# VI: Bộ kiểm thử tự động của csic_verified_run; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp hashlib để sử dụng các kiểu/hàm cần thiết.
import hashlib
import pytest
from research.csic_verified_run import normalize


# VI: Ca kiểm thử: checksum khóa chính xác. Đối chiếu bằng các assert bên dưới.
def test_pinned_exact():
    # VI: Đặt giá trị ban đầu/cấu hình raw = b'one\r\ntwo\r\n'.
    raw = b'one\r\ntwo\r\n'
    # VI: Xác minh điều kiện normalize(raw, hashlib.md5(raw).hexdigest()) == (raw, 'none'); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert normalize(raw, hashlib.md5(raw).hexdigest()) == (raw, 'none')


# VI: Ca kiểm thử: checksum khóa LF chuyển đổi. Đối chiếu bằng các assert bên dưới.
def test_pinned_lf_conversion():
    # VI: Đặt giá trị ban đầu/cấu hình raw = b'one\r\ntwo\r\n'.
    raw = b'one\r\ntwo\r\n'
    # VI: Xác minh điều kiện normalize(raw.replace(b'\r\n', b'\n'), hashlib.md5(raw).hexdigest()) == (raw, 'LF to CRLF only'); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert normalize(raw.replace(b'\r\n', b'\n'), hashlib.md5(raw).hexdigest()) == (raw, 'LF to CRLF only')


# VI: Ca kiểm thử: sai nội dung bị từ chối. Đối chiếu bằng các assert bên dưới.
def test_wrong_content_rejected():
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError):
        # VI: Thực hiện normalize để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
        normalize(b'other\n', hashlib.md5(b'one\r\n').hexdigest())
