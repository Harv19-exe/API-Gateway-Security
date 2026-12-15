# VI: Tải dữ liệu từ nguồn lưu trữ, kiểm tra checksum và chỉ chấp nhận tệp hợp lệ.
"""Download raw CSIC mirror files; only package exact pinned bytes. No dataset modification."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen, Request
from zipfile import ZipFile, ZIP_DEFLATED

# VI: Khởi tạo cấu trúc dữ liệu PINS chứa các trường hoặc phần tử dùng bên dưới.
PINS = {
    'normalTrafficTraining.txt': '80dc393c73afd08df28351e1470e3bbf',
    'normalTrafficTest.txt': '475d761acdb349a5d2e5404e9f3a4ebb',
    'anomalousTrafficTest.txt': 'd03503ed45d198b4cebdefec1f540131',
}
# VI: Khởi tạo cấu trúc dữ liệu MIRRORS chứa các trường hoặc phần tử dùng bên dưới.
MIRRORS = (
    'https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets/csic_2010/',
    'https://gitlab.fing.edu.uy/gsi/web-application-attacks-datasets/-/raw/d29110f3e696fd73c94b7dee5118af9a00db906a/csic_2010/',
)
# VI: Tính MAX_BYTES từ 64 * 1024 * 1024.
MAX_BYTES = 64 * 1024 * 1024


# VI: Tính checksum của dữ liệu để đối chiếu nguồn tham chiếu.
def hashes(raw):
    return {'md5': hashlib.md5(raw).hexdigest(), 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}


# VI: Tải tệp từ nguồn đã cấu hình, kiểm tra checksum trước khi chấp nhận.
def fetch(url):
    with urlopen(Request(url, headers={'User-Agent': 'CSIC-research-data-fetch/1.0'}), timeout=20) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('file exceeds size limit')
    return raw


# VI: Lấy bộ dữ liệu qua các mirror và ghi nhận trạng thái tải.
def acquire(directory, pins=PINS, mirrors=MIRRORS, downloader=fetch):
    # VI: Xác định đường dẫn directory.
    directory = Path(directory)
    # VI: Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    directory.mkdir(parents=True, exist_ok=True)
    # VI: Tính archive từ directory / 'CSIC2010.zip'.
    archive = directory / 'CSIC2010.zip'
    if archive.exists():
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise FileExistsError('CSIC2010.zip already exists; choose another directory')
    # VI: Khởi tạo cấu trúc dữ liệu results chứa các trường hoặc phần tử dùng bên dưới.
    results = {}
    for name, pin in pins.items():
        # VI: Tính path từ directory / name.
        path = directory / name
        if path.exists():
            h = hashes(path.read_bytes())
            if h['md5'] != pin:
                # VI: Khởi tạo cấu trúc dữ liệu results[name] chứa các trường hoặc phần tử dùng bên dưới.
                results[name] = {'status': 'MISMATCH_EXISTING', **h}
            else:
                # VI: Khởi tạo cấu trúc dữ liệu results[name] chứa các trường hoặc phần tử dùng bên dưới.
                results[name] = {'status': 'VERIFIED', 'source': 'existing local file', **h}
            # VI: Bỏ phần còn lại của lượt hiện tại và chuyển sang lượt tiếp theo.
            continue
        # VI: Khởi tạo cấu trúc dữ liệu attempts chứa các trường hoặc phần tử dùng bên dưới.
        attempts = []
        for base in mirrors:
            # VI: Tính url từ base + name.
            url = base + name
            # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
            try:
                raw = downloader(url)
                h = hashes(raw)
                if h['md5'] != pin:
                    # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
                    raise ValueError('MD5 mismatch: ' + h['md5'])
                # Never overwrite; publish only bytes that match the pinned release.
                with path.open('xb') as f:
                    f.write(raw)
                # VI: Khởi tạo cấu trúc dữ liệu results[name] chứa các trường hoặc phần tử dùng bên dưới.
                results[name] = {'status': 'VERIFIED', 'source': url, **h, 'attempts': attempts}
                # VI: Kết thúc vòng lặp khi điều kiện dừng đã đạt.
                break
            except Exception as e:
                # VI: Bổ sung dữ liệu vào cấu trúc bằng attempts.append.
                attempts.append({'url': url, 'error': str(e)})
        else:
            # VI: Khởi tạo cấu trúc dữ liệu results[name] chứa các trường hoặc phần tử dùng bên dưới.
            results[name] = {'status': 'FAILED', 'attempts': attempts}
    passed = all(x['status'] == 'VERIFIED' for x in results.values())
    # VI: Khởi tạo cấu trúc dữ liệu receipt chứa các trường hoặc phần tử dùng bên dưới.
    receipt = {'all_verified': passed, 'files': results, 'archive_created': False}
    if passed:
        with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
            for name in pins:
                # VI: Đọc dữ liệu/cấu hình lưu trữ vào raw bằng (directory / name).read_bytes.
                raw = (directory / name).read_bytes()
                if hashes(raw)['md5'] != pins[name]:
                    # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
                    raise ValueError('file changed before packaging: ' + name)
                z.writestr(name, raw)
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
                raise ValueError('archive integrity failure')
        # VI: Đặt giá trị ban đầu/cấu hình receipt['archive_created'] = True.
        receipt['archive_created'] = True
    # VI: Lưu đầu ra/bằng chứng bằng (directory / 'fetch_receipt.json').write_text.
    (directory / 'fetch_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    return receipt


# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh p.
    p = argparse.ArgumentParser(description=__doc__)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = acquire(a.out)
    print(json.dumps(result, indent=2))
    return 0 if result['all_verified'] else 1


if __name__ == '__main__':
    # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
    raise SystemExit(main())
