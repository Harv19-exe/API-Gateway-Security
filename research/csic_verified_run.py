# VI: Chuẩn hóa định dạng xuống dòng có kiểm tra checksum trước khi chạy CSIC.
"""Reproduce the frozen CSIC protocol from byte-identical or LF-only uploads."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from research.external_protocol import FILES, load_verified, split_rows, run_models, SEED
from research.external_gate import assess


# VI: Chuẩn hóa byte xuống dòng và xác minh bằng checksum tham chiếu trước khi chấp nhận.
def normalize(raw, expected_md5):
    if hashlib.md5(raw).hexdigest() == expected_md5:
        return raw, 'none'
    # A mirror may store LF instead of CRLF. Never accept a content mismatch.
    if b'\r' not in raw:
        fixed = raw.replace(b'\n', b'\r\n')
        if hashlib.md5(fixed).hexdigest() == expected_md5:
            return fixed, 'LF to CRLF only'
    # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
    raise ValueError('MD5 mismatch after permitted newline conversion')


# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh p.
    p = argparse.ArgumentParser(description=__doc__)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p.add_argument('--data', type=Path, required=True)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise SystemExit('output exists; no overwrite')
    # VI: Khởi tạo cấu trúc dữ liệu provenance chứa các trường hoặc phần tử dùng bên dưới.
    provenance = {}
    with tempfile.TemporaryDirectory() as tmp:
        # VI: Xác định đường dẫn d.
        d = Path(tmp)
        for name, (_, pin) in FILES.items():
            # VI: Tính source từ a.data / name.
            source = a.data / name
            if not source.is_file():
                # VI: Tính source từ a.data / ('csic_2010_' + name).
                source = a.data / ('csic_2010_' + name)
            # VI: Đọc dữ liệu/cấu hình lưu trữ vào raw bằng source.read_bytes.
            raw = source.read_bytes()
            fixed, transformation = normalize(raw, pin)
            # VI: Lưu đầu ra/bằng chứng bằng (d / name).write_bytes.
            (d / name).write_bytes(fixed)
            # VI: Khởi tạo cấu trúc dữ liệu provenance[name] chứa các trường hoặc phần tử dùng bên dưới.
            provenance[name] = {'uploaded_sha256': hashlib.sha256(raw).hexdigest(), 'verified_sha256': hashlib.sha256(fixed).hexdigest(), 'verified_md5': pin, 'transformation': transformation, 'uploaded_bytes': len(raw), 'verified_bytes': len(fixed)}
        rows, checks = load_verified(d)
        sp, y, meta = split_rows(*rows)
        print('Verified input. Test counts:', meta['test_counts'], flush=True)
        out = run_models(sp, y, 'exact')
    # VI: Khởi tạo cấu trúc dữ liệu receipt chứa các trường hoặc phần tử dùng bên dưới.
    receipt = {'scope': 'CSIC normal-only local adaptation; deduplicated test; not zero-shot or paper reproduction', 'seed': SEED, 'backend': 'exact', 'input': checks, 'models': out}
    gate = assess(receipt, meta)
    # VI: Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    a.out.mkdir(parents=True, exist_ok=False)
    for name, obj in [('metrics',receipt), ('split',meta), ('gate',gate), ('provenance',provenance)]:
        # VI: Lưu đầu ra/bằng chứng bằng (a.out / (name + '.json')).write_text.
        (a.out / (name + '.json')).write_text(json.dumps(obj,indent=2))
    print('Saved:', a.out, flush=True)

if __name__ == '__main__':
    main()
