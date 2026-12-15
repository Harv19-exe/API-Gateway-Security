# VI: Kiểm kê trùng nội dung mô hình nhìn thấy giữa các phân vùng CSIC.
"""Post-hoc overlap diagnostic, not a change to the frozen CSIC protocol."""
import argparse
import json
import tempfile
from pathlib import Path
from research.csic_verified_run import normalize
from research.external_protocol import FILES, load_verified, split_rows
from research.refine_hybrid import fingerprint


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
    with tempfile.TemporaryDirectory() as tmp:
        # VI: Xác định đường dẫn d.
        d = Path(tmp)
        for name, (_, pin) in FILES.items():
            # VI: Đọc dữ liệu/cấu hình lưu trữ vào raw bằng (a.data / name).read_bytes.
            raw = (a.data / name).read_bytes()
            # VI: Lưu đầu ra/bằng chứng bằng (d / name).write_bytes.
            (d / name).write_bytes(normalize(raw, pin)[0])
        rows, _ = load_verified(d)
        sp, _, meta = split_rows(*rows)
    # VI: Tạo hoặc xử lý dữ liệu trung gian cho quy trình/ca kiểm thử này.
    def f(r):
        return fingerprint({**r, 'headers': {k: v for k,v in r['headers'].items() if k not in {'cookie','set-cookie','authorization'}}}).hex()
    fs = {k: [f(r) for r in v] for k,v in sp.items()}
    tr = set().union(*(set(fs[k]) for k in ('reference','rank','cal')))
    ref = set(fs['reference']); test=fs['test']; n=meta['test_counts'][0]
    # VI: Khởi tạo cấu trúc dữ liệu report chứa các trường hoặc phần tử dùng bên dưới.
    report={'scope':'Post-hoc diagnostic: method + normalized payload after excluding cookie/set-cookie/authorization; no model or split changes. Not a near-duplicate audit.', 'unique_content':{k:len(set(v)) for k,v in fs.items()},'test_seen_in_reference':{'normal':sum(f in ref for f in test[:n]),'anomalous':sum(f in ref for f in test[n:])},'test_seen_in_any_learning_partition':{'normal':sum(f in tr for f in test[:n]),'anomalous':sum(f in tr for f in test[n:])},'test_content_conflicting_labels':len(set(test[:n])&set(test[n:])),'test_counts':meta['test_counts']}
    with a.out.open('x', encoding='utf-8') as fp:
        # VI: Lưu đầu ra/bằng chứng bằng json.dump.
        json.dump(report,fp,indent=2)

if __name__=='__main__':
    main()
