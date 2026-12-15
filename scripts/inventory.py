# VI: Kiểm kê tệp, checksum, cấu trúc dữ liệu và thống kê cơ bản.
"""Inspect dataset files and cryptographic checksums without changing source bytes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from zipfile import ZipFile, BadZipFile


# VI: Tính SHA-256 theo luồng để xác minh tệp lớn.
def sha256_file(path):
    # VI: Tính dấu kiểm tra nội dung cho h bằng hashlib.sha256.
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            # VI: Bổ sung dữ liệu vào cấu trúc bằng h.update.
            h.update(chunk)
    return h.hexdigest()


# VI: Lấy mẫu schema để kiểm tra cấu trúc tệp.
def sample_schema(path):
    """Cheap schema preview. File counts and labels require an explicit profile."""
    suffix = path.suffix.lower()
    # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
    try:
        if suffix in ('.csv', '.tsv'):
            with path.open('r', encoding='utf-8-sig', errors='replace', newline='') as f:
                rd = csv.reader(f, delimiter='\t' if suffix == '.tsv' else ',')
                header = next(rd, [])
                return {'format': 'tabular', 'columns': header[:80], 'data_rows': sum(1 for _ in rd)}
        if suffix == '.jsonl':
            with path.open('r', encoding='utf-8-sig', errors='replace') as f:
                line = next((line for line in f if line.strip()), '')
            # VI: Tính obj từ json.loads(line) if line else None.
            obj = json.loads(line) if line else None
            return {'format': 'jsonl', 'top_level_type': type(obj).__name__,
                    'top_level_keys': list(obj)[:80] if isinstance(obj, dict) else []}
        if suffix == '.json' and path.stat().st_size < 50*1024*1024:
            with path.open('r', encoding='utf-8-sig') as f:
                obj = json.load(f)
            return {'format': 'json', 'top_level_type': type(obj).__name__,
                    'top_level_keys': list(obj)[:80] if isinstance(obj, dict) else [],
                    'array_length': len(obj) if isinstance(obj, list) else None}
        if suffix == '.zip':
            with ZipFile(path) as archive:
                members = [info for info in archive.infolist() if not info.is_dir()]
                return {'format': 'zip', 'member_count': len(members),
                        'member_names_preview': [m.filename for m in members[:60]]}
        return {'format': suffix.lstrip('.'), 'schema': 'requires inspection / conversion'}
    except (OSError, UnicodeError, ValueError, BadZipFile, StopIteration) as exc:
        return {'error': str(exc)[:200]}


# VI: Kiểm kê tệp và metadata trong phạm vi đã định.
def inventory(root):
    # VI: Xác định đường dẫn root.
    root = Path(root)
    if not root.is_dir():
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError(f'Directory not found: {root}')
    # VI: Khởi tạo cấu trúc dữ liệu result chứa các trường hoặc phần tử dùng bên dưới.
    result = []
    for p in sorted(x for x in root.rglob('*') if x.is_file()):
        if p.is_symlink() or p.name == '.gitkeep' or any(part in {'.git', '.venv', '__pycache__'} for part in p.relative_to(root).parts):
            # VI: Bỏ phần còn lại của lượt hiện tại và chuyển sang lượt tiếp theo.
            continue
        # VI: Bổ sung dữ liệu vào cấu trúc bằng result.append.
        result.append({'path': p.relative_to(root).as_posix(), 'size_bytes': p.stat().st_size,
                       'sha256': sha256_file(p), 'schema_preview': sample_schema(p)})
    return {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'dataset_root': str(root.resolve()),
            'status': 'PRESENT_UNVERIFIED' if result else 'EMPTY', 'file_count': len(result),
            'files': result, 'note': 'Inventory only; source ownership, license, labels, and ATRDF version not validated.'}


# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh parser.
    parser = argparse.ArgumentParser(description='Record source dataset files, SHA256 and basic schema')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    parser.add_argument('--data-dir', required=True)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    parser.add_argument('--out', default='outputs/dataset_manifest.json')
    args = parser.parse_args()
    output = inventory(args.data_dir)
    # VI: Xác định đường dẫn p.
    p = Path(args.out)
    # VI: Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    p.parent.mkdir(parents=True, exist_ok=True)
    # VI: Lưu đầu ra/bằng chứng bằng p.write_text.
    p.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"Saved {p} with {output['file_count']} file(s). Status: {output['status']}")
    for f in output['files'][:15]:
        print(f" - {f['path']} ({f['size_bytes']:,} bytes) {f['schema_preview'].get('columns', f['schema_preview'].get('format', ''))}")


if __name__ == '__main__':
    main()
