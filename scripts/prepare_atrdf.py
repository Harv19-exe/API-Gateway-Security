# VI: Đọc JSON theo luồng, trích tám đặc trưng request-only và tách challenge chưa có nhãn.
"""Audit user-supplied ATRDF-like JSON archives, and prepare S0 request-only data.

Do not assume that repository challenge validation examples are negatives:
missing Attack_Tag in *_val.json means UNKNOWN, not benign.
Train rows without Attack_Tag are treated as presumed benign, pending dataset documentation.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl

# VI: Khởi tạo cấu trúc dữ liệu FEATURES chứa các trường hoặc phần tử dùng bên dưới.
FEATURES = ('request_bytes', 'http_method', 'endpoint_category', 'url_length',
            'query_param_count', 'body_bytes', 'header_count', 'path_depth')
# VI: Khởi tạo cấu trúc dữ liệu HEADER_EXCLUSIONS chứa các trường hoặc phần tử dùng bên dưới.
HEADER_EXCLUSIONS = {'x-attack-tag', 'attack_tag'}


# VI: Đọc mảng JSON từng phần để tránh nạp toàn bộ tệp lớn vào RAM.
def stream_array(path: Path, block_size: int = 1 << 18):
    """Stream top-level JSON array without loading the complete archive into RAM."""
    # VI: Tạo decoder để phân tích một JSON object ở vị trí hiện tại.
    decoder = json.JSONDecoder()
    with Path(path).open('r', encoding='utf-8') as file:
        # VI: Bộ đệm, vị trí đọc và cờ xác định đã qua dấu mở mảng.
        buffer, pos, started = '', 0, False
        # VI: Lặp khối xử lý khi điều kiện True còn đúng.
        while True:
            if pos >= len(buffer) or len(buffer) - pos < 1024:
                # VI: Giữ phần chưa xử lý rồi đọc thêm một block từ file lớn.
                buffer = buffer[pos:] + file.read(block_size)
                # VI: Đặt giá trị ban đầu/cấu hình pos = 0.
                pos = 0
                if not buffer:
                    # VI: Kết thúc hàm, không trả dữ liệu.
                    return
            # VI: Lặp khối xử lý khi điều kiện pos < len(buffer) and buffer[pos] in ', \r\n\t' còn đúng.
            while pos < len(buffer) and buffer[pos] in ', \r\n\t':
                # VI: Cập nhật pos bằng giá trị 1 theo phép Add.
                pos += 1
            if pos == len(buffer):
                # VI: Bỏ phần còn lại của lượt hiện tại và chuyển sang lượt tiếp theo.
                continue
            if not started:
                if buffer[pos] != '[':
                    # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
                    raise ValueError(f'{path}: expected JSON array')
                # VI: Đặt giá trị ban đầu/cấu hình started = True.
                started = True
                # VI: Cập nhật pos bằng giá trị 1 theo phép Add.
                pos += 1
                # VI: Bỏ phần còn lại của lượt hiện tại và chuyển sang lượt tiếp theo.
                continue
            if buffer[pos] == ']':
                # VI: Kết thúc hàm, không trả dữ liệu.
                return
            # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
            try:
                # VI: Giải mã object hiện tại; finish là vị trí kết thúc để tiếp tục đọc.
                obj, finish = decoder.raw_decode(buffer, pos)
            except json.JSONDecodeError:
                # VI: Nếu object cắt qua ranh giới block, nạp thêm dữ liệu để thử lại.
                more = file.read(block_size)
                if not more:
                    # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
                    raise ValueError(f'{path}: malformed or truncated JSON') from None
                # VI: Tính buffer từ buffer[pos:] + more.
                buffer = buffer[pos:] + more
                # VI: Đặt giá trị ban đầu/cấu hình pos = 0.
                pos = 0
                # VI: Bỏ phần còn lại của lượt hiện tại và chuyển sang lượt tiếp theo.
                continue
            if not isinstance(obj, dict):
                # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
                raise ValueError(f'{path}: entries must be objects')
            # VI: Trả lần lượt từng object cho nơi gọi mà không giữ toàn bộ JSON trong bộ nhớ.
            yield obj
            # VI: Tính pos từ finish.
            pos = finish


# VI: Chuyển giá trị đầu vào về chuỗi an toàn cho bước xử lý.
def safe_text(value):
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return str(value)


# VI: Trích đặc trưng từ request trước khi backend phản hồi; không dùng nhãn/response làm feature.
def derive(row: dict):
    """Return request-only pre-response features; never uses response or Attack_Tag."""
    # VI: Lấy request gốc; không lấy response hậu quyết định.
    req = row.get('request')
    if not isinstance(req, dict):
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('Missing request object')
    # VI: Lấy URL dưới dạng chuỗi cho bước tính đặc trưng.
    url = safe_text(req.get('url'))
    # VI: Chuẩn hóa HTTP method về chữ hoa.
    method = safe_text(req.get('method')).upper()
    # VI: Lấy body dưới dạng văn bản để tính kích thước UTF-8.
    body = safe_text(req.get('body'))
    # VI: Tính headers từ req.get('headers') or {}.
    headers = req.get('headers') or {}
    if not isinstance(headers, dict):
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('request.headers must be an object')
    # Attack_Tag is dataset annotation; deliberately exclude it and any header annotations.
    # VI: Loại header chứa nhãn/metadata bị cấm để tránh rò rỉ thông tin.
    available_headers = {str(k): safe_text(v) for k, v in headers.items()
                         if str(k).lower() not in HEADER_EXCLUSIONS}
    # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
    try:
        u = urlsplit(url)
        # VI: Tính path từ u.path.
        path = u.path
        # VI: Lấy đoạn path đầu tiên làm nhóm endpoint; dùng __root__ cho đường dẫn gốc.
        category = path.strip('/').split('/')[0] if path.strip('/') else '__root__'
        # VI: Đếm số cặp query parameter, kể cả giá trị rỗng.
        query_count = len(parse_qsl(u.query, keep_blank_values=True))
    except ValueError:
        # VI: Khởi tạo cấu trúc dữ liệu (path, category, query_count) chứa các trường hoặc phần tử dùng bên dưới.
        path, category, query_count = '', '__invalid_url__', 0
    # VI: Tính tổng byte UTF-8 của URL, body và header được phép; không bao gồm response.
    bytes_count = len(url.encode('utf-8')) + len(body.encode('utf-8')) + sum(
        len(k.encode('utf-8')) + len(v.encode('utf-8')) for k, v in available_headers.items())
    # VI: Trả tám đặc trưng đầu vào: byte request, method, nhóm endpoint, byte URL, số query, byte body, số header và độ sâu path.
    return {'request_bytes': bytes_count, 'http_method': method,
            'endpoint_category': category[:120], 'url_length': len(url.encode('utf-8')),
            'query_param_count': query_count, 'body_bytes': len(body.encode('utf-8')),
            'header_count': len(available_headers), 'path_depth': len([s for s in path.split('/') if s])}


# VI: Tính SHA-256 theo luồng để xác minh tệp lớn.
def sha256_file(path: Path):
    # VI: Tính dấu kiểm tra nội dung cho d bằng hashlib.sha256.
    d = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            # VI: Bổ sung dữ liệu vào cấu trúc bằng d.update.
            d.update(block)
    return d.hexdigest()


# VI: Kiểm tra đủ tám JSON, kiểm kê nhãn và xuất đặc trưng train-only kèm audit/checksum nguồn.
def prepare(json_dir: Path, csv_out: Path, audit_path: Path, source_zip: Path | None = None):
    paths = sorted(Path(json_dir).glob('dataset_*_*.json'))
    if len(paths) != 8:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError(f'Expected eight original JSON files, found {len(paths)}: {[p.name for p in paths]}')
    # VI: Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    # VI: Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    # VI: Khởi tạo bộ đếm tần suất all_types.
    all_types = collections.Counter()
    # VI: Khởi tạo cấu trúc dữ liệu file_rows chứa các trường hoặc phần tử dùng bên dưới.
    file_rows = []
    # VI: Khởi tạo bộ đếm tần suất total.
    total = collections.Counter()
    with csv_out.open('w', newline='', encoding='utf-8') as fo:
        writer = csv.DictWriter(fo, fieldnames=['label','attack_type','source_dataset', *FEATURES])
        writer.writeheader()
        for path in paths:
            # VI: Tính split từ 'train' if path.stem.endswith('_train') else 'challenge_validation_unlabeled'.
            split = 'train' if path.stem.endswith('_train') else 'challenge_validation_unlabeled'
            # VI: Khởi tạo bộ đếm tần suất counts.
            counts = collections.Counter()
            # VI: Khởi tạo bộ đếm tần suất types.
            types = collections.Counter()
            # VI: Khởi tạo bộ đếm tần suất status.
            status = collections.Counter()
            # VI: Khởi tạo bộ đếm tần suất reqkeys.
            reqkeys = collections.Counter()
            # VI: Đặt giá trị ban đầu/cấu hình response_seen = 0.
            response_seen = 0
            for idx, obj in enumerate(stream_array(path)):
                request = obj.get('request')
                if not isinstance(request, dict):
                    # VI: Cập nhật counts['invalid_request'] bằng giá trị 1 theo phép Add.
                    counts['invalid_request'] += 1
                    # VI: Bỏ phần còn lại của lượt hiện tại và chuyển sang lượt tiếp theo.
                    continue
                # VI: Cập nhật counts['rows'] bằng giá trị 1 theo phép Add.
                counts['rows'] += 1
                # VI: Bổ sung dữ liệu vào cấu trúc bằng reqkeys.update.
                reqkeys.update(request.keys())
                # VI: Cập nhật response_seen bằng giá trị int('response' in obj) theo phép Add.
                response_seen += int('response' in obj)
                # VI: Tính label_present từ 'Attack_Tag' in request.
                label_present = 'Attack_Tag' in request
                # VI: Cập nhật counts['attack_tag_present' if label_present else 'attack_tag_absent'] bằng giá trị 1 theo phép Add.
                counts['attack_tag_present' if label_present else 'attack_tag_absent'] += 1
                if label_present:
                    t = safe_text(request.get('Attack_Tag'))
                    # VI: Cập nhật types[t] bằng giá trị 1 theo phép Add.
                    types[t] += 1
                    # VI: Cập nhật all_types[t] bằng giá trị 1 theo phép Add.
                    all_types[t] += 1
                if isinstance(obj.get('response'), dict):
                    # VI: Cập nhật status[safe_text(obj['response'].get('status_code'))] bằng giá trị 1 theo phép Add.
                    status[safe_text(obj['response'].get('status_code'))] += 1
                if split == 'train':
                    writer.writerow({'label': 'attack' if label_present else 'normal',
                                     'attack_type': safe_text(request.get('Attack_Tag')) if label_present else '',
                                     'source_dataset': path.name.replace('_train.json', ''),
                                     **derive(obj)})
                    # VI: Cập nhật total['labeled_training_rows'] bằng giá trị 1 theo phép Add.
                    total['labeled_training_rows'] += 1
                    # VI: Cập nhật total['train_attack_tag_present' if label_present else 'train_attack_tag_absent'] bằng giá trị 1 theo phép Add.
                    total['train_attack_tag_present' if label_present else 'train_attack_tag_absent'] += 1
                else:
                    # VI: Cập nhật total['challenge_validation_rows'] bằng giá trị 1 theo phép Add.
                    total['challenge_validation_rows'] += 1
                    # VI: Cập nhật total['challenge_val_tag_present' if label_present else 'challenge_val_tag_absent'] bằng giá trị 1 theo phép Add.
                    total['challenge_val_tag_present' if label_present else 'challenge_val_tag_absent'] += 1
            # VI: Bổ sung dữ liệu vào cấu trúc bằng file_rows.append.
            file_rows.append({'file': path.name, 'sha256': sha256_file(path),
                              'bytes': path.stat().st_size, 'source_split': split,
                              'counts': dict(counts), 'attack_types': dict(types),
                              'request_keys_count': dict(reqkeys), 'response_object_seen': response_seen,
                              'response_status_code_distribution': dict(status)})
            print(path.name, dict(counts), dict(types), flush=True)
    # VI: Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
    out = {'source': 'user-supplied dataset.zip; GitHub source/commit/license NOT verified online',
           'source_zip': str(source_zip) if source_zip else None,
           'source_zip_sha256': sha256_file(source_zip) if source_zip else None,
           'label_mapping': {'training_tag_present': 'attack',
                             'training_tag_absent': 'presumed normal, verify documentation',
                             'challenge_validation_tag_absent': 'UNKNOWN, NOT a negative label'},
           'counts': dict(total), 'attack_types_from_train_and_challenge_val': dict(all_types),
           'files': file_rows, 'features': list(FEATURES),
           'derived_csv': {'path': str(csv_out), 'sha256': sha256_file(csv_out), 'bytes':csv_out.stat().st_size},
           'limitation': 'No separate ground-truth test; S0 train/test is an internal split of original train. Challenge validation is excluded.'}
    # VI: Lưu đầu ra/bằng chứng bằng audit_path.write_text.
    audit_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    return out


# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh ap.
    ap=argparse.ArgumentParser()
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--json-dir', required=True)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--csv-out', default='data/processed/atrdf_s0_train_only.csv')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--audit-out', default='results/real/atrdf_audit.json')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--source-zip')
    a=ap.parse_args()
    out=prepare(Path(a.json_dir),Path(a.csv_out),Path(a.audit_out),Path(a.source_zip) if a.source_zip else None)
    print('TOTALS',out['counts'])

if __name__=='__main__':main()
