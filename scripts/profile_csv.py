# VI: Kiểm kê schema, nhãn và mức trùng của CSV.
"""Profile flat CSV data, preserving original files and unverified label mappings."""
import argparse
import json
from pathlib import Path
import pandas as pd
from inventory import sha256_file


# VI: Thống kê nhãn, schema, dữ liệu thiếu và trùng theo cấu hình.
def profile(path, label=None, attack_type=None, endpoint_col=None):
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào df bằng pd.read_csv.
    df = pd.read_csv(path, low_memory=False)
    # VI: Khởi tạo cấu trúc dữ liệu ret chứa các trường hoặc phần tử dùng bên dưới.
    ret = {'filename': Path(path).name, 'sha256': sha256_file(path),
           'rows': len(df), 'columns': len(df.columns), 'field_names': df.columns.tolist(),
           'missing_ratio': {str(k): round(float(v), 6) for k,v in df.isna().mean().items()},
           'dtypes': {str(k): str(v) for k,v in df.dtypes.items()},
           'duplicate_full_rows': int(df.duplicated().sum()),
           'warning': 'Dataset labels and pre-decision-only feature availability require manual verification; duplicates and campaign leakage must be audited.'}
    for col, name in ((label, 'label_distribution'), (attack_type, 'attack_type_distribution')):
        if col:
            if col not in df:
                # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
                raise ValueError(f'Missing {name} column {col!r}; columns={df.columns.tolist()}')
            ret[name] = {str(k): int(v) for k, v in df[col].fillna('<MISSING>').astype(str).value_counts().items()}
            ret[f'{name}_missing_count'] = int(df[col].isna().sum())
    if endpoint_col:
        if endpoint_col not in df:
            # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
            raise ValueError(f'Missing endpoint column {endpoint_col!r}')
        ret['unique_endpoints'] = int(df[endpoint_col].nunique(dropna=True))
    return ret


# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh ap.
    ap = argparse.ArgumentParser()
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--csv', required=True)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--label')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--attack-type')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--endpoint-col')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--out', default='outputs/profile.json')
    a = ap.parse_args()
    result = profile(a.csv, a.label, a.attack_type, a.endpoint_col)
    # VI: Xác định đường dẫn p.
    p = Path(a.out)
    # VI: Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    p.parent.mkdir(parents=True, exist_ok=True)
    # VI: Lưu đầu ra/bằng chứng bằng p.write_text.
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'rows': result['rows'], 'columns': result['columns'], 'label_distribution': result.get('label_distribution')}, ensure_ascii=False, indent=2))
    print('Saved:', p)


if __name__ == '__main__':
    main()
