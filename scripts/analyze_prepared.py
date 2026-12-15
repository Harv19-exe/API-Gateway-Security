# VI: Thống kê phân bố nhãn, đặc trưng và nhóm tấn công của CSV đã xử lý.
"""EDA on request-derived ATRDF train data only; excludes raw payload/identity fields."""
import argparse
import json
import hashlib
from pathlib import Path
import pandas as pd

# VI: Khởi tạo cấu trúc dữ liệu FEATURES chứa các trường hoặc phần tử dùng bên dưới.
FEATURES = ['request_bytes', 'http_method', 'endpoint_category', 'url_length',
            'query_param_count','body_bytes','header_count','path_depth']

# VI: Tính thống kê mô tả CSV đã xử lý.
def analyze(csv_path: Path):
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào df bằng pd.read_csv.
    df = pd.read_csv(csv_path)
    if df['label'].isna().any() or set(df['label']) != {'normal','attack'}:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('S0 input must have exactly two explicit internal training labels')
    # VI: Tạo hoặc biến đổi dữ liệu số keys bằng pd.util.hash_pandas_object.
    keys = pd.util.hash_pandas_object(df[FEATURES], index=False)
    typ = df[df.label=='attack'].attack_type.value_counts()
    ambiguous = int((df.groupby(FEATURES,dropna=False).label.nunique() > 1).sum())
    # VI: Khởi tạo cấu trúc dữ liệu source_overlaps chứa các trường hoặc phần tử dùng bên dưới.
    source_overlaps={}
    if 'source_dataset' in df:
        keys_by_source={n:set(keys.loc[g.index].tolist()) for n,g in df.groupby('source_dataset')}
        for a in sorted(keys_by_source):
            for b in sorted(keys_by_source):
                if a < b:source_overlaps[f'{a} vs {b}']=len(keys_by_source[a] & keys_by_source[b])
    return {'rows':len(df),'labels':{str(k):int(v) for k,v in df.label.value_counts().items()},
            'attack_types':{str(k):int(v) for k,v in typ.items()},
            'source_dataset_by_label':{str(a):{str(k):int(v) for k,v in grp.label.value_counts().items()}
                                       for a,grp in df.groupby('source_dataset')} if 'source_dataset' in df else None,
            'http_method':{str(k):int(v) for k,v in df.http_method.value_counts().items()},
            'endpoint_category_top15':{str(k):int(v) for k,v in df.endpoint_category.value_counts().head(15).items()},
            'unique_model_feature_fingerprints':int(keys.nunique()),
            'identical_model_feature_rows':int(keys.duplicated().sum()),
            'feature_equivalence_groups_with_both_labels':ambiguous,
            'overlap_of_model_feature_fingerprints_by_dataset':source_overlaps,
            'null_ratio':{str(k):float(v) for k,v in df.isna().mean().items()},
            'warning':'Features can repeat across campaigns. Grouped feature-hash split blocks identical feature vectors but not related sessions, and apparent input-pattern signal can overstate real-world performance.'}

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh ap.
    ap=argparse.ArgumentParser()
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--csv',default='data/processed/atrdf_s0_train_only.csv')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--out',default='results/real/eda_summary.json')
    args=ap.parse_args()
    result=analyze(Path(args.csv))
    # VI: Xác định đường dẫn out. Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    # VI: Lưu đầu ra/bằng chứng bằng out.write_text.
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'rows':result['rows'],'labels':result['labels'],'attack_types':result['attack_types'],
                      'identical_feature_rows':result['identical_model_feature_rows']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
