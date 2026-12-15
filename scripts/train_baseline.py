# VI: Pipeline Logistic Regression S0: nhóm fingerprint, chia tập, tiền xử lý, chọn ngưỡng validation, đánh giá test.
"""S0: standalone supervised logistic smoke baseline. NOT HRAL, MRG or FT-ANN.

This evolves the original starter's train(...), split_indices(...), and CLI;
it does not train on or claim access to ATRDF. Caller must vet the schema.
"""
import argparse
from pathlib import Path
import json
import hashlib
import time
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, average_precision_score
import joblib

# VI: Danh sách dấu hiệu tên cột bị cấm để tránh đưa nhãn, response hoặc định danh hậu quyết định vào mô hình.
FORBIDDEN_FEATURE_SUBSTRINGS = (
    'label', 'attack', 'ground_truth', 'response', 'http_status', 'status_code',
    'verdict', 'decision', 'client_ip', 'source_ip', 'ip_address', 'session_id',
    'user_id', 'request_id', 'timestamp', 'is_malicious', 'target'
)


# VI: Băm tám đặc trưng model-visible để nhóm các mẫu giống nhau trước khi chia tập.
def feature_fingerprints(frame):
    """Hash model-visible feature rows to audit duplicates across train/val/test."""
    # pandas hashes are deterministic for identical serialized model features within a run.
    # VI: Chuẩn hóa giá trị thiếu và ghép các cột model-visible theo thứ tự để tạo fingerprint ổn định.
    ser = frame.fillna('<NULL>').astype(str).agg('\x1f'.join, axis=1)
    # VI: Băm SHA-256 mỗi dòng đặc trưng; mẫu giống nhau phải nằm chung nhóm.
    return ser.map(lambda text: hashlib.sha256(text.encode('utf-8')).hexdigest()).to_numpy()


# VI: Tách train/validation/test theo nhóm để hạn chế rò rỉ đặc trưng giống hệt.
def split_indices(y, groups=None, seed=42):
    n = len(y)
    # VI: Tạo hoặc biến đổi dữ liệu số idx bằng np.arange.
    idx = np.arange(n)
    if groups is not None:
        if len(set(groups)) < 3:
            # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
            raise ValueError('Need at least three independent groups to split train/validation/test')
        # VI: Chọn khoảng 20% nhóm làm test theo seed, không chia nhóm trùng giữa hai tập.
        spl = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
        trval, te = next(spl.split(idx, y, groups))
        # VI: Tách validation từ phần còn lại (25% nhóm trainval).
        spl2 = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed + 1)
        trpos, vapos = next(spl2.split(trval, y.iloc[trval], groups.iloc[trval]))
        # VI: Khởi tạo cấu trúc dữ liệu (tr, va) chứa các trường hoặc phần tử dùng bên dưới.
        tr, va = trval[trpos], trval[vapos]
        # VI: Tạo tập khóa nhóm ở train, validation và test để kiểm tra giao nhau.
        sets = [set(groups.iloc[part]) for part in (tr, va, te)]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
            raise RuntimeError('Group leakage')
    else:
        trval, te = train_test_split(idx, test_size=.2, random_state=seed, stratify=y)
        tr, va = train_test_split(trval, test_size=.25, random_state=seed + 1, stratify=y.iloc[trval])
    for name, ind in (('train', tr), ('validation', va), ('test', te)):
        if len(np.unique(y.iloc[ind])) != 2:
            # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
            raise ValueError(f'{name} contains only one label; change the group/split strategy after auditing')
    return tr, va, te


# VI: Tính chỉ số phân loại nhị phân từ nhãn thật và dự đoán.
def compute_metrics(y_true, pred, scores):
    # VI: Lấy bốn ô confusion matrix: normal đúng, chặn nhầm, bỏ sót attack và attack phát hiện đúng.
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, pred, labels=[0, 1]).ravel()]
    return {'samples': int(len(y_true)),
            'precision': float(precision_score(y_true, pred, zero_division=0)),
            'recall': float(recall_score(y_true, pred, zero_division=0)),
            'f1': float(f1_score(y_true, pred, zero_division=0)),
            'pr_auc': float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None,
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
            'false_positive_rate': float(fp / (fp + tn)) if fp + tn else None}


# VI: Huấn luyện mô hình theo cấu hình và dữ liệu truyền vào.
def train(csv_path, label, positive_label, features, group_col=None, seed=42,
          attack_type_col=None, demo_only=False):
    # VI: Xác định đường dẫn csv_path.
    csv_path = Path(csv_path)
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào df bằng pd.read_csv.
    df = pd.read_csv(csv_path, low_memory=False)
    # VI: Tính needed từ [label] + features + ([group_col] if group_col else []) + ([attack_type_col] if attack_type_col else []).
    needed = [label] + features + ([group_col] if group_col else []) + ([attack_type_col] if attack_type_col else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError(f'Missing columns: {missing}; available={df.columns.tolist()}')
    if not features or len(set(features)) != len(features):
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('Provide unique nonempty pre-decision features explicitly')
    if any(c in features for c in (label, group_col, attack_type_col) if c is not None):
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('Label, group identifier, or attack type must not appear in features')
    for feature in features:
        normalized = feature.lower().replace('-', '_')
        if any(phrase in normalized for phrase in FORBIDDEN_FEATURE_SUBSTRINGS):
            # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
            raise ValueError(f'Blocked possible leakage or identity field: {feature}')
    if df[label].isna().any():
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('Null labels found')
    observed = set(df[label].astype(str).unique())
    if len(observed) != 2 or str(positive_label) not in observed:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError(f'Exactly two labels required; observed={sorted(observed)}, positive={positive_label!r}')
    if len(df) < 20:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('Need at least 20 records for a basic three-way split')
    y = (df[label].astype(str) == str(positive_label)).astype(int)
    x = df[features].copy()
    fps = feature_fingerprints(x)
    if group_col:
        if df[group_col].isna().any():
            # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
            raise ValueError('Group column contains null IDs; resolve before splitting')
        groups = df[group_col].astype(str)
        # VI: Tính group_strategy từ f'GROUP_COLUMN:{group_col}'.
        group_strategy = f'GROUP_COLUMN:{group_col}'
    else:
        # Keeps exact duplicate model-visible feature rows in the same split.
        # This cannot prevent leakage between related sessions/campaigns.
        # VI: Tạo hoặc biến đổi dữ liệu số groups bằng pd.Series.
        groups = pd.Series(fps, index=df.index)
        # VI: Đặt giá trị ban đầu/cấu hình group_strategy = 'FEATURE_SHA256_GROUPS_NO_SESSION_INFORMATION'.
        group_strategy = 'FEATURE_SHA256_GROUPS_NO_SESSION_INFORMATION'
    tr, va, te = split_indices(y, groups, seed)
    num = [c for c in features if pd.api.types.is_numeric_dtype(x[c])]
    cat = [c for c in features if c not in num]
    # VI: Khởi tạo cấu trúc dữ liệu transformers chứa các trường hoặc phần tử dùng bên dưới.
    transformers = []
    if num:
        # VI: Bổ sung dữ liệu vào cấu trúc bằng transformers.append.
        transformers.append(('num', Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                                              ('scaler', StandardScaler())]), num))
    if cat:
        # VI: Bổ sung dữ liệu vào cấu trúc bằng transformers.append.
        transformers.append(('cat', Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='__UNKNOWN__')),
                                              ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat))
    prep = ColumnTransformer(transformers, sparse_threshold=.3)
    clf = Pipeline([('prep', prep), ('model', LogisticRegression(max_iter=700, class_weight='balanced', random_state=seed))])
    # VI: Ghi mốc đồng hồ begin để đo thời gian.
    begin = time.perf_counter()
    clf.fit(x.iloc[tr], y.iloc[tr])
    # VI: Tính train_seconds từ time.perf_counter() - begin.
    train_seconds = time.perf_counter() - begin
    # VI: Lấy phần dữ liệu clf.predict_proba(x.iloc[va])[:, 1] đưa vào vals.
    vals = clf.predict_proba(x.iloc[va])[:, 1]
    # VI: Tạo hoặc biến đổi dữ liệu số thresholds bằng np.round.
    thresholds = np.round(np.arange(.05, .951, .025), 3)
    # Select using validation alone, preferring higher thresholds on F1 ties.
    threshold = float(max(thresholds, key=lambda t: (f1_score(y.iloc[va], vals >= t, zero_division=0), float(t))))
    val_pred = (vals >= threshold).astype(int)
    # VI: Ghi mốc đồng hồ start để đo thời gian.
    start = time.perf_counter()
    # VI: Lấy phần dữ liệu clf.predict_proba(x.iloc[te])[:, 1] đưa vào scores.
    scores = clf.predict_proba(x.iloc[te])[:, 1]
    # VI: Tính eval_seconds từ time.perf_counter() - start.
    eval_seconds = time.perf_counter() - start
    pred = (scores >= threshold).astype(int)
    fp_sets = [set(fps[part]) for part in (tr, va, te)]
    collision_count = len((fp_sets[0] & fp_sets[1]) | (fp_sets[0] & fp_sets[2]) | (fp_sets[1] & fp_sets[2]))
    # VI: Tính demo_status từ demo_only or 'DEMO_SYNTHETIC' in csv_path.name.upper().
    demo_status = demo_only or 'DEMO_SYNTHETIC' in csv_path.name.upper()
    # VI: Khởi tạo cấu trúc dữ liệu result chứa các trường hoặc phần tử dùng bên dưới.
    result = {
        'status': 'EXPERIMENTAL_BASELINE_NOT_PAPER_REPLICATION',
        'experiment': 'S0_TABULAR_LOGISTIC_SANITY_BASELINE',
        'evidence_type': 'SYNTHETIC_SMOKE_ONLY' if demo_status else 'UNVERIFIED_LOCAL_DATASET_S0',
        'source_file': str(csv_path), 'source_sha256': hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        'model': 'LogisticRegression + selected pre-decision features (NOT HRAL/MRG/FT-ANN)',
        'features': features, 'numeric_features': num, 'categorical_features': cat,
        'positive_label': str(positive_label), 'observed_labels': sorted(observed),
        'group_split_column': group_col, 'group_strategy': group_strategy, 'seed': seed,
        'samples': {'train': len(tr), 'validation': len(va), 'test': len(te)},
        'class_counts': {name: {'benign': int((y.iloc[ind] == 0).sum()), 'attack': int((y.iloc[ind] == 1).sum())}
                         for name, ind in (('train', tr), ('validation', va), ('test', te))},
        'validation_selected_threshold': threshold,
        'validation': compute_metrics(y.iloc[va], val_pred, vals),
        'test': compute_metrics(y.iloc[te], pred, scores),
        'duplicate_feature_fingerprints_across_splits': collision_count,
        'leakage_warning': ('Identical feature vectors exist across splits; group identities alone do not block duplicates.'
                            if collision_count else None),
        'fit_seconds': train_seconds, 'test_batch_eval_seconds': float(eval_seconds),
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'pandas': pd.__version__, 'scikit_learn': sklearn.__version__},
        'split_indices': {name: [int(i) for i in ind] for name, ind in (('train', tr), ('validation', va), ('test', te))},
        'warning': 'S0 not a paper reproduction. Synthetic results are not scientific evidence; batch time is NOT live p95 Gateway latency.'
    }
    if attack_type_col:
        types = df.iloc[te][attack_type_col].fillna('<MISSING>').astype(str).to_numpy()
        # VI: Khởi tạo cấu trúc dữ liệu result['test_recall_by_attack_type'] chứa các trường hoặc phần tử dùng bên dưới.
        result['test_recall_by_attack_type'] = {}
        for attack in sorted(set(types)):
            # VI: Tính mask từ (types == attack) & (y.iloc[te].to_numpy() == 1).
            mask = (types == attack) & (y.iloc[te].to_numpy() == 1)
            if mask.any():
                # VI: Khởi tạo cấu trúc dữ liệu result['test_recall_by_attack_type'][attack] chứa các trường hoặc phần tử dùng bên dưới.
                result['test_recall_by_attack_type'][attack] = {'n': int(mask.sum()), 'recall': float(pred[mask].mean())}
    return clf, result


# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh ap.
    ap = argparse.ArgumentParser(description='Run separate tabular sanity baseline S0; NOT MRG')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--csv', required=True)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--label', required=True)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--positive-label', required=True)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--features', nargs='+', required=True)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--group-col')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--attack-type')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--demo-only', action='store_true', help='Explicitly tag synthetic data')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--seed', type=int, default=42)
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    ap.add_argument('--out-dir', default='outputs/baseline')
    a = ap.parse_args()
    model, result = train(a.csv, a.label, a.positive_label, a.features, a.group_col, a.seed,
                          a.attack_type, a.demo_only)
    # VI: Xác định đường dẫn dest.
    dest = Path(a.out_dir)
    # VI: Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    dest.mkdir(parents=True, exist_ok=True)
    # Split indices refer to this hashed input CSV; do not include raw group IDs.
    # VI: Lưu đầu ra/bằng chứng bằng (dest / 'split_indices.json').write_text.
    (dest / 'split_indices.json').write_text(json.dumps({'source_sha256': result['source_sha256'],
        'split_indices': result['split_indices']}, indent=2), encoding='utf-8')
    # Avoid large duplication of index lists in metrics report.
    result.pop('split_indices')
    # VI: Lưu đầu ra/bằng chứng bằng (dest / 'metrics.json').write_text.
    (dest / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    # VI: Lưu đầu ra/bằng chứng bằng joblib.dump.
    joblib.dump(model, dest / 'model.joblib')
    print(json.dumps({'status': result['status'], 'evidence_type': result['evidence_type'],
                      'sizes': result['samples'], 'threshold': result['validation_selected_threshold'],
                      'test_metrics': result['test']}, indent=2, ensure_ascii=False))
    print('Outputs:', dest)


if __name__ == '__main__':
    main()
