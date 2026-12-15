# VI: Bộ kiểm thử tự động của audit_improvements; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
"""Additional tests for safely reusing the supplied Starter (no real ATRDF involved)."""
# VI: Nạp sys để sử dụng các kiểu/hàm cần thiết.
import sys
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
import pytest
# VI: Thực hiện sys.path.insert để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
# VI: Nạp inventory, sha256_file từ inventory để sử dụng các kiểu/hàm cần thiết.
from inventory import inventory, sha256_file
from make_demo import make_sample
from profile_csv import profile
from train_baseline import train, split_indices, feature_fingerprints


# VI: Ca kiểm thử: demo is tái lập. Đối chiếu bằng các assert bên dưới.
def test_demo_is_deterministic(tmp_path):
    # VI: Khởi tạo cấu trúc dữ liệu (a, b) chứa các trường hoặc phần tử dùng bên dưới.
    a, b = tmp_path / 'a.csv', tmp_path / 'b.csv'
    # VI: Thực hiện make_sample để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    make_sample(a, seed=42)
    # VI: Thực hiện make_sample để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    make_sample(b, seed=42)
    # VI: Xác minh điều kiện sha256_file(a) == sha256_file(b); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert sha256_file(a) == sha256_file(b)


# VI: Ca kiểm thử: demo khác seed. Đối chiếu bằng các assert bên dưới.
def test_demo_different_seeds(tmp_path):
    # VI: Khởi tạo cấu trúc dữ liệu (a, b) chứa các trường hoặc phần tử dùng bên dưới.
    a, b = tmp_path / 'a.csv', tmp_path / 'b.csv'
    # VI: Thực hiện make_sample để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    make_sample(a, seed=42)
    # VI: Thực hiện make_sample để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    make_sample(b, seed=7)
    # VI: Xác minh điều kiện sha256_file(a) != sha256_file(b); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert sha256_file(a) != sha256_file(b)


# VI: Ca kiểm thử: gốc demo dòng. Đối chiếu bằng các assert bên dưới.
def test_original_demo_rows(tmp_path):
    # VI: Gọi make_sample và lưu kết quả vào p.
    p = make_sample(tmp_path / 'DEMO_SYNTHETIC_ONLY.csv')
    # VI: Xác minh điều kiện len(pd.read_csv(p)) == 400; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert len(pd.read_csv(p)) == 400


# VI: Ca kiểm thử: kiểm kê rỗng. Đối chiếu bằng các assert bên dưới.
def test_inventory_empty(tmp_path):
    # VI: Thực hiện (tmp_path / '.gitkeep').touch để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    (tmp_path / '.gitkeep').touch()
    # VI: Gọi inventory và lưu kết quả vào a.
    a = inventory(tmp_path)
    # VI: Xác minh điều kiện a['file_count'] == 0 and a['status'] == 'EMPTY'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert a['file_count'] == 0 and a['status'] == 'EMPTY'


# VI: Ca kiểm thử: kiểm kê ZIP tệp con. Đối chiếu bằng các assert bên dưới.
def test_inventory_zip_members(tmp_path):
    # VI: Quản lý tài nguyên/ngữ cảnh zipfile.ZipFile(tmp_path / 'a.zip', 'w'); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with zipfile.ZipFile(tmp_path / 'a.zip', 'w') as z:
        # VI: Thực hiện z.writestr để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
        z.writestr('folder/a.json', '{}')
    # VI: Gọi inventory và lưu kết quả vào r.
    r = inventory(tmp_path)
    # VI: Xác minh điều kiện r['file_count'] == 1 and r['files'][0]['schema_preview']['member_count'] == 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert r['file_count'] == 1 and r['files'][0]['schema_preview']['member_count'] == 1


# VI: Ca kiểm thử: kiểm kê số đếm CSV and loại bỏ Git. Đối chiếu bằng các assert bên dưới.
def test_inventory_counts_csv_and_excludes_git(tmp_path):
    # VI: Lưu đầu ra/bằng chứng bằng (tmp_path / 'a.csv').write_text.
    (tmp_path / 'a.csv').write_text('a,b\n1,2\n3,4\n', encoding='utf8')
    # VI: Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    (tmp_path / '.git').mkdir()
    # VI: Lưu đầu ra/bằng chứng bằng (tmp_path / '.git' / 'config').write_text.
    (tmp_path / '.git' / 'config').write_text('secret')
    # VI: Xác minh điều kiện inventory(tmp_path)['files'][0]['schema_preview']['data_rows'] == 2; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert inventory(tmp_path)['files'][0]['schema_preview']['data_rows'] == 2
    # VI: Xác minh điều kiện inventory(tmp_path)['file_count'] == 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert inventory(tmp_path)['file_count'] == 1


# VI: Ca kiểm thử: thống kê tấn công loại and trùng lặp. Đối chiếu bằng các assert bên dưới.
def test_profile_attack_types_and_duplicates(tmp_path):
    # VI: Tính path từ tmp_path / 'a.csv'.
    path = tmp_path / 'a.csv'
    # VI: Lưu đầu ra/bằng chứng bằng path.write_text.
    path.write_text('label,attack_type,endpoint\nattack,xss,/x\nattack,xss,/x\nbenign,none,/y\n')
    # VI: Gọi profile và lưu kết quả vào res.
    res = profile(path, label='label', attack_type='attack_type', endpoint_col='endpoint')
    # VI: Xác minh điều kiện res['rows'] == 3 and res['duplicate_full_rows'] == 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert res['rows'] == 3 and res['duplicate_full_rows'] == 1
    # VI: Xác minh điều kiện res['attack_type_distribution']['xss'] == 2; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert res['attack_type_distribution']['xss'] == 2
    # VI: Xác minh điều kiện res['unique_endpoints'] == 2; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert res['unique_endpoints'] == 2


# VI: Ca kiểm thử: thống kê thiếu nhãn bị từ chối. Đối chiếu bằng các assert bên dưới.
def test_profile_missing_label_rejected(tmp_path):
    # VI: Tính p từ tmp_path / 'x.csv'.
    p = tmp_path / 'x.csv'
    # VI: Lưu đầu ra/bằng chứng bằng p.write_text.
    p.write_text('a\n1\n')
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError, match='Missing'); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError, match='Missing'):
        # VI: Thực hiện profile để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
        profile(p, label='label')


# VI: Ca kiểm thử: rò rỉ đặc trưng bị từ chối. Đối chiếu bằng các assert bên dưới.
@pytest.mark.parametrize('leaky', ['response_bytes', 'http_status', 'client_ip_address', 'session_id', 'attack_type', 'ground_truth', 'timestamp'])
def test_leakage_feature_rejected(tmp_path, leaky):
    # VI: Gọi make_sample và lưu kết quả vào p.
    p = make_sample(tmp_path / 'DEMO_SYNTHETIC_ONLY.csv')
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào df bằng pd.read_csv.
    df = pd.read_csv(p)
    # VI: Đặt giá trị ban đầu/cấu hình df[leaky] = 1.
    df[leaky] = 1
    # VI: Lưu đầu ra/bằng chứng bằng df.to_csv.
    df.to_csv(p, index=False)
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError, match='Blocked|must not appear'); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError, match='Blocked|must not appear'):
        # VI: Thực hiện train để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
        train(p, 'label', 'attack', [leaky, 'request_bytes'], group_col='client_group')


# VI: Ca kiểm thử: chia tập nhóm không giao nhau. Đối chiếu bằng các assert bên dưới.
def test_split_group_disjoint():
    # VI: Tạo hoặc biến đổi dữ liệu số y bằng pd.Series.
    y = pd.Series(np.repeat(np.arange(20) % 2, 4))
    # VI: Tạo hoặc biến đổi dữ liệu số groups bằng pd.Series.
    groups = pd.Series(np.repeat([f'group{i}' for i in range(20)], 4))
    # VI: Gọi split_indices và lưu kết quả vào (tr, va, te).
    tr, va, te = split_indices(y, groups, 42)
    # VI: Xác minh điều kiện not set(groups.iloc[tr]) & set(groups.iloc[va]); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert not (set(groups.iloc[tr]) & set(groups.iloc[va]))
    # VI: Xác minh điều kiện not set(groups.iloc[tr]) & set(groups.iloc[te]); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert not (set(groups.iloc[tr]) & set(groups.iloc[te]))
    # VI: Xác minh điều kiện not set(groups.iloc[va]) & set(groups.iloc[te]); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert not (set(groups.iloc[va]) & set(groups.iloc[te]))


# VI: Ca kiểm thử: fingerprint lặp giống nhau vector. Đối chiếu bằng các assert bên dưới.
def test_fingerprint_repeated_identical_vectors():
    # VI: Tạo hoặc biến đổi dữ liệu số X bằng pd.DataFrame.
    X = pd.DataFrame({'a': [1, 1, 2], 'b': ['y', 'y', 'x']})
    # VI: Gọi feature_fingerprints và lưu kết quả vào h.
    h = feature_fingerprints(X)
    # VI: Xác minh điều kiện h[0] == h[1] != h[2]; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert h[0] == h[1] != h[2]


# VI: Ca kiểm thử: chưa gặp dương nhãn bị từ chối. Đối chiếu bằng các assert bên dưới.
def test_unknown_positive_label_rejected(tmp_path):
    # VI: Gọi make_sample và lưu kết quả vào p.
    p = make_sample(tmp_path / 'DEMO_SYNTHETIC_ONLY.csv')
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError, match='Exactly two labels required'); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError, match='Exactly two labels required'):
        # VI: Thực hiện train để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
        train(p, 'label', 'unknown', ['request_bytes'])


# VI: Ca kiểm thử: nhóm thiếu bị từ chối. Đối chiếu bằng các assert bên dưới.
def test_group_missing_rejected(tmp_path):
    # VI: Gọi make_sample và lưu kết quả vào p.
    p = make_sample(tmp_path / 'DEMO_SYNTHETIC_ONLY.csv')
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào df bằng pd.read_csv.
    df = pd.read_csv(p)
    # VI: Đặt giá trị ban đầu/cấu hình df.loc[0, 'client_group'] = None.
    df.loc[0, 'client_group'] = None
    # VI: Lưu đầu ra/bằng chứng bằng df.to_csv.
    df.to_csv(p, index=False)
    # VI: Quản lý tài nguyên/ngữ cảnh pytest.raises(ValueError, match='null IDs'); tự kết thúc ngữ cảnh khi ra khỏi khối.
    with pytest.raises(ValueError, match='null IDs'):
        # VI: Thực hiện train để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
        train(p, 'label', 'attack', ['request_bytes'], group_col='client_group')


# VI: Ca kiểm thử: chia tập metrics and trạng thái. Đối chiếu bằng các assert bên dưới.
def test_split_metrics_and_status(tmp_path):
    # VI: Gọi make_sample và lưu kết quả vào p.
    p = make_sample(tmp_path / 'DEMO_SYNTHETIC_ONLY.csv')
    # VI: Gọi train và lưu kết quả vào (_, result).
    _, result = train(p, 'label', 'attack', ['request_bytes', 'http_method', 'endpoint_category'], group_col='client_group')
    # VI: Xác minh điều kiện result['evidence_type'] == 'SYNTHETIC_SMOKE_ONLY'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert result['evidence_type'] == 'SYNTHETIC_SMOKE_ONLY'
    # VI: Xác minh điều kiện sum(result['samples'].values()) == 400; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert sum(result['samples'].values()) == 400
    # VI: Xác minh điều kiện set(result['split_indices']) == {'train', 'validation', 'test'}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert set(result['split_indices']) == {'train', 'validation', 'test'}
    # VI: Xác minh điều kiện result['source_sha256'] == sha256_file(p); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert result['source_sha256'] == sha256_file(p)
    # VI: Xác minh điều kiện 0 <= result['test']['false_positive_rate'] <= 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert 0 <= result['test']['false_positive_rate'] <= 1
    # VI: Xác minh điều kiện result['model'].find('NOT HRAL/MRG/FT-ANN') > -1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert result['model'].find('NOT HRAL/MRG/FT-ANN') > -1


# VI: Ca kiểm thử: no nhóm fingerprint ngăn trùng lặp. Đối chiếu bằng các assert bên dưới.
def test_no_group_fingerprint_prevents_duplicates(tmp_path):
    # VI: Gọi make_sample và lưu kết quả vào p.
    p = make_sample(tmp_path / 'DEMO_SYNTHETIC_ONLY.csv')
    # VI: Gọi train và lưu kết quả vào (_, result).
    _, result = train(p, 'label', 'attack', ['request_bytes', 'http_method', 'endpoint_category'])
    # VI: Xác minh điều kiện result['duplicate_feature_fingerprints_across_splits'] == 0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert result['duplicate_feature_fingerprints_across_splits'] == 0
    # VI: Xác minh điều kiện result['group_strategy'] == 'FEATURE_SHA256_GROUPS_NO_SESSION_INFORMATION'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert result['group_strategy'] == 'FEATURE_SHA256_GROUPS_NO_SESSION_INFORMATION'


# VI: Ca kiểm thử: tấn công kiểu Recall sau test chia tập. Đối chiếu bằng các assert bên dưới.
def test_attack_type_recall_after_test_split(tmp_path):
    # VI: Gọi make_sample và lưu kết quả vào p.
    p = make_sample(tmp_path / 'DEMO_SYNTHETIC_ONLY.csv')
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào df bằng pd.read_csv.
    df = pd.read_csv(p)
    # VI: Tạo hoặc biến đổi dữ liệu số df['attack_type'] bằng np.where.
    df['attack_type'] = np.where(df['label'].eq('attack'), 'DEMO_ATTACK', 'none')
    # VI: Lưu đầu ra/bằng chứng bằng df.to_csv.
    df.to_csv(p, index=False)
    # VI: Gọi train và lưu kết quả vào (_, result).
    _, result = train(p, 'label', 'attack', ['request_bytes'], group_col='client_group', attack_type_col='attack_type')
    # VI: Xác minh điều kiện result['test_recall_by_attack_type']['DEMO_ATTACK']['n'] > 0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert result['test_recall_by_attack_type']['DEMO_ATTACK']['n'] > 0


# VI: Ca kiểm thử: validation train test không giao nhau. Đối chiếu bằng các assert bên dưới.
def test_validation_train_test_disjoint(tmp_path):
    # VI: Gọi make_sample và lưu kết quả vào p.
    p = make_sample(tmp_path / 'DEMO_SYNTHETIC_ONLY.csv')
    # VI: Gọi train và lưu kết quả vào (_, result).
    _, result = train(p, 'label', 'attack', ['request_bytes'], group_col='client_group')
    # VI: Tạo parts bằng cách duyệt và biến đổi dữ liệu đầu vào theo biểu thức.
    parts = [set(x) for x in result['split_indices'].values()]
    # VI: Xác minh điều kiện not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert not(parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    # VI: Xác minh điều kiện sorted(set.union(*parts)) == list(range(400)); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert sorted(set.union(*parts)) == list(range(400))
