# VI: Bộ kiểm thử tự động của ft_study_evidence; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
"""Regression checks for the saved FT experiment protocol and arithmetic."""
# VI: Nạp json để sử dụng các kiểu/hàm cần thiết.
import json
from pathlib import Path
import pytest
# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]
# VI: Tính BASE từ ROOT / 'results/ft_study'.
BASE=ROOT/'results/ft_study'
# VI: Nạp bằng chứng thực nghiệm đã lưu để đối chiếu.
@pytest.fixture
def evidence():
    # VI: Kiểm tra not (BASE / 'metrics.json').exists() để chọn nhánh xử lý tương ứng.
    if not (BASE/'metrics.json').exists():pytest.skip('Run FT experiment first')
    # VI: Trả (json.loads((BASE / 'metrics.json').read_text()), json.loads((BASE / 'indices.json').read_text())) cho nơi gọi.
    return json.loads((BASE/'metrics.json').read_text()),json.loads((BASE/'indices.json').read_text())
# VI: Ca kiểm thử: FastText phân vùng không giao nhau. Đối chiếu bằng các assert bên dưới.
def test_ft_partitions_disjoint(evidence):
    # VI: Tính (_, ix) từ evidence.
    _,ix=evidence
    # VI: Tạo sets bằng cách duyệt và biến đổi dữ liệu đầu vào theo biểu thức.
    sets=[set(ix[k]) for k in ('reference','fit','validation','test')]
    # VI: Xác minh điều kiện sum(map(len, sets)) == len(set.union(*sets)); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert sum(map(len,sets))==len(set.union(*sets))
    # VI: Duyệt ('raw_pilot/pilot_indices.json', 'refinement/indices.json', 'adaptive/indices.json') theo từng path; thực hiện khối bên dưới cho mỗi phần tử.
    for path in ('raw_pilot/pilot_indices.json','refinement/indices.json','adaptive/indices.json'):
        # VI: Đọc dữ liệu/cấu hình lưu trữ vào old bằng json.loads.
        old=json.loads((ROOT/'results'/path).read_text())
        # VI: Xác minh điều kiện not sets[-1] & set(old['test']); nếu sai, dừng kiểm thử hoặc thí nghiệm.
        assert not sets[-1]&set(old['test'])
        # VI: Xác minh điều kiện not sets[-2] & set(old['validation']); nếu sai, dừng kiểm thử hoặc thí nghiệm.
        assert not sets[-2]&set(old['validation'])
    # VI: Xác minh điều kiện set(ix['stack_positions']).isdisjoint(ix['cal_positions']); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert set(ix['stack_positions']).isdisjoint(ix['cal_positions'])
    # VI: Xác minh điều kiện set(ix['stack_positions']) | set(ix['cal_positions']) == set(range(len(ix['validation']))); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert set(ix['stack_positions'])|set(ix['cal_positions'])==set(range(len(ix['validation'])))
# VI: Ca kiểm thử: FastText chỉ số phép tính. Đối chiếu bằng các assert bên dưới.
def test_ft_metric_arithmetic(evidence):
    # VI: Tính (m, ix) từ evidence.
    m,ix=evidence
    # VI: Duyệt m['models'].values() theo từng model; thực hiện khối bên dưới cho mỗi phần tử.
    for model in m['models'].values():
        # VI: Duyệt ('test', 'family1', 'family2', 'family3') theo từng k; thực hiện khối bên dưới cho mỗi phần tử.
        for k in ('test','family1','family2','family3'):
            # VI: Lấy phần dữ liệu model[k] đưa vào z. Tạo (tn, fp, fn, tp) bằng cách duyệt và biến đổi dữ liệu đầu vào theo biểu thức.
            z=model[k];tn,fp,fn,tp=(z[v] for v in ('tn','fp','fn','tp'))
            # VI: Xác minh điều kiện tn + fp + fn + tp == z['n'] == len(ix[k]); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert tn+fp+fn+tp==z['n']==len(ix[k])
            # VI: Xác minh điều kiện z['fpr'] == pytest.approx(fp / (tn + fp)); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert z['fpr']==pytest.approx(fp/(tn+fp))
            # VI: Xác minh điều kiện z['f1'] == pytest.approx(2 * tp / (2 * tp + fp + fn)); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert z['f1']==pytest.approx(2*tp/(2*tp+fp+fn))
# VI: Ca kiểm thử: FastText chung test tập mẫu. Đối chiếu bằng các assert bên dưới.
def test_ft_common_test_cohort(evidence):
    # VI: Tính (m, _) từ evidence.
    m,_=evidence
    # VI: Duyệt ('test', 'family1', 'family2', 'family3') theo từng k; thực hiện khối bên dưới cho mỗi phần tử.
    for k in ('test','family1','family2','family3'):
        # VI: Xác minh điều kiện len({z[k]['tp'] + z[k]['fn'] for z in m['models'].values()}) == 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
        assert len({z[k]['tp']+z[k]['fn'] for z in m['models'].values()})==1
        # VI: Xác minh điều kiện len({z[k]['by_attack']['LOG4J']['n'] for z in m['models'].values()}) == 1; nếu sai, dừng kiểm thử hoặc thí nghiệm.
        assert len({z[k]['by_attack']['LOG4J']['n'] for z in m['models'].values()})==1
