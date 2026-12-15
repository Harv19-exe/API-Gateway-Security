# VI: Đối chiếu bằng chứng CSIC, tính khoảng Wilson và kiểm tra điều kiện nghiệm thu.
"""Post-processing of frozen protocol v1; no training, scoring or threshold changes."""
import argparse
import json
import math
from pathlib import Path
from scripts.fetch_csic import PINS


# VI: Tính khoảng tin cậy Wilson cho tỷ lệ nhị thức.
def wilson(k, n, z=1.959963984540054):
    if not 0 <= k <= n or n <= 0:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('invalid binomial count')
    # VI: Tính p từ k / n.
    p = k / n
    # VI: Tính d từ 1 + z * z / n.
    d = 1 + z*z/n
    # VI: Tính c từ (p + z * z / (2 * n)) / d.
    c = (p+z*z/(2*n))/d
    # VI: Tính h từ z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d.
    h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0., c-h), min(1., c+h)]


# VI: Khóa truy cập mô hình và trạng thái, xác thực risk, cập nhật CUSUM riêng theo client và trả hai cờ cảnh báo.
def assess(receipt, split):
    if set(receipt.get('input', {})) != set(PINS):
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('missing pinned input identities')
    from research.external_protocol import FILES
    for name, pin in PINS.items():
        # VI: Lấy phần dữ liệu receipt['input'][name] đưa vào x.
        x = receipt['input'][name]
        if x['md5'] != pin or x['count'] != FILES[name][0]:
            # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
            raise ValueError('input provenance mismatch')
    if receipt.get('seed') != 42 or receipt.get('backend') != 'exact':
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('not frozen primary protocol')
    if set(receipt['models']) != {'char', 'ft', 'mrg', 'mrg_ft'}:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('missing comparator')
    # VI: Lấy phần dữ liệu split['fingerprints'] đưa vào fps.
    fps = split['fingerprints']
    if set(fps) != {'reference','rank','cal','test'}:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('split keys mismatch')
    if [len(fps[k]) for k in ('reference','rank','cal')] != [6000,3000,3000]:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('split sizes mismatch')
    all_fps = [f for rows in fps.values() for f in rows]
    if len(all_fps) != len(set(all_fps)):
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('split fingerprint overlap')
    # VI: Lấy phần dữ liệu split['test_counts'] đưa vào (n, a).
    n, a = split['test_counts']
    if len(fps['test']) != n+a or n<=0 or a<=0:
        # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
        raise ValueError('invalid test counts')
    # VI: Khởi tạo cấu trúc dữ liệu report chứa các trường hoặc phần tử dùng bên dưới.
    report = {}
    for name, v in receipt['models'].items():
        z=v['test']; tn,fp,fn,tp=(z[k] for k in ('tn','fp','fn','tp'))
        if any(type(x) is not int or x<0 for x in (tn,fp,fn,tp)) or tn+fp!=n or fn+tp!=a:
            # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
            raise ValueError('confusion matrix inconsistent')
        # VI: Tính fpr từ fp / n. Tính recall từ tp / a. Tính f1 từ 2 * tp / max(1, 2 * tp + fp + fn).
        fpr=fp/n; recall=tp/a; f1=2*tp/max(1,2*tp+fp+fn)
        for key, expected in [('fpr',fpr),('recall',recall),('f1',f1),('precision',tp/max(1,tp+fp))]:
            if not math.isclose(z[key],expected,abs_tol=1e-9):
                # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
                raise ValueError('metric inconsistent: '+key)
        if not 0<=v['cal_fpr']<=.01+1e-12 or not math.isfinite(v['threshold']):
            # VI: Dừng xử lý và báo lỗi để không tiếp tục với trạng thái không hợp lệ.
            raise ValueError('invalid calibration')
        # VI: Khởi tạo cấu trúc dữ liệu report[name] chứa các trường hoặc phần tử dùng bên dưới.
        report[name]={'fpr':fpr,'recall':recall,'f1':f1,'fpr_ci95_wilson':wilson(fp,n),'recall_ci95_wilson':wilson(tp,a)}
    # VI: Lấy phần dữ liệu report['mrg_ft'] đưa vào candidate. Lấy phần dữ liệu report['char'] đưa vào baseline.
    candidate=report['mrg_ft']; baseline=report['char']
    # VI: Tính nominal từ candidate['fpr'] <= 0.01 and candidate['recall'] > baseline['recall'].
    nominal=candidate['fpr']<=.01 and candidate['recall']>baseline['recall']
    return {'scope':'nominal research screen only; not release approval', 'models':report,
            'hybrid_passes_nominal_screen':nominal,
            'hybrid_fpr_upper_ci_at_most_1pct':candidate['fpr_ci95_wilson'][1]<=.01,
            'paired_significance':'NOT ASSESSED: per-request paired predictions not saved by v1',
            'operational_cost':'NOT ASSESSED', 'gateway_release':'NO_GO'}


# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    # VI: Tạo bộ đọc tham số dòng lệnh p.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=assess(json.loads((a.run/'metrics.json').read_text()),json.loads((a.run/'split.json').read_text()))
    with a.out.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
