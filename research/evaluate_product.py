"""Đánh giá model sản phẩm thật trên test đã quan sát: exploratory, không điều chỉnh cấu hình."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from sklearn.metrics import confusion_matrix,average_precision_score
from alpha.model import fit_verified,ROOT
from research import request_core as p


def metrics(y,scores,threshold):
    """Tính confusion, FPR/FNR, precision/recall/F1 và PR-AUC từ điểm inference mới."""
    tn,fp,fn,tp=map(int,confusion_matrix(y,scores>threshold,labels=[0,1]).ravel())
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,precision=tp/max(1,tp+fp),recall=tp/(tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),fpr=fp/(tn+fp),fnr=fn/(tp+fn),
                pr_auc=float(average_precision_score(y,scores)))


def main():
    """Kiểm checksum, tái lập split và so MRG/FT/Hybrid cùng test, chỉ threshold từ cal."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    if args.model_dir:
        from alpha.portable_model import PortableHybrid
        model=PortableHybrid.load(args.model_dir)
        receipt=dict(version=model.meta['version'],weights_sha256=model.meta['weights_sha256'],
                     embedding_seed=model.meta['fasttext']['seed'],test_used_for_fit=False,
                     threshold=model.threshold,training=model.meta['training'])
    else:
        model,receipt=fit_verified(args.data)
    inputs={};groups=[]
    for name,(count,pin) in p.FILES.items():
        raw=(args.data/name).read_bytes();fixed,how=p.normalize(raw,pin);rows=p.parse_dump(fixed)
        assert len(rows)==count;groups.append({p.digest(row):row for row in rows})
        inputs[name]=dict(rows=count,sha256=hashlib.sha256(fixed).hexdigest(),normalization=how)
    split=json.loads((ROOT/'results/external_csic_run/split.json').read_text())['fingerprints']
    assert all(not set(split[a])&set(split[b]) for i,a in enumerate(split) for b in list(split)[i+1:])
    calibration=[groups[0][key] for key in split['cal']]
    test=[(groups[1] if key in groups[1] else groups[2])[key] for key in split['test']]
    y=np.array([int(key in groups[2]) for key in split['test']])
    assert np.array_equal(y,np.r_[np.zeros(36000),np.ones(25065)])
    print('Scoring new model; inspected CSIC test is exploratory, no tuning',flush=True)
    cal=model.raw(calibration);start=time.perf_counter();raw=model.raw(test);elapsed=time.perf_counter()-start
    def fuse(scores):
        """Giữ công thức rank max đã chọn, không dùng nhãn test để tạo điểm/ngưỡng."""
        ranked={key:p.ranks(model.rank[key],value) for key,value in scores.items()}
        return dict(ft=scores['ft'],mrg=np.maximum(ranked['ae'],ranked['structure']),hybrid=np.maximum.reduce(list(ranked.values())))
    cal_scores,test_scores=fuse(cal),fuse(raw)
    assert np.array_equal(cal_scores['hybrid'],model.arrays['calibration_scores'])
    results={}
    for name in cal_scores:
        threshold=p.threshold(cal_scores[name]);results[name]=dict(threshold=threshold,
            calibration_fpr=float((cal_scores[name]>threshold).mean()),test=metrics(y,test_scores[name],threshold))
    assert results['hybrid']['threshold']==model.threshold
    # VI: Đo latency từng request thật; không lấy tốc độ fixture để mô tả inference.
    chosen=np.random.default_rng(20261207).choice(len(test),120,replace=False);times=[];parity=[]
    for index in chosen:
        start=time.perf_counter();score,_=model.score(test[int(index)]);times.append((time.perf_counter()-start)*1000)
        parity.append(abs(score-float(test_scores['hybrid'][index])))
    prediction=test_scores['hybrid']>model.threshold
    fp=np.where((y==0)&prediction)[0];fn=np.where((y==1)&~prediction)[0]
    output=dict(scope='New inference on already inspected CSIC test; exploratory, no tuning; not independent generalization',
        model=receipt,inputs=inputs,test_counts=[36000,25065],models=results,
        batch_score_seconds=elapsed,inference_latency_ms=dict(n=len(times),p50=float(np.percentile(times,50)),
            p95=float(np.percentile(times,95)),p99=float(np.percentile(times,99))),
        batch_single_risk_max_delta=max(parity),error_review=dict(fp_count=len(fp),fn_count=len(fn),
            fp_fingerprints=[split['test'][int(i)] for i in fp[:10]],fn_fingerprints=[split['test'][int(i)] for i in fn[:10]]),
        fpr_target_met=results['hybrid']['test']['fpr']<=.01,attack_type_recall='Unavailable: CSIC binary labels only',
        hnsw='NOT_TESTED; exact cosine implemented and checked separately')
    args.out.mkdir(parents=True)
    (args.out/'metrics.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    np.savez_compressed(args.out/'scores.npz',label=y,**test_scores,**{'cal_'+k:v for k,v in cal_scores.items()})
    print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':main()
