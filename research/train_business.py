"""Train domain lab normal-only và đo đối chứng sau khóa artifact; không sửa CSIC artifact."""
import json,sys,hashlib,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT;sys.path.insert(0,str(SOURCE))
import numpy as np
import torch
from research.business_protocol import corpus,fingerprint
from research import request_core as p
from research.fasttext_cpu import FastText
from research.mrg_prototype import MRGPrototype,Autoencoder
from research.train_product import export_tree
from alpha.business_model import BusinessHybrid,canonical,route_key
from alpha.portable_model import PortableHybrid
from research.evaluate_product import metrics


def main():
    """Chỉ reference học FT/AE/trie, rank và calibration riêng; test không quyết định cấu hình."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42);args=parser.parse_args()
    out=args.evidence;out.mkdir(parents=True,exist_ok=True)
    model_path=args.out;assert not model_path.exists()
    groups=corpus();registration=dict(scope='Synthetic localhost lab domain, not CSIC or production',
        split='Sessions and quantity ranges disjoint; repeated static GET/typed canonical patterns intentionally overlap',
        sizes={k:len(v) for k,v in groups.items()},seed=args.seed,threshold='normal-only order statistic <=1% calibration',
        selection='Frozen protocol before evaluation; single candidate, no test tuning',
        hashes={k:hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest() for k,v in groups.items()})
    (out/'lab_protocol.json').write_text(json.dumps(registration,indent=2),encoding='utf-8')
    (out/'lab_requests.json').write_text(json.dumps(groups,indent=2),encoding='utf-8')
    for a in ['reference','rank','cal','test']:
        for b in ['reference','rank','cal','test']:
            if a!=b:assert not set(map(fingerprint,groups[a])) & set(map(fingerprint,groups[b]))
    canon={'reference':[canonical(row) for row in groups['reference']]}
    tokens=[p.lex(p.payload(row,True)) or ['empty'] for row in canon['reference']]
    ft=FastText(tokens,epochs=5,bucket=20000,seed=args.seed)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    mrg=MRGPrototype()
    if args.seed!=42:
        torch.manual_seed(args.seed);mrg.ae=Autoencoder()
    losses=mrg.fit(canon['reference'])
    assert losses[-1]<losses[0] and ft.losses[-1]<ft.losses[0]
    arrays={'ft_input':ft.input}
    for name,value in mrg.ae.state_dict().items():arrays['ae_'+name]=value.detach().numpy()
    signatures={}
    for row in canon['reference']:signatures.setdefault(route_key(row),set()).add(row['_business_shape'])
    meta=dict(version='BUSINESS-normal-hybrid-20261208',domain='business-lab',training=registration,
        fasttext=ft.config,vocabulary=ft.words,tree=export_tree(mrg.tree.root),
        body_shapes={k:sorted(v) for k,v in signatures.items()},ae_training_losses=losses,
        ft_training_losses=ft.losses,ft_training_examples=ft.training_examples,
        scientific_scope='Normal-only synthetic CRUD lab adaptation; no production/CSIC generalization claim',
        behavior_policy='alert-only',behavior_scope='Synthetic lab; drift above normal calibration support; not validated on real attack trace')
    model=BusinessHybrid(meta,arrays)
    reference=model.embed(tokens).astype(np.float64);reference/=np.maximum(np.linalg.norm(reference,axis=1,keepdims=True),1e-12)
    model.reference=arrays['reference']=reference
    model.rank=model.raw(groups['rank'])
    for k,v in model.rank.items():arrays['rank_'+k]=v
    calibration=model.fuse(model.raw(groups['cal']));arrays['calibration_scores']=calibration
    model.threshold=p.threshold(calibration)
    meta.update(threshold=model.threshold,calibration_fpr=float((calibration>model.threshold).mean()),
        behavior_drift=min(.99,float(calibration.max())+.01),behavior_threshold=1.,
        numerical_precision='float64 raw, round10; rank left; strict > threshold',inference='numpy-cpu',retrieval='exact cosine k=3')
    model_path.mkdir(parents=True);np.savez_compressed(model_path/'weights.npz',**arrays)
    meta['weights_sha256']=hashlib.sha256((model_path/'weights.npz').read_bytes()).hexdigest()
    (model_path/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    # VI: Sau khi artifact đã khóa mới mở test. Baseline CSIC không sửa/học thêm từ test.
    baseline=PortableHybrid.load(SOURCE/'models/hybrid')
    rows=groups['test']+groups['attack_test'];labels=np.array([row['label'] for row in rows])
    raw=model.raw(rows);fused=model.fuse(raw)
    result=dict(scope=registration['scope'],protocol=registration,threshold=model.threshold,
        baseline_csic_on_lab=metrics(labels,baseline.fuse(baseline.raw(rows)),baseline.threshold),
        adapted_hybrid=metrics(labels,fused,model.threshold),ablations={},
        examples=[dict(request={k:r[k] for k in ['method','url','body']},diagnostics=model.explain(r)) for r in rows[:10]],
        test_used_for_fit=False,serving_csic_artifact_preserved=True,
        representation_overlap='Same learned route/type templates across sessions; independence is by session/wire values, not unseen API or corpus')
    for key in raw:
        rank=p.ranks(model.rank[key],raw[key]);cal=p.ranks(model.rank[key],model.raw(groups['cal'])[key])
        result['ablations'][key]=metrics(labels,rank,p.threshold(cal))
    assert np.array_equal(fused,np.array([model.score(r)[0] for r in rows]))
    (out/'lab_evaluation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['examples','protocol']},indent=2))
if __name__=='__main__':main()
