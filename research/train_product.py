"""Huấn luyện Hybrid thật trên normal-only CSIC; export NPZ không pickle cho inference CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from research import request_core as p
from research.fasttext_cpu import FastText
from research.mrg_prototype import MRGPrototype

ROOT=Path(__file__).resolve().parents[1]


def load_groups(data):
    """Xác minh raw training và giữ đúng 6.000/3.000/3.000 fingerprint seed 42 đã khóa."""
    raw=(data/'normalTrafficTraining.txt').read_bytes()
    fixed,how=p.normalize(raw,p.FILES['normalTrafficTraining.txt'][1])
    rows=p.parse_dump(fixed)
    assert len(rows)==36000
    unique={p.digest(row):row for row in rows}
    ids=np.random.default_rng(42).permutation(sorted(unique))
    groups={'reference':ids[:6000],'rank':ids[6000:9000],'cal':ids[9000:12000]}
    historical=json.loads((ROOT/'results/external_csic_run/split.json').read_text())['fingerprints']
    assert all(list(value)==historical[key] for key,value in groups.items())
    return {key:[unique[i] for i in value] for key,value in groups.items()},dict(
        normalized_training_sha256=hashlib.sha256(fixed).hexdigest(),normalization=how,
        training_rows=36000,seed=42,test_used_for_fit=False,split_sizes={k:len(v) for k,v in groups.items()})


def export_tree(node):
    """Lưu trie theo khóa có kiểu, không làm mất phân biệt static/dynamic trong schema."""
    return dict(methods={m:{k:sorted(v) for k,v in params.items()} for m,params in node.methods.items()},
                children=[dict(kind=key[0],value=key[1],node=export_tree(child))
                          for key,child in sorted(node.children.items())])


def main():
    """Train reference normal, calibration riêng; không đọc test khi chọn cấu hình/ngưỡng."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--embedding-seed',type=int,default=42)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError('Output đã tồn tại; không ghi đè model âm thầm')
    started=time.perf_counter();groups,receipt=load_groups(args.data)
    tokens=[p.lex(p.payload(row,True)) or ['empty'] for row in groups['reference']]
    print('Training real subword CBOW on reference normal only',flush=True)
    ft=FastText(tokens,vector_size=100,epochs=5,min_count=1,seed=args.embedding_seed,bucket=20000)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    print('Training original MRG prototype Autoencoder',flush=True)
    mrg=MRGPrototype();losses=mrg.fit(groups['reference'])
    assert np.isfinite(losses).all() and losses[-1]<losses[0]
    arrays={'ft_input':ft.input}
    for name,value in mrg.ae.state_dict().items():arrays['ae_'+name]=value.detach().numpy()
    meta=dict(version='CSIC-normal-hybrid-cpu-20261207',training=receipt,fasttext=ft.config,
              vocabulary=ft.words,tree=export_tree(mrg.tree.root),ae_layers=[256,128,64,16,64,128,256],
              ae_batchnorm_epsilon=1e-5,ae_training_losses=losses,ft_training_losses=ft.losses,
              ft_training_examples=ft.training_examples,inference='numpy-cpu',retrieval='exact cosine k=3',
              scientific_scope='New implementation backend; not Gensim parity or paper reproduction; inspected test is exploratory')
    # VI: Chấm/calibrate bằng cùng backend NumPy sẽ phục vụ, tránh lệch rank do rounding Torch.
    from alpha.portable_model import PortableHybrid
    model=PortableHybrid(meta,arrays)
    model.reference=model.embed(tokens).astype(np.float64)
    model.reference/=np.maximum(np.linalg.norm(model.reference,axis=1,keepdims=True),1e-12)
    arrays['reference']=model.reference
    model.rank=model.raw(groups['rank'])
    for key,value in model.rank.items():arrays['rank_'+key]=value
    model.cal=model.fuse(model.raw(groups['cal']));arrays['calibration_scores']=model.cal
    model.threshold=p.threshold(model.cal)
    from research.cusum_behavior import scores,empirical_threshold
    model.drift=float(model.cal.mean()+.05)
    model.behavior_threshold=empirical_threshold(scores(np.random.default_rng(42).choice(model.cal,(500,50)),model.drift))
    meta.update(threshold=model.threshold,behavior_drift=model.drift,behavior_threshold=model.behavior_threshold,
                calibration_fpr=float((model.cal>model.threshold).mean()),elapsed_seconds=time.perf_counter()-started)
    # VI: Đối chiếu forward NumPy với AE Torch trên cùng 128 reference, không dùng test.
    sample=groups['reference'][:128];x=mrg.vector(sample)
    with torch.no_grad():expected=mrg.ae(x).numpy()
    actual=model.ae(x.numpy())
    meta['ae_export_max_abs_error']=float(np.max(np.abs(expected-actual)))
    np.testing.assert_allclose(actual,expected,rtol=2e-4,atol=2e-5)
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out/'weights.npz',**arrays)
    meta['weights_sha256']=hashlib.sha256((args.out/'weights.npz').read_bytes()).hexdigest()
    (args.out/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    loaded=PortableHybrid.load(args.out)
    for row in sample[:20]:assert loaded.score(row)==model.score(row)
    print(json.dumps({k:v for k,v in meta.items() if k not in ('vocabulary','tree')},indent=2),flush=True)


if __name__=='__main__':main()
