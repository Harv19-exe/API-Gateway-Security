"""Nạp Hybrid thật đã train normal-only; inference CPU portable, không fit lại mỗi khởi động."""
import hashlib
from pathlib import Path
import time
import numpy as np
from importlib.metadata import version
from alpha.portable_model import PortableHybrid
from alpha.metadata import VERSION
from research import request_core as p

ROOT=Path(__file__).resolve().parents[1]


def fit_verified(data=None):
    """Giữ API cũ nhưng nạp trọng số an toàn; kiểm checksum/calibration và dữ liệu nếu cung cấp."""
    started=time.perf_counter()
    model=PortableHybrid.load(ROOT/'models/hybrid')
    meta=model.meta
    if meta['version'] != VERSION:
        raise ValueError('Model version differs from application metadata')
    calibration=model.arrays['calibration_scores']
    if p.threshold(calibration) != model.threshold or float((calibration>model.threshold).mean())>.01:
        raise ValueError('Saved calibration threshold/budget mismatch')
    if data is not None:
        raw=(Path(data)/'normalTrafficTraining.txt').read_bytes()
        fixed,how=p.normalize(raw,p.FILES['normalTrafficTraining.txt'][1])
        if hashlib.sha256(fixed).hexdigest()!=meta['training']['normalized_training_sha256']:
            raise ValueError('Training dataset differs from model provenance')
    receipt=dict(version=VERSION,weights_sha256=meta['weights_sha256'],threshold=model.threshold,
        cal_fpr=meta['calibration_fpr'],calibration_equal=True,
        calibration_scope='Current artifact checksum and normal-only calibration; not historical Gensim parity',
        historical_calibration_equal=False,test_used_for_fit=False,
        behavior_drift=model.drift,behavior_threshold=model.behavior_threshold,
        behavior_scope='Synthetic normal calibration bootstrap; not real temporal ground truth',
        backend='FastText-style CBOW PyTorch training / NumPy CPU inference / exact cosine',
        loaded_from_artifact=True,dataset_checked=data is not None,
        runtime_versions={name:version(name) for name in ['numpy','scipy','scikit-learn']},
        elapsed_seconds=time.perf_counter()-started)
    return model,receipt

def load_serving(profile='business',data=None):
    """Chọn miền tường minh lúc startup; không auto-ALLOW theo endpoint và không fit online."""
    if profile=='csic':return fit_verified(data)
    if profile!='business':raise ValueError('Unknown model profile')
    if data is not None:raise ValueError('CSIC dataset verification requires --profile csic')
    from alpha.business_model import BusinessHybrid
    model=BusinessHybrid.load(ROOT/'models/business')
    cal=model.arrays['calibration_scores']
    if p.threshold(cal)!=model.threshold or float((cal>model.threshold).mean())>.01:
        raise ValueError('Business calibration mismatch')
    receipt=dict(version=model.meta['version'],domain='business-lab',weights_sha256=model.meta['weights_sha256'],
        threshold=model.threshold,cal_fpr=model.meta['calibration_fpr'],calibration_equal=True,
        calibration_scope='Synthetic local CRUD normal-only sessions; not CSIC or production',
        historical_calibration_equal=False,test_used_for_fit=False,loaded_from_artifact=True,
        behavior_scope=model.meta['behavior_scope'],backend='Trained FT/AE + learned JSON/trie + exact cosine',
        dataset_checked=False,runtime_versions={name:version(name) for name in ['numpy','scipy','scikit-learn']})
    return model,receipt
