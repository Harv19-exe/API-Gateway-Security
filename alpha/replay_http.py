# VI: Replay request CSIC qua Gateway cục bộ để xác minh luồng quyết định.
"""Diagnostic HTTP replay of 20 normal CSIC test requests. No threshold tuning."""
import argparse, json, hashlib, socket, threading, tempfile, time
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import httpx, uvicorn
from alpha.model import fit_verified, ROOT
from alpha.app import create_app
from research import request_core as p
from research.request_core import normalize

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    model,fit=fit_verified(a.data)
    name='normalTrafficTest.txt';count,md5=p.FILES[name];fixed,how=normalize((a.data/name).read_bytes(),md5);rows=p.parse_dump(fixed);assert len(rows)==count
    by_id={p.digest(r):r for r in rows};frozen=json.loads((ROOT/'results/external_csic_run/split.json').read_text())['fingerprints']['test'][:count];assert all(i in by_id for i in frozen)
    # VI: Tạo bộ sinh ngẫu nhiên ids để lấy mẫu có thể tái lập. Khởi tạo cấu trúc dữ liệu results chứa các trường hoặc phần tử dùng bên dưới.
    ids=np.random.default_rng(42).choice(frozen,20,replace=False);results=[]
    with tempfile.TemporaryDirectory() as td:
        app=create_app(model,Path(td)/'events.sqlite3','lab-block');sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];server=uvicorn.Server(uvicorn.Config(app,log_level='warning',access_log=False));thread=threading.Thread(target=lambda:server.run(sockets=[sock]),daemon=True);thread.start()
        # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
        try:
            for _ in range(300):
                if server.started:break
                time.sleep(.02)
            else:raise RuntimeError('startup timeout')
            with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=15,trust_env=False) as c:
                c.headers.clear()
                for i,key in enumerate(ids):
                    row=by_id[key];u=urlsplit(row['url']);target='/gateway'+u.path+('?' +u.query if u.query else '')
                    headers=dict(row['headers']);headers['x-demo-client']='replay-'+str(i)
                    # HTTP library recalculates framing; no client identity from corpus used.
                    headers.pop('content-length',None)
                    # VI: Tính dự đoán/điểm bằng model.score; lưu vào (score, _).
                    score,_=model.score(row)
                    r=c.request(row['method'],target,headers=headers,content=row['body'].encode('latin-1'));d=r.json()
                    # VI: Xác minh điều kiện r.status_code in (200, 403); nếu sai, dừng kiểm thử hoặc thí nghiệm.
                    assert r.status_code in (200,403)
                    # VI: Bổ sung dữ liệu vào cấu trúc bằng results.append.
                    results.append({'fingerprint':str(key),'offline_risk':score,'offline_block':bool(score>model.threshold),'http_risk':d['risk'],'http_action':d['action'],'http_status':r.status_code,'backend_status':d['backend_status'],'behavior_alert':d['behavior_alert']})
                events=c.get('/api/events').json();assert sum(events['totals'].values())==20 and app.state.forwarded==events['totals'].get('ALLOW',0)
        finally:
            server.should_exit=True;thread.join(10);sock.close()
    # VI: Khởi tạo cấu trúc dữ liệu receipt chứa các trường hoặc phần tử dùng bên dưới.
    receipt={'scope':'20 fixed-seed normal CSIC held-out rows over localhost HTTP, not new independent performance estimate. Headers/framing may differ; no tuning.','seed':42,'training':fit,'normal_test_sha256':hashlib.sha256(fixed).hexdigest(),'totals':events['totals'],'offline_blocks':sum(x['offline_block'] for x in results),'decision_agreement':sum(x['offline_block']==(x['http_action']=='BLOCK') for x in results),'results':results}
    (a.out/'replay.json').write_text(json.dumps(receipt,indent=2));print({k:v for k,v in receipt.items() if k not in ('results','training')},flush=True)
