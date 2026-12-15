# VI: Đo tải HTTP theo mức đồng thời; đối chiếu sự kiện, số lượt chuyển tiếp và độ trễ.
"""Fixed localhost load experiment; no accuracy claims, no outside network."""
import argparse, hashlib, json, socket, tempfile, threading, time, sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
import httpx
import numpy as np
import uvicorn
from alpha.app import create_app
from alpha.model import fit_verified, ROOT
from research import request_core as p
from research.request_core import normalize


# VI: Đo HTTP tại một mức tải đồng thời và đối chiếu sự kiện.
def run_level(model, cases, db, mode, workers):
    app=create_app(model,db,mode)
    sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(app,log_level='warning',access_log=False));thread=threading.Thread(target=lambda:server.run(sockets=[sock]),daemon=True);thread.start()
    # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
    try:
        for _ in range(300):
            if server.started: break
            time.sleep(.02)
        else: raise RuntimeError('startup failed')
        with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=30,trust_env=False,limits=httpx.Limits(max_connections=workers,max_keepalive_connections=workers)) as c:
            c.headers.clear()
            # VI: Thực hiện một lượt gọi HTTP hoặc thao tác kiểm thử.
            def call(i):
                kind,key,row=cases[i];u=urlsplit(row['url']);target='/gateway'+u.path+('?' + u.query if u.query else '')
                headers=dict(row['headers']);headers.pop('content-length',None);headers['x-demo-client']=f'load-{i}'
                t=time.perf_counter();r=c.request(row['method'],target,headers=headers,content=row['body'].encode('latin-1'));elapsed=(time.perf_counter()-t)*1000;d=r.json()
                # VI: Xác minh điều kiện r.status_code in (200, 403) and r.status_code == (200 if d['action'] == 'ALLOW' else 403); nếu sai, dừng kiểm thử hoặc thí nghiệm.
                assert r.status_code in (200,403) and r.status_code==(200 if d['action']=='ALLOW' else 403)
                # VI: Xác minh điều kiện (d['backend_status'] is not None) == (d['action'] == 'ALLOW'); nếu sai, dừng kiểm thử hoặc thí nghiệm.
                assert (d['backend_status'] is not None)==(d['action']=='ALLOW')
                return {'i':i,'kind':kind,'fingerprint':str(key),'status':r.status_code,'elapsed_ms':elapsed,**d}
            # VI: Ghi mốc đồng hồ t để đo thời gian.
            t=time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool: records=list(pool.map(call,range(len(cases))))
            # VI: Tính elapsed từ time.perf_counter() - t.
            elapsed=time.perf_counter()-t
            ev=c.get('/api/events').json();counts=dict(Counter(r['action'] for r in records))
            # VI: Xác minh điều kiện ev['totals'] == counts and len(ev['events']) == len(records); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert ev['totals']==counts and len(ev['events'])==len(records)
            # VI: Xác minh điều kiện {r['event_id'] for r in records} == {r['id'] for r in ev['events']}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert {r['event_id'] for r in records}=={r['id'] for r in ev['events']}
            # VI: Xác minh điều kiện app.state.forwarded == counts.get('ALLOW', 0); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert app.state.forwarded==counts.get('ALLOW',0)
            if mode=='monitor': assert counts=={'ALLOW':len(records)}
            with sqlite3.connect(db) as conn: assert conn.execute('select count(*) from security_events').fetchone()[0]==len(records)
        times=[r['elapsed_ms'] for r in records]
        return {'mode':mode,'workers':workers,'requests':len(records),'elapsed_s':elapsed,'requests_per_s':len(records)/elapsed,'p50_ms':float(np.percentile(times,50)),'p95_ms':float(np.percentile(times,95)),'max_ms':max(times),'totals':counts,'forwarded':app.state.forwarded,'ml_alerts':sum(r['ml_alert'] for r in records),'behavior_alerts':sum(r['behavior_alert'] for r in records),'audit_consistency':True,'records':records}
    finally:
        server.should_exit=True;thread.join(10);sock.close()

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    model,fit=fit_verified(a.data);(a.out/'fit.json').write_text(json.dumps(fit,indent=2))
    name='normalTrafficTest.txt';count,md5=p.FILES[name];fixed,how=normalize((a.data/name).read_bytes(),md5);rows=p.parse_dump(fixed);assert len(rows)==count
    by_id={p.digest(r):r for r in rows};frozen=json.loads((ROOT/'results/external_csic_run/split.json').read_text())['fingerprints']['test'][:count];assert all(i in by_id for i in frozen)
    # VI: Tạo bộ sinh ngẫu nhiên ids để lấy mẫu có thể tái lập.
    ids=np.random.default_rng(260611).choice(frozen,30,replace=False)
    # VI: Khởi tạo cấu trúc dữ liệu cases chứa các trường hoặc phần tử dùng bên dưới.
    cases=[]
    for i,key in enumerate(ids):
        # VI: Bổ sung dữ liệu vào cấu trúc bằng cases.append. Khởi tạo cấu trúc dữ liệu row chứa các trường hoặc phần tử dùng bên dưới. Bổ sung dữ liệu vào cấu trúc bằng cases.append.
        cases.append(('csic_normal',key,by_id[key]));row={'method':'GET','url':'http://localhost/unseen/demo/'+str(i),'headers':{},'body':''};cases.append(('synthetic_unknown',p.digest(row),row))
    # VI: Khởi tạo cấu trúc dữ liệu results chứa các trường hoặc phần tử dùng bên dưới.
    results=[]
    with tempfile.TemporaryDirectory() as td:
        for mode in ('monitor','lab-block'):
            for workers in (1,4,12):
                d=run_level(model,cases,Path(td)/(mode+str(workers)+'.sqlite3'),mode,workers);results.append(d);print(json.dumps({k:v for k,v in d.items() if k!='records'}),flush=True)
    # VI: Khởi tạo cấu trúc dữ liệu receipt chứa các trường hoặc phần tử dùng bên dưới.
    receipt={'scope':'Fixed 60-request workload repeated at each concurrency level; 30 held-out CSIC normal plus 30 synthetic unknown paths (not attack ground truth). Distinct demo client per request, no CUSUM temporal claim. CPU local ASGI backend, not production benchmark. No threshold tuning.','normal_test_sha256':hashlib.sha256(fixed).hexdigest(),'seed':260611,'results':results}
    # VI: Lưu đầu ra/bằng chứng bằng (a.out / 'load.json').write_text.
    (a.out/'load.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__': main()
