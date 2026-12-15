# VI: Khởi động và kiểm thử HTTP Alpha trong phòng thí nghiệm.
"""Actual model + localhost HTTP smoke; not an accuracy or production benchmark."""
import argparse, json, socket, threading, time, tempfile
from pathlib import Path
import numpy as np
import httpx, uvicorn
from alpha.model import fit_verified
from alpha.app import create_app


# VI: Kiểm tra luồng HTTP cục bộ với dữ liệu kiểm thử.
def run_http(model, db, mode):
    app = create_app(model, db, mode)
    sock = socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(app,log_level='warning',access_log=False))
    thread=threading.Thread(target=lambda:server.run(sockets=[sock]),daemon=True);thread.start()
    # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
    try:
        for _ in range(300):
            if server.started: break
            time.sleep(.02)
        else: raise RuntimeError('server startup failed')
        # VI: Khởi tạo cấu trúc dữ liệu records chứa các trường hoặc phần tử dùng bên dưới.
        records=[]
        with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=15,trust_env=False) as c:
            # VI: Xác minh điều kiện c.get('/').status_code == 200; nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert c.get('/').status_code==200
            # Fixed safe synthetic paths; never send to real external services.
            # VI: Khởi tạo cấu trúc dữ liệu cases chứa các trường hoặc phần tử dùng bên dưới.
            cases=[('GET','/tienda1/index.jsp',''),('GET','/tienda1/publico/caracteristicas.jsp?id=2',''),('POST','/tienda1/publico/anadir.jsp','id=2&cantidad=1'),('GET','/unseen/demo/path','')]
            for i in range(40):
                # VI: Lấy phần dữ liệu cases[i % len(cases)] đưa vào (method, path, body). Ghi mốc đồng hồ start để đo thời gian.
                method,path,body=cases[i%len(cases)];start=time.perf_counter()
                r=c.request(method,'/gateway'+path,content=body,headers={'x-demo-client':'client-'+str(i%2)});d=r.json();elapsed=(time.perf_counter()-start)*1000
                # VI: Xác minh điều kiện r.status_code == (403 if d['action'] == 'BLOCK' else 200 if d['action'] == 'ALLOW' else 503); nếu sai, dừng kiểm thử hoặc thí nghiệm.
                assert r.status_code==(403 if d['action']=='BLOCK' else 200 if d['action']=='ALLOW' else 503)
                # VI: Xác minh điều kiện (d['backend_status'] is not None) == (d['action'] == 'ALLOW'); nếu sai, dừng kiểm thử hoặc thí nghiệm.
                assert (d['backend_status'] is not None)==(d['action']=='ALLOW')
                # VI: Bổ sung dữ liệu vào cấu trúc bằng records.append.
                records.append({'case':i%len(cases),'status':r.status_code,'elapsed_ms':elapsed,**d})
            events=c.get('/api/events').json();assert len(events['events'])==len(records);assert sum(events['totals'].values())==len(records);assert app.state.forwarded==events['totals'].get('ALLOW',0)
            # VI: Xác minh điều kiện not events['totals'].get('ERROR', 0); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert not events['totals'].get('ERROR',0)
            # VI: Xác minh điều kiện len({x['event_id'] for x in records}) == len(records); nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert len({x['event_id'] for x in records})==len(records)
            if mode=='monitor':assert events['totals']=={'ALLOW':40}
            persisted=create_app(model,db,mode)
            from fastapi.testclient import TestClient
            # VI: Xác minh điều kiện TestClient(persisted).get('/api/events').json()['totals'] == events['totals']; nếu sai, dừng kiểm thử hoặc thí nghiệm.
            assert TestClient(persisted).get('/api/events').json()['totals']==events['totals']
        return {'mode':mode,'n':len(records),'totals':events['totals'],'forwarded':app.state.forwarded,'ml_alerts':sum(r['ml_alert'] for r in records),'behavior_alerts':sum(r['behavior_alert'] for r in records),'p50_ms':float(np.percentile([r['elapsed_ms'] for r in records],50)),'p95_ms':float(np.percentile([r['elapsed_ms'] for r in records],95)),'persistence_pass':True,'records':records}
    finally:
        server.should_exit=True;thread.join(10);sock.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    model,receipt=fit_verified(a.data);(a.out/'fit.json').write_text(json.dumps(receipt,indent=2));print('Verified frozen model calibration',receipt,flush=True)
    with tempfile.TemporaryDirectory() as td:
        results=[run_http(model,Path(td)/(mode+'.sqlite3'),mode) for mode in ('monitor','lab-block')]
    (a.out/'http.json').write_text(json.dumps({'scope':'Localhost HTTP; in-process ASGI business; synthetic request patterns; unknown CSIC endpoints may return backend 404; no production throughput claim','results':results},indent=2));print(json.dumps([{k:v for k,v in r.items() if k!='records'} for r in results],indent=2),flush=True)
