# VI: Chạy kiểm thử HTTP demo S0/S1 và ghi bằng chứng phản hồi.
"""Start a real loopback Uvicorn server and exercise HTTP. Uses temporary DB via env.
This is a sequential local integration measurement, not production performance."""
import subprocess,sys,time,os,tempfile,json,socket
from pathlib import Path
import httpx,numpy as np
# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    with tempfile.TemporaryDirectory() as td:
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env=dict(os.environ,API_DEMO_DB=str(Path(td)/'events.sqlite3'))
        # VI: Tính log từ ROOT / 'results/current/http_server.log'.
        log=ROOT/'results/current/http_server.log'
        with log.open('w') as f:
            p=subprocess.Popen([sys.executable,'-m','uvicorn','gateway_demo.app:app','--host','127.0.0.1','--port',str(port)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
            try:
                with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=5,trust_env=False) as c:
                    for _ in range(80):
                        # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
                        try:
                            if c.get('/api/metrics').status_code==200:break
                        except httpx.HTTPError:time.sleep(.15)
                    else:raise RuntimeError('Server start failed')
                    # VI: Khởi tạo cấu trúc dữ liệu samples chứa các trường hoặc phần tử dùng bên dưới.
                    samples=[]
                    for cat in ('normal','SQL Injection','LOG4J','all'):
                        r=c.get('/api/samples',params={'category':cat});r.raise_for_status();samples.extend(r.json())
                    # VI: Khởi tạo cấu trúc dữ liệu results chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu lat chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu inference chứa các trường hoặc phần tử dùng bên dưới.
                    results=[];lat=[];inference=[]
                    for model in ('S0','S1'):
                        for row in samples:
                            start=time.perf_counter();res=c.post('/api/replay',json={'row_id':row['row_id'],'model':model});ms=(time.perf_counter()-start)*1000
                            d=res.json();assert res.status_code==(403 if d['action']=='BLOCK' else 200);lat.append(ms);inference.append(d['inference_ms']);results.append({'model':model,'action':d['action'],'status':res.status_code,'row_id':row['row_id'],'label':row['label'],'roundtrip_ms':ms})
                    live=c.get('/gateway/orders/123?model=S1');assert live.status_code in (200,403)
                    ev=c.get('/api/events',params={'limit':500}).json();assert len(ev['events'])==len(results)+1;assert set(ev['totals'])=={'ALLOW','BLOCK'}
                    # VI: Khởi tạo cấu trúc dữ liệu out chứa các trường hoặc phần tử dùng bên dưới.
                    out={'status':'PASS','scope':'real localhost HTTP, sequential, mock backend, feature replay','replays':len(results),'live_http_status':live.status_code,'persisted_events':len(ev['events']),'totals':ev['totals'],'p50_roundtrip_ms':float(np.percentile(lat,50)),'p95_roundtrip_ms':float(np.percentile(lat,95)),'p95_model_inference_ms':float(np.percentile(inference,95)),'cases':results}
                    (ROOT/'results/current/http_smoke.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))
            finally:p.terminate();p.wait(timeout=10)
if __name__=='__main__':main()
