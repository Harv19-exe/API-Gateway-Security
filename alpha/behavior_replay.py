# VI: Kiểm thử tích lũy CUSUM qua HTTP trên chuỗi request có kiểm soát; không phải đánh giá hành vi thật.
"""Diagnostic: repeated real normal calibration requests, synthetic sequence order only."""
import argparse,json,socket,tempfile,threading,time
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import httpx,uvicorn
from alpha.app import create_app
from alpha.model import fit_verified,load_training
from research.external_protocol import digest

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    model,fit=fit_verified(a.data);groups,_=load_training(a.data);cal=groups[2];all_scores=model.cal
    # VI: Tạo hoặc biến đổi dữ liệu số high bằng np.flatnonzero. Tạo hoặc biến đổi dữ liệu số low bằng np.flatnonzero.
    high=np.flatnonzero((all_scores>model.drift+.1)&(all_scores<model.threshold-.01));low=np.flatnonzero(all_scores<model.drift-.1)
    # VI: Tạo bộ sinh ngẫu nhiên rng để lấy mẫu có thể tái lập. Lấy phần dữ liệu rng.permutation(high)[:30] đưa vào high. Lấy phần dữ liệu rng.permutation(low)[:30] đưa vào low.
    rng=np.random.default_rng(260611);high=rng.permutation(high)[:30];low=rng.permutation(low)[:30]
    with tempfile.TemporaryDirectory() as td:
        app=create_app(model,Path(td)/'events.sqlite3','lab-block');sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];server=uvicorn.Server(uvicorn.Config(app,log_level='warning',access_log=False));thread=threading.Thread(target=lambda:server.run(sockets=[sock]),daemon=True);thread.start()
        # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
        try:
            for _ in range(300):
                if server.started:break
                time.sleep(.02)
            else:raise RuntimeError('startup failed')
            with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=15,trust_env=False) as c:
                c.headers.clear();probes=[]
                # VI: Thực hiện một lượt gọi HTTP hoặc thao tác kiểm thử.
                def call(idx,client):
                    row=cal[int(idx)];u=urlsplit(row['url']);target='/gateway'+u.path+('?' +u.query if u.query else '')
                    headers=dict(row['headers']);headers.pop('content-length',None);headers['x-demo-client']=client
                    r=c.request(row['method'],target,headers=headers,content=row['body'].encode('latin-1'));d=r.json();assert r.status_code in (200,403)
                    return {'fingerprint':digest(row),'status':r.status_code,**d}
                # VI: Khởi tạo cấu trúc dữ liệu selected chứa các trường hoặc phần tử dùng bên dưới.
                selected={}
                for name,inds in [('high',high),('low',low)]:
                    for j,idx in enumerate(inds):
                        d=call(idx,f'probe-{name}-{j}');probes.append(d)
                        if not d['ml_alert'] and ((name=='high' and d['risk']>model.drift+.1) or (name=='low' and d['risk']<model.drift-.1)):
                            selected[name]=int(idx);break
                # VI: Xác minh điều kiện set(selected) == {'high', 'low'}; nếu sai, dừng kiểm thử hoặc thí nghiệm.
                assert set(selected)=={'high','low'},'no matching real score for replay'
                repeated={name:[] for name in selected}
                for i in range(25):
                    for name,idx in selected.items():repeated[name].append(call(idx,'repeat-'+name))
                # VI: Xác minh điều kiện all((not r['ml_alert'] for rows in repeated.values() for r in rows)); nếu sai, dừng kiểm thử hoặc thí nghiệm.
                assert all(not r['ml_alert'] for rows in repeated.values() for r in rows)
                # VI: Xác minh điều kiện any((r['behavior_alert'] and r['action'] == 'BLOCK' for r in repeated['high'])); nếu sai, dừng kiểm thử hoặc thí nghiệm.
                assert any(r['behavior_alert'] and r['action']=='BLOCK' for r in repeated['high'])
                # VI: Xác minh điều kiện all((not r['behavior_alert'] and r['action'] == 'ALLOW' for r in repeated['low'])); nếu sai, dừng kiểm thử hoặc thí nghiệm.
                assert all(not r['behavior_alert'] and r['action']=='ALLOW' for r in repeated['low'])
                events=c.get('/api/events').json();assert sum(events['totals'].values())==len(probes)+50
                # VI: Khởi tạo cấu trúc dữ liệu receipt chứa các trường hoặc phần tử dùng bên dưới.
                receipt={'scope':'Actual frozen model on normal calibration HTTP rows, repeated artificial sequences; NOT temporal attack evidence. High-risk normal repetition can cause false behavioral blocking. No thresholds changed.','fit':fit,'probes':probes,'sequences':repeated,'first_high_behavior_block':next(i+1 for i,r in enumerate(repeated['high']) if r['behavior_alert']),'totals':events['totals']}
                (a.out/'replay.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({'first_high_behavior_block':receipt['first_high_behavior_block'],'high_risk':repeated['high'][0]['risk'],'low_risk':repeated['low'][0]['risk'],'ml_alerts':sum(r['ml_alert'] for rs in repeated.values() for r in rs),'behavior_alerts_high':sum(r['behavior_alert'] for r in repeated['high']),'behavior_alerts_low':sum(r['behavior_alert'] for r in repeated['low']),'totals':events['totals']},indent=2),flush=True)
        finally:server.should_exit=True;thread.join(10);sock.close()
if __name__=='__main__':main()
