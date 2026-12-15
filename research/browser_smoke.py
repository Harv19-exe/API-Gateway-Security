# VI: Kiểm thử trình duyệt cho demo S0/S1 qua cầu nối HTTP.
"""Chromium browser test for local demo; Playwright/Chromium optional."""
import subprocess,sys,time,os,tempfile,json,socket
from pathlib import Path
import httpx
from playwright.sync_api import sync_playwright
# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    with tempfile.TemporaryDirectory() as td:
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        # VI: Tính base từ f'http://127.0.0.1:{port}'.
        base=f'http://127.0.0.1:{port}'
        env=dict(os.environ,API_DEMO_DB=str(Path(td)/'events.sqlite3'))
        with (ROOT/'results/current/browser_server.log').open('w') as log:
            p=subprocess.Popen([sys.executable,'-m','uvicorn','gateway_demo.app:app','--host','127.0.0.1','--port',str(port)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
            try:
                for _ in range(80):
                    # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
                    try:
                        if httpx.get(base+'/api/metrics',timeout=1,trust_env=False).status_code==200:break
                    except httpx.HTTPError:time.sleep(.15)
                else:raise RuntimeError('server start failed')
                with sync_playwright() as pw:
                    # VI: Giữ sandbox mặc định cả trong helper lịch sử; không vượt giới hạn runtime để chụp ảnh.
                    opts={'headless':True}
                    if Path('/usr/bin/chromium').exists():opts['executable_path']='/usr/bin/chromium'
                    b=pw.chromium.launch(**opts);page=b.new_page(viewport={'width':1440,'height':1080});errors=[]
                    page.on('pageerror',lambda e:errors.append(str(e)))
                    # Offline DOM test. Chromium cannot navigate in this environment.
                    # Inject a fetch adapter to exercise the existing JS against the actual server.
                    # VI: Cầu nối HTTP dùng cho kiểm thử browser trong môi trường hạn chế.
                    def http_binding(source,url,opts):
                        if not url.startswith('/') or url.startswith('//'):raise ValueError('local API only')
                        with httpx.Client(trust_env=False,timeout=5) as c:
                            res=c.request(opts.get('method','GET'),base+url,headers=opts.get('headers'),content=opts.get('body'))
                        return {'status':res.status_code,'body':res.text,'contentType':res.headers.get('content-type','application/json')}
                    page.expose_binding('__local_http',http_binding)
                    # VI: Đặt giá trị ban đầu/cấu hình adapter = "<script>window.fetch=async (url,opts={})=>{const r=await window.__local_http(url,opts);return new Respo….
                    adapter="<script>window.fetch=async (url,opts={})=>{const r=await window.__local_http(url,opts);return new Response(r.body,{status:r.status,headers:{'Content-Type':r.contentType}})};</script>"
                    # VI: Đọc dữ liệu/cấu hình lưu trữ vào html bằng (ROOT / 'gateway_demo/index.html').read_text.
                    html=(ROOT/'gateway_demo/index.html').read_text(encoding='utf8')
                    page.set_content(html.replace('<main>','<main>'+adapter,1))
                    page.wait_for_function("document.querySelectorAll('#metrics tr').length===2 && document.querySelectorAll('#sample option').length===12")
                    for category in ('normal','SQL Injection'):
                        page.select_option('#category',category)
                        page.wait_for_function("cat => Array.from(document.querySelectorAll('#sample option')).every(o=>o.textContent.includes(cat)) && document.querySelectorAll('#sample option').length===12",arg=category)
                        page.click('#batch');page.wait_for_function("!document.querySelector('#batch').disabled")
                    page.wait_for_function("document.querySelector('#total').textContent==='24'")
                    page.click('#live');page.wait_for_function("document.querySelector('#total').textContent==='25'")
                    # VI: Xác minh điều kiện int(page.locator('#allowed').inner_text()) > 0 and int(page.locator('#blocked').inner_text()) > 0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
                    assert int(page.locator('#allowed').inner_text())>0 and int(page.locator('#blocked').inner_text())>0
                    # VI: Xác minh điều kiện not errors; nếu sai, dừng kiểm thử hoặc thí nghiệm.
                    assert not errors,errors
                    page.screenshot(path=str(ROOT/'results/current/dashboard.png'),full_page=True)
                    out={'status':'PASS','browser':b.version,'network_mode':'Offline Chromium DOM with injected fetch adapter to actual localhost HTTP server; direct browser navigation blocked by environment policy','checks':['metrics rendered','sample selector','batch replay normal','batch replay SQL Injection','local HTTP button','database dashboard updated','no JavaScript page errors'],'events':25,'allowed':int(page.locator('#allowed').inner_text()),'blocked':int(page.locator('#blocked').inner_text())};b.close()
                    (ROOT/'results/current/browser_smoke.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
            finally:p.terminate();p.wait(timeout=10)
if __name__=='__main__':main()
