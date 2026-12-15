"""Browser QA trực tiếp bằng model thật; không fallback sang model hoặc metric giả."""
import argparse
import json
from pathlib import Path
import socket
import tempfile
import threading
import time


def browser_path(explicit=None):
    """Ưu tiên browser chỉ định hoặc browser Windows sẵn có, giữ sandbox browser."""
    candidates = [Path(explicit)] if explicit else [
        Path('C:/Program Files/Google/Chrome/Application/chrome.exe'),
        Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')]
    return next((str(path) for path in candidates if path.is_file()), None)


def main():
    """Fit model khóa, mở localhost, kiểm tra view/controls và chụp ảnh nguyên bản."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--browser', help='Đường dẫn Chrome/Edge tùy chọn')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = {'status':'BLOCKED', 'scope':'Direct real-model browser QA; no adapter fallback'}
    try:
        # VI: Thiếu dependency cũng phải ghi receipt lỗi, không sinh ảnh thay thế.
        import uvicorn
        from playwright.sync_api import sync_playwright
        from alpha.app import create_app
        from alpha.model import fit_verified
        model, fit = fit_verified(args.data)
        (args.out/'fit.json').write_text(json.dumps(fit, indent=2), encoding='utf-8')
        with tempfile.TemporaryDirectory() as directory:
            app = create_app(model, Path(directory)/'audit.sqlite3')
            app.state.model_receipt = fit
            sock = socket.socket(); sock.bind(('127.0.0.1', 0))
            base = f'http://127.0.0.1:{sock.getsockname()[1]}'
            server = uvicorn.Server(uvicorn.Config(app, log_level='warning', access_log=False))
            thread = threading.Thread(target=server.run, kwargs={'sockets':[sock]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic()+15
                while not server.started:
                    if time.monotonic()>deadline:
                        raise TimeoutError('Gateway startup timeout')
                    time.sleep(.02)
                with sync_playwright() as playwright:
                    executable = browser_path(args.browser)
                    browser = playwright.chromium.launch(headless=True, **({'executable_path':executable} if executable else {}))
                    try:
                        page = browser.new_page(viewport={'width':1366,'height':768})
                        errors = []
                        page.on('pageerror', lambda error: errors.append(str(error)))
                        page.goto(base)
                        page.wait_for_function("document.getElementById('connection').textContent.includes('sẵn sàng')")
                        page.locator('nav a[href="#test"]').click()
                        page.locator('#sample').select_option('products'); page.locator('#send').click()
                        page.wait_for_function("document.getElementById('result-action').textContent==='ALLOW' && !document.getElementById('send').disabled")
                        assert '200' in page.locator('#result-data').inner_text()
                        page.screenshot(path=str(args.out/'monitor_allow.png'), full_page=True)
                        # VI: Monitor tạo đơn thật; status backend 201 phải xuất hiện.
                        page.locator('#sample').select_option('order'); page.locator('#send').click()
                        page.wait_for_function("document.getElementById('result-data').textContent.includes('201') && !document.getElementById('send').disabled")
                        before = page.request.get(base+'/api/backend').json()['order_count']
                        assert before == 1
                        page.locator('#mode').select_option('lab-block'); page.locator('#apply-mode').click()
                        page.wait_for_function("document.getElementById('notice').textContent.includes('Lab Block')")
                        # VI: BLOCK giới hạn body là rule riêng, không gán thành ML BLOCK.
                        page.locator('#sample').select_option('limit'); page.locator('#send').click()
                        page.wait_for_function("document.getElementById('result-action').textContent==='BLOCK' && !document.getElementById('send').disabled")
                        assert page.request.get(base+'/api/backend').json()['order_count'] == before
                        page.screenshot(path=str(args.out/'rule_block.png'), full_page=True)
                        layout = []
                        for width,height in [(1366,768),(1920,1080),(375,812),(812,375)]:
                            page.set_viewport_size({'width':width,'height':height})
                            for view in ('overview','test','events','model','behavior','backend'):
                                page.locator(f'nav a[href="#{view}"]').click()
                                assert page.locator('#'+view).is_visible()
                                assert not page.evaluate('document.documentElement.scrollWidth > innerWidth'), (width,height,view)
                                layout.append({'width':width,'height':height,'view':view,'overflow':False})
                            page.screenshot(path=str(args.out/f'backend_{width}x{height}.png'), full_page=True)
                        page.emulate_media(reduced_motion='reduce')
                        page.locator('nav a[href="#events"]').click()
                        page.locator('#filter-action').select_option('BLOCK')
                        page.locator('#filter-form').get_by_role('button', name='Lọc sự kiện', exact=True).click()
                        page.wait_for_function("Array.from(document.querySelectorAll('#event-rows tr')).some(row=>row.textContent.includes('BLOCK'))")
                        page.locator('#event-rows button').first.click()
                        assert page.locator('#event-dialog').is_visible()
                        page.keyboard.press('Escape')
                        assert not page.locator('#event-dialog').is_visible()
                        page.locator('#refresh').click(); page.wait_for_function("!document.getElementById('refresh').disabled")
                        assert not errors, errors
                        receipt.update(status='PASS', browser=browser.version, fit_calibration_equal=fit['calibration_equal'],
                            checks=['Monitor ALLOW backend read/create','rule BLOCK no mutation','filters/dialog/refresh',
                                    'six views','responsive overflow','reduced motion'],
                            layout=layout, javascript_errors=errors,
                            limitation='Rule BLOCK tested; ML quality/replay/HNSW require separate evidence.')
                    finally:
                        browser.close()
            finally:
                server.should_exit = True; thread.join(10); sock.close()
    except Exception as error:
        receipt.update(status='BLOCKED', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        (args.out/'browser.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
