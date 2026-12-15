# VI: Điểm khởi động sản phẩm: đọc tham số, nạp mô hình và phục vụ trên loopback.
import argparse
import json
from pathlib import Path
import uvicorn
import threading
import time
import socket
from alpha.model import load_serving
from alpha.app import create_app
from alpha.lifecycle import LocalControl

if __name__ == '__main__':
    # VI: Tạo bộ đọc tham số dòng lệnh p.
    p = argparse.ArgumentParser(description='API Gateway Security localhost; Monitor mặc định.')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p.add_argument('--data', type=Path, help='Optional folder to verify training dataset provenance')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p.add_argument('--mode', choices=['monitor','lab-block'], default='monitor')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--profile',choices=['business','csic'],default='business',help='Business lab mặc định; CSIC giữ nguyên để đối chiếu nghiên cứu')
    # VI: Khai báo tùy chọn dòng lệnh cho người chạy thí nghiệm.
    p.add_argument('--db', type=Path, default=Path('runtime/alpha.sqlite3'))
    p.add_argument('--stop-file',type=Path,help='Optional local test lifecycle control, must be inside runtime/')
    a = p.parse_args()
    # VI: Báo port bận trước khi nạp model/đụng DB; không dừng nhầm server đang giữ port.
    if not 1<=a.port<=65535:
        p.error('Port phải nằm trong 1..65535.')
    with socket.socket() as probe:
        try:probe.bind(('127.0.0.1',a.port))
        except OSError:
            p.exit(2,f'Port {a.port} đang bận hoặc không được phép. Dùng cửa sổ chạy gốc/Stop.cmd của đúng source, hoặc --port khác.\n')
    control=LocalControl(a.port,a.stop_file)
    print(f'Verifying and loading trained {a.profile} normal-only Hybrid on CPU...', flush=True)
    model, receipt = load_serving(a.profile,a.data)
    print(json.dumps(receipt, indent=2), flush=True)
    app = create_app(model, a.db, a.mode)
    # VI: Chỉ công bố receipt đã xác minh, không lưu payload hay địa chỉ file dữ liệu.
    app.state.model_receipt = receipt
    server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=a.port,access_log=False))
    def watch_stop():
        """Công bố kênh sau startup; server tự thoát sạch theo Stop.cmd hoặc stop-file QA riêng."""
        while not server.started and not server.should_exit:
            time.sleep(.05)
        if server.should_exit:return
        control.publish()
        while not server.should_exit:
            if control.stop.is_file():
                server.should_exit=True
                return
            time.sleep(.1)
    watcher=threading.Thread(target=watch_stop,daemon=True)
    watcher.start()
    try:server.run()
    finally:
        # VI: Chờ watcher ngừng trước khi xóa kênh, tránh publish receipt sau khi server đã thoát.
        server.should_exit=True
        watcher.join(2)
        control.cleanup()
