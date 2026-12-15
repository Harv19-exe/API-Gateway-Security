# VI: Khởi động demo S0/S1 và mở trang khi server sẵn sàng.
"""Run on local loopback and open the dashboard after HTTP becomes ready."""
import socket,threading,time,webbrowser
import httpx,uvicorn
# VI: Đặt giá trị ban đầu/cấu hình HOST = '127.0.0.1'. Đặt giá trị ban đầu/cấu hình PORT = 8765. Tính URL từ f'http://{HOST}:{PORT}'.
HOST='127.0.0.1';PORT=8765;URL=f'http://{HOST}:{PORT}'

# VI: Chờ server sẵn sàng rồi mở trình duyệt cục bộ.
def open_when_ready():
    for _ in range(120):
        # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
        try:
            if httpx.get(URL+'/api/metrics',timeout=.8,trust_env=False).status_code==200:
                webbrowser.open(URL);return
        except httpx.HTTPError:pass
        time.sleep(.25)

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    with socket.socket() as s:
        # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
        try:s.bind((HOST,PORT))
        except OSError:raise SystemExit(f'Port {PORT} already in use; close previous instance.')
    print('Dashboard:',URL,flush=True)
    threading.Thread(target=open_when_ready,daemon=True).start()
    uvicorn.run('gateway_demo.app:app',host=HOST,port=PORT)
if __name__=='__main__':main()
