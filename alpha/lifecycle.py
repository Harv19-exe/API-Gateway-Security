"""Điều khiển dừng hợp tác cho server của chính source này; không kill PID hay thay quyền Windows."""
import json
import os
from pathlib import Path
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]


class LocalControl:
    """Lưu kênh file riêng theo port, chỉ công bố sau khi server thực sự khởi động."""
    def __init__(self,port,stop_file=None,root=ROOT):
        """Ràng buộc mọi file điều khiển vào runtime của đúng thư mục source."""
        if not 1<=int(port)<=65535:
            raise ValueError('Port phải nằm trong 1..65535.')
        self.root=Path(root).resolve()
        self.runtime=self.root/'runtime'
        self.port=int(port)
        self.nonce=uuid.uuid4().hex
        self.record=self.runtime/f'server-{self.port}.json'
        self.stop=Path(stop_file).resolve() if stop_file else self.runtime/f'stop-{self.nonce}'
        if not self.stop.is_relative_to(self.runtime) or self.stop.exists():
            raise ValueError('stop-file phải là đường dẫn mới bên trong runtime/.')

    def publish(self):
        """Ghi nguyên tử receipt điều khiển; PID chỉ để chẩn đoán, không được dùng để kill."""
        self.runtime.mkdir(exist_ok=True)
        payload=dict(root=str(self.root),port=self.port,pid=os.getpid(),nonce=self.nonce,
                     stop_file=str(self.stop),started_unix=time.time())
        temporary=self.runtime/f'control-{self.nonce}.tmp'
        temporary.write_text(json.dumps(payload),encoding='utf-8')
        temporary.replace(self.record)

    def cleanup(self):
        """Chỉ xóa receipt cùng nonce của phiên này; không xóa kênh của server khởi động sau."""
        if self.record.exists():
            payload=json.loads(self.record.read_text(encoding='utf-8'))
            if payload.get('nonce')==self.nonce:
                self.record.unlink()
        if self.stop.exists():
            self.stop.unlink()


def request_stop(port=8765,root=ROOT):
    """Gửi yêu cầu bằng file cho server đã tự đăng ký; tuyệt đối không dùng API điều khiển process OS."""
    root=Path(root).resolve()
    if not 1<=int(port)<=65535:
        raise ValueError('Port phải nằm trong 1..65535.')
    runtime=root/'runtime';record=runtime/f'server-{int(port)}.json'
    if not record.is_file():
        raise FileNotFoundError('Không có server đăng ký ở source/port này. Server cũ không hỗ trợ Stop.cmd; dùng cửa sổ chạy gốc hoặc quyền quản lý thông thường.')
    payload=json.loads(record.read_text(encoding='utf-8'))
    stop=Path(payload['stop_file']).resolve()
    if payload.get('root')!=str(root) or payload.get('port')!=int(port) or not stop.is_relative_to(runtime):
        raise ValueError('Receipt điều khiển không thuộc source/port này.')
    # VI: Tạo độc quyền để receipt bị sửa không ghi đè DB hoặc dữ liệu có sẵn trong runtime.
    with stop.open('x',encoding='utf-8') as handle:
        handle.write('User requested cooperative shutdown')
    return payload
