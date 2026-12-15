"""Hồi quy launcher offline và kênh dừng hợp tác, không dùng network hay kill process."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import bootstrap
from alpha.lifecycle import LocalControl,request_stop


class ClosureTests(unittest.TestCase):
    """Kiểm đúng nguồn wheel và giới hạn quyền điều khiển trong một source."""
    def test_autodetect_sibling_offline(self):
        """Source và offline giải nén cạnh nhau được nhận diện, kiểm hash trước khi cài."""
        with tempfile.TemporaryDirectory() as folder:
            parent=Path(folder);source=parent/'API_Gateway_Security';source.mkdir()
            wheelhouse=parent/'API_Gateway_Offline_Windows/wheelhouse';wheelhouse.mkdir(parents=True)
            wheel=wheelhouse/'fixture.whl';wheel.write_bytes(b'unit fixture only')
            (wheelhouse.parent/'SHA256SUMS.txt').write_text(hashlib.sha256(wheel.read_bytes()).hexdigest()+'  wheelhouse/fixture.whl\n')
            with patch.object(bootstrap,'ROOT',source),patch.dict('os.environ',{},clear=True):
                self.assertEqual(bootstrap.find_wheelhouse(),wheelhouse.resolve())
                wheel.write_bytes(b'altered')
                with self.assertRaises(ValueError):bootstrap.find_wheelhouse()

    def test_explicit_bad_wheelhouse_never_falls_back(self):
        """Cấu hình tường minh hỏng phải lỗi, không âm thầm chuyển nguồn cài."""
        with tempfile.TemporaryDirectory() as folder,patch.dict('os.environ',{'GATEWAY_WHEELHOUSE':folder}):
            with self.assertRaises(FileNotFoundError):bootstrap.find_wheelhouse()

    def test_cooperative_stop_and_cleanup(self):
        """Receipt của server tự đăng ký cho phép gửi file dừng, cleanup đúng nonce."""
        with tempfile.TemporaryDirectory() as folder:
            control=LocalControl(8766,root=folder);control.publish()
            payload=request_stop(8766,root=folder)
            self.assertEqual(payload['nonce'],control.nonce)
            self.assertTrue(control.stop.exists())
            control.cleanup()
            self.assertFalse(control.stop.exists());self.assertFalse(control.record.exists())

    def test_cleanup_preserves_later_owner(self):
        """Server cũ không được xóa receipt của phiên mới giữ cùng port."""
        with tempfile.TemporaryDirectory() as folder:
            first=LocalControl(8766,root=folder);first.publish()
            later=LocalControl(8766,root=folder);later.publish()
            first.cleanup()
            self.assertEqual(json.loads(later.record.read_text())['nonce'],later.nonce)
            later.cleanup()

    def test_external_control_path_rejected(self):
        """Không cho Stop.cmd ghi ngoài runtime dù receipt bị sửa."""
        with tempfile.TemporaryDirectory() as folder:
            control=LocalControl(8766,root=folder);control.publish()
            payload=json.loads(control.record.read_text());payload['stop_file']=str(Path(folder)/'outside')
            control.record.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):request_stop(8766,root=folder)
            self.assertFalse((Path(folder)/'outside').exists());control.cleanup()

    def test_invalid_port_or_unregistered_server(self):
        """Không dò PID hoặc dừng process chưa đăng ký; port sai bị từ chối trước I/O."""
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):request_stop(8766,root=folder)
            for port in [0,65536]:
                with self.assertRaises(ValueError):LocalControl(port,root=folder)

    def test_stop_never_overwrites_existing_data(self):
        """Receipt sửa trỏ tới DB trong runtime cũng không được ghi đè dữ liệu hiện có."""
        with tempfile.TemporaryDirectory() as folder:
            control=LocalControl(8766,root=folder);control.publish()
            database=control.runtime/'orders.sqlite3';original=b'Preserve existing business data';database.write_bytes(original)
            payload=json.loads(control.record.read_text());payload['stop_file']=str(database)
            control.record.write_text(json.dumps(payload))
            with self.assertRaises(FileExistsError):request_stop(8766,root=folder)
            self.assertEqual(database.read_bytes(),original);control.cleanup()


if __name__=='__main__':unittest.main(verbosity=2)
