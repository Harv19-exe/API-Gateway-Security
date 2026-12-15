"""Kiểm tra cấu hình đường dẫn và hash offline bằng standard library, không truy cập mạng."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import bootstrap


class BootstrapTests(unittest.TestCase):
    """Xác minh đầu vào launcher trước bước cài dependency hoặc chạy ML."""

    def test_unicode_dataset_path(self):
        """Đường dẫn có dấu/khoảng trắng phải được giữ nguyên."""
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/'Dữ liệu nghiệm thu'
            folder.mkdir(); (folder/'normalTrafficTraining.txt').write_text('fixture only')
            self.assertEqual(bootstrap.find_data(str(folder)),folder.resolve())

    def test_invalid_explicit_path_does_not_fallback(self):
        """Cấu hình sai phải báo lỗi rõ, không dùng nhầm dữ liệu nơi khác."""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                bootstrap.find_data(str(Path(directory)/'missing'))

    def test_pinned_requirements(self):
        """Bộ pin đọc đúng file include, giữ nguyên phiên bản model lịch sử."""
        pins=bootstrap.requirements(bootstrap.ROOT/'requirements_refinement.txt')
        self.assertEqual(pins['torch'],'2.10.0')
        self.assertEqual(pins['gensim'],'4.4.0')
        self.assertEqual(pins['numpy'],'2.3.5')
        self.assertEqual(pins['fastapi'],'0.128.2')

    def test_wheel_hash_rejects_tampering(self):
        """Manifest phải xác thực byte trước cài offline; đây chỉ là fixture unit."""
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'wheelhouse';folder.mkdir()
            wheel=folder/'fixture.whl';wheel.write_bytes(b'unit fixture, not an installer')
            (folder.parent/'SHA256SUMS.txt').write_text(hashlib.sha256(wheel.read_bytes()).hexdigest()+'  wheelhouse/fixture.whl\n')
            bootstrap.verify_wheelhouse(folder)
            wheel.write_bytes(b'tampered')
            with self.assertRaises(ValueError):bootstrap.verify_wheelhouse(folder)

    def test_empty_wheelhouse_rejected(self):
        """Không chấp nhận một ZIP hoặc wheelhouse rỗng như bộ cài offline."""
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'wheelhouse';folder.mkdir()
            (folder.parent/'SHA256SUMS.txt').write_text('')
            with self.assertRaises(FileNotFoundError):bootstrap.verify_wheelhouse(folder)


if __name__=='__main__':unittest.main(verbosity=2)
