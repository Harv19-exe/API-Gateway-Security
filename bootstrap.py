"""Khởi động Windows bằng venv ổn định; kiểm tra đủ dependency trước khi cài."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def requirements(path, seen=None):
    """Đọc requirements đệ quy; chỉ chấp nhận pin package==version của sản phẩm."""
    seen = set() if seen is None else seen
    if path in seen:
        return {}
    seen.add(path)
    pins = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('-r '):
            pins.update(requirements(path.parent / line[3:].strip(), seen))
        elif re.fullmatch(r'[A-Za-z0-9_-]+==[A-Za-z0-9.+_-]+', line):
            name, version = line.split('==')
            pins[name] = version
        else:
            raise ValueError('Requirements phải có phiên bản khóa: ' + line)
    return pins


def missing_dependencies():
    """Kiểm tra phiên bản cài thực tế; không tự hạ/chuyển phiên bản để vượt kiểm tra."""
    missing = []
    for name, version in requirements(ROOT / 'requirements_runtime.txt').items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed != version:
            missing.append(f'{name}=={version} (hiện tại: {installed or "chưa cài"})')
    return missing


def find_data(explicit=None):
    """Ưu tiên cấu hình người chạy, sau đó thư mục CSIC2010 cạnh source hoặc handover."""
    configured = explicit or os.environ.get('CSIC_DATA')
    candidates = [Path(configured).expanduser()] if configured else [
        base / suffix for base in (ROOT, ROOT.parent, ROOT.parent.parent)
        for suffix in ('CSIC2010', 'inputs/CSIC2010_Dataset/CSIC2010')]
    for candidate in candidates:
        if (candidate / 'normalTrafficTraining.txt').is_file():
            return candidate.resolve()
    raise FileNotFoundError('Thiếu normalTrafficTraining.txt. Giải nén CSIC2010 cạnh source '
                            'hoặc chạy Run.cmd "đường dẫn thư mục CSIC2010" / đặt CSIC_DATA.')


def verify_wheelhouse(folder):
    """Xác minh từng wheel theo manifest trước khi cho pip cài offline."""
    manifest = folder.parent / 'SHA256SUMS.txt'
    if not manifest.is_file():
        raise FileNotFoundError('Wheelhouse cần SHA256SUMS.txt ở thư mục cha.')
    hashes = {}
    for line in manifest.read_text(encoding='utf-8').splitlines():
        pin, name = line.split(maxsplit=1)
        hashes[Path(name.strip().lstrip('*')).name] = pin
    for wheel in folder.glob('*.whl'):
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != hashes.get(wheel.name):
            raise ValueError('Checksum wheel không hợp lệ: ' + wheel.name)
    if not list(folder.glob('*.whl')):
        raise FileNotFoundError('Wheelhouse trống; không thể cài offline.')
def find_wheelhouse():
    """Ưu tiên cấu hình rõ ràng; tự tìm bộ offline giải nén cạnh source để Run.cmd không cần mạng."""
    configured=os.environ.get('GATEWAY_WHEELHOUSE')
    if configured:
        folder=Path(configured).expanduser().resolve()
        verify_wheelhouse(folder)
        return folder
    candidates=[ROOT/'wheelhouse',ROOT.parent/'API_Gateway_Offline_Windows/wheelhouse']
    for folder in candidates:
        if folder.is_dir():
            verify_wheelhouse(folder)
            return folder.resolve()
    return None


def main():
    """Đảm bảo runtime đúng, cài khi thiếu, rồi chạy model thật hoặc toàn bộ pytest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['run', 'test', 'check'])
    parser.add_argument('data', nargs='?')
    parser.add_argument('--mode', choices=['monitor', 'lab-block'], default='monitor')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--profile',choices=['business','csic'],default='business')
    parser.add_argument('--core', action='store_true', help='Chạy core unittest; không thay thế toàn bộ pytest lịch sử')
    parser.add_argument('--stop-file',type=Path,help='Private local control for supervised test process')
    parser.add_argument('--db',type=Path,help='Local database path for an isolated lab instance')
    args = parser.parse_args()
    if sys.version_info[:2] not in ((3, 10), (3, 12), (3, 13)) or struct.calcsize('P') != 8:
        parser.exit(2, 'Cần Python 3.10/3.12/3.13 64-bit; offline đã kiểm tra riêng 3.10.\n')
    os.chdir(ROOT)
    os.environ.update(PYTHONHASHSEED='42', PYTHONUTF8='1', OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    # VI: Tạo venv trong source, tái dùng ở lần sau; không sửa Python hệ thống.
    python = ROOT / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if Path(sys.prefix).resolve() != (ROOT / '.venv').resolve():
        if not python.is_file():
            print('Tạo .venv bằng', sys.executable, flush=True)
            venv.EnvBuilder(with_pip=True).create(ROOT / '.venv')
        return subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    missing = missing_dependencies()
    if args.operation == 'check':
        print('\n'.join(missing) if missing else 'Dependency khóa đầy đủ.')
        return 1 if missing else 0
    # VI: Trọng số thật đã đóng gói; dataset chỉ cần khi chủ động yêu cầu kiểm provenance.
    data = find_data(args.data) if args.operation == 'run' and args.profile=='csic' and (args.data or os.environ.get('CSIC_DATA')) else None
    if missing:
        print('Dependency còn thiếu hoặc sai phiên bản:\n' + '\n'.join(missing), flush=True)
        command = [str(python), '-m', 'pip', 'install', '--retries', '1', '-r', 'requirements_runtime.txt']
        wheelhouse = find_wheelhouse()
        if wheelhouse:
            folder = wheelhouse
            print('Cài từ bộ offline đã xác minh:',folder,flush=True)
            command.extend(['--no-index', '--find-links', str(folder)])
        rc = subprocess.call(command)
        if rc:
            print('Không cài được dependency. Giữ nguyên model; chưa khởi động server.', flush=True)
            return rc
        if missing_dependencies():
            raise RuntimeError('Phiên bản sau cài chưa khớp requirements.')
    # VI: Import thử thư viện nhị phân và pip check trước khi chạy, không che lỗi DLL/dependency.
    rc = subprocess.call([str(python), '-c', 'import numpy,pandas,sklearn,scipy,fastapi,httpx,uvicorn; from alpha.model import load_serving; load_serving()'])
    if rc:
        return rc
    rc = subprocess.call([str(python), '-m', 'pip', 'check'])
    if rc:
        return rc
    if args.operation == 'test' and args.core:
        print('CORE UNITTEST ONLY: full historical pytest remains a separate requirement.',flush=True)
        command=[str(python),'-m','unittest','discover','-s','tests','-p','test_*unittest.py','-v']
    else:
        command = [str(python), '-m', 'pytest', '-q'] if args.operation == 'test' else [
        str(python), '-u', '-m', 'alpha.launch', '--mode', args.mode, '--port', str(args.port)]
    if args.operation == 'run' and data is not None:
        command.extend(['--data', str(data)])
    if args.operation=='run':command.extend(['--profile',args.profile])
    if args.operation == 'run' and args.stop_file is not None:
        command.extend(['--stop-file',str(args.stop_file)])
    if args.operation == 'run' and args.db is not None:
        command.extend(['--db',str(args.db)])
    return subprocess.call(command)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print('KHỞI ĐỘNG THẤT BẠI:', error, file=sys.stderr)
        raise SystemExit(1)
