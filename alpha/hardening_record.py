# VI: Ghi nhận checksum và bằng chứng của vòng hardening Alpha.
"""Record commands, source and dataset hashes, logs and exit codes without raw payloads."""
import argparse,hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path
from importlib.metadata import version

# VI: Tính SHA-256 của tệp làm bằng chứng.
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    # VI: Tính out từ Path('results/alpha_hardening') / a.name. Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    out=Path('results/alpha_hardening')/a.name;out.mkdir(parents=True,exist_ok=False)
    sources={str(x):sha(x) for folder in ('alpha','research','tests','scripts') for x in sorted(Path(folder).glob('*.py'))}
    for x in sorted(Path('.').glob('requirements*.txt')):sources[str(x)]=sha(x)
    # VI: Tính data từ Path(a.command[a.command.index('--data') + 1]) if '--data' in a.command else Path(os.getenv('EVIDENCE_DA….
    data=Path(a.command[a.command.index('--data')+1]) if '--data' in a.command else Path(os.getenv('EVIDENCE_DATA_DIR','/mnt/data'))
    inputs={n:sha(data/n) for n in ('normalTrafficTraining.txt','normalTrafficTest.txt','anomalousTrafficTest.txt') if (data/n).is_file()}
    # VI: Ghi mốc đồng hồ start để đo thời gian.
    start=time.perf_counter();
    with (out/'stdout.log').open('w') as stdout,(out/'stderr.log').open('w') as stderr:
        r=subprocess.run(a.command,stdout=stdout,stderr=stderr)
    # VI: Khởi tạo cấu trúc dữ liệu receipt chứa các trường hoặc phần tử dùng bên dưới.
    receipt={'command':a.command,'cwd':str(Path.cwd()),'exit_code':r.returncode,'elapsed_seconds':time.perf_counter()-start,'python':sys.version,'platform':platform.platform(),'packages':{x:version(x) for x in ('numpy','torch','gensim','fastapi','uvicorn','httpx','pytest')},'env':{k:os.getenv(k) for k in ('PYTHONHASHSEED','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},'source_sha256':sources,'input_sha256':inputs}
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(a.name,r.returncode,flush=True);sys.exit(r.returncode)
if __name__=='__main__':main()
