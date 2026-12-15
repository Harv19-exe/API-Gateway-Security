# VI: Ghi nhận cấu hình và bằng chứng Alpha.
import argparse, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path

# VI: Điểm vào thực thi: đọc cấu hình, chạy quy trình của module và lưu kết quả/bằng chứng.
def main():
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    # VI: Tính out từ Path('results/alpha') / a.name. Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
    out=Path('results/alpha')/a.name;out.mkdir(parents=True,exist_ok=False)
    cmd=a.command; started=time.time()
    with (out/'stdout.log').open('w') as stdout,(out/'stderr.log').open('w') as stderr:
        res=subprocess.run(cmd,stdout=stdout,stderr=stderr)
    # VI: Khởi tạo cấu trúc dữ liệu receipt chứa các trường hoặc phần tử dùng bên dưới.
    receipt={'command':cmd,'cwd':str(Path.cwd()),'exit_code':res.returncode,'elapsed_s':time.time()-started,'python':sys.version,'platform':platform.platform(),'env':{k:os.getenv(k) for k in ('PYTHONHASHSEED','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},'source_sha256':{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted(Path('alpha').glob('*.py'))}}
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)); print(a.name,res.returncode,flush=True);sys.exit(res.returncode)
if __name__=='__main__':main()
