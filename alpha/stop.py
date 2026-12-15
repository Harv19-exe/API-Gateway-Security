"""Lệnh dừng hợp tác theo port; dùng standard library, không cần mạng hoặc quyền kill process."""
import argparse
import sys
import time
from alpha.lifecycle import ROOT,request_stop


def main():
    """Đợi server tự dọn receipt rồi báo kết quả thật; timeout không được coi là đã dừng."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    request_stop(args.port)
    record=ROOT/'runtime'/f'server-{args.port}.json'
    deadline=time.monotonic()+15
    while record.exists():
        if time.monotonic()>deadline:
            raise TimeoutError('Đã gửi yêu cầu nhưng server chưa xác nhận dừng trong 15s; không kill cưỡng bức.')
        time.sleep(.1)
    print(f'Server port {args.port} đã tự dừng sạch.')
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (OSError,ValueError,KeyError,TimeoutError) as error:
        print('KHÔNG THỂ DỪNG:',error,file=sys.stderr)
        raise SystemExit(1)
