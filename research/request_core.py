"""Tiền xử lý portable: giữ nguyên logic parser/fingerprint/rank của protocol CSIC; không import thư viện ML."""
import hashlib, json, re
from urllib.parse import urlsplit, parse_qsl, unquote
import numpy as np
FILES = {'normalTrafficTraining.txt': (36000, '80dc393c73afd08df28351e1470e3bbf'), 'normalTrafficTest.txt': (36000, '475d761acdb349a5d2e5404e9f3a4ebb'), 'anomalousTrafficTest.txt': (25065, 'd03503ed45d198b4cebdefec1f540131')}
START = re.compile('(?m)^(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH|CONNECT|TRACE) ([^\\n]+?) HTTP/1\\.[01][ \\t]*$')
SEED = 42
BUDGET = 0.01

def parse_dump(raw):
    """Tách dump HTTP đã kiểm checksum thành request, loại header nhãn/thời gian để tránh leakage."""
    s = raw.decode('latin-1').replace('\r\n', '\n').replace('\r', '\n')
    m = list(START.finditer(s))
    rows = []
    if not m or s[:m[0].start()].strip():
        raise ValueError('invalid HTTP dump')
    for i, a in enumerate(m):
        chunk = s[a.end():m[i + 1].start() if i + 1 < len(m) else len(s)].removeprefix('\n')
        head, sep, body = chunk.partition('\n\n')
        h = {}
        for line in head.splitlines():
            if not line.strip():
                continue
            k, c, v = line.partition(':')
            if not c or not re.fullmatch("[!#$%&\\'*+.^_`|~0-9A-Za-z-]+", k):
                raise ValueError(f'malformed header at request {i}')
            k = k.lower()
            h[k] = h[k] + ' ' + v.strip() if k in h else v.strip()
        h = {k: v for k, v in h.items() if k not in {'attack_tag', 'x-attack-tag', 'date'}}
        rows.append({'method': a.group(1), 'url': a.group(2), 'headers': h, 'body': body.rstrip('\n') if sep else ''})
    return rows

def digest(r):
    """Fingerprint JSON canonical để khóa membership và phát hiện overlap."""
    return hashlib.sha256(json.dumps(r, sort_keys=True, ensure_ascii=True).encode()).hexdigest()

def threshold(s):
    """Chọn order statistic trên normal calibration theo ngân sách FPR, dùng dấu lớn hơn nghiêm ngặt."""
    a = np.sort(np.asarray(s, float))
    if not len(a) or not np.isfinite(a).all():
        raise ValueError('invalid calibration')
    return float(a[len(a) - int(np.floor(BUDGET * len(a))) - 1])

def ranks(ref, v):
    """Đưa điểm về rank bằng searchsorted left để xử lý tie bảo thủ."""
    return np.searchsorted(np.sort(ref), v, side='left') / len(ref)

def normalize(raw, expected_md5):
    """Chỉ cho phép chuyển LF sang CRLF khi checksum gốc khớp, không tự sửa dữ liệu."""
    if hashlib.md5(raw).hexdigest() == expected_md5:
        return (raw, 'none')
    if b'\r' not in raw:
        fixed = raw.replace(b'\n', b'\r\n')
        if hashlib.md5(fixed).hexdigest() == expected_md5:
            return (fixed, 'LF to CRLF only')
    raise ValueError('MD5 mismatch after permitted newline conversion')
CONTENT_HEADERS = {'cookie', 'set-cookie', 'content-type', 'authorization', 'referer', 'x-forwarded-for'}

def normalize_text(s, recursive=False):
    """Giới hạn độ dài và mức parse đệ quy để tránh tốn bộ nhớ; không thay đổi protocol đã khóa."""
    s = s[:4096]
    if not recursive:
        return s
    cur = s
    for _ in range(2):
        nxt = unquote(cur, errors='replace')
        if nxt == cur:
            break
        cur = nxt[:4096]
    pieces = [s] if cur == s else [s, cur]
    if cur.lstrip().startswith(('{', '[')):
        try:
            obj = json.loads(cur)
        except (ValueError, RecursionError):
            obj = None
        todo = [(obj, 0)]
        seen = 0
        while todo and seen < 128:
            x, d = todo.pop()
            seen += 1
            if d >= 4:
                continue
            if isinstance(x, dict):
                for k, v in list(x.items())[:32]:
                    pieces.append(str(k)[:128])
                    todo.append((v, d + 1))
            elif isinstance(x, list):
                todo.extend(((v, d + 1) for v in x[:32]))
            elif isinstance(x, str):
                pieces.append(unquote(x[:512], errors='replace'))
    return ' '.join(pieces)[:8192]

def payload(r, recursive=False):
    """Chọn path/query/body/content headers làm nội dung ML, không dùng nhãn tấn công."""
    u = urlsplit(r['url'])
    parts = [u.path, u.query, r['body']]
    parts.extend((k + ' ' + v for k, v in sorted(r['headers'].items()) if k in CONTENT_HEADERS))
    return ' '.join((normalize_text(p, recursive) for p in parts))[:12288]

def lex(s):
    """Token hóa theo mẫu nghiên cứu, giới hạn tối đa 128 token mỗi payload."""
    return re.findall('[a-zA-Z]+|\\d+|[^\\w\\s]', s.lower())[:128]
UUID = re.compile('[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\\Z')

def kind(value):
    """Phân biệt integer/UUID/string để tổng quát hóa cấu trúc đường dẫn."""
    if value.isascii() and value.isdigit():
        return 'integer'
    if UUID.fullmatch(value):
        return 'uuid'
    return 'string'

def path_key(s):
    """Tạo khóa static/dynamic cho trie giống MRG prototype."""
    t = kind(s)
    return ('dynamic', t) if t != 'string' else ('static', s)

def parse(req):
    """Lấy method, segment và query từ request phục vụ kiểm tra cấu trúc."""
    u = urlsplit(req['url'])
    return ([s for s in u.path.split('/') if s], req['method'].upper(), parse_qsl(u.query, keep_blank_values=True))
