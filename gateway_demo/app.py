# VI: Demo lịch sử S0/S1: suy luận trên đặc trưng bảng, replay và nhật ký SQLite; không phải Hybrid Alpha.
"""Local research demo: actual S0/S1 inference, decisions, SQLite audit.
No external upstream, no production-security claims. Start on loopback only.
"""
from pathlib import Path
import sys, json, sqlite3, time, hashlib, random, os
from datetime import datetime, timezone
from contextlib import closing
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, ConfigDict
# VI: Lấy phần dữ liệu Path(__file__).resolve().parents[1] đưa vào ROOT.
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_atrdf import derive, FEATURES
# VI: Tính BASE từ ROOT / 'results/current'. Tính CSV từ ROOT / 'data/processed/atrdf_dataset4_s0.csv'.
BASE=ROOT/'results/current'; CSV=ROOT/'data/processed/atrdf_dataset4_s0.csv'
# VI: Khởi tạo cấu trúc dữ liệu MODELS chứa các trường hoặc phần tử dùng bên dưới. Khởi tạo cấu trúc dữ liệu METRICS chứa các trường hoặc phần tử dùng bên dưới.
MODELS={}; METRICS={}
for name,folder in [('S0','s0_seed42'),('S1','s1')]:
    # VI: Tính path từ BASE / folder.
    path=BASE/folder
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào METRICS[name] bằng json.loads.
    METRICS[name]=json.loads((path/'metrics.json').read_text())
    # VI: Đọc dữ liệu/cấu hình lưu trữ vào MODELS[name] bằng joblib.load.
    MODELS[name]=joblib.load(path/'model.joblib')
    # VI: Artifact sklearn 1.8 bỏ multi_class; binary logistic 1.7 cần ovr, giữ nguyên weights/sigmoid.
    for estimator in getattr(MODELS[name], 'named_steps', {}).values():
        if estimator.__class__.__name__ == 'LogisticRegression' and len(estimator.classes_) == 2 and not hasattr(estimator, 'multi_class'):
            estimator.multi_class = 'ovr' # trusted artifacts generated locally only
# VI: Khởi tạo cấu trúc dữ liệu THRESHOLDS chứa các trường hoặc phần tử dùng bên dưới.
THRESHOLDS={'S0':METRICS['S0']['validation_selected_threshold'],'S1':METRICS['S1']['threshold']}
# VI: Đọc dữ liệu/cấu hình lưu trữ vào SPLIT bằng json.loads.
SPLIT=json.loads((BASE/'s0_seed42/split_indices.json').read_text())
if hashlib.sha256(CSV.read_bytes()).hexdigest()!=SPLIT['source_sha256']: raise RuntimeError('CSV hash mismatch')
DATA=pd.read_csv(CSV); TEST=set(SPLIT['split_indices']['test'])
# VI: Xác định đường dẫn DB. Tạo thư mục chứa dữ liệu hoặc kết quả cần ghi.
DB=Path(os.getenv("API_DEMO_DB",str(ROOT/"runtime/events.sqlite3"))); DB.parent.mkdir(parents=True,exist_ok=True)
app=FastAPI(title='API Gateway Security — local research demo',version='0.2.0')

# VI: Mở kết nối SQLite phục vụ demo S0/S1.
def connection():
    db=sqlite3.connect(DB,timeout=10); db.row_factory=sqlite3.Row; return db

# VI: Khởi tạo bảng nhật ký nếu chưa tồn tại.
def init_db():
    with closing(connection()) as db, db:
        db.execute('''CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, mode TEXT NOT NULL, model TEXT NOT NULL, endpoint TEXT NOT NULL, score REAL NOT NULL, threshold REAL NOT NULL, action TEXT NOT NULL, inference_ms REAL NOT NULL, expected TEXT, row_id INTEGER, reason TEXT NOT NULL)''')
init_db()

# VI: Backend ASGI mô phỏng: đếm lượt chuyển tiếp và trả phản hồi cục bộ, không gọi dịch vụ Internet.
def mock_backend(endpoint):
    return {'status':'mock response','endpoint':endpoint}

# VI: Đánh giá đầu vào theo cấu hình hiện tại và tổng hợp kết quả.
def evaluate(features,model='S1',mode='live',expected=None,row_id=None):
    if model not in MODELS: raise HTTPException(400,'Unknown model')
    start=time.perf_counter(); x=pd.DataFrame([{k:features[k] for k in FEATURES}],columns=list(FEATURES)); score=float(MODELS[model].predict_proba(x)[0,1]); latency=(time.perf_counter()-start)*1000
    # VI: Lấy phần dữ liệu THRESHOLDS[model] đưa vào threshold. Tính action từ 'BLOCK' if score >= threshold else 'ALLOW'.
    threshold=THRESHOLDS[model]; action='BLOCK' if score>=threshold else 'ALLOW'
    # VI: Tính reason từ f'{model} risk score {score:.6f} ' + ('>= ' if action == 'BLOCK' else '< ') + f'{threshold:.3f}'.
    reason=f'{model} risk score {score:.6f} '+('>= ' if action=='BLOCK' else '< ')+f'{threshold:.3f}'
    endpoint=str(features['endpoint_category'])[:120]; stamp=datetime.now(timezone.utc).isoformat()
    with closing(connection()) as db,db:
        cur=db.execute('INSERT INTO events(timestamp,mode,model,endpoint,score,threshold,action,inference_ms,expected,row_id,reason) VALUES(?,?,?,?,?,?,?,?,?,?,?)',(stamp,mode,model,endpoint,score,threshold,action,latency,expected,row_id,reason)); eid=cur.lastrowid
    return {'event_id':eid,'mode':mode,'model':model,'action':action,'score':score,'threshold':threshold,'inference_ms':latency,'expected':expected,'row_id':row_id,'reason':reason,'features':features,'mock_backend_called':False}

# VI: Schema dữ liệu yêu cầu replay cho API demo.
class Replay(BaseModel):
    model_config=ConfigDict(extra='forbid')
    row_id:int=Field(ge=0)
    # VI: Đặt giá trị ban đầu/cấu hình model = 'S1'.
    model:str='S1'

# VI: Trả trang HTML demo.
@app.get('/',response_class=HTMLResponse)
def index(): return (ROOT/'gateway_demo/index.html').read_text(encoding='utf8')
# VI: Tính confusion matrix, FPR, Recall, Precision, F1 và PR-AUC theo dự đoán từ ngưỡng.
@app.get('/api/metrics')
def metrics(): return {k:{'test':v['test'],'per_attack':v['test_recall_by_attack_type'],'threshold':THRESHOLDS[k]} for k,v in METRICS.items()}
# VI: Lấy mẫu từ tập test cố định phục vụ replay, không chọn theo dự đoán.
@app.get('/api/samples')
def samples(category:str='all',seed:int=42):
    if category not in ['all','normal',*DATA.attack_type.dropna().unique()]: raise HTTPException(400,'Unknown category')
    ids=sorted(TEST)
    if category=='normal': ids=[i for i in ids if DATA.at[i,'label']=='normal']
    elif category!='all': ids=[i for i in ids if DATA.at[i,'attack_type']==category]
    # VI: Tạo bộ sinh ngẫu nhiên chosen để lấy mẫu có thể tái lập.
    chosen=random.Random(seed).sample(ids,min(12,len(ids)))
    return [{'row_id':i,'label':DATA.at[i,'label'],'attack_type':None if pd.isna(DATA.at[i,'attack_type']) else DATA.at[i,'attack_type'],'endpoint':DATA.at[i,'endpoint_category']} for i in chosen]
# VI: Chạy model trên mẫu test được yêu cầu và ghi sự kiện.
@app.post('/api/replay')
def replay(data:Replay):
    if data.row_id not in TEST: raise HTTPException(400,'Only frozen held-out indices permitted')
    row=DATA.iloc[data.row_id]; features={k:row[k].item() if hasattr(row[k],'item') else row[k] for k in FEATURES}
    r=evaluate(features,data.model,'held-out feature replay',str(row.label),data.row_id)
    if r['action']=='ALLOW':
        r['backend']=mock_backend(features['endpoint_category']);r['mock_backend_called']=True
    return JSONResponse(r,status_code=403 if r['action']=='BLOCK' else 200)
# VI: Nhận HTTP, giới hạn đầu vào, trích request, đánh giá ML/CUSUM, áp policy, chuyển tiếp mock và ghi sự kiện.
@app.api_route('/gateway/{path:path}',methods=['GET','POST','PUT','DELETE','PATCH'])
async def gateway(path:str,request:Request,model:str=Query('S1')):
    # This local demo uses the same eight feature definitions. Control query `model`
    # is removed; mock backend is not a network forwarder. Do not expose publicly.
    body=bytearray()
    async for chunk in request.stream():
        # VI: Bổ sung dữ liệu vào cấu trúc bằng body.extend.
        body.extend(chunk)
        if len(body)>65536: raise HTTPException(413,'Demo request limit')
    from urllib.parse import urlencode
    query=urlencode([(k,v) for k,v in request.query_params.multi_items() if k!='model'])
    # VI: Tính url từ '/' + path + ('?' + query if query else '').
    url='/'+path+('?' +query if query else '')
    if len(url)>8192: raise HTTPException(414,'Demo URL limit')
    # VI: Thử thực hiện khối có thể phát sinh lỗi; các nhánh except/finally xử lý hoặc dọn dẹp theo quy định.
    try: text=bytes(body).decode('utf-8',errors='strict')
    except UnicodeError: raise HTTPException(400,'Only UTF-8 demo bodies supported')
    features=derive({'request':{'method':request.method,'url':url,'headers':dict(request.headers),'body':text}})
    r=evaluate(features,model,'local HTTP mock backend')
    # VI: Đặt giá trị ban đầu/cấu hình r['warning'] = 'Live demo differs from ATRDF traffic; score is not validated for production.'.
    r['warning']='Live demo differs from ATRDF traffic; score is not validated for production.'
    if r['action']=='ALLOW':
        r['backend']=mock_backend(path);r['mock_backend_called']=True
    return JSONResponse(r,status_code=403 if r['action']=='BLOCK' else 200)
# VI: Lấy sự kiện gần nhất cùng tổng số theo action trong một lần đọc database.
@app.get('/api/events')
def events(limit:int=Query(100,ge=1,le=500)):
    with closing(connection()) as db:
        rows=db.execute('SELECT * FROM events ORDER BY id DESC LIMIT ?',(limit,)).fetchall()
        totals=db.execute('SELECT action,COUNT(*) AS n FROM events GROUP BY action').fetchall()
    return {'events':[dict(r) for r in rows],'totals':{r['action']:r['n'] for r in totals}}
