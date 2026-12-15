"""Corpus lab có nhãn từ hợp đồng backend; session/giá trị tách biệt, không phải dữ liệu production."""
import hashlib
import json


def corpus():
    """Định trước reference/rank/cal/test; nhãn chỉ phục vụ đánh giá, không đưa vào model."""
    groups={}
    for split,start,end in [('reference',1,41),('rank',41,61),('cal',61,81),('test',81,101)]:
        rows=[]
        for q in range(start,end):
            for product in [1,2,3]:
                session=f'{split}-{q}-{product}'
                order_id=q*100+product
                cases=[('GET','/products',''),('GET','/orders',''),
                    ('POST','/orders',json.dumps(dict(product_id=product,quantity=q))),
                    ('PATCH',f'/orders/{order_id}',json.dumps(dict(quantity=q))),
                    ('DELETE',f'/orders/{order_id}','')]
                for method,url,body in cases:
                    headers={'x-lab-trace':session}
                    if body:headers['content-type']='application/json; charset=utf-8'
                    rows.append(dict(method=method,url=url,body=body,headers=headers,
                        label=0,session=session,source='Generated from local backend CRUD contract; IDs may refer to absent resources',kind='normal'))
        groups[split]=rows
    # VI: Attack test được định trước; khác payload dev và không tham gia fit/cal/ngưỡng.
    groups['attack_test']=[]
    payloads=["1 OR 7=7--","<script>localProbe()</script>","../../private-lab","' UNION SELECT 47--"]
    for i,text in enumerate(payloads):
        for variant in range(15):
            for method,url,body in [('POST','/orders',json.dumps(dict(product_id=1,quantity=text+str(variant)))),
                 ('PATCH',f'/orders/{30000+variant}',json.dumps(dict(quantity=1,extra=text))),
                 ('GET','/products?q='+__import__('urllib.parse',fromlist=['quote']).quote(text+str(variant)),''),
                 ('GET','/unseen-'+str(i)+'-'+str(variant),'')]:
                groups['attack_test'].append(dict(method=method,url=url,body=body,
                    headers={'content-type':'application/json'} if body else {},label=1,
                    session=f'attack-test-{i}-{variant}',source='Local synthetic novelty/security mutations; no external target',kind='synthetic_anomaly'))
    return groups


def fingerprint(row):
    """Hash wire request đầy đủ; kiểm overlap semantic/canonical riêng, không che trùng route GET."""
    value={k:row[k] for k in ['method','url','body','headers']}
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
