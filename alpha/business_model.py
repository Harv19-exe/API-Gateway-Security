"""Profile Hybrid cho miền nghiệp vụ lab; trọng số học thật và cấu trúc JSON học từ normal reference."""
import json
import re
from urllib.parse import urlsplit,urlunsplit
from alpha.portable_model import PortableHybrid


def typed(value):
    """Bất biến theo ID/số lượng dương; giữ kiểu, dấu và chuỗi để không che payload bất thường."""
    if type(value) is int:return '<positive-int>' if value>0 else '<zero-int>' if value==0 else '<negative-int>'
    if type(value) is float:return '<float>'
    if isinstance(value,dict):return {k:typed(v) for k,v in sorted(value.items())}
    if isinstance(value,list):return [typed(v) for v in value]
    return value


def shape(value):
    """Chữ ký kiểu JSON, không dùng nhãn hay tên kịch bản để quyết định."""
    if isinstance(value,dict):return {k:shape(v) for k,v in sorted(value.items())}
    if isinstance(value,list):return ['list',*[shape(v) for v in value]]
    if type(value) is int:return 'positive-int' if value>0 else 'zero-int' if value==0 else 'negative-int'
    return type(value).__name__


def canonical(row):
    """Loại transport header và chuẩn hóa JSON/ID cho ML; request gốc vẫn forward nguyên byte."""
    if '_business_shape' in row:return row
    result=dict(row);url=urlsplit(row['url'])
    path='/'.join('<id>' if s.isdecimal() else s for s in url.path.split('/'))
    result['url']=urlunsplit(('', '',path,url.query,''))
    result['headers']={}
    body=row.get('body','')
    if body:
        try:
            obj=json.loads(body)
            result['body']=json.dumps(typed(obj),sort_keys=True,separators=(',',':'),ensure_ascii=True)
            result['_business_shape']=json.dumps(shape(obj),sort_keys=True,separators=(',',':'))
        except (ValueError,TypeError):
            result['_business_shape']='invalid-json'
        headers={k.lower():v for k,v in row.get('headers',{}).items()}
        content_type=headers.get('content-type','').split(';')[0].strip().lower()
        if content_type:result['headers']['content-type']=content_type
    else:result['_business_shape']='empty'
    return result


def route_key(row):
    """Khóa route/method lấy từ dữ liệu, không có danh sách endpoint ALLOW trong source."""
    c=canonical(row)
    return c['method'].upper()+' '+urlsplit(c['url']).path


class BusinessHybrid(PortableHybrid):
    """Cùng FT/AE/rank-max, thêm chữ ký JSON normal-only cho miền CRUD đã học."""
    def raw(self,rows):
        """Áp dụng đúng một canonicalizer giống lúc train và online."""
        return super().raw([canonical(row) for row in rows])

    def structure(self,row):
        """Route/query/type JSON chưa thấy là novelty; các giá trị vẫn phải đi qua ML và backend validation."""
        row=canonical(row)
        route=route_key(row)
        allowed=self.meta['body_shapes'].get(route,[])
        return max(super().structure(row),float(row['_business_shape'] not in allowed))

    def explain(self,row):
        """Trả raw và rank thật, không biến risk thành xác suất hay suy ra từ action."""
        return super().explain(canonical(row))
