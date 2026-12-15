# VI: Bộ kiểm thử tự động của mrg_prototype; dùng fixture/assert để xác nhận hành vi và không thay thế benchmark thực tế.
# VI: Nạp pytest để sử dụng các kiểu/hàm cần thiết.
import pytest
# VI: Thực hiện pytest.importorskip để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
pytest.importorskip('torch')
# VI: Nạp torch để sử dụng các kiểu/hàm cần thiết.
import torch
from research.mrg_prototype import ReducedTree,MRGPrototype,fixture

# VI: Ca kiểm thử: schema tổng quát hóa. Đối chiếu bằng các assert bên dưới.
def test_schema_generalization():
    # VI: Gọi fixture và lưu kết quả vào (train, cases). Học hoặc biến đổi dữ liệu bằng ReducedTree().fit; lưu kết quả vào tree.
    train,cases=fixture();tree=ReducedTree().fit(train)
    # VI: Xác minh điều kiện tree.check(cases[0][1]) == (True, 'schema_match'); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert tree.check(cases[0][1])==(True,'schema_match')
    # VI: Xác minh điều kiện tree.schema()[0]['path'] == '/orders/{integer}'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert tree.schema()[0]['path']=='/orders/{integer}'
    # VI: Duyệt cases[1:5] theo từng (name, request); thực hiện khối bên dưới cho mỗi phần tử.
    for name,request in cases[1:5]: assert not tree.check(request)[0],name

# VI: Ca kiểm thử: Autoencoder smoke. Đối chiếu bằng các assert bên dưới.
def test_autoencoder_smoke():
    # VI: Thực hiện torch.set_num_threads để cập nhật trạng thái hoặc hoàn tất thao tác hiện tại.
    torch.set_num_threads(1)
    # VI: Gọi fixture và lưu kết quả vào (train, cases). Gọi MRGPrototype và lưu kết quả vào m. Học hoặc biến đổi dữ liệu bằng m.fit; lưu kết quả vào loss.
    train,cases=fixture();m=MRGPrototype();loss=m.fit(train)
    # VI: Xác minh điều kiện len(loss) == 20 and m.threshold >= 0 and (loss[-1] < loss[0]); nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert len(loss)==20 and m.threshold>=0 and loss[-1]<loss[0]
    # VI: Xác minh điều kiện m.detect(cases[1][1])['stage'] == 'structure'; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    assert m.detect(cases[1][1])['stage']=='structure'
    # VI: Gọi m.detect và lưu kết quả vào r. Xác minh điều kiện r['stage'] == 'autoencoder' and r['mse'] >= 0; nếu sai, dừng kiểm thử hoặc thí nghiệm.
    r=m.detect(cases[-1][1]);assert r['stage']=='autoencoder' and r['mse']>=0
