'use strict';
// VI: Trạng thái UI chỉ đến từ API, không sinh counter hay dữ liệu vận hành giả.
const $ = id => document.getElementById(id);
const state = { status: null, live: null, events: [], offset: 0, matched: 0, pageSize: 20 };
const formats = {
  integer: new Intl.NumberFormat('vi-VN'),
  decimal: new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 2 }),
  score: new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 4 }),
  time: new Intl.DateTimeFormat('vi-VN', { timeZone: 'Asia/Ho_Chi_Minh', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }),
  date: new Intl.DateTimeFormat('vi-VN', { timeZone: 'Asia/Ho_Chi_Minh', day: '2-digit', month: '2-digit' })
};
const views = {
  overview: ['Tổng quan bảo mật', 'Theo dõi quyết định Gateway, cảnh báo ML và luồng chuyển tiếp nghiệp vụ.'],
  test: ['Phòng kiểm thử request', 'Quan sát trọn luồng từ HTTP đến model, policy và backend cục bộ.'],
  events: ['Nhật ký bảo mật', 'Đối chiếu thực thi, đề xuất và trạng thái backend từ Security Events.'],
  model: ['Mô hình & giới hạn', 'Cấu hình đang phục vụ và phạm vi diễn giải của kết quả nghiên cứu.'],
  behavior: ['Behavioral Analytics', 'Theo dõi tín hiệu tích lũy CUSUM theo client trong lab.'],
  backend: ['Kiểm chứng nghiệp vụ', 'Danh mục và đơn hàng thực trong SQLite của backend ASGI nội bộ.']
};

function text(id, value) {
  // VI: Mọi dữ liệu động dùng textContent, không phân tích HTML từ response.
  $(id).textContent = value;
}
function node(tag, value, className) {
  // VI: Tạo node an toàn cho bảng và kết quả từ API.
  const el = document.createElement(tag);
  if (value !== undefined) el.textContent = value;
  if (className) el.className = className;
  return el;
}
function number(value, unit = '') {
  // VI: Null thể hiện dữ liệu chưa có, giữ nguyên điểm 0 hợp lệ.
  return value === null || value === undefined ? '—' : formats.decimal.format(value) + unit;
}
function clock(value) {
  // VI: Hiển thị nhất quán UTC+7, kể cả khi máy demo dùng timezone khác.
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '—' : formats.time.format(date);
}
function risk(value) {
  // VI: Giữ bốn chữ số lẻ để risk gần ngưỡng không bị làm tròn thành cùng giá trị.
  return value === null || value === undefined ? '—' : formats.score.format(value);
}
function badge(value) {
  // VI: Dùng cả chữ lẫn màu để phân biệt action, không chỉ dựa màu.
  const type = value === 'BLOCK' ? 'block' : value === 'ERROR' ? 'error' : value === 'ALLOW' ? '' : 'neutral';
  return node('span', value, `badge ${type}`);
}
function dataList(id, entries) {
  // VI: Dựng danh sách thuật ngữ và giá trị, giữ thứ tự đọc cho bàn phím/screen reader.
  $(id).replaceChildren(...entries.map(([name, value]) => {
    const row = node('div'); row.append(node('dt', name), node('dd', String(value))); return row;
  }));
}
async function api(path, options = {}) {
  // VI: Timeout thực bằng AbortController, chặn treo trạng thái loading khi backend không phản hồi.
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(path, { ...options, signal: controller.signal, cache: 'no-store' });
    const data = await response.json();
    if (!response.ok) throw new Error(`HTTP ${response.status}. Không đọc được dữ liệu; kiểm tra server rồi thử lại.`);
    return data;
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('Hết thời gian chờ. Kiểm tra server rồi bấm Làm mới.');
    throw error;
  } finally { clearTimeout(timeout); }
}
function route(focus = false) {
  // VI: Điều hướng theo hash hỗ trợ link trực tiếp, back/forward và giữ dữ liệu form/bộ lọc.
  const key = location.hash.slice(1) in views ? location.hash.slice(1) : 'overview';
  for (const [id] of Object.entries(views)) $(id).hidden = id !== key;
  document.querySelectorAll('nav a').forEach(link => {
    if (link.hash === `#${key}`) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  text('page-title', views[key][0]); text('page-description', views[key][1]);
  text('breadcrumb', document.querySelector(`nav a[href="#${key}"]`).textContent.trim());
  document.title = `${views[key][0]} · API Gateway`;
  if (focus) { $('main').focus({ preventScroll: true }); window.scrollTo(0, 0); }
}
function renderStatus(status) {
  // VI: Giữ riêng model vận hành và checkpoint lịch sử, hiện rõ Monitor/Lab Block.
  const lab = status.mode === 'lab-block';
  text('connection', status.status === 'ready' ? 'Gateway · Model · DB sẵn sàng' : 'Database cần kiểm tra');
  $('connection-dot').className = status.status === 'ready' ? 'dot ready' : 'dot error';
  text('mode-title', lab ? 'Lab Block' : 'Monitor');
  text('mode-explanation', lab ? (status.behavior_policy === 'alert-only' ? 'ML quyết định BLOCK; CUSUM chỉ cảnh báo trong profile nghiệp vụ lab.' : 'Thực thi đề xuất BLOCK của ML/CUSUM trong profile nghiên cứu. Chỉ dùng localhost.') : 'Ghi nhận cảnh báo ML/CUSUM và vẫn chuyển tiếp. Giới hạn đầu vào vẫn được áp dụng.');
  text('notice', lab ? 'Lab Block đang bật · ML chặn theo profile đang chọn; xem chính sách CUSUM ở trang hành vi. Chỉ dùng localhost.' : 'Monitor đang bật · ML/CUSUM đưa ra khuyến nghị; Gateway vẫn ALLOW nếu đầu vào hợp lệ.');
  $('notice').className = lab ? 'notice lab' : 'notice';
  $('mode').value = status.mode;
  dataList('model-data', [['Phiên bản', status.model], ['Miền model', status.model_domain || 'csic'], ['Truy hồi', 'FastText CBOW · cosine exact · k=3'],
    ['Ngưỡng cảnh báo', risk(status.threshold)], ['Risk', 'Rank bất thường [0, 1] · không phải xác suất'],
    ['Artifact / calibration', status.receipt.calibration_equal === true ? 'Checksum và ngưỡng đã xác minh' : 'Chưa có receipt xác minh'],
    ['Backend suy luận', status.inference_backend || '—'], ['Database', status.database?.status || '—'],
    ['Backend', status.backend], ['Forward từ khởi động', number(status.forwarded_since_start)]]);
  const evaluation = status.evaluation;
  dataList('evaluation-data', evaluation ? [['Phạm vi', 'CSIC test đã quan sát · exploratory'],
    ['F1 / Recall', `${number(evaluation.hybrid.test.f1 * 100, '%')} / ${number(evaluation.hybrid.test.recall * 100, '%')}`],
    ['FPR / mục tiêu', `${risk(evaluation.hybrid.test.fpr * 100)}% / ≤1%`],
    ['Precision', number(evaluation.hybrid.test.precision * 100, '%')],
    ['FPR đạt mục tiêu', evaluation.fpr_target_met ? 'Đạt trên test đã quan sát' : 'CHƯA ĐẠT'],
    ['Nguồn', 'Artifact model hiện tại; số nghiên cứu tách khỏi counter vận hành']] : status.lab_evaluation ? [['Phạm vi', 'Lab CRUD synthetic · session holdout; cùng API/kiểu dữ liệu, không phải production'], ['FPR / Recall lab', `${risk(status.lab_evaluation.fpr * 100)}% / ${risk(status.lab_evaluation.recall * 100)}%`], ['Giới hạn', 'CSIC lịch sử tách riêng; không dùng chỉ số lab để tuyên bố đạt mục tiêu CSIC']] : [['Đánh giá', 'Chưa có kết quả cho phiên bản này']]);
  dataList('behavior-data', [['Drift', number(status.behavior_drift)], ['Ngưỡng CUSUM', number(status.behavior_threshold)],
    ['Client trong bộ nhớ', number(status.cusum_clients)], ['Phạm vi', status.behavior_scope], ['Thực thi CUSUM', status.behavior_policy === 'alert-only' ? 'Chỉ cảnh báo, không tự chặn' : 'Theo policy lab'], ['Trạng thái sau restart', 'Reset; sự kiện vẫn còn trong SQLite']]);
}
function renderBehavior(data) {
  // VI: Điểm CUSUM là trạng thái thật từ server, không suy từ metric synthetic hoặc lịch sử.
  $('behavior-rows').replaceChildren();
  data.clients.forEach(client => {
    const row = node('tr'); const alert = node('td'); alert.append(badge(client.alert ? 'Cảnh báo' : 'Theo dõi'));
    row.append(node('td', client.client_hash.slice(0, 12), 'mono'), node('td', risk(client.score)),
      node('td', risk(client.threshold)), alert, node('td', number(client.age_seconds, ' s')));
    $('behavior-rows').append(row);
  });
  if (!data.clients.length) emptyRow('behavior-rows', 5, 'Chưa có context hoạt động. Gửi request; context hết hạn sau 60 giây không hoạt động.');
}
function renderChart(trend) {
  // VI: Mỗi cột là một phút thực sự có bản ghi; có bảng thay thế và nhãn giá trị trực tiếp.
  $('chart').replaceChildren(); $('trend-table').replaceChildren();
  if (!trend.length) { $('chart').append(node('p', 'Chưa có lưu lượng. Gửi request trong phòng kiểm thử để bắt đầu.', 'empty')); return; }
  const maximum = Math.max(...trend.map(row => row.requests), 1);
  trend.forEach(row => {
    const stamp = `${row.minute_utc}:00Z`; const time = clock(stamp).slice(0, 5);
    const column = node('div', undefined, 'chart-column');
    const bar = node('div', undefined, 'chart-bar'); bar.style.height = `${Math.max(3, row.requests / maximum * 116)}px`;
    column.append(node('span', row.requests, 'chart-value'), bar, node('span', time, 'chart-time'));
    column.setAttribute('aria-label', `${time}: ${row.requests} request, ${row.blocked} BLOCK, ${row.alerts} cảnh báo`);
    $('chart').append(column);
    const tr = node('tr'); [time, row.requests, row.blocked, row.alerts].forEach(v => tr.append(node('td', v))); $('trend-table').append(tr);
  });
}
function emptyRow(target, columns, message) {
  // VI: Trạng thái rỗng có giải thích; không render các dòng mẫu thay dữ liệu thật.
  const tr = node('tr'); const td = node('td', message, 'empty-cell'); td.colSpan = columns; tr.append(td); $(target).append(tr);
}
function renderDistribution(live) {
  // VI: Cùng mẫu số toàn DB với KPI; giữ phần pending/khác để không làm sai tổng.
  const total = live.summary.requests;
  if (!Number.isFinite(total) || total < 0) throw new Error('Invalid distribution count');
  const counts = [live.totals.ALLOW || 0, live.totals.BLOCK || 0, live.totals.ERROR || 0];
  counts.push(Math.max(0, total - counts.reduce((a,b) => a+b, 0)));
  const keys = ['allow','block','error','pending'];
  const colors = ['var(--blue)','var(--red)','var(--amber)','var(--pending)'];
  let edge = 0; const stops = [];
  keys.forEach((key,i) => {
    const share = total ? counts[i] * 100 / total : 0;
    text(`share-${key}`, `${number(counts[i])} · ${number(share, '%')}`);
    $(`bar-${key}`).style.width = `${share}%`;
    stops.push(`${colors[i]} ${edge}% ${edge+share}%`); edge += share;
  });
  text('decision-total', number(total));
  $('decision-ring').style.background = total ? `conic-gradient(${stops.join(',')})` : 'var(--line)';
  $('decision-ring').setAttribute('aria-label', `Toàn DB: ${total} sự kiện; ALLOW ${counts[0]}, BLOCK ${counts[1]}, ERROR ${counts[2]}, đang xử lý hoặc khác ${counts[3]}`);
}
function renderLive(live) {
  // VI: Tổng số là toàn bộ database, độc lập với phân trang và bộ lọc sự kiện.
  text('total', number(live.summary.requests));
  text('allow', number(live.totals.ALLOW || 0)); text('block', number(live.totals.BLOCK || 0)); text('errors', number(live.totals.ERROR || 0));
  text('recommended', number(live.summary.block_recommendations)); text('ml-count', number(live.summary.ml_alerts)); text('behavior-count', number(live.summary.behavior_alerts));
  text('latency-average', number(live.summary.latency_avg_ms, ' ms')); text('risk-average', risk(live.summary.risk_avg));
  renderDistribution(live); renderChart(live.trend); $('recent-events').replaceChildren();
  live.events.slice(0, 5).forEach(row => {
    const tr = node('tr'); const id = node('td', `#${row.id}`); id.append(node('small', clock(row.timestamp)));
    const action = node('td'); action.append(badge(row.action)); const recommendation = node('td'); recommendation.append(badge(row.recommendation));
    const signals = node('td'); if(row.ml_alert) signals.append(node('span','ML','badge warning')); if(row.behavior_alert) signals.append(node('span','CUSUM','badge warning')); if(!row.ml_alert && !row.behavior_alert) signals.textContent='—';
    tr.append(id, node('td', row.method, 'mono'), node('td', risk(row.risk), 'mono'), signals, recommendation, action, node('td', row.backend_status ?? 'Không gọi'), node('td', number(row.latency_ms, ' ms'))); $('recent-events').append(tr);
  });
  if (!live.events.length) emptyRow('recent-events', 8, 'Chưa có sự kiện. Mở Kiểm thử request để ghi nhận request đầu tiên.');
}
function eventDetail(row) {
  // VI: Dialog dùng node văn bản; chuỗi hash dài có thể xuống dòng, Escape đóng bằng hành vi native.
  dataList('detail-data', [['ID', row.id], ['Thời gian (UTC+7)', `${formats.date.format(new Date(row.timestamp))} ${clock(row.timestamp)}`],
    ['Method', row.method], ['Mode lúc xử lý', row.mode], ['Thực thi', row.action], ['Đề xuất', row.recommendation],
    ['Lý do', row.reason], ['Model của sự kiện', row.model], ['Điểm chi tiết', row.diagnostics || 'Event cũ chưa lưu chi tiết'], ['Risk / ngưỡng', `${risk(row.risk)} / ${risk(row.threshold)}`],
    ['ML / CUSUM alert', `${Boolean(row.ml_alert)} / ${Boolean(row.behavior_alert)}`], ['CUSUM score', number(row.behavior_score)],
    ['Backend status', row.backend_status ?? 'Không gọi'], ['Latency', number(row.latency_ms, ' ms')],
    ['Client hash', row.client_hash], ['Route hash', row.route_hash], ['Model', row.model]]);
  $('event-dialog').showModal();
}
function renderEvents(result) {
  // VI: Render một trang và giữ tổng matched từ server để điều khiển phân trang đúng.
  state.events = result.events; state.matched = result.matched;
  text('matched', `${number(result.matched)} sự kiện phù hợp`); $('event-rows').replaceChildren();
  result.events.forEach(row => {
    const tr = node('tr'); const id = node('td', `#${row.id}`); id.append(node('small', clock(row.timestamp)));
    const client = node('td', row.client_hash.slice(0, 10), 'mono');
    const action = node('td'); action.append(badge(row.action), node('small', row.mode));
    const recommendation = node('td'); recommendation.append(badge(row.recommendation));
    const riskCell = node('td', risk(row.risk), 'mono'); riskCell.append(node('small', `ngưỡng ${risk(row.threshold)}`));
    const behavior = node('td', number(row.behavior_score)); behavior.append(node('small', row.behavior_alert ? 'Cảnh báo CUSUM' : 'Không cảnh báo'));
    const backend = node('td', row.backend_status ?? 'Không gọi'); backend.append(node('small', number(row.latency_ms, ' ms')));
    const detail = node('td'); const button = node('button', 'Xem', 'secondary'); button.type = 'button'; button.setAttribute('aria-label', `Xem chi tiết sự kiện ${row.id}`); button.addEventListener('click', () => eventDetail(row)); detail.append(button);
    tr.append(id, client, action, recommendation, riskCell, behavior, backend, detail); $('event-rows').append(tr);
  });
  if (!result.events.length) emptyRow('event-rows', 8, 'Không có sự kiện phù hợp. Thử bỏ lọc hoặc gửi request mới.');
  text('page-label', result.matched ? `${state.offset + 1}–${state.offset + result.events.length} / ${number(result.matched)}` : '0 sự kiện');
  $('previous').disabled = state.offset === 0; $('next').disabled = state.offset + state.pageSize >= result.matched;
}
async function loadEvents() {
  // VI: Giá trị bộ lọc được URLSearchParams mã hóa, server kiểm tra schema và dùng SQL tham số.
  const query = new URLSearchParams({ limit: state.pageSize, offset: state.offset });
  if ($('filter-action').value) query.set('action', $('filter-action').value);
  if ($('filter-alert').value) query.set('alert', $('filter-alert').value);
  if ($('filter-client').value) query.set('client', $('filter-client').value);
  renderEvents(await api(`/api/events?${query}`));
}
function renderBackend(data) {
  // VI: Chỉ hiển thị danh mục và đơn hàng do backend trả, không tạo đơn trên frontend.
  text('order-count', number(data.order_count)); $('products').replaceChildren(); $('orders').replaceChildren();
  data.products.forEach(product => {
    const row = node('div', undefined, 'product'); const name = node('span', product.name); name.append(node('small', `Sản phẩm #${product.id}`)); row.append(name, node('strong', `${formats.integer.format(product.price_vnd)} ₫`)); $('products').append(row);
  });
  data.orders.forEach(order => {
    const tr = node('tr'); [order.id, order.name, order.quantity, `${formats.integer.format(order.total_vnd)} ₫`].forEach(v => tr.append(node('td', v))); $('orders').append(tr);
  });
  if (!data.orders.length) emptyRow('orders', 4, 'Chưa có đơn hàng. Dùng mẫu tạo đơn trong phòng kiểm thử.');
}
function showError(error) {
  // VI: Lỗi hiện rõ và cho phép thử lại; dữ liệu cũ được ghi nhận là có thể đã cũ.
  text('global-error', `${error.message || 'Không kết nối được server.'} Dữ liệu đã hiển thị có thể đã cũ. Bấm Làm mới để thử lại.`); $('global-error').hidden = false;
  text('connection', 'Mất kết nối / cần kiểm tra'); $('connection-dot').className = 'dot error';
}
async function refresh() {
  // VI: Tải các nguồn độc lập và chỉ chốt giao diện khi đọc đủ dữ liệu thực.
  $('refresh').disabled = true; text('refresh', 'Đang cập nhật…');
  try {
    const [status, live, backend, behavior] = await Promise.all([api('/api/status'), api('/api/events?limit=5'), api('/api/backend'), api('/api/behavior')]);
    state.status = status; state.live = live; renderStatus(status); renderLive(live); renderBackend(backend); renderBehavior(behavior);
    await loadEvents(); $('global-error').hidden = true;
    $('refresh').title = `Đã cập nhật ${clock(new Date().toISOString())} UTC+7`;
  } catch (error) { showError(error); }
  finally { $('refresh').disabled = false; text('refresh', 'Làm mới dữ liệu ↻'); }
}
function sample() {
  // VI: Mẫu chỉ minh họa cấu trúc; không cam kết ML nhận diện đúng normal/anomalous.
  const samples = {
    products: ['GET', '/products', ''], order: ['POST', '/orders', '{"product_id":1,"quantity":1}'],
    normal: ['GET', '/tienda1/publico/anadir.jsp?id=1&nombre=jamon&precio=39&cantidad=1', ''],
    anomalous: ['GET', '/tienda1/publico/anadir.jsp?id=1%20OR%201%3D1&nombre=%3Cscript%3Elab%3C%2Fscript%3E', ''],
    limit: ['POST', '/orders', 'Body 65.537 byte sẽ được tạo khi gửi. Đây là kiểm tra quy tắc giới hạn, không phải ML.']
  };
  const selected = samples[$('sample').value]; $('method').value = selected[0]; $('path').value = selected[1]; $('body').value = selected[2]; $('body').readOnly = $('sample').value === 'limit';
}
async function sendRequest(event) {
  // VI: Chặn URL ngoài ở UI; server luôn cố định backend nội bộ độc lập với kiểm tra này.
  event.preventDefault(); $('request-error').hidden = true;
  const path = $('path').value;
  if (!path.startsWith('/') || path.startsWith('//') || /[\\\r\n#]/.test(path)) {
    text('request-error', 'Nhập đường dẫn tương đối bắt đầu bằng /, không có host, dấu # hoặc dấu gạch chéo ngược.'); $('request-error').hidden = false; $('path').focus(); return;
  }
  $('send').disabled = true; text('send', 'Đang phân tích & chuyển tiếp…'); text('http-status', 'Đang gửi…');
  const controller = new AbortController(); const timer = setTimeout(() => controller.abort(), 15000);
  try {
    const method = $('method').value; const body = $('sample').value === 'limit' ? 'x'.repeat(65537) : $('body').value;
    if (method === 'DELETE' && !window.confirm('Xóa đơn hàng tại ' + path + '? Thao tác này không thể hoàn tác.')) { text('http-status', 'Đã hủy'); return; }
    const response = await fetch(`/gateway${path}`, { method, headers: { 'Content-Type': 'application/json', 'X-Demo-Client': $('client').value }, body: ['GET', 'HEAD'].includes(method) ? undefined : body, signal: controller.signal });
    const result = await response.json();
    if (!result.action) throw new Error(`HTTP ${response.status}. Request không được Gateway xử lý; kiểm tra đường dẫn và chế độ.`);
    $('result-empty').hidden = true; $('result').hidden = false; text('http-status', `HTTP ${response.status}`);
    const action = $('result-action'); action.textContent = result.action; action.className = badge(result.action).className;
    text('result-explanation', result.decision_source === 'validation_rule' ? 'Từ chối bằng quy tắc đầu vào trước ML. Backend không được gọi.' : result.action === 'BLOCK' ? 'Policy Lab Block thực thi chặn; backend không được gọi.' : result.action === 'ERROR' ? 'Xử lý thất bại. Kiểm tra model, backend hoặc audit; không coi là giao dịch nghiệp vụ thành công.' : result.recommendation === 'BLOCK' ? 'Monitor vẫn ALLOW dù ML/CUSUM khuyến nghị BLOCK. Kiểm tra status backend để biết nghiệp vụ có thành công.' : 'Gateway ALLOW. Kiểm tra status backend để xác minh kết quả nghiệp vụ.');
    dataList('result-data', [['Sự kiện / mode', `${result.event_id ?? 'Không lưu được'} / ${result.mode ?? '—'}`],
      ['Đề xuất', result.recommendation ?? '—'], ['Raw FT / AE / structure', result.diagnostics ? JSON.stringify(result.diagnostics.raw) : 'Không có'], ['Rank từng nhánh', result.diagnostics ? JSON.stringify(result.diagnostics.normalized) : 'Không có'], ['Lý do', result.reason], ['ML risk / ngưỡng', `${risk(result.risk)} / ${risk(result.threshold)}`],
      ['ML alert', result.ml_alert === undefined ? 'Chưa chạy ML' : result.ml_alert ? 'Có' : 'Không'], ['CUSUM score / alert', `${number(result.behavior_score)} / ${result.behavior_alert ? 'Có' : 'Không'}`],
      ['Backend HTTP', result.backend_status ?? 'Không gọi / chưa có kết quả'], ['Latency Gateway', number(result.latency_ms, ' ms')]]);
    text('backend-data', result.backend_data === undefined ? 'Không có dữ liệu nghiệp vụ thành công trả về.' : JSON.stringify(result.backend_data, null, 2));
    await refresh();
  } catch (error) {
    text('request-error', error.name === 'AbortError' ? 'Hết thời gian chờ. Request có thể đã đến backend; xem Security Events trước khi gửi lại thao tác tạo đơn.' : 'Không hoàn tất request. Kiểm tra kết nối và Security Events trước khi thử lại.'); $('request-error').hidden = false; text('http-status', 'Không có kết quả');
  } finally { clearTimeout(timer); $('send').disabled = false; text('send', 'Gửi qua Gateway →'); }
}
async function applyMode() {
  // VI: Thay đổi policy có phản hồi rõ; chỉ cập nhật UI sau khi server xác nhận.
  $('apply-mode').disabled = true; text('mode-feedback', 'Đang áp dụng…');
  try { const data = await api('/api/mode', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode: $('mode').value }) }); text('mode-feedback', `Đã áp dụng ${data.mode}. Chỉ trong localhost lab.`); await refresh(); }
  catch (error) { text('mode-feedback', error.message); }
  finally { $('apply-mode').disabled = false; }
}
// VI: Gắn thao tác bàn phím/native form một lần; không polling nền hay tự gửi request thử.
window.addEventListener('hashchange', () => route(true));
$('refresh').addEventListener('click', refresh); $('sample').addEventListener('change', sample);
$('request-form').addEventListener('submit', sendRequest); $('apply-mode').addEventListener('click', applyMode);
$('filter-form').addEventListener('submit', event => { event.preventDefault(); state.offset = 0; loadEvents().catch(showError); });
$('reset-filter').addEventListener('click', () => { $('filter-form').reset(); state.offset = 0; loadEvents().catch(showError); });
$('previous').addEventListener('click', () => { state.offset = Math.max(0, state.offset - state.pageSize); loadEvents().catch(showError); });
$('next').addEventListener('click', () => { state.offset += state.pageSize; loadEvents().catch(showError); });
$('close-detail').addEventListener('click', () => $('event-dialog').close());
route(); refresh();
