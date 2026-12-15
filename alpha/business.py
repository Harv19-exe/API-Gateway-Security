"""Nghiệp vụ đơn hàng lab cục bộ, SQLite bền vững và không thu thập PII."""
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Lock


class BusinessStore:
    """Lưu danh mục cố định và đơn hàng riêng biệt với nhật ký bảo mật."""

    def __init__(self, path):
        """Tạo schema, bật WAL và thêm danh mục mẫu nếu chưa có."""
        self.path = Path(path)
        self._write_lock = Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as conn, conn:
            conn.execute('PRAGMA journal_mode=WAL')
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS products (
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL,
                    price_vnd INTEGER NOT NULL CHECK(price_vnd >= 0));
                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id INTEGER NOT NULL REFERENCES products(id),
                    quantity INTEGER NOT NULL CHECK(quantity BETWEEN 1 AND 100),
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
            ''')
            conn.executemany('INSERT OR IGNORE INTO products VALUES (?,?,?)',
                             [(1, 'Bàn phím lab', 450000), (2, 'Chuột lab', 180000),
                              (3, 'Cáp USB lab', 90000)])

    def connect(self):
        """Mỗi thao tác dùng kết nối riêng, bật khóa ngoại, WAL synchronous=NORMAL và timeout."""
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys=ON')
        conn.execute('PRAGMA synchronous=NORMAL')
        return conn

    def snapshot(self):
        """Đọc nhất quán danh mục, đơn hàng và số bản ghi, không thay đổi dữ liệu."""
        with closing(self.connect()) as conn:
            conn.execute('BEGIN')
            products = [dict(x) for x in conn.execute('SELECT * FROM products ORDER BY id')]
            orders = [dict(x) for x in conn.execute('''SELECT o.*, p.name,
                       p.price_vnd * o.quantity AS total_vnd FROM orders o
                       JOIN products p ON p.id=o.product_id ORDER BY o.id DESC LIMIT 100''')]
            count = conn.execute('SELECT count(*) FROM orders').fetchone()[0]
        return dict(backend='local ASGI business', products=products, orders=orders,
                    order_count=count, scope='Dữ liệu lab; không có thông tin cá nhân')

    def create(self, product_id, quantity):
        """Tạo đơn hợp lệ trong transaction; chỉ nhận ID danh mục và số lượng."""
        if type(product_id) is not int or type(quantity) is not int or not 1 <= quantity <= 100:
            raise ValueError('invalid_order')
        with closing(self.connect()) as conn:
            with self._write_lock, conn:
                if not conn.execute('SELECT 1 FROM products WHERE id=?', (product_id,)).fetchone():
                    raise ValueError('unknown_product')
                cursor = conn.execute('INSERT INTO orders(product_id,quantity) VALUES (?,?)',
                                      (product_id, quantity))
                return dict(conn.execute('SELECT * FROM orders WHERE id=?',
                                         (cursor.lastrowid,)).fetchone())

    def update(self, order_id, quantity):
        """Cập nhật số lượng bằng câu lệnh tham số hóa và báo đơn không tồn tại."""
        if type(quantity) is not int or not 1 <= quantity <= 100:
            raise ValueError('invalid_quantity')
        with closing(self.connect()) as conn:
            with self._write_lock, conn:
                changed = conn.execute('UPDATE orders SET quantity=? WHERE id=?',
                                       (quantity, order_id)).rowcount
                if not changed:
                    raise KeyError('order_not_found')
                return dict(conn.execute('SELECT * FROM orders WHERE id=?', (order_id,)).fetchone())

    def delete(self, order_id):
        """Xóa đúng một đơn trong transaction; không có thao tác xóa hàng loạt."""
        with closing(self.connect()) as conn:
            with self._write_lock, conn:
                if not conn.execute('DELETE FROM orders WHERE id=?', (order_id,)).rowcount:
                    raise KeyError('order_not_found')
        return {'deleted': order_id}


def create_business(store):
    """Tạo backend ASGI nội bộ; mọi thao tác ghi chỉ có đường đi qua Gateway."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, ConfigDict, Field, StrictInt
    from starlette.concurrency import run_in_threadpool

    class NewOrder(BaseModel):
        """Schema nghiêm ngặt ngăn thêm dữ liệu cá nhân vào nghiệp vụ lab."""
        model_config = ConfigDict(extra='forbid')
        product_id: StrictInt
        quantity: StrictInt = Field(ge=1, le=100)

    class Quantity(BaseModel):
        """Schema cập nhật chỉ nhận số lượng trong giới hạn."""
        model_config = ConfigDict(extra='forbid')
        quantity: StrictInt = Field(ge=1, le=100)

    backend = FastAPI(title='Nghiệp vụ lab ASGI nội bộ', docs_url=None, redoc_url=None)

    @backend.get('/products')
    async def products():
        """Trả danh mục thực từ SQLite."""
        return (await run_in_threadpool(store.snapshot))['products']

    @backend.get('/orders')
    async def orders():
        """Trả các đơn đã tạo, giới hạn tối đa 100 bản ghi mới nhất."""
        return (await run_in_threadpool(store.snapshot))['orders']

    @backend.post('/orders', status_code=201)
    async def create_order(order: NewOrder):
        """Tạo đơn, trả lỗi nghiệp vụ an toàn nếu ID sản phẩm sai."""
        try:
            return await run_in_threadpool(store.create, order.product_id, order.quantity)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @backend.patch('/orders/{order_id}')
    async def update_order(order_id: int, order: Quantity):
        """Sửa số lượng đơn còn tồn tại."""
        try:
            return await run_in_threadpool(store.update, order_id, order.quantity)
        except KeyError:
            raise HTTPException(404, 'order_not_found') from None

    @backend.delete('/orders/{order_id}')
    async def delete_order(order_id: int):
        """Xóa đơn qua API; không có URL backend bên ngoài."""
        try:
            return await run_in_threadpool(store.delete, order_id)
        except KeyError:
            raise HTTPException(404, 'order_not_found') from None

    return backend
