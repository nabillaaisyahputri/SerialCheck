
"""
database.py
SerialCheck product, serial number, inventory, and transaction database.

Inventory tracking methods:
- quantity: inventory is tracked by item quantity.
- serial: inventory is tracked by each unit's serial number.

Migrations preserve existing data.
"""

import os
import re
import sqlite3
import time

DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "serial.db"
)

SAMPLE_DATA = [
    ("123456789012", "valid"),
    ("987654321098", "valid"),
    ("202611290001", "valid"),
    ("202611290002", "used"),
    ("555500001111", "valid"),
    ("111122223333", "used"),
    ("314159265358", "valid"),
    ("271828182845", "valid"),
]

DEMO_PRODUCT = {
    "product_code": "DEMO-001",
    "name": "Demo Electronic Device",
    "brand": "Demo Brand",
    "category": "Electronic Device",
    "description": (
        "Demo product for testing the "
        "SerialCheck serial number verification system."
    ),
}


# ==================================================
# 1. KONEKSI DATABASE
# ==================================================

def _connect(db_path=DB_PATH):
    os.makedirs(
        os.path.dirname(os.path.abspath(db_path)),
        exist_ok=True
    )

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def _columns(conn, table_name):
    return {
        row["name"]
        for row in conn.execute(
            f"PRAGMA table_info({table_name})"
        ).fetchall()
    }


def _require_product(conn, product_id):
    product = conn.execute("""
        SELECT *
        FROM products
        WHERE id = ?
    """, (product_id,)).fetchone()

    if product is None:
        raise ValueError("Product not found.")

    return product


def _validate_quantity(quantity):
    try:
        quantity = int(quantity)
    except (TypeError, ValueError):
        raise ValueError("Item quantity must be an integer.")

    if quantity <= 0:
        raise ValueError("Item quantity must be greater than 0.")

    return quantity


def _validate_serial(serial):
    serial = str(serial).strip()

    if not re.fullmatch(r"\d{12}", serial):
        raise ValueError(
            f"Serial number {serial!r} must contain exactly 12 digits."
        )

    return serial


# ==================================================
# 2. INISIALISASI DAN MIGRASI DATABASE
# ==================================================

def init_db(db_path=DB_PATH, reset=False):
    """
    Membuat tabel dan melakukan migrasi tanpa menghapus
    data lama.
    """

    if reset:
        raise ValueError(
            "Reset dinonaktifkan untuk melindungi data lama."
        )

    with _connect(db_path) as conn:

        # TABEL PRODUK
        conn.execute("""
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_code TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                brand TEXT,
                category TEXT,
                description TEXT,
                image_path TEXT,
                is_demo INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # TABEL NOMOR SERI
        conn.execute("""
            CREATE TABLE IF NOT EXISTS serial_numbers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                serial TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL DEFAULT 'valid'
            )
        """)

        # MIGRASI KOLOM PRODUK
        product_columns = _columns(conn, "products")

        if "image_path" not in product_columns:
            conn.execute("""
                ALTER TABLE products
                ADD COLUMN image_path TEXT
            """)

        if "tracking_mode" not in product_columns:
            conn.execute("""
                ALTER TABLE products
                ADD COLUMN tracking_mode TEXT NOT NULL DEFAULT 'serial'
            """)

        if "min_stock" not in product_columns:
            conn.execute("""
                ALTER TABLE products
                ADD COLUMN min_stock INTEGER NOT NULL DEFAULT 0
            """)

        if "stock_quantity" not in product_columns:
            conn.execute("""
                ALTER TABLE products
                ADD COLUMN stock_quantity INTEGER NOT NULL DEFAULT 0
            """)

        # MIGRASI KOLOM NOMOR SERI
        serial_columns = _columns(conn, "serial_numbers")

        if "product_id" not in serial_columns:
            conn.execute("""
                ALTER TABLE serial_numbers
                ADD COLUMN product_id INTEGER
                REFERENCES products(id)
            """)

        if "inventory_status" not in serial_columns:
            conn.execute("""
                ALTER TABLE serial_numbers
                ADD COLUMN inventory_status TEXT NOT NULL DEFAULT 'in_stock'
            """)

        # TABEL TRANSAKSI INVENTARIS
        conn.execute("""
            CREATE TABLE IF NOT EXISTS inventory_transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_code TEXT NOT NULL UNIQUE,
                transaction_type TEXT NOT NULL
                    CHECK(transaction_type IN ('IN', 'OUT')),
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # DETAIL PRODUK DALAM TRANSAKSI
        conn.execute("""
            CREATE TABLE IF NOT EXISTS inventory_transaction_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                quantity INTEGER NOT NULL CHECK(quantity > 0),

                FOREIGN KEY(transaction_id)
                    REFERENCES inventory_transactions(id),

                FOREIGN KEY(product_id)
                    REFERENCES products(id)
            )
        """)

        # DETAIL NOMOR SERI DALAM TRANSAKSI
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transaction_serials (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_item_id INTEGER NOT NULL,
                serial_id INTEGER NOT NULL,

                FOREIGN KEY(transaction_item_id)
                    REFERENCES inventory_transaction_items(id),

                FOREIGN KEY(serial_id)
                    REFERENCES serial_numbers(id),

                UNIQUE(transaction_item_id, serial_id)
            )
        """)

        # INDEX UNTUK MEMPERCEPAT PENCARIAN
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_serial_product
            ON serial_numbers(product_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_serial_inventory
            ON serial_numbers(inventory_status)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_transaction_date
            ON inventory_transactions(created_at)
        """)

        # PRODUK DEMO
        conn.execute("""
            INSERT OR IGNORE INTO products (
                product_code,
                name,
                brand,
                category,
                description,
                is_demo
            )
            VALUES (?, ?, ?, ?, ?, 1)
        """, (
            DEMO_PRODUCT["product_code"],
            DEMO_PRODUCT["name"],
            DEMO_PRODUCT["brand"],
            DEMO_PRODUCT["category"],
            DEMO_PRODUCT["description"],
        ))

        demo_product = conn.execute("""
            SELECT id
            FROM products
            WHERE product_code = ?
        """, (DEMO_PRODUCT["product_code"],)).fetchone()

        demo_product_id = demo_product["id"]

        # DATA NOMOR SERI CONTOH
        conn.executemany("""
            INSERT OR IGNORE INTO serial_numbers (
                serial,
                status
            )
            VALUES (?, ?)
        """, SAMPLE_DATA)

        # HUBUNGKAN DATA NOMOR SERI LAMA
        conn.execute("""
            UPDATE serial_numbers
            SET product_id = ?
            WHERE product_id IS NULL
        """, (demo_product_id,))

        conn.commit()

    return db_path


# ==================================================
# 3. MANAJEMEN PRODUK
# ==================================================

def add_product(
    product_code,
    name,
    brand="",
    category="",
    description="",
    is_demo=False,
    db_path=DB_PATH,
    tracking_mode="quantity",
    min_stock=0,
    initial_stock=0,
    image_path=None
):
    """
    Add a new product.

    tracking_mode:
    - quantity: inventory tracked by quantity.
    - serial: inventory tracked by serial number.
    """

    product_code = str(product_code).strip()
    name = str(name).strip()

    if not product_code or not name:
        raise ValueError("Product code and product name are required.")

    if tracking_mode not in ("quantity", "serial"):
        raise ValueError("Tracking method must be quantity or serial.")

    min_stock = int(min_stock)
    initial_stock = _validate_quantity(initial_stock) if int(initial_stock) > 0 else 0

    if min_stock < 0:
        raise ValueError("Minimum stock cannot be negative.")

    if tracking_mode == "serial" and initial_stock > 0:
        raise ValueError(
            "Serial-tracked products must be added through a "
            "stock-in transaction with serial numbers."
        )

    init_db(db_path)

    with _connect(db_path) as conn:
        cursor = conn.execute("""
            INSERT INTO products (
                product_code,
                name,
                brand,
                category,
                description,
                image_path,
                is_demo,
                tracking_mode,
                min_stock,
                stock_quantity
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            product_code,
            name,
            brand.strip(),
            category.strip(),
            description.strip(),
            image_path,
            1 if is_demo else 0,
            tracking_mode,
            min_stock,
            initial_stock,
        ))

        return cursor.lastrowid


def get_products(db_path=DB_PATH):
    """Mengambil seluruh daftar produk."""

    init_db(db_path)

    with _connect(db_path) as conn:
        rows = conn.execute("""
            SELECT *
            FROM products
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_inventory(db_path=DB_PATH):
    """
    Mengambil daftar produk beserta stok aktual.

    quantity: menggunakan stock_quantity.
    serial: menghitung nomor seri yang masih in_stock.
    """

    init_db(db_path)

    with _connect(db_path) as conn:
        products = conn.execute("""
            SELECT *
            FROM products
            ORDER BY name ASC
        """).fetchall()

        inventory = []

        for product in products:
            item = dict(product)

            if item["tracking_mode"] == "serial":
                stock = conn.execute("""
                    SELECT COUNT(*)
                    FROM serial_numbers
                    WHERE product_id = ?
                    AND inventory_status = 'in_stock'
                """, (item["id"],)).fetchone()[0]
            else:
                stock = item["stock_quantity"]

            item["stock_available"] = stock
            item["low_stock"] = stock <= item["min_stock"]

            inventory.append(item)

    return inventory


def get_product_serials(product_id, db_path=DB_PATH):
    """Mengambil seluruh nomor seri milik satu produk."""

    init_db(db_path)

    with _connect(db_path) as conn:
        rows = conn.execute("""
            SELECT
                serial,
                status,
                inventory_status
            FROM serial_numbers
            WHERE product_id = ?
            ORDER BY serial ASC
        """, (product_id,)).fetchall()

    return [dict(row) for row in rows]


# ==================================================
# 4. NOMOR SERI DAN VERIFIKASI
# ==================================================

def add_serial(
    serial,
    status="valid",
    db_path=DB_PATH,
    product_id=None
):
    """Menambahkan atau memperbarui nomor seri."""

    serial = _validate_serial(serial)

    if status not in ("valid", "used"):
        raise ValueError("Status must be valid or used.")

    init_db(db_path)

    with _connect(db_path) as conn:
        if product_id is not None:
            _require_product(conn, product_id)

        conn.execute("""
            INSERT INTO serial_numbers (
                serial,
                status,
                product_id
            )
            VALUES (?, ?, ?)

            ON CONFLICT(serial) DO UPDATE SET
                status = excluded.status,
                product_id = COALESCE(
                    excluded.product_id,
                    serial_numbers.product_id
                )
        """, (serial, status, product_id))


def verify(serial_str, db_path=DB_PATH):
    """Memeriksa nomor seri dan informasi produk."""

    serial = str(serial_str).strip()

    if not re.fullmatch(r"\d{12}", serial):
        return {
            "serial": serial,
            "found": False,
            "status": None,
            "message": "Invalid format (must contain 12 digits).",
            "product": None,
            "inventory_status": None,
        }

    init_db(db_path)

    with _connect(db_path) as conn:
        row = conn.execute("""
            SELECT
                sn.serial,
                sn.status,
                sn.inventory_status,
                p.id AS product_id,
                p.product_code,
                p.name AS product_name,
                p.brand,
                p.category,
                p.description,
                p.is_demo,
                p.tracking_mode
            FROM serial_numbers sn
            LEFT JOIN products p
                ON sn.product_id = p.id
            WHERE sn.serial = ?
        """, (serial,)).fetchone()

    if row is None:
        return {
            "serial": serial,
            "found": False,
            "status": None,
            "message": (
                "Serial number was not found "
                "(product is not verified)"
            ),
            "product": None,
            "inventory_status": None,
        }

    product = None

    if row["product_id"] is not None:
        product = {
            "id": row["product_id"],
            "product_code": row["product_code"],
            "name": row["product_name"],
            "brand": row["brand"],
            "category": row["category"],
            "description": row["description"],
            "is_demo": bool(row["is_demo"]),
            "tracking_mode": row["tracking_mode"],
        }

    if row["status"] == "valid":
        message = "Valid serial number (registered product)"
    elif row["status"] == "used":
        message = "Serial number has already been used"
    else:
        message = f"Serial number status: {row['status']}"

    return {
        "serial": serial,
        "found": True,
        "status": row["status"],
        "message": message,
        "product": product,
        "inventory_status": row["inventory_status"],
    }


# ==================================================
# 5. PEMBUATAN TRANSAKSI
# ==================================================

def _create_transaction(
    conn,
    transaction_type,
    product_id,
    quantity,
    notes=""
):
    transaction_code = (
        f"SC-{transaction_type}-{time.time_ns()}"
    )

    cursor = conn.execute("""
        INSERT INTO inventory_transactions (
            transaction_code,
            transaction_type,
            notes
        )
        VALUES (?, ?, ?)
    """, (
        transaction_code,
        transaction_type,
        notes.strip() if notes else ""
    ))

    transaction_id = cursor.lastrowid

    item_cursor = conn.execute("""
        INSERT INTO inventory_transaction_items (
            transaction_id,
            product_id,
            quantity
        )
        VALUES (?, ?, ?)
    """, (
        transaction_id,
        product_id,
        quantity
    ))

    return transaction_id, item_cursor.lastrowid, transaction_code


# ==================================================
# 6. BARANG MASUK - QUANTITY
# ==================================================

def stock_in_quantity(
    product_id,
    quantity,
    notes="",
    db_path=DB_PATH
):
    """Menambahkan stok produk berbasis kuantitas."""

    quantity = _validate_quantity(quantity)
    init_db(db_path)

    with _connect(db_path) as conn:
        product = _require_product(conn, product_id)

        if product["tracking_mode"] != "quantity":
            raise ValueError(
                "This product uses serial number tracking."
            )

        _, _, transaction_code = _create_transaction(
            conn,
            "IN",
            product_id,
            quantity,
            notes
        )

        conn.execute("""
            UPDATE products
            SET stock_quantity = stock_quantity + ?
            WHERE id = ?
        """, (quantity, product_id))

    return transaction_code


# ==================================================
# 7. BARANG KELUAR - QUANTITY
# ==================================================

def stock_out_quantity(
    product_id,
    quantity,
    notes="",
    db_path=DB_PATH
):
    """Mengurangi stok produk berbasis kuantitas."""

    quantity = _validate_quantity(quantity)
    init_db(db_path)

    with _connect(db_path) as conn:
        product = _require_product(conn, product_id)

        if product["tracking_mode"] != "quantity":
            raise ValueError(
                "This product uses serial number tracking."
            )

        if product["stock_quantity"] < quantity:
            raise ValueError("Insufficient stock.")

        _, _, transaction_code = _create_transaction(
            conn,
            "OUT",
            product_id,
            quantity,
            notes
        )

        conn.execute("""
            UPDATE products
            SET stock_quantity = stock_quantity - ?
            WHERE id = ?
        """, (quantity, product_id))

    return transaction_code


# ==================================================
# 8. BARANG MASUK - SERIAL
# ==================================================

def stock_in_serials(
    product_id,
    serials,
    notes="",
    db_path=DB_PATH
):
    """
    Record incoming inventory using serial numbers.

    Serial numbers already in stock cannot be added again.
    """

    serials = [_validate_serial(s) for s in serials]

    if not serials:
        raise ValueError("Enter at least one serial number.")

    if len(serials) != len(set(serials)):
        raise ValueError("Duplicate serial numbers were found in the input.")

    init_db(db_path)

    with _connect(db_path) as conn:
        product = _require_product(conn, product_id)

        if product["tracking_mode"] != "serial":
            raise ValueError(
                "This product uses quantity-based inventory tracking."
            )

        _, item_id, transaction_code = _create_transaction(
            conn,
            "IN",
            product_id,
            len(serials),
            notes
        )

        for serial in serials:
            existing = conn.execute("""
                SELECT id, product_id, inventory_status
                FROM serial_numbers
                WHERE serial = ?
            """, (serial,)).fetchone()

            if existing is None:
                cursor = conn.execute("""
                    INSERT INTO serial_numbers (
                        serial,
                        status,
                        product_id,
                        inventory_status
                    )
                    VALUES (?, 'valid', ?, 'in_stock')
                """, (serial, product_id))

                serial_id = cursor.lastrowid

            else:
                if existing["product_id"] != product_id:
                    raise ValueError(
                        f"Serial number {serial} is already registered "
                        "to another product."
                    )

                if existing["inventory_status"] == "in_stock":
                    raise ValueError(
                        f"Serial number {serial} is already in stock."
                    )

                serial_id = existing["id"]

                conn.execute("""
                    UPDATE serial_numbers
                    SET inventory_status = 'in_stock'
                    WHERE id = ?
                """, (serial_id,))

            conn.execute("""
                INSERT INTO transaction_serials (
                    transaction_item_id,
                    serial_id
                )
                VALUES (?, ?)
            """, (item_id, serial_id))

    return transaction_code


# ==================================================
# 9. BARANG KELUAR - SERIAL
# ==================================================

def stock_out_serials(
    product_id,
    serials,
    notes="",
    db_path=DB_PATH
):
    """Mengeluarkan unit berdasarkan nomor seri."""

    serials = [_validate_serial(s) for s in serials]

    if not serials:
        raise ValueError("Enter at least one serial number.")

    if len(serials) != len(set(serials)):
        raise ValueError("Duplicate serial numbers were found in the input.")

    init_db(db_path)

    with _connect(db_path) as conn:
        product = _require_product(conn, product_id)

        if product["tracking_mode"] != "serial":
            raise ValueError(
                "This product uses quantity-based inventory tracking."
            )

        serial_rows = []

        for serial in serials:
            row = conn.execute("""
                SELECT id, product_id, inventory_status
                FROM serial_numbers
                WHERE serial = ?
            """, (serial,)).fetchone()

            if row is None:
                raise ValueError(
                    f"Serial number {serial} was not found."
                )

            if row["product_id"] != product_id:
                raise ValueError(
                    f"Serial number {serial} does not belong to this product."
                )

            if row["inventory_status"] != "in_stock":
                raise ValueError(
                    f"Serial number {serial} is not available in stock."
                )

            serial_rows.append(row)

        _, item_id, transaction_code = _create_transaction(
            conn,
            "OUT",
            product_id,
            len(serials),
            notes
        )

        for row in serial_rows:
            conn.execute("""
                UPDATE serial_numbers
                SET inventory_status = 'out'
                WHERE id = ?
            """, (row["id"],))

            conn.execute("""
                INSERT INTO transaction_serials (
                    transaction_item_id,
                    serial_id
                )
                VALUES (?, ?)
            """, (item_id, row["id"]))

    return transaction_code


# ==================================================
# 10. RIWAYAT TRANSAKSI
# ==================================================

def get_transactions(limit=100, db_path=DB_PATH):
    """Mengambil riwayat transaksi inventaris."""

    init_db(db_path)

    limit = max(1, min(int(limit), 1000))

    with _connect(db_path) as conn:
        rows = conn.execute("""
            SELECT
                t.id,
                t.transaction_code,
                t.transaction_type,
                t.notes,
                t.created_at,
                p.product_code,
                p.name AS product_name,
                p.tracking_mode,
                i.quantity
            FROM inventory_transactions t
            JOIN inventory_transaction_items i
                ON t.id = i.transaction_id
            JOIN products p
                ON i.product_id = p.id
            ORDER BY t.id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


# ==================================================
# 11. RINGKASAN INVENTARIS
# ==================================================

def get_inventory_summary(db_path=DB_PATH):
    """Mengambil ringkasan jumlah produk dan stok."""

    inventory = get_inventory(db_path)

    total_products = len(inventory)
    total_stock = sum(item["stock_available"] for item in inventory)
    low_stock_count = sum(
        1 for item in inventory if item["low_stock"]
    )

    return {
        "total_products": total_products,
        "total_stock": total_stock,
        "low_stock_count": low_stock_count,
    }


# ==================================================
# 12. PROGRAM UTAMA
# ==================================================

if __name__ == "__main__":

    init_db()

    print("SerialCheck database updated successfully.")
    print("Data lama tetap dipertahankan.")

    print("\n===== DAFTAR PRODUK =====")

    for product in get_inventory():
        print(
            product["product_code"],
            "|",
            product["name"],
            "| Mode:", product["tracking_mode"],
            "| Stok:", product["stock_available"]
        )

    print("\n===== RINGKASAN INVENTARIS =====")
    print(get_inventory_summary())

    print("\n===== TES VERIFIKASI =====")

    for serial in [
        "123456789012",
        "202611290002",
        "000000000000",
    ]:
        print(verify(serial))

