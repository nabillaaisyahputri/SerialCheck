
import os
import sys
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

# ==================================
# 1. LOKASI FOLDER
# ==================================

FRONTEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = FRONTEND_DIR.parent

STATIC_DIR = FRONTEND_DIR / "static"
UPLOAD_FOLDER = STATIC_DIR / "uploads"
GRAPH_FOLDER = STATIC_DIR / "graphs"

DATABASE = ROOT_DIR / "database" / "serial.db"
WEIGHTS_FILE = ROOT_DIR / "ai" / "weights.bin"

SERIAL_BINARY = ROOT_DIR / "build" / "serial_infer"
OPENMP_BINARY = ROOT_DIR / "build" / "openmp_infer"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
GRAPH_FOLDER.mkdir(parents=True, exist_ok=True)

# ==================================
# 2. IMPORT MODUL PROYEK
# ==================================

sys.path.insert(0, str(ROOT_DIR))

from preprocessing.preprocessing import preprocess_image

from database.database import (
    verify as database_verify,
    add_product,
    get_products,
    get_inventory,
    get_product_serials,
    get_inventory_summary,
    get_transactions,
    stock_in_quantity,
    stock_out_quantity,
    stock_in_serials,
    stock_out_serials,
)

# ==================================
# 3. FLASK
# ==================================

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def get_dashboard_data():
    return {
        "inventory": get_inventory(str(DATABASE)),
        "products": get_products(str(DATABASE)),
        "summary": get_inventory_summary(str(DATABASE)),
        "transactions": get_transactions(100, str(DATABASE)),
    }


def render_inventory(message=None, message_type="success", status_code=200):
    context = get_dashboard_data()
    context["message"] = message
    context["message_type"] = message_type

    return render_template("inventory.html", **context), status_code


# ==================================
# 4. PREPROCESSING
# ==================================

def run_preprocessing(image_path):
    digits = preprocess_image(str(image_path))
    digits = np.asarray(digits, dtype=np.float32)

    if digits.shape != (12, 784):
        raise ValueError(
            f"Ukuran preprocessing salah: {digits.shape}. "
            "Seharusnya (12, 784)."
        )

    return np.ascontiguousarray(digits, dtype="<f4")


# ==================================
# 5. INFERENCE C++
# ==================================

def run_cpp_inference(input_data, engine="serial", threads=4):
    binary_map = {
        "serial": SERIAL_BINARY,
        "openmp": OPENMP_BINARY
    }

    if engine not in binary_map:
        raise ValueError("Unknown inference engine.")

    binary = binary_map[engine]

    if not binary.exists():
        raise FileNotFoundError(f"C++ executable not found: {binary}")

    if not WEIGHTS_FILE.exists():
        raise FileNotFoundError(f"Model weights file not found: {WEIGHTS_FILE}")

    with tempfile.TemporaryDirectory() as temp_dir:
        input_path = Path(temp_dir) / "input.bin"
        input_data.tofile(input_path)

        command = [
            str(binary),
            "--input", str(input_path),
            "--count", str(input_data.shape[0]),
            "--weights", str(WEIGHTS_FILE)
        ]

        env = os.environ.copy()

        if engine == "openmp":
            env["OMP_NUM_THREADS"] = str(threads)

        start = time.perf_counter()

        process = subprocess.run(
            command,
            cwd=str(ROOT_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=120
        )

        wall_time_ms = (time.perf_counter() - start) * 1000

        if process.returncode != 0:
            raise RuntimeError(
                process.stderr or process.stdout or "C++ inference failed."
            )

        try:
            result = json.loads(process.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(
                f"Output C++ bukan JSON yang valid: {process.stdout}"
            )

        result["wall_time_ms"] = round(wall_time_ms, 3)

        return result


# ==================================
# OCR UNTUK UPLOAD DAN KAMERA
# ==================================

def read_serial_from_image(image_path, engine="serial", threads=4):
    """Membaca satu nomor seri 12 digit dari satu gambar."""

    preprocessing_start = time.perf_counter()
    input_data = run_preprocessing(image_path)

    preprocessing_ms = (
        time.perf_counter() - preprocessing_start
    ) * 1000

    inference_result = run_cpp_inference(
        input_data,
        engine,
        threads
    )

    serial_number = str(inference_result.get("digits", ""))

    if len(serial_number) != 12 or not serial_number.isdigit():
        raise ValueError(
            f"Invalid OCR result: {serial_number}"
        )

    return {
        "serial": serial_number,
        "preprocessing_ms": round(preprocessing_ms, 3),
        "inference_ms": round(
            float(inference_result.get("inference_ms", 0)), 3
        ),
        "wall_time_ms": inference_result.get("wall_time_ms", 0)
    }



# ==================================
# 6. VERIFIKASI DATABASE
# ==================================

def verify_serial(serial_number):
    data = database_verify(serial_number, str(DATABASE))

    if not data["found"]:
        status_label = "Not Registered"
    elif data["status"] == "valid":
        status_label = "Valid"
    elif data["status"] == "used":
        status_label = "Recheck"
    else:
        status_label = "Recheck"

    return {
        "status": status_label,
        "message": data["message"],
        "raw_status": data["status"],
        "found": data["found"],
        "product": data.get("product"),
        "inventory_status": data.get("inventory_status")
    }


# ==================================
# 7. RIWAYAT VERIFIKASI
# ==================================

def init_history():
    with sqlite3.connect(DATABASE) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS verification_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                serial_number TEXT,
                engine TEXT,
                elapsed_ms REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_result(serial_number, engine, elapsed_ms):
    init_history()

    with sqlite3.connect(DATABASE) as conn:
        conn.execute("""
            INSERT INTO verification_history
            (serial_number, engine, elapsed_ms)
            VALUES (?, ?, ?)
        """, (serial_number, engine, elapsed_ms))


def get_history():
    init_history()

    with sqlite3.connect(DATABASE) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT serial_number, engine, elapsed_ms, created_at
            FROM verification_history
            ORDER BY id DESC
            LIMIT 10
        """).fetchall()

    history = []

    for row in rows:
        data = dict(row)

        try:
            utc_time = datetime.strptime(
                data["created_at"],
                "%Y-%m-%d %H:%M:%S"
            )
            data["created_at"] = (
                utc_time + timedelta(hours=7)
            ).strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            pass

        history.append(data)

    return history


# ==================================
# 8. HALAMAN UTAMA SERIALCHECK
# ==================================

@app.route("/")
def index():
    return render_template(
        "index.html",
        result=None,
        history=get_history(),
        error=None
    )


@app.route("/verification")
def verification_page():
    return render_template(
        "verification.html",
        result=None,
        history=get_history(),
        error=None
    )


# ==================================
# OCR API - TIDAK MENGUBAH DATABASE
# ==================================

@app.route("/ocr-read", methods=["POST"])
def ocr_read():
    image_path = None

    try:
        uploaded_file = request.files.get("image")

        if not uploaded_file or uploaded_file.filename == "":
            raise ValueError("Please upload or capture a label image first.")

        if not allowed_file(uploaded_file.filename):
            raise ValueError("Image format must be PNG, JPG, or JPEG.")

        engine = request.form.get("engine", "serial")

        if engine not in ("serial", "openmp"):
            raise ValueError("Invalid inference engine selection.")

        threads = int(request.form.get("threads", 4))

        if threads not in (1, 2, 4, 8):
            raise ValueError("Invalid thread count.")

        filename = f"ocr_{time.time_ns()}_{secure_filename(uploaded_file.filename)}"
        image_path = UPLOAD_FOLDER / filename
        uploaded_file.save(image_path)

        result = read_serial_from_image(
            str(image_path),
            engine,
            threads
        )

        return jsonify({
            "success": True,
            **result
        })

    except Exception as error:
        return jsonify({
            "success": False,
            "message": str(error)
        }), 400

    finally:
        if image_path and image_path.exists():
            image_path.unlink(missing_ok=True)



# ==================================
# 9. PROSES VERIFIKASI OCR
# ==================================

@app.route("/verify", methods=["POST"])
def verify():
    total_start = time.perf_counter()

    try:
        uploaded_file = request.files.get("image")

        if not uploaded_file or uploaded_file.filename == "":
            raise ValueError("Please select a serial number image.")

        if not allowed_file(uploaded_file.filename):
            raise ValueError("Image format must be PNG, JPG, or JPEG.")

        engine = request.form.get("engine", "serial")

        if engine not in ("serial", "openmp"):
            raise ValueError("Invalid inference engine selection.")

        threads = int(request.form.get("threads", 4))

        if threads not in (1, 2, 4, 8):
            raise ValueError("Invalid thread count.")

        safe_name = secure_filename(uploaded_file.filename)
        filename = f"{time.time_ns()}_{safe_name}"
        image_path = UPLOAD_FOLDER / filename

        uploaded_file.save(image_path)

        preprocessing_start = time.perf_counter()
        input_data = run_preprocessing(image_path)

        preprocessing_ms = (
            time.perf_counter() - preprocessing_start
        ) * 1000

        inference_result = run_cpp_inference(
            input_data,
            engine,
            threads
        )

        serial_number = str(inference_result.get("digits", ""))

        if len(serial_number) != 12 or not serial_number.isdigit():
            raise ValueError(
                f"Invalid prediction result: {serial_number}"
            )

        inference_ms = float(
            inference_result.get("inference_ms", 0)
        )

        database_start = time.perf_counter()
        database_result = verify_serial(serial_number)

        database_ms = (
            time.perf_counter() - database_start
        ) * 1000

        total_ms = (
            time.perf_counter() - total_start
        ) * 1000

        engine_label = (
            "Serial CPU" if engine == "serial"
            else f"OpenMP ({threads} Threads)"
        )

        save_result(serial_number, engine_label, total_ms)

        result = {
            "serial_number": serial_number,
            "status": database_result["status"],
            "product_name": database_result["message"],
            "product": database_result["product"],
            "engine": engine_label,
            "inference_ms": round(inference_ms, 3),
            "preprocessing_ms": round(preprocessing_ms, 3),
            "database_ms": round(database_ms, 3),
            "total_ms": round(total_ms, 3),
            "wall_time_ms": inference_result["wall_time_ms"],
            "image": f"uploads/{filename}"
        }

        return render_template(
            "verification.html",
            result=result,
            history=get_history(),
            error=None
        )

    except Exception as error:
        return render_template(
            "verification.html",
            result=None,
            history=get_history(),
            error=str(error)
        ), 400


# ==================================
# 10. HALAMAN GRAFIK
# ==================================

@app.route("/graphs")
def graphs():
    return render_template(
        "index.html",
        result=None,
        history=get_history(),
        error=None
    )


# ==================================
# 11. DEMO UI
# ==================================

@app.route("/test-ui")
def test_ui():
    result = {
        "serial_number": "123456789012",
        "status": "Valid",
        "product_name": "Valid serial number (registered product)",
        "product": {
            "product_code": "DEMO-001",
            "name": "Demo Electronic Device",
            "brand": "Demo Brand",
            "category": "Electronic Device",
            "description": "Simulated product data for system testing.",
            "is_demo": 1
        },
        "engine": "Serial CPU",
        "inference_ms": 2.45,
        "preprocessing_ms": 1.20,
        "database_ms": 0.30,
        "total_ms": 5.00,
        "image": None
    }

    return render_template(
        "verification.html",
        result=result,
        history=get_history(),
        error=None
    )


# ==================================
# 12. DASHBOARD INVENTARIS
# ==================================

@app.route("/inventory")
def inventory():
    return render_inventory()


@app.route("/inventory/product/<int:product_id>/serials")
def inventory_product_serials(product_id):
    products = get_products(str(DATABASE))

    product = next(
        (item for item in products if item["id"] == product_id),
        None
    )

    if product is None:
        return "Product not found.", 404

    if product["tracking_mode"] != "serial":
        return "This product does not use Serial Number Tracking.", 400

    serials = get_product_serials(product_id, str(DATABASE))

    total_available = sum(
        1 for item in serials
        if item["inventory_status"] == "in_stock"
    )

    total_out = sum(
        1 for item in serials
        if item["inventory_status"] != "in_stock"
    )

    return render_template(
        "serial_numbers.html",
        product=product,
        serials=serials,
        total_serials=len(serials),
        total_available=total_available,
        total_out=total_out
    )


# ==================================
# 13. TAMBAH PRODUK
# ==================================

@app.route("/inventory/product/add", methods=["POST"])
def inventory_add_product():
    saved_image = None
    product_created = False

    try:
        product_image = request.files.get("product_image")
        image_path = None

        product_code = request.form.get("product_code", "").strip()
        name = request.form.get("name", "").strip()
        brand = request.form.get("brand", "").strip()
        category = request.form.get("category", "").strip()
        description = request.form.get("description", "").strip()
        tracking_mode = request.form.get("tracking_mode", "quantity")
        min_stock = request.form.get("min_stock", "0")

        if not product_code or not name:
            raise ValueError("Product code and product name are required.")

        if tracking_mode not in ("quantity", "serial"):
            raise ValueError("Invalid inventory tracking method.")

        min_stock = int(min_stock)

        if min_stock < 0:
            raise ValueError("Minimum stock cannot be negative.")

        raw_initial_serials = request.form.get("initial_serials", "")
        initial_serials = [
            value.strip()
            for value in raw_initial_serials.replace(",", "\n").splitlines()
            if value.strip()
        ]

        if tracking_mode == "quantity" and initial_serials:
            raise ValueError(
                "Initial serial numbers can only be used with Serial Number Tracking."
            )

        if tracking_mode == "serial":
            if any(
                len(serial) != 12 or not serial.isdigit()
                for serial in initial_serials
            ):
                raise ValueError("Each serial number must contain exactly 12 digits.")

            if len(initial_serials) != len(set(initial_serials)):
                raise ValueError("Duplicate serial numbers were found in the list.")

        if product_image and product_image.filename:
            if not allowed_file(product_image.filename):
                raise ValueError(
                    "Photo format must be PNG, JPG, or JPEG."
                )

            safe_name = secure_filename(product_image.filename)
            filename = f"product_{time.time_ns()}_{safe_name}"

            image_path = f"uploads/{filename}"
            saved_image = UPLOAD_FOLDER / filename

            product_image.save(saved_image)

        add_product(
            product_code=product_code,
            name=name,
            brand=brand,
            category=category,
            description=description,
            is_demo=False,
            db_path=str(DATABASE),
            tracking_mode=tracking_mode,
            min_stock=min_stock,
            initial_stock=0,
            image_path=image_path
        )

        product_created = True

        if initial_serials:
            updated_products = get_products(str(DATABASE))
            created_product = next(
                (
                    item for item in updated_products
                    if item["product_code"] == product_code
                ),
                None
            )

            if created_product is None:
                raise ValueError("Product was created, but the product record could not be found.")

            stock_in_serials(
                created_product["id"],
                initial_serials,
                "Initial stock during product registration",
                str(DATABASE)
            )

        return render_inventory(
            "Product and initial serial numbers were added successfully."
            if initial_serials
            else "Product added successfully. Please record inventory through Stock In.",
            "success"
        )

    except Exception as error:
        if saved_image and saved_image.exists() and not product_created:
            saved_image.unlink()

        return render_inventory(str(error), "error", 400)


# ==================================
# 14. STOCK IN
# ==================================

@app.route("/inventory/stock-in", methods=["POST"])
def inventory_stock_in():
    try:
        product_id = int(request.form.get("product_id", ""))
        mode = request.form.get("mode")
        notes = request.form.get("notes", "").strip()

        product_list = get_products(str(DATABASE))
        product = next(
            (p for p in product_list if p["id"] == product_id),
            None
        )

        if product is None:
            raise ValueError("Product not found.")

        if product["tracking_mode"] != mode:
            raise ValueError("The tracking method does not match the selected product.")

        if mode == "quantity":
            quantity = request.form.get("quantity", "")

            transaction_code = stock_in_quantity(
                product_id,
                quantity,
                notes,
                str(DATABASE)
            )

        elif mode == "serial":
            raw_serials = request.form.get("serials", "")
            serials = [
                value.strip()
                for value in raw_serials.replace(",", "\n").splitlines()
                if value.strip()
            ]

            if not serials:
                raise ValueError("Enter at least one serial number.")

            transaction_code = stock_in_serials(
                product_id,
                serials,
                notes,
                str(DATABASE)
            )

        else:
            raise ValueError("Invalid stock method.")

        return render_inventory(
            f"Stock received successfully. Transaction ID: {transaction_code}",
            "success"
        )

    except Exception as error:
        return render_inventory(str(error), "error", 400)


# ==================================
# 15. STOCK OUT
# ==================================

@app.route("/inventory/stock-out", methods=["POST"])
def inventory_stock_out():
    try:
        product_id = int(request.form.get("product_id", ""))
        mode = request.form.get("mode")
        notes = request.form.get("notes", "").strip()

        product_list = get_products(str(DATABASE))
        product = next(
            (p for p in product_list if p["id"] == product_id),
            None
        )

        if product is None:
            raise ValueError("Product not found.")

        if product["tracking_mode"] != mode:
            raise ValueError("The tracking method does not match the selected product.")

        if mode == "quantity":
            quantity = request.form.get("quantity", "")

            transaction_code = stock_out_quantity(
                product_id,
                quantity,
                notes,
                str(DATABASE)
            )

        elif mode == "serial":
            raw_serials = request.form.get("serials", "")
            serials = [
                value.strip()
                for value in raw_serials.replace(",", "\n").splitlines()
                if value.strip()
            ]

            if not serials:
                raise ValueError("Enter at least one serial number.")

            transaction_code = stock_out_serials(
                product_id,
                serials,
                notes,
                str(DATABASE)
            )

        else:
            raise ValueError("Invalid stock method.")

        return render_inventory(
            f"Stock issued successfully. Transaction ID: {transaction_code}",
            "success"
        )

    except Exception as error:
        return render_inventory(str(error), "error", 400)


# ==================================
# 16. JALANKAN SERVER
# ==================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )

