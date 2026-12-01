
"""
preprocessing.py

Preprocessing nomor seri 12 digit.
Mendukung:
1. Gambar berlatar putih menggunakan Otsu.
2. Gambar berlatar jingga menggunakan Adaptive Thresholding.

Output:
float32, shape (12, 784), rentang 0-1.
"""

import sys
import cv2
import numpy as np

N_DIGITS = 12


def _binarize_otsu(gray):
    """Binarisasi menggunakan Otsu."""

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, th = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    if np.count_nonzero(th) > th.size / 2:
        th = cv2.bitwise_not(th)

    kernel = np.ones((2, 2), np.uint8)

    th = cv2.morphologyEx(
        th, cv2.MORPH_OPEN, kernel
    )

    th = cv2.dilate(
        th, kernel, iterations=1
    )

    return th


def _binarize_adaptive(gray):
    """Binarisasi untuk latar berwarna."""

    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        71,
        5
    )


def _find_otsu_boxes(th, img_h, img_w, min_area):
    """Deteksi digit untuk gambar berlatar putih."""

    contours, _ = cv2.findContours(
        th,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:

        if cv2.contourArea(contour) < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # Batas tinggi digit diperbesar agar digit
        # pada gambar putih baru tetap terdeteksi.
        if not (0.10 * img_h <= h <= 0.60 * img_h):
            continue

        if w > 0.10 * img_w:
            continue

        boxes.append((x, y, w, h))

    if not boxes:
        return []

    # Memilih kelompok digit berdasarkan posisi vertikal
    tolerance = 0.25 * img_h
    best_group = []

    for box in boxes:

        center_y = box[1] + box[3] / 2

        group = [
            b for b in boxes
            if abs(
                (b[1] + b[3] / 2) - center_y
            ) <= tolerance
        ]

        if len(group) > len(best_group):
            best_group = group

    return sorted(best_group, key=lambda b: b[0])


def _find_adaptive_boxes(th, min_area):
    """Deteksi digit untuk gambar berlatar berwarna."""

    contours, _ = cv2.findContours(
        th,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    img_h = th.shape[0]

    for contour in contours:

        if cv2.contourArea(contour) < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # Mengabaikan objek kecil yang bukan digit
        if h < 0.20 * img_h:
            continue

        boxes.append((x, y, w, h))

    # Foto jingga yang diuji memiliki baris agak miring.
    # Karena itu, digit diurutkan berdasarkan posisi horizontal.
    return sorted(boxes, key=lambda b: b[0])


def _center_by_mass(img28):
    """Memusatkan digit berdasarkan pusat massa."""

    m = cv2.moments(img28)

    if m["m00"] == 0:
        return img28

    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]

    shift = np.float32([
        [1, 0, 14 - cx],
        [0, 1, 14 - cy]
    ])

    return cv2.warpAffine(
        img28, shift, (28, 28)
    )


def _digit_to_mnist(crop):
    """Mengubah satu digit menjadi gambar 28x28."""

    h, w = crop.shape

    scale = 20.0 / max(h, w)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(
        crop,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((28, 28), dtype=np.uint8)

    ox = (28 - new_w) // 2
    oy = (28 - new_h) // 2

    canvas[
        oy:oy + new_h,
        ox:ox + new_w
    ] = resized

    return _center_by_mass(canvas)


def preprocess_image(
    path,
    expected=N_DIGITS,
    min_area=30,
    return_images=False
):
    """Memproses gambar nomor seri menjadi array model."""

    gray = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE
    )

    if gray is None:
        raise FileNotFoundError(
            f"Gambar tidak dapat dibaca: {path}"
        )

    img_h, img_w = gray.shape

    # Metode pertama: Otsu
    otsu = _binarize_otsu(gray)

    otsu_boxes = _find_otsu_boxes(
        otsu, img_h, img_w, min_area
    )

    # Metode kedua: Adaptive Thresholding
    adaptive = _binarize_adaptive(gray)

    adaptive_boxes = _find_adaptive_boxes(
        adaptive, min_area
    )

    # Pilih metode yang mendeteksi jumlah digit sesuai target
    if len(otsu_boxes) == expected:

        th = otsu
        boxes = otsu_boxes
        method = "Otsu"

    elif len(adaptive_boxes) == expected:

        th = adaptive
        boxes = adaptive_boxes
        method = "Adaptive Thresholding"

    else:

        raise ValueError(
            f"Deteksi digit gagal.\n"
            f"Otsu: {len(otsu_boxes)} digit.\n"
            f"Adaptive: {len(adaptive_boxes)} digit.\n"
            f"Target: {expected} digit."
        )

    # Crop dan normalisasi digit
    images = []

    for x, y, w, h in boxes:

        crop = th[y:y + h, x:x + w]

        digit = _digit_to_mnist(crop)

        images.append(digit)

    # Konversi menjadi float32 [0, 1]
    digits = (
        np.stack(images)
        .astype(np.float32) / 255.0
    )

    digits = digits.reshape(expected, 784)

    print(f"Metode preprocessing: {method}")

    if return_images:
        return digits, images

    return digits


def save_bin(digits, path="input.bin"):
    """Menyimpan input untuk program C++."""

    arr = np.ascontiguousarray(
        digits,
        dtype="<f4"
    )

    arr.tofile(path)

    return path


def save_npy(digits, path="input.npy"):
    """Menyimpan array NumPy."""

    np.save(
        path,
        np.asarray(digits, dtype=np.float32)
    )

    return path


def save_preview(images, path="preview.png"):
    """Membuat preview seluruh digit."""

    strip = np.hstack([
        cv2.copyMakeBorder(
            img,
            2, 2, 2, 2,
            cv2.BORDER_CONSTANT,
            value=128
        )
        for img in images
    ])

    preview = cv2.resize(
        strip,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_NEAREST
    )

    cv2.imwrite(path, preview)

    return path


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(
            "Pemakaian: "
            "python preprocessing.py gambar.png"
        )
        sys.exit(1)

    digits, images = preprocess_image(
        sys.argv[1],
        return_images=True
    )

    save_bin(digits, "input.bin")
    save_npy(digits, "input.npy")
    save_preview(images, "preview.png")

    print("Preprocessing berhasil!")
    print("Shape:", digits.shape)
    print("Dtype:", digits.dtype)
    print("Min:", digits.min())
    print("Max:", digits.max())
    print("Jumlah digit:", len(images))

