
import os
import random
import numpy as np
import cv2
import torch
import torch.nn as nn

from PIL import Image, ImageDraw, ImageFont, ImageFilter
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


# ============================================================
# KONFIGURASI
# ============================================================

BATCH_SIZE = 128
EPOCHS = 8
LEARNING_RATE = 0.001

SYNTHETIC_TRAIN_PER_DIGIT = 3000
SYNTHETIC_TEST_PER_DIGIT = 300

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs("ai", exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 55)
print("SERIALCHECK - TRAINING OCR")
print("=" * 55)
print("Perangkat:", DEVICE)


# ============================================================
# DAFTAR FONT
# ============================================================

TRAIN_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuSansMono[wght].ttf",
]

TEST_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono[wght].ttf",
]

TRAIN_FONTS = [f for f in TRAIN_FONTS if os.path.exists(f)]
TEST_FONTS = [f for f in TEST_FONTS if os.path.exists(f)]

if not TRAIN_FONTS:
    raise RuntimeError("Tidak ada font training yang ditemukan.")

if not TEST_FONTS:
    raise RuntimeError("Tidak ada font pengujian yang ditemukan.")

print("Font training:", len(TRAIN_FONTS))
print("Font pengujian:", len(TEST_FONTS))


# ============================================================
# PREPROCESSING SINTETIS
# ============================================================

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.preprocessing import _digit_to_mnist


def render_printed_digit(digit, font_paths):
    """
    Membuat satu angka cetak sintetis.
    Hasil akhirnya mengikuti format input preprocessing:
    28x28, angka putih, latar hitam.
    """

    font_path = random.choice(font_paths)

    font_size = random.randint(24, 42)

    font = ImageFont.truetype(
        font_path,
        font_size
    )

    canvas = Image.new(
        "L",
        (64, 64),
        0
    )

    draw = ImageDraw.Draw(canvas)

    stroke = random.choice([0, 0, 0, 1, 2])

    bbox = draw.textbbox(
        (0, 0),
        str(digit),
        font=font,
        stroke_width=stroke
    )

    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    x = (64 - text_w) // 2 - bbox[0]
    y = (64 - text_h) // 2 - bbox[1]

    draw.text(
        (x, y),
        str(digit),
        fill=255,
        font=font,
        stroke_width=stroke,
        stroke_fill=255
    )

    # Rotasi kecil
    angle = random.uniform(-7, 7)

    canvas = canvas.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        fillcolor=0
    )

    # Blur ringan
    if random.random() < 0.30:
        canvas = canvas.filter(
            ImageFilter.GaussianBlur(
                radius=random.uniform(0.1, 0.7)
            )
        )

    image = np.array(canvas)

    # Threshold
    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Variasi ketebalan
    if random.random() < 0.40:
        kernel = np.ones((2, 2), np.uint8)

        binary = cv2.dilate(
            binary,
            kernel,
            iterations=1
        )

    elif random.random() < 0.20:
        kernel = np.ones((2, 2), np.uint8)

        binary = cv2.erode(
            binary,
            kernel,
            iterations=1
        )

    # Ambil kotak karakter
    points = cv2.findNonZero(binary)

    if points is None:
        raise ValueError("Digit sintetis kosong.")

    x, y, w, h = cv2.boundingRect(points)

    crop = binary[y:y+h, x:x+w]

    # Normalisasi menggunakan fungsi preprocessing utama
    digit_image = _digit_to_mnist(crop)

    return digit_image.astype(np.float32) / 255.0


# ============================================================
# MEMBUAT DATASET ANGKA CETAK
# ============================================================

def create_synthetic_dataset(font_paths, samples_per_digit, label):
    images = []
    labels = []

    total = samples_per_digit * 10

    print(
        f"\nMembuat dataset {label}: "
        f"{total} gambar..."
    )

    for digit in range(10):

        for _ in range(samples_per_digit):

            image = render_printed_digit(
                digit,
                font_paths
            )

            images.append(image.reshape(784))
            labels.append(digit)

        print(
            f"Digit {digit}: "
            f"{samples_per_digit} gambar selesai"
        )

    X = np.asarray(
        images,
        dtype=np.float32
    )

    y = np.asarray(
        labels,
        dtype=np.int64
    )

    return X, y


# ============================================================
# DATASET MNIST
# ============================================================

print("\nMengambil dataset MNIST...")

transform = transforms.ToTensor()

mnist_train = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

mnist_test = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

mnist_train_loader = DataLoader(
    mnist_train,
    batch_size=BATCH_SIZE,
    shuffle=True
)

mnist_test_loader = DataLoader(
    mnist_test,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# GENERATE DATASET CETAK
# ============================================================

X_print_train, y_print_train = create_synthetic_dataset(
    TRAIN_FONTS,
    SYNTHETIC_TRAIN_PER_DIGIT,
    "TRAINING"
)

X_print_test, y_print_test = create_synthetic_dataset(
    TEST_FONTS,
    SYNTHETIC_TEST_PER_DIGIT,
    "PENGUJIAN"
)


# ============================================================
# GABUNGKAN DATA TRAINING
# ============================================================

print("\nMenggabungkan dataset...")

X_print_train = torch.tensor(
    X_print_train,
    dtype=torch.float32
)

y_print_train = torch.tensor(
    y_print_train,
    dtype=torch.long
)

X_print_test = torch.tensor(
    X_print_test,
    dtype=torch.float32
)

y_print_test = torch.tensor(
    y_print_test,
    dtype=torch.long
)

mnist_X = mnist_train.data.float().div(255.0).view(-1, 784)
mnist_y = mnist_train.targets.long()

combined_X = torch.cat(
    [mnist_X, X_print_train],
    dim=0
)

combined_y = torch.cat(
    [mnist_y, y_print_train],
    dim=0
)

train_dataset = TensorDataset(
    combined_X,
    combined_y
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("Jumlah data MNIST:", len(mnist_train))
print("Jumlah data cetak:", len(X_print_train))
print("Total data training:", len(train_dataset))
print("Jumlah data cetak pengujian:", len(X_print_test))


# ============================================================
# MODEL MLP
# ============================================================

class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(784, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

        self.relu = nn.ReLU()

    def forward(self, x):

        x = x.view(x.size(0), 784)

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))

        x = self.fc3(x)

        return x


model = MLP().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# FUNGSI EVALUASI
# ============================================================

def evaluate_loader(loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return 100.0 * correct / total


def evaluate_printed():

    model.eval()

    correct = 0
    total = 0

    test_loader = DataLoader(
        TensorDataset(
            X_print_test,
            y_print_test
        ),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return 100.0 * correct / total


# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 55)
print("MEMULAI TRAINING")
print("=" * 55)

best_score = -1.0

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    mnist_accuracy = evaluate_loader(
        mnist_test_loader
    )

    printed_accuracy = evaluate_printed()

    # Prioritaskan performa angka cetak,
    # tetapi tetap mempertahankan performa MNIST.
    score = (
        0.70 * printed_accuracy
        + 0.30 * mnist_accuracy
    )

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
    )

    print(
        f"Loss             : {average_loss:.4f}"
    )

    print(
        f"Akurasi MNIST    : {mnist_accuracy:.2f}%"
    )

    print(
        f"Akurasi cetak    : {printed_accuracy:.2f}%"
    )

    print(
        f"Skor gabungan    : {score:.2f}%"
    )

    if score > best_score:

        best_score = score

        torch.save(
            model.state_dict(),
            "ai/model.pth"
        )

        print("Model terbaik disimpan.")


# ============================================================
# LOAD MODEL TERBAIK
# ============================================================

print("\nMemuat model terbaik...")

model.load_state_dict(
    torch.load(
        "ai/model.pth",
        map_location=DEVICE
    )
)

model.eval()

final_mnist_accuracy = evaluate_loader(
    mnist_test_loader
)

final_printed_accuracy = evaluate_printed()


# ============================================================
# EKSPOR WEIGHTS.BIN
# ============================================================

parameters = [
    model.fc1.weight,
    model.fc1.bias,
    model.fc2.weight,
    model.fc2.bias,
    model.fc3.weight,
    model.fc3.bias,
]

with open("ai/weights.bin", "wb") as f:

    for parameter in parameters:

        array = (
            parameter.detach()
            .cpu()
            .numpy()
            .astype("<f4")
        )

        f.write(array.tobytes())


# ============================================================
# SIMPAN LAPORAN
# ============================================================

with open("ai/accuracy.txt", "w") as f:

    f.write("Dataset: MNIST + Synthetic Printed Digits\n")
    f.write("Arsitektur: 784-512-256-10\n")
    f.write(f"Epoch: {EPOCHS}\n")
    f.write(
        f"MNIST accuracy: {final_mnist_accuracy:.2f}%\n"
    )
    f.write(
        f"Printed digit accuracy: {final_printed_accuracy:.2f}%\n"
    )
    f.write(f"Best combined score: {best_score:.2f}%\n")
    f.write(f"Device: {DEVICE}\n")


# ============================================================
# SELESAI
# ============================================================

print("\n" + "=" * 55)
print("TRAINING SELESAI")
print("=" * 55)

print(
    f"Akurasi MNIST       : {final_mnist_accuracy:.2f}%"
)

print(
    f"Akurasi angka cetak : {final_printed_accuracy:.2f}%"
)

print(
    f"Skor gabungan       : {best_score:.2f}%"
)

print("\nFile berhasil diperbarui:")
print("- ai/model.pth")
print("- ai/weights.bin")
print("- ai/accuracy.txt")

print("\nArsitektur: 784-512-256-10")
print("Format bobot: Float32 Little Endian")
print("Urutan: W1, b1, W2, b2, W3, b3")

