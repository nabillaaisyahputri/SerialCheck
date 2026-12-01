import os
import json
import subprocess
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE = ROOT / "preprocessing/sampel.png"
SERIAL = ROOT / "build/preprocess_serial"
OPENMP = ROOT / "build/preprocess_openmp"

WARMUP = 5
REPEAT = 30

FIELDS = [
    "load_ms",
    "detection_ms",
    "digit_ms",
    "conversion_ms",
    "save_ms",
    "elapsed_ms",
]

CONFIGS = [
    ("Serial CPU", SERIAL, None),
    ("OpenMP 1 thread", OPENMP, 1),
    ("OpenMP 2 threads", OPENMP, 2),
    ("OpenMP 4 threads", OPENMP, 4),
    ("OpenMP 8 threads", OPENMP, 8),
]

def run(binary, name, threads=None):
    env = os.environ.copy()
    env["OMP_DYNAMIC"] = "FALSE"

    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)

    output = ROOT / f"preprocessing/benchmark_{name}.bin"

    result = subprocess.run(
        [
            str(binary),
            str(IMAGE),
            str(output),
            "12"
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)

    return json.loads(result.stdout)

results = {name: {field: [] for field in FIELDS}
           for name, _, _ in CONFIGS}

print("===== WARM-UP =====")
for name, binary, threads in CONFIGS:
    for _ in range(WARMUP):
        run(binary, name.replace(" ", "_"), threads)
    print(name, "selesai")

print("\n===== PENGUJIAN BERSelang-seling =====")

for i in range(REPEAT):
    # Rotasi urutan agar satu konfigurasi tidak selalu diuntungkan
    ordered = CONFIGS[i % len(CONFIGS):] + CONFIGS[:i % len(CONFIGS)]

    for name, binary, threads in ordered:
        data = run(binary, name.replace(" ", "_"), threads)

        for field in FIELDS:
            results[name][field].append(float(data[field]))

    if (i + 1) % 5 == 0:
        print(f"Pengulangan {i + 1}/{REPEAT} selesai")

medians = {}

print("\n===== MEDIAN WAKTU SETIAP TAHAP =====")
print(
    f"{'Engine':<20}"
    f"{'Load':>10}"
    f"{'Detect':>10}"
    f"{'Digit':>10}"
    f"{'Convert':>10}"
    f"{'Save':>10}"
    f"{'Total':>10}"
)

for name, _, threads in CONFIGS:
    medians[name] = {
        field: statistics.median(results[name][field])
        for field in FIELDS
    }

    m = medians[name]

    print(
        f"{name:<20}"
        f"{m['load_ms']:>10.3f}"
        f"{m['detection_ms']:>10.3f}"
        f"{m['digit_ms']:>10.3f}"
        f"{m['conversion_ms']:>10.3f}"
        f"{m['save_ms']:>10.3f}"
        f"{m['elapsed_ms']:>10.3f}"
    )

serial_total = medians["Serial CPU"]["elapsed_ms"]

print("\n===== SPEEDUP DAN EFFICIENCY =====")
print(f"{'Engine':<20}{'Speedup':>12}{'Efficiency':>15}")

for name, _, threads in CONFIGS:
    speedup = serial_total / medians[name]["elapsed_ms"]
    efficiency = speedup / threads * 100 if threads else 100

    print(
        f"{name:<20}"
        f"{speedup:>11.3f}x"
        f"{efficiency:>13.2f}%"
    )

output_json = {
    "image": str(IMAGE.relative_to(ROOT)),
    "digits": 12,
    "warmup": WARMUP,
    "repeat": REPEAT,
    "median": medians,
    "raw": results,
}

destination = ROOT / "frontend/static/graphs/preprocess_stage_benchmark.json"
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(output_json, indent=2))

print("\nJSON tersimpan:", destination)
