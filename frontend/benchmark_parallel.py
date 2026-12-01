import os
import json
import subprocess
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "preprocessing/serial_output.bin"
WEIGHTS = ROOT / "ai/weights.bin"

SERIAL = ROOT / "build/serial_infer"
OPENMP = ROOT / "build/openmp_infer"

THREADS = [1, 2, 4, 8]
WARMUP = 5
REPEAT = 30

def run(binary, threads=None):
    env = os.environ.copy()
    env["OMP_DYNAMIC"] = "FALSE"

    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)

    command = [
        str(binary),
        "--input", str(INPUT),
        "--count", "12",
        "--weights", str(WEIGHTS)
    ]

    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)

    data = json.loads(result.stdout)

    if data["digits"] != "123456789012":
        raise RuntimeError("Prediksi tidak cocok: " + data["digits"])

    return float(data["inference_ms"])


configs = [
    ("Serial CPU", SERIAL, None)
] + [
    (f"OpenMP {t} thread", OPENMP, t)
    for t in THREADS
]

results = {name: [] for name, _, _ in configs}

print("===== WARM-UP =====")
for name, binary, threads in configs:
    for _ in range(WARMUP):
        run(binary, threads)
    print(name, "selesai")

print("\n===== BENCHMARK BERSelang-seling =====")

for i in range(REPEAT):
    ordered = configs[i % len(configs):] + configs[:i % len(configs)]

    for name, binary, threads in ordered:
        results[name].append(run(binary, threads))

    if (i + 1) % 5 == 0:
        print(f"Pengulangan {i + 1}/{REPEAT} selesai")

medians = {
    name: statistics.median(samples)
    for name, samples in results.items()
}

serial_time = medians["Serial CPU"]

print("\n===== HASIL INFERENCE =====")
print(f"{'Engine':<20}{'Median (ms)':>14}{'Speedup':>12}{'Efficiency':>14}")

for name, _, threads in configs:
    elapsed = medians[name]
    speedup = serial_time / elapsed
    efficiency = speedup / threads * 100 if threads else 100

    print(
        f"{name:<20}"
        f"{elapsed:>14.4f}"
        f"{speedup:>11.2f}x"
        f"{efficiency:>12.2f}%"
    )

output = {
    "warmup": WARMUP,
    "repeat": REPEAT,
    "input": "preprocessing/serial_output.bin",
    "digits": 12,
    "median_ms": medians,
    "raw_ms": results
}

path = ROOT / "frontend/static/graphs/inference_benchmark_final.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(output, indent=4))

print("\nHasil disimpan:", path)
