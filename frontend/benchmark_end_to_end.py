import os
import json
import time
import subprocess
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

IMAGE = ROOT / "preprocessing/sampel.png"
WEIGHTS = ROOT / "ai/weights.bin"

PRE_SERIAL = ROOT / "build/preprocess_serial"
PRE_OPENMP = ROOT / "build/preprocess_openmp"

INF_SERIAL = ROOT / "build/serial_infer"
INF_OPENMP = ROOT / "build/openmp_infer"

WARMUP = 5
REPEAT = 30
EXPECTED = "123456789012"

CONFIGS = [
    ("Serial CPU", PRE_SERIAL, INF_SERIAL, None),
    ("OpenMP 1 thread", PRE_OPENMP, INF_OPENMP, 1),
    ("OpenMP 2 threads", PRE_OPENMP, INF_OPENMP, 2),
    ("OpenMP 4 threads", PRE_OPENMP, INF_OPENMP, 4),
    ("OpenMP 8 threads", PRE_OPENMP, INF_OPENMP, 8),
]

def execute(command, env):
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

    return json.loads(result.stdout)

def run_pipeline(config):
    name, pre_binary, inf_binary, threads = config

    env = os.environ.copy()
    env["OMP_DYNAMIC"] = "FALSE"

    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)

    output_file = ROOT / "preprocessing/e2e_output.bin"

    start = time.perf_counter()

    pre = execute(
        [
            str(pre_binary),
            str(IMAGE),
            str(output_file),
            "12"
        ],
        env
    )

    inf = execute(
        [
            str(inf_binary),
            "--input", str(output_file),
            "--count", "12",
            "--weights", str(WEIGHTS)
        ],
        env
    )

    wall_ms = (time.perf_counter() - start) * 1000

    if inf["digits"] != EXPECTED:
        raise RuntimeError(
            f"{name}: hasil OCR berbeda: {inf['digits']}"
        )

    return {
        "wall_ms": wall_ms,
        "preprocessing_ms": float(pre["elapsed_ms"]),
        "inference_ms": float(inf["inference_ms"]),
        "prediction": inf["digits"]
    }

def main():
    for path in [
        IMAGE, WEIGHTS,
        PRE_SERIAL, PRE_OPENMP,
        INF_SERIAL, INF_OPENMP
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    results = {
        name: {
            "wall_ms": [],
            "preprocessing_ms": [],
            "inference_ms": []
        }
        for name, _, _, _ in CONFIGS
    }

    print("===== WARM-UP =====")

    for config in CONFIGS:
        for _ in range(WARMUP):
            run_pipeline(config)
        print(config[0], "selesai")

    print("\n===== PENGUJIAN BERSelang-seling =====")

    for i in range(REPEAT):
        ordered = CONFIGS[i % len(CONFIGS):] + CONFIGS[:i % len(CONFIGS)]

        for config in ordered:
            name = config[0]
            data = run_pipeline(config)

            for field in results[name]:
                results[name][field].append(data[field])

        if (i + 1) % 5 == 0:
            print(f"Pengulangan {i + 1}/{REPEAT} selesai")

    medians = {
        name: {
            field: statistics.median(values)
            for field, values in measurements.items()
        }
        for name, measurements in results.items()
    }

    serial_total = medians["Serial CPU"]["wall_ms"]

    print("\n===== HASIL END-TO-END OCR =====")
    print(
        f"{'Engine':<20}"
        f"{'Preprocess':>13}"
        f"{'Inference':>12}"
        f"{'Total':>12}"
        f"{'Speedup':>11}"
    )

    for name, _, _, _ in CONFIGS:
        data = medians[name]
        speedup = serial_total / data["wall_ms"]

        print(
            f"{name:<20}"
            f"{data['preprocessing_ms']:>12.3f} ms"
            f"{data['inference_ms']:>11.3f} ms"
            f"{data['wall_ms']:>11.3f} ms"
            f"{speedup:>10.2f}x"
        )

    output = {
        "warmup": WARMUP,
        "repeat": REPEAT,
        "image": "preprocessing/sampel.png",
        "expected_prediction": EXPECTED,
        "median": medians,
        "raw": results
    }

    destination = ROOT / "frontend/static/graphs/end_to_end_benchmark.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=4))

    print("\nSemua prediksi berhasil diverifikasi.")
    print("Hasil disimpan:", destination)

if __name__ == "__main__":
    main()
