
import os
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GRAPH_DIR = ROOT / "frontend" / "static" / "graphs"

INPUT = ROOT / "preprocessing" / "input.bin"
WEIGHTS = ROOT / "ai" / "weights.bin"

SERIAL = ROOT / "build" / "serial_infer"
OPENMP = ROOT / "build" / "openmp_infer"

COUNT = 12
REPEAT = 5
THREADS = 4


def run_benchmark(binary, engine):

    times = []
    env = os.environ.copy()

    if engine == "openmp":
        env["OMP_NUM_THREADS"] = str(THREADS)

    with tempfile.TemporaryDirectory() as temp:

        input_path = Path(temp) / "input.bin"
        input_path.write_bytes(INPUT.read_bytes())

        command = [
            str(binary),
            "--input", str(input_path),
            "--count", str(COUNT),
            "--weights", str(WEIGHTS)
        ]

        for _ in range(REPEAT):

            start = time.perf_counter()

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

            output = json.loads(result.stdout)
            times.append(float(output["inference_ms"]))

    return float(np.mean(times))


def main():

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    if not WEIGHTS.exists():
        raise FileNotFoundError(WEIGHTS)

    if not SERIAL.exists():
        raise FileNotFoundError(SERIAL)

    if not OPENMP.exists():
        raise FileNotFoundError(OPENMP)

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    print("Menjalankan benchmark Serial CPU...")
    serial_ms = run_benchmark(SERIAL, "serial")

    print("Menjalankan benchmark OpenMP...")
    openmp_ms = run_benchmark(OPENMP, "openmp")

    speedup = serial_ms / openmp_ms

    serial_throughput = COUNT / (serial_ms / 1000)
    openmp_throughput = COUNT / (openmp_ms / 1000)

    data = {
        "labels": ["Serial CPU", "OpenMP"],
        "execution_time": [
            round(serial_ms, 4),
            round(openmp_ms, 4)
        ],
        "speedup": round(speedup, 4),
        "throughput": [
            round(serial_throughput, 2),
            round(openmp_throughput, 2)
        ],
        "threads": THREADS,
        "count": COUNT,
        "repeat": REPEAT
    }

    output_file = GRAPH_DIR / "benchmark.json"

    with open(output_file, "w") as file:
        json.dump(data, file, indent=4)

    print("\nHASIL BENCHMARK")
    print(f"Serial CPU : {serial_ms:.4f} ms")
    print(f"OpenMP     : {openmp_ms:.4f} ms")
    print(f"Speedup    : {speedup:.2f}x")
    print(f"Throughput Serial: {serial_throughput:.2f} digit/s")
    print(f"Throughput OpenMP: {openmp_throughput:.2f} digit/s")

    print("\nData benchmark berhasil disimpan:")
    print(output_file)


if __name__ == "__main__":
    main()

