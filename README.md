# SerialCheck

AI-Based Serial Number Verification and Inventory Management System.

SerialCheck is a web-based application that uses image preprocessing,
a neural network, and C++ inference to verify 12-digit serial numbers.
It also provides product inventory management and verification history.

## Features

- Serial number verification from uploaded images.
- Camera-based serial number scanning.
- Serial CPU inference.
- OpenMP parallel inference with configurable thread counts.
- Product and inventory management.
- Quantity-based and serial-number-based stock tracking.
- Verification history.
- Performance analytics and benchmarking.

## Technology Stack

- Python
- Flask
- OpenCV
- NumPy
- PyTorch
- C++
- OpenMP
- SQLite
- HTML, CSS, and JavaScript

## Project Structure

```text
SerialCheck/
├── ai/
│   ├── accuracy.txt
│   ├── export_weights.py
│   ├── model.pth
│   ├── train_model.py
│   └── weights.bin
├── build/
├── cpp/
│   ├── infer.cpp
│   └── preprocess.cpp
├── database/
│   └── database.py
├── frontend/
│   ├── app.py
│   ├── benchmark.py
│   ├── benchmark_end_to_end.py
│   ├── benchmark_parallel.py
│   ├── check_preprocess_benchmark.py
│   ├── static/
│   └── templates/
├── preprocessing/
│   └── preprocessing.py
├── build.sh
├── requirements.txt
└── README.md




