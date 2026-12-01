#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <iomanip>

#ifdef _OPENMP
#include <omp.h>
#endif

void gemm_forward(
    const std::vector<float>& X,
    const std::vector<float>& W,
    const std::vector<float>& b,
    std::vector<float>& Y,
    int N, int in_dim, int out_dim, bool apply_relu
) {
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(N > 1)
#endif
    for (int n = 0; n < N; ++n) {
        for (int j = 0; j < out_dim; ++j) {
            float sum = b[j];
            const float* x_row = &X[n * in_dim];
            const float* w_row = &W[j * in_dim];
            for (int i = 0; i < in_dim; ++i) {
                sum += x_row[i] * w_row[i];
            }
            if (apply_relu && sum < 0.0f) {
                sum = 0.0f;
            }
            Y[n * out_dim + j] = sum;
        }
    }
}

int main(int argc, char* argv[]) {
    std::string input_path = "";
    int count = 0;
    std::string weights_path = "ai/weights.bin";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--count" && i + 1 < argc) {
            count = std::stoi(argv[++i]);
        } else if (arg == "--weights" && i + 1 < argc) {
            weights_path = argv[++i];
        }
    }

    if (input_path.empty() || count <= 0) {
        std::cerr << "Usage: " << argv[0] << " --input <file.bin> --count <N>\n";
        return 1;
    }

    std::ifstream wf(weights_path, std::ios::binary);
    if (!wf) {
        std::cerr << "Gagal membuka file bobot: " << weights_path << "\n";
        return 1;
    }

    std::vector<float> W1(512 * 784), b1(512);
    std::vector<float> W2(256 * 512), b2(256);
    std::vector<float> W3(10 * 256),  b3(10);

    wf.read(reinterpret_cast<char*>(W1.data()), W1.size() * sizeof(float));
    wf.read(reinterpret_cast<char*>(b1.data()), b1.size() * sizeof(float));
    wf.read(reinterpret_cast<char*>(W2.data()), W2.size() * sizeof(float));
    wf.read(reinterpret_cast<char*>(b2.data()), b2.size() * sizeof(float));
    wf.read(reinterpret_cast<char*>(W3.data()), W3.size() * sizeof(float));
    wf.read(reinterpret_cast<char*>(b3.data()), b3.size() * sizeof(float));
    wf.close();

    std::ifstream inf(input_path, std::ios::binary);
    if (!inf) {
        std::cerr << "Gagal membuka file input: " << input_path << "\n";
        return 1;
    }
    std::vector<float> X(count * 784);
    inf.read(reinterpret_cast<char*>(X.data()), X.size() * sizeof(float));
    inf.close();

    std::vector<float> H1(count * 512);
    std::vector<float> H2(count * 256);
    std::vector<float> OUT(count * 10);

    auto start_time = std::chrono::high_resolution_clock::now();

    gemm_forward(X,  W1, b1, H1,  count, 784, 512, true);
    gemm_forward(H1, W2, b2, H2,  count, 512, 256, true);
    gemm_forward(H2, W3, b3, OUT, count, 256, 10,  false);

    auto end_time = std::chrono::high_resolution_clock::now();
    double inference_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    std::string predicted_digits = "";
    for (int n = 0; n < count; ++n) {
        int best_digit = 0;
        float max_val = OUT[n * 10];
        for (int d = 1; d < 10; ++d) {
            if (OUT[n * 10 + d] > max_val) {
                max_val = OUT[n * 10 + d];
                best_digit = d;
            }
        }
        predicted_digits += std::to_string(best_digit);
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "{\n";
    std::cout << "  \"digits\": \"" << predicted_digits << "\",\n";
    
    // Mencetak nilai logits (N x 10) dari vector OUT
    std::cout << "  \"logits\": [\n";
    for (int n = 0; n < count; ++n) {
        std::cout << "    [";
        for (int d = 0; d < 10; ++d) {
            std::cout << OUT[n * 10 + d] << (d < 9 ? ", " : "");
        }
        std::cout << "]" << (n < count - 1 ? "," : "") << "\n";
    }
    std::cout << "  ],\n";
    
    std::cout << "  \"inference_ms\": " << inference_ms << "\n";
    std::cout << "}\n";

    return 0;
}
