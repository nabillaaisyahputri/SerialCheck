#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <string>
#include <cmath>
#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cv;
using namespace std;

struct DigitBox {
    int x, y, w, h;
};

const int N_DIGITS = 12;

// =====================================================
// OTSU BINARIZATION
// =====================================================

Mat binarizeOtsu(const Mat& gray) {
    Mat blur, th;

    GaussianBlur(gray, blur, Size(5, 5), 0);

    threshold(
        blur, th, 0, 255,
        THRESH_BINARY + THRESH_OTSU
    );

    if (countNonZero(th) > th.total() / 2) {
        bitwise_not(th, th);
    }

    Mat kernel = Mat::ones(2, 2, CV_8U);

    morphologyEx(
        th, th, MORPH_OPEN, kernel
    );

    dilate(
        th, th, kernel,
        Point(-1, -1), 1
    );

    return th;
}

// =====================================================
// ADAPTIVE THRESHOLDING
// =====================================================

Mat binarizeAdaptive(const Mat& gray) {
    Mat th;

    adaptiveThreshold(
        gray,
        th,
        255,
        ADAPTIVE_THRESH_GAUSSIAN_C,
        THRESH_BINARY_INV,
        71,
        5
    );

    return th;
}

// =====================================================
// DETECT DIGITS USING OTSU
// =====================================================

vector<DigitBox> findOtsuBoxes(
    const Mat& th,
    int imgH,
    int imgW,
    double minArea
) {
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;

    findContours(
        th.clone(),
        contours,
        hierarchy,
        RETR_EXTERNAL,
        CHAIN_APPROX_SIMPLE
    );

    vector<DigitBox> boxes;

    for (const auto& contour : contours) {
        if (contourArea(contour) < minArea) {
            continue;
        }

        Rect r = boundingRect(contour);

        if (!(0.10 * imgH <= r.height &&
              r.height <= 0.60 * imgH)) {
            continue;
        }

        if (r.width > 0.10 * imgW) {
            continue;
        }

        boxes.push_back({
            r.x, r.y, r.width, r.height
        });
    }

    if (boxes.empty()) {
        return {};
    }

    double tolerance = 0.25 * imgH;

    vector<DigitBox> bestGroup;

    for (const auto& box : boxes) {
        double centerY = box.y + box.h / 2.0;

        vector<DigitBox> group;

        for (const auto& candidate : boxes) {
            double candidateY =
                candidate.y + candidate.h / 2.0;

            if (abs(candidateY - centerY) <= tolerance) {
                group.push_back(candidate);
            }
        }

        if (group.size() > bestGroup.size()) {
            bestGroup = group;
        }
    }

    stable_sort(
        bestGroup.begin(),
        bestGroup.end(),
        [](const DigitBox& a, const DigitBox& b) {
            return a.x < b.x;
        }
    );

    return bestGroup;
}

// =====================================================
// DETECT DIGITS USING ADAPTIVE THRESHOLD
// =====================================================

vector<DigitBox> findAdaptiveBoxes(
    const Mat& th,
    double minArea
) {
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;

    findContours(
        th.clone(),
        contours,
        hierarchy,
        RETR_EXTERNAL,
        CHAIN_APPROX_SIMPLE
    );

    vector<DigitBox> boxes;

    int imgH = th.rows;

    for (const auto& contour : contours) {
        if (contourArea(contour) < minArea) {
            continue;
        }

        Rect r = boundingRect(contour);

        if (r.height < 0.20 * imgH) {
            continue;
        }

        boxes.push_back({
            r.x, r.y, r.width, r.height
        });
    }

    stable_sort(
        boxes.begin(),
        boxes.end(),
        [](const DigitBox& a, const DigitBox& b) {
            return a.x < b.x;
        }
    );

    return boxes;
}

// =====================================================
// CENTER DIGIT BY MASS
// =====================================================

Mat centerByMass(const Mat& img28) {
    Moments m = moments(img28);

    if (m.m00 == 0) {
        return img28.clone();
    }

    double cx = m.m10 / m.m00;
    double cy = m.m01 / m.m00;

    Mat shift = (
        Mat_<float>(2, 3) <<
        1, 0, 14 - cx,
        0, 1, 14 - cy
    );

    Mat result;

    warpAffine(
        img28,
        result,
        shift,
        Size(28, 28)
    );

    return result;
}

// =====================================================
// CONVERT ONE DIGIT TO MNIST FORMAT
// =====================================================

Mat digitToMNIST(const Mat& crop) {
    int h = crop.rows;
    int w = crop.cols;

    double scale = 20.0 / max(h, w);

    int newW = max(
        1, static_cast<int>(round(w * scale))
    );

    int newH = max(
        1, static_cast<int>(round(h * scale))
    );

    Mat resized;

    resize(
        crop,
        resized,
        Size(newW, newH),
        0, 0,
        INTER_AREA
    );

    Mat canvas = Mat::zeros(
        28, 28, CV_8U
    );

    int ox = (28 - newW) / 2;
    int oy = (28 - newH) / 2;

    resized.copyTo(
        canvas(Rect(ox, oy, newW, newH))
    );

    return centerByMass(canvas);
}

// =====================================================
// SAVE FLOAT32 BINARY
// =====================================================

bool saveBinary(
    const vector<float>& data,
    const string& outputPath
) {
    ofstream file(
        outputPath,
        ios::binary
    );

    if (!file) {
        return false;
    }

    file.write(
        reinterpret_cast<const char*>(data.data()),
        data.size() * sizeof(float)
    );

    return file.good();
}

// =====================================================
// MAIN PREPROCESSING
// =====================================================

int main(int argc, char* argv[]) {
    cv::setNumThreads(1);
    if (argc < 3) {
        cerr << "Usage: " << argv[0]
             << " image_path output.bin [expected_digits]"
             << endl;
        return 1;
    }

    string imagePath = argv[1];
    string outputPath = argv[2];

    int expected = N_DIGITS;

    if (argc >= 4) {
        expected = stoi(argv[3]);
    }

    auto totalStart = chrono::high_resolution_clock::now();

    Mat gray = imread(
        imagePath,
        IMREAD_GRAYSCALE
    );

    if (gray.empty()) {
        cerr << "ERROR: Image cannot be read." << endl;
        return 1;
    }

    auto loadEnd = chrono::high_resolution_clock::now();

    int imgH = gray.rows;
    int imgW = gray.cols;

    // Otsu
    Mat otsu = binarizeOtsu(gray);

    vector<DigitBox> otsuBoxes =
        findOtsuBoxes(otsu, imgH, imgW, 30);

    // Adaptive
    Mat adaptive = binarizeAdaptive(gray);

    vector<DigitBox> adaptiveBoxes =
        findAdaptiveBoxes(adaptive, 30);

    // Select method using the same priority as Python
    Mat selected;
    vector<DigitBox> boxes;
    string method;

    if (static_cast<int>(otsuBoxes.size()) == expected) {
        selected = otsu;
        boxes = otsuBoxes;
        method = "Otsu";
    }
    else if (
        static_cast<int>(adaptiveBoxes.size()) == expected
    ) {
        selected = adaptive;
        boxes = adaptiveBoxes;
        method = "Adaptive Thresholding";
    }
    else {
        cerr << "ERROR: Digit detection failed." << endl;
        cerr << "Otsu: " << otsuBoxes.size() << endl;
        cerr << "Adaptive: " << adaptiveBoxes.size() << endl;
        cerr << "Expected: " << expected << endl;
        return 1;
    }

    auto detectionEnd = chrono::high_resolution_clock::now();

    // Each digit is independent.
    // Serial executable runs this loop sequentially.
    // OpenMP executable runs this loop in parallel.

    auto digitStart = chrono::high_resolution_clock::now();
    vector<Mat> digitImages(expected);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < expected; ++i) {
        const DigitBox& b = boxes[i];

        Mat crop = selected(
            Rect(b.x, b.y, b.w, b.h)
        );

        digitImages[i] = digitToMNIST(crop);
    }

    auto digitEnd = chrono::high_resolution_clock::now();

    // Convert to float32 [0, 1]
    auto convertStart = chrono::high_resolution_clock::now();

    vector<float> output(
        expected * 784
    );

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < expected; ++i) {
        for (int y = 0; y < 28; ++y) {
            for (int x = 0; x < 28; ++x) {
                output[i * 784 + y * 28 + x] =
                    digitImages[i].at<uchar>(y, x) / 255.0f;
            }
        }
    }

    auto convertEnd = chrono::high_resolution_clock::now();
    auto saveStart = chrono::high_resolution_clock::now();

    if (!saveBinary(output, outputPath)) {
        cerr << "ERROR: Cannot save output." << endl;
        return 1;
    }

    auto saveEnd = chrono::high_resolution_clock::now();
    auto totalEnd = saveEnd;

    auto ms = [](auto start, auto end) {
        return chrono::duration<double, milli>(end - start).count();
    };

    cout << "{"
         << "\"method\":\"" << method << "\","
         << "\"digits\":" << expected << ","
         << "\"rows\":28,"
         << "\"cols\":28,"
         << "\"load_ms\":" << ms(totalStart, loadEnd) << ","
         << "\"detection_ms\":" << ms(loadEnd, detectionEnd) << ","
         << "\"digit_ms\":" << ms(digitStart, digitEnd) << ","
         << "\"conversion_ms\":" << ms(convertStart, convertEnd) << ","
         << "\"save_ms\":" << ms(saveStart, saveEnd) << ","
         << "\"elapsed_ms\":" << ms(totalStart, totalEnd)
         << "}" << endl;

    return 0;
}
