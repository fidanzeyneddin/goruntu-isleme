#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main() {
    // 1. Görüntüyü gri tonlamalı (tek kanallı) olarak yükle
    Mat img = imread("resim.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cerr << "Goruntu yuklenemedi! Dosya adini kontrol et." << endl;
        return -1;
    }

    int rows = img.rows;
    int cols = img.cols;

    int n = 7;          // Komşuluk boyutu (nxn - tek sayı olmalı: 3, 5, 7, 9...)
    int half = n / 2;

    Mat out = Mat::zeros(rows, cols, CV_8UC1);

    // 2. Her pikselin nxn komşuluğu için 8-seleli histogram oluştur
    for (int y = half; y < rows - half; y++) {
        for (int x = half; x < cols - half; x++) {
            int hist[8] = {0};

            // nxn komşuluğu tara ve ilgili selenin sayacını artır
            for (int wy = -half; wy <= half; wy++) {
                for (int wx = -half; wx <= half; wx++) {
                    uchar val = img.at<uchar>(y + wy, x + wx);
                    int bin_id = val / 32; // 0..255 -> 0..7 arası sele ID
                    hist[bin_id]++;
                }
            }

            // En yüksek değerli (en çok piksel içeren) sele ID'sini bul
            int best_bin = 0;
            int max_count = hist[0];
            for (int b = 1; b < 8; b++) {
                if (hist[b] > max_count) {
                    max_count = hist[b];
                    best_bin = b;
                }
            }

            // Sele ID'sini 32 ile çarpıp çıktı resme yaz (0, 32, 64, ..., 224)
            out.at<uchar>(y, x) = static_cast<uchar>(best_bin * 32);
        }
    }

    imwrite("cikti_hist_mode.png", out);
    cout << "Islem tamamlandi! 'cikti_hist_mode.png' kaydedildi." << endl;
    return 0;
}
