#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>

using namespace cv;
using namespace std;

int main() {
    Mat img = imread("resim.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cerr << "Goruntu yuklenemedi!" << endl;
        return -1;
    }

    // 1. Yatay (Gx) ve Dikey (Gy) gradyanları hesapla
    Mat gx, gy;
    Sobel(img, gx, CV_32F, 1, 0, 1);
    Sobel(img, gy, CV_32F, 0, 1, 1);

    // 2. Gradyan büyüklüğü (magnitude) ve açısını (angle: 0-180 derece) bul
    Mat mag, angle;
    cartToPolar(gx, gy, mag, angle, true);
    for (int y = 0; y < angle.rows; y++) {
        for (int x = 0; x < angle.cols; x++) {
            float a = angle.at<float>(y, x);
            if (a >= 180.0f) angle.at<float>(y, x) = a - 180.0f;
        }
    }

    // 3. 8x8 hücrelerde 9-seleli (her sele 20 derece) HOG hesapla ve çiz
    int cellSize = 8;
    int numBins = 9;
    float binWidth = 180.0f / numBins;

    Mat hogVis = Mat::zeros(img.size(), CV_8UC1);

    for (int cy = 0; cy + cellSize <= img.rows; cy += cellSize) {
        for (int cx = 0; cx + cellSize <= img.cols; cx += cellSize) {
            vector<float> hist(numBins, 0.0f);

            for (int y = cy; y < cy + cellSize; y++) {
                for (int x = cx; x < cx + cellSize; x++) {
                    float m = mag.at<float>(y, x);
                    float a = angle.at<float>(y, x);
                    int bin = min(static_cast<int>(a / binWidth), numBins - 1);
                    hist[bin] += m;
                }
            }

            // Hücre içi maksimum değeri bul (görselleştirme ölçeği için)
            float maxVal = 0.0f;
            for (float v : hist) maxVal = max(maxVal, v);
            if (maxVal < 1e-5f) continue;

            // Hücre merkezinden her selenin yönüne doğru çizgi çiz
            Point center(cx + cellSize / 2, cy + cellSize / 2);
            float maxLen = cellSize / 2.0f;

            for (int b = 0; b < numBins; b++) {
                float strength = hist[b] / maxVal;
                if (strength < 0.2f) continue; // Çok zayıf yönelimleri çizme

                float rad = (b * binWidth + binWidth / 2.0f) * CV_PI / 180.0f;
                int dx = static_cast<int>(cos(rad) * maxLen * strength);
                int dy = static_cast<int>(sin(rad) * maxLen * strength);

                int intensity = min(255, static_cast<int>(strength * 255));
                line(hogVis, Point(center.x - dx, center.y - dy),
                             Point(center.x + dx, center.y + dy),
                             Scalar(intensity), 1, LINE_AA);
            }
        }
    }

    imwrite("cikti_hog.png", hogVis);
    cout << "HOG oznitelik resmi 'cikti_hog.png' olarak kaydedildi!" << endl;
    return 0;
}
