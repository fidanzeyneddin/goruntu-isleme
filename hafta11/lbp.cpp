#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main() {
    // 1. Görüntüyü gri tonlamalı olarak yükle
    Mat img = imread("resim.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cerr << "Goruntu yuklenemedi! Dosya adini kontrol et." << endl;
        return -1;
    }

    int rows = img.rows;
    int cols = img.cols;

    Mat lbp = Mat::zeros(rows, cols, CV_8UC1);

    // 2. Her piksel için 3x3 LBP hesapla (kenar pikseller hariç)
    for (int y = 1; y < rows - 1; y++) {
        for (int x = 1; x < cols - 1; x++) {
            uchar center = img.at<uchar>(y, x);
            uchar code = 0;

            // Sol üstten başlayarak saat yönünde 8 komşuyu karşılaştır
            code |= (img.at<uchar>(y - 1, x - 1) >= center) << 7; // Sol üst
            code |= (img.at<uchar>(y - 1, x    ) >= center) << 6; // Üst
            code |= (img.at<uchar>(y - 1, x + 1) >= center) << 5; // Sağ üst
            code |= (img.at<uchar>(y,     x + 1) >= center) << 4; // Sağ
            code |= (img.at<uchar>(y + 1, x + 1) >= center) << 3; // Sağ alt
            code |= (img.at<uchar>(y + 1, x    ) >= center) << 2; // Alt
            code |= (img.at<uchar>(y + 1, x - 1) >= center) << 1; // Sol alt
            code |= (img.at<uchar>(y,     x - 1) >= center) << 0; // Sol

            lbp.at<uchar>(y, x) = code;
        }
    }

    imwrite("cikti_lbp.png", lbp);
    cout << "LBP oznitelik resmi 'cikti_lbp.png' olarak kaydedildi!" << endl;
    return 0;
}
