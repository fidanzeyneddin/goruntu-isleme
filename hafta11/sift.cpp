#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <iostream>
#include <vector>

using namespace cv;
using namespace std;

int main() {
    Mat img = imread("resim.jpg");
    if (img.empty()) {
        cerr << "Goruntu yuklenemedi!" << endl;
        return -1;
    }

    Mat gray;
    cvtColor(img, gray, COLOR_BGR2GRAY);

    // SIFT nesnesi oluştur (varsayılan parametrelerle)
    Ptr<SIFT> sift = SIFT::create();

    vector<KeyPoint> keypoints;
    Mat descriptors;
    sift->detectAndCompute(gray, noArray(), keypoints, descriptors);

    cout << "Bulunan SIFT anahtar nokta sayisi: " << keypoints.size() << endl;
    cout << "Descriptor boyutu: " << descriptors.rows << " x " << descriptors.cols << endl;

    // Ölçek ve yönelim bilgisiyle birlikte görselleştir
    Mat out;
    drawKeypoints(img, keypoints, out, Scalar::all(-1), DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

    imwrite("cikti_sift.png", out);
    cout << "SIFT resmi 'cikti_sift.png' olarak kaydedildi!" << endl;
    return 0;
}
