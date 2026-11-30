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

    // En fazla 500 anahtar nokta bulacak ORB nesnesi
    Ptr<ORB> orb = ORB::create(500);

    vector<KeyPoint> keypoints;
    Mat descriptors;
    orb->detectAndCompute(gray, noArray(), keypoints, descriptors);

    cout << "Bulunan ORB anahtar nokta sayisi: " << keypoints.size() << endl;
    cout << "Descriptor boyutu: " << descriptors.rows << " x " << descriptors.cols << endl;

    Mat out;
    drawKeypoints(img, keypoints, out, Scalar(0, 255, 0), DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

    imwrite("cikti_orb.png", out);
    cout << "ORB resmi 'cikti_orb.png' olarak kaydedildi!" << endl;
    return 0;
}
