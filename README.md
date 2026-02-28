# Endüstriyel Akıllı Fan Kontrol Sistemi

Hava kalitesi sensör verilerine dayalı olarak fan hızını otomatik belirleyen makine öğrenmesi tabanlı web uygulaması.

## Proje Amacı

Kapalı ve yarı kapalı endüstriyel ortamlarda hava kalitesine göre fanın:
- Kapalı
- Düşük Hız
- Yüksek Hız
seviyelerinden hangisinde çalışacağına otomatik karar veren bir sistem geliştirilmiştir.

## Kullanılan Teknolojiler
- Python
- Pandas / NumPy
- Scikit-learn
- Random Forest Classifier
- Joblib
- Flask

## Veri Seti
AirQualityUCI veri seti kullanılmıştır.

## Model
Random Forest Classifier
- n_estimators = 200
- class_weight = balanced
- Stratified Train/Test Split
- 5-Fold Cross Validation
- Accuracy: %92

## Çalıştırma
1) Kurulum:
pip install -r requirements.txt

2) Web uygulamasını başlat:
python src/app.py

3) Tarayıcıdan aç:
http://127.0.0.1:5000

