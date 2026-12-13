# Yapay Zeka Destekli Yüz Tespit ve Doğrulama Sistemi

Bu proje, verilen referans fotoğrafa (`fotograf.jpg`) bilgisayarlı görü ve dijital görüntü ön işleme adımlarını uygular; ardından web kamerasından gerçek zamanlı görüntü alarak fotoğraftaki kişiyi derin öğrenme modelleriyle (YuNet ve SFace) tespit edip doğrular.

---

## Kullanılan Teknolojiler

* **Dil:** Python 3.11
* **Görüntü İşleme ve Derin Öğrenme:** OpenCV, YuNet (ONNX), SFace (ONNX)
* **Web Arayüzü:** Flask, HTML/CSS/JavaScript
* **Veri ve Görselleştirme:** NumPy, Matplotlib

---

## Proje Yapısı

```text
yuz_tespiti/
├── models/
│   └── face_detection_yunet_2023mar.onnx   # Yüz tespit modeli
├── templates/
│   └── index.html                          # Web kontrol paneli arayüzü
├── on_isleme.py                            # 8 adımlı görüntü ön işleme modülü
├── kamera_sistemi.py                       # Masaüstü (OpenCV) canlı tespit uygulaması
├── web_kamera_sistemi.py                   # Flask tabanlı web izleme paneli
├── baslat_kamera.bat                       # Masaüstü uygulaması hızlı başlatıcı (Windows)
├── baslat_web_arayuz.bat                   # Web arayüzü hızlı başlatıcı (Windows)
└── README.md
```

---

## 1. Fotoğraf Ön İşleme Aşamaları (Image Preprocessing)

`on_isleme.py` modülü, referans fotoğrafa şu 8 temel filtre ve işlemi uygular:

1. **Orijinal Görüntü Analizi:** Çözünürlük, en-boy oranı ve 3 kanallı BGR renk uzayı incelenir.
2. **Boyut Standardizasyonu (Resizing):** Orantı korunarak genişlik optimize edilir, işlem yükü dengelenir.
3. **Gri Seviyeye Dönüştürme (Grayscale):** Renk gürültüsünden arındırılarak ışık yoğunluğu ve yüz konturlarına odaklanılır.
4. **Bilateral Filtreleme (Denoising):** Yüz hatları ve kenarlar keskin bırakılarak mikro gürültüler temizlenir.
5. **CLAHE Kontrast Dengeleme:** Bölgesel aydınlatma ve gölgeler dengelenerek gölgede kalan detaylar açığa çıkarılır.
6. **Keskinleştirme (Unsharp Masking):** Göz, kaş, burun ve dudak konturları öne çıkarılır.
7. **Canny Kenar Tespiti:** Yüz sınırları ve yapısal çizgiler haritalandırılır.
8. **Yüz Alanı Tespiti ve Kırpma (ROI Extraction):** Fotoğraftaki yüz koordinatları yakalanarak `referans_yuz.jpg` olarak ayrıştırılır.

> **Not:** `on_isleme.py` çalıştırıldığında tüm aşamaların karşılaştırmalı görsel raporu otomatik olarak `on_isleme_sonuclari/on_isleme_raporu.png` konumunda oluşturulur.

---

## 2. Kamera Sistemi Özellikleri

* **Tespit Modeli (Detection):** YuNet ONNX (Hafif, hızlı, çoklu açı ve ölçekte yüz tespiti).
* **Tanıma ve Eşleştirme (Recognition):** SFace ONNX (128 boyutlu yüz öznitelik vektörü).
* **Metrik:** Kosinüs Benzerliği (Cosine Similarity).
* **Gerçek Zamanlı Geri Bildirim:**
  * **Hedef Kişi Algılandığında:** Yeşil çerçeve, eşleşme yüzdesi ve `HEDEF KİŞİ` etiketi.
  * **Farklı / Bilinmeyen Kişi:** Turuncu çerçeve ve `Bilinmeyen Kişi` etiketi.
  * **Canlı HUD:** FPS sayacı, tespit edilen yüz sayısı ve hedef yüz önizleme kartı.

---

## 3. Kurulum ve Hazırlık

Projeyi bilgisayarınızda çalıştırmadan önce aşağıdaki adımları tamamlayın:

1. **Gerekli Kütüphaneleri Kurun:**
   ```bash
   pip install opencv-python numpy flask matplotlib
   ```

2. **Referans Fotoğraf Ekleyin:**
   Yüzünüzün net göründüğü bir fotoğrafı projenin ana klasörüne **`benim_fotograf.jpg`** adıyla ekleyin. *(Kişisel gizlilik nedeniyle repoda örnek fotoğraf bulunmamaktadır.)*

3. **SFace Modelini İndirin:**
   Dosya boyutu sınırı nedeniyle repoya eklenmeyen **`face_recognition_sface_2021dec.onnx`** modelini [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) üzerinden indirip **`models/`** klasörünün içine yerleştirin. *(YuNet tespit modeli depoda hazır olarak bulunmaktadır.)*

---

## 4. Çalıştırma Yöntemleri

### Ön İşleme Raporunu Oluşturma (İsteğe Bağlı)
Referans fotoğrafın ön işleme aşamalarını görmek ve `referans_yuz.jpg` dosyasını üretmek için:
```bash
python on_isleme.py
```

### Yöntem A: Masaüstü OpenCV Penceresi
```bash
python kamera_sistemi.py
```
*(Windows kullanıcıları doğrudan `baslat_kamera.bat` dosyasına çift tıklayabilir.)*

**Kısayollar:**
* `Q` veya `ESC`: Sistemden çıkış
* `S`: Anlık kareyi `kayitlar/` klasörüne kaydeder
* `D`: Ekrandaki bilgi panelini (HUD) gizler / gösterir
* `+` / `-`: Benzerlik eşik değerini artırır veya azaltır

### Yöntem B: Web Tabanlı Kontrol Paneli
```bash
python web_kamera_sistemi.py
```
*(Windows kullanıcıları doğrudan `baslat_web_arayuz.bat` dosyasına çift tıklayabilir.)*

Tarayıcınızda şu adresi açın: **http://localhost:5000**
* Canlı video akışı
* Hedef kişi eşleşme durumu ve canlı benzerlik skoru
* Anlık eşik değeri (threshold) ayar kaydırıcısı
* Tek tıkla fotoğraf yakalama
