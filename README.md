# Yapay Zeka Destekli Yüz Tespit ve Doğrulama Sistemi

Bu proje, verilen referans fotoğrafa (`benim_fotograf.jpg`) kapsamlı bilgisayarlı görü ve dijital görüntü ön işleme adımlarını uygular; ardından web kamerasından gerçek zamanlı görüntü alarak fotoğraftaki kişiyi derin öğrenme algoritmalarıyla (YuNet ve SFace) tespit edip doğrular.

---

## 1. Fotoğraf Ön İşleme Aşamaları (Image Preprocessing)

Fotoğraf, yüz tespit algoritmalarının en yüksek doğruluk ve performansta çalışması için şu 8 temel filtre ve işlemden geçirilmiştir:

1. **Orijinal Görüntü Analizi:** Çözünürlük, en-boy oranı ve 3 kanallı BGR renk uzayı incelendi.
2. **Boyut Standardizasyonu (Resizing):** Orantı korunarak genişlik optimize edildi, işlem yükü dengelendi.
3. **Gri Seviyeye Dönüştürme (Grayscale):** Renk gürültüsünden arındırılarak ışık yoğunluğu ve yüz konturlarına odaklanıldı.
4. **Bilateral Filtreleme (Denoising):** Standart bulanıklaştırmanın aksine, yüz hatları ve kenarlar keskin bırakılarak ten üzerindeki mikro gürültüler temizlendi.
5. **CLAHE Kontrast Dengeleme:** Bölgesel aydınlatma ve gölgeler dengelenerek yüzün gölgede kalan detayları açığa çıkarıldı.
6. **Keskinleştirme (Unsharp Masking):** Göz, kaş, burun ve dudak konturları öne çıkarıldı.
7. **Canny Kenar Tespiti:** Yüz sınırları ve yapısal çizgiler haritalandırıldı.
8. **Yüz Alanı Tespiti ve Kırpma (ROI Extraction):** Fotoğraftaki yüz koordinatları yakalanarak `referans_yuz.jpg` olarak ayrıştırıldı.

> **Görsel Rapor:** Tüm bu adımların karşılaştırmalı görseline `on_isleme_sonuclari/on_isleme_raporu.png` dosyasından ulaşabilirsiniz.

---

## 2. Kamera Sistemi Özellikleri

- **Tespit Modeli (Detection):** YuNet ONNX (Hafif, ultra hızlı, çoklu açı ve ölçekte yüz tespiti).
- **Tanıma & Eşleştirme (Recognition):** SFace ONNX (128 boyutlu yüz öznitelik vektörü).
- **Metrik:** Kosinüs Benzerliği (Cosine Similarity).
- **Gerçek Zamanlı Geri Bildirim:**
  - **Hedef Kişi Algılandığında:** Yeşil çerçeve, eşleşme yüzdesi (örn. `%88.4`) ve "HEDEF KİŞİ" etiketi.
  - **Farklı / Bilinmeyen Kişi:** Turuncu çerçeve ve "Bilinmeyen Kişi" etiketi.
  - **Canlı HUD:** FPS sayacı, tespit edilen yüz sayısı, hedef yüzün önizleme kartı.

---

## 3. Çalıştırma Yöntemleri

### Yöntem A: Masaüstü OpenCV Penceresi
Masaüstü penceresi üzerinden doğrudan çalıştırmak için:
```bash
python kamera_sistemi.py
```
*(Veya klasördeki `baslat_kamera.bat` dosyasına çift tıklayın)*

**Kısayollar:**
- `Q` veya `ESC`: Sistemden çıkış
- `S`: O anki kareyi `kayitlar/` klasörüne kaydeder
- `D`: Ekrandaki bilgi yazılarını gizler / açar
- `+` / `-`: Benzerlik eşik değerini hassaslaştırır veya esnetir

---

### Yöntem B: Web Tabanlı Modern Kontrol Paneli
Tarayıcınız üzerinden cam efektli modern bir arayüzle kamerayı izlemek ve yönetmek için:
```bash
python web_kamera_sistemi.py
```
*(Veya klasördeki `baslat_web_arayuz.bat` dosyasına çift tıklayın)*

Tarayıcınızda otomatik olarak açılır: **http://localhost:5000**
- Canlı video akışı
- Hedef kişi eşleşme animasyonu ve rozetler
- Canlı benzerlik çubuğu ve eşik ayar kaydırıcısı
- Tek tıkla fotoğraf yakalama
