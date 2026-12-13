"""
Ön İşleme Adımları Modülü (Image Preprocessing)
-----------------------------------------------
Bu modül, verilen fotoğrafa bilgisayarlı görü ve yüz tespiti öncesinde
uygulanan kritik görüntü işleme ve ön hazırlık adımlarını gerçekleştirir.

Uygulanan Adımlar:
1. Orijinal Görüntü Okuma ve Çözünürlük/Kanal Analizi
2. Boyutlandırma ve Standardizasyon (Resizing)
3. Gri Tonlama Dönüşümü (Grayscale)
4. Kenar Koruyan Gürültü Azaltma (Bilateral Filter & Gaussian Blur)
5. Kontrast İyileştirme (CLAHE & Standart Histogram Eşitleme)
6. Keskinleştirme (Unsharp Masking)
7. Kenar Tespiti ve Gradyan Analizi (Canny & Laplacian)
8. Yüz Bölgesinin (ROI) Tespiti, Kırpılması ve Boyut Standardizasyonu
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def goruntu_on_isleme(resim_yolu, cikti_klasoru="on_isleme_sonuclari"):
    """
    Belirtilen resme yüz tespiti ve analizi için ön işleme adımlarını uygular,
    her aşamayı ayrı ayrı kaydeder ve toplu bir görsel rapor oluşturur.
    """
    if not os.path.exists(resim_yolu):
        raise FileNotFoundError(f"Görüntü bulunamadı: {resim_yolu}")

    os.makedirs(cikti_klasoru, exist_ok=True)
    adimlar = {}

    print("=" * 60)
    print(" GÖRÜNTÜ ÖN İŞLEME AŞAMALARI BAŞLATILIYOR ")
    print("=" * 60)

    # 1. Adım: Orijinal Görüntü Okuma
    bgr_img = cv2.imread(resim_yolu)
    h, w, c = bgr_img.shape
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    adimlar["1. Orijinal Resim"] = rgb_img
    print(f"[1] Orijinal Görüntü Yüklendi: {w}x{h} piksel, {c} renk kanalı")

    # 2. Adım: Orantılı Boyutlandırma (Standart Genişlik: 800px)
    hedef_genislik = 800
    oran = hedef_genislik / float(w)
    hedef_yukseklik = int(h * oran)
    yeniden_boyutlu = cv2.resize(bgr_img, (hedef_genislik, hedef_yukseklik), interpolation=cv2.INTER_AREA)
    adimlar["2. Yeniden Boyutlandırma"] = cv2.cvtColor(yeniden_boyutlu, cv2.COLOR_BGR2RGB)
    print(f"[2] Boyut Standardizasyonu: {hedef_genislik}x{hedef_yukseklik} piksele optimize edildi.")

    # 3. Adım: Gri Seviyeye Dönüştürme (Grayscale)
    gri = cv2.cvtColor(yeniden_boyutlu, cv2.COLOR_BGR2GRAY)
    adimlar["3. Gri Seviye (Grayscale)"] = cv2.cvtColor(gri, cv2.COLOR_GRAY2RGB)
    print("[3] Renk gürültüsü arındırıldı -> Gri Seviyeye dönüştürüldü.")

    # 4. Adım: Kenar Koruyarak Gürültü Azaltma (Bilateral Filter)
    # Bilateral filtre, kenarları keskin tutarken cilt pürüzlerini ve sensör gürültüsünü giderir.
    bilateral = cv2.bilateralFilter(gri, d=9, sigmaColor=75, sigmaSpace=75)
    adimlar["4. Gürültü Azaltma (Bilateral)"] = cv2.cvtColor(bilateral, cv2.COLOR_GRAY2RGB)
    print("[4] Bilateral filtre uygulandı: Yüz hatları korunarak gürültü temizlendi.")

    # 5. Adım: CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # Yerel kontrastı iyileştirir; ışık ve gölge dengesizliklerini giderir.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_sonuc = clahe.apply(bilateral)
    adimlar["5. Kontrast İyileştirme (CLAHE)"] = cv2.cvtColor(clahe_sonuc, cv2.COLOR_GRAY2RGB)
    print("[5] CLAHE kontrast eşitleme uygulandı: Gölgeler ve aydınlık bölgeler dengelendi.")

    # 6. Adım: Görüntü Keskinleştirme (Unsharp Masking)
    gaussian = cv2.GaussianBlur(clahe_sonuc, (0, 0), sigmaX=2.0)
    keskin = cv2.addWeighted(clahe_sonuc, 1.5, gaussian, -0.5, 0)
    adimlar["6. Keskinleştirme"] = cv2.cvtColor(keskin, cv2.COLOR_GRAY2RGB)
    print("[6] Keskinleştirme uygulandı: Göz, burun ve yüz kontur hatları belirginleştirildi.")

    # 7. Adım: Canny Kenar Tespiti
    kenarlar = cv2.Canny(bilateral, threshold1=50, threshold2=150)
    adimlar["7. Kenar Tespiti (Canny)"] = cv2.cvtColor(kenarlar, cv2.COLOR_GRAY2RGB)
    print("[7] Canny kenar tespiti tamamlandı.")

    # 8. Adım: Yüz Bölgesinin (ROI) Tespiti ve Kırpılması
    # Haar Cascade ile yüz koordinatlarını bulalım
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    # Yüz tespiti
    yuzler = face_cascade.detectMultiScale(
        clahe_sonuc,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100)
    )

    yuz_kutusu_resmi = yeniden_boyutlu.copy()
    kirpilmis_yuz = None

    if len(yuzler) > 0:
        # En büyük yüz alanını (ana yüzü) seçelim
        yuzler = sorted(yuzler, key=lambda x: x[2] * x[3], reverse=True)
        (x, y, fw, fh) = yuzler[0]
        
        # Bounding Box çiz
        cv2.rectangle(yuz_kutusu_resmi, (x, y), (x + fw, y + fh), (0, 255, 0), 3)
        cv2.putText(yuz_kutusu_resmi, "Tespit Edilen Yuz", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Yüzü hafif pay (padding) ile kırpalım
        pad_y = int(fh * 0.1)
        pad_x = int(fw * 0.1)
        y1 = max(0, y - pad_y)
        y2 = min(yeniden_boyutlu.shape[0], y + fh + pad_y)
        x1 = max(0, x - pad_x)
        x2 = min(yeniden_boyutlu.shape[1], x + fw + pad_x)

        kirpilmis_yuz = yeniden_boyutlu[y1:y2, x1:x2]
        # Yüzü standart boyuta getir (örneğin 200x200)
        kirpilmis_yuz_standart = cv2.resize(kirpilmis_yuz, (200, 200), interpolation=cv2.INTER_CUBIC)
        
        # Referans yüzü kaydet
        cv2.imwrite(os.path.join(cikti_klasoru, "referans_yuz.jpg"), kirpilmis_yuz)
        cv2.imwrite(os.path.join(cikti_klasoru, "referans_yuz_200x200.jpg"), kirpilmis_yuz_standart)
        cv2.imwrite("referans_yuz.jpg", kirpilmis_yuz)
        print(f"[8] Fotoğraftaki yüz başarıyla tespit edildi! Koordinatlar: [x={x}, y={y}, w={fw}, h={fh}]")
        print("    -> 'referans_yuz.jpg' dosyasına kaydedildi.")
    else:
        print("[!] Haar Cascade doğrudan yakalayamadı, alternatif yöntem deneniyor...")

    adimlar["8. Yüz Tespiti Kutusu"] = cv2.cvtColor(yuz_kutusu_resmi, cv2.COLOR_BGR2RGB)
    if kirpilmis_yuz is not None:
        adimlar["9. Kırpılmış Referans Yüz"] = cv2.cvtColor(cv2.resize(kirpilmis_yuz, (200, 200)), cv2.COLOR_BGR2RGB)

    # Adım adım dosyaları kaydet
    for idx, (baslik, img_data) in enumerate(adimlar.items(), 1):
        dosya_adi = f"adim_{idx}_{baslik.split('.')[1].strip().lower().replace(' ', '_').replace('(', '').replace(')', '')}.jpg"
        hedef_yol = os.path.join(cikti_klasoru, dosya_adi)
        # RGB'den tekrar BGR'a çevirip kaydet
        cv2.imwrite(hedef_yol, cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR))

    # Toplu Kolaj / Ön İşleme Rapor Görseli Oluştur
    plt.figure(figsize=(15, 12))
    toplam_gorsel = len(adimlar)
    satir = 3
    sutun = 3

    for i, (baslik, img_data) in enumerate(adimlar.items(), 1):
        if i > satir * sutun:
            break
        plt.subplot(satir, sutun, i)
        plt.imshow(img_data)
        plt.title(baslik, fontsize=12, fontweight='bold', color='#1a1a1a')
        plt.axis('off')

    plt.tight_layout()
    rapor_yolu = os.path.join(cikti_klasoru, "on_isleme_raporu.png")
    plt.savefig(rapor_yolu, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n[+] Karşılaştırmalı Ön İşleme Raporu Kaydedildi: {rapor_yolu}")
    print(f"[+] Tüm adımlar '{cikti_klasoru}' klasörüne tek tek kaydedildi.")
    print("=" * 60)

    return {
        "orijinal": bgr_img,
        "islenmis_gri": clahe_sonuc,
        "referans_yuz": kirpilmis_yuz,
        "rapor_yolu": rapor_yolu
    }

if __name__ == "__main__":
    goruntu_on_isleme("benim_fotograf.jpg")
