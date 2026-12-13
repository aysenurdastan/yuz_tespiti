"""
Gerçek Zamanlı Yüz Tespiti ve Tanıma Kamera Sistemi
---------------------------------------------------
Bu sistem:
1. 'benim_fotograf.jpg' dosyasındaki referans yüzü derin öğrenme (YuNet + SFace) ile analiz eder.
2. Web kamerası akışını açarak gerçek zamanlı yüz tespiti yapar.
3. Kameradaki yüzleri fotoğraftaki hedef kişiyle karşılaştırır (Embedding Cosine Similarity).
4. Hedef kişi algılandığında yeşil çerçeve ve benzerlik skoru ile bildirir.
5. Modern, yüksek kaliteli ve bilgilendirici bir arayüz (HUD) sunar.

Kısayollar:
- 'q' veya ESC : Çıkış
- 's'          : Anlık ekran görüntüsünü 'kayitlar/' klasörüne kaydet
- 'd'          : Bilgi detaylarını gizle / göster
- '+' / '-'    : Benzerlik eşik değerini artır / azalt
"""

import os
import sys
import time
import cv2
import numpy as np

# Model ve Dosya Yolları
YUNET_MODEL = "models/face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "models/face_recognition_sface_2021dec.onnx"
REFERANS_FOTOGRAF = "benim_fotograf.jpg"
KAYIT_KLASORU = "kayitlar"

# Eşik Değerleri (OpenCV SFace Cosine Threshold varsayılan: 0.363)
VARSAYILAN_ESIK = 0.380

class YuzKameraSistemi:
    def __init__(self, referans_resim_yolu=REFERANS_FOTOGRAF, kamera_id=0):
        self.kamera_id = kamera_id
        self.referans_yolu = referans_resim_yolu
        self.esik_degeri = VARSAYILAN_ESIK
        self.detay_goster = True
        self.referans_feature = None
        self.referans_onizleme = None
        
        os.makedirs(KAYIT_KLASORU, exist_ok=True)
        self._modelleri_yukle()
        self._referans_yuzu_isle()

    def _modelleri_yukle(self):
        """YuNet yüz tespiti ve SFace yüz tanıma modellerini başlatır."""
        print("[+] Yapay zeka modelleri yükleniyor...")
        if not os.path.exists(YUNET_MODEL) or not os.path.exists(SFACE_MODEL):
            raise FileNotFoundError(
                f"Modeller bulunamadı! Lütfen {YUNET_MODEL} ve {SFACE_MODEL} dosyalarının varlığından emin olun."
            )

        # YuNet Detector (Giriş boyutu kamera akışında güncellenecektir)
        self.detector = cv2.FaceDetectorYN.create(
            model=YUNET_MODEL,
            config="",
            input_size=(320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000
        )

        # SFace Recognizer
        self.recognizer = cv2.FaceRecognizerSF.create(
            model=SFACE_MODEL,
            config=""
        )
        print("[✓] Modeller başarıyla yüklendi (YuNet + SFace).")

    def _referans_yuzu_isle(self):
        """Fotoğraftaki yüzü tespit eder ve 128 boyutlu öznitelik (embedding) vektörünü çıkarır."""
        print(f"[+] Referans fotoğraf inceleniyor: {self.referans_yolu}")
        if not os.path.exists(self.referans_yolu):
            raise FileNotFoundError(f"Referans fotoğraf bulunamadı: {self.referans_yolu}")

        ref_img = cv2.imread(self.referans_yolu)
        if ref_img is None:
            raise ValueError("Referans fotoğraf okunamadı!")

        h, w, _ = ref_img.shape
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(ref_img)

        if faces is None or len(faces) == 0:
            raise RuntimeError(
                "Fotoğrafta yüz tespit edilemedi! Lütfen yüzün net göründüğü bir fotoğraf kullanın."
            )

        # En büyük yüzü seç (birden fazla yüz varsa merkezdeki/büyük olanı)
        en_buyuk_yuz = max(faces, key=lambda f: f[2] * f[3])
        
        # Yüzü hizala ve embedding çıkar
        aligned_face = self.recognizer.alignCrop(ref_img, en_buyuk_yuz)
        self.referans_feature = self.recognizer.feature(aligned_face)

        # Arayüzde sağ üstte göstermek için küçük önizleme hazırla
        rx, ry, rw, rh = map(int, en_buyuk_yuz[:4])
        # Hafif pay ekle
        pad = int(min(rw, rh) * 0.15)
        y1 = max(0, ry - pad)
        y2 = min(h, ry + rh + pad)
        x1 = max(0, rx - pad)
        x2 = min(w, rx + rw + pad)
        kirpilmis = ref_img[y1:y2, x1:x2]
        self.referans_onizleme = cv2.resize(kirpilmis, (100, 100), interpolation=cv2.INTER_AREA)

        print("[✓] Referans yüz başarıyla vektörleştirildi.")
        print(f"    - Yüz Boyutu: {rw}x{rh} px")
        print(f"    - Öznitelik Boyutu: {self.referans_feature.shape}")

    def _modern_kutu_ciz(self, frame, x, y, w, h, renk, kalinlik=2, kose_uzunlugu=18):
        """Yüzün etrafına şık köşe parantezli modern yapay zeka çerçevesi çizer."""
        # İnce çerçeve
        cv2.rectangle(frame, (x, y), (x + w, y + h), renk, 1)

        # Sol üst köşe
        cv2.line(frame, (x, y), (x + kose_uzunlugu, y), renk, kalinlik + 1)
        cv2.line(frame, (x, y), (x, y + kose_uzunlugu), renk, kalinlik + 1)

        # Sağ üst köşe
        cv2.line(frame, (x + w, y), (x + w - kose_uzunlugu, y), renk, kalinlik + 1)
        cv2.line(frame, (x + w, y), (x + w, y + kose_uzunlugu), renk, kalinlik + 1)

        # Sol alt köşe
        cv2.line(frame, (x, y + h), (x + kose_uzunlugu, y + h), renk, kalinlik + 1)
        cv2.line(frame, (x, y + h), (x, y + h - kose_uzunlugu), renk, kalinlik + 1)

        # Sağ alt köşe
        cv2.line(frame, (x + w, y + h), (x + w - kose_uzunlugu, y + h), renk, kalinlik + 1)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - kose_uzunlugu), renk, kalinlik + 1)

    def _etiket_kutusu_ciz(self, frame, x, y, metin, renk_arkaplan, metin_renk=(255, 255, 255)):
        """Yüzün üst kısmına yarı saydam şık etiket kutusu ekler."""
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.55
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(metin, font, font_scale, thickness)

        kutu_y1 = max(0, y - th - 14)
        kutu_y2 = y
        kutu_x1 = max(0, x)
        kutu_x2 = min(frame.shape[1], x + tw + 14)

        overlay = frame.copy()
        cv2.rectangle(overlay, (kutu_x1, kutu_y1), (kutu_x2, kutu_y2), renk_arkaplan, -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        cv2.putText(
            frame,
            metin,
            (kutu_x1 + 7, kutu_y2 - 6),
            font,
            font_scale,
            metin_renk,
            thickness,
            cv2.LINE_AA
        )

    def baslat(self):
        """Kamera akışını başlatır ve canlı tespiti yürütür."""
        print(f"\n[+] Kamera başlatılıyor (ID: {self.kamera_id})...")
        cap = cv2.VideoCapture(self.kamera_id, cv2.CAP_DSHOW)
        
        if not cap.isOpened():
            # CAP_DSHOW olmadan tekrar dene
            cap = cv2.VideoCapture(self.kamera_id)

        if not cap.isOpened():
            print(f"[!] HATA: Kamera {self.kamera_id} açılamadı!")
            return False

        # Kamera çözünürlüğünü 1280x720 olarak ayarlamaya çalış
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        pencere_adi = "Akilli Yuz Tespit ve Dogrulama Sistemi"
        cv2.namedWindow(pencere_adi, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(pencere_adi, 1024, 640)

        fps_zaman = time.time()
        fps = 0.0
        cerceve_sayaci = 0

        print("=" * 60)
        print(" KAMERA SİSTEMİ AKTİF ")
        print(" Çıkış için 'Q', Fotoğraf çekmek için 'S', Detay için 'D' basın ")
        print("=" * 60)

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[!] Kamera görüntüsü alınamadı!")
                break

            cerceve_sayaci += 1
            if cerceve_sayaci % 5 == 0:
                simdi = time.time()
                gecen = simdi - fps_zaman
                if gecen > 0:
                    fps = 5.0 / gecen
                fps_zaman = simdi

            fh, fw, _ = frame.shape
            self.detector.setInputSize((fw, fh))
            _, faces = self.detector.detect(frame)

            hedef_bulundu = False
            toplam_yuz = 0

            if faces is not None:
                toplam_yuz = len(faces)
                for face in faces:
                    x, y, w, h = map(int, face[:4])
                    guven = face[14] if len(face) > 14 else 1.0

                    if guven < 0.5:
                        continue

                    # Yüzü hizala ve embedding çıkar
                    try:
                        aligned = self.recognizer.alignCrop(frame, face)
                        live_feature = self.recognizer.feature(aligned)
                        
                        # Kosinüs benzerliğini hesapla
                        benzerlik = self.recognizer.match(
                            self.referans_feature,
                            live_feature,
                            cv2.FaceRecognizerSF_FR_COSINE
                        )
                    except Exception:
                        benzerlik = 0.0

                    # Benzerliği 0-100% ölçeğine görsel normalize et
                    # 0.363 eşik ~ %60 kabul edilir, 0.70+ ~ %95+
                    yuzde = max(0.0, min(100.0, ((benzerlik + 0.1) / 0.8) * 100))

                    if benzerlik >= self.esik_degeri:
                        # EŞLEŞEN HEDEF KİŞİ
                        hedef_bulundu = True
                        renk = (0, 255, 100)  # Parlak Yeşil
                        metin = f"HEDEF KISI: %{yuzde:.1f} ({benzerlik:.2f})"
                        self._modern_kutu_ciz(frame, x, y, w, h, renk, kalinlik=3)
                        self._etiket_kutusu_ciz(frame, x, y, metin, (0, 160, 50))
                    else:
                        # FARKLI / BİLİNMEYEN KİŞİ
                        renk = (0, 140, 255)  # Canlı Turuncu
                        metin = f"Bilinmeyen Kisi (%{yuzde:.1f})"
                        self._modern_kutu_ciz(frame, x, y, w, h, renk, kalinlik=2)
                        self._etiket_kutusu_ciz(frame, x, y, metin, (0, 90, 180))

            # HUD / Bilgi Paneli Çizimi
            if self.detay_goster:
                # Üst Bilgi Barı (Yarı Saydam)
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (fw, 60), (20, 20, 25), -1)
                cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

                durum_metni = "HEDEF KISI ALGISI: AKTIF" if hedef_bulundu else "HEDEF KISI ARANIYOR..."
                durum_renk = (0, 255, 120) if hedef_bulundu else (200, 200, 200)

                cv2.putText(frame, "AI YUZ TESPIT SISTEMI", (20, 26),
                            cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, f"Durum: {durum_metni} | FPS: {fps:.1f} | Yuz Sayisi: {toplam_yuz}", (20, 48),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, durum_renk, 1, cv2.LINE_AA)

                # Sağ Üst: Hedef Fotoğraf Önizlemesi (Picture-in-Picture)
                if self.referans_onizleme is not None:
                    onizleme_h, onizleme_w, _ = self.referans_onizleme.shape
                    px = fw - onizleme_w - 20
                    py = 75
                    
                    # Önizleme arkaplan kartı
                    cv2.rectangle(frame, (px - 4, py - 20), (px + onizleme_w + 4, py + onizleme_h + 4), (30, 30, 35), -1)
                    cv2.putText(frame, "Hedef Yuz", (px, py - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
                    
                    # Çerçeve rengi: Hedef bulunduysa yeşil, değilse gri
                    kenar_renk = (0, 255, 100) if hedef_bulundu else (120, 120, 120)
                    cv2.rectangle(frame, (px - 2, py - 2), (px + onizleme_w + 2, py + onizleme_h + 2), kenar_renk, 2)
                    frame[py:py + onizleme_h, px:px + onizleme_w] = self.referans_onizleme

                # Alt Bilgi Barı (Kısayollar)
                alt_y1 = fh - 32
                cv2.rectangle(overlay, (0, alt_y1), (fw, fh), (15, 15, 20), -1)
                cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
                kisayol_bilgi = f"[Q/ESC: Cikis]  [S: Kareyi Kaydet]  [D: HUD Gizle]  [+/-: Esik ({self.esik_degeri:.2f})]"
                cv2.putText(frame, kisayol_bilgi, (20, fh - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

            cv2.imshow(pencere_adi, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                print("[*] Kullanıcı çıkış yaptı.")
                break
            elif key == ord('s'):
                dosya_adi = os.path.join(KAYIT_KLASORU, f"yakalanan_{int(time.time())}.jpg")
                cv2.imwrite(dosya_adi, frame)
                print(f"[✓] Ekran görüntüsü kaydedildi: {dosya_adi}")
            elif key == ord('d'):
                self.detay_goster = not self.detay_goster
            elif key == ord('+') or key == ord('='):
                self.esik_degeri = min(0.80, self.esik_degeri + 0.02)
                print(f"[i] Yeni benzerlik eşik değeri: {self.esik_degeri:.2f}")
            elif key == ord('-') or key == ord('_'):
                self.esik_degeri = max(0.20, self.esik_degeri - 0.02)
                print(f"[i] Yeni benzerlik eşik değeri: {self.esik_degeri:.2f}")

        cap.release()
        cv2.destroyAllWindows()
        print("[✓] Kamera sistemi kapatıldı.")
        return True

if __name__ == "__main__":
    kamera = YuzKameraSistemi()
    kamera.baslat()
