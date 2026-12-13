"""
Web Tabanlı Akıllı Yüz Tespit ve İzleme Paneli (Flask + OpenCV)
--------------------------------------------------------------
Kullanıcıların web tarayıcısı üzerinden kamerayı canlı izleyebileceği,
fotoğraftaki hedef yüzün tespitini ve eşleşme skorunu canlı takip edebileceği,
anlık fotoğraf kaydedebileceği modern arayüzlü web sunucusu.
"""

import os
import time
import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request, send_from_directory

app = Flask(__name__)

YUNET_MODEL = "models/face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "models/face_recognition_sface_2021dec.onnx"
REFERANS_FOTOGRAF = "benim_fotograf.jpg"
KAYIT_KLASORU = "kayitlar"
os.makedirs(KAYIT_KLASORU, exist_ok=True)

class WebKameraServisi:
    def __init__(self):
        self.kamera = None
        self.esik_degeri = 0.38
        self.hedef_bulundu = False
        self.son_benzerlik = 0.0
        self.toplam_yuz = 0
        self.fps = 0.0
        self._modelleri_yukle()
        self._referans_yuzu_isle()

    def _modelleri_yukle(self):
        self.detector = cv2.FaceDetectorYN.create(
            model=YUNET_MODEL,
            config="",
            input_size=(320, 320),
            score_threshold=0.6,
            nms_threshold=0.3
        )
        self.recognizer = cv2.FaceRecognizerSF.create(model=SFACE_MODEL, config="")

    def _referans_yuzu_isle(self):
        ref_img = cv2.imread(REFERANS_FOTOGRAF)
        h, w, _ = ref_img.shape
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(ref_img)
        if faces is not None and len(faces) > 0:
            en_buyuk = max(faces, key=lambda f: f[2] * f[3])
            aligned = self.recognizer.alignCrop(ref_img, en_buyuk)
            self.referans_feature = self.recognizer.feature(aligned)
        else:
            self.referans_feature = None

    def get_kamera(self):
        if self.kamera is None or not self.kamera.isOpened():
            self.kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.kamera.isOpened():
                self.kamera = cv2.VideoCapture(0)
            self.kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return self.kamera

    def frame_uret(self):
        cap = self.get_kamera()
        fps_sayac = 0
        t0 = time.time()

        while True:
            success, frame = cap.read()
            if not success or frame is None:
                time.sleep(0.05)
                continue

            fps_sayac += 1
            if fps_sayac % 5 == 0:
                t1 = time.time()
                self.fps = 5.0 / (t1 - t0) if (t1 - t0) > 0 else 30.0
                t0 = t1

            fh, fw, _ = frame.shape
            self.detector.setInputSize((fw, fh))
            _, faces = self.detector.detect(frame)

            self.hedef_bulundu = False
            self.son_benzerlik = 0.0

            if faces is not None:
                self.toplam_yuz = len(faces)
                for face in faces:
                    x, y, w, h = map(int, face[:4])
                    guven = face[14] if len(face) > 14 else 1.0
                    if guven < 0.5:
                        continue

                    benzerlik = 0.0
                    if self.referans_feature is not None:
                        try:
                            aligned = self.recognizer.alignCrop(frame, face)
                            live_feat = self.recognizer.feature(aligned)
                            benzerlik = float(self.recognizer.match(
                                self.referans_feature,
                                live_feat,
                                cv2.FaceRecognizerSF_FR_COSINE
                            ))
                        except Exception:
                            benzerlik = 0.0

                    yuzde = max(0.0, min(100.0, ((benzerlik + 0.1) / 0.8) * 100))

                    if benzerlik >= self.esik_degeri:
                        self.hedef_bulundu = True
                        self.son_benzerlik = benzerlik
                        renk = (0, 255, 120)  # Parlak Yeşil
                        cv2.rectangle(frame, (x, y), (x + w, y + h), renk, 3)
                        # Köşe detayları
                        k = 18
                        cv2.line(frame, (x, y), (x + k, y), (255, 255, 255), 4)
                        cv2.line(frame, (x, y), (x, y + k), (255, 255, 255), 4)
                        cv2.line(frame, (x + w, y + h), (x + w - k, y + h), (255, 255, 255), 4)
                        cv2.line(frame, (x + w, y + h), (x + w, y + h - k), (255, 255, 255), 4)

                        etiket = f"HEDEF KISI (%{yuzde:.1f})"
                        cv2.rectangle(frame, (x, y - 30), (x + w, y), (0, 180, 50), -1)
                        cv2.putText(frame, etiket, (x + 8, y - 8),
                                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                    else:
                        renk = (0, 140, 255)  # Turuncu
                        cv2.rectangle(frame, (x, y), (x + w, y + h), renk, 2)
                        etiket = f"Farkli Yuz (%{yuzde:.1f})"
                        cv2.rectangle(frame, (x, y - 26), (x + w, y), (0, 90, 190), -1)
                        cv2.putText(frame, etiket, (x + 6, y - 7),
                                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                self.toplam_yuz = 0

            # JPEG Kodla
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ret:
                continue

            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

servis = WebKameraServisi()

@app.route('/')
def ana_sayfa():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(servis.frame_uret(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/durum')
def api_durum():
    return jsonify({
        "hedef_bulundu": servis.hedef_bulundu,
        "benzerlik": round(servis.son_benzerlik, 3),
        "yuzde": round(max(0.0, min(100.0, ((servis.son_benzerlik + 0.1) / 0.8) * 100)), 1),
        "toplam_yuz": servis.toplam_yuz,
        "fps": round(servis.fps, 1),
        "esik": servis.esik_degeri
    })

@app.route('/api/esik_guncelle', methods=['POST'])
def api_esik_guncelle():
    veri = request.get_json()
    if veri and 'esik' in veri:
        servis.esik_degeri = float(veri['esik'])
        return jsonify({"durum": "ok", "yeni_esik": servis.esik_degeri})
    return jsonify({"durum": "hata"}), 400

@app.route('/api/fotograf_kaydet', methods=['POST'])
def api_fotograf_kaydet():
    cap = servis.get_kamera()
    ret, frame = cap.read()
    if ret and frame is not None:
        dosya_adi = f"web_yakalanan_{int(time.time())}.jpg"
        yol = os.path.join(KAYIT_KLASORU, dosya_adi)
        cv2.imwrite(yol, frame)
        return jsonify({"durum": "ok", "dosya": dosya_adi})
    return jsonify({"durum": "hata"}), 500

@app.route('/referans_resim')
def referans_resim():
    if os.path.exists("referans_yuz.jpg"):
        return send_from_directory(".", "referans_yuz.jpg")
    return send_from_directory(".", REFERANS_FOTOGRAF)

if __name__ == '__main__':
    print("[*] Web Arayüzü Başlatılıyor: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
