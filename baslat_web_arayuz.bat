@echo off
chcp 65001 >nul
echo ========================================================
echo   FaceGuard Web Kontrol Paneli Baslatiliyor...
echo ========================================================
echo.
echo Tarayici 2 saniye icinde acilacaktir: http://localhost:5000
timeout /t 2 /nobreak >nul
start http://localhost:5000
python web_kamera_sistemi.py
pause
