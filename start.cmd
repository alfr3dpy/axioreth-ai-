@echo off
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 goto fail
if not exist .venv\Scripts\python.exe python -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
.venv\Scripts\python.exe engine.py
if errorlevel 1 goto fail
start "" "%~dp0index.html"
echo market.json dosyasini panelden secin.
pause
exit /b 0
:fail
echo Kurulum veya analiz basarisiz. Yukaridaki hata kaydini kontrol edin.
pause
exit /b 1
