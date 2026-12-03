@echo off
echo === Compilando ProCam.exe portatil (v1.4) ===
cd /d "%~dp0"
".venv\Scripts\pyinstaller.exe" --noconfirm --clean --onefile --windowed ^
  --name ProCam ^
  --icon "procam.ico" ^
  --add-data "procam.ico;." ^
  --hidden-import pystray._win32 ^
  --collect-data customtkinter ^
  --collect-all pyvirtualcam ^
  --collect-all cv2_enumerate_cameras ^
  --distpath "dist" ^
  --workpath "build" ^
  --specpath "build" ^
  "procam.py"

if %ERRORLEVEL% EQU 0 (
  echo.
  echo Build concluido com sucesso em: dist\ProCam.exe
) else (
  echo.
  echo Falha no build!
)
pause
