@echo off
setlocal
cd /d "%~dp0"
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
py -m PyInstaller --noconfirm --clean --onefile --windowed --name SprocketFixer --collect-all cv2 --collect-all PIL --hidden-import=tkinter --hidden-import=tkinter.ttk --hidden-import=tkinter.filedialog --hidden-import=tkinter.messagebox main.py
if errorlevel 1 (
  echo Build failed.
  pause
  exit /b 1
)
echo Build complete: dist\SprocketFixer.exe
pause
