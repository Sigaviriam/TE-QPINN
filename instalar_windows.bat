@echo off
REM Crea el entorno .venv en esta carpeta e instala las dependencias (solo CPU).
REM Requiere Python 3.14 de python.org (marcar "Add python.exe to PATH" al instalar).
cd /d "%~dp0"
py -3.14 -m venv .venv || python -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu || goto :error
echo.
echo Listo. Para usarlo, abre una consola aqui y ejecuta:  activar.bat
pause
exit /b 0
:error
echo Fallo la instalacion. Revisa el mensaje de arriba.
pause
exit /b 1
