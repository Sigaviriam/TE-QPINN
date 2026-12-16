@echo off
REM Activa el entorno y fuerza UTF-8 (los scripts imprimen caracteres como lambda o +-).
cd /d "%~dp0"
set PYTHONUTF8=1
call .venv\Scripts\activate.bat
echo Entorno TE-QPINN activo. Ejemplo:  python te_qpinn_1d.py --model pinn --epochs 2 --out prueba
cmd /k
