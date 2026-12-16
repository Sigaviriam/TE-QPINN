@echo off
REM Version Windows de run_seeds_1d.sh: PINN y FNN 1D, semillas 1 y 2 (en secuencia).
cd /d "%~dp0"
set PYTHONUTF8=1
set PY=.venv\Scripts\python.exe
for %%s in (1 2) do (
  %PY% -u te_qpinn_1d.py --model pinn --epochs 150 --layers 3 --seed %%s --resume --out results_1d_L3_seed%%s >> log_1d_L3_seed%%s.txt 2>&1
  %PY% -u te_qpinn_1d.py --model fnn --epochs 150 --layers 3 --seed %%s --resume --out results_1d_L3_seed%%s >> log_1d_L3_seed%%s.txt 2>&1
)
echo Semillas PINN/FNN terminadas
