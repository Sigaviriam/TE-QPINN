#!/bin/sh
# QNN 1D, semillas 1 y 2 en secuencia (en paralelo superaron 6,5 GB y fueron OOM-killed).
cd "$(dirname "$0")"
PY="$HOME/Descargas/.venv/bin/python"
for s in 1 2; do
  echo "$(date) QNN semilla $s" >> log_1d_L3_seed$s.txt
  "$PY" -u te_qpinn_1d.py --model qnn --epochs 150 --layers 3 --seed $s --threads 8 --resume \
        --out results_1d_L3_seed$s >> log_1d_L3_seed$s.txt 2>&1 || echo "$(date) QNN semilla $s falló"
done
echo "$(date) QNN semillas terminadas"
