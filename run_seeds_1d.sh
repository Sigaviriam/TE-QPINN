#!/bin/sh
# Waits for the 2D FNN run (teq-fnn) to finish, then trains the 1D models with seeds 1 and 2
# (same configuration as results_1d_L3, which is seed 0), both in parallel with 4 threads each.
# Safe to re-run: --resume continues from each model's checkpoint.
cd "$(dirname "$0")"
PY="$HOME/Descargas/.venv/bin/python"
while systemctl --user is-active -q teq-fnn; do sleep 60; done
if [ ! -f results_2d_full/fnn_pred.npz ]; then
  echo "$(date) teq-fnn se detuvo sin terminar (no hay fnn_pred.npz); no se lanzan las semillas"; exit 1
fi
echo "$(date) FNN terminado; empiezan semillas 1D"
for s in 1 2; do
  "$PY" -u te_qpinn_1d.py --model all --epochs 150 --layers 3 --seed $s --threads 4 --resume \
        --out results_1d_L3_seed$s >> log_1d_L3_seed$s.txt 2>&1 &
done
wait
echo "$(date) semillas 1D terminadas"
