# AUTO-RESUME FNN: seguro de re-ejecutar; solo relanza si hay GPU, FNN no corre y no ha terminado
import os, subprocess, datetime
D = "/content/drive/MyDrive/TE-QPINN_2d_full"
from google.colab import drive
if not os.path.isdir("/content/drive/MyDrive"): drive.mount("/content/drive")
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)
gpu = sh("nvidia-smi -L").returncode == 0
running = sh("pgrep -f '[0]3_models_2d.py --model fnn'").returncode == 0
done = os.path.exists(f"{D}/fnn_pred.npz")
print(datetime.datetime.utcnow().strftime("%H:%M:%S UTC"), "gpu", gpu, "running", running, "done", done)
if gpu and not running and not done: print(sh("pip -q install pennylane==0.45.1").returncode); subprocess.Popen(f"cd {D} && nohup python -u 03_models_2d.py --model fnn --chunk 20000 --device cuda --resume --out {D} >> {D}/fnn.log 2>&1 &", shell=True); print("FNN relanzado con --resume")
print(sh(f"grep '^ep' {D}/fnn.log | tail -n 1").stdout)
