# Estudio de reproducibilidad de TE-QPINN

Réplica de Tran et al., *Quantum-Assisted Trainable-Embedding PINNs for Parabolic PDEs* (arXiv:2602.14596) en 1D y 2D, con una extensión a Qiskit (shots, ruido IBM simulado y mitigación).

Simón Gaviria · Computación Cuántica · Universidad Nacional · diciembre de 2026

- Resultados y conclusiones: [INFORME_TE-QPINN.pdf](INFORME_TE-QPINN.pdf) (fuente: [INFORME_TE-QPINN.md](INFORME_TE-QPINN.md)).
- Presentación (16 diapositivas): [presentacion/Presentacion_TE-QPINN.pdf](presentacion/Presentacion_TE-QPINN.pdf).
- Guía para presentar el estudio, diapositiva por diapositiva: [presentacion/GUIA_presentacion.pdf](presentacion/GUIA_presentacion.pdf) (también en `.docx` y `.md`).
- Detalle técnico y supuestos: [README_1d.md](README_1d.md) y [README_2d.md](README_2d.md).

Los resultados ya están en el repositorio (carpetas `results_*`, con checkpoints `.pt`, predicciones `.npz`, figuras y `summary_*.json`). No hace falta volver a entrenar para ver las figuras o las tablas.

## Instalación en Windows

1. Instala **Python 3.14** desde [python.org](https://www.python.org/downloads/). En el instalador, marca "Add python.exe to PATH".
2. Clona el repositorio, o descárgalo como ZIP desde GitHub (botón *Code* → *Download ZIP*) y extráelo.
3. Haz doble clic en `instalar_windows.bat`. Crea el entorno `.venv` en la carpeta e instala las dependencias (PyTorch solo CPU, ~1 GB de descarga).
4. Haz doble clic en `activar.bat`. Abre una consola con el entorno activo y UTF-8 activado (`PYTHONUTF8=1`).

Prueba rápida (unos segundos):

```
python te_qpinn_1d.py --model pinn --epochs 2 --out prueba
```

Si usas PowerShell en lugar de `activar.bat`: `.venv\Scripts\Activate.ps1` y después `$env:PYTHONUTF8=1`.

## Instalación en Linux o macOS

```
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Qué hace cada archivo

| Archivo | Qué hace |
| --- | --- |
| `te_qpinn_1d.py` | Caso 1D: PINN, FNN-TE-QPINN y QNN-TE-QPINN; entrenamiento L-BFGS, referencia RK45, métricas |
| `03_models_2d.py` | Caso 2D (gaussiana), mismos tres modelos; cálculo por bloques para grillas grandes |
| `plot_1d.py`, `plot_2d.py` | Figuras a partir de una carpeta de resultados |
| `seeds_1d_table.py` | Tabla de media ± desviación de las 3 semillas 1D |
| `diag_qnn_2d.py` | Diagnóstico de QNN en 2D (solución constante, ajuste supervisado, codificaciones) |
| `exp_qnn_2d.py` | Pruebas para escapar del mínimo trivial (λ_ic = 10, preentrenamiento) |
| `qiskit_1d.py` | Inferencia 1D en Qiskit: validación, shots y ruido IBM simulado |
| `mitigation_1d.py` | Mitigación de errores (REM y ZNE) sobre FakeTorino / FakeBrisbane |
| `export_informe.py` | Genera el HTML y el PDF del informe (usa Chrome o Edge) |
| `TE_QPINN_2D_colab.ipynb` | Notebook para la grilla 2D completa en Colab con GPU |
| `run_*.sh` / `run_*.bat` | Corridas de las semillas 1D (Linux / Windows) |

## Reproducir los resultados

Los comandos y tiempos de cada resultado están en la sección 8 del informe. Los principales:

| Resultado | Comando | Tiempo (CPU de 4 núcleos) |
| --- | --- | --- |
| 1D | `python te_qpinn_1d.py --model all --layers 3 --epochs 150 --out results_1d_L3` | ~2,7 h |
| Figuras 1D | `python plot_1d.py --dir results_1d_L3` | segundos |
| 2D reducido | `python 03_models_2d.py --model all --n_grid 25 --chunk 2000 --epochs 150 --out results_2d_n25` | ~14 h |
| Figuras 2D | `python plot_2d.py --dir results_2d_full` | segundos |
| Qiskit con shots | `python qiskit_1d.py --shots 100 1000 10000 100000 1000000 --repeats 3` | ~45 min |
| Mitigación | `python mitigation_1d.py --backend FakeTorino --shots 100000` | ~30–40 min |

- Las corridas largas guardan checkpoints (pesos, estado de L-BFGS y generador aleatorio). Si se interrumpen, `--resume` continúa exactamente donde quedaron.
- **No escribas sobre las carpetas `results_*` existentes** si quieres conservar los resultados del informe: usa otro `--out`.
- Memoria: la grilla 2D completa (125.000 puntos) necesita `--chunk` pequeño en un equipo de 8 GB de RAM; ver README_2d.md.
