"""Figuras 2D (estilo Figs. 7-8 del paper) a partir de results_2d*/.
Uso: python plot_2d.py --dir results_2d_n25
Solo lee los .npz guardados (no entrena ni carga modelos): corre en segundos.

Figuras:
  fig7_reference.png   referencia RK45 u(x,y) en varios tiempos
  fig8_<modelo>.png    por modelo: prediccion | |error| en los mismos tiempos
  fig_loss_2d.png      curvas de perdida (total, PDE, BC, IC) por modelo
SUPUESTO: el paper muestra la Fig. 8 en t=0.485, fuera de su dominio [0, 0.1];
aqui se usan tiempos dentro del dominio (0, T/2, T por defecto, --times).
"""
import sys as _sys
for _s in (_sys.stdout, _sys.stderr):  # Windows: logs redirigidos usan cp1252 y fallan con λ, ∞, ±
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TITLES = {"pinn": "PINN", "fnn": "FNN-TE-QPINN", "qnn": "QNN-TE-QPINN"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_2d_n25")
    ap.add_argument("--times", type=float, nargs="+", default=None)
    a = ap.parse_args()
    d = a.dir
    r = np.load(f"{d}/reference_2d.npz")
    t, x, U = r["t"], r["x"], r["U"]              # U[it, ix, iy]
    times = a.times or [t[0], t[len(t) // 2], t[-1]]
    idx = [int(np.argmin(np.abs(t - s))) for s in times]
    ext = [x[0], x[-1], x[0], x[-1]]
    models = [m for m in TITLES if os.path.exists(f"{d}/{m}_pred.npz")]
    P = {m: np.load(f"{d}/{m}_pred.npz") for m in models}

    def show(ax, Z, title, **kw):
        im = ax.imshow(Z.T, origin="lower", extent=ext, aspect="equal", **kw)
        ax.set(title=title, xlabel="x", ylabel="y")
        plt.colorbar(im, ax=ax, fraction=0.046)

    # referencia
    fig, axs = plt.subplots(1, len(idx), figsize=(4.2 * len(idx), 3.6), squeeze=False)
    for j, it in enumerate(idx):
        show(axs[0, j], U[it], f"RK45  t={t[it]:.3f}", cmap="viridis", vmin=0, vmax=U.max())
    fig.suptitle("Referencia RK45 (calor 2D)")
    fig.tight_layout(); fig.savefig(f"{d}/fig7_reference.png", dpi=150); plt.close(fig)

    # prediccion y error por modelo
    for m in models:
        Up = P[m]["U"]; E = np.abs(Up - U)
        l2 = np.linalg.norm(Up - U) / np.linalg.norm(U)
        fig, axs = plt.subplots(2, len(idx), figsize=(4.2 * len(idx), 7), squeeze=False)
        for j, it in enumerate(idx):
            show(axs[0, j], Up[it], f"pred  t={t[it]:.3f}", cmap="viridis", vmin=0, vmax=U.max())
            show(axs[1, j], E[it], f"|error|  t={t[it]:.3f}", cmap="magma")
        fig.suptitle(f"{TITLES[m]}   L2 rel {l2:.3e}   Linf {E.max():.3e}")
        fig.tight_layout(); fig.savefig(f"{d}/fig8_{m}.png", dpi=150); plt.close(fig)
        print(f"{m:5s} L2_rel {l2:.4e}  Linf_abs {E.max():.4e}  final loss {P[m]['hist'][-1, 0]:.4e}")

    # perdidas
    if models:
        fig, axs = plt.subplots(1, len(models), figsize=(5 * len(models), 3.6), squeeze=False)
        for j, m in enumerate(models):
            h = P[m]["hist"]; ep = np.arange(1, len(h) + 1); ax = axs[0, j]
            for k, lab, ls in [(0, "total", "-"), (1, "PDE", "--"), (2, "BC", "--"), (3, "IC", "--")]:
                ax.semilogy(ep, h[:, k], ls, label=lab)
            ax.set(title=TITLES[m], xlabel="epoca (L-BFGS step)", ylabel="loss"); ax.legend()
        fig.tight_layout(); fig.savefig(f"{d}/fig_loss_2d.png", dpi=150); plt.close(fig)

    if os.path.exists(f"{d}/summary_2d.json"):
        print("summary:", ", ".join(json.load(open(f"{d}/summary_2d.json", encoding="utf-8"))))


if __name__ == "__main__":
    main()
