"""Figuras 4-6 (1D) a partir de results_1d/.   Uso: python plot_1d.py --dir results_1d"""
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
    ap.add_argument("--dir", default="results_1d")
    d = ap.parse_args().dir
    ref = np.load(f"{d}/reference_1d.npz")
    t, x, U = ref["t"], ref["x"], ref["U"]
    ext = [t[0], t[-1], x[0], x[-1]]
    models = [m for m in TITLES if os.path.exists(f"{d}/{m}_pred.npz")]
    P = {m: np.load(f"{d}/{m}_pred.npz") for m in models}
    S = json.load(open(f"{d}/summary_1d.json", encoding="utf-8")) if os.path.exists(f"{d}/summary_1d.json") else {}

    def tag(m):  # paper's metrics: L2 = relative L2 norm, Linf = max abs error
        e = P[m]["U"] - U
        return f"L2 {np.linalg.norm(e)/np.linalg.norm(U):.4e}  Linf {np.abs(e).max():.4e}"

    # Fig 4: referencia RK45
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(U.T, origin="lower", extent=ext, aspect="auto", cmap="viridis")
    ax.set(xlabel="t", ylabel="x", title="Fig. 4 - RK45 reference (1D heat)")
    fig.colorbar(im, label="u(t,x)")
    fig.tight_layout(); fig.savefig(f"{d}/fig4_reference.png", dpi=200); plt.close(fig)

    # Fig 5: perdida + error absoluto
    fig, axs = plt.subplots(len(models), 2, figsize=(10, 3.2 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        h, E = P[m]["hist"], np.abs(P[m]["U"] - U)
        a = axs[i, 0]
        ep = np.arange(1, len(h) + 1)
        a.semilogy(ep, h[:, 0], label="total")
        a.semilogy(ep, h[:, 1], "--", label="PDE"); a.semilogy(ep, h[:, 2], "--", label="BC"); a.semilogy(ep, h[:, 3], "--", label="IC")
        a.set(xlabel="epoch", ylabel="loss", title=f"{TITLES[m]} - loss (final {h[-1,0]:.3e})"); a.legend(fontsize=7)
        a = axs[i, 1]
        im = a.imshow(E.T, origin="lower", extent=ext, aspect="auto", cmap="viridis")
        a.set(xlabel="t", ylabel="x", title=f"{TITLES[m]} - |u_ref - u_pred|")
        fig.colorbar(im, ax=a)
    fig.suptitle("Fig. 5 - Training and absolute error", y=1.0)
    fig.tight_layout(); fig.savefig(f"{d}/fig5_loss_error.png", dpi=200); plt.close(fig)

    # Fig 6: solucion predicha, error relativo punto a punto, L2 relativo en t
    fig, axs = plt.subplots(len(models), 3, figsize=(14, 3.2 * len(models)), squeeze=False)
    umax = np.abs(U).max()
    for i, m in enumerate(models):
        Up = P[m]["U"]
        a = axs[i, 0]
        im = a.imshow(Up.T, origin="lower", extent=ext, aspect="auto", cmap="viridis", vmin=U.min(), vmax=U.max())
        a.set(xlabel="t", ylabel="x", title=f"{TITLES[m]} - prediction\n{tag(m)}"); fig.colorbar(im, ax=a)
        a = axs[i, 1]
        im = a.imshow((np.abs(Up - U) / umax).T, origin="lower", extent=ext, aspect="auto", cmap="magma")
        a.set(xlabel="t", ylabel="x", title="pointwise error / max|u_ref|"); fig.colorbar(im, ax=a)
        a = axs[i, 2]
        l2 = np.linalg.norm(Up - U, axis=1) / np.maximum(np.linalg.norm(U, axis=1), 1e-12)
        linf = np.abs(Up - U).max(axis=1) / umax
        a.semilogy(t, l2, label="L2 rel(t)"); a.semilogy(t, linf, label="Linf rel(t)")
        a.set(xlabel="t", title="error vs time"); a.legend(fontsize=7)
    fig.suptitle("Fig. 6 - Inference results", y=1.0)
    fig.tight_layout(); fig.savefig(f"{d}/fig6_inference.png", dpi=200); plt.close(fig)
    for m in models:
        print(f"{TITLES[m]:14s} loss {P[m]['hist'][-1,0]:.4e}  {tag(m)}", "params", S.get(m, {}).get("params", "?"))
    print("Guardadas fig4_reference.png, fig5_loss_error.png, fig6_inference.png en", d)


if __name__ == "__main__":
    main()
