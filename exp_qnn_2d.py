"""Pruebas cortas: ¿QNN-TE-QPINN 2D escapa de la solución casi constante?

El diagnóstico (diag_qnn_2d.py) mostró que QNN puede representar u0 por sí solo, pero en el
entrenamiento conjunto (PDE + BC + IC, λ = 1) cae en una solución casi constante. Aquí se
comparan, con la misma arquitectura (4 qubits, 10+10 capas) y la misma semilla:
  base      entrenamiento como en el paper (λ_ic = 1): control a esta escala de malla
  lamic     más peso a la condición inicial (λ_ic = --lam_ic, 10 por defecto)
  pretrain  primero ajusta solo la IC (--pretrain_epochs épocas L-BFGS), luego entrenamiento conjunto con λ = 1
Ninguna de estas variantes es del paper: son pruebas propias [SUPUESTO / EXPERIMENTO].

Uso:  python exp_qnn_2d.py --variant base lamic pretrain --n_grid 15 --epochs 30
Salida: exp_qnn_2d/<variante>_{pred.npz,ckpt.pt} y exp_qnn_2d/summary.json
Métricas contra la referencia RK45 de results_2d_n25/reference_2d.npz.
"""
import sys as _sys
for _s in (_sys.stdout, _sys.stderr):  # Windows: logs redirigidos usan cp1252 y fallan con λ, ∞, ±
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
import argparse, importlib, json, os, sys, time
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = importlib.import_module("03_models_2d")
torch.set_default_dtype(torch.float64)


def run(variant, a, ref):
    lam_ic = a.lam_ic if variant == "lamic" else 1.0
    cfg = SimpleNamespace(qubits=4, layers=10, emb_layers=None, entangle="chain", n_grid=a.n_grid,
                          max_iter=20, lam_bc=1.0, lam_ic=lam_ic, pinn_hidden=4, pinn_width=50,
                          fnn_hidden=2, fnn_width=10, seed=a.seed, epochs=a.epochs, resume=False,
                          device="cpu", log_every=1, ckpt_every=a.epochs, qnn_encoding=a.encoding)
    it, bc, ic = M.make_points(a.n_grid)
    sets = [("pde", M.split(it, a.chunk), 1.0, "cpu"), ("bc", M.split(bc, a.chunk), 1.0, "cpu"),
            ("ic", M.split(ic, a.chunk), lam_ic, "cpu")]
    torch.manual_seed(a.seed)
    model = M.TEQPINN2D(4, 10, "qnn", encoding=a.encoding)
    name = variant if a.encoding == "mod3" else f"{variant}_{a.encoding}"
    print(f"\n=== {name}  lam_ic={lam_ic}  encoding={a.encoding}  points {len(it)+len(bc)+len(ic)}", flush=True)

    t0, pre_hist = time.time(), []
    if variant == "pretrain":
        u0 = M.u0_torch(ic[:, 0], ic[:, 1])
        opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-12, tolerance_change=1e-14, history_size=50)

        def closure():
            opt.zero_grad()
            l = ((model(ic) - u0) ** 2).mean()
            l.backward()
            return l

        for ep in range(a.pretrain_epochs):
            pre_hist.append(opt.step(closure).item())
        print(f"  pretrain IC: {a.pretrain_epochs} epochs, IC loss {pre_hist[-1]:.3e} [{time.time()-t0:.0f}s]", flush=True)

    hist, _ = M.train(model, sets, cfg, ckpt=f"{a.out}/{name}_ckpt.pt")
    secs = time.time() - t0
    t, x, U = ref
    Up = M.predict(model, t, x, "cpu")
    m = M.metrics(Up, U)
    # pérdida sin pesos (λ = 1) para comparar variantes entre sí y con el paper
    tot, parts = M.full_loss(model, [(n, p, 1.0, d) for n, p, _, d in sets], backward=False)
    m.update(variant=variant, encoding=a.encoding, lam_ic=lam_ic, pretrain_epochs=a.pretrain_epochs if variant == "pretrain" else 0,
             loss_unweighted=tot, parts_unweighted=parts, loss_weighted_final=float(hist[-1, 0]),
             epochs=a.epochs, n_grid=a.n_grid, seconds=round(secs, 1), pretrain_hist=pre_hist)
    np.savez(f"{a.out}/{name}_pred.npz", U=Up.astype(np.float32), hist=hist)
    print(f"  -> loss(λ=1) {tot:.3e}  L2_rel {m['L2_rel']:.3e}  Linf {m['Linf_abs']:.3e}  [{secs:.0f}s]", flush=True)
    return name, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", nargs="+", default=["base", "lamic", "pretrain"],
                    choices=["base", "lamic", "pretrain"])
    ap.add_argument("--n_grid", type=int, default=15)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lam_ic", type=float, default=10.0)
    ap.add_argument("--pretrain_epochs", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--encoding", default="mod3", choices=["mod3", "t2", "full", "reupload", "reupload_full"],
                    help="codificación del embedding QNN (mod3 = supuesto por defecto)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ref", default="results_2d_n25/reference_2d.npz")
    ap.add_argument("--out", default="exp_qnn_2d")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    r = np.load(a.ref)
    ref = (r["t"], r["x"], r["U"])
    path = f"{a.out}/summary.json"
    for v in a.variant:
        name, m = run(v, a, ref)
        S = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        S[name] = m
        M.atomic_json(S, path)


if __name__ == "__main__":
    main()
