"""Diagnóstico del estancamiento de QNN-TE-QPINN en 2D (loss ≈ 3.29e-2, dominada por IC).

Tres pruebas cortas (minutos, no horas). Usan los modelos de 03_models_2d.py sin cambios:
  baseline  carga el checkpoint de la corrida y mira qué predice en t=0 frente a u0
            (¿predice ~0?), y compara su pérdida IC con la de un modelo que predice 0.
  grad      varianza de los gradientes al inicio (varias semillas), sobre la pérdida IC,
            para varias profundidades y número de qubits. Si decae con la profundidad o con
            los qubits, apunta a una meseta de gradientes (barren plateau).
  solfit    ajusta de forma supervisada la solución RK45 completa u(x,y,t), sin PDE (--test solfit;
            no entra en "all"). Si QNN no puede, el límite está en cómo el embedding codifica t.
  icfit     ajusta SOLO la condición inicial u0(x,y) (sin PDE ni BC) con L-BFGS. Si QNN no
            puede ni siquiera eso, el problema es de expresividad, no de la física.
            FNN-TE-QPINN se incluye como control.

Uso (correr cuando NO haya otra corrida pesada):
  python diag_qnn_2d.py --test all --ckpt results_2d_n25/qnn.pt
  python diag_qnn_2d.py --test icfit --epochs 5 --configs qnn:4:10:10   # prueba rápida
Formato de --configs: modelo:qubits:capas_var:capas_emb[:codificación] (capas_emb se ignora en fnn;
codificación QNN: mod3 por defecto, t2, full, reupload, reupload_full).
Resultados: <out>/diag_<test>.json y salida en pantalla.
"""
import sys as _sys
for _s in (_sys.stdout, _sys.stderr):  # Windows: logs redirigidos usan cp1252 y fallan con λ, ∞, ±
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
import argparse, importlib, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = importlib.import_module("03_models_2d")
torch.set_default_dtype(torch.float64)

DEFAULT_CONFIGS = ["qnn:4:10:10",   # corrida actual (paper: 4 qubits, 10 capas)
                   "qnn:4:10:2",    # embedding cuántico poco profundo
                   "qnn:4:2:2",     # todo poco profundo
                   "qnn:6:10:10",   # más qubits
                   "fnn:4:10:0"]    # control con embedding clásico


def build(spec, seed):
    kind, q, L, E, *enc = spec.split(":")   # 5.º campo opcional: codificación QNN (mod3 por defecto)
    torch.manual_seed(seed)
    return M.TEQPINN2D(int(q), int(L), kind, (int(E) or None) if kind == "qnn" else None,
                       encoding=enc[0] if enc else "mod3")


def ic_points(n):
    s = torch.linspace(M.L0, M.L1, n)
    X, Y = torch.meshgrid(s, s, indexing="ij")
    p = torch.stack([X.reshape(-1), Y.reshape(-1), torch.zeros(n * n)], -1)
    return p, M.u0_torch(p[:, 0], p[:, 1])


def ic_loss(model, p, u0):
    return ((model(p) - u0) ** 2).mean()


def test_baseline(a):
    c = torch.load(a.ckpt, weights_only=False)
    cfg = c["cfg"]
    model = M.TEQPINN2D(cfg["qubits"], cfg["layers"], "qnn", cfg["emb_layers"], entangle=cfg["entangle"])
    model.load_state_dict(c["model"])
    p, u0 = ic_points(cfg["n_grid"])               # mismos puntos IC que el entrenamiento
    with torch.no_grad():
        u = model(p)
    pg, u0g = ic_points(41)
    with torch.no_grad():
        ug = model(pg)
    line = torch.linspace(-1, 1, 9)
    pl = torch.stack([line, torch.zeros(9), torch.zeros(9)], -1)
    with torch.no_grad():
        ul = model(pl)
    r = {"epoch": int(c["epoch"]),
         "ic_loss_model": float(((u - u0) ** 2).mean()),
         "ic_loss_zero_model": float((u0 ** 2).mean()),
         "ic_loss_best_constant": float(u0.var(unbiased=False)),
         "pred_t0": {"min": float(u.min()), "max": float(u.max()), "mean": float(u.mean()), "std": float(u.std())},
         "u0": {"min": float(u0.min()), "max": float(u0.max()), "mean": float(u0.mean()), "std": float(u0.std())},
         "corr_pred_u0_41x41": float(torch.corrcoef(torch.stack([ug, u0g]))[0, 1]),
         "line_y0_t0": {"x": line.tolist(), "pred": ul.tolist(), "u0": M.u0_torch(line, 0 * line).tolist()}}
    print(json.dumps(r, indent=1))
    return r


def test_grad(a):
    p, u0 = ic_points(11)
    out = {}
    for spec in a.configs:
        per = {}
        for s in range(a.seeds):
            m = build(spec, 1000 + s)
            m.zero_grad()
            ic_loss(m, p, u0).backward()
            for name, prm in m.named_parameters():
                per.setdefault(name, []).append(prm.grad.detach().reshape(-1).clone())
        res = {}
        for name, gs in per.items():
            G = torch.stack(gs)                    # seeds x params
            res[name] = {"mean_var_over_seeds": float(G.var(0).mean()),
                         "mean_abs": float(G.abs().mean())}
        out[spec] = res
        print(spec, {k: f"var {v['mean_var_over_seeds']:.2e} |g| {v['mean_abs']:.2e}" for k, v in res.items()}, flush=True)
    return out


def test_icfit(a):
    p, u0 = ic_points(a.n_ic)
    pe, u0e = ic_points(41)
    zero = float((u0 ** 2).mean())
    print(f"IC loss de un modelo que predice 0: {zero:.4e}", flush=True)
    out = {"ic_loss_zero_model": zero}
    for spec in a.configs:
        m = build(spec, a.seed)
        opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-12, tolerance_change=1e-14, history_size=50)

        def closure():
            opt.zero_grad()
            l = ic_loss(m, p, u0)
            l.backward()
            return l

        t0, hist = time.time(), []
        for ep in range(a.epochs):
            hist.append(opt.step(closure).item())
        with torch.no_grad():
            ue = m(pe)
        r = {"final_ic_loss": float(ic_loss(m, p, u0).detach()),
             "L2_rel_41x41": float((ue - u0e).norm() / u0e.norm()),
             "Linf_41x41": float((ue - u0e).abs().max()),
             "loss_every_5": hist[::5], "seconds": round(time.time() - t0, 1),
             "params": sum(q.numel() for q in m.parameters())}
        out[spec] = r
        print(f"{spec:12s} params {r['params']:4d}  IC loss {r['final_ic_loss']:.3e}  "
              f"L2 rel {r['L2_rel_41x41']:.3e}  Linf {r['Linf_41x41']:.3e}  [{r['seconds']}s]", flush=True)
    return out


def ref_points(U, t, x, st, sx):
    """Subgrilla de la referencia RK45: puntos (x, y, t) y valores u."""
    ti, xi = np.arange(0, len(t), st), np.arange(0, len(x), sx)
    T, X, Y = np.meshgrid(t[ti], x[xi], x[xi], indexing="ij")
    p = torch.tensor(np.stack([X.ravel(), Y.ravel(), T.ravel()], -1))
    return p, torch.tensor(U[np.ix_(ti, xi, xi)].ravel()), t[ti]


def test_solfit(a):
    """Ajuste supervisado de la solución RK45 completa u(x,y,t), sin PDE ni BC.
    Si QNN no puede, el límite es la expresividad espacio-temporal del embedding."""
    r = np.load(a.ref)
    t, x, U = r["t"], r["x"], r["U"]
    p, u, _ = ref_points(U, t, x, a.sol_st, a.sol_sx)          # entrenamiento
    pe, ue, te = ref_points(U, t, x, 2, 2)                       # evaluación (más densa)
    nt_e = len(te)
    print(f"entrenamiento {len(p)} puntos, evaluación {len(pe)} puntos; "
          f"pérdida de un modelo que predice 0: {float((u ** 2).mean()):.4e}", flush=True)
    out = {"loss_zero_model": float((u ** 2).mean())}
    for spec in a.configs:
        m = build(spec, a.seed)
        opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-12, tolerance_change=1e-14, history_size=50)

        def closure():
            opt.zero_grad()
            l = ((m(p) - u) ** 2).mean()
            l.backward()
            return l

        t0, hist = time.time(), []
        for ep in range(a.epochs):
            hist.append(opt.step(closure).item())
        with torch.no_grad():
            up = torch.cat([m(pe[i:i + 20000]) for i in range(0, len(pe), 20000)])
        e = (up - ue).reshape(nt_e, -1)
        ref_e = ue.reshape(nt_e, -1)
        by_t = {f"{te[i]:.3f}": float(e[i].norm() / ref_e[i].norm()) for i in (0, nt_e // 2, nt_e - 1)}
        with torch.no_grad():
            fl = float(((m(p) - u) ** 2).mean())
        res = {"final_loss": fl, "L2_rel": float(e.norm() / ref_e.norm()),
               "Linf": float(e.abs().max()), "L2_rel_by_t": by_t,
               "loss_every_5": hist[::5], "seconds": round(time.time() - t0, 1),
               "params": sum(q.numel() for q in m.parameters())}
        out[spec] = res
        print(f"{spec:12s} params {res['params']:4d}  loss {res['final_loss']:.3e}  L2 rel {res['L2_rel']:.3e}  "
              f"Linf {res['Linf']:.3e}  L2 por t {', '.join(f'{k}: {v:.2e}' for k, v in by_t.items())}  "
              f"[{res['seconds']}s]", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="all", choices=["baseline", "grad", "icfit", "solfit", "all"])
    ap.add_argument("--ckpt", default="results_2d_n25/qnn.pt")
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--seeds", type=int, default=20, help="semillas para la prueba de gradientes")
    ap.add_argument("--epochs", type=int, default=50, help="épocas L-BFGS para icfit")
    ap.add_argument("--n_ic", type=int, default=25, help="grilla IC por eje (25 = la de la corrida reducida)")
    ap.add_argument("--ref", default="results_2d_n25/reference_2d.npz", help="referencia RK45 para solfit")
    ap.add_argument("--sol_st", type=int, default=5, help="solfit: tomar 1 de cada sol_st tiempos de la referencia")
    ap.add_argument("--sol_sx", type=int, default=7, help="solfit: tomar 1 de cada sol_sx nodos en x e y")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="diag_qnn_2d")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    tests = ["baseline", "grad", "icfit"] if a.test == "all" else [a.test]
    for t in tests:
        print(f"\n=== {t}", flush=True)
        r = {"baseline": test_baseline, "grad": test_grad, "icfit": test_icfit, "solfit": test_solfit}[t](a)
        r["_args"] = vars(a)
        json.dump(r, open(f"{a.out}/diag_{t}.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
