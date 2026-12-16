"""
TE-QPINN 2D heat equation  u_t = alpha (u_xx + u_yy),  x,y in [-1,1], t in [0, 0.1]
alpha = 2/pi,  u(0,x,y) = exp(-(x^2+y^2)/(2 sigma^2)) with sigma^2 = 0.05 [fitted to Fig. 7],
u = 0 on the boundary.  Tran et al., arXiv:2602.14596, Sec. III-B-2.

Collocation set (exactly the paper's counts) = the 50x50x50 grid on [-1,1]^2 x [0,0.1]:
  IC        t = 0                    50*50     =   2,500
  BC        boundary nodes, t > 0    196*49    =   9,604
  interior  inner nodes,    t > 0    48*48*49  = 112,896      total 125,000

The loss is a mean over each set and is accumulated block by block (--chunk points at a time):
each block contributes sum(r^2)/N_set to the loss and calls backward(), so the gradient that
L-BFGS sees equals the full-batch gradient exactly (checked by --check_chunking).

Usage:
  python 03_models_2d.py --model all --epochs 150 --out results_2d
  python 03_models_2d.py --model fnn --resume --device cuda --chunk 10000
  python 03_models_2d.py --model qnn --n_grid 10 --epochs 2      # smoke test
"""
import sys as _sys
for _s in (_sys.stdout, _sys.stderr):  # Windows: logs redirigidos usan cp1252 y fallan con λ, ∞, ±
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
import argparse, json, os, signal, time
import numpy as np
import torch
import pennylane as qml
from scipy.integrate import solve_ivp

from te_qpinn_1d import hea_layer, atomic_save, atomic_json, update_summary

torch.set_default_dtype(torch.float64)
ALPHA = 2.0 / np.pi
L0, L1, T_END = -1.0, 1.0, 0.1
SIGMA2 = 0.05  # [ASSUMPTION] fitted to the peak heights in Fig. 7 (0.51, 0.40, 0.285)
PAPER_PARAMS = {"pinn": 271, "fnn": 8114, "qnn": 96}


def u0_np(x, y):
    return np.exp(-(x ** 2 + y ** 2) / (2 * SIGMA2))


def u0_torch(x, y):
    return torch.exp(-(x ** 2 + y ** 2) / (2 * SIGMA2))


# ----------------------------------------------------------------- reference
def rk45_reference_2d(nx=101, nt=101, rtol=1e-8, atol=1e-10):
    """Method of lines, 5-point Laplacian, Dirichlet 0, RK45. Returns U[t, x, y]."""
    x = np.linspace(L0, L1, nx)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    n = nx - 2

    def rhs(t, v):
        u = np.zeros((nx, nx))
        u[1:-1, 1:-1] = v.reshape(n, n)
        lap = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4 * u[1:-1, 1:-1]) / h ** 2
        return (ALPHA * lap).ravel()

    t = np.linspace(0, T_END, nt)
    v0 = u0_np(X, Y)[1:-1, 1:-1].ravel()
    sol = solve_ivp(rhs, (0, T_END), v0, method="RK45", t_eval=t, rtol=rtol, atol=atol)
    U = np.zeros((nt, nx, nx))
    U[:, 1:-1, 1:-1] = sol.y.T.reshape(nt, n, n)
    return t, x, U


# ----------------------------------------------------------------- models
def normalize(xyt):
    """[ASSUMPTION] map (x, y, t) to [-1,1]^3: t in [0,0.1] would otherwise barely move the angles."""
    return torch.stack([xyt[:, 0], xyt[:, 1], 2 * xyt[:, 2] / T_END - 1], -1)


def mlp(d_in, hidden, width, d_out, out_act=None):
    layers, d = [], d_in
    for _ in range(hidden):
        layers += [torch.nn.Linear(d, width), torch.nn.Tanh()]
        d = width
    layers.append(torch.nn.Linear(d, d_out))
    if out_act:
        layers.append(out_act)
    return torch.nn.Sequential(*layers)


class PINN2D(torch.nn.Module):
    def __init__(self, hidden=4, width=50):
        super().__init__()
        self.net = mlp(3, hidden, width, 1)

    def forward(self, xyt):
        return self.net(normalize(xyt)).squeeze(-1)


class TEQPINN2D(torch.nn.Module):
    """u = <Z^{⊗n}> of Uvar(theta_var) prod_k RY(phi_k) |0>,  phi = embedding(x, y, t)."""

    def __init__(self, n_qubits=4, n_layers=10, embedding="fnn", emb_layers=None,
                 fnn_hidden=2, fnn_width=10, entangle="chain", encoding="mod3"):
        super().__init__()
        self.embedding = embedding
        self.theta_var = torch.nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 3))
        # |0...0> as an explicit buffer: default.qubit otherwise creates the initial state on the CPU,
        # which breaks when the parameters live on a GPU (cuda vs cpu device mismatch).
        psi0 = torch.zeros(2 ** n_qubits, dtype=torch.complex128)
        psi0[0] = 1
        self.register_buffer("psi0", psi0, persistent=False)  # not saved: old checkpoints stay loadable
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def vqc(phi, w, psi0):
            qml.StatePrep(psi0, wires=range(n_qubits))
            for k in range(n_qubits):
                qml.RY(phi[..., k], wires=k)
            for l in range(n_layers):
                hea_layer(w[l], n_qubits, entangle)
            return qml.expval(qml.prod(*[qml.PauliZ(k) for k in range(n_qubits)]))

        self.vqc = vqc
        if embedding == "fnn":
            self.emb = mlp(3, fnn_hidden, fnn_width, n_qubits, torch.nn.Tanh())
        else:
            el = emb_layers or n_layers
            self.theta_emb = torch.nn.Parameter(0.1 * torch.randn(el, n_qubits, 3))
            dev2 = qml.device("default.qubit", wires=n_qubits)

            # Codificación de (x, y, t) en el embedding QNN:
            #   mod3      [ASSUMPTION, default] qubit k <- input k mod 3 (x, y, t, x, ...), once
            #   t2        [EXPERIMENT] x, y on qubits 0, 1; t on all remaining qubits, once
            #   full      [EXPERIMENT] every qubit gets RY(pi x) RZ(pi y) RX(pi t), once
            #   reupload  [EXPERIMENT] mod3 encoding repeated before every embedding layer
            #   reupload_full [EXPERIMENT] full encoding repeated before every embedding layer
            if encoding not in ("mod3", "t2", "full", "reupload", "reupload_full"):
                raise ValueError(f"unknown encoding {encoding}")
            src = [k % 3 for k in range(n_qubits)] if encoding != "t2" else \
                [0, 1] + [2] * (n_qubits - 2)

            def encode(z):
                for k in range(n_qubits):
                    if encoding in ("full", "reupload_full"):
                        qml.RY(np.pi * z[..., 0], wires=k)
                        qml.RZ(np.pi * z[..., 1], wires=k)
                        qml.RX(np.pi * z[..., 2], wires=k)
                    else:
                        qml.RY(np.pi * z[..., src[k]], wires=k)

            @qml.qnode(dev2, interface="torch", diff_method="backprop")
            def qemb(z, w, psi0):
                qml.StatePrep(psi0, wires=range(n_qubits))
                encode(z)
                for l in range(w.shape[0]):
                    if l > 0 and encoding.startswith("reupload"):
                        encode(z)
                    hea_layer(w[l], n_qubits, entangle)
                return [qml.expval(qml.PauliZ(k)) for k in range(n_qubits)]

            self.qemb = qemb

    def forward(self, xyt):
        z = normalize(xyt)
        if self.embedding == "fnn":
            phi = np.pi * self.emb(z)
        else:
            phi = np.pi * torch.stack(self.qemb(z, self.theta_emb, self.psi0), -1)
        return self.vqc(phi, self.theta_var, self.psi0)


# ----------------------------------------------------------------- collocation
def make_points(n=50):
    """Full n x n x n grid split into IC / BC / interior (n = 50 gives the paper's 125,000)."""
    s = torch.linspace(L0, L1, n)
    ts = torch.linspace(0, T_END, n)
    X, Y = torch.meshgrid(s, s, indexing="ij")
    X, Y = X.reshape(-1), Y.reshape(-1)
    on_bd = (X.abs() == 1) | (Y.abs() == 1)
    ic = torch.stack([X, Y, torch.zeros_like(X)], -1)

    def at_times(xx, yy):
        T = ts[1:].repeat_interleave(len(xx))
        return torch.stack([xx.repeat(n - 1), yy.repeat(n - 1), T], -1)

    bc = at_times(X[on_bd], Y[on_bd])
    it = at_times(X[~on_bd], Y[~on_bd])
    return it, bc, ic


# ----------------------------------------------------------------- loss (block accumulation)
def pde_residual(model, xyt):
    xyt = xyt.clone().requires_grad_(True)
    u = model(xyt)
    g = torch.autograd.grad(u, xyt, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(g[:, 0], xyt, torch.ones_like(u), create_graph=True)[0][:, 0]
    u_yy = torch.autograd.grad(g[:, 1], xyt, torch.ones_like(u), create_graph=True)[0][:, 1]
    return g[:, 2] - ALPHA * (u_xx + u_yy)


def loss_terms(model, chunk_sets):
    """Yields (name, weighted block loss) with block loss = w * sum(r^2) / N_set."""
    for name, pts, w, dev in chunk_sets:
        N = sum(len(p) for p in pts)
        for p in pts:
            p = p.to(dev, non_blocking=True)
            if name == "pde":
                r = pde_residual(model, p)
            elif name == "bc":
                r = model(p)
            else:
                r = model(p) - u0_torch(p[:, 0], p[:, 1])
            yield name, w * (r ** 2).sum() / N


def full_loss(model, chunk_sets, backward):
    """Accumulate gradients block by block; returns (total, {pde, bc, ic} unweighted)."""
    parts, total = {"pde": 0.0, "bc": 0.0, "ic": 0.0}, 0.0
    weights = {name: w for name, _, w, _ in chunk_sets}
    for name, l in loss_terms(model, chunk_sets):
        if backward:
            l.backward()
        v = l.item()
        total += v
        parts[name] += v / weights[name]
    return total, parts


# ----------------------------------------------------------------- train / eval
CFG_KEYS = ("qubits", "layers", "emb_layers", "entangle", "n_grid", "max_iter", "lam_bc", "lam_ic",
            "pinn_hidden", "pinn_width", "fnn_hidden", "fnn_width", "seed")


def train(model, chunk_sets, a, ckpt):
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=a.max_iter,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                            tolerance_change=1e-14, history_size=50)
    cfg = {k: getattr(a, k) for k in CFG_KEYS}
    if getattr(a, "qnn_encoding", "mod3") != "mod3":  # only stored when non-default: old checkpoints stay valid
        cfg["qnn_encoding"] = a.qnn_encoding
    hist, start, elapsed0 = [], 1, 0.0
    if a.resume and os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=a.device, weights_only=False)
        if c["cfg"] != cfg:
            raise SystemExit(f"checkpoint {ckpt} was made with {c['cfg']}, current {cfg}")
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        hist, start, elapsed0 = [list(h) for h in c["hist"]], c["epoch"] + 1, c.get("elapsed", 0.0)
        torch.set_rng_state(c["rng"].cpu())  # map_location may have moved it to the GPU
        print(f"  resumed from {ckpt} at epoch {c['epoch']}", flush=True)

    t0, state = time.time(), {"ep": start - 1, "evals": 0}

    def save():
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "hist": hist,
                     "epoch": state["ep"], "cfg": cfg, "rng": torch.get_rng_state(),
                     "elapsed": elapsed0 + time.time() - t0}, ckpt)

    def on_term(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)

    try:
        for ep in range(start, a.epochs + 1):
            def closure():
                opt.zero_grad()
                total, _ = full_loss(model, chunk_sets, backward=True)
                state["evals"] += 1
                return torch.tensor(total)

            opt.step(closure)
            total, parts = full_loss(model, chunk_sets, backward=False)
            hist.append([total, parts["pde"], parts["bc"], parts["ic"]])
            state["ep"] = ep
            el = elapsed0 + time.time() - t0
            if ep % a.log_every == 0 or ep == start:
                print(f"ep {ep:3d}  loss {total:.4e}  pde {parts['pde']:.2e} bc {parts['bc']:.2e} "
                      f"ic {parts['ic']:.2e}  [{el:.0f}s, {el/(ep-start+1):.1f}s/ep, "
                      f"{state['evals']} loss evals]", flush=True)
            if ep % a.ckpt_every == 0:
                save()
    except KeyboardInterrupt:
        save()
        print(f"\n  interrupted: checkpoint saved at epoch {state['ep']} -> {ckpt}", flush=True)
        raise
    save()
    return np.array(hist), elapsed0 + time.time() - t0


@torch.no_grad()
def predict(model, t, x, device, bs=20000):
    T, X, Y = np.meshgrid(t, x, x, indexing="ij")
    xyt = torch.tensor(np.stack([X.ravel(), Y.ravel(), T.ravel()], -1))
    out = [model(xyt[i:i + bs].to(device)).cpu().numpy() for i in range(0, len(xyt), bs)]
    return np.concatenate(out).reshape(len(t), len(x), len(x))


def metrics(Up, Ur):
    """Paper's 2D 'L2' (0.71-0.96) and 'Linf' (0.53-0.86) are not consistent with Fig. 8's
    error maps (max 1e-3..6e-2), so several candidates are reported [OPEN QUESTION]."""
    e = Up - Ur
    return {"L2_rel": float(np.linalg.norm(e) / np.linalg.norm(Ur)),
            "L2_abs_norm": float(np.linalg.norm(e)),  # un-normalized sqrt(sum e^2)
            "RMS": float(np.sqrt((e ** 2).mean())),
            "MSE": float((e ** 2).mean()),
            "Linf_abs": float(np.abs(e).max()),
            "Linf_rel": float(np.abs(e).max() / np.abs(Ur).max())}


def build(name, a):
    if name == "pinn":
        return PINN2D(a.pinn_hidden, a.pinn_width)
    return TEQPINN2D(a.qubits, a.layers, name, a.emb_layers, a.fnn_hidden, a.fnn_width, a.entangle,
                     getattr(a, "qnn_encoding", "mod3"))


def split(p, chunk):
    return list(torch.split(p, chunk))


def check_chunking(a, sets_full, sets_chunked):
    """Compares full-batch and block-accumulated gradients on the current point set."""
    for nm in (["pinn", "fnn", "qnn"] if a.model == "all" else [a.model]):
        torch.manual_seed(a.seed)
        m = build(nm, a).to(a.device)
        grads = []
        for s in (sets_full, sets_chunked):
            m.zero_grad()
            tot, _ = full_loss(m, s, backward=True)
            grads.append((tot, torch.cat([p.grad.reshape(-1) for p in m.parameters()]).clone()))
        rel = (grads[0][1] - grads[1][1]).norm() / grads[0][1].norm()
        print(f"{nm}: loss full {grads[0][0]:.12e} chunked {grads[1][0]:.12e}  |dgrad|/|grad| = {rel:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", choices=["pinn", "fnn", "qnn", "all"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--max_iter", type=int, default=20)
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--emb_layers", type=int, default=None, help="QNN embedding layers (default = --layers)")
    ap.add_argument("--entangle", default="chain", choices=["chain", "ring"])
    ap.add_argument("--qnn_encoding", default="mod3", choices=["mod3", "t2", "full", "reupload", "reupload_full"],
                    help="QNN embedding input encoding (mod3 = default assumption; others are experiments)")
    ap.add_argument("--pinn_hidden", type=int, default=4)
    ap.add_argument("--pinn_width", type=int, default=50)
    ap.add_argument("--fnn_hidden", type=int, default=2)
    ap.add_argument("--fnn_width", type=int, default=10)
    ap.add_argument("--n_grid", type=int, default=50, help="grid per axis (50 -> 125,000 points)")
    ap.add_argument("--chunk", type=int, default=5000, help="points per block")
    ap.add_argument("--lam_bc", type=float, default=1.0)
    ap.add_argument("--lam_ic", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu | cuda | auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ckpt_every", type=int, default=1, help="epochs between checkpoints")
    ap.add_argument("--log_every", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval_nt", type=int, default=51)
    ap.add_argument("--eval_nx", type=int, default=101)
    ap.add_argument("--check_chunking", action="store_true", help="only verify block accumulation, then exit")
    ap.add_argument("--time_evals", type=int, default=0, help="only time N loss+grad evaluations, then exit")
    ap.add_argument("--out", default="results_2d")
    a = ap.parse_args()
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    if a.threads:
        torch.set_num_threads(a.threads)
    print(f"device={a.device} threads={torch.get_num_threads()} args={vars(a)}", flush=True)

    it, bc, ic = make_points(a.n_grid)
    print(f"points: interior {len(it)}  bc {len(bc)}  ic {len(ic)}  total {len(it)+len(bc)+len(ic)}")
    # points stay on CPU and are moved block by block, so GPU memory holds one block at a time
    sets = [("pde", split(it, a.chunk), 1.0, a.device),
            ("bc", split(bc, a.chunk), a.lam_bc, a.device),
            ("ic", split(ic, a.chunk), a.lam_ic, a.device)]

    if a.check_chunking:
        full = [("pde", [it], 1.0, a.device), ("bc", [bc], a.lam_bc, a.device), ("ic", [ic], a.lam_ic, a.device)]
        check_chunking(a, full, sets)
        return
    if a.time_evals:
        for nm in (["pinn", "fnn", "qnn"] if a.model == "all" else [a.model]):
            torch.manual_seed(a.seed)
            m = build(nm, a).to(a.device)
            t0 = time.time()
            for _ in range(a.time_evals):
                m.zero_grad()
                full_loss(m, sets, backward=True)
            dt = (time.time() - t0) / a.time_evals
            print(f"{nm}: params {sum(p.numel() for p in m.parameters())}  {dt:.1f} s per loss+grad eval")
        return

    os.makedirs(a.out, exist_ok=True)
    ref = f"{a.out}/reference_2d.npz"
    if os.path.exists(ref):
        r = np.load(ref)
        t, x, U_ref = r["t"], r["x"], r["U"]
    else:
        t, x, U_ref = rk45_reference_2d(a.eval_nx, a.eval_nt)
        np.savez(ref, t=t, x=x, U=U_ref)

    for nm in (["pinn", "fnn", "qnn"] if a.model == "all" else [a.model]):
        torch.manual_seed(a.seed)
        model = build(nm, a).to(a.device)
        npar = sum(p.numel() for p in model.parameters())
        print(f"\n=== {nm}  params={npar}  (paper reports {PAPER_PARAMS[nm]})", flush=True)
        hist, secs = train(model, sets, a, ckpt=f"{a.out}/{nm}.pt")
        Up = predict(model, t, x, a.device)
        m = metrics(Up, U_ref)
        m.update(params=npar, paper_params=PAPER_PARAMS[nm], total_loss=float(hist[-1, 0]),
                 epochs=len(hist), seconds=round(secs, 1), cfg={k: getattr(a, k) for k in CFG_KEYS})
        np.savez(f"{a.out}/{nm}_pred.npz", U=Up.astype(np.float32), hist=hist)
        update_summary(f"{a.out}/summary_2d.json", nm, m)
        print(json.dumps(m, indent=1), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
