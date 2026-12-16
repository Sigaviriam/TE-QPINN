"""
TE-QPINN 1D heat equation  u_t = alpha u_xx,  x in [-1,1], t in [0,1]
alpha = 0.01/pi,  u(0,x) = sin(pi x)  (sign read from Fig. 4),  u(t,+-1) = 0.
Replicates (Tran et al., arXiv:2602.14596) Sec. III, 1D case:
  - RK45 reference (method of lines + scipy solve_ivp)
  - PINN (4x50 tanh), FNN-TE-QPINN (FNN 2x10 + VQC), QNN-TE-QPINN (QNN emb + VQC)
  - L-BFGS (strong_wolfe), 150 epochs, observable Z⊗...⊗Z, PennyLane backprop.

Circuits (Figs. 2-3 of the paper): RY(phi_k) encoding, then L layers of
RX-RY-RZ on every qubit followed by a CNOT *chain* 0->1->...->n-1 (no ring closure).

Usage:
  python te_qpinn_1d.py --model all --epochs 150 --out results_1d
  python te_qpinn_1d.py --model qnn --resume            # continue from results_1d/qnn.pt
  python te_qpinn_1d.py --model fnn --device cuda       # if a CUDA GPU exists

Changes vs. the first version (justified in README_1d.md):
  * IC sign  +sin(pi x)   (Fig. 4: u>0 at x=+0.5)
  * CNOT chain instead of ring (Figs. 2-3)
  * paper's "L2" = relative L2 ||e||/||u_ref||, verified from the paper's own numbers
  * --resume (weights + L-BFGS state + history + RNG), --device, atomic autosave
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

torch.set_default_dtype(torch.float64)
ALPHA = 0.01 / np.pi
XL, XR, T_END = -1.0, 1.0, 1.0
IC_SIGN = 1.0  # set from --ic_sign


# ----------------------------------------------------------------- reference
def u0_fn(x):
    return IC_SIGN * np.sin(np.pi * x)


def rk45_reference(nx=401, nt=201, rtol=1e-10, atol=1e-12):
    """Method of lines (2nd-order FD, Dirichlet 0) integrated with RK45."""
    x = np.linspace(XL, XR, nx)
    h = x[1] - x[0]
    xi = x[1:-1]

    def rhs(t, u):
        d = np.empty_like(u)
        d[1:-1] = u[2:] - 2 * u[1:-1] + u[:-2]
        d[0] = u[1] - 2 * u[0]
        d[-1] = u[-2] - 2 * u[-1]
        return ALPHA * d / h**2

    t = np.linspace(0, T_END, nt)
    sol = solve_ivp(rhs, (0, T_END), u0_fn(xi), method="RK45", t_eval=t, rtol=rtol, atol=atol)
    U = np.zeros((nt, nx))
    U[:, 1:-1] = sol.y.T
    return t, x, U  # U[t_idx, x_idx]


# ----------------------------------------------------------------- models
class PINN(torch.nn.Module):
    def __init__(self, hidden=4, width=50):
        super().__init__()
        layers, d = [], 2
        for _ in range(hidden):
            layers += [torch.nn.Linear(d, width), torch.nn.Tanh()]
            d = width
        layers.append(torch.nn.Linear(d, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, xt):
        return self.net(xt).squeeze(-1)


def hea_layer(w, n, entangle="chain"):
    """One HEA layer (Figs. 2-3): RX RY RZ on every qubit + CNOT chain (or ring)."""
    for k in range(n):
        qml.RX(w[k, 0], wires=k)
        qml.RY(w[k, 1], wires=k)
        qml.RZ(w[k, 2], wires=k)
    for k in range(n - 1):
        qml.CNOT(wires=[k, k + 1])
    if entangle == "ring" and n > 2:
        qml.CNOT(wires=[n - 1, 0])


class TEQPINN(torch.nn.Module):
    """embedding in {'fnn','qnn'}.  u = <Z^{⊗n}> of Uvar Uenc(phi) |0>."""

    def __init__(self, n_qubits=6, n_layers=5, embedding="fnn", emb_layers=None,
                 entangle="chain", dev_name="default.qubit"):
        super().__init__()
        self.n, self.L, self.embedding = n_qubits, n_layers, embedding
        self.theta_var = torch.nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 3))
        dev = qml.device(dev_name, wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def vqc(phi, w):  # phi: (B, n)
            for k in range(n_qubits):
                qml.RY(phi[..., k], wires=k)
            for l in range(n_layers):
                hea_layer(w[l], n_qubits, entangle)
            return qml.expval(qml.prod(*[qml.PauliZ(k) for k in range(n_qubits)])
                              if n_qubits > 1 else qml.PauliZ(0))

        self.vqc = vqc

        if embedding == "fnn":  # 2 -> 10 -> 10 -> n, tanh, angles in [-pi, pi]
            self.emb = torch.nn.Sequential(
                torch.nn.Linear(2, 10), torch.nn.Tanh(),
                torch.nn.Linear(10, 10), torch.nn.Tanh(),
                torch.nn.Linear(10, n_qubits), torch.nn.Tanh())
        else:  # auxiliary quantum circuit (Fig. 3); same n and layers as the VQC by default
            el = emb_layers or n_layers
            self.theta_emb = torch.nn.Parameter(0.1 * torch.randn(el, n_qubits, 3))
            dev2 = qml.device(dev_name, wires=n_qubits)

            @qml.qnode(dev2, interface="torch", diff_method="backprop")
            def qemb(xt, w):  # xt: (B, 2); x on even qubits, t on odd qubits [ASSUMPTION]
                for k in range(n_qubits):
                    qml.RY(xt[..., k % 2] * np.pi, wires=k)
                for l in range(w.shape[0]):
                    hea_layer(w[l], n_qubits, entangle)
                return [qml.expval(qml.PauliZ(k)) for k in range(n_qubits)]

            self.qemb = qemb

    def angles(self, xt):
        if self.embedding == "fnn":
            return np.pi * self.emb(xt)
        out = self.qemb(xt, self.theta_emb)
        return np.pi * torch.stack(out, dim=-1)  # <Z> in [-1,1] -> [-pi,pi]

    def forward(self, xt):
        return self.vqc(self.angles(xt), self.theta_var)


# ----------------------------------------------------------------- physics
def grad(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def make_points(n_int_x=50, n_int_t=50, n_bc=50, n_ic=100, device="cpu"):
    xs = torch.linspace(XL, XR, n_int_x + 2)[1:-1]
    ts = torch.linspace(0, T_END, n_int_t + 1)[1:]
    X, T = torch.meshgrid(xs, ts, indexing="ij")
    xt_int = torch.stack([X.reshape(-1), T.reshape(-1)], -1)  # columns (x, t)
    tb = torch.linspace(0, T_END, n_bc + 1)[1:]
    xt_bc = torch.cat([torch.stack([torch.full_like(tb, XL), tb], -1),
                       torch.stack([torch.full_like(tb, XR), tb], -1)])
    xi = torch.linspace(XL, XR, n_ic)
    xt_ic = torch.stack([xi, torch.zeros_like(xi)], -1)
    return tuple(p.to(device) for p in (xt_int, xt_bc, xt_ic))


def losses(model, pts, lam_bc=1.0, lam_ic=1.0):
    xt_int, xt_bc, xt_ic = pts
    xt = xt_int.clone().requires_grad_(True)
    u = model(xt)
    g = grad(u, xt)
    u_t = g[:, 1]
    u_xx = grad(g[:, 0], xt)[:, 0]
    l_pde = ((u_t - ALPHA * u_xx) ** 2).mean()
    l_bc = (model(xt_bc) ** 2).mean()
    l_ic = ((model(xt_ic) - IC_SIGN * torch.sin(np.pi * xt_ic[:, 0])) ** 2).mean()
    return l_pde + lam_bc * l_bc + lam_ic * l_ic, (l_pde.item(), l_bc.item(), l_ic.item())


# ----------------------------------------------------------------- checkpoint I/O
def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def update_summary(path, name, entry):
    """Merge one model's metrics into summary_1d.json (never drops other models)."""
    s = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
    s[name] = entry
    atomic_json(s, path)


# ----------------------------------------------------------------- train / eval
CFG_KEYS = ("qubits", "layers", "emb_layers", "entangle", "n_int", "max_iter", "lam_bc", "lam_ic", "ic_sign", "seed")


def train(model, pts, a, ckpt):
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=a.max_iter,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                            tolerance_change=1e-14, history_size=50)
    cfg = {k: getattr(a, k) for k in CFG_KEYS}
    hist, start, elapsed0 = [], 1, 0.0
    if a.resume and os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=a.device, weights_only=False)
        if c.get("cfg") and c["cfg"] != cfg:
            raise SystemExit(f"checkpoint {ckpt} was made with {c['cfg']}, current {cfg}")
        model.load_state_dict(c["model"])
        if "opt" in c:
            opt.load_state_dict(c["opt"])
        else:
            print("  (old checkpoint without L-BFGS state: curvature history restarts)")
        hist = [list(h) for h in c["hist"]]
        start = c["epoch"] + 1
        elapsed0 = c.get("elapsed", 0.0)
        if "rng" in c:
            torch.set_rng_state(c["rng"])
        print(f"  resumed from {ckpt} at epoch {c['epoch']}")

    t0 = time.time()
    state = {"ep": start - 1}

    def save():
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "hist": hist,
                     "epoch": state["ep"], "cfg": cfg, "rng": torch.get_rng_state(),
                     "elapsed": elapsed0 + time.time() - t0}, ckpt)

    def on_term(signum, frame):  # kill / nohup shutdown: save what we have
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)

    try:
        for ep in range(start, a.epochs + 1):
            def closure():
                opt.zero_grad()
                L, _ = losses(model, pts, a.lam_bc, a.lam_ic)
                L.backward()
                return L

            opt.step(closure)
            L, parts = losses(model, pts, a.lam_bc, a.lam_ic)
            hist.append([L.item(), *parts])
            state["ep"] = ep
            if ep % 10 == 0 or ep == start:
                el = elapsed0 + time.time() - t0
                print(f"ep {ep:3d}  loss {L.item():.4e}  pde {parts[0]:.2e} bc {parts[1]:.2e} "
                      f"ic {parts[2]:.2e}  [{el:.0f}s, {el/ep:.1f}s/ep]", flush=True)
            if ep % a.ckpt_every == 0:
                save()
    except KeyboardInterrupt:
        save()
        print(f"\n  interrupted: checkpoint saved at epoch {state['ep']} -> {ckpt}", flush=True)
        raise
    save()
    return np.array(hist), elapsed0 + time.time() - t0


@torch.no_grad()
def predict(model, t, x, device):
    X, T = np.meshgrid(x, t)  # (nt, nx)
    xt = torch.tensor(np.stack([X.ravel(), T.ravel()], -1), device=device)
    out = [model(xt[i:i + 4096]).cpu().numpy() for i in range(0, len(xt), 4096)]
    return np.concatenate(out).reshape(len(t), len(x))


def metrics(U_pred, U_ref):
    """Paper's 'L2' = relative L2 norm (checked: paper L2 / sqrt(paper 'max abs err') = 1/rms(u_ref)
    for all three models), paper's 'L_inf' = max abs error (= relative, since max|u_ref| = 1)."""
    e = U_pred - U_ref
    return {"L2_rel": float(np.linalg.norm(e) / np.linalg.norm(U_ref)),
            "Linf_abs": float(np.abs(e).max()),
            "Linf_rel": float(np.abs(e).max() / np.abs(U_ref).max()),
            "MSE": float((e ** 2).mean()),
            "RMS": float(np.sqrt((e ** 2).mean()))}


def build(name, a):
    if name == "pinn":
        return PINN()
    return TEQPINN(a.qubits, a.layers, embedding=name, emb_layers=a.emb_layers, entangle=a.entangle)


def main():
    global IC_SIGN
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", choices=["pinn", "fnn", "qnn", "all"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--max_iter", type=int, default=20, help="L-BFGS inner iterations per epoch")
    ap.add_argument("--qubits", type=int, default=6)
    ap.add_argument("--layers", type=int, default=5, help="VQC layers [ASSUMPTION: not given for 1D]")
    ap.add_argument("--emb_layers", type=int, default=None, help="QNN embedding layers (default = --layers)")
    ap.add_argument("--entangle", default="chain", choices=["chain", "ring"])
    ap.add_argument("--n_int", type=int, default=50, help="interior grid is n_int x n_int")
    ap.add_argument("--lam_bc", type=float, default=1.0)
    ap.add_argument("--lam_ic", type=float, default=1.0)
    ap.add_argument("--ic_sign", type=float, default=1.0, choices=[1.0, -1.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu | cuda | auto")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--ckpt_every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="results_1d")
    a = ap.parse_args()
    IC_SIGN = a.ic_sign
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    print(f"device={a.device} threads={torch.get_num_threads()} args={vars(a)}", flush=True)

    t, x, U_ref = rk45_reference()
    np.savez(f"{a.out}/reference_1d.npz", t=t, x=x, U=U_ref)
    pts = make_points(a.n_int, a.n_int, a.n_int, 2 * a.n_int, device=a.device)
    names = ["pinn", "fnn", "qnn"] if a.model == "all" else [a.model]
    for nm in names:
        torch.manual_seed(a.seed)
        model = build(nm, a).to(a.device)
        npar = sum(p.numel() for p in model.parameters())
        print(f"\n=== {nm}  params={npar}", flush=True)
        hist, secs = train(model, pts, a, ckpt=f"{a.out}/{nm}.pt")
        Up = predict(model, t, x, a.device)
        m = metrics(Up, U_ref)
        m.update(params=npar, total_loss=float(hist[-1, 0]), epochs=len(hist),
                 seconds=round(secs, 1), cfg={k: getattr(a, k) for k in CFG_KEYS})
        np.savez(f"{a.out}/{nm}_pred.npz", U=Up, hist=hist)
        update_summary(f"{a.out}/summary_1d.json", nm, m)
        print(json.dumps(m, indent=1), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)  # checkpoint already written by train()
