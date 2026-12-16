"""TE-QPINN 1D en Qiskit: reconstrucción, validación e inferencia con shots.

Extensión propia (no está en el paper, que solo simula sin ruido y sin shots):
  1. Reconstruye en Qiskit los circuitos entrenados (results_1d_L3/{fnn,qnn}.pt). El entrenamiento
     sigue siendo el de PennyLane/torch; aquí solo se hace inferencia.
       FNN-TE-QPINN: la red clásica (torch) calcula los ángulos; Qiskit corre el VQC.
       QNN-TE-QPINN: Qiskit corre los dos circuitos (embedding y VQC).
  2. Valida con Statevector que Qiskit da la misma u(t,x) que PennyLane (diferencia esperada ~1e-12).
  3. Inferencia en AerSimulator con shots: <Z⊗…⊗Z> se estima con la paridad de los bits medidos.
     En QNN, los <Z_k> del embedding también se estiman con shots, así que el ruido se propaga.
     Se reporta cómo empeoran L2 rel y L∞ (contra RK45) al bajar el número de shots.

Convenciones verificadas: RX/RY/RZ de Qiskit y PennyLane son exp(-iθP/2); CNOT k→k+1.
Qiskit ordena los qubits al revés (little-endian), lo que no cambia <Z⊗…⊗Z>. Para los <Z_k>
del embedding, cada qubit se lee con su propio índice.

Ruido de hardware (opcional, --backend): AerSimulator.from_backend con la calibración guardada de un
equipo IBM (qiskit_ibm_runtime.fake_provider, p. ej. FakeTorino, FakeBrisbane). Los circuitos se transpilan
a las compuertas nativas y la conectividad del equipo, y se simulan con matriz densidad (errores de
compuertas, T1/T2 y lectura de la calibración). No es hardware real ni requiere cuenta.

Uso:
  python qiskit_1d.py --validate                       # solo paso 2
  python qiskit_1d.py --shots 100 1000 10000 100000 1000000 --repeats 3
  python qiskit_1d.py --backend FakeTorino --shots 1000 10000 100000 1000000 --repeats 2
Salida: results_qiskit_1d/summary.json (ideal) o summary_noise.json (con --backend), y figuras.
"""
import sys as _sys
for _s in (_sys.stdout, _sys.stderr):  # Windows: logs redirigidos usan cp1252 y fallan con λ, ∞, ±
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
import argparse, json, os, time
import numpy as np
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector, SparsePauliOp
from qiskit_aer import AerSimulator

import te_qpinn_1d as T

torch.set_default_dtype(torch.float64)


# ----------------------------------------------------------------- circuitos
def hea_qiskit(qc, w, n):
    """Una capa HEA (Figs. 2-3): RX RY RZ en cada qubit + cadena de CNOT k→k+1."""
    for k in range(n):
        qc.rx(w[3 * k + 0], k)
        qc.ry(w[3 * k + 1], k)
        qc.rz(w[3 * k + 2], k)
    for k in range(n - 1):
        qc.cx(k, k + 1)


def vqc_circuit(n, L):
    """RY(phi_k) de codificación + L capas HEA. Parámetros: phi (n), theta (L*n*3)."""
    phi, th = ParameterVector("phi", n), ParameterVector("th", L * n * 3)
    qc = QuantumCircuit(n)
    for k in range(n):
        qc.ry(phi[k], k)
    for l in range(L):
        hea_qiskit(qc, th[l * n * 3:(l + 1) * n * 3], n)
    return qc, phi, th


def emb_circuit(n, L):
    """Embedding QNN: RY(pi * x) en qubits pares, RY(pi * t) en impares [mismo SUPUESTO que en 1D] + L capas."""
    xt, th = ParameterVector("xt", 2), ParameterVector("te", L * n * 3)
    qc = QuantumCircuit(n)
    for k in range(n):
        qc.ry(np.pi * xt[k % 2], k)
    for l in range(L):
        hea_qiskit(qc, th[l * n * 3:(l + 1) * n * 3], n)
    return qc, xt, th


class QiskitTEQPINN:
    def __init__(self, ckpt):
        c = torch.load(ckpt, weights_only=False)
        cfg = c["cfg"]
        if cfg["entangle"] != "chain":
            raise SystemExit("solo está implementada la cadena de CNOT")
        self.n, self.L = cfg["qubits"], cfg["layers"]
        self.embedding = "fnn" if "emb.0.weight" in c["model"] else "qnn"
        # modelo PennyLane original, para validar y para la red clásica del FNN
        self.pl = T.TEQPINN(self.n, self.L, self.embedding, cfg["emb_layers"], cfg["entangle"])
        self.pl.load_state_dict(c["model"])
        self.pl.eval()
        self.theta_var = c["model"]["theta_var"].numpy().reshape(-1)  # (L, n, 3) -> orden l, k, rot
        self.vqc, self.p_phi, self.p_th = vqc_circuit(self.n, self.L)
        if self.embedding == "qnn":
            self.theta_emb = c["model"]["theta_emb"].numpy().reshape(-1)
            Le = c["model"]["theta_emb"].shape[0]
            self.emb, self.p_xt, self.p_te = emb_circuit(self.n, Le)
        self.backend_name, self.sim = None, None
        self.ZZ = SparsePauliOp("Z" * self.n)
        self.Zk = [SparsePauliOp.from_sparse_list([("Z", [k], 1.0)], self.n) for k in range(self.n)]

    # --- ángulos
    def angles_exact(self, xt):
        """Ángulos phi con el embedding evaluado sin shots (Statevector en QNN, torch en FNN)."""
        if self.embedding == "fnn":
            with torch.no_grad():
                return (np.pi * self.pl.emb(torch.tensor(xt))).numpy()
        out = np.empty((len(xt), self.n))
        for i, p in enumerate(xt):
            sv = Statevector(self.emb.assign_parameters(self._emb_binds(p)))
            out[i] = [sv.expectation_value(z).real for z in self.Zk]
        return np.pi * out

    def _emb_binds(self, p):
        return {self.p_xt: list(p), self.p_te: list(self.theta_emb)}

    def _vqc_binds(self, phi):
        return {self.p_phi: list(phi), self.p_th: list(self.theta_var)}

    # --- inferencia exacta
    def predict_statevector(self, xt):
        phis = self.angles_exact(xt)
        return np.array([Statevector(self.vqc.assign_parameters(self._vqc_binds(ph))).expectation_value(self.ZZ).real
                         for ph in phis])

    # --- ruido de hardware
    def use_backend(self, name, opt_level=3):
        """Transpila una sola vez (con parámetros libres) al equipo simulado y prepara el simulador con ruido."""
        from qiskit_ibm_runtime import fake_provider
        b = getattr(fake_provider, name)()
        self.backend_name = b.name
        self.sim = AerSimulator.from_backend(b, method="density_matrix")
        self.templates, self.transpile_info = {}, {}
        circs = {"vqc": self.vqc} if self.embedding == "fnn" else {"vqc": self.vqc, "emb": self.emb}
        for k, c in circs.items():
            c = c.copy()
            c.measure_all()
            tc = transpile(c, backend=b, optimization_level=opt_level, seed_transpiler=0)
            self.templates[k] = tc
            ops = dict(tc.count_ops())
            self.transpile_info[k] = {"depth": tc.depth(), "ops": {o: int(v) for o, v in ops.items()},
                                      "physical_qubits": [int(i) for i in tc.layout.final_index_layout()[:self.n]]}
        return self.transpile_info

    def _circ(self, kind, binds):
        if self.sim is None:
            qc = (self.vqc if kind == "vqc" else self.emb).assign_parameters(binds)
            qc.measure_all()
            return qc
        return self.templates[kind].assign_parameters(binds)

    # --- inferencia con shots
    def predict_shots(self, xt, shots, seed):
        sim = self.sim or AerSimulator(method="statevector")
        if self.embedding == "fnn":
            phis = self.angles_exact(xt)                      # la red clásica no tiene shots
        else:
            circs = [self._circ("emb", self._emb_binds(p)) for p in xt]
            counts = sim.run(circs, shots=shots, seed_simulator=seed).result().get_counts()
            phis = np.pi * np.array([z_means(cn, self.n, shots) for cn in counts])
        circs = [self._circ("vqc", self._vqc_binds(ph)) for ph in phis]
        counts = sim.run(circs, shots=shots, seed_simulator=seed + 7919).result().get_counts()
        return np.array([parity_mean(cn, shots) for cn in counts])


def parity_mean(counts, shots):
    """<Z⊗…⊗Z> estimado: media de (-1)^(número de unos)."""
    return sum(v * (1 - 2 * (b.replace(" ", "").count("1") % 2)) for b, v in counts.items()) / shots


def z_means(counts, n, shots):
    """<Z_k> estimado para cada qubit k. Qiskit escribe el bit del qubit k en la posición n-1-k."""
    m = np.zeros(n)
    for b, v in counts.items():
        b = b.replace(" ", "")
        for k in range(n):
            m[k] += v * (1 - 2 * int(b[n - 1 - k]))
    return m / shots


# ----------------------------------------------------------------- métricas y principal
def err(u, ref):
    e = u - ref
    return {"L2_rel": float(np.linalg.norm(e) / np.linalg.norm(ref)), "Linf_abs": float(np.abs(e).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_1d_L3")
    ap.add_argument("--models", nargs="+", default=["fnn", "qnn"])
    ap.add_argument("--sub_t", type=int, default=10, help="1 de cada sub_t tiempos de la referencia (201)")
    ap.add_argument("--sub_x", type=int, default=10, help="1 de cada sub_x puntos x de la referencia (401)")
    ap.add_argument("--validate", action="store_true", help="solo validación Statevector vs PennyLane")
    ap.add_argument("--shots", type=int, nargs="+", default=[100, 1000, 10000, 100000, 1000000])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--backend", default=None, help="equipo IBM simulado con ruido, p. ej. FakeTorino o FakeBrisbane")
    ap.add_argument("--out", default="results_qiskit_1d")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    r = np.load(f"{a.dir}/reference_1d.npz")
    ti, xi = np.arange(0, len(r["t"]), a.sub_t), np.arange(0, len(r["x"]), a.sub_x)
    t, x, U = r["t"][ti], r["x"][xi], r["U"][np.ix_(ti, xi)]
    X, Tm = np.meshgrid(x, t)
    xt = np.stack([X.ravel(), Tm.ravel()], -1)           # columnas (x, t), como en te_qpinn_1d
    ref = U.ravel()
    print(f"evaluación: {len(t)} tiempos × {len(x)} x = {len(xt)} puntos", flush=True)

    path = f"{a.out}/summary.json" if not a.backend else f"{a.out}/summary_noise.json"
    S = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for m in a.models:
        q = QiskitTEQPINN(f"{a.dir}/{m}.pt")
        key = m
        if a.backend:
            info = q.use_backend(a.backend)
            key = f"{q.backend_name}/{m}"
            print(f"{key}: transpilado {json.dumps(info)}", flush=True)
        t0 = time.time()
        with torch.no_grad():
            u_pl = q.pl(torch.tensor(xt)).numpy()
        u_sv = q.predict_statevector(xt)
        d = float(np.abs(u_sv - u_pl).max())
        res = S.get(key, {})
        if a.backend:
            res["backend"], res["transpile"] = q.backend_name, q.transpile_info
        res.update(points=len(xt), qubits=q.n, layers=q.L,
                   validation={"max_abs_diff_qiskit_vs_pennylane": d, "seconds": round(time.time() - t0, 1)},
                   exact_pennylane=err(u_pl, ref), exact_qiskit=err(u_sv, ref))
        print(f"{m}: |u_qiskit - u_pennylane|max = {d:.2e}   exacto: L2 {res['exact_qiskit']['L2_rel']:.3e} "
              f"Linf {res['exact_qiskit']['Linf_abs']:.3e}  [{time.time()-t0:.0f}s]", flush=True)
        if not a.validate:
            res["shots"] = {}
            for s in a.shots:
                t1, reps = time.time(), []
                for rep in range(a.repeats):
                    u = q.predict_shots(xt, s, seed=1000 * rep + 1)
                    # factor f que mejor ajusta u ≈ f·u_exacto: mide la contracción global por ruido
                    f = float(np.dot(u, u_sv) / np.dot(u_sv, u_sv))
                    reps.append({**err(u, ref), "vs_exact": err(u, u_sv), "scale_fit": f,
                                 "rescaled": err(u / f, ref)})
                agg = {k: [float(np.mean([e[k] for e in reps])), float(np.std([e[k] for e in reps]))]
                       for k in ("L2_rel", "Linf_abs")}
                res["shots"][str(s)] = {"mean_std": agg, "repeats": reps, "seconds": round(time.time() - t1, 1)}
                fs = np.mean([e["scale_fit"] for e in reps])
                l2r = np.mean([e["rescaled"]["L2_rel"] for e in reps])
                print(f"  shots {s:>8d}: L2 {agg['L2_rel'][0]:.3e} ± {agg['L2_rel'][1]:.1e}  "
                      f"Linf {agg['Linf_abs'][0]:.3e} ± {agg['Linf_abs'][1]:.1e}  "
                      f"factor f {fs:.4f}  L2 tras dividir por f {l2r:.3e}  [{time.time()-t1:.0f}s]", flush=True)
        S[key] = res
        T.atomic_json(S, path)
    if not a.validate:
        if a.backend:
            plot_noise(a.out)
        else:
            plot(S, a.out)


def plot(S, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, c in zip(S, ["C0", "C1", "C2"]):
        if "shots" not in S[m]:
            continue
        sh = sorted(int(s) for s in S[m]["shots"])
        for ax, k in zip(axs, ("L2_rel", "Linf_abs")):
            mu = [S[m]["shots"][str(s)]["mean_std"][k][0] for s in sh]
            sd = [S[m]["shots"][str(s)]["mean_std"][k][1] for s in sh]
            ax.errorbar(sh, mu, yerr=sd, marker="o", color=c, label=f"{m.upper()} con shots")
            ax.axhline(S[m]["exact_qiskit"][k], color=c, ls="--", label=f"{m.upper()} exacto (Statevector)")
    for ax, k in zip(axs, ("L2 relativo", "L∞ (máx. error absoluto)")):
        ax.set(xscale="log", yscale="log", xlabel="shots por circuito", ylabel=k, title=f"{k} frente a RK45")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_shots.png", dpi=150)
    plt.close(fig)


def plot_noise(out):
    """L2 rel frente a shots: ideal (summary.json) y cada equipo simulado con ruido (summary_noise.json)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ideal = json.load(open(f"{out}/summary.json", encoding="utf-8")) if os.path.exists(f"{out}/summary.json") else {}
    noisy = json.load(open(f"{out}/summary_noise.json", encoding="utf-8"))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, m in zip(axs, ("fnn", "qnn")):
        curves = ([("ideal (sin ruido)", ideal[m])] if m in ideal else []) + \
                 [(k.split("/")[0], v) for k, v in noisy.items() if k.endswith("/" + m)]
        for (lab, r), c in zip(curves, ["k", "C3", "C2", "C4"]):
            if "shots" not in r:
                continue
            sh = sorted(int(s) for s in r["shots"])
            ax.errorbar(sh, [r["shots"][str(s)]["mean_std"]["L2_rel"][0] for s in sh],
                        yerr=[r["shots"][str(s)]["mean_std"]["L2_rel"][1] for s in sh], marker="o", color=c, label=lab)
        if m in ideal:
            ax.axhline(ideal[m]["exact_qiskit"]["L2_rel"], color="gray", ls="--", label="exacto (Statevector)")
        ax.set(xscale="log", yscale="log", xlabel="shots por circuito", ylabel="L2 relativo frente a RK45",
               title=f"{m.upper()}-TE-QPINN 1D")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_noise.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
