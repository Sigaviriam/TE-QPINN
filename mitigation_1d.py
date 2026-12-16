"""Mitigación de errores para la inferencia 1D con ruido de hardware simulado [EXTENSIÓN, no está en el paper].

Nada usa la solución exacta: todo se estima con circuitos extra, como se haría en un equipo real.
  REM  corrección de errores de lectura. Se calibra midiendo |000000> y |111111> en los mismos qubits
       físicos (modelo "tensorizado": cada qubit con su matriz de confusión 2×2) y se invierte la
       matriz sobre la distribución de bitstrings medida.
  ZNE  extrapolación a ruido cero. El circuito U se pliega como U (U† U)^k, con factores de ruido λ = 1, 3, 5:
       mismo resultado ideal, pero 3 o 5 veces más compuertas ruidosas. Se ajusta E(λ) y se extrapola a λ = 0:
         lineal      recta por mínimos cuadrados (3 puntos)
         Richardson  parábola exacta por los 3 puntos (menos sesgo, más varianza)
       ZNE se combina siempre con REM.
En QNN-TE-QPINN, cada variante mitiga también los <Z_k> del embedding antes de pasarlos al VQC.

Todos los circuitos se transpilan con optimization_level = 0 y la misma disposición de qubits físicos,
para que el transpilador no cancele el plegado U†U. La disposición se elige una vez con optimization_level = 3.

Uso:
  python mitigation_1d.py --backend FakeTorino --shots 100000
  python mitigation_1d.py --check_folding          # comprueba sin ruido que el plegado no cambia el resultado
Salida: results_qiskit_1d/summary_mitigation.json
"""
import sys as _sys
for _s in (_sys.stdout, _sys.stderr):  # Windows: logs redirigidos usan cp1252 y fallan con λ, ∞, ±
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
import argparse, json, os, time
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

import qiskit_1d as Q
import te_qpinn_1d as T

SCALES = (1, 3, 5)


def fold(qc, lam):
    """U (U† U)^k con lam = 2k + 1 (plegado global)."""
    k = (lam - 1) // 2
    out = qc.copy()
    inv = qc.inverse()
    for _ in range(k):
        out.compose(inv, inplace=True)
        out.compose(qc, inplace=True)
    return out


class Mitigator:
    def __init__(self, q, backend_name, ideal=False, seed=0):
        from qiskit_ibm_runtime import fake_provider
        self.q, self.n = q, q.n
        b = getattr(fake_provider, backend_name)()
        self.backend_name = b.name
        self.sim = AerSimulator(method="statevector") if ideal else AerSimulator.from_backend(b, method="density_matrix")
        c = q.vqc.copy()
        c.measure_all()
        tc = transpile(c, backend=b, optimization_level=3, seed_transpiler=0)
        self.phys = [int(i) for i in tc.layout.final_index_layout()[:self.n]]
        logical = {"vqc": q.vqc} if q.embedding == "fnn" else {"vqc": q.vqc, "emb": q.emb}
        self.templates, self.info = {}, {}
        for kind, circ in logical.items():
            self.templates[kind] = {}
            for lam in SCALES:
                f = fold(circ, lam)
                f.measure_all()
                t = transpile(f, backend=b, optimization_level=0, initial_layout=self.phys, seed_transpiler=0)
                self.templates[kind][lam] = t
                ops = t.count_ops()
                self.info[f"{kind}_lambda{lam}"] = {"depth": t.depth(),
                                                    "two_qubit_gates": int(sum(v for o, v in ops.items() if o in ("cz", "ecr", "cx")))}
        self.b = b
        self.seed = seed

    # ---- calibración de lectura
    def calibrate_readout(self, shots):
        circs = []
        for bit in (0, 1):
            c = QuantumCircuit(self.n)
            if bit:
                c.x(range(self.n))
            c.measure_all()
            circs.append(transpile(c, backend=self.b, optimization_level=0, initial_layout=self.phys))
        counts = self.sim.run(circs, shots=shots, seed_simulator=self.seed + 1).result().get_counts()
        e0 = np.zeros(self.n)
        e1 = np.zeros(self.n)
        for k in range(self.n):
            e0[k] = sum(v for b_, v in counts[0].items() if b_.replace(" ", "")[self.n - 1 - k] == "1") / shots
            e1[k] = sum(v for b_, v in counts[1].items() if b_.replace(" ", "")[self.n - 1 - k] == "0") / shots
        # A_k[medido, preparado]
        self.Ainv = [np.linalg.inv(np.array([[1 - e0[k], e1[k]], [e0[k], 1 - e1[k]]])) for k in range(self.n)]
        self.readout = {"p(1|0)": e0.tolist(), "p(0|1)": e1.tolist()}
        return self.readout

    # ---- distribuciones y observables
    def probs(self, counts, shots):
        """Vector de 2^n probabilidades como tensor con ejes [bit del qubit n-1, ..., qubit 0]."""
        p = np.zeros(2 ** self.n)
        for b_, v in counts.items():
            p[int(b_.replace(" ", ""), 2)] = v / shots
        return p.reshape([2] * self.n)

    def rem(self, P):
        for k in range(self.n):
            P = np.moveaxis(np.tensordot(self.Ainv[k], P, axes=([1], [self.n - 1 - k])), 0, self.n - 1 - k)
        return P

    def parity(self, P):
        idx = np.indices(P.shape).sum(0) % 2
        return float((P * (1 - 2 * idx)).sum())

    def zk(self, P):
        return np.array([float((P * (1 - 2 * np.indices(P.shape)[self.n - 1 - k])).sum()) for k in range(self.n)])

    def run(self, kind, binds, lam, shots, seed):
        circs = [self.templates[kind][lam].assign_parameters(bd) for bd in binds]
        counts = self.sim.run(circs, shots=shots, seed_simulator=seed).result().get_counts()
        if isinstance(counts, dict):
            counts = [counts]
        return [self.probs(c, shots) for c in counts]


def extrapolate(E):
    """E: dict lam -> array de valores. Devuelve (lineal, Richardson) en lam = 0."""
    lams = np.array(SCALES, float)
    Y = np.stack([E[l] for l in SCALES], 0)
    shape = Y.shape[1:]
    Y = Y.reshape(len(SCALES), -1)                     # polyfit admite a lo sumo 2D
    lin = np.polyfit(lams, Y, 1)[-1].reshape(shape)
    rich = np.polyfit(lams, Y, 2)[-1].reshape(shape)
    return lin, rich


def mitigated_predictions(M, xt, shots, seed):
    """Predicciones u(x,t) para las variantes: raw, REM, ZNE lineal + REM, ZNE Richardson + REM."""
    q = M.q
    if q.embedding == "fnn":
        phis = {v: q.angles_exact(xt) for v in ("raw", "rem", "zne_lin", "zne_rich")}
    else:
        Z = {}
        for lam in SCALES:
            P = M.run("emb", [q._emb_binds(p) for p in xt], lam, shots, seed + lam)
            Z[(lam, "raw")] = np.array([M.zk(p) for p in P])
            Z[(lam, "rem")] = np.array([M.zk(M.rem(p)) for p in P])
        lin, rich = extrapolate({l: Z[(l, "rem")] for l in SCALES})
        clip = lambda a: np.clip(a, -1, 1)
        phis = {"raw": np.pi * Z[(1, "raw")], "rem": np.pi * clip(Z[(1, "rem")]),
                "zne_lin": np.pi * clip(lin), "zne_rich": np.pi * clip(rich)}
    out = {}
    # raw y REM: una corrida con lam = 1 (en FNN comparten ángulos, así que comparten corrida)
    P = M.run("vqc", [q._vqc_binds(ph) for ph in phis["raw"]], 1, shots, seed + 100)
    out["raw"] = np.array([M.parity(p) for p in P])
    if q.embedding == "fnn":
        out["rem"] = np.array([M.parity(M.rem(p)) for p in P])
    else:
        P = M.run("vqc", [q._vqc_binds(ph) for ph in phis["rem"]], 1, shots, seed + 200)
        out["rem"] = np.array([M.parity(M.rem(p)) for p in P])
    def zne_curve(ph, s):
        E = {}
        for lam in SCALES:
            P = M.run("vqc", [q._vqc_binds(x) for x in ph], lam, shots, s + lam)
            E[lam] = np.array([M.parity(M.rem(p)) for p in P])
        return E

    if q.embedding == "fnn":  # mismos ángulos: una sola curva E(λ) sirve para las dos extrapolaciones
        out["zne_lin"], out["zne_rich"] = extrapolate(zne_curve(phis["raw"], seed + 300))
    else:                     # en QNN cada variante entra con sus propios ángulos mitigados
        out["zne_lin"] = extrapolate(zne_curve(phis["zne_lin"], seed + 300))[0]
        out["zne_rich"] = extrapolate(zne_curve(phis["zne_rich"], seed + 400))[1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_1d_L3")
    ap.add_argument("--models", nargs="+", default=["fnn", "qnn"])
    ap.add_argument("--backend", default="FakeTorino")
    ap.add_argument("--shots", type=int, default=100000)
    ap.add_argument("--cal_shots", type=int, default=200000)
    ap.add_argument("--sub_t", type=int, default=10)
    ap.add_argument("--sub_x", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--check_folding", action="store_true")
    ap.add_argument("--out", default="results_qiskit_1d")
    a = ap.parse_args()

    r = np.load(f"{a.dir}/reference_1d.npz")
    ti, xi = np.arange(0, len(r["t"]), a.sub_t), np.arange(0, len(r["x"]), a.sub_x)
    X, Tm = np.meshgrid(r["x"][xi], r["t"][ti])
    xt = np.stack([X.ravel(), Tm.ravel()], -1)
    ref = r["U"][np.ix_(ti, xi)].ravel()
    print(f"evaluación: {len(xt)} puntos; backend {a.backend}; shots {a.shots}", flush=True)

    if a.check_folding:  # sin ruido, las 3 versiones plegadas deben dar el mismo <Z...Z> que el circuito original
        from qiskit.quantum_info import Statevector
        q = Q.QiskitTEQPINN(f"{a.dir}/fnn.pt")
        ph = q.angles_exact(xt[:5])
        for lam in SCALES:
            vals = [Statevector(fold(q.vqc, lam).assign_parameters(q._vqc_binds(p))).expectation_value(q.ZZ).real for p in ph]
            print(f"lambda {lam}: {np.round(vals, 12)}")
        return

    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/summary_mitigation.json"
    S = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for m in a.models:
        t0 = time.time()
        q = Q.QiskitTEQPINN(f"{a.dir}/{m}.pt")
        u_sv = q.predict_statevector(xt)
        M = Mitigator(q, a.backend, seed=a.seed)
        cal = M.calibrate_readout(a.cal_shots)
        print(f"{M.backend_name}/{m}: qubits físicos {M.phys}; circuitos {json.dumps(M.info)}", flush=True)
        print(f"  lectura p(1|0) {np.round(cal['p(1|0)'], 4).tolist()}  p(0|1) {np.round(cal['p(0|1)'], 4).tolist()}", flush=True)
        preds = mitigated_predictions(M, xt, a.shots, a.seed * 1000)
        res = {"backend": M.backend_name, "shots": a.shots, "points": len(xt), "physical_qubits": M.phys,
               "circuits": M.info, "readout": cal, "exact_statevector": Q.err(u_sv, ref), "variants": {}}
        for v, u in preds.items():
            f = float(np.dot(u, u_sv) / np.dot(u_sv, u_sv))
            res["variants"][v] = {**Q.err(u, ref), "vs_exact": Q.err(u, u_sv), "scale_fit": f}
            print(f"  {v:9s} L2 {res['variants'][v]['L2_rel']:.3e}  Linf {res['variants'][v]['Linf_abs']:.3e}  "
                  f"factor f {f:.4f}", flush=True)
        res["seconds"] = round(time.time() - t0, 1)
        S[f"{M.backend_name}/{m}"] = res
        T.atomic_json(S, path)
        print(f"  [{res['seconds']}s]", flush=True)


if __name__ == "__main__":
    main()
