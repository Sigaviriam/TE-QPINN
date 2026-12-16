# TE-QPINN 1D: supuestos y verificación contra el paper (arXiv:2602.14596v1)

Entorno: ver [README.md](README.md) (torch 2.15 CPU, PennyLane 0.45.1, sin CUDA).
Corridas anteriores (no tocar): `~/Descargas/results_1d/`, `~/Descargas/log_1d.txt`.

## Verificado contra el paper (cambios respecto a la primera versión)

| Punto | Antes | Ahora | Evidencia |
|---|---|---|---|
| Condición inicial | `-sin(pi x)` | `+sin(pi x)` (`--ic_sign`) | Fig. 4: u ≈ +1 en x = +0,5 y ≈ -1 en x = -0,5 |
| Entrelazamiento | anillo de CNOT | cadena 0→1→…→n-1 (`--entangle`) | Figs. 2 y 3: no hay CNOT n-1→0 |
| Métrica "L2" | RMS absoluto | **L2 relativo** ‖e‖/‖u_ref‖ | L2_paper / √(número del texto) = 1,4426 para los 3 modelos = 1/rms(u_ref) |
| "Max abs error" del texto (4,5431e-7…) | — | es el **MSE** | misma relación de arriba |
| L∞ | máx. error absoluto | igual (= relativo, porque máx\|u_ref\| = 1) | barras de color de la Fig. 5 |

Estructura del circuito según las figuras: RY(φ_k) de codificación y luego L capas de
[RX, RY, RZ en cada qubit + cadena de CNOT], midiendo al final. La Fig. 2 dibuja 4 qubits y 3 capas,
y la Fig. 3 dibuja 4 qubits y 2 capas: son ilustrativas (el texto dice 6 qubits en 1D y 10 capas en 2D).

## Supuestos que siguen sin verificar [SUPUESTO]

1. Capas del VQC en 1D = 5. El paper no lo da; solo dice que "≥2 qubits y 3 capas" ya superan al PINN.
2. Embedding QNN: x en qubits pares, t en impares, RY(π·entrada); ángulos = π·⟨Z_k⟩; mismas capas que el VQC.
3. Pérdida = MSE (media). Las ecs. (1)-(3) escriben sumas, pero una pérdida de ~1e-5 con errores de ~1e-3
   solo cuadra con medias. λ_BC = λ_IC = 1.
4. "Época" = un `opt.step` de L-BFGS con max_iter = 20; init θ ~ 0,1·N(0,1).
5. Grilla: 50×50 interior + 50 por borde + 100 IC. Evaluación sobre 201(t)×401(x).

## Conteos de parámetros

- 1D (no reportados en el paper): PINN 7.851; FNN-TE-QPINN 206 (FNN) + 90 (VQC 6×5×3) = 296;
  QNN-TE-QPINN 90 + 90 = 180.
- 2D según el paper: 271 / 8.114 / 96. **No cuadran** con "4×50 tanh" + "4 qubits, 10 capas, RX-RY-RZ":
  - 271 = MLP 3→10→10→10→1 exacto (una PINN 4×50 en 2D tendría 7.901).
  - 8.114 = MLP 3→50→50→50→50→4 (8.054) + 60. Parece que la red 4×50 está dentro del FNN-TE-QPINN.
  - 96 = 4 qubits × 2 rot × (10 VQC + 2 emb), o 4 × 3 × (4 + 4). Con 3 rotaciones y 10 capas el VQC solo ya tiene 120.
  - Conclusión: los conteos 2D del paper son internamente inconsistentes con su propia descripción; hay que elegir y declararlo.

## Uso

```
python te_qpinn_1d.py --model all --epochs 150 --out results_1d          # completa
python te_qpinn_1d.py --model qnn --epochs 150 --out results_1d --resume # continúa desde qnn.pt
python plot_1d.py --dir results_1d
```
El checkpoint (`<modelo>.pt`, cada `--ckpt_every` épocas, y también al recibir SIGTERM/Ctrl-C) guarda pesos,
el estado de L-BFGS, el historial, el RNG y la configuración; `--resume` es exacto bit a bit (probado).
`summary_1d.json` se actualiza por modelo sin borrar los demás.
