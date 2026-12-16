# TE-QPINN 2D: supuestos y verificación (03_models_2d.py)

## Verificado contra el paper
- **Puntos de colocación = grilla 50×50×50** en [-1,1]²×[0,0,1]:
  IC 50·50 = 2.500; BC 196 nodos de borde × 49 tiempos = 9.604; interior 48·48·49 = 112.896; total 125.000.
  Los conteos salen exactos (`make_points(50)`).
- **IC gaussiana u₀ = exp(-(x²+y²)/(2σ²)) con σ² = 0,05**, es decir exp(-10 r²). Los picos del RK45 en
  t = 0 / 0,039 / 0,058 / 0,097 son 1,000 / 0,502 / 0,404 / 0,288; la Fig. 7 da ≈ 0,99 / 0,51 / 0,40 / 0,285.
- **Acumulación por bloques exacta**: cada bloque aporta Σr²/N_conjunto y hace backward(); la diferencia
  relativa del gradiente frente al lote completo es ~1e-16 en los 3 modelos (`--check_chunking`).

## Supuestos [SUPUESTO]
1. Entradas normalizadas a [-1,1]³ (t' = 2t/0,1 − 1) en los tres modelos; sin esto t casi no mueve los ángulos.
2. Embedding QNN: el qubit k codifica la entrada k mod 3 (x, y, t, x) con RY(π·entrada).
3. VQC: 4 qubits, 10 capas RX-RY-RZ + cadena de CNOT (igual que en 1D); el embedding QNN tiene las mismas capas.
4. Pérdida = MSE por conjunto, λ = 1, L-BFGS max_iter = 20, 150 épocas.
5. Referencia RK45 sobre 101×101 en (x,y) y 51 tiempos; la evaluación se hace en esa grilla.

## Inconsistencias del paper (hay que elegir y declarar)
- **Parámetros**: el paper reporta 271 / 8.114 / 96. Con la arquitectura del texto salen 7.901 / 314 / 240.
  - 271 = MLP 3→10→10→10→1 exacto.
  - 8.114 = MLP 3→4×50→4 (8.054) + 60.
  - 96 = 4×2×(10+2) o 4×3×(4+4).
  - Con `--pinn_hidden/--pinn_width/--fnn_hidden/--fnn_width/--emb_layers` se puede probar cualquier
    variante; por defecto se sigue el texto.
- **Métricas 2D**: el paper da L2 = 0,71–0,96 y L∞ = 0,53–0,86, pero sus mapas de error (Fig. 8) tienen
  máximos de 1e-3 a 6e-2. Eso no es compatible con un L2 relativo. Una hipótesis: L2 = ‖e‖₂ sin normalizar sobre los
  125.000 puntos (0,71/√125000 ≈ 2e-3 RMS). Por eso el script reporta L2_rel, L2_abs_norm, RMS, MSE y L∞.
- **Fig. 8 muestra t = 0,485**, fuera del dominio t ∈ [0, 0,1].

## Memoria y costo (CPU, 7,7 GB RAM)
- **¡Cuidado!** Una evaluación con 125.000 puntos y bloques de 5.000 agotó la RAM y el kernel (OOM) mató
  la corrida 1D que corría en paralelo. En esta máquina hay que usar `--chunk` ≤ 1000–2000 y no
  correr el 2D a la vez que otra corrida.
- Medido (CPU, 4 hilos, grilla 25³ y extrapolado ×8 a 125.000 puntos; L-BFGS ≈ 21 evaluaciones + 1 por época):

| modelo | RAM pico (chunk 1000 / 2000) | s por eval (125k) | min/época | 150 épocas |
|---|---|---|---|---|
| PINN 4×50 | 0,46 / 0,51 GB | ~2 | ~0,7 | ~2 h |
| FNN-TE-QPINN | 0,83 / 1,30 GB | ~42 | ~15 | ~38 h |
| QNN-TE-QPINN | 1,29 / 2,15 GB | ~82 | ~30 | ~75 h |

  En secuencia son unas 115 h (≈ 5 días). Con chunk 5000, QNN necesitaría unos 4,7 GB: eso explica el OOM.
- El checkpoint se guarda cada época (`--ckpt_every 1`), con estado de L-BFGS; `--resume` continúa desde ahí.

## Corrida reducida `results_2d_n25/` (terminada el 2026-12-10; no es la configuración del paper)
Comando: `--model all --epochs 150 --n_grid 25 --chunk 2000 --qubits 4 --layers 10`
(15.625 puntos de colocación en vez de 125.000; CPU, 4 hilos). Log: `log_2d_n25.txt`.
Métricas evaluadas contra RK45 en una grilla de 51×101×101 (L2 = L2 relativo, L∞ = máximo error absoluto).

| modelo | params | loss | L2 rel | L∞ abs | tiempo | paper (loss / L2 / L∞) |
|---|---|---|---|---|---|---|
| PINN | 7.901 | 1,31e-4 | 1,59e-2 | 1,91e-2 | 8 min | 3,97e-3 / 0,962 / 0,855 |
| FNN-TE-QPINN | 314 | 1,42e-4 | 2,35e-2 | 6,10e-2 | 4,3 h | 1,20e-4 / 0,710 / 0,534 |
| QNN-TE-QPINN | 240 | 3,29e-2 | 0,858 | 0,952 | 9,3 h | 1,63 / 0,860 / 0,591 |

- **No se afirma replicación.** Las pérdidas de PINN y FNN están en el orden del paper, pero
  nuestros L2 y L∞ son ~30–40× menores que los reportados. Como se explica arriba, los L2 del paper
  (0,7–0,96) no concuerdan con los mapas de error de su Fig. 8.
- PINN y FNN **siguen bajando** a la época 150 (`fig_loss_2d.png`), así que no han convergido.
- **QNN se estanca** desde la época ~20 en loss ≈ 3,29e-2, dominada por IC ≈ 3,1e-2. Para comparar:
  la media de u0² sobre el dominio es ≈ 0,039, que es la pérdida IC de un modelo que predice 0. O sea,
  QNN casi no aprende la gaussiana inicial. Hipótesis por probar con un experimento corto: falta de
  expresividad con 4 qubits, o una meseta de gradientes.
- Figuras: `python plot_2d.py --dir results_2d_n25` genera `fig7_reference.png`, `fig8_<modelo>.png`
  y `fig_loss_2d.png`. [SUPUESTO] Los mapas usan t = 0, 0,05 y 0,1, porque el t = 0,485 de la Fig. 8
  del paper cae fuera de su dominio.

### Diagnóstico de QNN (`diag_qnn_2d.py`, resultados en `diag_qnn_2d/`, 13 min en CPU)
- **QNN aprende una solución casi constante.** En t = 0 predice entre 0,030 y 0,048, cuando u0 va de 0 a 1.
  Su pérdida IC (3,11e-2) es prácticamente la de la mejor constante (3,10e-2). Una constante pequeña
  cumple casi exactamente la PDE y los bordes, así que es un mínimo local trivial.
- **No es falta de expresividad.** Ajustando solo la condición inicial (sin PDE ni BC, 50 épocas L-BFGS),
  la misma arquitectura (4 qubits, 10+10 capas) llega a una pérdida IC de 1,6e-7 y L2 rel de 2,1e-3,
  mejor que FNN-TE-QPINN (9,5e-7).
- **No es una meseta de gradientes al inicio.** La varianza de los gradientes es 1e-3–2e-3 con 4 qubits.
  Con 6 qubits baja unas 7 veces (2e-4), pero sigue lejos de cero.
- **Conclusión (hipótesis):** el fallo está en la optimización conjunta. Con λ = 1, L-BFGS cae en la
  solución trivial, que es una falla clásica de las PINN. Que el L2 de QNN coincida con el del paper
  (0,858 frente a 0,860) sugiere que el QNN del paper cayó en el mismo mínimo, pero no se puede
  confirmar con lo que publica.
- Pruebas posibles (cortas): más peso a la IC (`--lam_ic`), varias semillas, o preentrenar con la IC.

### Pruebas para escapar del mínimo (`exp_qnn_2d.py`, grilla 15³, 30 épocas)
base L2 0,860 · λ_ic = 10 L2 0,679 (pero PDE 45× peor) · preentreno IC L2 0,867. Con el preentreno,
la IC pasa de 1,4e-7 a 2,95e-2 en la primera época conjunta. Hipótesis: el embedding QNN no representa
bien la dependencia en t. Detalle en `INFORME_TE-QPINN.md`, sección 4.
Confirmado con un ajuste supervisado de la solución RK45 completa (`diag_qnn_2d.py --test solfit`):
QNN L2 0,145 (error alto en t = 0 y t = 0,1, bajo a mitad) frente a FNN 0,011. El límite es la dependencia
temporal del embedding QNN [con nuestro SUPUESTO de codificación: qubit k ← entrada k mod 3].

### Codificaciones alternativas del embedding QNN (`--qnn_encoding`, experimento propio)
mod3 (por defecto; misma salida que antes), t2, full, reupload, reupload_full. En el ajuste supervisado,
ninguna supera claramente a mod3 (mejor: t2 con L2 0,138 frente a 0,145). En el entrenamiento PINN, t2 se
estanca igual (L2 0,860). Las variantes no se guardan en `cfg` cuando se usa mod3, así que los checkpoints
viejos siguen siendo compatibles con `--resume`.
