# Estudio de reproducibilidad de TE-QPINN (1D, 2D y extensión a Qiskit)

Paper: Tran et al., *Quantum-Assisted Trainable-Embedding PINNs for Parabolic PDEs*, arXiv:2602.14596v1.
Fecha: 2026-12-12. Entrenamiento con simulación clásica exacta de los circuitos (PennyLane 0.45.1,
`default.qubit`, backprop; torch 2.15 en CPU). Inferencia adicional en Qiskit 2.6.3 / Qiskit Aer 0.18.4.
Detalle técnico en [README_1d.md](README_1d.md) y [README_2d.md](README_2d.md).

## Conclusión

- **1D: se reproduce en orden de magnitud.** Con 3 semillas, la media del error L2 de cada modelo coincide
  con el paper dentro de un factor menor que 2 (PINN 9,7e-4, FNN 1,0e-3, QNN 2,1e-3; paper 1,0e-3, 9,7e-4,
  3,4e-3). El orden entre modelos **no es robusto**: FNN < PINN < QNN solo sale con la semilla 0; PINN y FNN
  quedan empatados dentro de la dispersión, y QNN es el peor en promedio pero no en todas las semillas.
- **2D: no se reproduce.** PINN y FNN-TE-QPINN resuelven bien el problema, con errores L2 ~20–60× menores que
  los publicados. Las métricas 2D del paper son internamente inconsistentes con sus propias figuras y
  conteos de parámetros (sección 6). QNN-TE-QPINN coincide con el paper en L2 (~0,86), pero porque cae en
  una solución casi constante. El diagnóstico (secciones 3–4) muestra que su embedding cuántico de
  4 qubits no puede representar la solución 2D.
- **Aporte adicional (no está en el paper):** inferencia 1D en Qiskit con shots, ruido de equipos IBM
  simulados y mitigación de errores (sección 5).

## Resumen

| Caso | ¿Replica el paper? | Comentario |
|---|---|---|
| 1D (ecuación de calor) | **Sí, en orden de magnitud** | Con 3 semillas, errores L2 y L∞ medios de los 3 modelos dentro de un factor < 2 del paper. El ranking del paper (FNN < PINN < QNN) solo aparece con la semilla 0. |
| 2D (versión reducida) | **No** | Pérdidas de PINN y FNN en el orden del paper, pero errores L2 ~30–60× menores. QNN coincide en L2 (0,858 frente a 0,860), pero porque aprende una solución casi constante. Las métricas 2D del paper son internamente inconsistentes. |
| 2D (grilla completa 50³) | **No** | PINN: L2 1,63e-2 (paper 0,962); FNN: L2 3,48e-2 (paper 0,710), ~20–60× menores. Aquí FNN queda peor que PINN, al revés que en el paper. QNN solo llegó a la época 18 de 150 (sin GPU) y se estanca igual que en la reducida. |
| QNN en 2D (diagnóstico) | — | El embedding cuántico de 4 qubits no puede representar la solución 2D (ni siquiera ajustándola de forma supervisada); 5 codificaciones probadas. No es un problema de entrenamiento. |
| Extensión Qiskit (1D) | — | Circuitos reconstruidos idénticos (1e-15). Con shots, el error escala como 1/√shots (~10⁶ shots por punto para L2 ~1e-3). Con ruido de equipos IBM simulados el error sube a 21–30 %; la mitigación (REM + ZNE) lo baja a 1,2–2,5 %. |

Los tres modelos comparados: **PINN** (red clásica), **FNN-TE-QPINN** (embedding clásico + circuito
variacional) y **QNN-TE-QPINN** (embedding cuántico + circuito variacional). Métricas como en el paper:
L2 = error L2 relativo ‖e‖/‖u_ref‖; L∞ = máximo error absoluto; referencia RK45 por método de líneas.

## 1. Caso 1D

u_t = (0,01/π) u_xx en x ∈ [-1,1], t ∈ [0,1]; u(0,x) = sin(πx); u = 0 en los bordes. 6 qubits,
**3 capas** [SUPUESTO: el paper no da el número de capas en 1D], L-BFGS, 150 épocas. Resultados en `results_1d_L3/`.

| Modelo | params | loss | L2 rel | L∞ | tiempo | Paper (loss / L2 / L∞) |
|---|---|---|---|---|---|---|
| PINN | 7.851 | 1,60e-6 | 1,35e-3 | 2,51e-3 | 1 min | 8,95e-6 / 1,04e-3 / 1,90e-3 |
| FNN-TE-QPINN | 260 | 1,52e-6 | 8,56e-4 | 1,82e-3 | 52 min | 4,87e-6 / 9,72e-4 / 2,16e-3 |
| QNN-TE-QPINN | 108 | 5,05e-6 | 1,85e-3 | 3,53e-3 | 1,8 h | 1,34e-4 / 3,38e-3 / 6,46e-3 |

- Los errores L2 y L∞ coinciden con el paper dentro de un factor < 2 en los tres modelos.
- Con la semilla 0, el ranking por L2 es el del paper: FNN-TE-QPINN < PINN < QNN-TE-QPINN (ver abajo: no se
  mantiene con otras semillas).
- Nuestras pérdidas son menores (3–6× en PINN y FNN; 27× en QNN). Una posible causa es que el paper
  no da varios detalles del entrenamiento (inicialización, capas, definición exacta de época).

**Variabilidad entre semillas (0, 1 y 2).** Misma configuración, cambiando solo la semilla (inicialización).
Media ± desviación estándar muestral (n = 3), calculada con `seeds_1d_table.py`:

| Modelo | loss | L2 rel | L∞ | Paper L2 / L∞ |
|---|---|---|---|---|
| PINN | 1,18e-6 ± 4,7e-7 | 9,68e-4 ± 3,8e-4 | 2,11e-3 ± 4,9e-4 | 1,04e-3 / 1,90e-3 |
| FNN-TE-QPINN | 2,35e-6 ± 7,3e-7 | 1,04e-3 ± 1,6e-4 | 1,98e-3 ± 1,5e-4 | 9,72e-4 / 2,16e-3 |
| QNN-TE-QPINN | 8,51e-6 ± 9,0e-6 | 2,10e-3 ± 1,5e-3 | 4,05e-3 ± 2,6e-3 | 3,38e-3 / 6,46e-3 |

| Semilla | L2 PINN | L2 FNN | L2 QNN | Orden por L2 |
|---|---|---|---|---|
| 0 | 1,35e-3 | 8,56e-4 | 1,85e-3 | FNN < PINN < QNN |
| 1 | 5,86e-4 | 1,09e-3 | 7,19e-4 | PINN < QNN < FNN |
| 2 | 9,65e-4 | 1,15e-3 | 3,74e-3 | PINN < FNN < QNN |

- Las medias de los tres modelos siguen dentro de un factor < 2 del paper: el orden de magnitud se reproduce.
- El ranking del paper aparece solo en 1 de 3 semillas. PINN y FNN están empatados dentro de la dispersión.
  QNN tiene la mayor varianza (L2 de 7,2e-4 a 3,7e-3) y es el peor en promedio.
- El paper reporta una sola corrida por modelo; con esta dispersión, diferencias de menos de ~2× entre
  modelos no son concluyentes.

Figuras: [referencia](results_1d_L3/fig4_reference.png), [pérdida y error](results_1d_L3/fig5_loss_error.png),
[predicciones](results_1d_L3/fig6_inference.png).

## 2. Caso 2D

u_t = (2/π)(u_xx + u_yy) en [-1,1]² × [0, 0,1]; u0 gaussiana; u = 0 en los bordes. 4 qubits, 10 capas,
L-BFGS, 150 épocas. Se corrió primero una **versión reducida** en CPU y después la **grilla completa** del paper,
en GPU (Colab) y CPU.

### 2.1 Grilla reducida (25³ = 15.625 puntos)

Grilla de 25³ puntos en lugar de los 125.000 del paper, porque en esta CPU la configuración completa de
los tres modelos tomaría ~5 días. Resultados en `results_2d_n25/`.

| Modelo | params | loss | L2 rel | L∞ | tiempo | Paper (loss / L2 / L∞) |
|---|---|---|---|---|---|---|
| PINN | 7.901 | 1,31e-4 | 1,59e-2 | 1,91e-2 | 8 min | 3,97e-3 / 0,962 / 0,855 |
| FNN-TE-QPINN | 314 | 1,42e-4 | 2,35e-2 | 6,10e-2 | 4,3 h | 1,20e-4 / 0,710 / 0,534 |
| QNN-TE-QPINN | 240 | 3,29e-2 | 0,858 | 0,952 | 9,3 h | 1,63 / 0,860 / 0,591 |

- **PINN y FNN** resuelven bien el problema (errores de 1e-2) y siguen mejorando en la época 150.
- **QNN** se estanca desde la época ~20 en una solución casi constante (ver sección 3).
- **No se afirma replicación.** El paper reporta L2 de 0,71–0,96 para los tres modelos, pero sus propios
  mapas de error (Fig. 8) tienen máximos de 1e-3 a 6e-2, lo que no es compatible con un L2 relativo de ~0,9.

Figuras: [referencia](results_2d_n25/fig7_reference.png), [PINN](results_2d_n25/fig8_pinn.png),
[FNN](results_2d_n25/fig8_fnn.png), [QNN](results_2d_n25/fig8_qnn.png), [pérdidas](results_2d_n25/fig_loss_2d.png).

### 2.2 Grilla completa (50³ = 125.000 puntos, como el paper)

**Preparación de la corrida completa en GPU (Colab, Tesla T4).** Se corrigió un error que impedía usar
CUDA: PennyLane creaba el estado inicial |0000⟩ en CPU. Ahora el estado inicial es un buffer del modelo
que va al mismo dispositivo que los parámetros; en CPU la salida es idéntica a la anterior y los checkpoints
viejos siguen cargando. En la GPU, el gradiente por bloques coincide con el completo (diferencia relativa ~2e-16)
en los tres modelos. También se corrigió el retomar desde un checkpoint en GPU: el estado del generador
aleatorio quedaba en la GPU y `torch.set_rng_state` lo exige en CPU (no afecta a las corridas en CPU).
Tiempo por evaluación de pérdida + gradiente con los 125.000 puntos (bloques de 20.000):

| Modelo | s por evaluación | estimado 150 épocas (20–25 evaluaciones por época) |
|---|---|---|
| PINN | 0,7 | 35–45 min |
| FNN-TE-QPINN | 5,6 | 4,7–5,8 h |
| QNN-TE-QPINN | 11,4 | 9,5–12 h |

Estos estimados no son tiempos medidos de una corrida completa (PINN, la única que terminó entera en GPU, tardó 55 min). Colab gratuito corta las sesiones largas,
así que las corridas usan `--resume` con checkpoints guardados en Google Drive.

**Resultados.** PINN se entrenó en la GPU T4; sus resultados y
figuras están en Google Drive, `MyDrive/TE-QPINN_2d_full/`; su predicción y resumen se copiaron a
`results_2d_full/` (copia original en `results_2d_full_pinn_drive/`). FNN se entrenó en
la GPU hasta la época 86. Al agotarse la cuota gratuita de GPU de Colab, se continuó en la CPU de este
equipo desde ese checkpoint (`results_2d_full/`, bloques de 2.000 y luego 5.000 puntos, 12–16 min por época; terminó las 150 épocas)
[SUPUESTO: continuar en CPU una corrida empezada en GPU no cambia el resultado más allá del redondeo;
ambas usan float64 y el checkpoint guarda pesos, estado de L-BFGS y RNG]. **QNN con la grilla completa quedó
parcial: 18 de 150 épocas.** Se entrenó en la GPU T4 (bloques de 5.000 puntos en la época 1 y de 12.500
después, ~6 min por época) hasta que Colab retiró la GPU por límite de uso. Faltarían ~13 h de GPU, y en
CPU tomaría más de 70 h (extrapolación, no medido). El checkpoint de la época 18 está en Drive y se puede
retomar con `--resume`.

| Modelo | params | loss | L2 rel | L∞ | tiempo | Reducida 25³ (sección 2.1; L2 / L∞) | Paper (loss / L2 / L∞) |
|---|---|---|---|---|---|---|---|
| PINN | 7.901 | 1,32e-4 | 1,63e-2 | 2,01e-2 | 55 min | 1,59e-2 / 1,91e-2 | 3,97e-3 / 0,962 / 0,855 |
| FNN-TE-QPINN | 314 | 2,91e-4 | 3,48e-2 | 9,15e-2 | ~19 h (GPU + CPU) | 2,35e-2 / 6,10e-2 | 1,20e-4 / 0,710 / 0,534 |
| QNN-TE-QPINN (parcial, época 18 de 150) | 240 | 3,42e-2 | no evaluado | no evaluado | ~2 h | 0,858 / 0,952 | 1,63 / 0,860 / 0,591 |

- **QNN parcial:** en la época 18 la pérdida es 3,42e-2 (PDE 6,4e-4, BC 1,3e-3, IC 3,23e-2) y casi no
  cambia desde la época 10 (3,47e-2). Es el mismo estancamiento de la grilla reducida (pérdida final 3,29e-2,
  IC 3,1e-2): la solución casi constante de la sección 3. No hay métricas L2/L∞ porque la corrida no terminó.
  Es un resultado parcial y no se compara como métrica final.

- Con la grilla completa, PINN da prácticamente lo mismo que con la reducida (L2 1,63e-2 frente a 1,59e-2):
  el tamaño de la grilla no explica la diferencia con el paper.
- **PINN sigue sin replicar el paper:** nuestra pérdida es 30× menor y el error L2 es ~60× menor que los que reporta.
- **FNN con la grilla completa** queda peor que con la reducida (L2 3,48e-2 frente a 2,35e-2; pérdida
  2,91e-4 frente a 1,42e-4) y peor que PINN, al revés que en el paper (FNN 0,710 < PINN 0,962). Su error
  máximo (9,1e-2) está en t = 0, en el pico de la gaussiana; en t = 0,1 se concentra en los bordes y = ±1.
  Con 150 épocas de L-BFGS y 125.000 puntos la pérdida aún baja (3,98e-4 en la época 119, 2,91e-4 en la 150):
  no ha convergido. Aun así, su L2 es ~20× menor y su L∞ ~6× menor que los del paper: tampoco replica.
- La pérdida de PINN sigue bajando en la época 150 (no ha convergido). El error máximo está en t = 0 (2,0e-2,
  cerca del pico de la gaussiana) y en t = 0,1 (1,2e-2, cerca de los bordes).

Figuras (grilla completa): [referencia](results_2d_full/fig7_reference.png), [PINN](results_2d_full/fig8_pinn.png),
[FNN](results_2d_full/fig8_fnn.png), [pérdidas](results_2d_full/fig_loss_2d.png).

## 3. Diagnóstico del estancamiento de QNN en 2D

Con `diag_qnn_2d.py` (13 min en CPU, resultados en `diag_qnn_2d/`):

| Prueba | Resultado | Lectura |
|---|---|---|
| Qué predice en t = 0 | entre 0,030 y 0,048 (u0 va de 0 a 1) | solución casi constante |
| Pérdida IC del modelo | 3,11e-2, frente a 3,10e-2 de la mejor constante | es la mejor constante |
| Ajustar solo la IC (50 épocas) | pérdida 1,6e-7, L2 rel 2,1e-3 | el circuito **sí** puede representar u0, mejor que FNN (9,5e-7) |
| Varianza de gradientes al inicio | 1e-3 a 2e-3 (4 qubits); 2e-4 (6 qubits) | no hay meseta de gradientes con 4 qubits |

**Primera hipótesis (descartada en la sección 4):** el problema no es de expresividad ni de gradientes, sino de la optimización
conjunta. Una constante pequeña cumple casi exactamente la PDE y los bordes, y L-BFGS queda atrapado en
ese mínimo trivial (una falla conocida de las PINN). Que nuestro L2 de QNN coincida con el del paper sugiere
que el QNN del paper cayó en el mismo mínimo; no se puede confirmar con lo publicado.

## 4. Pruebas para escapar del mínimo trivial

Con `exp_qnn_2d.py` (grilla 15³ = 3.375 puntos, 30 épocas, misma arquitectura y semilla; ~25 min cada una;
resultados en `exp_qnn_2d/`). Son pruebas propias, no del paper. Pérdida evaluada con λ = 1 para poder comparar.

| Variante | loss (λ=1) | PDE | BC | IC | L2 rel | L∞ |
|---|---|---|---|---|---|---|
| base (λ_ic = 1, como el paper) | 3,12e-2 | 6,3e-4 | 1,1e-3 | 2,95e-2 | 0,860 | 0,954 |
| lamic (λ_ic = 10) | 5,30e-2 | 2,8e-2 | 1,7e-3 | 2,31e-2 | 0,679 | 0,866 |
| pretrain (50 épocas solo IC, luego conjunto) | 3,13e-2 | 5,2e-4 | 1,1e-3 | 2,98e-2 | 0,867 | 0,956 |

- **base** reproduce el estancamiento de la corrida grande (L2 0,860 frente a 0,858): el fenómeno no depende del tamaño de la grilla.
- **lamic** mejora algo el L2 (0,68), pero a costa de violar la PDE (residuo 2,8e-2, 45× peor). No resuelve el problema.
- **pretrain** es la prueba más reveladora. Tras el preentrenamiento, la IC queda ajustada casi perfectamente (1,4e-7).
  Pero en la **primera** época del entrenamiento conjunto la IC salta a 2,95e-2 y el modelo vuelve a la solución plana.
- **Lectura actualizada (hipótesis):** QNN sí representa u0 en t = 0, pero no parece capaz de representar
  la **evolución en el tiempo** de la gaussiana. En el embedding cuántico, t entra en un solo qubit
  (qubit k codifica la entrada k mod 3, que es un supuesto nuestro) mediante RY(π·t'), lo que da una
  dependencia temporal muy pobre. Ante una solución inicial que no puede evolucionar de forma
  consistente con la PDE, el optimizador prefiere la constante. El FNN-TE-QPINN no tiene esta
  limitación, porque su red clásica mezcla x, y y t antes del circuito.
- **Confirmación: ajuste supervisado de la solución RK45 completa** u(x,y,t), sin PDE
  (`diag_qnn_2d.py --test solfit`, 2.475 puntos de entrenamiento, 60 épocas L-BFGS; evaluación en 67.626 puntos):

| Modelo | params | loss | L2 rel | L2 en t = 0 | L2 en t = 0,05 | L2 en t = 0,1 |
|---|---|---|---|---|---|---|
| QNN (10 capas de embedding) | 240 | 6,7e-4 | 0,145 | 0,324 | 0,030 | 0,584 |
| QNN (2 capas de embedding) | 144 | 7,7e-4 | 0,171 | 0,343 | 0,053 | 0,558 |
| FNN-TE-QPINN (control) | 314 | 2,4e-6 | 0,011 | 0,016 | 0,008 | 0,017 |

  Aun copiando directamente la solución, QNN queda con una pérdida ~280× mayor que FNN. Su error es
  bajo a mitad del intervalo y alto en los extremos (t = 0 y t = 0,1). Es decir, ajusta algo parecido a un
  promedio en el tiempo y no logra que la gaussiana cambie con t. El mismo circuito sí ajusta u0 por sí
  solo (pérdida 1,6e-7), así que el límite está en la **dependencia temporal** del embedding QNN.
- **Conclusión:** con el embedding QNN tal como lo implementamos (t en un solo qubit vía RY(π·t')
  [SUPUESTO]), QNN-TE-QPINN no puede representar la solución 2D. Ante eso, el entrenamiento PINN cae
  en la solución casi constante. Esto explica el L2 ≈ 0,86, que coincide con el del paper. Lo que no
  se puede saber es si el paper usó la misma codificación; no la especifica.

### 4.1 Otras codificaciones de (x, y, t) en el embedding QNN [EXPERIMENTO, no es del paper]

Opción `--qnn_encoding` en `03_models_2d.py`. La opción por defecto (`mod3`) da exactamente la misma salida que antes.
Ajuste supervisado de la solución completa (mismo protocolo que arriba; resultados en `diag_qnn_2d_enc/`):

| Codificación | Descripción | L2 rel | L2 t=0 | L2 t=0,05 | L2 t=0,1 |
|---|---|---|---|---|---|
| `mod3` (por defecto) | qubit k ← entrada k mod 3, una vez | 0,145 | 0,324 | 0,030 | 0,584 |
| `t2` | x, y en qubits 0 y 1; t en los otros dos | 0,138 | 0,316 | 0,012 | 0,598 |
| `reupload` | `mod3` repetida antes de cada capa | 0,386 | 0,366 | 0,421 | 0,701 |
| `full` | cada qubit recibe RY(πx) RZ(πy) RX(πt) | 0,869 | 0,906 | 0,904 | 0,739 |
| `reupload_full` | `full` repetida antes de cada capa | 0,910 | 0,860 | 1,04 | 0,961 |
| FNN-TE-QPINN (control) | | 0,011 | 0,016 | 0,008 | 0,017 |

Entrenamiento PINN con `t2` (grilla 15³, 30 épocas): L2 0,860, igual que `mod3`. Se estanca en la misma
solución casi constante.

**Conclusión revisada:** no basta con dar más qubits o más cargas a t. Con 4 qubits, el embedding cuántico
no logra representar a la vez la forma de la gaussiana y su evolución en el tiempo (en ninguna de las
5 codificaciones probadas). El circuito variacional no es el límite, porque con el embedding FNN sí lo
logra. Por tanto, el cuello de botella es el embedding QNN. El resultado de QNN en 2D, tanto el nuestro
como, probablemente, el del paper, refleja esta limitación y no un problema de entrenamiento que se
arregle con pesos o preentrenamiento.

## 5. Extensión: inferencia 1D en Qiskit [EXTENSIÓN, no está en el paper]

El paper solo simula los circuitos de forma exacta y sin ruido. Esta extensión toma los modelos 1D ya
entrenados y estudia qué pasaría al ejecutarlos en un computador cuántico: con un número finito de
mediciones (shots), con el ruido de equipos IBM reales (simulado a partir de sus calibraciones) y con
técnicas estándar de mitigación de errores.

### 5.1 Reconstrucción, validación e inferencia con shots

Script `qiskit_1d.py`; resultados en `results_qiskit_1d/`. Usa los modelos 1D ya entrenados
(`results_1d_L3/`, 6 qubits, 3 capas); el entrenamiento sigue en PennyLane/torch.
- **Reconstrucción:** en FNN-TE-QPINN, la red clásica (torch) calcula los ángulos y Qiskit corre el VQC.
  En QNN-TE-QPINN, Qiskit corre los dos circuitos, y los ⟨Z_k⟩ del embedding pasan como ángulos π·⟨Z_k⟩.
- **Validación con `Statevector`:** la diferencia máxima con PennyLane es 1,1e-15 (FNN) y 1,6e-15 (QNN)
  en 861 puntos (21 tiempos × 41 x). El circuito reconstruido es el mismo (compuertas, orden, cadena de CNOT).
- **Inferencia con shots en `AerSimulator`** (sin ruido de hardware). ⟨Z⊗…⊗Z⟩ se estima con la paridad de
  los bits medidos. En QNN, los ⟨Z_k⟩ del embedding también se estiman con shots. Media ± desviación en 3 repeticiones:

| Shots por circuito | FNN: L2 rel | FNN: L∞ | QNN: L2 rel | QNN: L∞ |
|---|---|---|---|---|
| exacto (Statevector) | 8,6e-4 | 1,8e-3 | 1,9e-3 | 3,4e-3 |
| 100 | 1,04e-1 ± 3e-3 | 0,29 | 2,60e-1 ± 8e-3 | 0,87 |
| 1.000 | 3,29e-2 ± 6e-4 | 0,085 | 7,66e-2 ± 2e-3 | 0,26 |
| 10.000 | 1,06e-2 ± 3e-4 | 0,030 | 2,39e-2 ± 7e-4 | 0,072 |
| 100.000 | 3,45e-3 ± 6e-5 | 0,0089 | 8,03e-3 ± 3e-4 | 0,025 |
| 1.000.000 | 1,38e-3 ± 3e-5 | 0,0030 | 3,05e-3 ± 6e-5 | 0,0078 |

Figura: [error frente a shots](results_qiskit_1d/fig_shots.png).

- El error escala como **1/√shots**: se divide por ~3,2 cada vez que los shots se multiplican por 10.
- El error debido solo al muestreo (frente a la predicción exacta) iguala al error del modelo hacia
  **~1,5 millones de shots por punto**, tanto en FNN como en QNN. Por debajo de eso, el muestreo domina.
- **QNN se degrada ~2,3× más que FNN** con los mismos shots, porque el ruido entra dos veces (embedding y VQC)
  y el del embedding se amplifica por π al convertirse en ángulo. Con pocos shots su L∞ llega a 0,87.
- **Implicación práctica:** en un equipo real, alcanzar la precisión que reporta el paper (L2 ~1e-3) exigiría
  del orden de 10⁶ shots por punto de evaluación, sin contar el ruido del hardware. La ventaja en
  número de parámetros de los modelos cuánticos tiene ese costo en mediciones.

### 5.2 Ruido de hardware simulado (equipos IBM)

`qiskit_1d.py --backend FakeTorino|FakeBrisbane`; resultados en `results_qiskit_1d/summary_noise.json`.
Usa `AerSimulator.from_backend` con la calibración guardada de dos equipos IBM (`qiskit-ibm-runtime`):
Torino (Heron, compuerta CZ) y Brisbane (Eagle, compuerta ECR). Incluye errores de compuertas, T1/T2 y
lectura, y se simula con matriz densidad. No es hardware real: las calibraciones son una foto fija.
Tras transpilar, cada circuito tiene 15 compuertas de dos qubits y profundidad 59 (Torino) o 66 (Brisbane),
sin SWAPs, porque la cadena de CNOT cabe en una línea de qubits físicos. 861 puntos, 2 repeticiones.

| Equipo | Modelo | L2 rel (1.000 shots) | L2 rel (100.000 shots) | factor f | L2 tras dividir por f (100.000 shots) |
|---|---|---|---|---|---|
| ideal | FNN | 3,3e-2 | 3,4e-3 | 1 | — |
| Torino | FNN | 0,264 | 0,263 | 0,737 | 6,0e-3 |
| Brisbane | FNN | 0,217 | 0,214 | 0,787 | 1,2e-2 |
| ideal | QNN | 7,7e-2 | 8,0e-3 | 1 | — |
| Torino | QNN | 0,296 | 0,281 | 0,720 | 1,5e-2 |
| Brisbane | QNN | 0,281 | 0,268 | 0,733 | 2,1e-2 |

Figura: [ideal frente a ruido](results_qiskit_1d/fig_noise.png).

- **El ruido domina:** el error sube de ~1e-3 a **21–30 %**, y **no baja con más shots**. Es un sesgo, no ruido estadístico.
- **Su forma principal es una contracción global:** u_ruido ≈ f·u con f ≈ 0,72–0,79. Tiene sentido, porque la
  salida es la paridad de los 6 qubits, y un error en cualquiera de ellos (compuertas, decoherencia o lectura)
  la contamina.
- **Dividir por f** reduce el error a 0,6–2 % con 100.000 shots, pero no llega al nivel ideal: queda una
  distorsión que no es solo un factor. **Ojo:** aquí f se ajustó usando la predicción exacta, así que es una
  cota optimista. En la práctica habría que estimarlo, por ejemplo con mitigación de errores de lectura o
  extrapolación a ruido cero.
- **QNN sufre más** que FNN también con ruido, porque tiene dos circuitos ruidosos en serie.
- En esta foto de calibración, Brisbane da menos error que Torino para FNN. Depende de los qubits físicos
  elegidos al transpilar y no permite concluir cuál equipo es mejor en general.

### 5.3 Mitigación de errores (FakeTorino y FakeBrisbane)

`mitigation_1d.py`; resultados en `results_qiskit_1d/summary_mitigation.json`. Nada usa la solución exacta:
todo se estima con circuitos adicionales, como en un equipo real.
- **REM (corrección de lectura):** se miden |000000⟩ y |111111⟩ en los mismos qubits físicos para estimar
  la matriz de confusión de cada qubit (error de lectura entre 0,5 % y 5,3 % en Torino), y se invierte sobre
  la distribución medida. Verificado con una distribución sintética (error 1e-17).
- **ZNE (extrapolación a ruido cero):** plegado global U(U†U)^k con λ = 1, 3, 5 (15, 45 y 75 compuertas de dos
  qubits). Sin ruido, los tres circuitos dan el mismo resultado (verificado). Se extrapola a λ = 0 con una
  recta (lineal) o con la parábola por los 3 puntos (Richardson), siempre junto con REM.
- En QNN se mitigan también los ⟨Z_k⟩ del embedding antes de pasarlos al VQC.

861 puntos, 100.000 shots por circuito, 1 repetición:

| Variante | FNN: L2 rel | FNN: L∞ | QNN: L2 rel | QNN: L∞ |
|---|---|---|---|---|
| ideal sin ruido (100.000 shots) | 3,4e-3 | 8,9e-3 | 8,0e-3 | 2,5e-2 |
| sin mitigar | 0,266 | 0,271 | 0,287 | 0,295 |
| REM | 0,076 | 0,081 | 0,097 | 0,109 |
| REM + ZNE lineal | 0,018 | 0,027 | 0,029 | 0,039 |
| REM + ZNE Richardson | **0,012** | 0,030 | **0,020** | 0,066 |

- La mitigación reduce el error **~23× en FNN** (26,6 % → 1,2 %) y **~14× en QNN** (28,7 % → 2,0 %).
- **REM** corrige la mayor parte de la contracción (factor f de 0,73 a 0,92), y **ZNE** corrige el resto,
  que viene de las compuertas y la decoherencia (f ≈ 1,00 con Richardson).
- **Richardson** da menor L2, pero mayor L∞ que la extrapolación lineal: corrige mejor el sesgo promedio,
  aunque amplifica el ruido de muestreo en algunos puntos. Con 10.000 shots, en una prueba de 66 puntos,
  ganaba la lineal.
- Aun mitigado, el error queda **3–4× por encima del caso ideal** y lejos del ~1e-3 del modelo exacto. El costo
  también crece: ZNE multiplica por ~9 las compuertas ejecutadas (1 + 3 + 5) y QNN necesita mitigar dos circuitos.

**Brisbane** (Eagle, ECR; error de lectura entre 0,6 % y 1,6 %), mismo protocolo:

| Variante | FNN: L2 rel | FNN: L∞ | QNN: L2 rel | QNN: L∞ |
|---|---|---|---|---|
| sin mitigar | 0,223 | 0,229 | 0,279 | 0,291 |
| REM | 0,107 | 0,114 | 0,170 | 0,184 |
| REM + ZNE lineal | 0,037 | 0,045 | 0,075 | 0,090 |
| REM + ZNE Richardson | **0,015** | 0,029 | **0,025** | 0,070 |

- Brisbane parte con menos error que Torino, pero se recupera menos con cada paso. Su error de lectura es
  menor, así que REM aporta menos, y le pesa más el ruido de compuertas y decoherencia: tras REM, el factor
  f es 0,89 (FNN) y 0,83 (QNN), frente a 0,92 y 0,90 en Torino.
- En Brisbane la extrapolación lineal se queda corta (f 0,93–0,96), y **Richardson es claramente la mejor**.
- Con Richardson, los dos equipos terminan en un nivel parecido: **1,2–1,5 % en FNN y 2,0–2,5 % en QNN**.
  QNN queda siempre ~1,7× peor que FNN.
- Es una sola repetición por equipo; las diferencias pequeñas entre equipos no son concluyentes.

## 6. Inconsistencias del paper

1. **Parámetros 2D**: reporta 271 / 8.114 / 96; con la arquitectura descrita salen 7.901 / 314 / 240
   (271 corresponde exactamente a una MLP 3→10→10→10→1).
2. **Métricas 2D**: L2 de 0,71–0,96 incompatibles con los mapas de error de la Fig. 8.
3. **Fig. 8 en t = 0,485**, fuera del dominio t ∈ [0, 0,1].
4. **1D**: el "max abs error" del texto (4,5e-7…) es en realidad el MSE.

## 7. Supuestos propios [SUPUESTO]

- 1D: 3 capas en el circuito; x en qubits pares y t en impares en el embedding QNN.
- 2D: entradas normalizadas a [-1,1]³; qubit k codifica la entrada k mod 3 en el embedding QNN;
  σ² = 0,05 en la gaussiana (ajustado a los picos de la Fig. 7).
- Ambos: pérdida = MSE por conjunto con λ = 1; época = un paso de L-BFGS con max_iter = 20;
  inicialización θ ~ 0,1·N(0,1).
- 2D completo: FNN-TE-QPINN empezó en GPU y terminó en CPU desde el mismo checkpoint (sección 2.2).
  El tamaño de bloque cambió entre corridas (20.000, 5.000, 2.000 y 12.500 puntos). Solo cambia cómo se
  reparte el cálculo: el gradiente por bloques coincide con el completo (~2e-16).

## 8. Reproducir los resultados

Entorno: `~/Descargas/.venv` (Python 3.14; torch 2.15 CPU, PennyLane 0.45.1, Qiskit 2.6.3, Qiskit Aer 0.18.4,
qiskit-ibm-runtime 0.52.1). Tiempos medidos en este equipo (CPU de 8 hilos lógicos, de los que torch usa 4 por defecto; 7,7 GB de RAM).

| Resultado | Comando | Tiempo |
|---|---|---|
| 1D (sección 1) | `python te_qpinn_1d.py --model all --layers 3 --epochs 150 --out results_1d_L3` y `python plot_1d.py --dir results_1d_L3` | ~2,7 h |
| 2D reducido (sección 2.1) | `python 03_models_2d.py --model all --n_grid 25 --chunk 2000 --epochs 150 --out results_2d_n25` y `python plot_2d.py --dir results_2d_n25` | ~14 h |
| 2D completo | notebook [TE_QPINN_2D_colab.ipynb](TE_QPINN_2D_colab.ipynb) en Colab con GPU | ver sección 2.2 |
| 2D completo, FNN en CPU | `python 03_models_2d.py --model fnn --chunk 5000 --threads 8 --resume --out results_2d_full` y `python plot_2d.py --dir results_2d_full` | 12–16 min por época |
| Semillas 1D | `run_seeds_1d.sh` (PINN y FNN, semillas 1 y 2 en paralelo) y `run_qnn_seeds_1d.sh` (QNN, en secuencia: en paralelo superó 6,5 GB de RAM); tabla con `python seeds_1d_table.py` | ~2 h + ~4,5 h |
| Diagnóstico QNN (sección 3) | `python diag_qnn_2d.py --test all` y `--test solfit` | ~13 min + ~13 min |
| Pruebas de escape (sección 4) | `python exp_qnn_2d.py --variant base lamic pretrain` | ~75 min |
| Codificaciones (sección 4.1) | `python diag_qnn_2d.py --test solfit --configs qnn:4:10:10:t2 …` | ~30 min |
| Qiskit con shots (5.1) | `python qiskit_1d.py --shots 100 1000 10000 100000 1000000 --repeats 3` | ~45 min |
| Ruido IBM (5.2) | `python qiskit_1d.py --backend FakeTorino --shots 1000 10000 100000 --repeats 2` (y FakeBrisbane) | ~15 min por equipo |
| Mitigación (5.3) | `python mitigation_1d.py --backend FakeTorino --shots 100000` (y FakeBrisbane) | ~30–40 min por equipo |

Los checkpoints guardan el estado completo (pesos, L-BFGS, RNG), y `--resume` continúa exactamente donde
quedó una corrida.

## 9. Próximos pasos

1. Terminar QNN-TE-QPINN con la grilla 2D completa desde el checkpoint de la época 18, si se dispone de GPU
   (~13 h en una T4).
2. Semillas: el caso 1D tiene 3 semillas (sección 1); en 2D sigue habiendo una sola semilla.
3. Extensión Qiskit: varias repeticiones de la mitigación, o correr unos pocos puntos en hardware real de
   IBM (requiere cuenta de IBM Quantum).
4. Si se quiere seguir con QNN: más qubits en el embedding (6–8) o más épocas para las variantes con
   recarga de datos, que podrían estar sub-entrenadas en 60 épocas [EXPERIMENTO].
