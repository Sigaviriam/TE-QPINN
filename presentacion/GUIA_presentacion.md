# Guía para presentar el estudio TE-QPINN

Simón Gaviria · Computación Cuántica · Universidad Nacional · 16 de diciembre de 2026

## El mensaje en 30 segundos

El estudio reprodujo el paper TE-QPINN (Tran et al., arXiv:2602.14596): en 1D los resultados se sostienen en orden de magnitud; en 2D no.

Si solo puedes decir cuatro frases, son estas:

1. **1D:** los tres modelos dan errores dentro de un factor 2 de los del paper, con 3 semillas. Pero cuál modelo es "el mejor" cambia con la semilla.
2. **2D:** PINN y FNN-TE-QPINN resuelven el problema mucho mejor que lo que reporta el paper (errores 20–60× menores). Las cifras 2D del paper no cuadran con sus propias figuras.
3. **QNN en 2D:** falla, y no por mal entrenamiento. Su embedding cuántico de 4 qubits no puede representar cómo cambia la solución en el tiempo.
4. **Qiskit (extra):** en un computador cuántico real harían falta ~10⁶ mediciones por punto y mitigación de errores para acercarse a la precisión del modelo simulado.

Cada sección de esta guía sigue el orden de las diapositivas: qué dice cada una, qué se hizo para obtenerla y cómo explicarla con tus palabras.

## Conceptos base

Con estas ocho ideas puedes explicar cualquier diapositiva.

**Ecuación de calor.** Describe cómo se difunde una cantidad u (temperatura) con el tiempo: ∂ₜu = α·∇²u. Un pico se aplana y se reparte. Necesita una condición inicial (u en t = 0) y condiciones de borde (aquí, u = 0 en los bordes).

**PINN (Physics-Informed Neural Network).** Una red neuronal que recibe (x, t) y devuelve u(x, t). No se entrena con datos de la solución: se entrena para que cumpla la ecuación. Las derivadas ∂ₜu y ∂ₓₓu se calculan con diferenciación automática.

**Función de pérdida.** Suma de tres errores cuadráticos medios (MSE), todos con peso λ = 1:

- **PDE:** el residuo ∂ₜu − α∇²u en puntos interiores (debería ser 0).
- **BC:** u en los bordes (debería ser 0).
- **IC:** u en t = 0 menos la condición inicial.

Los puntos donde se evalúa se llaman puntos de colocación.

**L-BFGS.** Optimizador de segundo orden aproximado, muy usado en PINN porque converge mejor que Adam en problemas suaves. Aquí una "época" es un paso de L-BFGS con hasta 20 iteraciones internas (max_iter = 20).

**Circuito variacional (VQC).** Un circuito cuántico con rotaciones cuyos ángulos son parámetros entrenables. Aquí cada capa aplica RX, RY y RZ a cada qubit y luego una cadena de CNOT (0→1→…→n−1) que entrelaza los qubits. La salida es el valor esperado ⟨Z⊗Z⊗…⊗Z⟩, un número entre −1 y 1: ese número es u.

**Embedding (codificación).** Cómo entran los datos (x, t) al circuito: como ángulos de rotaciones RY al inicio. TE-QPINN significa *Trainable Embedding*: esos ángulos no son fijos, los calcula algo entrenable (una red clásica o un circuito cuántico).

**Métricas de error.** Comparan la predicción con una solución de referencia:

- **L2 relativo** = ‖u_pred − u_ref‖ / ‖u_ref‖. Un 0,01 es un error del 1 %. Un valor cercano a 1 significa que el modelo casi no aprendió nada.
- **L∞** = el máximo error absoluto en cualquier punto.

**Referencia RK45 por método de líneas.** Se discretiza el espacio en una grilla fina y la ecuación queda como un sistema de ODEs en el tiempo, que se resuelve con Runge-Kutta 4(5) de SciPy. Es la "respuesta correcta" contra la que se mide todo.

**Orden de magnitud.** La regla del estudio: solo se dice que se reproduce el paper si nuestras métricas están en el mismo orden de magnitud (factor < ~3, misma potencia de 10). Un factor 2 cuenta; un factor 20 no.

## Diapositivas 1–4: qué se hizo y cómo

### 1. Portada

Qué decir: "Este es un estudio de reproducibilidad. Tomé el paper TE-QPINN, que propone resolver ecuaciones de calor con redes que combinan partes clásicas y cuánticas, y verifiqué si sus resultados se obtienen siguiendo lo que describe." Adelanta la conclusión: 1D sí, 2D no.

Por qué importa: un paper de computación cuántica que dice "menos parámetros, misma precisión" es una afirmación fuerte. Reproducir es comprobar si se sostiene.

### 2. Resultado en una diapositiva

Son cuatro tarjetas. El resto de la charla las justifica en orden.

- **Factor < 2 (1D):** nuestro error dividido por el del paper está entre 0,5 y 1,3. Eso es el mismo orden de magnitud.
- **20–60× (2D):** nuestro error es mucho menor que el publicado. Ojo: "mejor" no es "reproducido". Si las cifras difieren 20×, no se puede decir que se replica.
- **L2 ≈ 0,86 (QNN 2D):** un error relativo de 86 %, es decir, el modelo prácticamente no aprende.
- **10⁶ shots (Qiskit):** mediciones necesarias por punto para igualar la precisión simulada.

### 3. Tres modelos comparados

Los tres modelos reciben (x, t) —o (x, y, t) en 2D— y devuelven u. La diferencia es qué hay en medio.

| Modelo | Qué hace | Parámetros 1D | Parámetros 2D |
| --- | --- | --- | --- |
| PINN | Red densa clásica: 4 capas ocultas de 50 neuronas, activación tanh | 7.851 | 7.901 |
| FNN-TE-QPINN | Red clásica pequeña (entrada→10→10→n qubits, tanh) calcula los ángulos; los ángulos son π·tanh(·); el VQC da u | 260 | 314 |
| QNN-TE-QPINN | Un primer circuito cuántico (embedding) recibe las entradas con RY(π·entrada) y devuelve ⟨Zₖ⟩ de cada qubit; esos valores ×π son los ángulos del VQC | 108 | 240 |

De dónde salen los conteos (útil si preguntan):

- PINN 1D: (2·50+50) + 3·(50·50+50) + (50+1) = 7.851.
- VQC: qubits × capas × 3 rotaciones. En 1D: 6 × 3 × 3 = 54. En 2D: 4 × 10 × 3 = 120.
- FNN 1D: red 2→10→10→6 = 206, más el VQC 54 = 260. En 2D: red 3→10→10→4 = 194, más 120 = 314.
- QNN: el embedding tiene la misma estructura que el VQC, así que es el doble: 108 en 1D y 240 en 2D.

La idea clave: **en FNN una red clásica mezcla x, y, t antes de entrar al circuito; en QNN cada entrada va a un qubit por separado.** Esto explica el fracaso de QNN en 2D (diapositivas 11–12).

### 4. Protocolo

Dos problemas, un mismo protocolo:

- **1D:** ∂ₜu = (0,01/π)·∂ₓₓu, x ∈ [−1, 1], t ∈ [0, 1], u(0, x) = sin(πx). La onda seno se aplana lentamente. 6 qubits, 3 capas (supuesto: el paper no dice cuántas capas).
- **2D:** ∂ₜu = (2/π)·∇²u en el cuadrado [−1, 1]², t ∈ [0; 0,1]. La condición inicial es una campana gaussiana en el centro que se difunde. 4 qubits, 10 capas.
- **Grilla 2D:** el paper usa 50 × 50 × 50 = 125.000 puntos de colocación. Primero corrí una versión reducida de 25³ = 15.625 en CPU, y luego la completa en GPU (Colab).
- **Entrenamiento:** L-BFGS, 150 épocas, pérdida PDE + BC + IC con λ = 1.
- **Simulación exacta:** PennyLane calcula el estado cuántico exacto (sin ruido ni mediciones), en precisión doble (float64). Es lo que hace el paper.

Cómputo: 1D, la grilla reducida y los diagnósticos en una CPU de 4 núcleos. La grilla completa en una GPU T4 de Colab gratuito, hasta que se agotó la cuota; FNN terminó en CPU desde el mismo punto de guardado.

## Diapositivas 5–6: el caso 1D se reproduce

### 5. Caso 1D con la semilla 0

Qué se hizo: se entrenaron los tres modelos con la misma semilla aleatoria (0), 150 épocas cada uno. Tiempos en CPU: PINN 1 min, FNN 52 min, QNN 1,8 h. Lo cuántico es lento porque se simula el estado de 6 qubits en cada punto y se derivan las salidas dos veces.

Cómo leer la tabla: la columna "Razón L2" es nuestro error dividido por el del paper. 1,3× significa 30 % más error; 0,5× significa la mitad. Todo entre 0,5 y 1,3: mismo orden de magnitud.

Lo que difiere y por qué: nuestras pérdidas finales son menores (3–6× en PINN y FNN, 27× en QNN). Detalles que el paper no da y tuve que suponer:

- cómo se inicializan los parámetros (usé 0,1·N(0,1));
- cuántas capas tiene el circuito en 1D (usé 3);
- qué es exactamente una época.

Cualquiera de esos cambia la pérdida final, pero no el orden del error.

Detalle verificado contra las figuras del paper: la condición inicial es +sin(πx), no −sin(πx). La Fig. 4 muestra u ≈ +1 en x = 0,5. El entrelazamiento es una cadena de CNOT, no un anillo, según las Figs. 2–3. La métrica "L2" del paper es relativa: se comprobó que la razón entre sus números y el MSE da exactamente 1/rms(u_ref) en los tres modelos.

### 6. Tres semillas

Qué se hizo: se repitió todo con las semillas 1 y 2. Solo cambia la inicialización aleatoria. Son 9 entrenamientos en total.

| Semilla | L2 PINN | L2 FNN | L2 QNN | Orden |
| --- | --- | --- | --- | --- |
| 0 | 1,35e-3 | 8,56e-4 | 1,85e-3 | FNN < PINN < QNN |
| 1 | 5,86e-4 | 1,09e-3 | 7,19e-4 | PINN < QNN < FNN |
| 2 | 9,65e-4 | 1,15e-3 | 3,74e-3 | PINN < FNN < QNN |
| Media | 9,7e-4 | 1,0e-3 | 2,1e-3 | |
| Paper | 1,04e-3 | 9,72e-4 | 3,38e-3 | FNN < PINN < QNN |

Cómo explicarlo:

- Las medias siguen a menos de 2× del paper: **el orden de magnitud se reproduce de forma robusta.**
- El ranking del paper (FNN mejor que PINN) **solo sale con la semilla 0.** Con las otras, PINN gana.
- PINN y FNN están empatados: sus rangos se solapan. QNN es el que más varía, de 7,2e-4 a 3,7e-3 (5×).
- El paper reporta una sola corrida por modelo. Con esta dispersión, una diferencia menor de ~2× entre modelos puede ser suerte de la inicialización.

Frase para la charla: "El paper dice que el modelo híbrido supera al clásico. Con una semilla parece cierto; con tres, están empatados."

En el gráfico: cada punto es una semilla, la barra es la media y el rombo naranja es el valor del paper.

## Diapositivas 7–9: el caso 2D no se reproduce

### 7. Errores 20–60× menores que los publicados

El paper reporta L2 relativo de 0,962 para PINN y 0,710 para FNN. Eso significa que los modelos fallaron casi por completo: un error del 96 % y del 71 %. Nosotros obtenemos 0,016 y 0,035, es decir, 1,6 % y 3,5 %.

La pregunta obvia: ¿si sale mejor, no es bueno? Responde así: el objetivo es verificar las cifras publicadas, no superarlas. Si nuestras cifras difieren 20–60×, no puedo decir que reproduzco el paper. La explicación más probable es un problema en las cifras del paper (diapositiva 10), no en nuestros modelos.

La evidencia más fuerte: los mapas de error de la Fig. 8 del paper muestran errores máximos de 1e-3 a 6e-2. Con errores de ese tamaño, el L2 relativo no puede ser 0,7–0,96. Sus propias figuras contradicen su tabla.

### 8. La grilla no explica la diferencia

Qué se hizo: primero la grilla reducida (25³ = 15.625 puntos) en CPU, unas 14 h para los tres modelos. Luego la del paper (50³ = 125.000 puntos) en GPU, porque en CPU habría tomado ~5 días.

Cómo leer la tabla:

- **PINN** da lo mismo con 15.625 que con 125.000 puntos (L2 0,0159 frente a 0,0163). Si la grilla fuera la causa, cambiaría. No cambia.
- **FNN** queda algo peor con la grilla completa (0,035 frente a 0,024). Su pérdida aún bajaba en la época 150, así que no terminó de converger. Más épocas lo alejarían aún más del paper.
- **QNN** da 0,858, casi igual al 0,860 del paper. Parece que coincide, pero es porque ambos caen en una solución casi plana (diapositiva 11).
- **QNN con grilla completa** quedó en la época 18 de 150: Colab retiró la GPU por límite de uso. Su pérdida ya estaba estancada en 3,4e-2, igual que en la grilla reducida (3,3e-2). Por eso se reporta como parcial, sin métricas L2.

Detalle técnico, por si preguntan: 125.000 puntos no caben en memoria de una sola vez, así que la pérdida se calcula por bloques de puntos y se suman los gradientes. Se verificó que el gradiente por bloques es idéntico al completo (diferencia ~1e-16). Además, se corrigió un error para que PennyLane funcionara en GPU: el estado inicial |0000⟩ quedaba en CPU.

### 9. Mapas de FNN-TE-QPINN

Fila superior: lo que predice el modelo en t = 0; 0,05 y 0,1. La gaussiana se aplana y se reparte, como debe ser.

Fila inferior: el error absoluto frente a la referencia RK45. El error máximo (0,09) está en t = 0, justo en el pico de la campana, que es la zona más difícil. En t = 0,1 el error se acumula cerca de los bordes y = ±1.

Nota sobre los tiempos: la Fig. 8 del paper usa t = 0,485, fuera del dominio [0; 0,1]. Por eso aquí se usan t = 0; 0,05 y 0,1 (supuesto declarado).

## Diapositivas 10–12: inconsistencias del paper y por qué falla QNN

### 10. Cuatro inconsistencias internas del paper

Son contradicciones dentro del mismo paper, no diferencias con mis resultados.

1. **Conteo de parámetros 2D.** El paper dice 271 (PINN), 8.114 (FNN) y 96 (QNN). Con la arquitectura que describe (red 4×50 tanh; 4 qubits, 10 capas, RX-RY-RZ) salen 7.901, 314 y 240. Y 271 es exactamente una red 3→10→10→10→1, mucho más pequeña que la que dice usar. Además 8.114 ≈ una red 4×50 (8.054) + 60: parece que los números de PINN y FNN están cruzados.
2. **Métricas 2D frente a sus figuras.** La tabla dice L2 de 0,71–0,96; los mapas de error de la Fig. 8 tienen máximos de 1e-3 a 6e-2. Si el error máximo en todo el dominio es 0,06 y la solución llega a 1, el error relativo no puede ser 0,96. Una hipótesis: reportaron la norma L2 sin dividir por la norma de la solución; no se puede confirmar.
3. **Tiempo fuera del dominio.** La Fig. 8 se muestra en t = 0,485, pero el problema solo va de t = 0 a 0,1.
4. **"Max abs error" en 1D.** Los números del texto (4,5e-7…) son en realidad el MSE: su raíz cuadrada, multiplicada por 1/rms(u_ref) = 1,4426, da exactamente el L2 de la tabla en los tres modelos.

Cómo cerrar la diapositiva: "Por esto no puedo saber qué configuración produjo las cifras 2D publicadas. Lo que sí puedo afirmar es que la arquitectura descrita, entrenada como se describe, da errores mucho menores en PINN y FNN."

### 11. QNN aprende una solución casi constante

El síntoma: en t = 0 QNN predice valores entre 0,03 y 0,05 en todo el dominio, cuando la campana va de 0 a 1. Es casi una superficie plana.

Por qué es un mínimo trampa: una constante pequeña cumple casi perfectamente la ecuación (su derivada es 0 en el tiempo y en el espacio) y casi cumple los bordes (≈ 0). Solo falla en la condición inicial. De hecho, la pérdida IC de QNN (3,11e-2) es la de la mejor constante posible (3,10e-2). Es una falla conocida de las PINN.

Las pruebas, en orden:

- **¿El circuito puede representar la campana?** Sí. Entrenado solo con la condición inicial, llega a una pérdida de 1,6e-7, mejor incluso que FNN.
- **¿Hay meseta de gradientes (barren plateau)?** No. Con 4 qubits la varianza del gradiente al inicio es 1e-3 a 2e-3, lejos de cero.
- **¿Se arregla dando más peso a la condición inicial (λ = 10)?** Mejora algo el L2 (0,68), pero el residuo de la ecuación empeora 45×. No sirve.
- **¿Se arregla preentrenando la condición inicial?** No. Tras el preentrenamiento la IC está casi perfecta (1,4e-7), pero en la primera época de entrenamiento completo salta a 2,95e-2 y vuelve a la solución plana.
- **Prueba definitiva: ajuste supervisado.** Se le dio directamente la solución correcta u(x, y, t) de RK45 para copiar, sin ecuación. QNN llega a L2 0,145; FNN llega a 0,011. Ni copiando la respuesta lo logra.

Conclusión para decir: "No es un problema de optimización, sino de representación. El circuito sabe dibujar la campana, pero no sabe hacerla cambiar en el tiempo."

### 12. Ninguna codificación lo resuelve

Como el paper no dice cómo entran (x, y, t) a los 4 qubits del embedding QNN, probé cinco formas, todas con ajuste supervisado:

- **mod3** (mi supuesto base): qubit 0 ← x, 1 ← y, 2 ← t, 3 ← x. El tiempo entra en un solo qubit.
- **t2:** el tiempo entra en dos qubits.
- **reupload:** mod3 repetida antes de cada capa (re-carga de datos, una técnica conocida para dar más expresividad).
- **full:** cada qubit recibe x, y y t.
- **reupload_full:** full repetida antes de cada capa.

La mejor es t2 (0,138), apenas mejor que mod3. Todas están 12–80× peor que FNN (0,011). En las columnas por tiempo, el error es bajo a la mitad (t = 0,05) y alto en los extremos: QNN aprende algo parecido a un promedio en el tiempo.

Por qué FNN sí puede: su red clásica mezcla x, y y t de forma no lineal antes del circuito, así que cada ángulo ya depende de las tres variables. El circuito variacional es el mismo en ambos modelos. Por eso **el cuello de botella es el embedding cuántico, no el VQC.**

La coincidencia con el paper (0,858 frente a 0,860) sugiere que su QNN cayó en el mismo mínimo. No lo podemos confirmar, porque el paper no especifica su codificación.

## Diapositivas 13–14: qué pasaría en un computador cuántico real

Esta parte no está en el paper; es un aporte propio. El paper simula los circuitos de forma exacta: calcula ⟨Z⊗…⊗Z⟩ con el vector de estado completo. En un equipo real eso no existe. Hay que medir muchas veces (shots) y promediar, y el hardware tiene ruido.

Qué se hizo: se tomaron los modelos 1D ya entrenados (FNN y QNN, semilla 0) y se reconstruyeron los circuitos en Qiskit. El entrenamiento no se repitió; Qiskit solo evalúa. Primero se verificó que el circuito reconstruido da lo mismo que PennyLane: la diferencia máxima es 1e-15, error de redondeo. Todas las pruebas usan 861 puntos (21 tiempos × 41 posiciones).

### 13. Error frente a número de shots

Cómo se mide ⟨Z⊗…⊗Z⟩ con shots: cada medición da una cadena de 6 bits. El producto de los Z vale +1 si la cantidad de unos es par y −1 si es impar (la paridad). Se promedia la paridad sobre los shots.

Resultado: el error baja como 1/√shots, la ley del error estadístico de un promedio. Cada vez que los shots se multiplican por 10, el error se divide por ~3,2 (√10).

| Shots por circuito | L2 FNN | L2 QNN |
| --- | --- | --- |
| exacto | 8,6e-4 | 1,9e-3 |
| 100 | 0,104 | 0,260 |
| 10.000 | 0,011 | 0,024 |
| 1.000.000 | 1,4e-3 | 3,1e-3 |

Lo que debes decir:

- Para igualar el error del modelo (~1e-3) hacen falta del orden de **10⁶ shots por punto evaluado**. El muestreo iguala al error del modelo hacia ~1,5 millones de shots.
- **QNN se degrada ~2,3× más** que FNN. El ruido de medición entra dos veces: primero en los ⟨Zₖ⟩ del embedding, que también se miden con shots, y luego en el VQC. Además, el error del embedding se multiplica por π al convertirse en ángulo.
- Mensaje: la ventaja de tener menos parámetros se paga en mediciones.

### 14. Ruido de hardware IBM simulado y mitigación

Qué se hizo: Qiskit incluye "fake backends", que son calibraciones reales guardadas de equipos IBM. FakeTorino es un procesador Heron y FakeBrisbane un Eagle. Traen los errores de cada compuerta, los tiempos de decoherencia T1/T2 y los errores de lectura de cada qubit. Se simula con matriz densidad. **No es hardware real**, es una simulación con ruido realista de una fecha fija.

El efecto del ruido: el error sube a ~27 % y **no baja con más shots**. Es un sesgo, no azar. La salida queda contraída hacia 0, a ~0,73 del valor ideal. Tiene sentido: la salida es la paridad de 6 qubits, así que un error en cualquiera de ellos la contamina.

Las dos técnicas de mitigación:

- **REM (Readout Error Mitigation):** se preparan estados conocidos (|000000⟩ y |111111⟩) y se mide cuánto se equivoca la lectura de cada qubit, entre 0,5 % y 5,3 % en Torino. Con esa matriz de confusión se corrigen las mediciones.
- **ZNE (Zero-Noise Extrapolation):** se corre el mismo circuito con más ruido a propósito, añadiendo U·U†·U (λ = 1, 3, 5 veces). Esto no cambia el resultado ideal, solo añade ruido. Se mide cómo empeora el resultado y se extrapola hacia ruido cero: con una recta (lineal) o con una parábola por los 3 puntos (Richardson).

| FakeTorino, 100.000 shots | FNN | QNN |
| --- | --- | --- |
| Sin mitigar | 26,6 % | 28,7 % |
| REM | 7,6 % | 9,7 % |
| REM + ZNE lineal | 1,8 % | 2,9 % |
| REM + ZNE Richardson | 1,2 % | 2,0 % |
| Ideal sin ruido | 0,3 % | 0,8 % |

Cómo explicarlo:

- La mitigación reduce el error 14–23×. REM corrige la mayor parte de la contracción, que viene de la lectura. ZNE corrige el resto, que viene de compuertas y decoherencia.
- Aun así queda 3–4× sobre el ideal. Y cuesta: ZNE ejecuta ~9× más compuertas (1 + 3 + 5). En QNN hay que mitigar dos circuitos.
- FakeBrisbane da un resultado final parecido con Richardson: 1,5 % en FNN y 2,5 % en QNN.
- Es una sola repetición por equipo. No permite concluir qué equipo es mejor.

## Diapositivas 15–16: límites y conclusiones

### 15. Limitaciones

La estructura de la diapositiva es: lo que falta y por qué no cambia la conclusión. Así se muestra honestidad sin debilitar el resultado.

- **QNN 2D completo: 18 de 150 épocas.** Faltan ~13 h de GPU, o más de 70 h en CPU (estimado). Pero su pérdida ya estaba estancada en el mismo valor que en la grilla reducida, y el diagnóstico muestra que el límite es de representación: más épocas no lo arreglan.
- **Una sola semilla en 2D.** En 1D la dispersión entre semillas es como mucho ~2× (QNN hasta 5× entre extremos). En 2D la diferencia con el paper es 20–60×, mucho mayor que eso.
- **FNN 2D sin converger.** Su pérdida seguía bajando. Más épocas lo acercarían a la solución y lo alejarían aún más del paper.
- **Detalles no especificados en el paper.** Se tomaron como supuestos explícitos (sección final de esta guía).

Sobre el cómputo: los puntos de guardado (checkpoints) guardan pesos, estado de L-BFGS y generador aleatorio. Por eso una corrida interrumpida se retoma exactamente donde quedó, incluso pasando de GPU a CPU como pasó con FNN en la época 86.

### 16. Conclusiones

Léelas como cuatro afirmaciones, una por línea:

- **1D:** se reproduce en orden de magnitud con 3 semillas. El ranking depende de la semilla; el paper, con una corrida, no puede distinguir los modelos.
- **2D:** no se reproduce. PINN y FNN dan errores 20–60× menores, y las métricas del paper no cuadran con sus figuras.
- **QNN:** el embedding cuántico de 4 qubits es el cuello de botella; no representa la evolución temporal en 2D con ninguna de 5 codificaciones.
- **Qiskit:** en hardware, la ventaja en parámetros cuesta mediciones: ~10⁶ shots por punto y mitigación de errores.

Frase de cierre: "El estudio confirma lo que el paper muestra en 1D, corrige lo que reporta en 2D, explica por qué QNN falla y estima el costo de llevar estos modelos a hardware real."

## Diapositivas 17–18: anexo, el código del estudio

Estas dos diapositivas van después de las conclusiones. Úsalas si preguntan cómo se obtuvo algún resultado o si quieren ver el código. Cada tarjeta nombra un script, dice qué hace, qué carpeta de resultados produce y en qué diapositiva se usa.

### 17. Seis scripts producen todos los resultados

| Script | Qué hace | Resultados | Diapositivas |
| --- | --- | --- | --- |
| `te_qpinn_1d.py` | Entrena PINN, FNN-TE-QPINN y QNN-TE-QPINN en el caso 1D con L-BFGS; calcula la referencia RK45 y los errores L2 y L∞ | `results_1d_L3*/` | 5–6 |
| `03_models_2d.py` | Los mismos tres modelos en 2D; calcula la pérdida por bloques para que los 125.000 puntos quepan en memoria | `results_2d_*/` | 7–9 |
| `diag_qnn_2d.py` | Diagnostica por qué QNN se estanca: qué predice en t = 0, varianza del gradiente (barren plateau), ajuste solo de la IC y ajuste supervisado de u(x, y, t) con las 5 codificaciones | `diag_qnn_2d*/` | 11–12 |
| `exp_qnn_2d.py` | Intenta sacar a QNN de la solución casi constante: λ_ic = 10 o preentrenar la IC | `exp_qnn_2d/` | 11 |
| `qiskit_1d.py` | Reconstruye en Qiskit los modelos 1D ya entrenados, verifica que coinciden con PennyLane y simula shots y ruido IBM | `results_qiskit_1d/` | 13 |
| `mitigation_1d.py` | Mitiga el ruido de FakeTorino y FakeBrisbane con REM y ZNE (lineal y Richardson) | `summary_mitigation.json` | 14 |

Cómo explicarla: "Los resultados salen de seis scripts. Dos entrenan los modelos, uno por caso. Dos estudian por qué falla QNN en 2D. Y dos llevan los modelos 1D a Qiskit." Los colores de las tarjetas siguen esa agrupación: azul para los modelos, naranja para el diagnóstico de QNN y azul oscuro para Qiskit.

### 18. Cuatro scripts de apoyo y el flujo completo

| Script | Qué hace |
| --- | --- |
| `plot_1d.py` | Dibuja las figuras del caso 1D: referencia RK45, curvas de pérdida y mapas de error |
| `plot_2d.py` | Dibuja las figuras del caso 2D: la gaussiana de referencia, la predicción y el error de cada modelo en t = 0; 0,05 y 0,1 |
| `seeds_1d_table.py` | Resume las 3 semillas 1D: media ± desviación de cada métrica y el orden de los modelos en cada semilla (datos de la diapositiva 6) |
| `export_informe.py` | Convierte el informe de Markdown a HTML con las figuras incluidas y lo imprime a PDF con Chrome o Edge |

Los dos de figuras solo leen los `.npz` guardados: no entrenan nada y tardan segundos.

La banda inferior resume el flujo del estudio en cuatro pasos: **entrenar** (`te_qpinn_1d`, `03_models_2d`) → **llevar a Qiskit** (`qiskit_1d`, `mitigation_1d`) → **diagnosticar QNN** (`diag_qnn_2d`, `exp_qnn_2d`) → **figuras e informe** (`plot_*`, `seeds_1d_table`, `export_informe`).

Si preguntan si se puede reproducir: todos los resultados ya están guardados en las carpetas `results_*`, así que las figuras y tablas se regeneran en segundos. Repetir los entrenamientos sí toma horas (1D ~2,7 h; 2D reducido ~14 h en CPU). Los comandos están en el README del repositorio.

## Preguntas probables y respuestas cortas

**¿Por qué los modelos cuánticos tardan tanto si tienen menos parámetros?** Porque el circuito se simula en un computador clásico: en cada punto se calcula el estado completo de 6 qubits (64 amplitudes) y se deriva dos veces para la ecuación. Menos parámetros no significa menos cómputo. En 1D: PINN 1 min, FNN 52 min, QNN 1,8 h.

**¿Entonces lo cuántico no sirve?** En 1D, FNN-TE-QPINN logra la misma precisión que la PINN con 30× menos parámetros (260 frente a 7.851). Eso sí se reproduce. Lo que no se sostiene es que sea mejor en precisión, ni que el embedding totalmente cuántico funcione en 2D. Y en hardware real hay un costo en mediciones.

**¿Por qué no usaste hardware real de IBM?** Requiere cuenta de IBM Quantum y tiempo en cola. Se usó la simulación con calibraciones reales de Torino y Brisbane, que es lo estándar para estimar el efecto del ruido. Queda como paso siguiente.

**¿Cómo sabes que tu implementación es correcta si no reproduces el 2D?** Por tres razones. Mi 1D, con el mismo código, sí reproduce el paper. Mi solución 2D coincide con la referencia RK45 a ~2 %. Y los mapas de error del propio paper son compatibles con mis errores, no con su tabla.

**¿Podría ser que tu supuesto de codificación cause el fallo de QNN?** Es posible que el paper usara otra. Por eso probé cinco codificaciones y todas fallan. Además mi L2 coincide con el suyo (0,858 frente a 0,860), lo que sugiere el mismo mínimo.

**¿Qué es un barren plateau y por qué lo descartaste?** Es cuando los gradientes de un circuito variacional se vuelven exponencialmente pequeños con el número de qubits, y el entrenamiento no avanza. Medí la varianza del gradiente: con 4 qubits es 1e-3 a 2e-3, no despreciable.

**¿Por qué L-BFGS y no Adam?** Es lo que usa el paper. Para PINN en problemas suaves suele converger mucho mejor que Adam.

**¿Por qué el error escala como 1/√N?** Cada shot da +1 o −1. El promedio de N muestras tiene una desviación estándar proporcional a 1/√N (teorema del límite central).

**¿Por qué más shots no ayudan con ruido?** El ruido del hardware desplaza el valor esperado (sesgo). Medir más solo estima mejor un valor que ya está mal.

**¿Qué harías con más tiempo?** Terminar QNN 2D en grilla completa (~13 h de GPU), más semillas en 2D, probar un embedding QNN con 6–8 qubits y correr unos puntos en hardware IBM real.

## Supuestos propios y herramientas

Todo lo que el paper no especifica se decidió y se declaró. Si alguien pregunta "¿cómo elegiste X?", la respuesta está aquí.

| Supuesto | Valor elegido | Por qué |
| --- | --- | --- |
| Capas del circuito en 1D | 3 | El paper dice que con 3 capas ya supera a la PINN |
| Embedding QNN 1D | x en qubits pares, t en impares, RY(π·entrada) | Reparto simétrico; el paper no lo da |
| Embedding QNN 2D | qubit k ← entrada k mod 3 (x, y, t, x) | Lo más simple; se probaron 4 alternativas más |
| Ancho de la gaussiana 2D | σ² = 0,05 | Ajustado a los picos de la Fig. 7 del paper (1,00 / 0,50 / 0,40 / 0,29) |
| Entradas 2D | normalizadas a [−1, 1] | Sin esto, t ∈ [0; 0,1] casi no mueve los ángulos |
| Pérdida | MSE (media) con λ = 1 | Las magnitudes del paper solo cuadran con medias, no con sumas |
| Época | un paso de L-BFGS con max_iter = 20 | El paper no lo define |
| Inicialización | θ ~ 0,1·N(0,1) | El paper no la da |
| Tiempos de los mapas 2D | t = 0; 0,05; 0,1 | El t = 0,485 del paper está fuera del dominio |

Herramientas: Python con PyTorch (redes y derivadas automáticas), PennyLane 0.45 (simulación exacta de circuitos, `default.qubit`), SciPy (referencia RK45), Qiskit 2.6 con Qiskit Aer (shots, ruido y mitigación) y Google Colab con GPU T4 para la grilla 2D completa.

El informe completo, con todas las tablas y figuras, está en `INFORME_TE-QPINN.pdf` (16 páginas). Llévalo a la presentación como respaldo.
