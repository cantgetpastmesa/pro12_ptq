# Material para el artículo: Introducción y Metodología

*Notas de trabajo para redactar las secciones del artículo (plantilla ACM, estructura DYNA).
Todo lo que aparece aquí está implementado en el código del repositorio; los números
provienen de `resultados/` o de los registros de las corridas. Lo marcado **[DECIDIR]** es una
decisión de redacción que el equipo debe tomar; lo marcado **[PENDIENTE]** depende de corridas
que aún no terminan.*

Archivos de apoyo en el repositorio:

- `docs/proyecto_NLP_entrega1.pdf`: propuesta (planteamiento, revisión de literatura, referencias [1]–[17]).
- `docs/retroalimentacion_profesor.md`: lo que el profesor pidió reforzar (se atiende abajo).
- `docs/grilla.pdf` y `docs/plan_evaluacion_A-E.md`: grilla experimental y plan de evaluación acordados.
- `notebooks/02_modelado_cuantizacion.ipynb` y `notebooks/03_evaluacion.ipynb`: la metodología con el código que la ejecuta.
- `resultados/tablas/arquitectura_y_pesos.csv`: tabla lista para la sección de modelos.

---

## 1. Introducción

### 1.1 Problema y motivación (resumen de la Entrega 1, actualizado)

- Los LLM necesitan mucha memoria: en 16 bits, cada mil millones de parámetros ocupan ~2 GB
  solo en pesos (los cinco modelos del estudio ocupan entre 3,0 y 61,1 GB en bf16).
- La **cuantización post-entrenamiento** (PTQ) reduce los bits de cada peso sin reentrenar; es
  la forma de compresión accesible para quien descarga un modelo abierto (a diferencia de QAT,
  *entrenamiento consciente de la cuantización*).
- La literatura sugiere que la degradación no es lineal: casi nula a 8 bits, un punto eficiente
  alrededor de 4 bits [2, 3] y colapso por debajo [4, 5]. Pero la exactitud agregada puede
  ocultar cambios: un modelo cuantizado puede mantener el promedio y cambiar muchas respuestas
  individuales (*flips*, [6]) o perder primero capacidades como el razonamiento de varios pasos [7].
- La **granularidad** de las escalas (por tensor, por canal, por grupos) es un compromiso entre
  sobrecosto de almacenamiento y fidelidad [8], y los grupos pequeños son de las pocas técnicas
  que mejoran consistentemente el compromiso bits/desempeño [2].
- Las arquitecturas de **mezcla de expertos** (MoE) dominan los modelos abiertos recientes,
  pero su sensibilidad a la cuantización frente a modelos densos comparables no está bien
  establecida ([5] reporta robustez de los expertos a pocos bits).
- **El texto es el objeto de estudio, no solo el medio** (retroalimentación del profesor): se
  pregunta si la cuantización degrada más el español que el inglés, con benchmarks paralelos y
  perplejidad en ambos idiomas, y si el idioma de los datos de calibración de GPTQ importa.

### 1.2 Preguntas de investigación

1. ¿Cuánto pueden reducirse los bits de los pesos antes de una degradación significativa, y
   existe un compromiso óptimo memoria/desempeño?
2. ¿La degradación es uniforme entre tareas (conocimiento, comprensión lectora, razonamiento
   matemático generativo) o algunas capacidades se pierden primero aunque la exactitud
   global se mantenga?
3. ¿La sensibilidad difiere entre arquitecturas densas y MoE con parámetros activos o totales
   comparables?
4. ¿Cómo afecta la granularidad de la cuantización, y depende del número de bits y de la
   arquitectura?
5. (Idioma) ¿La degradación es mayor en español que en inglés sobre las mismas preguntas? ¿El
   idioma de la calibración de GPTQ cambia esa brecha?

### 1.3 Contribuciones (redactar como lista en la introducción)

1. Una comparación **controlada** RTN vs GPTQ en la que ambos métodos comparten exactamente la
   misma cuadrícula de cuantización (mismo cuantizador, mismas escalas y *zero-points* por
   grupo), de modo que la diferencia mide el algoritmo y no la granularidad. Para lograrlo se
   corrigieron seis problemas de Intel Neural Compressor 3.10 que, sin corregir, cuantizaban el
   enrutador, dejaban sin cuantizar todas las capas de un MoE salvo la última, o desbordaban a 8
   bits (sección 2.3).
2. Un diseño de **modelos emparejados** que aísla la arquitectura: OLMoE-1B-7B frente a OLMo-2
   1B (mismos parámetros activos) y OLMo-2 7B (mismos totales); Qwen3-30B-A3B frente a Qwen3-4B
   (activos), todos modelos base.
3. Un barrido de **granularidad** (por tensor, por canal, grupos de 128/64/32) a 8/4/3/2 bits
   en los cinco modelos (90 configuraciones, perplejidad en C4).
4. Una evaluación **por ítem y por idioma** con benchmarks paralelos inglés/español
   (Global-MMLU, Belebele, MGSM): *flips* con McNemar, KL entre las distribuciones de las
   opciones e IC bootstrap pareados, con el ruido numérico de fondo medido explícitamente.
5. Análisis específicos de MoE: tasa de cambio de expertos por capa y ablaciones de precisión
   mixta (enrutador cuantizado, solo expertos, solo atención).

---

## 2. Metodología

### 2.1 Modelos

| Papel | Modelo (Hugging Face) | Parámetros totales / activos | bf16 |
|---|---|---|---|
| MoE | `allenai/OLMoE-1B-7B-0125` | 6,9 B / 1,3 B (64 expertos, top-8, 16 capas) | ~13,8 GB |
| Denso, mismos activos | `allenai/OLMo-2-0425-1B` | 1,5 B | ~3,0 GB |
| Denso, mismos totales | `allenai/OLMo-2-1124-7B` | 7,3 B | ~14,6 GB |
| MoE | `Qwen/Qwen3-30B-A3B-Base` | 30,5 B / 3,3 B (128 expertos, top-8, 48 capas) | ~61,1 GB |
| Denso, mismos activos | `Qwen/Qwen3-4B-Base` | 4,0 B | ~8,0 GB |

- Solo modelos **base** (sin ajuste de instrucciones), para no confundir el efecto de la
  cuantización con el de las plantillas de chat.
- Por qué estas parejas (respuesta al profesor): comparar Llama con Qwen confunde familia,
  tamaño y arquitectura; aquí cada pareja comparte familia, datos de preentrenamiento y
  tokenizador.
- No existe un Qwen3 denso base de ~30 B comparable al MoE en parámetros totales, por eso esa
  pareja solo se empareja por parámetros activos.
- OLMo está entrenado casi solo en inglés; el análisis por idioma se centra en Qwen3 (multilingüe).
- Las versiones de cada modelo se fijan al commit de Hugging Face registrado en los `meta.json`.
- Tabla de capas por tipo y estadísticas de los pesos (curtosis, valores atípicos):
  `resultados/tablas/arquitectura_y_pesos.csv`. Dato útil para la discusión: los pesos de los
  expertos tienen colas mucho más ligeras (curtosis en exceso media ≈ 0,46; máx|w|/σ ≈ 12–13)
  que las MLP de los modelos densos (1,1–2,4; 28–34), y los enrutadores tienen curtosis muy alta
  (34 en OLMoE, 74 en Qwen3-30B).

### 2.2 Esquema de cuantización

- **Solo pesos, W*b*A16**: los pesos de todas las capas lineales de los bloques transformer
  (atención, MLP, expertos) se cuantizan a *b* ∈ {8, 4, 3, 2} bits; las activaciones quedan en
  bf16. Se dejan en bf16 el **enrutador** (`mlp.gate`), el `lm_head` y los *embeddings*.
- **Cuantizador asimétrico min-max por grupos** (el de GPTQ [4]), para un grupo de *g* pesos
  consecutivos de una fila:

  s = (max(w_max, 0) − min(w_min, 0)) / (2^b − 1),  z = round(−min(w_min, 0) / s)
  q = clamp(round(w / s) + z, 0, 2^b − 1),  ŵ = (q − z) · s

  Sin búsqueda de recorte (*clipping*). Tamaño de grupo según los bits: *g* = 128 (w8), 64 (w4,
  w3) y 32 (w2).
- **Bits efectivos por peso [DECIDIR]**: hay tres convenciones en el material del equipo; hay que
  usar una sola en el artículo. Recomendación: la del formato realmente guardado (escala fp16 +
  *zero-point* uint8 por grupo): *b* + 24/*g* = 8,19 / 4,375 / 3,375 / 2,75 bits. (El PDF de la
  grilla usa *b* + (16+*b*)/*g* = 8,19 / 4,31 / 3,30 / 2,56, que supone *zero-points* de *b* bits.)
  `src/analisis.py::bits_efectivos` implementa las tres.
- Se cuantiza en fp32 y se evalúa en bf16. RTN se aplica como **cuantización simulada**
  (cuantizar y descuantizar a bf16), que reproduce la numérica de un kernel W*b*A16 que
  descuantiza antes de multiplicar.

### 2.3 Métodos: RTN y GPTQ con la misma cuadrícula

- **RTN** (*redondeo al más cercano*): aplica el cuantizador anterior a cada grupo; no usa datos.
- **GPTQ** [4]: cuantiza columna por columna y compensa el error de cada columna en las
  restantes usando la inversa de la Hessiana H = 2XXᵀ estimada con datos de calibración.
  Configuración: sin *act-order* (mismo orden de columnas que RTN), sin grupos estáticos,
  amortiguación `percdamp` = 0,01, *true-sequential* desactivado, y **un solo bloque por capa**
  (`block_size` ≥ número de entradas de la capa). Con el bloque de 2048 por defecto, las escalas
  de los grupos se calculaban sobre pesos ya actualizados en las capas de más de 2048 entradas
  (todas las densas), así que GPTQ usaba otra cuadrícula que RTN; con un solo bloque la
  cuadrícula es idéntica y GPTQ solo cambia **qué entero** se elige en cada posición.
- **Calibración**: 128 secuencias × 2048 tokens de Pile (validación, `mit-han-lab/pile-val-backup`);
  la semilla escoge las secuencias. A 4 bits se usan 3 semillas (0, 1, 2) para estimar la
  variabilidad debida a la calibración.
- **Implementación**: Intel Neural Compressor (INC) 3.10, con seis correcciones verificadas en el
  código fuente de INC y con pruebas en CPU (`tests/`):
  1. una capa sin configuración (el enrutador marcado como fp32) recibía la configuración de la
     primera capa y se cuantizaba igual;
  2. GPTQ tomaba como "bloques del transformer" la **última** `ModuleList` del modelo, que en un
     MoE es la lista de expertos de la última capa: el resto del modelo no se cuantizaba;
  3. una ruta vacía disparaba una descarga inexistente de Hugging Face;
  4. la recuperación de los pesos desbordaba `int8` a 8 bits asimétricos;
  5. el orden de importación de `transformers` hacía fallar GPTQ desde la línea de comandos;
  6. un experto que no recibe ningún token de calibración tiene columnas de la Hessiana en cero
     e INC lo dejaba **en ceros**; ahora esas columnas se cuantizan como RTN.
  Se verificó, entre otras cosas, que las escalas y *zero-points* de GPTQ y RTN son idénticos en
  todas las capas, que el enrutador queda intacto y que todos los expertos se cuantizan.
- **Costo**: 30 cuantizaciones GPTQ (5 modelos × {w8, w4 ×3 semillas, w3, w2}) en 30,1 GPU-horas
  de A40; el 30B requiere ~125–130 GB de RAM de CPU por cuantización.

### 2.4 Grilla de granularidad (RTN)

Por modelo, 18 configuraciones: bf16; {8, 4, 3, 2} bits × {por tensor, por canal de salida,
grupos de 128}; más las celdas de la grilla w4g64, w3g64, w2g32 y grupos de 32 a 4 y 3 bits.
Las celdas w*b*g*g* producen los mismos enteros que la RTN de INC (comprobado), así que la
grilla RTN sirve también de verificación cruzada del pipeline principal.

### 2.5 Evaluación

**Perplejidad (protocolo de GPTQ).** Primeros 3000 documentos de
`c4/en/c4-validation.00000-of-00008`, unidos con espacios, 256 ventanas sin solape de 2048
tokens, bf16. Se reporta **bits por byte** (bpb = NLL total / (ln 2 · bytes del texto)), que es
comparable entre tokenizadores distintos (OLMo y Qwen no comparten tokenizador), y el cociente de
perplejidad frente a bf16 con IC 95 % bootstrap pareado por ventana. En español (solo Qwen3):
mismo protocolo con `c4/multilingual/c4-es-validation.tfrecord-00000-of-00016`.

**Tareas (lm-evaluation-harness 0.4.13)**, todas con versión paralela en inglés y español:

| Tarea | Capacidad | Formato | k-shot | Ítems por idioma |
|---|---|---|---|---|
| Global-MMLU | conocimiento (57 materias) | opción múltiple por log-verosimilitud | 5 (split `dev`) | primeras 50 por materia (~2.850) |
| Belebele | comprensión lectora | opción múltiple por log-verosimilitud | 5 (primeros ítems del split) | 900 |
| MGSM | razonamiento matemático (GSM8K traducido) | generativa, cadena de pensamiento en el idioma | 8 | 250 |

- Respuesta en opción múltiple: la opción de mayor log-verosimilitud; en MGSM, extracción del
  número final **[DECIDIR: filtro `flexible-extract` (el del notebook 04) o `strict-match`]**.
- MGSM se genera con decodificación voraz (*greedy decoding*), hasta 256 tokens nuevos (el
  `max_gen_toks` por defecto de lm-eval) o hasta la secuencia de parada de la tarea
  ("Question:" / "Pregunta:"). El `generation_config.json` de los Qwen3-Base trae
  `max_new_tokens=2048`, que en transformers tiene prioridad sobre el límite de lm-eval;
  `src/evaluar.py` lo anula para que todos los modelos generen con el mismo tope.
- Se descartaron XNLI y PAWS-X: los modelos base de este tamaño quedan cerca del azar.
- Controles numéricos: tamaño de lote fijo en todos los modelos, 2 en opción múltiple (por la
  memoria del log-softmax en fp32 sobre vocabularios de 100–152 mil tokens) y 8 en MGSM;
  log-softmax en fp32 (en bf16 los log-verosimilitudes se redondean y aparecen empates), y
  todas las configuraciones de un modelo en el mismo tipo de GPU (L40 para Qwen3-4B, OLMoE y
  OLMo-2-1B; A40 para OLMo-2-7B y el 30B) **[CONFIRMAR al terminar las corridas]**.
- **Ruido de fondo**: la referencia bf16 se evalúa dos veces con lotes distintos (1 en opción
  múltiple y 4 en MGSM); los *flips* entre esas dos corridas son el piso numérico y se
  reportan junto a cada resultado.

**Métricas (comparación pareada por ítem contra bf16, `src/comparar.py`)**

- Exactitud y su cambio Δ, con IC 95 % bootstrap pareado (10.000 réplicas, remuestreando ítems).
- ***Flips*** [6]: ítems que pasan de acierto a error y de error a acierto; prueba de **McNemar**
  exacta (binomial sobre los discordantes) con corrección de **Holm-Bonferroni** sobre todas las
  comparaciones.
- **KL(P_bf16 ‖ P_cuantizado)** entre las distribuciones sobre las opciones (softmax de los
  log-verosimilitudes), solo en opción múltiple.
- **Idioma**: diferencia español − inglés de Δ exactitud, retención (exactitud cuantizada /
  bf16), tasa de *flips* y KL, sobre **ítems paralelos** (la misma pregunta en los dos idiomas;
  el bootstrap remuestrea la misma pregunta en ambos). Es la métrica principal de la pregunta 5.

**Idioma de calibración (ítem D).** Qwen3-4B, GPTQ w4 calibrado con C4-en o C4-es (C4 y su versión
multilingüe mC4, del mismo proyecto y con un filtrado análogo: cambia sobre todo el idioma), 3 semillas cada uno; se compara la brecha español − inglés
entre calibraciones con la dispersión entre semillas. RTN (sin datos) es el control.

**Análisis específicos de MoE (ítem E).**

- *Tasa de cambio de expertos* por capa: sobre un conjunto fijo de 32.768 tokens de C4 (16
  ventanas × 2048), la fracción de tokens cuyo conjunto top-k de expertos cambia frente a bf16;
  también el cambio del experto principal (top-1) y el índice de Jaccard medio. Ruido de fondo:
  bf16 con otro tamaño de lote.
- *Ablaciones de precisión mixta* (RTN w4g64 y w3g64, perplejidad en C4): cuantizar también el
  enrutador; cuantizar solo los expertos/MLP (atención en bf16); cuantizar solo la atención.

### 2.6 Configuración experimental y cómputo

- Software: Python 3.12, PyTorch 2.14.1 (CUDA 12.6), transformers 4.57.6 (< 5: en la versión 5
  los expertos son tensores fusionados que la cuantización se saltaría), INC 3.10, lm-eval 0.4.13.
- Hardware: ml-server03 (4× NVIDIA A40 46 GB, 251 GB de RAM) para la grilla RTN, la cuantización,
  las ablaciones y la evaluación del 30B; una NVIDIA L40 (48 GB) para evaluar los otros cuatro.
- Costo medido: grilla RTN 3,4 GPU-horas; GPTQ 30,1 GPU-horas. Evaluación: **[PENDIENTE]**
  (estimado ~21 h en la L40 y ~17 h en 2 A40).
- Por modelo se evalúan 12 configuraciones: bf16, RTN w8/w4/w3/w2, GPTQ w8, w4 (3 semillas), w3,
  w2, y la repetición de bf16 (ruido); más 6 GPTQ del ítem D en Qwen3-4B.
- Reproducibilidad: semillas fijas, commits de los modelos fijados, código y pruebas en el
  repositorio (ver `README.md`).

---

## 3. Resultados preliminares que ya se pueden citar (grilla RTN, C4-en)

Calculados en `notebooks/04_analisis_resultados.ipynb` (sección 6); útiles para motivar en la
introducción, no para reemplazar la sección de resultados:

- w8g128 es prácticamente sin pérdida (como mucho +0,02 % de bpb).
- w4g64 cuesta entre +1,0 % (OLMo-2-7B) y +2,8 % (Qwen3-4B) de bpb; w3g64 entre +5,3 % y +15,0 %;
  w2g32 entre +40 % y +240 %.
- Una sola escala por tensor colapsa ya a 4 bits en todos los modelos (al menos +361 % de bpb).
- A pocos bits los MoE se degradan menos que su par denso: OLMoE vs OLMo-2-1B, w3g64 +5,3 % vs
  +15,0 %; Qwen3-30B-A3B vs Qwen3-4B, w3g64 +6,1 % vs +12,7 % y w2g32 +50 % vs +240 %.

---

## 4. Glosario inglés → español (terminología de la academia en español)

| Inglés | Español |
|---|---|
| post-training quantization (PTQ) | cuantización post-entrenamiento |
| quantization-aware training (QAT) | entrenamiento consciente de la cuantización |
| round-to-nearest (RTN) | redondeo al más cercano |
| weight-only quantization | cuantización solo de pesos |
| fake / simulated quantization | cuantización simulada |
| group-wise / per-channel / per-tensor | por grupos / por canal / por tensor |
| scale, zero-point | escala, punto cero (*zero-point*) |
| clipping | recorte |
| calibration data | datos de calibración |
| Hessian | (matriz) Hessiana |
| mixture of experts (MoE) | mezcla de expertos |
| router / gating network | enrutador / red de compuerta |
| expert switching rate | tasa de cambio de expertos |
| dense model | modelo denso |
| perplexity | perplejidad |
| bits per byte | bits por byte |
| negative log-likelihood | log-verosimilitud negativa |
| few-shot | con pocos ejemplos (*few-shot*) |
| chain of thought | cadena de pensamiento |
| bootstrap confidence interval | intervalo de confianza bootstrap |
| McNemar test, Holm correction | prueba de McNemar, corrección de Holm |
| Kullback-Leibler divergence | divergencia de Kullback-Leibler |
| noise floor | ruido de fondo / piso de ruido |
| ablation | ablación |
| outliers, kurtosis | valores atípicos, curtosis |
