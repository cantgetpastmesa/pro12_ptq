# PRO 12 · Cuantización post-entrenamiento en LLMs densos y Mixture-of-Experts: evaluación comparativa

**Integrantes:** Felipe A. Mesa N. · Martín D. Calderón A. · Paola C. Jimenez J. · Geronimo Marin H. · Juan D. Sánchez
**Curso:** Procesamiento de Lenguaje Natural, Universidad de los Andes

| Entregable | Enlace |
|---|---|
| Video de la presentación (YouTube) | [Video Youtube](https://youtu.be/7lowbhdWoew)|
| Informe (PDF y fuente LaTeX) | [`articulo/`](articulo/) (PDF compilado: [`articulo/main.pdf`](articulo/main.pdf)) |
| Presentación (PDF) | [Proyecto NLP](https://uniandes-my.sharepoint.com/:f:/g/personal/p_jimenezj_uniandes_edu_co/IgAhd2zM5VrIQrYs3ZtgfCKrAUkIpldKWm9tl3L0MahlWgU?e=SCHBCb) |
| Datos procesados (`datos_procesados.zip`) | [Google Drive](https://drive.google.com/file/d/1u0J2_YPA-BjRJJy_tf1jU38rgicdUGQa/view?usp=drive_link) |
| Pesos de los modelos cuantizados (36 checkpoints GPTQ: 30 de la grilla + 6 del ítem D, ~165 GB) | Hugging Face, un repositorio por modelo: [OLMo-2 1B](https://huggingface.co/cantgetpastmesa/pro12-ptq-OLMo-2-0425-1B-gptq) · [OLMo-2 7B](https://huggingface.co/cantgetpastmesa/pro12-ptq-OLMo-2-1124-7B-gptq) · [OLMoE](https://huggingface.co/cantgetpastmesa/pro12-ptq-OLMoE-1B-7B-0125-gptq) · [Qwen3-4B](https://huggingface.co/cantgetpastmesa/pro12-ptq-Qwen3-4B-Base-gptq) · [Qwen3-30B-A3B](https://huggingface.co/cantgetpastmesa/pro12-ptq-Qwen3-30B-A3B-Base-gptq) |

El proyecto aplica cuantización post-entrenamiento solo de pesos (W*b*A16, *b* ∈ {8, 4, 3, 2})
con RTN (*redondeo al más cercano*) y GPTQ a cinco modelos base emparejados para aislar la
arquitectura (OLMoE-1B-7B vs OLMo-2 1B/7B; Qwen3-30B-A3B vs Qwen3-4B) y mide la degradación con
perplejidad (bits por byte) en C4 y con tres benchmarks paralelos inglés/español (Global-MMLU,
Belebele, MGSM), usando métricas por ítem (*flips*, KL, McNemar, IC bootstrap).

## Estructura de carpetas

```
.
├── README.md                  este archivo
├── requirements.txt           versiones de las librerías
├── notebooks/                 ejecutados de principio a fin, con todas las salidas
│   ├── 01_datos.ipynb                     carga, descripción y preprocesamiento de los datos
│   ├── 02_modelado_cuantizacion.ipynb     modelado: decisiones, demostración en CPU, corridas reales
│   ├── 03_evaluacion.ipynb                protocolo de evaluación, demostración en CPU, estado
│   └── 04_analisis_resultados.ipynb       resultados, figuras y tablas del artículo
├── src/                       código (cada función con docstring)
│   ├── inc_rtn_gptq.py        RTN y GPTQ con Intel Neural Compressor + parches; guardar/cargar
│   ├── quantize_rtn.py        RTN simulada + perplejidad C4 (grilla de granularidad, ablaciones E)
│   ├── cola.py                cola de cuantizaciones GPTQ en varias GPUs (RAM/disco)
│   ├── evaluar.py             evalúa UNA configuración: lm-eval + perplejidad + rutas de expertos
│   ├── cola_eval.py           cola de evaluación (todas las configuraciones de cada modelo)
│   ├── enrutamiento.py        tasa de cambio de expertos por capa (MoE)
│   ├── comparar.py            comparación por ítem: Δacc, flips, McNemar-Holm, KL, español − inglés
│   ├── analisis.py            lectura de resultados, IC bootstrap, tablas (notebook 04)
│   ├── datos.py               subconjuntos, paralelismo en/es, tokenización, calibración (notebook 01)
│   ├── demo_cpu.py            MoE diminuto y tareas de juguete (demostraciones de los notebooks 02/03)
│   ├── semillas.py            fija las semillas (random, numpy, torch)
│   └── fetch_models.py        descarga de modelos sin llenar el disco
├── scripts/
│   ├── run_grid.sh            grilla RTN de perplejidad (18 configuraciones por modelo)
│   ├── ablaciones_E.sh        ablaciones de precisión mixta (router / expertos / atención)
│   ├── cuantizar_D.sh         GPTQ calibrada en C4-en / C4-es (ítem D)
│   └── exportar_articulo.sh   copia las tablas y figuras generadas al proyecto LaTeX del artículo
├── tests/                     pruebas en CPU (sin GPU ni red); todas terminan en "TODO OK"
├── datos/
│   ├── README.md              fuentes, licencias y qué hay en procesados/
│   └── procesados/            lo escribe 01_datos.ipynb
├── resultados/
│   ├── ppl_rtn/               grilla RTN: un .jsonl por modelo (+ resumen.md)
│   ├── cuantizacion/          registro de la cola GPTQ, SHA-256 de los checkpoints, meta.json
│   ├── eval/                  pase de evaluación: una carpeta por configuración (ver abajo)
│   ├── comparaciones/         salidas de comparar.py (las genera el notebook 04)
│   ├── figuras/  tablas/      figuras (PNG + PDF) y tablas (CSV + LaTeX) del artículo
├── articulo/                  artículo en LaTeX (main.tex, main.pdf compilado, figuras/, generado/, estilo ACM)
├── docs/                      propuesta (Entrega 1), retroalimentación del profesor y grilla experimental
└── referencia/                código original de Martín y versiones anteriores (solo consulta)
```

Todas las rutas del código son relativas a la raíz del proyecto (o a la carpeta desde la que
se lanza cada script).

## Instalación

Python 3.12. Con [uv](https://docs.astral.sh/uv/) (o `pip`):

```bash
uv venv --python-preference only-managed --python 3.12 .venv && source .venv/bin/activate   # Python de uv: trae los headers que Triton necesita
# sin GPU (CPU):
uv pip install -r requirements.txt
# con GPU NVIDIA (CUDA 12.6): primero torch con CUDA, luego el resto SIN torch
# (si no, se reemplaza la versión +cu126 por la de PyPI)
uv pip install "torch==2.14.*" --index-url https://download.pytorch.org/whl/cu126
grep -v '^torch' requirements.txt > /tmp/req.txt && uv pip install -r /tmp/req.txt
python -m ipykernel install --user --name pro12     # kernel para los notebooks
```

`transformers` debe quedar en 4.57.x (< 5): en la versión 5 los expertos MoE son tensores
fusionados y la cuantización se los saltaría.

Comprobar la instalación (CPU, ~10 min en total):

```bash
CUDA_VISIBLE_DEVICES="" python tests/pruebas_extra.py      # INC: cuadrícula común, parches, guardar/cargar
CUDA_VISIBLE_DEVICES="" python tests/prueba_comparar.py    # estadística de comparar.py contra cálculos a mano
CUDA_VISIBLE_DEVICES="" python tests/prueba_evaluar.py     # evaluar.py, rutas, cola_eval.py, analisis.py
CUDA_VISIBLE_DEVICES="" python tests/diagnostico_inc.py    # diagnóstico de INC en MoE diminutos
python tests/prueba_datos.py                               # datos.py y analisis.py
python tests/revisar_docstrings.py                         # docstrings, y que los scripts de cuantización no cambiaron
```

## Cómo reproducir los resultados

### A. Solo los notebooks (sin GPU)

Con los resultados ya incluidos en `resultados/`, en este orden:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_datos.ipynb                 # necesita internet (Hugging Face)
jupyter nbconvert --to notebook --execute --inplace 02_modelado_cuantizacion.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_evaluacion.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_analisis_resultados.ipynb
```

Los notebooks 02 y 03 ejecutan de verdad el código de cuantización y de evaluación sobre un
MoE diminuto en CPU (demostración); las corridas con los modelos reales se leen de `resultados/`.

### B. Todo desde cero (GPU)

Los comandos se lanzan desde la raíz del proyecto. Los pasos 2 y 3 pueden omitirse
descargando los checkpoints de Hugging Face (ver [Pesos](#pesos)) en `modelos_cuantizados/`.
La columna GPU indica el tipo de GPU con que se obtuvieron los resultados publicados.

| # | Paso | Comando | GPU |
|---|---|---|---|
| 1 | Grilla RTN de perplejidad (5 modelos × 18 configuraciones) | `bash scripts/run_grid.sh <modelo>` (el 30B con `--device-map auto` en 2 GPUs) | A40 |
| 2 | 30 cuantizaciones GPTQ (5 modelos × w8, w4 ×3 semillas, w3, w2) | `python src/cola.py --gpus 0,1,2,3` | A40 |
| 3 | Ítem D: GPTQ w4 de Qwen3-4B calibrada en C4-en y C4-es (3 semillas) | `bash scripts/cuantizar_D.sh c4-en` y `... c4-es` | A40 |
| 4 | Ítem E: ablaciones de precisión mixta | `bash scripts/ablaciones_E.sh <modelo>` | A40 |
| 5 | Pase de evaluación: Qwen3-4B, OLMoE, OLMo-2-1B (+ ítem D) | `python src/cola_eval.py --modelos ... --batch-size 2 --evals ...` (MGSM con lote 8: `"mgsm_native_cot_en,mgsm_native_cot_es\|8\|\|8"`) | L40 |
| 6 | Pase de evaluación: OLMo-2-7B | el mismo comando, `--modelos allenai/OLMo-2-1124-7B`, en una GPU | A40 |
| 7 | Pase de evaluación: Qwen3-30B-A3B | `python src/cola_eval.py --modelos Qwen/Qwen3-30B-A3B-Base --batch-size 2 --batch-ruido 1 --max-memory 0:28GiB,1:42GiB` (2 GPUs de 48 GB) | 2× A40 |
| 8 | Copiar las carpetas de resultados a `resultados/eval/` y ejecutar el notebook 04 | ver abajo | — |

Los comandos completos de cada paso, con todas sus opciones, están en el notebook 03,
sección 3.1. `cola_eval.py` deja en `logs/cola_eval.tsv` el registro de cada configuración;
para el notebook 04 basta copiar las carpetas `modelos_cuantizados/<configuración>/` (sin los
`quant.safetensors`) a `resultados/eval/`, y ese registro como `resultados/eval/cola_eval_<GPU>.tsv`.

Todas las configuraciones de un mismo modelo deben evaluarse en el **mismo tipo de GPU**: la
numérica de bf16 cambia entre A40 y L40.

MGSM genera como máximo 256 tokens (el `max_gen_toks` de lm-eval). Los Qwen3-Base traen
`max_new_tokens=2048` en su `generation_config.json`, que transformers antepone a ese límite;
`src/evaluar.py` lo anula (y lo registra en cada `.json` como `max_new_tokens_modelo_anulado`).

### Pesos

La cuantización GPTQ es la parte costosa (30 GPU-horas), así que los checkpoints (los 30 de
la grilla y los 6 del ítem D) se publican en Hugging Face, en
[`cantgetpastmesa/pro12-ptq-<Modelo>-gptq`](https://huggingface.co/cantgetpastmesa): un
repositorio por modelo base, con una carpeta por configuración (`gptq_w4g64_s0/`, …) que
contiene `meta.json` y `quant.safetensors`. Formato en `src/inc_rtn_gptq.py`: enteros
empaquetados + escalas fp16 + *zero-points* uint8 por grupo; las capas no cuantizadas se toman
del modelo base de Hugging Face en el mismo commit (registrado en `meta.json`). Para usar uno:

```bash
hf download cantgetpastmesa/pro12-ptq-Qwen3-4B-Base-gptq --include "gptq_w4g64_s0/*" --local-dir pesos
python -c "import sys; sys.path.insert(0, 'src'); from inc_rtn_gptq import load_quantized; \
           model, tok, meta = load_quantized('pesos/gptq_w4g64_s0')"
python src/evaluar.py --quantized pesos/gptq_w4g64_s0 ...   # evaluarlo como en el artículo (ver --help)
```

Para verificar una copia local de los 30 checkpoints de la grilla principal:

```bash
cd <carpeta que contiene modelos_cuantizados/> && sha256sum -c <repo>/resultados/cuantizacion/checksums.sha256
```

Las RTN no necesitan pesos: `evaluar.py --rtn-bits B` las aplica en memoria (idénticas bit a
bit a las RTN guardadas por INC; prueba T7 de `tests/pruebas_extra.py`).

## Hardware y tiempos

| Hardware | Uso |
|---|---|
| 4× NVIDIA A40 (46 GB), 48 núcleos, 251 GB de RAM | grilla RTN, cuantización GPTQ (el 30B necesita ~130 GB de RAM), ablaciones, evaluación de OLMo-2-7B y del 30B |
| 1× NVIDIA L40-48C (48 GB), 12 núcleos, 47 GB de RAM | evaluación de Qwen3-4B, OLMoE y OLMo-2-1B |
| CPU | notebooks, análisis y pruebas |

| Paso | Tiempo |
|---|---|
| Grilla RTN (90 configuraciones, 1 A40 por modelo; el 30B en 2) | 3,4 h de GPU medidas (30B: 1,8 h) |
| 30 cuantizaciones GPTQ (A40) | 30,1 GPU-horas medidas: 30B ≈ 3,4 h por corrida; OLMoE ≈ 40 min; OLMo-7B ≈ 35 min; Qwen3-4B ≈ 20 min; OLMo-1B ≈ 6,5 min |
| Pase de evaluación | 22 h medidas en la L40 (3 modelos + ítem D); en A40, 9 h para OLMo-2-7B y 113 GPU-horas para el 30B (~2,8 h por configuración sin MGSM y ~3 h por configuración de MGSM, en 2 GPUs). Detalle en `resultados/eval/cola_eval_*.tsv` |
| Notebooks (CPU) | 01: ~10–20 min (descargas); 02: ~7 min; 03: ~4 min; 04: ~1 min (+ ~10 min la primera vez que corre `comparar.py` sobre los resultados reales) |
| Pruebas (CPU) | ~10 min en total |

Software: Python 3.12, PyTorch 2.14.1 (CUDA 12.6), transformers 4.57.6,
neural-compressor-pt 3.10, lm-eval 0.4.13 (ver `requirements.txt`).

## Datos

Fuentes, licencias y descripción en [`datos/README.md`](datos/README.md). Todo se descarga de
Hugging Face; `01_datos.ipynb` reconstruye los subconjuntos evaluados y las muestras de
calibración y los guarda en `datos/procesados/` (que es lo que va en el `.zip`).

## Reproducibilidad

- Semillas fijas: `src/semillas.py` (random, numpy, torch) en los notebooks y en `evaluar.py`;
  lm-eval con sus semillas explícitas; la semilla de calibración de GPTQ queda en cada `meta.json`.
- Versiones de los modelos fijadas al commit de Hugging Face registrado en los `meta.json`.
- Tamaño de lote fijo y log-softmax en fp32 en la evaluación; ruido de fondo medido (bf16 con
  otro lote) y reportado junto a cada resultado.
