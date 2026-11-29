# Datos

El proyecto **no genera ni anota datos nuevos**. Usa conjuntos públicos de Hugging Face, que
los scripts descargan solos (`datasets.load_dataset`). Lo que sí hace es **escoger
subconjuntos** (qué preguntas se evalúan, qué documentos calibran GPTQ, qué texto mide la
perplejidad). El notebook `notebooks/01_datos.ipynb` reconstruye esos subconjuntos con el
mismo código que usan los scripts, los describe y los guarda en `datos/procesados/`.

## Fuentes y licencias

| Conjunto | Uso en el proyecto | Fuente (Hugging Face) | Subconjunto | Licencia |
|---|---|---|---|---|
| Global-MMLU | Evaluación: conocimiento, opción múltiple, 57 materias, EN y ES | [`CohereForAI/Global-MMLU`](https://huggingface.co/datasets/CohereLabs/Global-MMLU) (configs `en`, `es`) | split `test`, primeras 50 preguntas por materia (~2.850 por idioma); few-shot: split `dev` | Apache 2.0 |
| Belebele | Evaluación: comprensión lectora, opción múltiple, EN y ES | [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele) (`eng_Latn`, `spa_Latn`) | las 900 preguntas por idioma; few-shot: las primeras del propio split (no hay `dev`) | CC BY-SA 4.0 |
| MGSM | Evaluación: matemáticas, generativa (GSM8K traducido), EN y ES | [`juletxara/mgsm`](https://huggingface.co/datasets/juletxara/mgsm) (`en`, `es`) | las 250 de `test`; few-shot: las 8 de `train` | CC BY-SA 4.0 (la ficha cita también la licencia MIT de GSM8K) |
| C4 (inglés) | Perplejidad / bits por byte | [`allenai/c4`](https://huggingface.co/datasets/allenai/c4), `en/c4-validation.00000-of-00008.json.gz` | primeros 3.000 documentos unidos con espacios, 256 ventanas × 2.048 tokens | ODC-BY 1.0 |
| C4 (español, mC4) | Perplejidad en español (Qwen3); calibración del ítem D | `allenai/c4`, `multilingual/c4-es-validation.tfrecord-00000-of-00016.json.gz` (perplejidad) y `multilingual/c4-es.tfrecord-00000-of-02048.json.gz` (calibración) | como C4-en | ODC-BY 1.0 |
| C4 (inglés, train) | Calibración del ítem D | `allenai/c4`, `en/c4-train.00000-of-01024.json.gz` | 128 secuencias × 2.048 tokens por semilla | ODC-BY 1.0 |
| Pile (validación) | Calibración de GPTQ (grilla principal) | [`mit-han-lab/pile-val-backup`](https://huggingface.co/datasets/mit-han-lab/pile-val-backup) | 128 secuencias × 2.048 tokens por semilla (0, 1, 2) | sin licencia declarada en la ficha ("respetar la licencia original"); The Pile mezcla fuentes con licencias distintas, así que **no se redistribuye** |

Los nombres de los archivos de C4 en español se verificaron en Hugging Face el 2026-11-29.

Modelos (pesos de Hugging Face, Apache 2.0): `allenai/OLMo-2-0425-1B`, `allenai/OLMo-2-1124-7B`,
`allenai/OLMoE-1B-7B-0125`, `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-30B-A3B-Base`.

## Qué hay en `procesados/` (lo escribe `01_datos.ipynb`)

| Archivo | Contenido |
|---|---|
| `global_mmlu_{en,es}_evaluados.jsonl.gz` | Las preguntas exactas que evalúa lm-eval (materia, `doc_id`, `sample_id`, pregunta, opciones, respuesta, etiqueta cultural) |
| `belebele_{en,es}.jsonl.gz`, `mgsm_{en,es}.jsonl.gz` | Los ítems evaluados de Belebele y MGSM |
| `estadisticas_benchmarks.csv` | Ítems, longitudes en tokens y fertilidad del tokenizador (tokens por palabra) por benchmark, idioma y tokenizador |
| `estadisticas_c4.csv` | Documentos, caracteres, tokens, bytes por token y ventanas disponibles por corpus y tokenizador |
| `calibracion_<modelo>_<calib>_s<semilla>.json` | Índices de los documentos que usó GPTQ, composición por dominio (Pile) y huella SHA-256 de las secuencias |
| `huellas.json` | Huella SHA-256 de cada texto de evaluación, para comprobar que dos máquinas usan los mismos datos |

## Cómo reproducirlo

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_datos.ipynb
```

Necesita internet (Hugging Face), no GPU. Descarga ~1 GB (Pile-val 471 MB, C4 ~380 MB, los
benchmarks y los tokenizadores). Para el `.zip` de la entrega, comprimir `datos/procesados/`.
