"""
datos.py - carga, descripción y preprocesamiento de los conjuntos de datos del proyecto.

Lo usa notebooks/01_datos.ipynb. Todos los datos vienen de Hugging Face (ver datos/README.md
para fuentes y licencias). Aquí no se modifica ningún dato: el "preprocesamiento" del
proyecto es (1) escoger los subconjuntos exactos que evalúa lm-eval, (2) la muestra de
calibración de GPTQ y (3) el texto de perplejidad; estas funciones los reconstruyen para
describirlos y guardarlos en datos/procesados/.

Conjuntos
  Global-MMLU (CohereForAI/Global-MMLU, en y es)   conocimiento, opción múltiple, 57 materias
  Belebele    (facebook/belebele, eng_Latn y spa_Latn)   comprensión lectora, opción múltiple
  MGSM        (juletxara/mgsm, en y es)            matemáticas, generativa
  C4          (allenai/c4: en y multilingual/es)   perplejidad (validación) y calibración (train)
  Pile-val    (mit-han-lab/pile-val-backup)        calibración de GPTQ de la grilla principal
"""
import hashlib
import random
import re
import sys
import os

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FUENTES = {
    "global_mmlu": dict(path="CohereForAI/Global-MMLU", idiomas={"en": "en", "es": "es"}),
    "belebele": dict(path="facebook/belebele", idiomas={"en": "eng_Latn", "es": "spa_Latn"}),
    "mgsm": dict(path="juletxara/mgsm", idiomas={"en": "en", "es": "es"}),
}
LIMITE_MMLU = 50          # preguntas por materia e idioma (cola_eval.py: "...|5|50")


def cargar(nombre: str, idioma: str, split: str = "test") -> pd.DataFrame:
    """Descarga (o lee de la caché) un benchmark en un idioma como DataFrame.

    Args:
        nombre: ``"global_mmlu"``, ``"belebele"`` o ``"mgsm"``.
        idioma: ``"en"`` o ``"es"``.
        split: Partición (``"test"``, ``"dev"`` para Global-MMLU, ``"train"`` para MGSM).

    Returns:
        Las filas en el orden del conjunto de datos (el mismo que usa lm-eval), con una
        columna ``orden`` (posición original).
    """
    from datasets import load_dataset
    f = FUENTES[nombre]
    ds = load_dataset(f["path"], f["idiomas"][idioma], split=split)
    df = ds.to_pandas()
    df.insert(0, "orden", np.arange(len(df)))
    return df


def subconjunto_mmlu(df: pd.DataFrame, limite: int = LIMITE_MMLU) -> pd.DataFrame:
    """Ítems de Global-MMLU que evalúa lm-eval con ``--limit``: los primeros por materia.

    En lm-eval 0.4.13 cada materia es una subtarea que filtra el split ``test`` por
    ``subject`` (``process_docs``) y el límite toma los primeros ``limite`` documentos en ese
    orden. ``doc_id`` es la posición dentro de la materia, que es como lm-eval los numera.

    Args:
        df: Split ``test`` completo de un idioma (salida de :func:`cargar`).
        limite: Ítems por materia.

    Returns:
        DataFrame con las filas elegidas y la columna ``doc_id``.
    """
    partes = []
    for _, g in df.groupby("subject", sort=True):
        g = g.sort_values("orden").head(limite).copy()
        g.insert(1, "doc_id", np.arange(len(g)))
        partes.append(g)
    return pd.concat(partes, ignore_index=True)


def verificar_paralelo(en: pd.DataFrame, es: pd.DataFrame, claves, por=None) -> dict:
    """Comprueba que dos idiomas tienen los mismos ítems en las mismas posiciones.

    comparar.py empareja inglés y español por (subtarea, doc_id): eso solo es válido si la
    pregunta en la posición i es la misma en ambos idiomas.

    Args:
        en: Ítems en inglés.
        es: Ítems en español.
        claves: Columna(s) que identifican la pregunta (p. ej. ``"sample_id"`` o
            ``["link", "question_number"]``).
        por: Columna(s) de agrupación que acompañan a la posición (p. ej. ``["subject",
            "doc_id"]``); None = posición global.

    Returns:
        ``{"n_en", "n_es", "coinciden", "fraccion"}``.
    """
    claves = [claves] if isinstance(claves, str) else list(claves)
    pos = list(por) if por else ["orden"]
    a = en[pos + claves].reset_index(drop=True)
    b = es[pos + claves].reset_index(drop=True)
    m = a.merge(b, on=pos, suffixes=("_en", "_es"))
    iguales = np.ones(len(m), dtype=bool)
    for c in claves:
        iguales &= (m[c + "_en"].astype(str).values == m[c + "_es"].astype(str).values)
    return {"n_en": len(en), "n_es": len(es), "coinciden": int(iguales.sum()),
            "fraccion": float(iguales.mean()) if len(m) else float("nan")}


def texto_item(nombre: str, fila) -> str:
    """Texto que ve el modelo para un ítem (sin los ejemplos few-shot), como en lm-eval.

    Args:
        nombre: ``"global_mmlu"``, ``"belebele"`` o ``"mgsm"``.
        fila: Fila del DataFrame del benchmark.

    Returns:
        Pregunta + opciones (opción múltiple) o pregunta (MGSM).
    """
    if nombre == "global_mmlu":
        return (f"{str(fila['question']).strip()}\nA. {fila['option_a']}\nB. {fila['option_b']}\n"
                f"C. {fila['option_c']}\nD. {fila['option_d']}\nAnswer:")
    if nombre == "belebele":
        return (f"P: {fila['flores_passage']}\nQ: {str(fila['question']).strip()}\nA: {fila['mc_answer1']}\n"
                f"B: {fila['mc_answer2']}\nC: {fila['mc_answer3']}\nD: {fila['mc_answer4']}\nAnswer:")
    if nombre == "mgsm":
        return str(fila["question"])
    raise ValueError(nombre)


def estadisticas_tokens(textos, tokenizer) -> pd.DataFrame:
    """Caracteres, palabras, bytes y tokens por texto, y la fertilidad del tokenizador.

    La fertilidad (tokens por palabra) mide cuánto fragmenta el tokenizador un idioma; si
    es mayor en español, cada pregunta en español ocupa más tokens y la perplejidad por token
    no es comparable entre idiomas (de ahí que se reporten bits por byte).

    Args:
        textos: Lista de cadenas.
        tokenizer: Tokenizador de transformers.

    Returns:
        DataFrame con ``caracteres``, ``palabras``, ``bytes``, ``tokens``,
        ``tokens_por_palabra`` y ``bytes_por_token`` por texto.
    """
    ids = tokenizer(list(textos), add_special_tokens=False)["input_ids"]
    filas = []
    for t, x in zip(textos, ids):
        palabras = len(re.findall(r"\w+", t))
        b = len(t.encode("utf-8"))
        filas.append({"caracteres": len(t), "palabras": palabras, "bytes": b, "tokens": len(x),
                      "tokens_por_palabra": len(x) / max(palabras, 1), "bytes_por_token": b / max(len(x), 1)})
    return pd.DataFrame(filas)


def resumen_estadisticas(df: pd.DataFrame) -> pd.Series:
    """Media, mediana y percentil 95 de los tokens, y la fertilidad agregada.

    Args:
        df: Salida de :func:`estadisticas_tokens`.

    Returns:
        Serie con ``n``, ``tokens_media``, ``tokens_mediana``, ``tokens_p95``,
        ``tokens_max``, ``tokens_por_palabra`` (cociente de sumas) y ``bytes_por_token``.
    """
    return pd.Series({
        "n": len(df), "tokens_media": df.tokens.mean(), "tokens_mediana": df.tokens.median(),
        "tokens_p95": df.tokens.quantile(0.95), "tokens_max": df.tokens.max(),
        "tokens_por_palabra": df.tokens.sum() / max(df.palabras.sum(), 1),
        "bytes_por_token": df.bytes.sum() / max(df.tokens.sum(), 1),
    })


def indices_calibracion(textos, tok, n: int = 128, seqlen: int = 2048, seed: int = 0):
    """Documentos que usa GPTQ para calibrar, con la MISMA lógica que ``calib_batches``.

    ``inc_rtn_gptq.calib_batches`` baraja los índices con ``random.Random(seed)``, concatena
    documentos (cada uno seguido del token EOS) y corta secuencias de ``seqlen`` tokens hasta
    tener ``n``. Esta función repite ese recorrido y además devuelve qué documentos entraron
    (tests/prueba_datos.py comprueba que las secuencias son idénticas).

    Args:
        textos: Secuencia indexable con el texto de cada documento (p. ej. ``ds["text"]``
            o una función ``i -> texto`` envuelta en una lista perezosa).
        tok: Tokenizador del modelo.
        n: Número de secuencias.
        seqlen: Tokens por secuencia.
        seed: Semilla de calibración.

    Returns:
        Tupla ``(secuencias, docs)``: lista de ``n`` listas de ids y lista de los índices de
        documento usados, en orden (el último puede haberse usado solo en parte).

    Raises:
        RuntimeError: Si los documentos no alcanzan.
    """
    idx = list(range(len(textos)))
    random.Random(seed).shuffle(idx)
    buf, out, usados = [], [], []
    for i in idx:
        buf += tok(textos[i]).input_ids + [tok.eos_token_id]
        usados.append(i)
        while len(buf) >= seqlen and len(out) < n:
            out.append(buf[:seqlen])
            buf = buf[seqlen:]
        if len(out) == n:
            return out, usados
    raise RuntimeError("dataset insuficiente")


def huella(x) -> str:
    """SHA-256 (16 primeros caracteres) de un texto o de una lista de listas de enteros.

    Args:
        x: Cadena o lista de secuencias de ids.

    Returns:
        Huella hexadecimal, para comprobar que dos máquinas usan exactamente los mismos datos.
    """
    if isinstance(x, str):
        b = x.encode("utf-8")
    else:
        b = np.asarray([v for s in x for v in s], dtype=np.int64).tobytes()
    return hashlib.sha256(b).hexdigest()[:16]
