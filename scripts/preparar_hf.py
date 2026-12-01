"""Prepara los checkpoints GPTQ para subirlos a Hugging Face: un repositorio por modelo base.

Crea, sin copiar datos (enlaces duros en el mismo disco), una carpeta por modelo:

    <destino>/<Modelo>/
        README.md                    ficha del modelo (generada aquí)
        gptq_w4g64_s0/meta.json      (enlace duro a <origen>/<Modelo>_gptq_w4g64_s0/meta.json)
        gptq_w4g64_s0/quant.safetensors
        ...

Uso (en el Mac, desde la raíz del repositorio):
    python scripts/preparar_hf.py --usuario <usuario-hf>
    # opciones: --origen ~/ptq_backup/modelos_cuantizados  --destino ~/ptq_backup/hf

Después: bash scripts/subir_hf.sh  y  python scripts/verificar_hf.py.
"""
import argparse
import json
import os
import re
import sys

PATRON = re.compile(r"^(?P<modelo>.+?)_(?P<config>gptq_w\d+g\d+(?:_[a-z0-9]+)?_s\d+)$")
GITHUB = "https://github.com/cantgetpastmesa/pro12_ptq"
TIPO = {"OLMoE-1B-7B-0125": "MoE", "Qwen3-30B-A3B-Base": "MoE"}
CALIB = {"pile": "The Pile (validación, `mit-han-lab/pile-val-backup`)",
         "c4-en": "C4 en inglés (entrenamiento, `allenai/c4`)",
         "c4-es": "mC4 en español (entrenamiento, `allenai/c4` multilingüe)"}


def tamano(path):
    """Tamaño en GB de un archivo."""
    return os.path.getsize(path) / 1e9


def ficha(modelo, base, configs, usuario):
    """Texto del README.md (ficha de modelo de Hugging Face) de un modelo.

    Args:
        modelo: Nombre corto (``Qwen3-4B-Base``).
        base: Id de HF del modelo base (``Qwen/Qwen3-4B-Base``).
        configs: Lista de ``(nombre, meta, GB)``.
        usuario: Usuario u organización de HF.
    """
    repo = f"{usuario}/pro12-ptq-{modelo}-gptq"
    filas = []
    for nombre, meta, gb in configs:
        filas.append(f"| `{nombre}` | {meta['bits']} | {meta['group_size']} | {meta.get('seed', '')} | "
                     f"{CALIB.get(meta.get('calib', 'pile'), meta.get('calib', ''))} | {gb:.2f} |")
    ejemplo = configs[0][0]
    for nombre, _, _ in configs:
        if nombre == "gptq_w4g64_s0":
            ejemplo = nombre
    rev = configs[0][1].get("revision", "")
    return f"""---
license: apache-2.0
base_model: {base}
library_name: transformers
language:
- en
- es
tags:
- gptq
- quantization
- post-training-quantization
- weight-only
{'- mixture-of-experts' if TIPO.get(modelo) == 'MoE' else '- dense'}
---

# {modelo}: checkpoints GPTQ (PRO 12, Uniandes)

Pesos cuantizados con GPTQ solo de pesos (W*b*A16) de [`{base}`](https://huggingface.co/{base})
(commit `{rev}`), producidos para el proyecto *Cuantización post-entrenamiento en LLMs densos y
Mixture-of-Experts: evaluación comparativa* (curso de Procesamiento de Lenguaje Natural,
Universidad de los Andes, 2026). Código, resultados y artículo: {GITHUB}.

*Weight-only GPTQ checkpoints of `{base}` used in a comparative study of post-training
quantization in dense and MoE LLMs (English/Spanish evaluation). The format is custom: load
them with the repository code, as shown below.*

## Configuraciones

Cada carpeta es una configuración. Cuantizador asimétrico min-max por grupos (el de GPTQ), sin
*act-order* y con un solo bloque por capa, de modo que la cuadrícula (escalas y *zero-points*)
es idéntica a la de RTN con los mismos bits y grupo. El enrutador de los MoE, el `lm_head` y los
*embeddings* quedan en bf16. Calibración: 128 secuencias de 2.048 tokens; la semilla escoge las
secuencias.

| Carpeta | Bits | Grupo | Semilla | Calibración | GB |
|---|---|---|---|---|---|
{chr(10).join(filas)}

## Formato

`quant.safetensors` guarda, por cada capa lineal cuantizada, los enteros empaquetados, las
escalas en fp16 y los *zero-points* en uint8 por grupo; `meta.json` registra el modelo base, su
commit, la configuración y la lista de capas. Las capas no cuantizadas se toman del modelo base
en ese mismo commit, así que la carga descarga también el modelo base.

## Uso

```bash
git clone {GITHUB} && cd pro12_ptq
pip install -r requirements.txt
hf download {repo} --include "{ejemplo}/*" --local-dir pesos
```

```python
import sys; sys.path.insert(0, "src")
from inc_rtn_gptq import load_quantized
model, tok, meta = load_quantized("pesos/{ejemplo}")   # modelo en bf16 con los pesos cuantizados
```

La evaluación del artículo se reproduce con `src/evaluar.py` y `src/cola_eval.py` (ver el README
del repositorio). Licencia: Apache 2.0, la del modelo base.
"""


def main():
    """Punto de entrada."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origen", default=os.path.expanduser("~/ptq_backup/modelos_cuantizados"))
    ap.add_argument("--destino", default=os.path.expanduser("~/ptq_backup/hf"))
    ap.add_argument("--usuario", required=True, help="usuario u organización de Hugging Face")
    args = ap.parse_args()

    por_modelo = {}
    for d in sorted(os.listdir(args.origen)):
        m = PATRON.match(d)
        src = os.path.join(args.origen, d)
        if not m or not os.path.isdir(src):
            continue
        if not all(os.path.exists(os.path.join(src, f)) for f in ("meta.json", "quant.safetensors")):
            print(f"aviso: {d} no tiene meta.json y quant.safetensors; se omite")
            continue
        por_modelo.setdefault(m.group("modelo"), []).append((m.group("config"), src))
    if not por_modelo:
        sys.exit(f"no encontré checkpoints GPTQ en {args.origen}")

    total = 0.0
    for modelo, lista in por_modelo.items():
        configs, base = [], None
        for nombre, src in lista:
            dst = os.path.join(args.destino, modelo, nombre)
            os.makedirs(dst, exist_ok=True)
            for f in ("meta.json", "quant.safetensors"):
                a, b = os.path.join(src, f), os.path.join(dst, f)
                if os.path.exists(b) and os.path.samefile(a, b):
                    continue
                if os.path.exists(b):
                    os.remove(b)
                os.link(a, b)          # enlace duro: no ocupa espacio extra
            meta = json.load(open(os.path.join(src, "meta.json")))
            base = base or meta["model"]
            gb = tamano(os.path.join(src, "quant.safetensors"))
            total += gb
            configs.append((nombre, meta, gb))
        with open(os.path.join(args.destino, modelo, "README.md"), "w") as fh:
            fh.write(ficha(modelo, base, configs, args.usuario))
        print(f"{modelo}: {len(configs)} configuraciones, {sum(c[2] for c in configs):.1f} GB "
              f"-> {args.usuario}/pro12-ptq-{modelo}-gptq")
    print(f"total: {total:.1f} GB en {args.destino}")


if __name__ == "__main__":
    main()
