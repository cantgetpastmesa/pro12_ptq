#!/usr/bin/env python3
"""
cola_eval.py - evalúa, una tras otra en las GPUs visibles, todas las configuraciones de uno o
más modelos: bf16, RTN w8/w4/w3/w2 (en memoria: no hay nada que subir), las GPTQ (en cuanto
su carpeta está completa en modelos_cuantizados/, p. ej. subida con rsync) y, al final de cada
modelo, la referencia bf16 otra vez con otro tamaño de lote (ruido de fondo).

Cada configuración se evalúa en UN proceso de evaluar.py, que carga el modelo una sola vez y
corre: todos los grupos de tareas de lm-eval, la perplejidad en C4 (ítem C del plan) y las
rutas de los expertos (ítem E, solo MoE).

Uso (dentro de tmux; las GPUs se eligen con CUDA_VISIBLE_DEVICES, como siempre):
  # L40: los 4 modelos pequeños, con subidas desde el Mac (subir.sh)
  python cola_eval.py --modelos Qwen/Qwen3-4B-Base,allenai/OLMoE-1B-7B-0125,allenai/OLMo-2-0425-1B,allenai/OLMo-2-1124-7B \\
      --batch-size 4 --borrar --borrar-base
  # ml-server03: el 30B en 2 A40 (lote 2, ruido con lote 1, ~28 GiB del modelo en la GPU 0)
  CUDA_VISIBLE_DEVICES=0,1 python cola_eval.py --modelos Qwen/Qwen3-30B-A3B-Base --borrar \\
      --batch-size 2 --batch-ruido 1 --max-memory 0:28GiB,1:42GiB
  # Ítem D (calibración en español): solo las 3 semillas w4 calibradas en C4-es, sin MGSM
  python cola_eval.py --modelos Qwen/Qwen3-4B-Base --calib c4-es --gptq 4:0,4:1,4:2 --sin-rtn --sin-ruido \\
      --evals "global_mmlu_full_en,global_mmlu_full_es|5|50" --evals "belebele_eng_Latn,belebele_spa_Latn|5|"
  python cola_eval.py --modelos ... --dry-run          # solo el estado de cada configuración

Evaluaciones: grupos "tareas|k-shot|límite por subtarea[|lote]" (--evals, repetible; reemplaza a estos).
  El cuarto campo fija el lote de ese grupo (el ruido usa la mitad); sin él, --batch-size.
  Ejemplo de la L40: opción múltiple con lote 2 (memoria) y MGSM con lote 8 (velocidad):
    --batch-size 2 --evals "global_mmlu_full_en,global_mmlu_full_es|5|50" --evals "belebele_eng_Latn,belebele_spa_Latn|5|"
    --evals "mgsm_native_cot_en,mgsm_native_cot_es|8||8"
  Por defecto:
  "global_mmlu_full_en,global_mmlu_full_es|5|50"   50 preguntas por materia e idioma (~2.850)
  "belebele_eng_Latn,belebele_spa_Latn|5|"          completo: 900 por idioma
  "mgsm_native_cot_en,mgsm_native_cot_es|8|"        generativa, cadena de pensamiento en el idioma
Perplejidad (--sin-ppl para no medirla):
  C4-en  en las configuraciones de tipo --ppl-en-tipos  (por defecto bf16 y gptq: RTN ya la tiene
         de la grilla RTN; la de bf16 sirve para comparar el hardware con la grilla en A40)
  C4-es  en las de tipo --ppl-es-tipos (bf16, rtn, gptq) de los modelos que coinciden con
         --multilingue (por defecto "Qwen": OLMo es casi solo inglés)
Rutas de expertos (--sin-rutas): en los modelos que coinciden con --moe ("OLMoE|-A\\d+B"),
  C4-en siempre y C4-es si además coinciden con --multilingue. El ruido las captura con lote 1.

Todas las configuraciones de un modelo deben evaluarse en el MISMO tipo de GPU (la numérica de
bf16 cambia entre A40 y L40 y eso aparecería como flips).

Orden: por modelo, bf16 -> RTN -> GPTQ (--gptq; por defecto w4 s0, w3, w2, w4 s1, w4 s2, w8) ->
ruido. Si la GPTQ que sigue aún no se ha subido, sigue con lo que sí pueda (p. ej. el siguiente
modelo) y la espera. Una GPTQ está lista cuando su carpeta tiene meta.json y quant.safetensors
(rsync escribe en un archivo temporal y lo renombra al terminar; no usar scp para subirlas).
Ruido: bf16 con --batch-ruido (por defecto la mitad de --batch-size): los flips entre esa
corrida y la principal son el ruido de fondo numérico (pásenla a comparar.py como un --quant más).
Reanudable: cada pieza ya hecha (su archivo existe) se salta. Si falla la evaluación bf16 de un
modelo, se omiten las demás de ese modelo (casi siempre es el mismo error).
--borrar       borra quant.safetensors de cada GPTQ cuando TODAS sus piezas están hechas (quedan
               meta.json y los resultados; para evaluar otras tareas habría que volver a subirla)
--borrar-base  borra el modelo base de la caché de HF cuando termina todo lo de ese modelo
Disco: como mucho --max-activos modelos a la vez (por defecto 2: el que se evalúa y el siguiente),
y no se empieza un modelo cuya base no está descargada si no queda espacio para ella + --margen-disco.
Ctrl-C una vez: termina la configuración en curso y para. Dos veces: la detiene.
Registro: logs/cola_eval.tsv y logs/eval_<carpeta>[_bs<n>].log
"""
import argparse
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field

AQUI = os.path.dirname(os.path.abspath(__file__))
EVALS_POR_DEFECTO = ["global_mmlu_full_en,global_mmlu_full_es|5|50",
                     "belebele_eng_Latn,belebele_spa_Latn|5|",
                     "mgsm_native_cot_en,mgsm_native_cot_es|8|"]
PRIORIDAD_GPTQ = [(4, 0), (3, 0), (2, 0), (4, 1), (4, 2), (8, 0)]
BASE_GB = {"Qwen3-30B-A3B-Base": 62, "OLMoE-1B-7B-0125": 28, "OLMo-2-1124-7B": 30, "Qwen3-4B-Base": 9,
           "OLMo-2-0425-1B": 6}    # GB del modelo base en la caché de HF: los OLMo están en fp32 (otros: 30 GB)


def base_en_cache(m: str) -> bool:
    """Indica si el modelo base ya está en disco (carpeta local o caché de Hugging Face).

    Args:
        m: Id de Hugging Face o ruta local.

    Returns:
        True si no hace falta descargarlo.
    """
    if os.path.isdir(m):
        return True
    from huggingface_hub.constants import HF_HUB_CACHE
    d = os.path.join(HF_HUB_CACHE, "models--" + m.replace("/", "--"), "snapshots")
    return os.path.isdir(d) and any(True for _ in os.scandir(d))


@dataclass
class Grupo:
    """Un grupo de tareas de lm-eval que se evalúa en una sola llamada.

    Attributes:
        tareas: Nombres de tareas separados por comas.
        k: Número de ejemplos k-shot (None = el de la tarea).
        limite: Ítems por subtarea (None = todos).
        bs: Tamaño de lote propio del grupo (None = el de la configuración). La corrida de ruido
            usa la mitad.
    """
    tareas: str
    k: object
    limite: object
    bs: object = None

    def texto(self, bs=None) -> str:
        """Forma ``"tareas|k|límite[|lote]"`` que entiende evaluar.py.

        Args:
            bs: Lote a escribir en lugar del propio del grupo (lo usa la corrida de ruido).

        Returns:
            La cadena del grupo.
        """
        lim = "" if self.limite is None else (int(self.limite) if float(self.limite).is_integer() else self.limite)
        b = bs if bs is not None else self.bs
        return f"{self.tareas}|{'' if self.k is None else self.k}|{lim}" + ("" if b is None else f"|{b}")

    def lote(self, t) -> int:
        """Lote efectivo de este grupo en la configuración ``t``.

        Args:
            t: :class:`Trabajo`; si es la corrida de ruido y el grupo fija su lote, se usa la mitad.

        Returns:
            El tamaño de lote.
        """
        if self.bs is None:
            return t.bs
        return max(1, self.bs // 2) if t.tipo == "ruido" else self.bs

    def archivo(self, G, bs: int) -> str:
        """Nombre del archivo de muestras que escribe la evaluación con lote ``bs``.

        Args:
            G: Módulo inc_rtn_gptq (para ``eval_basename``).
            bs: Tamaño de lote.

        Returns:
            Nombre de archivo (sin carpeta).
        """
        return G.eval_basename(self.tareas, self.k, bs, self.limite) + "_samples.jsonl.gz"


@dataclass
class Trabajo:
    """Una configuración de un modelo que se evalúa en un proceso de evaluar.py.

    Attributes:
        modelo: Id de HF del modelo base.
        tipo: ``bf16`` | ``rtn`` | ``gptq`` | ``ruido`` (bf16 otra vez, con otro lote).
        bits: Bits de los pesos (16 para bf16 / ruido).
        seed: Semilla de calibración (GPTQ).
        carpeta: Carpeta de resultados (la del checkpoint, para GPTQ).
        bs: Tamaño de lote de lm-eval.
        ppl: Corpus de perplejidad que le tocan.
        rutas: Corpus de rutas de expertos que le tocan.
        rutas_bs: Lote de la captura de rutas.
        estado: ``pendiente`` | ``hecho`` | ``fallo`` | ``omitido``.
        faltan: Piezas que faltan (se recalcula con :func:`main.actualizar`).
    """
    modelo: str
    tipo: str
    bits: int
    seed: int
    carpeta: str
    bs: int = 8
    ppl: list = field(default_factory=list)
    rutas: list = field(default_factory=list)
    rutas_bs: int = 2
    estado: str = "pendiente"
    faltan: list = field(default_factory=list)

    def nombre(self) -> str:
        """Etiqueta para los mensajes y el registro."""
        return os.path.basename(self.carpeta) + (f" [ruido, bs{self.bs}]" if self.tipo == "ruido" else "")


def ahora() -> str:
    """Fecha y hora actuales (``AAAA-MM-DD HH:MM``) para los mensajes."""
    return time.strftime("%Y-%m-%d %H:%M")


def parse_grupo(s: str) -> Grupo:
    """Convierte ``"tareas|k|límite[|lote]"`` en un :class:`Grupo`.

    Args:
        s: Cadena del grupo; k, límite y lote pueden ir vacíos.

    Returns:
        El grupo.
    """
    partes = (s.split("|") + ["", "", ""])[:4]
    tareas, k, lim, bs = [p.strip() for p in partes]
    return Grupo(tareas, int(k) if k else None, float(lim) if lim else None, int(bs) if bs else None)


def parse_gptq(s: str):
    """Convierte ``"4:0,4:1,3:0"`` en ``[(4, 0), (4, 1), (3, 0)]`` (bits, semilla).

    Args:
        s: Lista ``bits:semilla`` separada por comas; vacía = ninguna GPTQ.

    Returns:
        Lista de tuplas ``(bits, semilla)`` en el orden dado.

    Raises:
        ValueError: Si algún elemento no tiene la forma ``bits:semilla``.
    """
    out = []
    for x in [x.strip() for x in s.split(",") if x.strip()]:
        b, sep, sd = x.partition(":")
        if not sep:
            raise ValueError(f"--gptq: '{x}' no tiene la forma bits:semilla")
        out.append((int(b), int(sd)))
    return out


def revision_de(out: str, nombre: str):
    """Commit de HF con el que se cuantizó el modelo (de cualquier meta.json de sus GPTQ).

    Args:
        out: Carpeta de los modelos cuantizados.
        nombre: Nombre corto del modelo (p. ej. ``Qwen3-4B-Base``).

    Returns:
        El commit, o None si no hay ningún meta.json con revisión.
    """
    for p in sorted(glob.glob(os.path.join(out, f"{nombre}_gptq_*", "meta.json"))):
        try:
            with open(p) as f:
                rev = json.load(f).get("revision")
            if rev:
                return rev
        except (OSError, ValueError):
            pass
    return None


def construir_trabajos(args, G, modelos):
    """Lista de configuraciones a evaluar, en orden, con las piezas que le tocan a cada una.

    Args:
        args: Argumentos de la línea de comandos.
        G: Módulo inc_rtn_gptq (nombres de carpetas).
        modelos: Ids de HF, en orden.

    Returns:
        Lista de :class:`Trabajo`.
    """
    trabajos = []
    tipos_en = set(x for x in args.ppl_en_tipos.split(",") if x)
    tipos_es = set(x for x in args.ppl_es_tipos.split(",") if x)
    for m in modelos:
        nombre = m.rstrip("/").split("/")[-1]
        multi = bool(re.search(args.multilingue, nombre)) if args.multilingue else False
        moe = bool(re.search(args.moe, nombre)) if args.moe else False

        def nuevo(tipo, bits, seed, carpeta, bs, rutas_bs=2):
            """Crea un :class:`Trabajo` con las piezas de perplejidad y rutas que le tocan a su tipo.

            Args:
                tipo: ``bf16``, ``rtn``, ``gptq`` o ``ruido``.
                bits: Bits de los pesos.
                seed: Semilla de calibración.
                carpeta: Carpeta de resultados.
                bs: Lote de lm-eval.
                rutas_bs: Lote de la captura de rutas.

            Returns:
                El trabajo.
            """
            ppl = [] if args.sin_ppl or tipo == "ruido" else (
                (["c4-en"] if tipo in tipos_en else []) + (["c4-es"] if multi and tipo in tipos_es else []))
            rutas = [] if args.sin_rutas or not moe else ["c4-en"] + (["c4-es"] if multi else [])
            return Trabajo(m, tipo, bits, seed, carpeta, bs=bs, ppl=ppl, rutas=rutas, rutas_bs=rutas_bs)

        trabajos.append(nuevo("bf16", 16, 0, os.path.join(args.out, f"{nombre}_bf16"), args.batch_size))
        if not args.sin_rtn:
            for b in (8, 4, 3, 2):
                trabajos.append(nuevo("rtn", b, 0, os.path.join(args.out, G.run_tag(m, "rtn", b, 0)),
                                      args.batch_size))
        for b, s in args.gptq_lista:
            trabajos.append(nuevo("gptq", b, s, os.path.join(args.out, G.run_tag(m, "gptq", b, s, args.calib)),
                                  args.batch_size))
        if not args.sin_ruido:   # mismo bf16 con otro lote -> flips (y rutas) que NO vienen de cuantizar
            trabajos.append(nuevo("ruido", 16, 0, os.path.join(args.out, f"{nombre}_bf16"), args.batch_ruido,
                                  rutas_bs=args.rutas_batch_ruido))
    return trabajos


def archivos_esperados(t, grupos, G):
    """Archivos que deben existir para dar por hecha una configuración.

    Usa los mismos valores por defecto que evaluar.py (longitud de ventana, número de
    ventanas de perplejidad y de rutas), que es quien escribe esos archivos.

    Args:
        t: El :class:`Trabajo`.
        grupos: Lista de :class:`Grupo`.
        G: Módulo inc_rtn_gptq.

    Returns:
        Diccionario ``{pieza: ruta}``; pieza es ``g<i>``, ``ppl:<corpus>`` o ``rutas:<corpus>``.
    """
    import evaluar as E
    seqlen, ppl_ventanas, rutas_ventanas = E.SEQLEN, E.PPL_VENTANAS, E.RUTAS_VENTANAS
    d = {f"g{i}": os.path.join(t.carpeta, g.archivo(G, g.lote(t))) for i, g in enumerate(grupos)}
    for c in t.ppl:
        d[f"ppl:{c}"] = os.path.join(t.carpeta, f"ppl_{c}_{ppl_ventanas}x{seqlen}.json")
    for c in t.rutas:
        d[f"rutas:{c}"] = os.path.join(t.carpeta, f"rutas_{c}_{rutas_ventanas}x{seqlen}_bs{t.rutas_bs}.npz")
    return d


def main():
    """Punto de entrada de la cola de evaluación (ver la ayuda del módulo)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", required=True, help="ids de HF separados por comas, en orden")
    ap.add_argument("--evals", action="append", default=None)
    ap.add_argument("--calib", default="pile", help="calibración de las GPTQ a evaluar (como en cola.py)")
    ap.add_argument("--gptq", default=",".join(f"{b}:{s}" for b, s in PRIORIDAD_GPTQ),
                    help="GPTQ a evaluar, 'bits:semilla' en orden (p. ej. 4:0,4:1,4:2; '' = ninguna)")
    ap.add_argument("--out", default="modelos_cuantizados")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--batch-ruido", type=int, default=None, help="lote del ruido (por defecto batch-size // 2)")
    ap.add_argument("--max-memory", default=None, help='límite por GPU, p. ej. "0:28GiB,1:42GiB"')
    ap.add_argument("--include-path", default=None)
    ap.add_argument("--borrar", action="store_true")
    ap.add_argument("--borrar-base", action="store_true")
    ap.add_argument("--sin-rtn", action="store_true")
    ap.add_argument("--sin-ruido", action="store_true", help="no repetir bf16 con otro lote (ruido de fondo)")
    ap.add_argument("--sin-ppl", action="store_true")
    ap.add_argument("--sin-rutas", action="store_true")
    ap.add_argument("--ppl-en-tipos", default="bf16,gptq")
    ap.add_argument("--ppl-es-tipos", default="bf16,rtn,gptq")
    ap.add_argument("--multilingue", default="Qwen", help="regex de los modelos con C4-es (perplejidad y rutas)")
    ap.add_argument("--moe", default=r"OLMoE|-A\d+B", help="regex de los modelos MoE (rutas de expertos)")
    ap.add_argument("--rutas-batch-ruido", type=int, default=1)
    ap.add_argument("--texto", action="append", default=[], help="corpus=archivo.txt (pruebas sin red)")
    ap.add_argument("--esperar-max", type=float, default=24.0, help="horas máximas esperando subidas")
    ap.add_argument("--max-activos", type=int, default=2, help="modelos a la vez con su base en disco")
    ap.add_argument("--margen-disco", type=float, default=10.0, help="GB que deben quedar libres")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--script", default=os.path.join(AQUI, "evaluar.py"))
    ap.add_argument("--espera", type=float, default=60.0, help="segundos entre revisiones de subidas")
    args = ap.parse_args()

    if args.batch_ruido is None:
        args.batch_ruido = max(1, args.batch_size // 2)
    if args.batch_ruido == args.batch_size and not args.sin_ruido:
        ap.error(f"--batch-ruido ({args.batch_ruido}) debe ser distinto de --batch-size: el ruido de fondo "
                 "es justamente el cambio de lote (o usen --sin-ruido)")
    args.gptq_lista = parse_gptq(args.gptq)
    for s_ in (args.evals or []):
        bs_ = parse_grupo(s_).bs
        if bs_ is not None and bs_ < 2 and not args.sin_ruido:
            ap.error(f"el grupo '{s_}' fija lote {bs_}: el ruido de fondo usa la mitad, así que debe ser >= 2")

    sys.path.insert(0, AQUI)
    import inc_rtn_gptq as G

    grupos = [parse_grupo(s) for s in (args.evals or EVALS_POR_DEFECTO)]
    modelos = [m.strip() for m in args.modelos.split(",") if m.strip()]
    revs = {m: revision_de(args.out, m.rstrip("/").split("/")[-1]) for m in modelos}
    trabajos = construir_trabajos(args, G, modelos)

    def listo(t):
        """Indica si la configuración se puede evaluar ya (una GPTQ necesita su checkpoint completo).

        Args:
            t: :class:`Trabajo`.

        Returns:
            True si se puede evaluar.
        """
        if t.tipo != "gptq":
            return True
        return all(os.path.exists(os.path.join(t.carpeta, f)) for f in ("meta.json", "quant.safetensors"))

    def actualizar(t):
        """Recalcula las piezas que le faltan a ``t`` y lo marca hecho si no falta ninguna.

        Args:
            t: :class:`Trabajo` (se modifica).
        """
        t.faltan = [k for k, p in archivos_esperados(t, grupos, G).items() if not os.path.exists(p)]
        if t.estado == "pendiente" and not t.faltan:
            t.estado = "hecho"

    for t in trabajos:
        actualizar(t)

    print(f"[{ahora()}] {len(modelos)} modelo(s), {len(trabajos)} configuraciones x {len(grupos)} grupo(s) | "
          f"lote {args.batch_size} (ruido {args.batch_ruido}) | max_memory {args.max_memory or '-'} | "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(todas)')}")
    for i, g in enumerate(grupos):
        print(f"   grupo g{i}: {g.tareas} | k={g.k} | límite={g.limite} | lote={g.bs or args.batch_size}")
    for m in modelos:
        print(f"   {m}: revisión {revs[m] or '(ninguna en meta.json: se usa la actual de HF)'}")
    if args.dry_run:
        for t in trabajos:
            if t.estado == "hecho":
                e = "hecho"
            elif listo(t):
                e = "listo, faltan: " + " ".join(t.faltan)
            else:
                e = "esperando subida"
            print(f"   {t.nombre():44s} {e}")
        return

    pendientes = [t for t in trabajos if t.estado == "pendiente"]
    if not pendientes:
        print(f"[{ahora()}] nada pendiente.")
        return

    # Descarga (y validación) de todas las tareas y de los textos de C4 antes de empezar
    os.makedirs("logs", exist_ok=True)
    print(f"[{ahora()}] descargando/verificando las tareas de lm-eval y los textos de C4 ...", flush=True)
    todas = sorted({x for g in grupos for x in g.tareas.split(",")})
    corpus = sorted({c for t in pendientes for c in t.ppl + t.rutas} - {x.split("=", 1)[0] for x in args.texto})
    code = ("import sys, types; sys.path.insert(0, %r)\n"
            "from lm_eval.tasks import TaskManager, get_task_dict\n"
            "get_task_dict(%r, TaskManager(include_path=%r))\n"
            "import evaluar, quantize_rtn\n"
            "for c in %r:\n"
            "    t = quantize_rtn.load_eval_text(types.SimpleNamespace(text_file=None, c4_file=evaluar.CORPUS_PPL[c],"
            " c4_docs=evaluar.PPL_DOCS))\n"
            "    print(c, len(t), 'caracteres')\n") % (AQUI, todas, args.include_path, corpus)
    with open(os.path.join("logs", "eval_preparacion.log"), "w") as f:
        r = subprocess.run([sys.executable, "-c", code], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit("ERROR: no se pudieron cargar las tareas o los textos de C4 (¿nombre mal escrito, dataset con "
                 "acceso restringido? -> `hf auth login`). No se evaluó nada. Detalle: logs/eval_preparacion.log")

    tsv = os.path.join("logs", "cola_eval.tsv")
    if not os.path.exists(tsv):
        with open(tsv, "w") as f:
            f.write("inicio\tfin\tcarpeta\tpiezas\testado\tminutos\n")

    parar, actual = {"n": 0}, {"proc": None}

    def ctrl_c(sig, frame):
        """Manejador de Ctrl-C: la primera vez termina la configuración en curso; la segunda la detiene.

        Args:
            sig: Número de señal.
            frame: Marco de pila actual (no se usa).
        """
        parar["n"] += 1
        if parar["n"] == 1:
            print(f"\n[{ahora()}] Ctrl-C: se termina la configuración en curso y se para. Otra vez para detenerla.",
                  flush=True)
        elif actual["proc"] is not None:
            try:
                os.killpg(actual["proc"].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    signal.signal(signal.SIGINT, ctrl_c)

    def evaluar(t):
        """Lanza evaluar.py con las piezas que le faltan a ``t`` y registra el resultado.

        Args:
            t: :class:`Trabajo`.

        Returns:
            True si terminó bien y ya no falta ninguna pieza.
        """
        faltan = set(t.faltan)
        if t.tipo == "gptq":
            cmd = ["--quantized", t.carpeta]
        else:
            cmd = ["--model", t.modelo] + (["--revision", revs[t.modelo]] if revs[t.modelo] else [])
            if t.tipo == "rtn":
                cmd += ["--rtn-bits", str(t.bits)]
        for i, g in enumerate(grupos):
            if f"g{i}" in faltan:
                cmd += ["--evals", g.texto(g.lote(t) if g.bs is not None else None)]
        ppl = [c for c in t.ppl if f"ppl:{c}" in faltan]
        rutas = [c for c in t.rutas if f"rutas:{c}" in faltan]
        if ppl:
            cmd += ["--ppl", ",".join(ppl)]
        if rutas:
            nombre = t.modelo.rstrip("/").split("/")[-1]
            cmd += ["--rutas", ",".join(rutas), "--rutas-batch", str(t.rutas_bs),
                    "--rutas-ref", os.path.join(args.out, f"{nombre}_bf16")]
        cmd += ["--batch-size", str(t.bs), "--out", args.out]
        if args.max_memory:
            cmd += ["--max-memory", args.max_memory]
        if args.include_path:
            cmd += ["--include-path", args.include_path]
        for x in args.texto:
            cmd += ["--texto", x]
        log = os.path.join("logs", f"eval_{os.path.basename(t.carpeta)}"
                                   f"{'_bs%d' % t.bs if t.tipo == 'ruido' else ''}.log")
        t0 = time.time()
        print(f"[{ahora()}] empieza {t.nombre()} | {' '.join(t.faltan)}", flush=True)
        with open(log, "a") as f:
            f.write(f"\n### {ahora()} {' '.join([args.script] + cmd)}\n")
            f.flush()
            actual["proc"] = subprocess.Popen([sys.executable, args.script] + cmd, stdout=f, stderr=subprocess.STDOUT,
                                              env={**os.environ, "PYTHONUNBUFFERED": "1"}, start_new_session=True)
            rc = actual["proc"].wait()
            actual["proc"] = None
        mins = (time.time() - t0) / 60
        piezas = " ".join(t.faltan)
        actualizar(t)
        ok = rc == 0 and not t.faltan
        with open(tsv, "a") as f:
            f.write(f"{time.strftime('%F %T', time.localtime(t0))}\t{time.strftime('%F %T')}\t"
                    f"{t.nombre()}\t{piezas}\t{'ok' if ok else f'fallo(rc={rc})'}\t{mins:.1f}\n")
        print(f"[{ahora()}]   {'ok' if ok else f'FALLO (rc={rc}), ver {log}'} en {mins:.0f} min", flush=True)
        return ok

    def borrar_base_si_termino(m):
        """Borra de la caché de HF el modelo base ``m`` si ya terminaron todas sus configuraciones.

        Args:
            m: Id de HF del modelo.
        """
        if not args.borrar_base or os.path.isdir(m):
            return
        if any(t.modelo == m and t.estado != "hecho" for t in trabajos):
            return
        from huggingface_hub.constants import HF_HUB_CACHE
        d = os.path.join(HF_HUB_CACHE, "models--" + m.replace("/", "--"))
        if os.path.isdir(d):
            shutil.rmtree(d)
            print(f"[{ahora()}] {m} terminado: base borrada de la caché ({d})", flush=True)

    def activos():   # modelos empezados y no terminados (tienen su base en disco)
        """Modelos empezados y no terminados (los que tienen su base en disco).

        Returns:
            Conjunto de ids de HF.
        """
        emp = {x.modelo for x in trabajos
               if x.estado == "hecho" or len(x.faltan) < len(archivos_esperados(x, grupos, G))}
        return {m for m in emp if any(x.modelo == m and x.estado == "pendiente" for x in trabajos)}

    def puede(x):
        """Indica si la configuración ``x`` se puede lanzar ahora (lista, cupo de modelos y disco).

        Args:
            x: :class:`Trabajo`.

        Returns:
            True si se puede lanzar.
        """
        if x.estado != "pendiente" or not listo(x):
            return False
        act = activos()
        if x.modelo not in act and len(act) >= args.max_activos:
            return False
        if not base_en_cache(x.modelo):
            libre = shutil.disk_usage(args.out if os.path.exists(args.out) else ".").free / 1e9
            if libre < BASE_GB.get(x.modelo.rstrip("/").split("/")[-1], 30) + args.margen_disco:
                return False
        return True

    esperando_desde, ultimo_aviso = None, 0.0
    while not parar["n"]:
        t = next((x for x in trabajos if puede(x)), None)
        if t is not None:
            esperando_desde = None
            if not evaluar(t):
                t.estado = "fallo"
            if t.estado == "fallo" and t.tipo == "bf16":
                resto = [x for x in trabajos if x.modelo == t.modelo and x.estado == "pendiente"]
                for x in resto:
                    x.estado = "omitido"
                print(f"[{ahora()}]   falló la referencia bf16: se omiten {len(resto)} configuraciones de {t.modelo}",
                      flush=True)
            if t.estado == "hecho" and t.tipo == "gptq" and args.borrar:
                q = os.path.join(t.carpeta, "quant.safetensors")
                if os.path.exists(q):
                    gb = os.path.getsize(q) / 1e9
                    os.remove(q)
                    print(f"[{ahora()}]   borrado {q} ({gb:.1f} GB)", flush=True)
            if t.estado == "hecho":
                borrar_base_si_termino(t.modelo)
            continue

        faltan = [x for x in trabajos if x.estado == "pendiente"]
        if not faltan:
            break
        if esperando_desde is None:
            esperando_desde = time.time()
        if time.time() - ultimo_aviso > 600:
            ultimo_aviso = time.time()
            libre = shutil.disk_usage(args.out if os.path.exists(args.out) else ".").free / 1e9
            print(f"[{ahora()}] esperando: {len(faltan)} configuraciones pendientes (GPTQ por subir o falta disco "
                  f"para la base del siguiente modelo), p. ej. {faltan[0].nombre()} | disco libre {libre:.0f} GB",
                  flush=True)
        if time.time() - esperando_desde > args.esperar_max * 3600:
            print(f"[{ahora()}] {args.esperar_max:g} h esperando subidas; se detiene. Faltan: "
                  + ", ".join(os.path.basename(x.carpeta) for x in faltan), flush=True)
            break
        time.sleep(args.espera)

    n = {e: sum(t.estado == e for t in trabajos) for e in ("hecho", "fallo", "omitido", "pendiente")}
    print(f"[{ahora()}] cola de evaluación terminada: {n['hecho']} hechas, {n['fallo']} fallidas, "
          f"{n['omitido']} omitidas, {n['pendiente']} pendientes | disco libre "
          f"{shutil.disk_usage(args.out if os.path.exists(args.out) else '.').free / 1e9:.0f} GB", flush=True)


if __name__ == "__main__":
    main()
