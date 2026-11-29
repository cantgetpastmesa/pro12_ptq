#!/usr/bin/env python3
"""
cola.py - cola de cuantizaciones GPTQ en varias GPUs, de la más pesada a la más liviana.

Cada GPU ejecuta un trabajo a la vez (`inc_rtn_gptq.py quantize ...`). Cuando una GPU queda
libre toma el siguiente trabajo de la lista que quepa en RAM y en disco:
  - RAM: GPTQ carga el modelo en fp32 en la CPU (Qwen3-30B ~130 GB). La suma de lo que
    usan los trabajos en curso no pasa del presupuesto (RAM disponible al arrancar - 15 GB),
    así que nunca corren dos 30B a la vez.
  - Disco: el disco es compartido; no se lanza un trabajo si dejaría menos de 20 GB libres.
  - GPU: si alguien más está usando una GPU (> 2 GB ocupados), no se le asigna nada.
Orden: Qwen3-30B, OLMoE, OLMo-2-7B, Qwen3-4B, OLMo-2-1B; dentro de cada modelo
w4 s0, w3, w2, w4 s1, w4 s2, w8 (lo más útil primero).

Reanudable: los trabajos cuyo meta.json ya existe se saltan. Si un trabajo falla, se omiten
los demás del mismo modelo (casi siempre es el mismo error) y la cola sigue con los otros.
"Canario": un modelo no corre en dos GPUs a la vez hasta que una de sus corridas termina bien,
para que un error no tumbe varias GPUs al mismo tiempo.

Uso (dentro de tmux, desde la carpeta de inc_rtn_gptq.py):
  python cola.py --gpus 0,1,2,3 --dry-run     # plan, uso de disco y hora estimada de fin
  python cola.py --gpus 0,1,2,3               # lanzar (Ctrl-b d para salir de tmux)
  python cola.py --gpus 0,1,2,3 --calib c4-en # calibrar con C4 en vez de Pile
Ctrl-C una vez: no lanza más trabajos y espera los que corren. Dos veces: los detiene.
Registro: logs/cola.tsv (un renglón por trabajo) y logs/<tag>.log (salida de cada trabajo).
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field

AQUI = os.path.dirname(os.path.abspath(__file__))

# id: (RAM GB al cuantizar en fp32, parámetros lineales cuantizados [miles de millones],
#      minutos estimados por corrida GPTQ en una A40: solo para el plan; se corrigen con la 1.a corrida)
MODELOS = {
    "Qwen/Qwen3-30B-A3B-Base": (130, 29.90, 150),
    "allenai/OLMoE-1B-7B-0125": (32, 6.71, 30),
    "allenai/OLMo-2-1124-7B": (34, 6.48, 20),
    "Qwen/Qwen3-4B-Base": (20, 3.63, 12),
    "allenai/OLMo-2-0425-1B": (8, 1.07, 5),
}
PRIORIDAD = [(4, 0), (3, 0), (2, 0), (4, 1), (4, 2), (8, 0)]          # (bits, semilla)
MODELOS_HECHOS = set()   # modelos con alguna corrida ya terminada en disco (no necesitan "canario")
BPW = {8: 8 + 24 / 128, 4: 4 + 24 / 64, 3: 3 + 24 / 64, 2: 2 + 24 / 32}  # bits/peso en disco


@dataclass
class Trabajo:
    """Una cuantización GPTQ de la cola.

    Attributes:
        modelo: Id de HF.
        bits: Bits de los pesos.
        seed: Semilla de calibración.
        tag: Nombre de la carpeta de salida.
        ram: GB de RAM de CPU que necesita.
        disco: GB que ocupará en disco.
        minutos: Duración estimada (solo para el plan).
        proc: Proceso en curso (o None).
        gpu: GPU asignada.
        inicio: Hora de inicio (``time.time()``).
        log: Archivo de registro abierto.
        extra: Argumentos adicionales para ``inc_rtn_gptq.py quantize``.
    """
    modelo: str
    bits: int
    seed: int
    tag: str
    ram: float
    disco: float
    minutos: float
    proc: object = None
    gpu: str = ""
    inicio: float = 0.0
    log: object = None
    extra: list = field(default_factory=list)


def ram_disponible_gb():
    """RAM disponible según ``/proc/meminfo``.

    Returns:
        GB disponibles, o None si no se puede leer (p. ej. fuera de Linux).
    """
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def gpus_ocupadas_por_otros(gpus, nuestras):
    """GPUs con > 2 GB en uso que no son nuestras. Si no hay nvidia-smi, ninguna.

    Args:
        gpus: Índices (texto) de las GPUs que maneja la cola.
        nuestras: Índices de las GPUs con trabajos nuestros.

    Returns:
        Conjunto de índices ocupados por otros usuarios.
    """
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}).stdout
    except (OSError, subprocess.TimeoutExpired):
        return set()
    usadas = set()
    for line in out.strip().splitlines():
        i, mem = [x.strip() for x in line.split(",")]
        if i in gpus and i not in nuestras and float(mem) > 2000:
            usadas.add(i)
    return usadas


def elegir(pendientes, corriendo, presupuesto_ram, disco_libre, margen_disco, fallidos, ram_ahora=None,
           probados=None):
    """Primer trabajo pendiente que cabe en RAM y disco y respeta el "canario".

    Args:
        pendientes: Trabajos pendientes, en orden de prioridad.
        corriendo: Trabajos en curso.
        presupuesto_ram: GB de RAM que puede usar la cola en total.
        disco_libre: GB libres en disco.
        margen_disco: GB que deben quedar libres.
        fallidos: Modelos con una corrida fallida (se omiten).
        ram_ahora: RAM disponible en este momento (o None).
        probados: Modelos con alguna corrida terminada bien (o None para no exigirlo).

    Returns:
        El trabajo elegido, o None.
    """
    ram_usada = sum(t.ram for t in corriendo)
    disco_reservado = sum(t.disco for t in corriendo)
    en_curso = {t.modelo for t in corriendo}
    for t in pendientes:
        if t.modelo in fallidos:
            continue
        # "canario": un modelo corre en paralelo solo después de que una corrida suya salió bien
        if probados is not None and t.modelo in en_curso and t.modelo not in probados:
            continue
        if ram_usada + t.ram > presupuesto_ram:
            continue
        if ram_ahora is not None and t.ram + 10 > ram_ahora:
            continue
        if disco_libre - disco_reservado - t.disco < margen_disco:
            continue
        return t
    return None


def ahora():
    """Fecha y hora actuales (``AAAA-MM-DD HH:MM``) para los mensajes."""
    return time.strftime("%Y-%m-%d %H:%M")


def plan(args, pendientes, presupuesto_ram, disco_libre):
    """Simula la cola con los tiempos estimados (sin lanzar nada) e imprime el plan por GPU.

    Args:
        args: Argumentos de la línea de comandos.
        pendientes: Trabajos pendientes.
        presupuesto_ram: GB de RAM disponibles para la cola.
        disco_libre: GB libres en disco.
    """
    reloj, libres, corriendo, fin = 0.0, list(args.gpus), [], {}
    pend, disco, probados = list(pendientes), disco_libre, set(MODELOS_HECHOS)
    filas = []
    while pend or corriendo:
        for g in list(libres):
            t = elegir(pend, corriendo, presupuesto_ram, disco, args.margen_disco, set(), None, probados)
            if t is None:
                break
            pend.remove(t)
            libres.remove(g)
            t.gpu, t.inicio = g, reloj
            corriendo.append(t)
            fin[id(t)] = reloj + t.minutos
        if not corriendo:
            filas.append(("-", "NO CABE (RAM o disco)", ", ".join(x.tag for x in pend[:3])))
            break
        t = min(corriendo, key=lambda x: fin[id(x)])
        reloj = fin[id(t)]
        corriendo.remove(t)
        libres.append(t.gpu)
        disco -= t.disco
        probados.add(t.modelo)
        filas.append((t.gpu, t.tag, f"{t.inicio / 60:5.1f} h -> {reloj / 60:5.1f} h"))
    for g in args.gpus:
        print(f"\nGPU {g}:")
        for gg, tag, rango in filas:
            if gg == g:
                print(f"   {rango}   {tag}")
    for gg, tag, rango in filas:
        if gg == "-":
            print(f"\n{tag}: {rango} ...")
    print(f"\nFin estimado: ~{reloj / 60:.1f} h desde que arranca (tiempos aproximados)."
          f"\nDisco: {sum(t.disco for t in pendientes):.0f} GB a escribir, {disco_libre:.0f} GB libres ahora.")


def main():
    """Punto de entrada de la cola de cuantización (ver la ayuda del módulo)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--calib", default="pile")
    ap.add_argument("--modelos", default="", help="subconjunto, separado por comas (por defecto, los 5)")
    ap.add_argument("--out", default="modelos_cuantizados")
    ap.add_argument("--ram-gb", type=float, default=None, help="presupuesto de RAM (por defecto: disponible - 15)")
    ap.add_argument("--margen-disco", type=float, default=20.0)
    ap.add_argument("--hilos", type=int, default=None, help="hilos de CPU por trabajo (por defecto: núcleos / GPUs)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sin-descarga", action="store_true", help="no descargar antes el set de calibración")
    ap.add_argument("--script", default=os.path.join(AQUI, "inc_rtn_gptq.py"))
    ap.add_argument("--espera", type=float, default=30.0, help="segundos entre revisiones")
    args = ap.parse_args()
    args.gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    sys.path.insert(0, os.path.dirname(os.path.abspath(args.script)))
    import inc_rtn_gptq as G

    modelos = [m for m in MODELOS if not args.modelos or m in args.modelos.split(",")]
    pendientes, hechos = [], 0
    for m in modelos:
        ram, nlin, minutos = MODELOS[m]
        for bits, seed in PRIORIDAD:
            tag = G.run_tag(m, "gptq", bits, seed, args.calib)
            if os.path.exists(os.path.join(args.out, tag, "meta.json")):
                hechos += 1
                MODELOS_HECHOS.add(m)
                continue
            pendientes.append(Trabajo(m, bits, seed, tag, ram, nlin * BPW[bits] / 8, minutos))

    os.makedirs(args.out, exist_ok=True)
    disco_libre = shutil.disk_usage(args.out).free / 1e9
    ram0 = ram_disponible_gb()
    presupuesto = args.ram_gb if args.ram_gb is not None else (ram0 - 15 if ram0 else 200)
    print(f"[{ahora()}] {len(pendientes)} trabajos pendientes ({hechos} ya hechos) | GPUs {','.join(args.gpus)} | "
          f"RAM presupuesto {presupuesto:.0f} GB | disco libre {disco_libre:.0f} GB | calibración {args.calib}")
    if args.dry_run:
        plan(args, pendientes, presupuesto, disco_libre)
        return
    if not pendientes:
        return

    if not args.sin_descarga:   # una sola descarga, antes de que 4 procesos la pidan a la vez
        print(f"[{ahora()}] descargando/verificando el set de calibración '{args.calib}' ...")
        from datasets import load_dataset
        load_dataset(**G.CALIB_SETS[args.calib])

    os.makedirs("logs", exist_ok=True)
    tsv = os.path.join("logs", "cola.tsv")
    if not os.path.exists(tsv):
        with open(tsv, "w") as f:
            f.write("inicio\tfin\tgpu\ttag\testado\tminutos\n")
    hilos = args.hilos or max(1, (os.cpu_count() or 4) // len(args.gpus))
    corriendo, fallidos, resumen = [], set(), {"ok": 0, "fallo": 0, "omitido": 0}
    probados = set(MODELOS_HECHOS)
    parar = {"n": 0}

    def ctrl_c(sig, frame):
        """Manejador de Ctrl-C: la primera vez deja de lanzar trabajos; la segunda los detiene.

        Args:
            sig: Número de señal.
            frame: Marco de pila actual (no se usa).
        """
        parar["n"] += 1
        if parar["n"] == 1:
            print(f"\n[{ahora()}] Ctrl-C: no se lanzan más trabajos; se espera a los {len(corriendo)} en curso. "
                  "Ctrl-C otra vez para detenerlos.", flush=True)
        else:
            for t in corriendo:
                try:
                    os.killpg(t.proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            print(f"\n[{ahora()}] trabajos en curso detenidos.", flush=True)
    signal.signal(signal.SIGINT, ctrl_c)

    while True:
        # 1. recoger los que terminaron
        for t in list(corriendo):
            rc = t.proc.poll()
            if rc is None:
                continue
            corriendo.remove(t)
            t.log.close()
            mins = (time.time() - t.inicio) / 60
            ok = rc == 0 and os.path.exists(os.path.join(args.out, t.tag, "meta.json"))
            estado = "ok" if ok else f"fallo(rc={rc})"
            resumen["ok" if ok else "fallo"] += 1
            if ok:
                probados.add(t.modelo)
            with open(tsv, "a") as f:
                f.write(f"{time.strftime('%F %T', time.localtime(t.inicio))}\t{time.strftime('%F %T')}\t"
                        f"{t.gpu}\t{t.tag}\t{estado}\t{mins:.1f}\n")
            print(f"[{ahora()}] GPU {t.gpu} terminó {t.tag}: {estado} en {mins:.0f} min", flush=True)
            if not ok and t.modelo not in fallidos:
                fallidos.add(t.modelo)
                resto = [x for x in pendientes if x.modelo == t.modelo]
                resumen["omitido"] += len(resto)
                for x in resto:
                    pendientes.remove(x)
                print(f"[{ahora()}]   se omiten {len(resto)} trabajos más de {t.modelo}; ver logs/{t.tag}.log",
                      flush=True)

        # 2. lanzar en las GPUs libres
        if not parar["n"]:
            nuestras = {t.gpu for t in corriendo}
            ajenas = gpus_ocupadas_por_otros(args.gpus, nuestras)
            for g in args.gpus:
                if g in nuestras or g in ajenas:
                    continue
                disco = shutil.disk_usage(args.out).free / 1e9
                t = elegir(pendientes, corriendo, presupuesto, disco, args.margen_disco, fallidos,
                           ram_disponible_gb(), probados)
                if t is None:
                    break
                pendientes.remove(t)
                cmd = [sys.executable, args.script, "quantize", "--model", t.modelo, "--method", "gptq",
                       "--bits", str(t.bits), "--seed", str(t.seed), "--calib", args.calib, "--out", args.out]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": g, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                       "OMP_NUM_THREADS": str(hilos), "PYTHONUNBUFFERED": "1"}
                t.log = open(os.path.join("logs", f"{t.tag}.log"), "w")
                t.proc = subprocess.Popen(cmd, stdout=t.log, stderr=subprocess.STDOUT, env=env,
                                          start_new_session=True)   # Ctrl-C de la terminal no les llega
                t.gpu, t.inicio = g, time.time()
                corriendo.append(t)
                nuestras.add(g)
                print(f"[{ahora()}] GPU {g} empieza {t.tag} (RAM ~{t.ram:.0f} GB, disco ~{t.disco:.0f} GB)", flush=True)

        # 3. ¿terminamos?
        if not corriendo:
            if parar["n"] or not pendientes:
                break
            disco = shutil.disk_usage(args.out).free / 1e9
            if elegir(pendientes, [], presupuesto, disco, args.margen_disco, fallidos, ram_disponible_gb()) is None:
                print(f"[{ahora()}] quedan {len(pendientes)} trabajos que no caben en RAM/disco "
                      f"(p. ej. {pendientes[0].tag}); se detiene la cola.", flush=True)
                resumen["omitido"] += len(pendientes)
                break
        time.sleep(args.espera)

    print(f"[{ahora()}] cola terminada: {resumen['ok']} ok, {resumen['fallo']} fallidos, "
          f"{resumen['omitido']} omitidos | disco libre {shutil.disk_usage(args.out).free / 1e9:.0f} GB", flush=True)


if __name__ == "__main__":
    main()
