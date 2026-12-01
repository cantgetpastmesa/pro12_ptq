"""Comprueba que cada archivo preparado por preparar_hf.py está en Hugging Face, íntegro.

Compara tamaño y SHA-256 de cada archivo local con los que reporta el Hub (para los archivos
grandes, el SHA-256 de LFS). Solo si todo coincide es seguro borrar la copia local.

Uso (en el Mac, desde la raíz del repositorio):
    python scripts/verificar_hf.py --usuario <usuario-hf>      # [--destino ~/ptq_backup/hf]
Sale con código 1 si falta algo o no coincide.
"""
import argparse
import hashlib
import os
import sys

from huggingface_hub import HfApi


def sha256(path, bloque=1 << 24):
    """SHA-256 de un archivo, leyéndolo por bloques."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bloque)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    """Punto de entrada."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--destino", default=os.path.expanduser("~/ptq_backup/hf"))
    ap.add_argument("--usuario", required=True)
    args = ap.parse_args()
    api = HfApi()
    problemas, ok, total_gb = [], 0, 0.0
    for modelo in sorted(os.listdir(args.destino)):
        carpeta = os.path.join(args.destino, modelo)
        if not os.path.isdir(carpeta):
            continue
        repo = f"{args.usuario}/pro12-ptq-{modelo}-gptq"
        try:
            remoto = {f.path: f for f in api.list_repo_tree(repo, recursive=True, expand=True)
                      if hasattr(f, "size")}
        except Exception as e:      # repositorio inexistente, sin acceso, etc.
            problemas.append(f"{repo}: no se pudo listar ({e.__class__.__name__}: {e})")
            continue
        for raiz, dirs, archivos in os.walk(carpeta):
            dirs[:] = [d for d in dirs if not d.startswith(".")]      # .cache de upload-large-folder
            for a in sorted(archivos):
                if a.startswith("."):
                    continue
                local = os.path.join(raiz, a)
                rel = os.path.relpath(local, carpeta)
                r = remoto.get(rel)
                if r is None:
                    problemas.append(f"{repo}: falta {rel}")
                    continue
                size = os.path.getsize(local)
                if r.size != size:
                    problemas.append(f"{repo}: {rel} tamaño {r.size} en HF, {size} local")
                    continue
                lfs = getattr(r, "lfs", None)
                if lfs is not None:              # archivo grande: SHA-256 de LFS
                    print(f"  calculando SHA-256 de {modelo}/{rel} ({size / 1e9:.1f} GB) ...", flush=True)
                    if lfs.sha256 != sha256(local):
                        problemas.append(f"{repo}: {rel} SHA-256 distinto")
                        continue
                    total_gb += size / 1e9
                elif a.endswith(".safetensors"):
                    problemas.append(f"{repo}: {rel} sin SHA-256 en el Hub (solo coincide el tamaño)")
                    continue
                else:                            # archivo pequeño: SHA-1 de git
                    with open(local, "rb") as f:
                        datos = f.read()
                    if hashlib.sha1(b"blob %d\0" % len(datos) + datos).hexdigest() != r.blob_id:
                        problemas.append(f"{repo}: {rel} contenido distinto")
                        continue
                ok += 1
        print(f"{repo}: revisado")
    print(f"\n{ok} archivos verificados ({total_gb:.1f} GB de pesos)")
    if problemas:
        print("PROBLEMAS (no borrar la copia local):")
        for p in problemas:
            print("  -", p)
        sys.exit(1)
    print("TODO COINCIDE: es seguro borrar la copia local de los checkpoints verificados.")


if __name__ == "__main__":
    main()
