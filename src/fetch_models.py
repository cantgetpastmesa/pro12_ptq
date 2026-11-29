#!/usr/bin/env python3
"""
fetch_models.py - download HF models without filling a shared disk.

For each repo: lists its files, keeps only one weight format (safetensors if
present, otherwise .bin) plus config/tokenizer files, works out how much is
still missing from the local cache, and refuses to download if that would
leave less than --margin-gb free on the disk.

  python fetch_models.py --dry-run allenai/OLMoE-1B-7B-0125 allenai/OLMo-2-1124-7B
  python fetch_models.py allenai/OLMoE-1B-7B-0125
"""
import argparse
import fnmatch
import os
import shutil
import sys

from huggingface_hub import HfApi, snapshot_download, try_to_load_from_cache
from huggingface_hub.constants import HF_HUB_CACHE

META = ["*.json", "*.txt", "*.model", "*.tiktoken"]


def plan(repo: str):
    """Archivos a descargar de un repositorio y cuánto falta en la caché.

    Args:
        repo: Id del modelo en Hugging Face.

    Returns:
        Tupla ``(patrones, bytes totales, bytes que faltan)``.
    """
    info = HfApi().model_info(repo, files_metadata=True)
    files = {s.rfilename: (s.size or 0) for s in info.siblings}
    weights = ["*.safetensors"] if any(f.endswith(".safetensors") for f in files) else ["*.bin"]
    patterns = weights + META
    wanted = {f: sz for f, sz in files.items() if any(fnmatch.fnmatch(f, p) for p in patterns)}
    missing = sum(sz for f, sz in wanted.items()
                  if not isinstance(try_to_load_from_cache(repo, f), str))
    return patterns, sum(wanted.values()), missing


def main():
    """Punto de entrada: descarga cada repositorio si cabe con el margen de disco."""
    ap = argparse.ArgumentParser()
    ap.add_argument("repos", nargs="+")
    ap.add_argument("--margin-gb", type=float, default=15.0,
                    help="free space that must remain on the disk afterwards")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for repo in args.repos:
        patterns, total, missing = plan(repo)
        os.makedirs(HF_HUB_CACHE, exist_ok=True)
        free = shutil.disk_usage(HF_HUB_CACHE).free
        print(f"{repo}: {total/1e9:.1f} GB total, {missing/1e9:.1f} GB to download | "
              f"disk free {free/1e9:.1f} GB | patterns {patterns}")
        if args.dry_run:
            continue
        if free - missing < args.margin_gb * 1e9:
            print(f"  SKIPPED: would leave {(free-missing)/1e9:.1f} GB < {args.margin_gb} GB margin")
            continue
        path = snapshot_download(repo, allow_patterns=patterns)
        print(f"  done -> {path}")


if __name__ == "__main__":
    sys.exit(main())
