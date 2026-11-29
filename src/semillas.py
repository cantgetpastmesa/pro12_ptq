"""
semillas.py - fija todas las semillas aleatorias del proyecto en un solo lugar.

Lo usan evaluar.py y los notebooks. La cuantización no lo necesita: RTN es determinista y
GPTQ solo usa el azar para escoger las secuencias de calibración, con su propia semilla
(`random.Random(seed)` en inc_rtn_gptq.calib_batches), que queda en meta.json.
"""
import os
import random

import numpy as np

SEMILLA_POR_DEFECTO = 0


def fijar_semillas(semilla: int = SEMILLA_POR_DEFECTO, determinista: bool = False) -> int:
    """Fija las semillas de ``random``, ``numpy`` y ``torch`` (CPU y todas las GPUs).

    Args:
        semilla: Valor de la semilla.
        determinista: Si es True, además pide a PyTorch algoritmos deterministas
            (``torch.use_deterministic_algorithms(True, warn_only=True)``) y desactiva el
            autotuning de cuDNN. Es más lento; en este proyecto no hace falta porque la
            inferencia con un tamaño de lote fijo ya es reproducible en un mismo tipo de GPU.

    Returns:
        La semilla usada, para registrarla junto a los resultados.
    """
    os.environ["PYTHONHASHSEED"] = str(semilla)
    random.seed(semilla)
    np.random.seed(semilla)
    try:
        import torch
    except ImportError:          # los notebooks de análisis no necesitan torch
        return semilla
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)
    if determinista:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return semilla
