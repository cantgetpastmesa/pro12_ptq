"""
Revisa que todo módulo, clase, función y método de src/ y tests/ tenga docstring, y que los
scripts de cuantización ya usados para producir los checkpoints solo hayan cambiado en sus
docstrings (comparación del AST sin docstrings contra referencia/originales_sin_docstrings/).

Uso: python tests/revisar_docstrings.py         (sin dependencias; termina en TODO OK)
"""
import ast
import glob
import os
import sys

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# Scripts cuyo COMPORTAMIENTO no debe cambiar (produjeron los checkpoints y la grilla RTN)
INTACTOS = ["inc_rtn_gptq.py", "quantize_rtn.py", "cola.py", "fetch_models.py", "comparar.py"]


def sin_docstrings(arbol: ast.AST) -> str:
    """Volcado del AST con todos los docstrings quitados.

    Args:
        arbol: AST de un módulo.

    Returns:
        ``ast.dump`` del árbol sin docstrings, para comparar código.
    """
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            cuerpo = nodo.body
            if cuerpo and isinstance(cuerpo[0], ast.Expr) and isinstance(getattr(cuerpo[0], "value", None),
                                                                          ast.Constant) \
                    and isinstance(cuerpo[0].value.value, str):
                nodo.body = cuerpo[1:] or [ast.Pass()]
    return ast.dump(arbol)


def faltantes(path: str):
    """Nombres (con línea) de las definiciones sin docstring de un archivo.

    Args:
        path: Archivo .py.

    Returns:
        Lista de cadenas ``"archivo:línea nombre"``.
    """
    arbol = ast.parse(open(path, encoding="utf-8").read())
    out = [] if ast.get_docstring(arbol) else [f"{path}:1 (módulo)"]
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and not ast.get_docstring(nodo):
            out.append(f"{os.path.relpath(path, RAIZ)}:{nodo.lineno} {nodo.name}")
    return out


def main():
    """Ejecuta las dos revisiones e imprime el resultado."""
    fallos = []
    for p in sorted(glob.glob(os.path.join(RAIZ, "src", "*.py")) + glob.glob(os.path.join(RAIZ, "tests", "*.py"))):
        fallos += [f"sin docstring: {x}" for x in faltantes(p)]
    for nombre in INTACTOS:
        orig = os.path.join(RAIZ, "referencia", "originales_sin_docstrings", nombre)
        if not os.path.exists(orig):
            fallos.append(f"falta la referencia {orig}")
            continue
        a = sin_docstrings(ast.parse(open(orig, encoding="utf-8").read()))
        b = sin_docstrings(ast.parse(open(os.path.join(RAIZ, "src", nombre), encoding="utf-8").read()))
        print(f"{nombre:18s} código (sin docstrings) idéntico al original: {'sí' if a == b else 'NO'}")
        if a != b:
            fallos.append(f"{nombre}: el código cambió (no solo los docstrings)")
    print("\n" + ("TODO OK" if not fallos else "FALLOS:\n  " + "\n  ".join(fallos)))
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
