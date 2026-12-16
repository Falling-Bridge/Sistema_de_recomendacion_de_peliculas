"""Utilidades compartidas por los scripts del avance.

Mantiene un único criterio de limpieza de etiquetas y una única forma de
escribir las tablas/figuras que después se insertan en el informe.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUTA_DATOS = Path("ml-32m")
# El zip de MovieLens se extrae con un subdirectorio ml-32m/, pero el ETL en
# El ETL lee los CSV desde la raíz de esa carpeta. Se aceptan ambos layouts.
if not (RUTA_DATOS / "movies.csv").exists() and (RUTA_DATOS / "ml-32m" / "movies.csv").exists():
    RUTA_DATOS = RUTA_DATOS / "ml-32m"

RUTA_RESULTADOS = Path("resultados_avance")
NUM_BITS = 2**16  # d, dimensión del espacio de Hamming del proyecto


def normalizar_tag(tag: str) -> str:
    """Recorta, colapsa espacios internos y pasa a minúsculas.

    Es la misma normalización que aplica el ETL en C++ antes de hashear;
    así el análisis descriptivo y los artefactos usan exactamente el mismo
    criterio de limpieza.
    """
    return " ".join(str(tag).split()).lower()


def preparar_salida() -> Path:
    RUTA_RESULTADOS.mkdir(exist_ok=True)
    return RUTA_RESULTADOS


def _a_tex(valor) -> str:
    texto = str(valor)
    return (
        texto.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )


def guardar_tabla(filas, nombre: str, columnas: list[str], caption: str, label: str) -> None:
    """Escribe la tabla en CSV, Markdown y LaTeX (booktabs)."""
    out = preparar_salida()

    with (out / f"{nombre}.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(columnas) + "\n")
        for fila in filas:
            f.write(",".join(f'"{str(v)}"' for v in fila) + "\n")

    with (out / f"{nombre}.md").open("w", encoding="utf-8") as f:
        f.write(f"**{caption}**\n\n")
        f.write("| " + " | ".join(columnas) + " |\n")
        f.write("| " + " | ".join("---" for _ in columnas) + " |\n")
        for fila in filas:
            f.write("| " + " | ".join(str(v) for v in fila) + " |\n")

    with (out / f"{nombre}.tex").open("w", encoding="utf-8") as f:
        f.write("% Generado automáticamente por los scripts del avance.\n")
        f.write("\\begin{table}[H]\n\\centering\n")
        f.write(f"\\caption{{{_a_tex(caption)}}}\n\\label{{{label}}}\n")
        f.write("\\resizebox{\\linewidth}{!}{%\n")
        f.write("\\begin{tabular}{" + "l" + "r" * (len(columnas) - 1) + "}\n")
        f.write("\\toprule\n")
        f.write(" & ".join(_a_tex(c) for c in columnas) + "\\\\\n")
        f.write("\\midrule\n")
        for fila in filas:
            f.write(" & ".join(_a_tex(v) for v in fila) + "\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def guardar_figura(fig, nombre: str) -> None:
    out = preparar_salida()
    fig.tight_layout()
    fig.savefig(out / f"{nombre}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
