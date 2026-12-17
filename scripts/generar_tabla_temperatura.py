"""Genera resultados_final/tabla_temperatura a partir de tabla_calidad.

Uso (tras evaluacion_final.py): python3 generar_tabla_temperatura.py
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pathlib import Path
import csv

import avance_utils

avance_utils.RUTA_RESULTADOS = Path("resultados_final")
ruta = Path("resultados_final/tabla_calidad.csv")

with ruta.open(encoding="utf-8") as f:
    filas = list(csv.reader(f))

base = [
    fila for fila in filas[1:]
    if fila and (fila[0].startswith("T=") or fila[0].startswith("Sistema"))
]
seleccionadas = [
    (fila[0], temp, fila[1], fila[5])
    for fila, temp in zip(base, ["5e-4", "5e-5", "1e-3"])
]

avance_utils.guardar_tabla(
    seleccionadas,
    "tabla_temperatura",
    ["Configuración", "T", "P@20 (%)", "Diversidad (%)"],
    "Sensibilidad de la precisión y la diversidad a la temperatura del softmax.",
    "tab:temperatura",
)
print(f"tabla_temperatura generada con {len(seleccionadas)} filas")
