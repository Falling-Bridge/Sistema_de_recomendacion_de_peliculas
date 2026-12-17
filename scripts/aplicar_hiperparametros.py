"""Aplica los hiperparámetros elegidos por sintonizar.py al sistema.

Uso (tras sintonizar.py): python3 aplicar_hiperparametros.py

Actualiza el motor C++ (optimizado y de referencia), la temperatura de
serve.py y los parámetros de evaluacion_final.py para que todo el pipeline
quede consistente con la configuración sintonizada.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pathlib import Path
import re

ruta = Path("resultados_final/hiperparametros.txt")
valores = dict(linea.split("=") for linea in ruta.read_text(encoding="utf-8").splitlines())
s = int(valores["slice_start"])
t = valores["temperature"]
a = float(valores["alpha"])
b = float(valores["beta"])
print(f"Aplicando: slice={s}, T={t}, alpha={a}, beta={b}")

for nombre in ("engine_cpp/hamming_engine.cpp", "engine_cpp/hamming_engine_naive.cpp"):
    p = Path(nombre)
    txt = p.read_text(encoding="utf-8")
    txt, n1 = re.subn(r"constexpr size_t SLICE_START = \d+;",
                      f"constexpr size_t SLICE_START = {s};", txt)
    txt, n2 = re.subn(r"std::pow\(r - 3\.0f, [\d.]+f\)",
                      f"std::pow(r - 3.0f, {a}f)", txt)
    txt, n3 = re.subn(r"std::pow\(3\.0f - r, [\d.]+f\)",
                      f"std::pow(3.0f - r, {b}f)", txt)
    p.write_text(txt, encoding="utf-8")
    print(f"  {nombre}: slice={n1}, alpha={n2}, beta={n3}")

p = Path("serve.py")
txt = p.read_text(encoding="utf-8")
txt, n = re.subn(r"TEMPERATURE = [\deE.+-]+", f"TEMPERATURE = {t}", txt)
p.write_text(txt, encoding="utf-8")
print(f"  serve.py: T={n}")

p = Path("evaluacion_final.py")
txt = p.read_text(encoding="utf-8")
txt, n1 = re.subn(r"TEMPERATURE = [\deE.+-]+", f"TEMPERATURE = {t}", txt)
txt, n2 = re.subn(r"SLICE_START = \d+", f"SLICE_START = {s}", txt)
txt, n3 = re.subn(r"\(r - 3\.0\) \*\* [\d.]+", f"(r - 3.0) ** {a}", txt)
txt, n4 = re.subn(r"\(3\.0 - r\) \*\* [\d.]+", f"(3.0 - r) ** {b}", txt)
txt, n5 = re.subn(r"T=2e-4", f"T={t}", txt)
p.write_text(txt, encoding="utf-8")
print(f"  evaluacion_final.py: T={n1}, slice={n2}, alpha={n3}, beta={n4}, etiqueta={n5}")

p = Path("sintonizar.py")
txt = p.read_text(encoding="utf-8")
txt, n = re.subn(r"ACTUAL = \(\d+, [\deE.+-]+, [\d.]+, [\d.]+\)",
                 f"ACTUAL = ({s}, {t}, {a}, {b})", txt)
p.write_text(txt, encoding="utf-8")
print(f"  sintonizar.py: referencia={n}")
