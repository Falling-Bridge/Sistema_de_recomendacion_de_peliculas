"""Validación de la sintonización sobre una muestra de usuarios distinta.

Uso (tras sintonizar.py): python3 validar_sintonizacion.py

Compara la configuración original (slice=10, T=2e-4, alpha=1.8, beta=1.5)
contra la sintonizada, usando una muestra de usuarios con semilla diferente
a la empleada en el barrido. Escribe resultados_final/tabla_validacion.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pathlib import Path

import numpy as np

import avance_utils
import evaluacion_final as ev
import sintonizar as sint

avance_utils.RUTA_RESULTADOS = Path("resultados_final")
guardar_tabla = avance_utils.guardar_tabla

SEED_VALIDACION = 202
ORIGINAL = (10, 2e-4, 1.8, 1.5)


def main():
    valores = dict(linea.split("=") for linea in
                   Path("resultados_final/hiperparametros.txt").read_text().splitlines())
    nuevo = (int(valores["slice_start"]), float(valores["temperature"]),
             float(valores["alpha"]), float(valores["beta"]))

    ev.SEED = SEED_VALIDACION
    _, id_a_idx, movie_vectors, popcounts, num_movies = ev.cargar()
    usuarios, popularidad = ev.muestrear_usuarios("ml-32m/ratings.csv", id_a_idx)
    total = sum(popularidad.values())
    pool = int(np.count_nonzero(popcounts))
    items = list(usuarios.items())
    print(f"Validación con {len(items)} usuarios (semilla {SEED_VALIDACION})")
    print(f"Original: {ORIGINAL} | Sintonizada: {nuevo}")

    filas = []
    for nombre, (s, t, a, b) in (("Original", ORIGINAL), ("Sintonizada", nuevo)):
        acum = sint.nuevo_acum(pool)
        rng = np.random.default_rng(SEED_VALIDACION + int(a * 10) + int(b * 10))
        for uid, (ti, tr, _, _, relevantes) in items:
            perfil, vistas = sint.perfil_ab(ti, tr, movie_vectors, num_movies, a, b)
            dist = ev.distancias(movie_vectors, perfil)
            mask = dist.copy()
            mask[vistas | (popcounts == 0)] = ev.NUM_BITS
            sel = np.argsort(mask, kind="stable")[:30]
            candidatos = sel[s:30]
            if len(candidatos) < 20:
                continue
            probs = ev.softmax_con_temperatura(dist[candidatos], t)
            for _ in range(3):
                recs = ev.muestrear(candidatos, probs, rng)
                sint.add(acum, recs, relevantes, popularidad, total, movie_vectors)
        m = sint.resumir(acum)
        filas.append((nombre, f"{m['precision']:.2f}", f"{m['ndcg']:.2f}",
                      f"{m['novedad']:.2f}", f"{m['cobertura']:.2f}"))
        print(f"  {nombre}: P@20={m['precision']:.2f} nDCG={m['ndcg']:.2f} "
              f"nov={m['novedad']:.2f} cov={m['cobertura']:.2f}")

    guardar_tabla(
        filas,
        "tabla_validacion",
        ["Configuración", "P@20 (%)", "nDCG@20 (%)", "Novedad", "Cobertura (%)"],
        "Validación de la sintonización sobre una muestra de usuarios independiente.",
        "tab:validacion",
    )
    print("Tabla guardada en resultados_final/tabla_validacion")


if __name__ == "__main__":
    main()
