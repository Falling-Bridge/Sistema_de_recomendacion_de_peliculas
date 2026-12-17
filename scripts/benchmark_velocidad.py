"""Microbenchmark de latencia del motor de recomendación.

Uso:
    python3 benchmark_velocidad.py
    python3 benchmark_velocidad.py --baseline /tmp/libhamming_baseline.so --reps 30

Requiere los artefactos generados por el ETL (movie_vectors.bin,
movie_popcounts.bin y metadata.bin) y la librería C++ compilada. Con
--baseline compara dos librerías con la misma FFI, los mismos datos y una
semilla fija, y verifica que devuelvan exactamente el mismo top-20.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import ctypes
import os
import statistics
import time

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--lib", default=None, help="librería a medir (por defecto, la de serve.py)")
parser.add_argument("--baseline", default=None, help="segunda librería para comparar")
parser.add_argument("--reps", type=int, default=25, help="repeticiones cronometradas")
parser.add_argument("--user", type=int, default=None, help="userId a consultar")
parser.add_argument("--seed", type=int, default=12345, help="semilla fija para el muestreo")
parser.add_argument("--guardar", action="store_true", help="guarda tabla_speedup en resultados_final/")
args = parser.parse_args()

# serve.py lee HAMMING_LIB al importarse, así que hay que fijarlo antes.
if args.lib:
    os.environ["HAMMING_LIB"] = args.lib

import serve  # noqa: E402


def cargar_artefactos():
    idx_to_movie_id, _, user_ratings = serve.load_bincode_metadata("artifacts/metadata.bin")
    num_movies = len(idx_to_movie_id)
    movie_vectors = np.memmap(
        "artifacts/movie_vectors.bin", dtype=np.uint64, mode="r",
        shape=(num_movies, serve.NUM_WORDS),
    )
    movie_popcounts = np.memmap(
        "artifacts/movie_popcounts.bin", dtype=np.uint16, mode="r", shape=(num_movies,)
    )
    return movie_vectors, movie_popcounts, num_movies, user_ratings


def elegir_usuario(user_ratings):
    if args.user in user_ratings:
        return args.user
    longitudes = sorted((len(h), int(uid)) for uid, h in user_ratings.items())
    return longitudes[len(longitudes) // 2][1]


def ejecutar(biblioteca, vectores, popcounts, num_movies, history):
    watched_idx = np.ascontiguousarray(history["idx"], dtype=np.uint32)
    watched_rat = np.ascontiguousarray(history["rating"], dtype=np.float32)
    out_idx = np.zeros(20, dtype=np.uint32)
    out_dist = np.zeros(20, dtype=np.uint32)
    out_prob = np.zeros(20, dtype=np.float32)

    biblioteca.recommend_for_user(
        vectores.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        popcounts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        None,
        num_movies,
        watched_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        watched_rat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(watched_idx),
        ctypes.c_float(serve.TEMPERATURE),
        ctypes.c_float(0.0),
        ctypes.c_uint32(args.seed),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_dist.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_prob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_idx.copy(), out_dist.copy(), out_prob.copy()


def medir(biblioteca, vectores, popcounts, num_movies, history):
    for _ in range(3):  # calienta cachés y páginas mapeadas
        ejecutar(biblioteca, vectores, popcounts, num_movies, history)

    sampled = []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        ejecutar(biblioteca, vectores, popcounts, num_movies, history)
        sampled.append((time.perf_counter() - t0) * 1000.0)
    return sampled


def resumen(nombre, muestras):
    ordenadas = sorted(muestras)
    p95 = ordenadas[min(len(ordenadas) - 1, int(0.95 * len(ordenadas)))]
    print(
        f"{nombre:<30} mediana {statistics.median(muestras):8.3f} ms | "
        f"p95 {p95:8.3f} ms | min {ordenadas[0]:8.3f} ms"
    )
    return statistics.median(muestras), p95


def main():
    vectores, popcounts, num_movies, user_ratings = cargar_artefactos()
    uid = elegir_usuario(user_ratings)
    history = user_ratings[uid]
    print(f"Películas: {num_movies:,} | userId: {uid} | calificaciones: {len(history)}")
    print(f"Repeticiones: {args.reps} | semilla: {args.seed}\n")

    actual = serve.lib
    t_actual, p95_actual = resumen(args.lib or "libhamming (optimizada)",
                                   medir(actual, vectores, popcounts, num_movies, history))

    if args.baseline:
        base = serve.configurar_argtypes(ctypes.CDLL(os.path.abspath(args.baseline)))
        t_base, p95_base = resumen(args.baseline,
                                   medir(base, vectores, popcounts, num_movies, history))

        ref = ejecutar(base, vectores, popcounts, num_movies, history)
        nuevo = ejecutar(actual, vectores, popcounts, num_movies, history)
        identicos = all(np.array_equal(a, b) for a, b in zip(ref, nuevo))
        print(f"\nTop-20 idéntico: {'SÍ' if identicos else 'NO'}")
        print(f"Speedup (mediana): {t_base / t_actual:.2f}x")

        if args.guardar:
            from pathlib import Path
            import avance_utils

            avance_utils.RUTA_RESULTADOS = Path("resultados_final")
            avance_utils.guardar_tabla(
                [
                    ("Referencia (naive, 1 hilo)", f"{t_base:.2f}", f"{p95_base:.2f}", "1.00x"),
                    ("Optimizada (top-K + OpenMP)", f"{t_actual:.2f}", f"{p95_actual:.2f}",
                     f"{t_base / t_actual:.2f}x"),
                ],
                "tabla_speedup",
                ["Motor", "Mediana (ms)", "p95 (ms)", "Speedup"],
                "Latencia de la versión optimizada frente a la referencia (mismo top-20). "
                f"Top-20 idéntico: {'sí' if identicos else 'no'}.",
                "tab:speedup",
            )
            print("Tabla guardada en resultados_final/tabla_speedup")


if __name__ == "__main__":
    main()
