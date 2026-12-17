"""Escalabilidad y latencia del motor optimizado.

Uso:
    python3 benchmark_escalabilidad.py

Mide:
  1. latencia al variar el número de películas (subconjuntos del catálogo),
  2. latencia al variar el tamaño del historial del usuario,
  3. escalado con el número de hilos OpenMP.

Escribe tablas y figuras en resultados_final/.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pathlib import Path
import ctypes
import statistics
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import avance_utils
import serve

avance_utils.RUTA_RESULTADOS = Path("resultados_final")
guardar_tabla = avance_utils.guardar_tabla
guardar_figura = avance_utils.guardar_figura

REPS = 15


def llamar(motor, vectores, popcounts, num_movies, history):
    wi = np.ascontiguousarray(history["idx"], dtype=np.uint32)
    wr = np.ascontiguousarray(history["rating"], dtype=np.float32)
    out_i = np.zeros(20, dtype=np.uint32)
    out_d = np.zeros(20, dtype=np.uint32)
    out_p = np.zeros(20, dtype=np.float32)
    motor.recommend_for_user(
        vectores.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        popcounts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        None,
        num_movies,
        wi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        wr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(wi), ctypes.c_float(serve.TEMPERATURE), ctypes.c_float(0.0),
        ctypes.c_uint32(12345),
        out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_i.copy(), out_d.copy(), out_p.copy()


def medir(motor, vectores, popcounts, num_movies, history, reps=REPS):
    for _ in range(3):
        llamar(motor, vectores, popcounts, num_movies, history)
    ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        llamar(motor, vectores, popcounts, num_movies, history)
        ms.append((time.perf_counter() - t0) * 1000.0)
    orden = sorted(ms)
    return statistics.median(ms), orden[min(len(orden) - 1, int(0.95 * len(orden)))]


def main():
    print("Cargando artefactos...")
    idx_to_movie_id, _, user_ratings = serve.load_bincode_metadata("artifacts/metadata.bin")
    num_movies = len(idx_to_movie_id)
    movie_vectors = np.memmap(
        "artifacts/movie_vectors.bin", dtype=np.uint64, mode="r",
        shape=(num_movies, serve.NUM_WORDS),
    )
    popcounts = np.memmap(
        "artifacts/movie_popcounts.bin", dtype=np.uint16, mode="r", shape=(num_movies,)
    )
    longitudes = sorted((len(h), int(uid)) for uid, h in user_ratings.items())
    mediana = longitudes[len(longitudes) // 2][1]
    history = user_ratings[mediana]
    print(f"Películas: {num_movies:,} | usuario mediano: {mediana} ({len(history)} ratings)")

    motor = serve.lib

    # 1. Escalado con el tamaño del catálogo
    print("1. Variando tamaño del catálogo...")
    tamanos = [10000, 25000, 50000, num_movies]
    filas = []
    for n in tamanos:
        med, p95 = medir(motor, movie_vectors[:n], popcounts[:n], n, history)
        filas.append((f"{n:,}", f"{med:.2f}", f"{p95:.2f}", f"{n / (med / 1000) / 1e6:.1f}"))
        print(f"   N={n:,}: mediana {med:.2f} ms | p95 {p95:.2f} ms")
    guardar_tabla(
        filas, "tabla_escalabilidad",
        ["Películas", "Mediana (ms)", "p95 (ms)", "Millones de películas/s"],
        "Latencia del motor al variar el tamaño del catálogo.",
        "tab:escalabilidad",
    )

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    medias = [float(f[1]) for f in filas]
    ax.plot(tamanos, medias, "o-", color="#b22222")
    ax.set_xlabel("Número de películas")
    ax.set_ylabel("Latencia mediana (ms)")
    ax.set_title("Escalado con el tamaño del catálogo")
    ax.grid(alpha=0.3)
    guardar_figura(fig, "latencia_vs_peliculas")

    # 2. Escalado con el tamaño del historial
    print("2. Variando el tamaño del historial...")
    objetivos = [10, 50, 150, 500, 1000]
    seleccion = []
    for objetivo in objetivos:
        uid = min(longitudes, key=lambda x: (abs(x[0] - objetivo), x[1]))[1]
        seleccion.append((objetivo, uid))
    filas_hist = []
    for objetivo, uid in seleccion:
        med, p95 = medir(motor, movie_vectors, popcounts, num_movies, user_ratings[uid])
        filas_hist.append((f"{objetivo}", f"{uid}", f"{len(user_ratings[uid])}",
                           f"{med:.2f}", f"{p95:.2f}"))
        print(f"   ~{objetivo} ratings (uid {uid}, real {len(user_ratings[uid])}): {med:.2f} ms")
    guardar_tabla(
        filas_hist, "tabla_historial",
        ["Ratings objetivo", "userId", "Ratings reales", "Mediana (ms)", "p95 (ms)"],
        "Latencia del motor al variar el tamaño del historial del usuario.",
        "tab:historial",
    )

    # 3. Escalado con hilos OpenMP
    print("3. Variando el número de hilos OpenMP...")
    try:
        omp = ctypes.CDLL("libgomp.so.1")
        omp.omp_set_num_threads.argtypes = [ctypes.c_int]
        omp.omp_set_num_threads.restype = None
    except OSError:
        omp = None
    filas_hilos = []
    if omp:
        bases = {}
        for h in [1, 2, 4]:
            omp.omp_set_num_threads(h)
            med, p95 = medir(motor, movie_vectors, popcounts, num_movies, history)
            bases[h] = med
            filas_hilos.append((f"{h}", f"{med:.2f}", f"{p95:.2f}",
                                f"{bases[1] / med:.2f}x"))
            print(f"   {h} hilo(s): {med:.2f} ms | speedup {bases[1] / med:.2f}x")
        guardar_tabla(
            filas_hilos, "tabla_hilos",
            ["Hilos OpenMP", "Mediana (ms)", "p95 (ms)", "Speedup vs 1 hilo"],
            "Escalado del motor con el número de hilos OpenMP.",
            "tab:hilos",
        )
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        ax.plot([1, 2, 4], [bases[h] for h in (1, 2, 4)], "o-", color="#2e8b57")
        ax.set_xlabel("Hilos OpenMP")
        ax.set_ylabel("Latencia mediana (ms)")
        ax.set_title("Escalado con hilos")
        ax.set_xticks([1, 2, 4])
        ax.grid(alpha=0.3)
        guardar_figura(fig, "latencia_vs_hilos")

    print("Tablas y figuras escritas en resultados_final/")


if __name__ == "__main__":
    main()
