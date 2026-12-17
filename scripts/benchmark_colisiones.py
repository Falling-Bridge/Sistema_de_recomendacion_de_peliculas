"""Avance 3: evaluación preliminar de colisiones y benchmarking de RAM.

Uso:
    python3 benchmark_colisiones.py

Replica exactamente la función de hash del ETL (MurmurHash3 x86_32,
semilla 0, módulo 2^16) para medir colisiones sobre las etiquetas reales de
MovieLens 32M, y compara el costo de memoria del vocabulario explícito contra
el de los vectores binarios de 2^18 bits.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import math
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse

from avance_utils import RUTA_DATOS, NUM_BITS, guardar_figura, guardar_tabla, normalizar_tag

M_32 = 0xFFFFFFFF
C1 = 0xCC9E2D51
C2 = 0x1B873593


def _rotl32(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & M_32


def murmur3_32(datos: bytes, semilla: int = 0) -> int:
    """MurmurHash3 x86_32, idéntico al usado por el ETL en engine_cpp/etl.cpp."""
    h = semilla & M_32
    bloques = len(datos) & ~0x3

    for i in range(0, bloques, 4):
        k = (
            datos[i]
            | (datos[i + 1] << 8)
            | (datos[i + 2] << 16)
            | (datos[i + 3] << 24)
        )
        k = (k * C1) & M_32
        k = _rotl32(k, 15)
        k = (k * C2) & M_32
        h ^= k
        h = _rotl32(h, 13)
        h = (h * 5 + 0xE6546B64) & M_32

    k = 0
    cola = datos[bloques:]
    if len(cola) == 3:
        k ^= cola[2] << 16
    if len(cola) >= 2:
        k ^= cola[1] << 8
    if cola:
        k ^= cola[0]
        k = (k * C1) & M_32
        k = _rotl32(k, 15)
        k = (k * C2) & M_32
        h ^= k

    h ^= len(datos)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M_32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M_32
    h ^= h >> 16
    return h


# Vectores de prueba públicos de MurmurHash3 x86_32 con semilla 0.
assert murmur3_32(b"") == 0
assert murmur3_32(b"foo") == 0xF6A5C420
assert murmur3_32(b"hello") == 0x248BFA47


def ocupacion_teorica(k: int) -> float:
    """Fracción esperada de bits encendidos al insertar k hashtags en d bits."""
    return -math.expm1(k * math.log1p(-1.0 / NUM_BITS))


def medir_colisiones(bits: np.ndarray):
    """Colisiones globales a partir de los cubos (bits) ocupados."""
    conteos = np.bincount(bits, minlength=NUM_BITS)
    k = len(bits)
    ocupados = int(np.count_nonzero(conteos))
    pares = int(np.sum(conteos * (conteos - 1) // 2))
    return {
        "k": k,
        "ocupados": ocupados,
        "frac_obs": ocupados / NUM_BITS,
        "frac_teo": ocupacion_teorica(k),
        "pares": pares,
        "pares_teo": k * (k - 1) / (2 * NUM_BITS),
        "compartidos": int(np.sum(conteos[conteos >= 2])),
        "cubos_compartidos": int(np.count_nonzero(conteos >= 2)),
        "carga_max": int(conteos.max()),
    }


def medir_perdida_peliculas(tags, id_a_idx, bit_por_tag, num_movies):
    """Pérdida de tags por colisión dentro de cada vector de película."""
    filas = tags["movieId"].map(id_a_idx).to_numpy(dtype=np.int64)
    cols = tags["norm"].map(bit_por_tag).to_numpy(dtype=np.int64)
    matriz = sparse.coo_matrix(
        (np.ones(len(tags), dtype=np.uint8), (filas, cols)),
        shape=(num_movies, NUM_BITS),
    ).tocsr()
    matriz.sum_duplicates()
    bits_por_pelicula = np.diff(matriz.indptr)

    distintas = tags.groupby("movieId")["norm"].nunique()
    distintas_por_pelicula = np.zeros(num_movies, dtype=np.int64)
    idx = np.array([id_a_idx[int(mid)] for mid in distintas.index], dtype=np.int64)
    distintas_por_pelicula[idx] = distintas.to_numpy()

    mascara = distintas_por_pelicula > 0
    perdida = (
        distintas_por_pelicula[mascara] - bits_por_pelicula[mascara]
    ) / distintas_por_pelicula[mascara]

    return {
        "peliculas": int(mascara.sum()),
        "distintas_med": float(distintas_por_pelicula[mascara].mean()),
        "bits_med": float(bits_por_pelicula[mascara].mean()),
        "perdida_med": float(perdida.mean()),
        "perdida_mediana": float(np.median(perdida)),
        "perdida_p95": float(np.percentile(perdida, 95)),
        "sin_perdida": float(np.mean(perdida == 0.0)),
    }


def medir_memoria(tags, id_a_idx, unicas, num_movies):
    """Memoria de representaciones explícitas frente a hashing binario."""
    vocab = {tag: i for i, tag in enumerate(unicas)}
    bytes_vocab = sys.getsizeof(vocab) + sum(
        sys.getsizeof(tag) + sys.getsizeof(i) for tag, i in vocab.items()
    )

    filas = tags["movieId"].map(id_a_idx).to_numpy(dtype=np.int64)
    cols = tags["norm"].map(vocab).to_numpy(dtype=np.int64)
    csr = sparse.coo_matrix(
        (np.ones(len(tags), dtype=np.uint8), (filas, cols)),
        shape=(num_movies, len(unicas)),
    ).tocsr()
    csr.sum_duplicates()
    bytes_csr = csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes

    bytes_hash = num_movies * NUM_BITS // 8
    return {
        "vocab": bytes_vocab,
        "csr": bytes_csr,
        "hash": bytes_hash,
        "nnz": int(csr.nnz),
        "por_tag": bytes_vocab / len(unicas),
        "por_nnz": bytes_csr / csr.nnz,
    }


def main():
    print("1. Cargando películas y etiquetas...")
    movies = pd.read_csv(
        RUTA_DATOS / "movies.csv", usecols=["movieId"], dtype={"movieId": np.int32}
    )
    id_a_idx = {int(mid): i for i, mid in enumerate(movies["movieId"])}
    num_movies = len(movies)

    tags = pd.read_csv(
        RUTA_DATOS / "tags.csv",
        usecols=["userId", "movieId", "tag"],
        dtype={"userId": np.int32, "movieId": np.int32, "tag": str},
        keep_default_na=False,
    )
    tags["norm"] = tags["tag"].map(normalizar_tag)
    tags = tags[tags["norm"] != ""].copy()

    print("2. Hasheando etiquetas distintas con MurmurHash3 (semilla 0, d=2^16)...")
    unicas = np.unique(tags["norm"].to_numpy())
    hashes = np.array([murmur3_32(t.encode("utf-8")) for t in unicas], dtype=np.uint32)
    bits = (hashes % NUM_BITS).astype(np.int64)
    bit_por_tag = dict(zip(unicas.tolist(), bits.tolist()))

    col = medir_colisiones(bits)
    print("3. Midiendo pérdida de etiquetas por película y memoria...")
    perdida = medir_perdida_peliculas(tags, id_a_idx, bit_por_tag, num_movies)
    mem = medir_memoria(tags, id_a_idx, unicas, num_movies)

    print("4. Escribiendo tablas y figuras en resultados_avance/...")
    guardar_tabla(
        [
            ("Etiquetas distintas (k)", f"{col['k']:,}"),
            ("Dimensión del espacio (d)", f"{NUM_BITS:,}"),
            ("Bits ocupados", f"{col['ocupados']:,}"),
            ("Ocupación observada (%)", f"{100 * col['frac_obs']:.4f}"),
            ("Ocupación teórica (%)", f"{100 * col['frac_teo']:.4f}"),
            ("Pares de etiquetas colisionadas", f"{col['pares']:,}"),
            ("Pares colisionados teóricos", f"{col['pares_teo']:,.0f}"),
            ("Etiquetas en cubos compartidos", f"{col['compartidos']:,}"),
            ("Etiquetas en cubos compartidos (%)", f"{100 * col['compartidos'] / col['k']:.2f}"),
            ("Cubos con más de una etiqueta", f"{col['cubos_compartidos']:,}"),
            ("Carga máxima de un cubo", f"{col['carga_max']:,}"),
        ],
        "tabla_colisiones",
        ["Métrica", "Valor"],
        "Colisiones del hash sobre el vocabulario completo de etiquetas.",
        "tab:colisiones",
    )

    guardar_tabla(
        [
            ("Películas con etiquetas", f"{perdida['peliculas']:,}"),
            ("Etiquetas distintas por película (promedio)", f"{perdida['distintas_med']:.2f}"),
            ("Bits encendidos por película (promedio)", f"{perdida['bits_med']:.2f}"),
            ("Pérdida media por colisión (%)", f"{100 * perdida['perdida_med']:.3f}"),
            ("Pérdida mediana (%)", f"{100 * perdida['perdida_mediana']:.3f}"),
            ("Pérdida p95 (%)", f"{100 * perdida['perdida_p95']:.3f}"),
            ("Películas sin pérdida (%)", f"{100 * perdida['sin_perdida']:.2f}"),
        ],
        "tabla_perdida",
        ["Métrica", "Valor"],
        "Efecto de las colisiones sobre los vectores binarios de las películas.",
        "tab:perdida",
    )

    tamaños = sorted({1000, 5000, 10000, col["k"] // 2, col["k"]})
    tamaños = [n for n in tamaños if 0 < n <= col["k"]]
    filas_escala = []
    for n in tamaños:
        parcial = medir_colisiones(bits[:n])
        filas_escala.append(
            (
                f"{n:,}",
                f"{100 * parcial['frac_obs']:.3f}",
                f"{100 * parcial['frac_teo']:.3f}",
                f"{100 * parcial['compartidos'] / n:.2f}",
            )
        )
    guardar_tabla(
        filas_escala,
        "tabla_colisiones_escala",
        ["Etiquetas distintas", "Ocupación observada (%)", "Ocupación teórica (%)", "En colisión (%)"],
        "Ocupación y colisiones al crecer el vocabulario de etiquetas.",
        "tab:colisiones_escala",
    )

    a_mb = 1024.0**2
    guardar_tabla(
        [
            ("Vocabulario explícito (diccionario)", f"{mem['vocab'] / a_mb:.2f}", "O(V · longitud)"),
            ("Matriz dispersa etiqueta–película (CSR)", f"{mem['csr'] / a_mb:.2f}", "O(nnz)"),
            ("Total enfoque explícito", f"{(mem['vocab'] + mem['csr']) / a_mb:.2f}", "O(V + nnz)"),
            ("Hashing binario $2^{16}$ (bits empaquetados)", f"{mem['hash'] / a_mb:.2f}", "O(M · d/8), independiente de V"),
        ],
        "tabla_memoria",
        ["Representación", "Memoria (MiB)", "Escalabilidad"],
        "Memoria de las representaciones sobre MovieLens 32M.",
        "tab:memoria",
    )

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ns = np.array([f[0] for f in filas_escala])
    ax.plot(ns, [float(f[1]) for f in filas_escala], "o-", label="Observada")
    ax.plot(ns, [float(f[2]) for f in filas_escala], "s--", label="Teórica")
    ax.set_xlabel("Etiquetas distintas (k)")
    ax.set_ylabel("Bits ocupados (%)")
    ax.set_title(r"Ocupación del espacio de $2^{16}$ bits")
    ax.grid(alpha=0.3)
    ax.legend()
    guardar_figura(fig, "colisiones_vs_tags")

    multiplicadores = np.array([1, 2, 5, 10])
    vocabularios = col["k"] * multiplicadores
    nnz = mem["nnz"] * multiplicadores
    explicito = (vocabularios * mem["por_tag"] + nnz * mem["por_nnz"]) / a_mb
    hashing = np.full_like(explicito, mem["hash"] / a_mb)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(vocabularios, explicito, "o-", label="Vocabulario explícito + CSR")
    ax.plot(vocabularios, hashing, "s--", label="Hashing binario 2^18")
    ax.set_xlabel("Tamaño del vocabulario (proyección lineal)")
    ax.set_ylabel("Memoria (MiB)")
    ax.set_title("Memoria frente a crecimiento del vocabulario")
    ax.grid(alpha=0.3)
    ax.legend()
    guardar_figura(fig, "memoria_vs_vocabulario")

    print(
        f"Listo: ocupación observada {100 * col['frac_obs']:.2f}% vs teórica "
        f"{100 * col['frac_teo']:.2f}%; hashing {mem['hash'] / a_mb:.0f} MiB "
        f"frente a {(mem['vocab'] + mem['csr']) / a_mb:.0f} MiB explícito."
    )


if __name__ == "__main__":
    main()
