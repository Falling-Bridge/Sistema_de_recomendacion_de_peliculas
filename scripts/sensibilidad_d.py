"""Sensibilidad del espacio de hashing al valor de d (justificación de 2^16).

Uso:
    python3 sensibilidad_d.py

Mide, para varios valores de d, ocupación, colisiones, pérdida por película,
densidad del perfil de usuario y memoria. Las mediciones usan los mismos tags
normalizados y la misma función de hash que el ETL y el benchmark.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse

from avance_utils import RUTA_DATOS, guardar_figura, guardar_tabla, normalizar_tag
from benchmark_colisiones import murmur3_32

VALORES_D = [2**18, 2**17, 2**16, 2**15, 2**14, 2**13]
USUARIOS_MUESTRA = 200


def cargar_datos():
    """Índice de películas, tags normalizados, hashes y muestra de historiales."""
    movies = pd.read_csv(
        RUTA_DATOS / "movies.csv", usecols=["movieId"], dtype={"movieId": np.int32}
    )
    id_a_idx = {int(mid): i for i, mid in enumerate(movies["movieId"])}

    tags = pd.read_csv(
        RUTA_DATOS / "tags.csv",
        usecols=["userId", "movieId", "tag"],
        dtype={"userId": np.int32, "movieId": np.int32, "tag": str},
        keep_default_na=False,
    )
    tags["norm"] = tags["tag"].map(normalizar_tag)
    tags = tags[tags["norm"] != ""].copy()
    unicas = np.unique(tags["norm"].to_numpy())
    hashes = np.array([murmur3_32(t.encode("utf-8")) for t in unicas], dtype=np.uint32)

    bloques = []
    for bloque in pd.read_csv(
        RUTA_DATOS / "ratings.csv",
        usecols=["userId", "movieId"],
        dtype={"userId": np.int32, "movieId": np.int32},
        chunksize=4_000_000,
    ):
        bloques.append(bloque.to_numpy(dtype=np.int64))
    ratings = np.concatenate(bloques)
    uids = np.unique(ratings[:, 0])[:USUARIOS_MUESTRA]
    muestra = ratings[np.isin(ratings[:, 0], uids)]

    return id_a_idx, tags, unicas, hashes, muestra, uids


def medir_d(d, id_a_idx, tags, unicas, hashes, muestra, uids):
    """Métricas de colisión, pérdida y densidad para un tamaño d dado."""
    bits = (hashes % d).astype(np.int64)
    conteos = np.bincount(bits, minlength=d)
    ocupacion = 100 * np.count_nonzero(conteos) / d
    en_colision = 100 * conteos[conteos >= 2].sum() / len(unicas)
    pares = int(np.sum(conteos * (conteos - 1) // 2))

    bit_por_tag = dict(zip(unicas.tolist(), bits.tolist()))
    cols = tags["norm"].map(bit_por_tag).to_numpy(dtype=np.int64)
    filas = tags["movieId"].map(id_a_idx).to_numpy(dtype=np.int64)
    num_movies = len(id_a_idx)

    matriz = sparse.coo_matrix(
        (np.ones(len(tags), dtype=np.uint8), (filas, cols)), shape=(num_movies, d)
    ).tocsr()
    matriz.sum_duplicates()
    bits_pelicula = np.diff(matriz.indptr)

    distintas = tags.groupby("movieId")["norm"].nunique()
    totales = np.zeros(num_movies, dtype=np.int64)
    totales[[id_a_idx[int(m)] for m in distintas.index]] = distintas.to_numpy()
    mascara = totales > 0
    perdida = (totales[mascara] - bits_pelicula[mascara]) / totales[mascara]

    densidades = []
    for uid in uids:
        vistas = muestra[muestra[:, 0] == uid, 1]
        idxs = np.array([id_a_idx[int(m)] for m in vistas if int(m) in id_a_idx], dtype=np.int64)
        if len(idxs):
            densidades.append(np.count_nonzero(matriz[idxs].getnnz(axis=0)) / d)

    return {
        "d": d,
        "kib": d / 8 / 1024,
        "mib": num_movies * d / 8 / 1024**2,
        "ocupacion": ocupacion,
        "teorica": 100 * -math.expm1(len(unicas) * math.log1p(-1 / d)),
        "colision": en_colision,
        "pares": pares,
        "perdida": 100 * perdida.mean(),
        "perfil": 100 * np.mean(densidades),
    }


def main():
    print("1. Cargando datos y calculando hashes...")
    id_a_idx, tags, unicas, hashes, muestra, uids = cargar_datos()
    print("2. Midiendo sensibilidad de d...")
    resultados = [medir_d(d, id_a_idx, tags, unicas, hashes, muestra, uids) for d in VALORES_D]

    guardar_tabla(
        [
            (
                f"$2^{{{int(math.log2(r['d']))}}}$",
                f"{r['kib']:.0f}",
                f"{r['mib']:.0f}",
                f"{r['ocupacion']:.2f}",
                f"{r['teorica']:.2f}",
                f"{r['colision']:.2f}",
                f"{r['perdida']:.3f}",
                f"{r['perfil']:.2f}",
            )
            for r in resultados
        ],
        "tabla_sensibilidad",
        ["$d$", "KiB/pel.", "Total (MiB)", "Ocup. (%)", "Teo. (%)", "En col. (%)", "Pérdida (%)", "Perfil 1 (%)"],
        "Sensibilidad del espacio de hashing al tamaño $d$ (la fila elegida es $2^{16}$).",
        "tab:sensibilidad",
    )

    ds = np.array([r["d"] for r in resultados])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax1.semilogx(ds, [r["ocupacion"] for r in resultados], "o-", label="Observada")
    ax1.semilogx(ds, [r["teorica"] for r in resultados], "s--", label="Teórica")
    ax1.set_xlabel("Tamaño $d$ (bits)")
    ax1.set_ylabel("Bits ocupados (%)")
    ax1.set_title("Ocupación del espacio")
    ax1.grid(alpha=0.3)
    ax1.legend()
    ax2.semilogx(ds, [r["perfil"] for r in resultados], "o-", color="#b07a2e")
    ax2.axhline(50, color="gray", linestyle=":", label="Azar (50 %)")
    ax2.set_xlabel("Tamaño $d$ (bits)")
    ax2.set_ylabel("Bits en 1 en el perfil (%)")
    ax2.set_title("Densidad del perfil de usuario")
    ax2.grid(alpha=0.3)
    ax2.legend()
    guardar_figura(fig, "sensibilidad_d")

    for r in resultados:
        print(
            f"d=2^{int(math.log2(r['d']))}: {r['mib']:.0f} MiB | ocup. {r['ocupacion']:.2f}% "
            f"| pérdida {r['perdida']:.3f}% | perfil {r['perfil']:.2f}%"
        )


if __name__ == "__main__":
    main()
