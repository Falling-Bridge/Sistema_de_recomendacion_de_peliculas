"""Evaluación final del sistema de recomendación.

Uso:
    python3 evaluacion_final.py

Genera en resultados_final/ las tablas y figuras de:
  - calidad de la recomendación (precision/recall/hit/nDCG@20),
  - diversidad y novedad,
  - ablaciones de la ponderación w(r), del recorte anti-burbuja y de T,
  - comparación con baseline popular y aleatorio.

La evaluación usa una separación temporal por usuario (80% entrenamiento /
20% prueba) sobre una muestra determinista de usuarios. La implementación de
referencia en Python replica el motor C++; antes de medir se valida que todo
resultado del motor C++ pertenezca al segmento de candidatos de la referencia.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pathlib import Path
import math
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import avance_utils
from avance_utils import normalizar_tag  # noqa: F401  (misma limpieza que el ETL)

avance_utils.RUTA_RESULTADOS = Path("resultados_final")
guardar_tabla = avance_utils.guardar_tabla
guardar_figura = avance_utils.guardar_figura

NUM_BITS = 2**16
NUM_WORDS = NUM_BITS // 64
TEMPERATURE = 0.0005
POPULARITY_WEIGHT = 0.02  # lambda de score = Sim_H + lambda*popnorm (validado)
TOP_K = 30
SLICE_START = 0
N_USUARIOS = int(os.environ.get("N_USUARIOS", "120"))
FRACCION_TEST = 0.20
RELEVANCIA_MIN = 4.0
SEED = 42


# ---------------------------------------------------------------------------
# Motor de referencia (espejo del C++)
# ---------------------------------------------------------------------------
def weight(r, modo="no_lineal"):
    if modo == "no_lineal":
        if r > 3.0:
            return np.float32((r - 3.0) ** 1.8)
        if r < 3.0:
            return np.float32(-((3.0 - r) ** 2.5))
        return np.float32(0.0)
    if modo == "lineal":
        return np.float32(r - 3.0)
    return np.float32(1.0)


def construir_perfil(watched_idx, watched_rat, movie_vectors, num_movies, modo="no_lineal"):
    acum = np.zeros(NUM_BITS, dtype=np.float32)
    vistas = np.zeros(num_movies, dtype=bool)
    for mi, r in zip(watched_idx, watched_rat):
        mi = int(mi)
        vistas[mi] = True
        w = weight(float(r), modo)
        if w == 0.0:
            continue
        bits = np.flatnonzero(
            np.unpackbits(movie_vectors[mi].view(np.uint8), bitorder="little")
        )
        acum[bits] += w
    perfil = np.packbits(acum > 0.0, bitorder="little").view(np.uint64)
    return perfil, vistas


def distancias(movie_vectors, perfil, chunk=4096):
    n = movie_vectors.shape[0]
    out = np.empty(n, dtype=np.uint32)
    for ini in range(0, n, chunk):
        fin = min(n, ini + chunk)
        x = np.bitwise_xor(movie_vectors[ini:fin], perfil)
        out[ini:fin] = np.bitwise_count(x.view(np.uint8)).sum(axis=1, dtype=np.uint32)
    return out


def candidatos(dist, vistas, popcounts):
    d = dist.copy()
    d[vistas | (popcounts == 0)] = NUM_BITS
    return np.argsort(d, kind="stable")[:TOP_K]


def softmax_con_temperatura(dists, temperatura):
    sim = 1.0 - dists / NUM_BITS
    logits = sim / temperatura
    logits -= logits.max()
    e = np.exp(logits)
    return e / e.sum()


def softmax_scores(scores, temperatura):
    """Softmax sobre puntuaciones arbitrarias (p. ej. Sim_H + lambda*popnorm)."""
    logits = scores / temperatura
    logits -= logits.max()
    e = np.exp(logits)
    return e / e.sum()


def normalizar_popularidad(popularidad, num_movies):
    """Vector float32 con log1p(pop)/log1p(max) a partir de {índice: conteo}."""
    pop = np.zeros(num_movies, dtype=np.float64)
    for m, c in popularidad.items():
        pop[int(m)] = c
    maximo = float(pop.max()) if pop.size else 0.0
    if maximo <= 0.0:
        return np.zeros(num_movies, dtype=np.float32)
    return np.ascontiguousarray(np.log1p(pop) / np.log1p(maximo), dtype=np.float32)


def candidatos_hibridos(dist, vistas, popcounts, popnorm, lam=POPULARITY_WEIGHT):
    """Top-30 por score = Sim_H + lam*popnorm, excluyendo vistas y sin tags."""
    score = 1.0 - dist.astype(np.float64) / NUM_BITS + lam * popnorm
    score[vistas | (popcounts == 0)] = -np.inf
    cand = np.argpartition(-score, TOP_K)[:TOP_K]
    return cand[np.argsort(-score[cand], kind="stable")], score


def muestrear(cand, probs, rng):
    """Muestreo sin reemplazo, devuelve los 20 índices ordenados por prob."""
    pool = list(range(len(cand)))
    pesos = probs.copy()
    elegidos = []
    for _ in range(20):
        k = int(rng.choice(pool, p=pesos[pool] / pesos[pool].sum()))
        elegidos.append(k)
        pool.remove(k)
    return [int(cand[k]) for k in sorted(elegidos, key=lambda k: -probs[k])]


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def diversidad(recs, movie_vectors):
    if len(recs) < 2:
        return 0.0
    x = movie_vectors[np.asarray(recs, dtype=np.int64)]
    total = 0
    pares = 0
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            v = np.bitwise_xor(x[i], x[j]).view(np.uint8)
            total += int(np.bitwise_count(v).sum())
            pares += 1
    return total / pares / NUM_BITS


def evaluar_recs(recs, relevantes, popularidad, total_ratings, movie_vectors):
    rec_set = set(recs)
    aciertos = len(rec_set & relevantes)
    dcg = sum(1.0 / math.log2(i + 2) for i, m in enumerate(recs) if m in relevantes)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevantes), 20)))
    novedad = float(
        np.mean([math.log2((total_ratings + 1) / (popularidad.get(m, 0) + 1)) for m in recs])
    )
    return {
        "precision": aciertos / 20.0,
        "recall": aciertos / len(relevantes) if relevantes else 0.0,
        "hit": float(aciertos > 0),
        "ndcg": dcg / idcg if idcg else 0.0,
        "novedad": novedad,
        "diversidad": diversidad(recs, movie_vectors),
        "recs": set(recs),
    }


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------
def cargar():
    import serve

    idx_to_movie_id, _, _ = serve.load_bincode_metadata("artifacts/metadata.bin")
    num_movies = len(idx_to_movie_id)
    id_a_idx = {int(mid): i for i, mid in enumerate(idx_to_movie_id)}
    movie_vectors = np.memmap(
        "artifacts/movie_vectors.bin", dtype=np.uint64, mode="r",
        shape=(num_movies, NUM_WORDS),
    )
    popcounts = np.memmap(
        "artifacts/movie_popcounts.bin", dtype=np.uint16, mode="r", shape=(num_movies,)
    )
    return idx_to_movie_id, id_a_idx, movie_vectors, popcounts, num_movies


def muestrear_usuarios(ratings_path, id_a_idx, n=N_USUARIOS):
    """Usuarios con historial suficiente, muestra determinista y split temporal."""
    longitudes = {}
    for bloque in pd.read_csv(
        ratings_path, usecols=["userId", "movieId"],
        dtype={"userId": np.int32, "movieId": np.int32}, chunksize=4_000_000,
    ):
        u = bloque["userId"].to_numpy()
        c = np.bincount(u)
        for uid, n_veces in enumerate(c):
            if n_veces:
                longitudes[uid] = longitudes.get(uid, 0) + int(n_veces)
    elegibles = sorted(uid for uid, n_veces in longitudes.items() if 50 <= n_veces <= 2000)
    rng = np.random.default_rng(SEED)
    uids = set(int(u) for u in rng.choice(elegibles, size=n, replace=False))

    filas = []
    for bloque in pd.read_csv(
        ratings_path,
        usecols=["userId", "movieId", "rating", "timestamp"],
        dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32,
               "timestamp": np.int64},
        chunksize=4_000_000,
    ):
        b = bloque[bloque["userId"].isin(uids)]
        if len(b):
            filas.append(b.to_numpy())
    data = np.concatenate(filas)
    data = data[np.argsort(data[:, 0], kind="stable")]

    usuarios = {}
    popularidad = {}
    for uid in sorted(uids):
        rows = data[data[:, 0] == uid]
        rows = rows[np.argsort(rows[:, 3], kind="stable")]
        idxs = np.array([id_a_idx.get(int(m), -1) for m in rows[:, 1]], dtype=np.int64)
        ok = idxs >= 0
        idxs, rat = idxs[ok], rows[ok, 2].astype(np.float32)
        if len(idxs) < 30:
            continue
        corte = max(1, int(len(idxs) * (1 - FRACCION_TEST)))
        train_i, train_r = idxs[:corte], rat[:corte]
        test_i, test_r = idxs[corte:], rat[corte:]
        relevantes = set(int(m) for m, r in zip(test_i, test_r) if r >= RELEVANCIA_MIN)
        if not relevantes:
            continue
        usuarios[uid] = (train_i, train_r, test_i, test_r, relevantes)
        for m in train_i:
            popularidad[int(m)] = popularidad.get(int(m), 0) + 1
    return usuarios, popularidad


def validar_contra_motor(motor, movie_vectors, popcounts, num_movies, usuarios,
                         popularidad, n=5):
    """Todo resultado del motor (híbrido) debe estar en el top-30 de la referencia."""
    import ctypes
    import serve

    popnorm = normalizar_popularidad(popularidad, num_movies)
    chequeados = 0
    for uid in list(usuarios)[:n]:
        train_i, train_r, _, _, _ = usuarios[uid]
        wi = np.ascontiguousarray(train_i, dtype=np.uint32)
        wr = np.ascontiguousarray(train_r, dtype=np.float32)
        out_i = np.zeros(20, dtype=np.uint32)
        out_d = np.zeros(20, dtype=np.uint32)
        out_p = np.zeros(20, dtype=np.float32)
        motor.recommend_for_user(
            movie_vectors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            popcounts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            popnorm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            num_movies,
            wi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            wr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(wi), ctypes.c_float(TEMPERATURE),
            ctypes.c_float(POPULARITY_WEIGHT), ctypes.c_uint32(12345),
            out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        perfil, vistas = construir_perfil(train_i, train_r, movie_vectors, num_movies)
        dist = distancias(movie_vectors, perfil)
        cand, _ = candidatos_hibridos(dist, vistas, popcounts, popnorm)
        assert set(out_i.tolist()) <= set(cand.tolist()), "motor fuera del top-30 híbrido"
        chequeados += 1
    print(f"Validación motor C++ vs referencia híbrida: {chequeados} usuarios, "
          "top-20 ⊂ top-30 OK")


# ---------------------------------------------------------------------------
# Experimento principal
# ---------------------------------------------------------------------------
def main():
    print("1. Cargando artefactos y datos...")
    idx_to_movie_id, id_a_idx, movie_vectors, popcounts, num_movies = cargar()
    usuarios, popularidad = muestrear_usuarios("ml-32m/ratings.csv", id_a_idx)
    total_ratings = sum(popularidad.values())
    pool = int(np.count_nonzero(popcounts))
    print(f"   {len(usuarios)} usuarios | {num_movies:,} películas | {pool:,} con tags")

    popnorm = normalizar_popularidad(popularidad, num_movies)

    print("2. Validando la referencia contra el motor C++...")
    validar_contra_motor(__import__("serve").lib, movie_vectors, popcounts,
                         num_movies, usuarios, popularidad)

    config_names = [
        "Sistema sintonizado (w no lineal + top-30 + T=0.0005)",
        "Híbrido contenido+popularidad (λ=0.02)",
        "Top-20 determinista (sin muestreo)",
        "w lineal (r-3)",
        "w constante (1)",
        "T=5e-5",
        "T=1e-3",
        "Baseline popular",
        "Baseline aleatorio",
    ]
    acum = {name: {k: [] for k in ("precision", "recall", "hit", "ndcg",
                                   "novedad", "diversidad")} for name in config_names}
    cobertura = {name: set() for name in config_names}
    rng = np.random.default_rng(SEED + 1)
    rng_hib = np.random.default_rng(SEED + 2026)  # flujo propio: no altera el resto
    populares = np.array(sorted(popularidad, key=popularidad.get, reverse=True))
    pool_idx = np.flatnonzero(popcounts > 0)

    print("3. Evaluando configuraciones...")
    for n_user, (uid, (ti, tr, _, _, relevantes)) in enumerate(usuarios.items(), 1):
        vistos = np.zeros(num_movies, dtype=bool)
        vistos[ti] = True

        perfiles = {
            "no_lineal": construir_perfil(ti, tr, movie_vectors, num_movies, "no_lineal"),
            "lineal": construir_perfil(ti, tr, movie_vectors, num_movies, "lineal"),
            "constante": construir_perfil(ti, tr, movie_vectors, num_movies, "constante"),
        }
        dists = {k: distancias(movie_vectors, p) for k, (p, _) in perfiles.items()}
        cands = {k: candidatos(d, perfiles[k][1], popcounts) for k, d in dists.items()}

        def add(name, recs):
            m = evaluar_recs(recs, relevantes, popularidad, total_ratings, movie_vectors)
            for k in acum[name]:
                acum[name][k].append(m[k])
            cobertura[name] |= m["recs"]

        cand = cands["no_lineal"]
        slice30 = cand[SLICE_START:TOP_K]
        s_default = softmax_con_temperatura(dists["no_lineal"][slice30], TEMPERATURE)
        add(config_names[0], muestrear(slice30, s_default, rng))

        cand_hib, score_hib = candidatos_hibridos(
            dists["no_lineal"], perfiles["no_lineal"][1], popcounts, popnorm
        )
        s_hib = softmax_scores(score_hib[cand_hib], TEMPERATURE)
        add(config_names[1], muestrear(cand_hib, s_hib, rng_hib))

        add(config_names[2], muestrear(cand[:20], softmax_con_temperatura(
            dists["no_lineal"][cand[:20]], TEMPERATURE), rng))

        for name, key in ((config_names[3], "lineal"), (config_names[4], "constante")):
            c = cands[key][SLICE_START:TOP_K]
            s = softmax_con_temperatura(dists[key][c], TEMPERATURE)
            add(name, muestrear(c, s, rng))

        for name, temp in ((config_names[5], 5e-5), (config_names[6], 1e-3)):
            s = softmax_con_temperatura(dists["no_lineal"][slice30], temp)
            add(name, muestrear(slice30, s, rng))

        pop_recs = [int(m) for m in populares if not vistos[m] and popcounts[m] > 0][:20]
        add(config_names[7], pop_recs)
        add(config_names[8], [int(m) for m in rng.choice(pool_idx, 20, replace=False)])

        if n_user % 20 == 0:
            print(f"   {n_user}/{len(usuarios)} usuarios")

    resumen = []
    for name in config_names:
        a = acum[name]
        resumen.append((
            name,
            round(float(np.mean(a["precision"])) * 100, 2),
            round(float(np.mean(a["recall"])) * 100, 2),
            round(float(np.mean(a["hit"])) * 100, 2),
            round(float(np.mean(a["ndcg"])) * 100, 2),
            round(float(np.mean(a["diversidad"])) * 100, 2),
            round(float(np.mean(a["novedad"])), 2),
            round(100 * len(cobertura[name]) / pool, 2),
        ))

    guardar_tabla(
        resumen,
        "tabla_calidad",
        ["Configuración", "P@20 (%)", "R@20 (%)", "Hit@20 (%)", "nDCG@20 (%)",
         "Div. intra-lista (%)", "Novedad", "Cobertura (%)"],
        "Calidad, diversidad y cobertura de las configuraciones evaluadas.",
        "tab:calidad",
    )
    print("\n" + " | ".join(["config", "P@20", "R@20", "Hit", "nDCG", "Div", "Nov", "Cob"]))
    for r in resumen:
        print(f"{r[0][:34]:<34} | {r[1]:5.2f} | {r[2]:5.2f} | {r[3]:5.2f} | {r[4]:5.2f} | {r[5]:5.2f} | {r[6]:5.2f} | {r[7]:5.2f}")

    # Tabla específica de temperatura, derivada de la evaluación principal
    temp_rows = [r for r in resumen if r[0].startswith("T=") or r[0].startswith("Sistema")]
    guardar_tabla(
        [(name, f"{temp}", p, div) for (name, p, _, _, _, div, _, _), temp in
         zip(temp_rows, ["5e-4", "5e-5", "1e-3"])],
        "tabla_temperatura",
        ["Configuración", "T", "P@20 (%)", "Diversidad (%)"],
        "Sensibilidad de la precisión y la diversidad a la temperatura del softmax.",
        "tab:temperatura",
    )

    # Figura: precisión vs diversidad
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    colores = ["#b22222", "#000000", "#2e8b57", "#1f77b4", "#9467bd",
               "#ff7f0e", "#8c564b", "#7f7f7f", "#bcbcbc"]
    for (fila, color) in zip(resumen, colores):
        ax.scatter(fila[5], fila[1], s=90, color=color, zorder=3)
        ax.annotate(fila[0].split(" (")[0] if "(" in fila[0] else fila[0],
                    (fila[5], fila[1]), fontsize=7, xytext=(4, 4),
                    textcoords="offset points")
    ax.set_xlabel("Diversidad intra-lista (%)")
    ax.set_ylabel("Precisión@20 (%)")
    ax.set_title("Compensación precisión – diversidad")
    ax.grid(alpha=0.3)
    guardar_figura(fig, "precision_vs_diversidad")

    # Figura: ablación de la temperatura sobre P@20 y diversidad
    temp_rows = [r for r in resumen if r[0].startswith("T=") or r[0].startswith("Sistema")]
    fig, ax1 = plt.subplots(figsize=(7.0, 3.8))
    temps = [5e-5, 2e-4, 1e-3]
    p20 = [temp_rows[i][1] for i in (1, 0, 2)]
    div = [temp_rows[i][5] for i in (1, 0, 2)]
    ax1.plot(temps, p20, "o-", color="#1f77b4", label="P@20 (%)")
    ax1.set_xscale("log")
    ax1.set_xlabel("Temperatura T")
    ax1.set_ylabel("P@20 (%)", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(temps, div, "s--", color="#b07a2e", label="Diversidad (%)")
    ax2.set_ylabel("Diversidad intra-lista (%)", color="#b07a2e")
    ax1.grid(alpha=0.3)
    guardar_figura(fig, "temperatura")

    print("\nTablas y figuras escritas en resultados_final/")


if __name__ == "__main__":
    main()
