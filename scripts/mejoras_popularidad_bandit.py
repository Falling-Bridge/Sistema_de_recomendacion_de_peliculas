"""Mejoras finales: Count-Min Sketch para popularidad y políticas de bandit.

Uso:
    python3 mejoras_popularidad_bandit.py

Genera en resultados_final/:
  - tabla_countmin.{csv,md,tex}  (etiqueta ``tab:countmin``)
  - tabla_bandit.{csv,md,tex}    (etiqueta ``tab:bandit``)
  - bandit_comparacion.png

Dos bloques independientes:

1) Count-Min Sketch (w=4096, d=4) alimentado por un único barrido streaming de
   ``ml-32m/ratings.csv`` en bloques de 2M filas. En el MISMO barrido se
   mantienen frecuencias exactas (dict movieId -> conteo) para contrastar el
   sketch: se mide el error sobre una muestra aleatoria fija de 2000 películas
   y se compara el top-20 del sketch con el top-20 exacto.

2) Políticas de bandit para elegir 20 de los 30 candidatos finales. Se reutiliza
   la muestra determinista de usuarios de ``evaluacion_final`` con semilla 777
   (``muestrear_usuarios`` hace sus dos lecturas habituales del CSV; el sketch
   añade una sola lectura propia, sin barridos extra). Se comparan el softmax
   actual, Thompson sampling (posterior Beta) y UCB1.

Todas las semillas son fijas y se comprueba ausencia de NaN y que cada política
devuelve 20 recomendaciones distintas por usuario.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import avance_utils
from avance_utils import guardar_tabla, guardar_figura

# este script escribe en resultados_final/, no en resultados_avance/
avance_utils.RUTA_RESULTADOS = Path("resultados_final")

import evaluacion_final as ef
from benchmark_colisiones import murmur3_32


RATINGS = "ml-32m/ratings.csv"
BLOQUE = 2_000_000

# Count-Min Sketch
CMS_W = 4096
CMS_D = 4
SEMILLAS = (1, 2, 3, 4)
SEMILLA_MUESTRA_CMS = 20240517
N_MUESTRA_CMS = 2000

# Bandit
SEMILLA_USUARIOS = 777
SEMILLA_POLITICAS = 777
N_USUARIOS = 25
C_UCB = 1.0

POLITICAS = (
    "Softmax (T=5e-4)",
    "Thompson (Beta)",
    "UCB1 (c=1)",
)


# ---------------------------------------------------------------------------
# 1. Count-Min Sketch
# ---------------------------------------------------------------------------
def barrido_countmin():
    """Un único barrido de 2M filas: actualiza el sketch y el dict exacto."""
    sketch = np.zeros((CMS_D, CMS_W), dtype=np.int64)
    exacto = {}          # movieId -> frecuencia exacta acumulada
    posiciones = {}      # movieId -> (col_1, ..., col_d), hash calculado una vez

    n_filas = 0
    for bloque in pd.read_csv(
        RATINGS,
        usecols=["movieId"],
        dtype={"movieId": np.int32},
        chunksize=BLOQUE,
    ):
        ids, conteos = np.unique(bloque["movieId"].to_numpy(), return_counts=True)
        n_filas += int(bloque["movieId"].shape[0])

        for m, c in zip(ids, conteos):
            m, c = int(m), int(c)
            exacto[m] = exacto.get(m, 0) + c
            pos = posiciones.get(m)
            if pos is None:
                clave = str(m).encode("utf-8")
                pos = tuple(murmur3_32(clave, semilla) % CMS_W for semilla in SEMILLAS)
                posiciones[m] = pos
            for fila, col in enumerate(pos):
                sketch[fila, col] += c

    return sketch, exacto, posiciones, n_filas


def estimar(sketch, ids, posiciones):
    """Estimación Count-Min = mínimo de los d contadores de cada película."""
    ids = np.asarray(ids, dtype=np.int64)
    tabla = np.array([posiciones[int(m)] for m in ids], dtype=np.int64)  # (N, d)
    filas = np.arange(CMS_D)[None, :]
    return sketch[filas, tabla].min(axis=1)


def analisis_countmin():
    print("1. Count-Min Sketch: barrido único de ratings.csv en bloques de 2M...")
    sketch, exacto, posiciones, n_filas = barrido_countmin()
    print(f"   {n_filas:,} valoraciones | {len(exacto):,} películas | "
          f"sketch {CMS_D} x {CMS_W}")

    ids = np.array(sorted(exacto), dtype=np.int64)
    freq = np.array([exacto[int(m)] for m in ids], dtype=np.int64)
    est = estimar(sketch, ids, posiciones)
    assert np.all(np.isfinite(est)) and np.all(est >= freq), "sketch inválido"

    # top-20 exacto y top-20 según el sketch
    orden_exacto = np.argsort(-freq, kind="stable")[:20]
    orden_sketch = np.argsort(-est, kind="stable")[:20]
    top20_exacto = ids[orden_exacto]
    top20_sketch = ids[orden_sketch]
    coinciden = set(top20_exacto.tolist()) == set(top20_sketch.tolist())
    inter = len(set(top20_exacto.tolist()) & set(top20_sketch.tolist()))

    with_top20 = top20_exacto
    est_top20 = estimar(sketch, with_top20, posiciones)
    freq_top20 = freq[orden_exacto]

    # muestra aleatoria fija de 2000 películas (entre las que tienen valoraciones)
    rng = np.random.default_rng(SEMILLA_MUESTRA_CMS)
    muestra = rng.choice(ids, size=min(N_MUESTRA_CMS, len(ids)), replace=False)
    freq_m = np.array([exacto[int(m)] for m in muestra], dtype=np.int64)
    est_m = estimar(sketch, muestra, posiciones)

    err_abs = np.abs(est_m - freq_m)
    err_rel = err_abs / freq_m
    mae = float(err_abs.mean())
    mre = float(err_rel.mean() * 100.0)
    sobre = float(np.mean(est_m > freq_m) * 100.0)
    mae_top = float(np.abs(est_top20 - freq_top20).mean())
    mre_top = float((np.abs(est_top20 - freq_top20) / freq_top20).mean() * 100.0)

    valores = [mae, mre, sobre, mae_top, mre_top, float(inter)]
    assert all(np.isfinite(v) for v in valores), "NaN en métricas del sketch"

    filas = [
        ("Columnas de la tabla (w)", str(CMS_W)),
        ("Filas de la tabla (d)", str(CMS_D)),
        ("Películas en la muestra aleatoria", str(len(muestra))),
        ("Error absoluto medio (muestra)", f"{mae:.2f}"),
        ("Error relativo medio (muestra, %)", f"{mre:.2f}%"),
        ("Estimaciones sobreestimadas (muestra, %)", f"{sobre:.2f}%"),
        ("Error absoluto medio (top-20 exacto)", f"{mae_top:.2f}"),
        ("Error relativo medio (top-20 exacto, %)", f"{mre_top:.2f}%"),
        ("Intersección top-20 sketch vs exacto", f"{inter} / 20"),
        ("Top-20 del sketch coincide con el exacto", "Sí" if coinciden else "No"),
    ]
    guardar_tabla(
        filas,
        "tabla_countmin",
        ["Métrica", "Valor"],
        "Count-Min Sketch de popularidad (w=4096, d=4): error y estabilidad del top-20.",
        "tab:countmin",
    )
    print("   " + " | ".join(f"{k}: {v}" for k, v in filas[3:]))
    return {
        "mae": mae, "mre": mre, "sobre": sobre,
        "inter": inter, "coinciden": coinciden,
    }


# ---------------------------------------------------------------------------
# 2. Políticas de bandit
# ---------------------------------------------------------------------------
def seleccion_softmax(cand, dist, rng):
    """Política actual: softmax sobre sim=1-D/65536 con T=5e-4."""
    probs = ef.softmax_con_temperatura(dist[cand], ef.TEMPERATURE)
    return ef.muestrear(cand, probs, rng)


def seleccion_thompson(cand, dist, rng):
    """Thompson: posterior Beta(1+20*sim, 1+20*(1-sim)); mayor draw primero."""
    sim = 1.0 - dist[cand] / ef.NUM_BITS
    alpha = 1.0 + sim * 20.0
    beta = 1.0 + (1.0 - sim) * 20.0
    pool = list(range(len(cand)))
    elegidos = []
    for _ in range(20):
        idxs = np.asarray(pool)
        draw = rng.beta(alpha[idxs], beta[idxs])
        k = int(idxs[np.argmax(draw)])
        elegidos.append(k)
        pool.remove(k)
    return [int(cand[k]) for k in elegidos]


def seleccion_ucb(cand, dist, rng, c=C_UCB):
    """UCB1: media del posterior Beta + c*sqrt(2 ln t / n_i), n_i inicial = 1."""
    sim = 1.0 - dist[cand] / ef.NUM_BITS
    alpha = 1.0 + sim * 20.0
    beta = 1.0 + (1.0 - sim) * 20.0
    medias = alpha / (alpha + beta)
    n = np.ones(len(cand), dtype=np.float64)
    pool = list(range(len(cand)))
    elegidos = []
    for k in range(20):
        t = len(cand) + k          # conteo total antes de la siguiente extracción
        idxs = np.asarray(pool)
        valores = medias[idxs] + c * np.sqrt(2.0 * np.log(t) / n[idxs])
        j = int(idxs[np.argmax(valores)])
        elegidos.append(j)
        n[j] += 1.0
        pool.remove(j)
    return [int(cand[j]) for j in elegidos]


def analisis_bandit():
    print("2. Bandits: cargando artefactos y muestra de usuarios (semilla 777)...")
    idx_to_movie_id, id_a_idx, movie_vectors, popcounts, num_movies = ef.cargar()
    ef.SEED = SEMILLA_USUARIOS
    # se piden más usuarios para garantizar 25 tras los filtros de la función
    usuarios, popularidad = ef.muestrear_usuarios(RATINGS, id_a_idx, n=N_USUARIOS + 15)
    usuarios = dict(list(sorted(usuarios.items()))[:N_USUARIOS])
    total_ratings = sum(popularidad.values())
    pool = int(np.count_nonzero(popcounts))
    print(f"   {len(usuarios)} usuarios | {num_movies:,} películas | pool con tags: {pool:,}")

    acum = {p: {"precision": [], "ndcg": [], "novedad": []} for p in POLITICAS}
    cobertura = {p: set() for p in POLITICAS}
    rng = np.random.default_rng(SEMILLA_POLITICAS)

    for uid, (ti, tr, _, _, relevantes) in usuarios.items():
        perfil, vistas = ef.construir_perfil(ti, tr, movie_vectors, num_movies)
        dist = ef.distancias(movie_vectors, perfil)
        cand = ef.candidatos(dist, vistas, popcounts)
        assert len(cand) == ef.TOP_K

        recomendaciones = {
            POLITICAS[0]: seleccion_softmax(cand, dist, rng),
            POLITICAS[1]: seleccion_thompson(cand, dist, rng),
            POLITICAS[2]: seleccion_ucb(cand, dist, rng),
        }
        for politica, recs in recomendaciones.items():
            assert len(recs) == 20 and len(set(recs)) == 20, \
                f"{politica}: las recomendaciones no son 20 distintas"
            m = ef.evaluar_recs(
                recs, relevantes, popularidad, total_ratings, movie_vectors
            )
            assert np.isfinite(m["precision"]) and np.isfinite(m["ndcg"]) \
                and np.isfinite(m["novedad"]), "NaN en métricas de bandit"
            acum[politica]["precision"].append(m["precision"])
            acum[politica]["ndcg"].append(m["ndcg"])
            acum[politica]["novedad"].append(m["novedad"])
            cobertura[politica] |= m["recs"]

    resumen = []
    for politica in POLITICAS:
        a = acum[politica]
        resumen.append((
            politica,
            round(float(np.mean(a["precision"])) * 100.0, 2),
            round(float(np.mean(a["ndcg"])) * 100.0, 2),
            round(float(np.mean(a["novedad"])), 2),
            round(100.0 * len(cobertura[politica]) / pool, 2),
        ))

    guardar_tabla(
        resumen,
        "tabla_bandit",
        ["Política", "P@20 (%)", "nDCG@20 (%)", "Novedad", "Cobertura (%)"],
        "Comparación de políticas de muestreo sobre los 30 candidatos finales (25 usuarios).",
        "tab:bandit",
    )

    print("   " + " | ".join(["política", "P@20", "nDCG", "Novedad", "Cobertura"]))
    for fila in resumen:
        print("   " + f"{fila[0]:<18} | {fila[1]:5.2f} | {fila[2]:5.2f} | "
              f"{fila[3]:5.2f} | {fila[4]:5.2f}")

    # figura: un panel por métrica
    metricas = ["P@20 (%)", "nDCG@20 (%)", "Novedad", "Cobertura (%)"]
    colores = ["#1f77b4", "#2e8b57", "#ff7f0e"]
    fig, ejes = plt.subplots(2, 2, figsize=(9.0, 6.4))
    for ax, j, nombre in zip(ejes.flat, range(1, 5), metricas):
        vals = [f[j] for f in resumen]
        bars = ax.bar(range(3), vals, color=colores, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Softmax", "Thompson", "UCB1"], fontsize=8)
        ax.set_title(nombre, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, max(vals) * 1.22 if max(vals) > 0 else 1)
    fig.suptitle("Políticas de bandit para el muestreo final (25 usuarios)", fontsize=12)
    guardar_figura(fig, "bandit_comparacion")
    return resumen


def main():
    analisis_countmin()
    print()
    analisis_bandit()
    print("\nTablas y figura escritas en resultados_final/")


if __name__ == "__main__":
    main()
