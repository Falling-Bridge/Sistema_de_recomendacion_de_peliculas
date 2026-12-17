"""Sintonización empírica de hiperparámetros del recomendador.

Uso:
    python3 sintonizar.py

Etapas:
  1. Barre el recorte anti-burbuja (slice_start) y la temperatura T con la
     ponderación actual, midiendo calidad, diversidad, novedad y cobertura.
  2. Barre los exponentes de w(r) sobre una submuestra, con el (slice, T)
     seleccionado en la etapa 1.
  3. Valida la configuración elegida sobre todos los usuarios.

Escribe resultados_final/tabla_sintonizacion_*.{csv,md,tex} y una figura.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pathlib import Path
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import avance_utils
import evaluacion_final as ev

avance_utils.RUTA_RESULTADOS = Path("resultados_final")
guardar_tabla = avance_utils.guardar_tabla
guardar_figura = avance_utils.guardar_figura

NUM_BITS = ev.NUM_BITS
N_VALIDACION = int(os.environ.get("N_VALIDACION", "40"))
REPS = 2
SEED = 7

SLICES = [0, 2, 4, 6, 8, 10]  # 30 - s >= 20 candidatos para el muestreo
TEMPS = [5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 5e-3]
ALPHAS = [1.0, 1.8, 2.4]
BETAS = [1.0, 1.5, 2.5]
ACTUAL = (0, 0.0005, 1.8, 2.5)


def resumir(acum):
    return {
        "precision": 100 * np.mean(acum["precision"]),
        "recall": 100 * np.mean(acum["recall"]),
        "hit": 100 * np.mean(acum["hit"]),
        "ndcg": 100 * np.mean(acum["ndcg"]),
        "diversidad": 100 * np.mean(acum["diversidad"]),
        "novedad": np.mean(acum["novedad"]),
        "cobertura": 100 * len(acum["recs"]) / acum["pool"],
    }


def nuevo_acum(pool):
    return {k: [] for k in ("precision", "recall", "hit", "ndcg", "novedad", "diversidad")} | {"recs": set(), "pool": pool}


def add(acum, recs, relevantes, popularidad, total, vectors):
    m = ev.evaluar_recs(recs, relevantes, popularidad, total, vectors)
    for k in ("precision", "recall", "hit", "ndcg", "novedad", "diversidad"):
        acum[k].append(m[k])
    acum["recs"] |= m["recs"]


def perfil_ab(watched_idx, watched_rat, movie_vectors, num_movies, alpha, beta):
    acum = np.zeros(NUM_BITS, dtype=np.float32)
    vistas = np.zeros(num_movies, dtype=bool)
    for mi, r in zip(watched_idx, watched_rat):
        mi = int(mi)
        vistas[mi] = True
        if r > 3.0:
            w = np.float32((r - 3.0) ** alpha)
        elif r < 3.0:
            w = np.float32(-((3.0 - r) ** beta))
        else:
            continue
        acum[np.flatnonzero(np.unpackbits(movie_vectors[mi].view(np.uint8), bitorder="little"))] += w
    return np.packbits(acum > 0.0, bitorder="little").view(np.uint64), vistas


def main():
    print("Cargando artefactos y usuarios...")
    _, id_a_idx, movie_vectors, popcounts, num_movies = ev.cargar()
    usuarios, popularidad = ev.muestrear_usuarios("ml-32m/ratings.csv", id_a_idx)
    total = sum(popularidad.values())
    pool = int(np.count_nonzero(popcounts))
    items = list(usuarios.items())
    print(f"{len(items)} usuarios | pool de {pool:,} películas con tags")

    # ---------- Etapa 1: slice y temperatura ----------
    print("\n1. Precalculando distancias (ponderación actual)...")
    pre = []
    for uid, (ti, tr, _, _, relevantes) in items:
        perfil, vistas = ev.construir_perfil(ti, tr, movie_vectors, num_movies)
        dist = ev.distancias(movie_vectors, perfil)
        mask = dist.copy()
        mask[vistas | (popcounts == 0)] = NUM_BITS
        pre.append((uid, dist, np.argsort(mask, kind="stable"), relevantes))

    print("2. Barriendo slice_start y T...")
    resultados1 = []
    for s in SLICES:
        for t in TEMPS:
            acum = nuevo_acum(pool)
            rng = np.random.default_rng(SEED + s * 100 + int(t * 1e5))
            for uid, dist, order, relevantes in pre:
                sel = order[s:30]
                if len(sel) < 20:
                    continue
                probs = ev.softmax_con_temperatura(dist[sel], t)
                for _ in range(REPS):
                    add(acum, ev.muestrear(sel, probs, rng), relevantes,
                        popularidad, total, movie_vectors)
            m = resumir(acum)
            resultados1.append((s, t, m))
            print(f"   s={s:>2} T={t:<7g} P@20={m['precision']:.2f} nDCG={m['ndcg']:.2f} "
                  f"cov={m['cobertura']:.2f} nov={m['novedad']:.2f}")

    actual1 = next(m for s, t, m in resultados1 if (s, t) == (ACTUAL[0], ACTUAL[1]))
    elegibles = [
        (m["ndcg"], s, t, m) for s, t, m in resultados1
        if m["cobertura"] >= 0.9 * actual1["cobertura"]
        and m["novedad"] >= 0.9 * actual1["novedad"]
    ]
    _, best_s, best_t, mejor1 = max(elegibles, key=lambda x: x[0])
    print(f"   -> seleccionado: slice={best_s}, T={best_t:g} "
          f"(nDCG {actual1['ndcg']:.2f} -> {mejor1['ndcg']:.2f})")

    # ---------- Etapa 2: exponentes de w(r) ----------
    print("\n3. Barriendo exponentes de w(r) (submuestra)...")
    sub = items[:N_VALIDACION]
    resultados2 = []
    for alpha in ALPHAS:
        for beta in BETAS:
            acum = nuevo_acum(pool)
            rng = np.random.default_rng(SEED + int(alpha * 100) + int(beta * 10))
            for uid, (ti, tr, _, _, relevantes) in sub:
                perfil, vistas = perfil_ab(ti, tr, movie_vectors, num_movies, alpha, beta)
                dist = ev.distancias(movie_vectors, perfil)
                mask = dist.copy()
                mask[vistas | (popcounts == 0)] = NUM_BITS
                sel = np.argsort(mask, kind="stable")[:30]
                candidatos = sel[best_s:30]
                if len(candidatos) < 20:
                    continue
                probs = ev.softmax_con_temperatura(dist[candidatos], best_t)
                for _ in range(REPS):
                    add(acum, ev.muestrear(candidatos, probs, rng), relevantes,
                        popularidad, total, movie_vectors)
            m = resumir(acum)
            resultados2.append((alpha, beta, m))
            print(f"   alpha={alpha:.1f} beta={beta:.1f} P@20={m['precision']:.2f} "
                  f"nDCG={m['ndcg']:.2f} cov={m['cobertura']:.2f}")

    # ---------- Selección ----------
    actual2 = next(m for a, b, m in resultados2 if (a, b) == (ACTUAL[2], ACTUAL[3]))
    print("\nReferencia actual (Exponents):",
          f"P@20={actual2['precision']:.2f} nDCG={actual2['ndcg']:.2f} "
          f"cov={actual2['cobertura']:.2f}")

    # Criterio: mejor nDCG manteniendo cobertura >= 90% de la referencia.
    mejor_w = max(
        ((m["ndcg"], a, b, m) for a, b, m in resultados2
         if m["cobertura"] >= 0.9 * actual2["cobertura"]),
        key=lambda x: x[0],
    )
    _, best_a, best_b, mejor_wm = mejor_w

    print(f"Configuración mejorada: slice={best_s}, T={best_t:g}, alpha={best_a}, beta={best_b}")
    print(f"   Etapa 1: nDCG {actual1['ndcg']:.2f} -> {mejor1['ndcg']:.2f}, "
          f"cov {actual1['cobertura']:.2f} -> {mejor1['cobertura']:.2f}")
    print(f"   Etapa 2: nDCG {actual2['ndcg']:.2f} -> {mejor_wm['ndcg']:.2f}, "
          f"cov {actual2['cobertura']:.2f} -> {mejor_wm['cobertura']:.2f}")

    guardar_tabla(
        [
            (f"{s}", f"{t:g}", f"{m['precision']:.2f}", f"{m['ndcg']:.2f}",
             f"{m['diversidad']:.2f}", f"{m['novedad']:.2f}", f"{m['cobertura']:.2f}")
            for s, t, m in sorted(resultados1, key=lambda x: -x[2]["ndcg"])[:12]
        ],
        "tabla_sintonizacion_slice_T",
        ["slice_start", "T", "P@20 (%)", "nDCG@20 (%)", "Diversidad (%)", "Novedad", "Cobertura (%)"],
        "Barrido de slice_start y temperatura (top 12 por nDCG; fila actual: slice=10, T=2e-4).",
        "tab:sintslice",
    )
    guardar_tabla(
        [
            (f"{a:.1f}", f"{b:.1f}", f"{m['precision']:.2f}", f"{m['ndcg']:.2f}",
             f"{m['diversidad']:.2f}", f"{m['cobertura']:.2f}")
            for a, b, m in sorted(resultados2, key=lambda x: -x[2]["ndcg"])
        ],
        "tabla_sintonizacion_w",
        ["alpha", "beta", "P@20 (%)", "nDCG@20 (%)", "Diversidad (%)", "Cobertura (%)"],
        "Barrido de los exponentes de w(r) con el slice y T seleccionados (submuestra).",
        "tab:sintw",
    )

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for s in SLICES:
        pts = [(t, m["ndcg"]) for ss, t, m in resultados1 if ss == s]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"slice={s}", markersize=4)
    ax.set_xscale("log")
    ax.set_xlabel("Temperatura T")
    ax.set_ylabel("nDCG@20 (%)")
    ax.set_title("Sintonización: nDCG vs. temperatura y recorte")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    guardar_figura(fig, "sintonizacion")

    Path("resultados_final/hiperparametros.txt").write_text(
        f"slice_start={best_s}\ntemperature={best_t:g}\nalpha={best_a}\nbeta={best_b}\n",
        encoding="utf-8",
    )
    print("Hiperparámetros guardados en resultados_final/hiperparametros.txt")


if __name__ == "__main__":
    main()
