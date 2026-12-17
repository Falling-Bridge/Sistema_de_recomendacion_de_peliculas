"""Popularidad en el ranking: mezcla Sim_H + lambda * popularidad normalizada.

El baseline popular duplicaba la precision del sistema (6.67% vs 3.12% de
P@20). Este script evalua si incorporar la popularidad como termino de la
puntuacion que ordena los candidatos y alimenta la softmax corrige la brecha:

    score(m) = Sim_H(m) + lambda * popnorm(m)
    popnorm(m) = log1p(pop_m) / log1p(max_pop)

La popularidad se calcula SOLO con la particion de entrenamiento de los
usuarios muestreados (igual que el baseline popular del informe). La
seleccion del top-30 y la softmax (T=5e-4) usan el score combinado.

Protocolo:
  1. Sintonizacion: muestra de 117 usuarios (semilla 42, la del informe) y
     barrido de lambda.
  2. Validacion: muestra independiente de 120 usuarios (semilla 202) con los
     valores finalistas y el baseline popular.

Uso:
    python3 popularidad_ranking.py

Escribe en resultados_final/:
  - tabla_popularidad.{csv,md,tex}  (comparacion compacta sintonizacion/validacion)
  - popularidad_barrido.csv          (barrido completo de ambas muestras)
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import os
from pathlib import Path

import numpy as np
import pandas as pd

import avance_utils
import evaluacion_final as ef

avance_utils.RUTA_RESULTADOS = Path("resultados_final")

RATINGS = "ml-32m/ratings.csv"
N_SOLICITADOS = 120  # igual que evaluacion_final.py (117 usuarios tras filtros)
SEED_SINTONIA = 42
SEED_VALIDACION = 202
LAMBDAS = [0.0, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04, 0.06, 0.1]
FILAS_TABLA = [0.0, 0.015, 0.02, 0.03]


def cargar_muestra(seed):
    idx_to_movie_id, id_a_idx, movie_vectors, popcounts, num_movies = ef.cargar()
    ef.SEED = seed
    usuarios, popularidad = ef.muestrear_usuarios(
        RATINGS, id_a_idx, n=N_SOLICITADOS
    )
    total_ratings = sum(popularidad.values())
    pool = int(np.count_nonzero(popcounts))
    popnorm = ef.normalizar_popularidad(popularidad, num_movies)
    populares = np.array(sorted(popularidad, key=popularidad.get, reverse=True))
    return (usuarios, popularidad, total_ratings, pool, popnorm, populares,
            movie_vectors, popcounts, num_movies)


def evaluar(seed, lambdas):
    (usuarios, popularidad, total_ratings, pool, popnorm, populares,
     movie_vectors, popcounts, num_movies) = cargar_muestra(seed)
    nombres = [f"lam={lam:g}" for lam in lambdas] + ["Baseline popular"]
    acum = {n: {k: [] for k in ("precision", "ndcg", "novedad")} for n in nombres}
    cobertura = {n: set() for n in nombres}

    for uid, (ti, tr, _, _, relevantes) in usuarios.items():
        perfil, vistas = ef.construir_perfil(ti, tr, movie_vectors, num_movies)
        dist = ef.distancias(movie_vectors, perfil)
        sim = 1.0 - dist.astype(np.float64) / ef.NUM_BITS
        invalido = vistas | (popcounts == 0)

        for lam in lambdas:
            score = sim + lam * popnorm
            score[invalido] = -np.inf
            cand = np.argpartition(-score, ef.TOP_K)[:ef.TOP_K]
            cand = cand[np.argsort(-score[cand], kind="stable")]
            probs = ef.softmax_scores(score[cand], ef.TEMPERATURE)
            rng = np.random.default_rng([seed, int(uid), int(round(lam * 1e7))])
            recs = ef.muestrear(cand, probs, rng)
            m = ef.evaluar_recs(recs, relevantes, popularidad, total_ratings,
                                movie_vectors)
            name = f"lam={lam:g}"
            for k in acum[name]:
                acum[name][k].append(m[k])
            cobertura[name] |= m["recs"]

        pop_recs = [int(x) for x in populares if not vistas[x] and popcounts[x] > 0][:20]
        m = ef.evaluar_recs(pop_recs, relevantes, popularidad, total_ratings,
                            movie_vectors)
        for k in acum["Baseline popular"]:
            acum["Baseline popular"][k].append(m[k])
        cobertura["Baseline popular"] |= m["recs"]

    filas = {}
    for name in nombres:
        a = acum[name]
        filas[name] = {
            "P20": round(float(np.mean(a["precision"])) * 100, 2),
            "nDCG20": round(float(np.mean(a["ndcg"])) * 100, 2),
            "novedad": round(float(np.mean(a["novedad"])), 2),
            "cobertura": round(100 * len(cobertura[name]) / pool, 2),
        }
    return filas, len(usuarios)


def main():
    print(f"1. Sintonizacion de lambda (semilla {SEED_SINTONIA})...")
    sinton, n_s = evaluar(SEED_SINTONIA, LAMBDAS)
    print(f"   {n_s} usuarios")
    print(f"2. Validacion independiente (semilla {SEED_VALIDACION})...")
    valid, n_v = evaluar(SEED_VALIDACION, [0.0, 0.015, 0.02, 0.03])
    print(f"   {n_v} usuarios")

    # Barrido completo a CSV
    barrido = []
    for muestra, datos in (("sintonia", sinton), ("validacion", valid)):
        for name, m in datos.items():
            barrido.append({"muestra": muestra, "configuracion": name,
                            "P20_pct": m["P20"], "nDCG20_pct": m["nDCG20"],
                            "novedad": m["novedad"], "cobertura_pct": m["cobertura"]})
    pd.DataFrame(barrido).to_csv("resultados_final/popularidad_barrido.csv", index=False)

    nombres_tabla = ["λ=0 (sistema base)", "λ=0.015", "λ=0.02 (elegido)", "λ=0.03"]
    # columnas: Configuracion, P@20 sint, nDCG sint, P@20 val, nDCG val
    tabla = []
    for name, lam in zip(nombres_tabla, FILAS_TABLA):
        key = f"lam={lam:g}"
        tabla.append((
            name,
            f"{sinton[key]['P20']:.2f}",
            f"{sinton[key]['nDCG20']:.2f}",
            f"{valid[key]['P20']:.2f}",
            f"{valid[key]['nDCG20']:.2f}",
        ))
    tabla.append((
        "Baseline popular",
        f"{sinton['Baseline popular']['P20']:.2f}",
        f"{sinton['Baseline popular']['nDCG20']:.2f}",
        f"{valid['Baseline popular']['P20']:.2f}",
        f"{valid['Baseline popular']['nDCG20']:.2f}",
    ))

    avance_utils.guardar_tabla(
        tabla,
        "tabla_popularidad",
        ["Configuración", "P@20 sint. (%)", "nDCG sint. (%)",
         "P@20 val. (%)", "nDCG val. (%)"],
        "Popularidad en el ranking: sintonización (117 usuarios, semilla 42) y "
        "validación independiente (120 usuarios, semilla 202).",
        "tab:popularidad",
    )
    print("\nTabla guardada en resultados_final/tabla_popularidad.*")
    for fila in tabla:
        print(" | ".join(str(x) for x in fila))


if __name__ == "__main__":
    main()
