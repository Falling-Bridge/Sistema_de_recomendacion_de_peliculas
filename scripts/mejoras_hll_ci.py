"""HyperLogLog para cardinalidades y cotas/intervalos de confianza.

Uso:
    python3 mejoras_hll_ci.py

Genera en resultados_final/:
  - tabla_hll.{csv,md,tex}            (etiqueta tab:hll)
  - tabla_intervalos.{csv,md,tex}     (etiqueta tab:intervalos)
  - intervalos_confianza.png

No modifica otros archivos del repo.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pathlib import Path
import math

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import avance_utils
import evaluacion_final as ev
from avance_utils import normalizar_tag
from benchmark_colisiones import murmur3_32

avance_utils.RUTA_RESULTADOS = Path("resultados_final")
guardar_tabla = avance_utils.guardar_tabla
guardar_figura = avance_utils.guardar_figura

RUTA_DATOS = ev.avance_utils.RUTA_DATOS if False else Path("ml-32m")
if not (RUTA_DATOS / "movies.csv").exists() and (RUTA_DATOS / "ml-32m" / "movies.csv").exists():
    RUTA_DATOS = RUTA_DATOS / "ml-32m"

SEED = 2026
BLOQUE = 2_000_000


# ---------------------------------------------------------------------------
# HyperLogLog (m=1024 registros de 6 bits, hash de 64 bits)
# ---------------------------------------------------------------------------
class HyperLogLog:
    def __init__(self, p=10):
        self.p = p
        self.m = 1 << p
        self.reg = np.zeros(self.m, dtype=np.uint8)
        # constante de sesgo para m=1024
        if self.m == 16:
            self.alpha = 0.673
        elif self.m == 32:
            self.alpha = 0.697
        elif self.m == 64:
            self.alpha = 0.709
        else:
            self.alpha = 0.7213 / (1.0 + 1.079 / self.m)

    def _hash64(self, data: bytes) -> int:
        # 64 bits deterministas combinando dos murmur3_32 con semillas distintas
        h1 = murmur3_32(data, 0)
        h2 = murmur3_32(data, 1)
        return (h1 << 32) | h2

    @staticmethod
    def _rho(w: int, max_bits: int) -> int:
        # posición del primer 1 empezando por el bit más significativo del
        # espacio de max_bits; si w == 0 devuelve max_bits + 1
        if w == 0:
            return max_bits + 1
        # contar ceros a la izquierda dentro de max_bits
        return max_bits - w.bit_length() + 1

    def add_bytes(self, data: bytes) -> None:
        x = self._hash64(data)
        idx = x >> (64 - self.p)          # p bits superiores
        w = x & ((1 << (64 - self.p)) - 1)  # resto
        rho = self._rho(w, 64 - self.p)
        if rho > self.reg[idx]:
            self.reg[idx] = rho

    def count(self) -> float:
        m = self.m
        indicator = np.sum(2.0 ** (-self.reg.astype(np.float64)))
        E = self.alpha * (m * m) / indicator
        # corrección de rango pequeño (linear counting)
        if E <= 2.5 * m:
            V = int(np.sum(self.reg == 0))
            if V > 0:
                E = m * math.log(m / V)
        # corrección de rango grande no necesaria para 64 bits aquí
        return E


def hll_tags():
    hll = HyperLogLog(p=10)
    exact = set()
    total = 0
    for bloque in pd.read_csv(
        RUTA_DATOS / "tags.csv",
        usecols=["tag"],
        dtype={"tag": str},
        keep_default_na=False,
        chunksize=BLOQUE,
    ):
        for tag in bloque["tag"]:
            norm = normalizar_tag(tag)
            if not norm:
                continue
            total += 1
            exact.add(norm)
            hll.add_bytes(norm.encode("utf-8"))
    return "Tags normalizados distintos", len(exact), hll.count(), total


def hll_ratings_col(col, nombre, dtype=np.int32):
    hll = HyperLogLog(p=10)
    exact = set()
    total = 0
    for bloque in pd.read_csv(
        RUTA_DATOS / "ratings.csv",
        usecols=[col],
        dtype={col: dtype},
        chunksize=BLOQUE,
    ):
        vals = bloque[col].to_numpy()
        total += int(vals.shape[0])
        # actualizar exacto y hll
        for v in np.unique(vals):
            iv = int(v)
            if iv not in exact:
                exact.add(iv)
            # HLL debe ver cada aparición? no: cardinalidad de elementos distintos;
            # añadir repetidos no cambia HLL, pero es barato omitir uniques solo para hll.
        # añadir todos los valores (HLL es idempotente) — más simple y seguro
        # pero para velocidad añadimos por valor único del bloque
        for v in pd.unique(bloque[col]):
            hll.add_bytes(str(int(v)).encode("utf-8"))
    return nombre, len(exact), hll.count(), total


def tabla_hll():
    print("1. HyperLogLog (m=1024, p=10, 6 bits por registro)...")
    filas = []
    nombre, exacto, estimado, total = hll_tags()
    err = abs(estimado - exacto) / exacto * 100.0
    filas.append((nombre, str(exacto), f"{estimado:.0f}", f"{err:.4f}"))
    print(f"   {nombre}: exacto={exacto} estimado={estimado:.0f} error={err:.4f}% (filas={total})")

    for col, nombre in [("userId", "Usuarios distintos en ratings"), ("movieId", "Películas distintas en ratings")]:
        nombre, exacto, estimado, total = hll_ratings_col(col, nombre)
        err = abs(estimado - exacto) / exacto * 100.0
        filas.append((nombre, str(exacto), f"{estimado:.0f}", f"{err:.4f}"))
        print(f"   {nombre}: exacto={exacto} estimado={estimado:.0f} error={err:.4f}% (filas={total})")

    guardar_tabla(
        filas,
        "tabla_hll",
        ["Conjunto", "Exacto", "Estimado (HLL)", "Error relativo (%)"],
        "Estimación de cardinalidades con HyperLogLog (m=1024 registros, 6 bits; 768 bytes).",
        "tab:hll",
    )
    return filas


# ---------------------------------------------------------------------------
# Intervalos de confianza (Hoeffding) y cota de Chernoff
# ---------------------------------------------------------------------------
def metricas_por_usuario(n_usuarios=25):
    print("2. Métricas por usuario para intervalos de confianza...")
    _, id_a_idx, movie_vectors, popcounts, num_movies = ev.cargar()
    usuarios, popularidad = ev.muestrear_usuarios("ml-32m/ratings.csv", id_a_idx)
    total_ratings = sum(popularidad.values())
    rng = np.random.default_rng(SEED)

    items = list(usuarios.items())[:n_usuarios]
    precisiones, recalls, ndcgs = [], [], []
    for uid, (ti, tr, _, _, relevantes) in items:
        perfil, vistas = ev.construir_perfil(ti, tr, movie_vectors, num_movies)
        dist = ev.distancias(movie_vectors, perfil)
        cand = ev.candidatos(dist, vistas, popcounts)
        sel = cand[ev.SLICE_START:ev.TOP_K]
        probs = ev.softmax_con_temperatura(dist[sel], ev.TEMPERATURE)
        recs = ev.muestrear(sel, probs, rng)
        m = ev.evaluar_recs(recs, relevantes, popularidad, total_ratings, movie_vectors)
        precisiones.append(m["precision"])
        recalls.append(m["recall"])
        ndcgs.append(m["ndcg"])
    return np.array(precisiones), np.array(recalls), np.array(ndcgs), len(items)


def hoeffding_interval(valores, confianza=0.95):
    # valores en [0,1], Hoeffding: P(|mean-mu| >= eps) <= 2 exp(-2 n eps^2)
    n = len(valores)
    media = float(np.mean(valores))
    alpha = 1.0 - confianza
    eps = math.sqrt(math.log(2.0 / alpha) / (2.0 * n))
    return media, max(0.0, media - eps), min(1.0, media + eps), eps


def tabla_intervalos():
    precisiones, recalls, ndcgs, n = metricas_por_usuario(n_usuarios=25)
    filas = []
    for nombre, vals in [("P@20", precisiones), ("R@20", recalls), ("nDCG@20", ndcgs)]:
        media, lo, hi, eps = hoeffding_interval(vals, 0.95)
        filas.append((nombre, f"{media*100:.2f}%", f"{lo*100:.2f}%", f"{hi*100:.2f}%",
                      f"Hoeffding 95% (n={n}, eps={eps*100:.2f} pp)"))
        print(f"   {nombre}: media={media*100:.2f}% IC95%=[{lo*100:.2f}%, {hi*100:.2f}%] eps={eps*100:.2f}pp")

    # Chernoff para ocupación del espacio de hash
    k = 131620
    d = 65536
    mu = d * (1.0 - (1.0 - 1.0 / d) ** k)  # bits ocupados esperados
    for delta in (0.01, 0.05):
        # P(|X-mu| >= delta*mu) <= 2 exp(-delta^2 * mu / 3)
        cota = 2.0 * math.exp(-(delta * delta) * mu / 3.0)
        filas.append((f"Ocupación hash (delta={delta:.0%})",
                      f"{mu:.1f} bits",
                      f"{mu*(1-delta):.1f}",
                      f"{mu*(1+delta):.1f}",
                      f"Chernoff: P(desvío>={delta:.0%}) <= {cota:.3e}"))
        print(f"   Chernoff ocupación delta={delta:.0%}: mu={mu:.1f} cota={cota:.3e}")

    # También guardar cota clásica de colisión por etiqueta (Markov/Chernoff contexto)
    # pero la tabla debe ser clara; usamos columnas genéricas.
    guardar_tabla(
        filas,
        "tabla_intervalos",
        ["Métrica / cota", "Media / mu", "Límite inferior", "Límite superior", "Método"],
        "Intervalos de confianza de Hoeffding (95%) para métricas por usuario y cotas de Chernoff para la ocupación del espacio de hash.",
        "tab:intervalos",
    )

    # figura
    nombres = ["P@20", "R@20", "nDCG@20"]
    medias = [float(np.mean(precisiones)) * 100, float(np.mean(recalls)) * 100, float(np.mean(ndcgs)) * 100]
    errs = []
    for vals in [precisiones, recalls, ndcgs]:
        _, lo, hi, _ = hoeffding_interval(vals, 0.95)
        m = float(np.mean(vals)) * 100
        errs.append([m - lo * 100, hi * 100 - m])
    errs = np.array(errs).T
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    x = np.arange(len(nombres))
    ax.bar(x, medias, yerr=errs, capsize=6, color=["#4C78A8", "#72B7B2", "#F58518"], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(nombres)
    ax.set_ylabel("Valor (%)")
    ax.set_title("Métricas por usuario con IC de Hoeffding (95%, n=25)")
    ax.grid(alpha=0.3, axis="y")
    guardar_figura(fig, "intervalos_confianza")

    return filas


def main():
    tabla_hll()
    tabla_intervalos()
    print("\nArchivos generados en resultados_final/:")
    for nombre in [
        "tabla_hll.csv", "tabla_hll.md", "tabla_hll.tex",
        "tabla_intervalos.csv", "tabla_intervalos.md", "tabla_intervalos.tex",
        "intervalos_confianza.png",
    ]:
        p = Path("resultados_final") / nombre
        print(f"  - {p} ({'ok' if p.exists() else 'FALTA'})")


if __name__ == "__main__":
    main()
