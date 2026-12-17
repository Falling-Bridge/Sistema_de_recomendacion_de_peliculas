"""Compara hashing data-independiente vs L2H aprendido (paper arXiv:2412.03875).

Mide qué tan bien preserva vecinos de contenido (TF-IDF coseno) cada método:
  - murmurhash (baseline actual, data-independiente)
  - pcah       (L2H two-stage: PCA + sign)
  - itq        (L2H two-stage: PCA + ITQ rotation)

Uso:
  python3 comparar_l2h.py --data datos_prueba --bits 64 --min-df 1
  python3 comparar_l2h.py --data ml-32m --bits 256
"""
from __future__ import annotations


import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import time

import numpy as np

from l2h_hash import (
    aprender_pca,
    construir_matriz_tags,
    cuantizar_signo,
    evaluar_preservacion,
    itq,
    leer_catalogo,
    normalizar_tag,
)


def murmur3_32(data: bytes, seed: int = 0) -> int:
    # Misma implementación que el ETL C++ (para comparación justa).
    c1 = 0xCC9E2D51
    c2 = 0x1B873593
    h1 = seed & 0xFFFFFFFF
    nblocks = len(data) // 4
    for i in range(nblocks):
        k1 = int.from_bytes(data[i * 4:(i + 1) * 4], "little")
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1
        h1 = ((h1 << 13) | (h1 >> 19)) & 0xFFFFFFFF
        h1 = (h1 * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail = data[nblocks * 4:]
    k1 = 0
    if len(tail) >= 3:
        k1 ^= tail[2] << 16
    if len(tail) >= 2:
        k1 ^= tail[1] << 8
    if len(tail) >= 1:
        k1 ^= tail[0]
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1
    h1 ^= len(data)
    h1 ^= h1 >> 16
    h1 = (h1 * 0x85EBCA6B) & 0xFFFFFFFF
    h1 ^= h1 >> 13
    h1 = (h1 * 0xC2B2AE35) & 0xFFFFFFFF
    h1 ^= h1 >> 16
    return h1 & 0xFFFFFFFF


def codigos_murmur(data_dir, id_to_idx, n_bits):
    """Baseline: feature hashing data-independiente (MurmurHash3) como el ETL."""
    import csv, os
    n_movies = len(id_to_idx)
    bits = np.zeros((n_movies, n_bits), dtype=np.uint8)
    with open(os.path.join(data_dir, "tags.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = int(row["movieId"])
            idx = id_to_idx.get(mid)
            if idx is None:
                continue
            tag = normalizar_tag(row.get("tag", ""))
            if not tag:
                continue
            h = murmur3_32(tag.encode("utf-8"), seed=0) % n_bits
            bits[idx, h] = 1
    return bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datos_prueba")
    ap.add_argument("--bits", type=int, default=256)
    ap.add_argument("--min-df", type=int, default=2)
    ap.add_argument("--itq-iters", type=int, default=50)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    movie_ids, titles, id_to_idx = leer_catalogo(args.data)
    X, vocab, info = construir_matriz_tags(args.data, id_to_idx, min_df=args.min_df)
    print(f"datos={args.data} peliculas={len(movie_ids)} vocab={info['vocab_size']} con_tags={info['movies_with_tags']} bits={args.bits}")

    resultados = []

    t0 = time.time()
    bits_m = codigos_murmur(args.data, id_to_idx, args.bits)
    t = time.time() - t0
    r, rs = evaluar_preservacion(X, bits_m, n_queries=args.queries, k=20, seed=args.seed)
    resultados.append(("murmurhash (baseline, data-independent)", t, bits_m.mean(), r, rs))

    t0 = time.time()
    mu, W, V, mu_v = aprender_pca(X, args.bits)
    bits_p = cuantizar_signo(V)
    t = time.time() - t0
    r, rs = evaluar_preservacion(X, bits_p, n_queries=args.queries, k=20, seed=args.seed)
    resultados.append(("PCAH (L2H two-stage: PCA+sign)", t, bits_p.mean(), r, rs))

    t0 = time.time()
    bits_i, R = itq(V, n_iter=args.itq_iters, seed=args.seed)
    t = time.time() - t0
    # tiempo ITQ es sobre V ya calculado; para comparación justa sumamos PCA
    # pero PCA es compartida; reportamos tiempo de cuantización ITQ.
    r, rs = evaluar_preservacion(X, bits_i, n_queries=args.queries, k=20, seed=args.seed)
    resultados.append(("ITQ (L2H two-stage: PCA+ITQ rotation)", t, bits_i.mean(), r, rs))

    print()
    print(f"{'metodo':45s} {'tiempo_s':>10s} {'densidad':>10s} {'recall@20':>12s}")
    for name, t, dens, rec, recs in resultados:
        print(f"{name:45s} {t:10.3f} {dens:10.4f} {rec:8.4f}±{recs:.4f}")


if __name__ == "__main__":
    main()
