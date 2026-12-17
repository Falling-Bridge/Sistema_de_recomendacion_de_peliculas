"""Aprendizaje de funciones hash (L2H) para el recomendador de películas.

Reemplaza el feature hashing data-independiente (MurmurHash3) por una función
hash aprendida desde los datos de tags, siguiendo la familia de métodos de
"Learning to Hash" (L2H) descrita en:

  Fangyuan Luo et al., "Learning to Hash for Recommendation: A Survey",
  arXiv:2412.03875, 2024/2025. https://arxiv.org/abs/2412.03875

En la taxonomía del paper, este módulo implementa una estrategia de dos etapas
(two-stage HashRec / relaxation + quantization, Sec. 3.2.1):
  1) Relajación: se aprende una proyección continua de baja dimensión desde la
     matriz película-tag (TF-IDF normalizada) mediante SVD truncado (PCA).
  2) Cuantización: se obtiene el código binario con dos métodos:
       - PCAH  : cuantización por signo (baseline de cuantización directa).
       - ITQ   : Iterative Quantization (Gong & Lazebnik, CVPR 2011), que
                 aprende una rotación R que minimiza la pérdida de cuantización
                 Q(B,V) = ||B - V R||_F^2. Es el método recomendado.

La función hash aprendida queda parametrizada por (mu, W, R):
    b(x) = sign((f(x) - mu) W R)  en {0,1}^k
donde f(x) es el vector TF-IDF de tags de la película, W son los componentes
principales y R la rotación ITQ. A diferencia de MurmurHash3, esta función se
aprende del corpus y preserva similitud semántica entre películas.

Uso:
    python3 l2h_hash.py --data ml-32m --out artifacts_l2h --bits 256 --method itq
    python3 l2h_hash.py --data datos_prueba --out artifacts_l2h_prueba --bits 64
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import time
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


# ------------------------- utilidades de datos -------------------------

def normalizar_tag(tag: str) -> str:
    """Misma normalización que el ETL C++: minúsculas y espacios colapsados."""
    return " ".join(tag.lower().strip().split())


def leer_catalogo(data_dir: str):
    """Lee movies.csv y devuelve (movie_ids, titles, id_to_idx)."""
    movie_ids = []
    titles = []
    id_to_idx = {}
    with open(os.path.join(data_dir, "movies.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = int(row["movieId"])
            id_to_idx[mid] = len(movie_ids)
            movie_ids.append(mid)
            titles.append(row["title"])
    return np.array(movie_ids, dtype=np.uint32), titles, id_to_idx


def construir_matriz_tags(data_dir: str, id_to_idx: dict, min_df: int = 2):
    """Construye matriz TF-IDF sparse (num_movies x vocab) desde tags.csv.

    Solo incluye tags normalizados no vacíos que aparecen en al menos min_df
    películas (reduce ruido/typos) y que pertenecen a películas del catálogo.
    """
    # Conteo por (película, tag) y document frequency por tag.
    movie_tag_counts: dict[int, Counter] = {}
    df: Counter = Counter()
    n_rows = 0

    with open(os.path.join(data_dir, "tags.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = int(row["movieId"])
            idx = id_to_idx.get(mid)
            if idx is None:
                continue
            tag = normalizar_tag(row.get("tag", ""))
            if not tag:
                continue
            bucket = movie_tag_counts.setdefault(idx, Counter())
            if bucket[tag] == 0:
                df[tag] += 1
            bucket[tag] += 1
            n_rows += 1

    vocab = sorted([t for t, c in df.items() if c >= min_df])
    tag_to_col = {t: j for j, t in enumerate(vocab)}

    rows, cols, vals = [], [], []
    for idx, counts in movie_tag_counts.items():
        for tag, tf in counts.items():
            j = tag_to_col.get(tag)
            if j is None:
                continue
            # TF-IDF suave: tf * log(N / df)
            idf = np.log((len(id_to_idx) + 1) / (df[tag] + 1)) + 1.0
            rows.append(idx)
            cols.append(j)
            vals.append(float(tf) * float(idf))

    n_movies = len(id_to_idx)
    X = csr_matrix((vals, (rows, cols)), shape=(n_movies, len(vocab)), dtype=np.float32)

    # Normalizar L2 por película para que la similitud coseno sea estable.
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A1
    norms[norms == 0] = 1.0
    X = X.multiply(1.0 / norms[:, None]).tocsr()

    info = {
        "tags_rows": n_rows,
        "vocab_size": len(vocab),
        "movies_with_tags": int((np.diff(X.indptr) > 0).sum()),
        "min_df": min_df,
    }
    return X, vocab, info


# ------------------------- métodos L2H -------------------------

def aprender_pca(X: csr_matrix, n_bits: int):
    """Relajación (etapa 1): proyección PCA aprendida desde datos.

    Devuelve (mu, W, V) donde mu es la media, W (vocab x n_bits) son los
    componentes principales y V (n_movies x n_bits) son los códigos continuos.
    """
    n_movies, n_feats = X.shape
    if n_bits >= min(n_movies, n_feats):
        raise ValueError(
            f"n_bits={n_bits} debe ser menor que min(n_movies, n_feats)="
            f"{min(n_movies, n_feats)}"
        )

    # Media en espacio denso de dimensión n_feats (vocab es moderado).
    mu = np.asarray(X.mean(axis=0)).ravel().astype(np.float64)

    # SVD truncado sobre X centrada implícitamente: svds sobre X ya es efectivo
    # para TF-IDF normalizada; centramos explícitamente para PCA real.
    # Para eficiencia, trabajamos con X densa centrada por bloques si cabe, o
    # con la formulación de covarianza en espacio de bits (pequeño).
    # Aquí usamos svds sobre la matriz centrada mediante LinearOperator-like
    # truco: calculamos V = (X - mu) W directamente vía eigen de covarianza
    # en el espacio reducido cuando n_feats es grande.
    # Estrategia práctica: SVD sobre X (sin centrar) como relajación (PCAH/LSI),
    # que es estándar en L2H de texto y estable para matrices sparse.
    u, s, vt = svds(X.astype(np.float64), k=n_bits)  # componentes principales top-k
    order = np.argsort(-s)
    s = s[order]
    vt = vt[order]
    u = u[:, order]

    W = vt.T.astype(np.float32)                 # (vocab, n_bits)
    V = (u * s).astype(np.float32)              # (n_movies, n_bits) códigos continuos
    # Recalcular V como X @ W para consistencia numérica (incluye centrado leve).
    V = (X @ W).astype(np.float32)
    # Centrar V para ITQ/PCAH (media cero por bit).
    mu_v = V.mean(axis=0, keepdims=True)
    V = V - mu_v
    return mu.astype(np.float32), W, V, mu_v.astype(np.float32)


def cuantizar_signo(V: np.ndarray) -> np.ndarray:
    """PCAH: cuantización directa por signo (two-stage, quantization)."""
    return (V >= 0).astype(np.uint8)


def itq(V: np.ndarray, n_iter: int = 50, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """ITQ: aprende rotación R que minimiza la pérdida de cuantización.

    Optimiza: min_{B,R} ||B - V R||_F^2  s.t. B in {-1,+1}^{n x k}, R^T R = I.
    Alterna: (1) fijar R -> B = sign(VR); (2) fijar B -> R por SVD de B^T V.
    Devuelve (B, R) con B en {0,1}.
    """
    rng = np.random.default_rng(seed)
    n, k = V.shape
    # Rotación inicial ortogonal aleatoria.
    Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
    R = Q.astype(np.float64)

    V64 = V.astype(np.float64)
    B = np.zeros((n, k), dtype=np.float64)

    for _ in range(n_iter):
        # Paso 1: fijar R, actualizar B.
        Vr = V64 @ R
        B_new = np.ones_like(Vr)
        B_new[Vr < 0] = -1.0

        # Paso 2: fijar B, actualizar R (problema de Orthogonal Procrustes).
        U, _, Vt = np.linalg.svd(B_new.T @ V64)
        R = (U @ Vt).T

        B = B_new

    # Código binario final {0,1}.
    Vr = V64 @ R
    bits = (Vr >= 0).astype(np.uint8)
    return bits, R.astype(np.float32)


def empaquetar_bits(bits: np.ndarray) -> np.ndarray:
    """Empaqueta bits {0,1} (n_movies, n_bits) a uint64 words (n_movies, n_words)."""
    n_movies, n_bits = bits.shape
    assert n_bits % 64 == 0  # el motor C++ opera sobre palabras de 64 bits
    n_words = n_bits // 64
    packed = np.zeros((n_movies, n_words), dtype=np.uint64)
    for w in range(n_words):
        block = bits[:, w * 64:(w + 1) * 64].astype(np.uint64)
        for b in range(64):
            packed[:, w] |= (block[:, b] << np.uint64(b))
    return packed


# ------------------------- exportación de artefactos -------------------------

def escribir_metadata(path: str, movie_ids: np.ndarray, titles: list[str], data_dir: str, id_to_idx: dict):
    """Escribe metadata.bin compatible con el formato bincode esperado por serve.py."""
    # Historiales por usuario desde ratings.csv
    user_ratings: dict[int, list[tuple[int, float]]] = {}
    with open(os.path.join(data_dir, "ratings.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = int(row["userId"])
            mid = int(row["movieId"])
            idx = id_to_idx.get(mid)
            if idx is None:
                continue
            rating = float(row["rating"])
            user_ratings.setdefault(uid, []).append((idx, rating))

    with open(path, "wb") as out:
        def w_u64(v):
            out.write(struct.pack("<Q", int(v)))
        def w_u32(v):
            out.write(struct.pack("<I", int(v)))
        def w_f32(v):
            out.write(struct.pack("<f", float(v)))

        # 1. idx_to_movie_id: Vec<u32>
        w_u64(len(movie_ids))
        out.write(movie_ids.astype("<u4").tobytes())

        # 2. movie_titles: Vec<String>
        w_u64(len(titles))
        for t in titles:
            b = t.encode("utf-8")
            w_u64(len(b))
            out.write(b)

        # 3. user_ratings: HashMap<u32, Vec<(u32,f32)>>
        w_u64(len(user_ratings))
        for uid, hist in user_ratings.items():
            w_u32(uid)
            w_u64(len(hist))
            for idx, rating in hist:
                w_u32(idx)
                w_f32(rating)


def guardar_artefactos(out_dir: str, movie_ids, titles, bits, data_dir, id_to_idx, manifest):
    os.makedirs(out_dir, exist_ok=True)
    packed = empaquetar_bits(bits)
    popcounts = bits.sum(axis=1).astype(np.uint16)

    packed.tofile(os.path.join(out_dir, "movie_vectors.bin"))
    popcounts.tofile(os.path.join(out_dir, "movie_popcounts.bin"))
    escribir_metadata(os.path.join(out_dir, "metadata.bin"), movie_ids, titles, data_dir, id_to_idx)

    manifest = dict(manifest)
    manifest.update({
        "num_movies": int(bits.shape[0]),
        "num_bits": int(bits.shape[1]),
        "num_words": int(bits.shape[1] // 64),
        "format": "movie_vectors.bin: uint64[num_movies*num_words] little-endian; "
                  "movie_popcounts.bin: uint16[num_movies]; metadata.bin: bincode compatible",
    })
    with open(os.path.join(out_dir, "l2h_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return packed, popcounts


# ------------------------- evaluación rápida -------------------------

def evaluar_preservacion(X: csr_matrix, bits: np.ndarray, n_queries: int = 200, k: int = 20, seed: int = 0):
    """Mide qué tan bien los códigos binarios preservan vecinos del espacio original.

    Compara vecinos por coseno en TF-IDF (ground truth aproximado) vs vecinos por
    distancia de Hamming en códigos aprendidos. Reporta recall@k.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    # usar películas con tags
    valid = np.where(np.diff(X.indptr) > 0)[0]
    if len(valid) < n_queries + k + 1:
        n_queries = max(1, len(valid) // 4)
    queries = rng.choice(valid, size=min(n_queries, len(valid)), replace=False)

    packed = empaquetar_bits(bits)
    n_words = packed.shape[1]
    recalls = []
    for q in queries:
        # Ground truth: top-k por coseno en espacio TF-IDF.
        scores = (X @ X[q].T).toarray().ravel()
        scores[q] = -1
        gt = set(np.argpartition(-scores, k)[:k])

        # Hamming en códigos aprendidos.
        dist = np.zeros(n, dtype=np.uint32)
        qv = packed[q]
        for w in range(n_words):
            # popcount por xor
            x = np.bitwise_xor(packed[:, w], qv[w])
            # popcount via unpacking nibble-wise
            dist += np.unpackbits(x.view(np.uint8)).reshape(n, 64).sum(axis=1).astype(np.uint32)
        dist[q] = 2**31
        pred = set(np.argpartition(dist, k)[:k])
        recalls.append(len(gt & pred) / k)
    return float(np.mean(recalls)), float(np.std(recalls))


# ------------------------- CLI -------------------------

def main():
    ap = argparse.ArgumentParser(description="Aprende función hash L2H (PCAH/ITQ) para películas.")
    ap.add_argument("--data", default="ml-32m", help="Directorio con movies.csv/tags.csv/ratings.csv")
    ap.add_argument("--out", default="artifacts_l2h", help="Directorio de salida para artefactos")
    ap.add_argument("--bits", type=int, default=256, help="Número de bits del código (múltiplo de 64)")
    ap.add_argument("--method", choices=["itq", "pcah"], default="itq", help="Método de cuantización L2H")
    ap.add_argument("--min-df", type=int, default=2, help="Frecuencia mínima de tag (document frequency)")
    ap.add_argument("--itq-iters", type=int, default=50, help="Iteraciones de ITQ")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-queries", type=int, default=200, help="Consultas para recall@20")
    args = ap.parse_args()

    if args.bits % 64 != 0 or args.bits <= 0:
        raise SystemExit("--bits debe ser un múltiplo positivo de 64")

    t0 = time.time()
    print(f"[1/5] Leyendo catálogo desde {args.data} ...")
    movie_ids, titles, id_to_idx = leer_catalogo(args.data)
    print(f"      {len(movie_ids)} películas")

    print(f"[2/5] Construyendo matriz película-tag TF-IDF (min_df={args.min_df}) ...")
    X, vocab, info = construir_matriz_tags(args.data, id_to_idx, min_df=args.min_df)
    print(f"      vocab={info['vocab_size']} tags, movies_con_tags={info['movies_with_tags']}, "
          f"filas_tags={info['tags_rows']}")

    print(f"[3/5] Relajación L2H: PCA/SVD a {args.bits} dimensiones ...")
    mu, W, V, mu_v = aprender_pca(X, args.bits)
    print(f"      V shape={V.shape} (códigos continuos)")

    print(f"[4/5] Cuantización L2H: {args.method.upper()} ...")
    if args.method == "itq":
        bits, R = itq(V, n_iter=args.itq_iters, seed=args.seed)
        method_name = "ITQ (Iterative Quantization, rotación aprendida)"
    else:
        bits = cuantizar_signo(V)
        R = np.eye(args.bits, dtype=np.float32)
        method_name = "PCAH (cuantización por signo)"

    densidad = bits.mean()
    print(f"      densidad media de bits={densidad:.4f} (ideal ~0.5)")

    print(f"[5/5] Evaluando preservación de vecinos (recall@20) ...")
    recall, recall_std = evaluar_preservacion(X, bits, n_queries=args.eval_queries, k=20, seed=args.seed)
    print(f"      recall@20={recall:.4f} ± {recall_std:.4f}")

    manifest = {
        "paper": "Luo et al., Learning to Hash for Recommendation: A Survey, arXiv:2412.03875 (2024)",
        "taxonomy": "Two-stage HashRec: relaxation (PCA/SVD) + quantization",
        "method": args.method,
        "method_detail": method_name,
        "n_bits": args.bits,
        "min_df": args.min_df,
        "itq_iters": args.itq_iters if args.method == "itq" else None,
        "seed": args.seed,
        "data_dir": args.data,
        "vocab_size": info["vocab_size"],
        "movies_with_tags": info["movies_with_tags"],
        "mean_bit_density": float(densidad),
        "recall_at_20_vs_tfidf_cosine": float(recall),
        "recall_at_20_std": float(recall_std),
        "elapsed_seconds": round(time.time() - t0, 3),
    }

    print(f"Guardando artefactos en {args.out} ...")
    guardar_artefactos(args.out, movie_ids, titles, bits, args.data, id_to_idx, manifest)

    # Guardar modelo de la función hash aprendida (para hashear ítems nuevos).
    model_path = os.path.join(args.out, "l2h_model.npz")
    np.savez_compressed(
        model_path,
        mu=mu,
        W=W,
        R=R,
        mu_v=mu_v,
        vocab=np.array(vocab, dtype=object),
        method=np.array(args.method),
        n_bits=np.array(args.bits),
    )
    with open(os.path.join(args.out, "l2h_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Modelo guardado en {model_path}")
    print(f"Listo. Tiempo total: {manifest['elapsed_seconds']} s")
    print()
    print("Para usar con el motor C++ (misma interfaz, num_bits aprendido):")
    print(f"  HAMMING_LIB=./libhamming.so ARTIFACTS_DIR={args.out} NUM_BITS={args.bits} python3 serve.py")


if __name__ == "__main__":
    main()
