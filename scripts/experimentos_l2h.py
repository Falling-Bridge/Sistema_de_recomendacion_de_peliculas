"""Experimentos exhaustivos L2H vs baseline (arXiv:2412.03875).

Compara MurmurHash (data-independent) vs PCAH vs ITQ en varios tamaños de
código, midiendo preservación de vecinos y costo.

Salida: resultados_l2h/ (csv + md + json)
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse, json, os, time
import numpy as np
from l2h_hash import (
    aprender_pca, construir_matriz_tags, cuantizar_signo, itq,
    leer_catalogo, normalizar_tag, empaquetar_bits,
)

def murmur3_32(data: bytes, seed: int = 0) -> int:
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


def recall_at_k(X, bits, queries, k):
    # Evalúa recall@k usando packed bits y popcount vectorizado.
    packed = empaquetar_bits(bits)
    n = packed.shape[0]
    n_words = packed.shape[1]
    recalls = []
    for q in queries:
        scores = (X @ X[q].T).toarray().ravel()
        scores[q] = -1
        kk = min(k, len(scores) - 1)
        gt = set(np.argpartition(-scores, kk)[:kk])
        dist = np.zeros(n, dtype=np.uint32)
        qv = packed[q]
        for w in range(n_words):
            x = np.bitwise_xor(packed[:, w], qv[w])
            dist += np.unpackbits(x.view(np.uint8)).reshape(n, 64).sum(axis=1).astype(np.uint32)
        dist[q] = 2**32 - 1
        pred = set(np.argpartition(dist, kk)[:kk])
        recalls.append(len(gt & pred) / kk)
    return float(np.mean(recalls)), float(np.std(recalls))


def ndcg_at_k(X, bits, queries, k):
    # NDCG@K (paper Eq. 32): usa relevancia binaria basada en vecinos reales (ground truth).
    packed = empaquetar_bits(bits)
    n = packed.shape[0]
    n_words = packed.shape[1]
    ndcgs = []
    for q in queries:
        scores = (X @ X[q].T).toarray().ravel()
        scores[q] = -1
        kk = min(k, len(scores) - 1)
        gt = set(np.argpartition(-scores, kk)[:kk])
        dist = np.zeros(n, dtype=np.uint32)
        qv = packed[q]
        for w in range(n_words):
            x = np.bitwise_xor(packed[:, w], qv[w])
            dist += np.unpackbits(x.view(np.uint8)).reshape(n, 64).sum(axis=1).astype(np.uint32)
        dist[q] = 2**32 - 1
        pred = np.argpartition(dist, kk)[:kk]
        # ordenar pred por distancia
        pred = pred[np.argsort(dist[pred])]
        dcg = 0.0
        for rank, item in enumerate(pred, start=1):
            rel = 1.0 if int(item) in gt else 0.0
            dcg += (2**rel - 1) / np.log2(rank + 1)
        idcg = sum(1.0 / np.log2(r + 1) for r in range(1, kk + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(ndcgs)), float(np.std(ndcgs))


def eval_method(name, X, bits, queries, ks):
    row = {"metodo": name, "n_bits": int(bits.shape[1]),
           "densidad_media": float(bits.mean()),
           "bits_encendidos_medio": float(bits.sum(axis=1).mean())}
    for k in ks:
        m, s = recall_at_k(X, bits, queries, k)
        row[f"recall@{k}"] = m
        row[f"recall@{k}_std"] = s
        n, ns = ndcg_at_k(X, bits, queries, k)
        row[f"ndcg@{k}"] = n
        row[f"ndcg@{k}_std"] = ns
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="ml-32m")
    ap.add_argument("--out", default="resultados_l2h")
    ap.add_argument("--bits", default="64,128,256,512,1024")
    ap.add_argument("--min-df", type=int, default=2)
    ap.add_argument("--itq-iters", type=int, default=50)
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bits_list = [int(x) for x in args.bits.split(",")]
    ks = [10, 20, 50]
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    print("[1] Cargando catálogo y matriz tag...")
    movie_ids, titles, id_to_idx = leer_catalogo(args.data)
    X, vocab, info = construir_matriz_tags(args.data, id_to_idx, min_df=args.min_df)
    print(f"    {info}")

    rng = np.random.default_rng(args.seed)
    valid = np.where(np.diff(X.indptr) > 0)[0]
    queries = rng.choice(valid, size=min(args.queries, len(valid)), replace=False)
    print(f"    queries={len(queries)} valid_movies={len(valid)}")

    rows = []
    done_bits = set()
    csv_path = os.path.join(args.out, "comparacion_l2h.csv")
    if os.path.exists(csv_path):
        import csv as _csv
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in _csv.DictReader(f):
                # restore types
                row = dict(r)
                for k in ["n_bits"]:
                    row[k] = int(row[k])
                for k in ["tiempo_build_s","densidad_media","bits_encendidos_medio","recall@10","recall@10_std","recall@20","recall@20_std","recall@50","recall@50_std"]:
                    row[k] = float(row[k])
                rows.append(row)
                done_bits.add(int(r["n_bits"]))
        print(f"    reanudando: bits ya calculados={sorted(done_bits)}")
    for n_bits in bits_list:
        if n_bits in done_bits:
            print(f"\n=== n_bits={n_bits} (ya calculado, saltando) ===")
            continue
        print(f"\n=== n_bits={n_bits} ===")
        # MurmurHash baseline
        t = time.time()
        bits_m = codigos_murmur(args.data, id_to_idx, n_bits)
        t_m = time.time() - t
        print(f"  murmurhash build={t_m:.2f}s density={bits_m.mean():.4f}")
        row = eval_method("MurmurHash (baseline)", X, bits_m, queries, ks)
        row["tiempo_build_s"] = round(t_m, 3)
        row["tipo"] = "data-independent"
        rows.append(row)
        print(f"    recall@10={row['recall@10']:.4f} recall@20={row['recall@20']:.4f} recall@50={row['recall@50']:.4f}")

        # PCAH + ITQ (comparten PCA)
        t = time.time()
        mu, W, V, mu_v = aprender_pca(X, n_bits)
        t_pca = time.time() - t
        print(f"  PCA/SVD fit={t_pca:.2f}s")

        t = time.time()
        bits_p = cuantizar_signo(V)
        t_pcah = t_pca + (time.time() - t)
        row = eval_method("PCAH (L2H two-stage)", X, bits_p, queries, ks)
        row["tiempo_build_s"] = round(t_pcah, 3)
        row["tipo"] = "L2H learned"
        rows.append(row)
        print(f"  PCAH  recall@10={row['recall@10']:.4f} recall@20={row['recall@20']:.4f} recall@50={row['recall@50']:.4f}")

        t = time.time()
        bits_i, R = itq(V, n_iter=args.itq_iters, seed=args.seed)
        t_itq = t_pca + (time.time() - t)
        row = eval_method("ITQ (L2H two-stage)", X, bits_i, queries, ks)
        row["tiempo_build_s"] = round(t_itq, 3)
        row["tipo"] = "L2H learned"
        rows.append(row)
        print(f"  ITQ   recall@10={row['recall@10']:.4f} recall@20={row['recall@20']:.4f} recall@50={row['recall@50']:.4f}")

        # liberar memoria
        del bits_m, bits_p, bits_i, V, W, R, mu, mu_v

        # Guardado incremental (por si se interrumpe)
        _guardar(args, info, rows, queries)

    # Guardar resultados
    _guardar(args, info, rows, queries, elapsed=time.time()-t0)


def _guardar(args, info, rows, queries, elapsed=None):
    import csv
    os.makedirs(args.out, exist_ok=True)
    cols = ["metodo","tipo","n_bits","tiempo_build_s","densidad_media","bits_encendidos_medio",
            "recall@10","recall@10_std","recall@20","recall@20_std","recall@50","recall@50_std",
            "ndcg@10","ndcg@10_std","ndcg@20","ndcg@20_std","ndcg@50","ndcg@50_std"]
    csv_path = os.path.join(args.out, "comparacion_l2h.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows: w.writerow({c: r.get(c, "") for c in cols})

    # Markdown
    md_path = os.path.join(args.out, "comparacion_l2h.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Comparación L2H vs baseline (MurmurHash)\n\n")
        f.write("Paper: Luo et al., *Learning to Hash for Recommendation: A Survey*, arXiv:2412.03875.\n\n")
        f.write(f"Datos: `{args.data}` | vocab={info['vocab_size']} | movies_con_tags={info['movies_with_tags']} | queries={len(queries)} | min_df={args.min_df} | ITQ iters={args.itq_iters}\n\n")
        f.write("Métrica: recall@k (vecinos por Hamming en códigos vs. top-k por coseno TF-IDF).\n\n")
        header = ["Método","n_bits","build(s)","densidad","recall@10","recall@20","recall@50"]
        f.write("| " + " | ".join(header) + " |\n")
        f.write("|" + "|".join(["---"]*len(header)) + "|\n")
        for r in rows:
            f.write(f"| {r['metodo']} | {r['n_bits']} | {r['tiempo_build_s']:.2f} | {r['densidad_media']:.4f} | {r['recall@10']:.4f} | {r['recall@20']:.4f} | {r['recall@50']:.4f} |\n")

    summary = {"config": vars(args), "data_info": info, "rows": rows}
    if elapsed is not None:
        summary["elapsed_seconds"] = round(elapsed, 2)
    with open(os.path.join(args.out, "comparacion_l2h.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if elapsed is not None:
        print(f"\nGuardado en {args.out}/ (csv, md, json) - tiempo total {elapsed:.1f}s")
    else:
        print(f"\nGuardado parcial en {args.out}/ ({len(rows)} filas)")

if __name__ == "__main__":
    main()
