"""Benchmark de latencia de recomendación vs num_bits (L2H vs baseline 65536).

Mide el tiempo end-to-end de recommend_for_user_nb (acumular + binarizar +
scan Hamming + top-k + muestreo) con vectores sintéticos del mismo tamaño
que ml-32m (51055 películas con tags aprox). Aísla el efecto de num_bits.

Uso:
  g++ -O3 -march=native -fopenmp -shared -fPIC engine_cpp/hamming_engine.cpp -o libhamming.so
  python3 benchmark_latencia_l2h.py --lib ./libhamming.so --out resultados_l2h
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse, csv, json, os, time, ctypes
import numpy as np

def bench(lib_path, bits_list, num_movies=51055, num_watched=50, n_runs=200):
    lib = ctypes.CDLL(os.path.abspath(lib_path))
    lib.recommend_for_user_nb.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ctypes.c_float, ctypes.c_float, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.recommend_for_user_nb.restype = None

    rows = []
    base = None
    for num_bits in bits_list:
        num_words = num_bits // 64
        rng = np.random.default_rng(0)
        vectors = rng.integers(0, np.iinfo(np.uint64).max, size=(num_movies, num_words), dtype=np.uint64)
        popcounts = np.full(num_movies, max(1, int(num_bits * 0.1)), dtype=np.uint16)
        popularity = rng.random(num_movies).astype(np.float32)
        watched_idx = rng.choice(num_movies, size=num_watched, replace=False).astype(np.uint32)
        watched_rat = rng.choice(np.array([1.0,2.0,3.0,4.0,5.0], dtype=np.float32), size=num_watched).astype(np.float32)
        out_idx = np.zeros(20, dtype=np.uint32)
        out_dist = np.zeros(20, dtype=np.uint32)
        out_prob = np.zeros(20, dtype=np.float32)
        def ptr(a, t): return a.ctypes.data_as(ctypes.POINTER(t))
        args = [ptr(vectors,ctypes.c_uint64), ptr(popcounts,ctypes.c_uint16), ptr(popularity,ctypes.c_float),
                num_movies, ptr(watched_idx,ctypes.c_uint32), ptr(watched_rat,ctypes.c_float), num_watched,
                ctypes.c_float(0.0005*(65536/num_bits)), ctypes.c_float(0.02), ctypes.c_uint32(42),
                ptr(out_idx,ctypes.c_uint32), ptr(out_dist,ctypes.c_uint32), ptr(out_prob,ctypes.c_float),
                ctypes.c_size_t(num_bits)]
        for _ in range(10): lib.recommend_for_user_nb(*args)
        times=[]
        for _ in range(n_runs):
            t0=time.perf_counter(); lib.recommend_for_user_nb(*args); times.append((time.perf_counter()-t0)*1000)
        med = float(np.median(times)); p95=float(np.percentile(times,95)); mean=float(np.mean(times))
        if num_bits == 65536: base = med
        rows.append({"num_bits":num_bits,"num_words":num_words,"num_movies":num_movies,
                     "median_ms":med,"p95_ms":p95,"mean_ms":mean})
        print(f"bits={num_bits:>5} words={num_words:>4} median={med:8.3f} ms  p95={p95:8.3f} ms  mean={mean:8.3f} ms")
    if base:
        for r in rows: r["speedup_vs_65536"] = base / r["median_ms"]
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="./libhamming.so")
    ap.add_argument("--out", default="resultados_l2h")
    ap.add_argument("--bits", default="64,128,256,512,1024,65536")
    ap.add_argument("--num-movies", type=int, default=51055)
    ap.add_argument("--runs", type=int, default=200)
    args = ap.parse_args()
    bits = [int(x) for x in args.bits.split(",")]
    rows = bench(args.lib, bits, num_movies=args.num_movies, n_runs=args.runs)
    os.makedirs(args.out, exist_ok=True)
    cols = ["num_bits","num_words","num_movies","median_ms","p95_ms","mean_ms","speedup_vs_65536"]
    with open(os.path.join(args.out,"latencia_l2h.csv"),"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); [w.writerow({c:r.get(c,"") for c in cols}) for r in rows]
    with open(os.path.join(args.out,"latencia_l2h.md"),"w",encoding="utf-8") as f:
        f.write("# Latencia de recomendación vs num_bits\n\n")
        f.write(f"Motor: `{args.lib}` | num_movies={args.num_movies} | runs={args.runs} (sintético, misma ruta de código).\n\n")
        f.write("| num_bits | words | median_ms | p95_ms | mean_ms | speedup vs 65536 |\n")
        f.write("|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            sp = f"{r.get('speedup_vs_65536',''):.2f}x" if r.get('speedup_vs_65536') else ""
            f.write(f"| {r['num_bits']} | {r['num_words']} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | {r['mean_ms']:.3f} | {sp} |\n")
    with open(os.path.join(args.out,"latencia_l2h.json"),"w",encoding="utf-8") as f:
        json.dump({"config":vars(args),"rows":rows},f,indent=2)
    print(f"Guardado en {args.out}/latencia_l2h.*")

if __name__ == "__main__":
    main()
