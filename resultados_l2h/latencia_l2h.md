# Latencia de recomendación vs num_bits

Motor: `/tmp/libhamming_l2h.so` | num_movies=51055 | runs=100 (sintético, misma ruta de código).

| num_bits | words | median_ms | p95_ms | mean_ms | speedup vs 65536 |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 1.821 | 2.519 | 1.745 | 41.34x |
| 128 | 2 | 1.853 | 2.793 | 1.723 | 40.62x |
| 256 | 4 | 1.964 | 3.120 | 2.087 | 38.33x |
| 512 | 8 | 2.488 | 9.977 | 3.802 | 30.26x |
| 1024 | 16 | 6.669 | 13.923 | 7.541 | 11.29x |
| 65536 | 1024 | 75.287 | 101.701 | 76.357 | 1.00x |
