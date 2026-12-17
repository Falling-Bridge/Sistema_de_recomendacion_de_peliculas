# Comparación L2H vs baseline (MurmurHash)

Paper: Luo et al., *Learning to Hash for Recommendation: A Survey*, arXiv:2412.03875.

Datos: `ml-32m` | vocab=57197 | movies_con_tags=51055 | queries=200 | min_df=2 | ITQ iters=50

Métrica: recall@k (vecinos por Hamming en códigos vs. top-k por coseno TF-IDF).

| Método | n_bits | build(s) | densidad | recall@10 | recall@20 | recall@50 |
|---|---|---|---|---|---|---|
| MurmurHash (baseline) | 64 | 29.15 | 0.1002 | 0.0325 | 0.0367 | 0.0409 |
| PCAH (L2H two-stage) | 64 | 15.14 | 0.5029 | 0.1315 | 0.1483 | 0.1611 |
| ITQ (L2H two-stage) | 64 | 28.42 | 0.5011 | 0.0545 | 0.0793 | 0.1004 |
| MurmurHash (baseline) | 128 | 27.17 | 0.0625 | 0.0485 | 0.0645 | 0.0761 |
| PCAH (L2H two-stage) | 128 | 57.53 | 0.5152 | 0.1630 | 0.1830 | 0.2095 |
| ITQ (L2H two-stage) | 128 | 88.01 | 0.4946 | 0.0955 | 0.1182 | 0.1652 |
| MurmurHash (baseline) | 256 | 29.53 | 0.0369 | 0.0775 | 0.0900 | 0.1105 |
| PCAH (L2H two-stage) | 256 | 127.33 | 0.5057 | 0.2115 | 0.2387 | 0.2670 |
| ITQ (L2H two-stage) | 256 | 199.12 | 0.5242 | 0.1300 | 0.1663 | 0.2330 |
| MurmurHash (baseline) | 512 | 26.49 | 0.0207 | 0.1000 | 0.1218 | 0.1391 |
| PCAH (L2H two-stage) | 512 | 372.20 | 0.5039 | 0.2750 | 0.2958 | 0.3328 |
| ITQ (L2H two-stage) | 512 | 640.97 | 0.4927 | 0.2320 | 0.2760 | 0.3602 |
