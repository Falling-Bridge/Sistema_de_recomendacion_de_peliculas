# Evaluación end-to-end L2H vs baseline (re-sintonizado)

Métricas paper Sec. 4.1: Recall@20, NDCG@20, HR@20. Adicionales: P@20, diversidad, novedad, cobertura.

Protocolo: split temporal 80/20, relevante si rating>=4.0, n=496 usuarios (seed=42).
Sintonización: barrido de lambda y temperatura (Tscale) en muestra de 200 usuarios; validación en 496.

| Configuración | bits | λ | T | P@20 | R@20 | HR@20 | NDCG@20 | Div | Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MurmurHash + pop (baseline) | 65536 | 0.02 | 0.0005 | 5.00% | 5.82% | 48.19% | 7.35% | 1.51% | 0.80% |
| PCAH 256 + pop (L2H, tuned) | 256 | 0.10 | 0.00005 | 5.22% | 6.21% | 48.79% | 7.14% | 40.79% | 0.60% |
| PCAH 512 + pop (L2H, tuned) | 512 | 0.10 | 0.00005 | 6.83% | 8.53% | 53.83% | 8.86% | 41.65% | 0.48% |
| PCAH 256 + pop (L2H, λ=0.05) | 256 | 0.05 | 0.00005 | 3.73% | 4.25% | 42.94% | 5.29% | 40.70% | 0.94% |
| PCAH 512 + pop (L2H, λ=0.05) | 512 | 0.05 | 0.00005 | 5.40% | 6.70% | 50.60% | 7.41% | 42.81% | 0.78% |
