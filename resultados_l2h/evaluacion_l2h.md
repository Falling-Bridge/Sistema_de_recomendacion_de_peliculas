# Evaluación end-to-end L2H vs baseline

Métricas paper Sec. 4.1: Recall@20, NDCG@20, HR@20. Adicionales: P@20, diversidad, novedad, cobertura.

Protocolo: split temporal 80/20, relevante si rating>=4.0, n=496 usuarios (seed=42).

| Configuración | bits | λ | P@20 | R@20 | HR@20 | NDCG@20 | Div | Nov | Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MurmurHash 65536 (baseline) | 65536 | 0.02 | 5.00% | 5.82% | 48.19% | 7.35% | 1.51% | 10.04 | 0.80% |
| PCAH 256 + pop (L2H) | 256 | 0.02 | 1.85% | 2.25% | 28.43% | 2.57% | 40.79% | 9.28 | 1.59% |
| PCAH 512 + pop (L2H) | 512 | 0.02 | 2.75% | 3.23% | 36.09% | 3.97% | 43.65% | 10.23 | 1.45% |
| PCAH 256 solo contenido (L2H) | 256 | 0.0 | 0.75% | 0.92% | 12.90% | 0.97% | 39.38% | 5.59 | 1.85% |
| PCAH 512 solo contenido (L2H) | 512 | 0.0 | 0.78% | 1.00% | 13.31% | 1.31% | 43.73% | 6.11 | 1.76% |
