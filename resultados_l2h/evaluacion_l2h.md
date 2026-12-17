# Evaluación end-to-end L2H vs baseline

Métricas paper Sec. 4.1: Recall@20, NDCG@20, HR@20. Adicionales: P@20, diversidad, novedad, cobertura.

Protocolo: split temporal 80/20, relevante si rating>=4.0, n=496 usuarios (seed=42).

| Configuración | bits | λ | P@20 | R@20 | HR@20 | NDCG@20 | Div | Nov | Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MurmurHash 65536 (baseline) | 65536 | 0.02 | 6.76% | 7.68% | 56.65% | 9.19% | 1.06% | 9.04 | 0.38% |
| PCAH 256 + pop (L2H) | 256 | 0.02 | 0.28% | 0.44% | 4.64% | 0.41% | 39.49% | 4.74 | 1.56% |
| PCAH 512 + pop (L2H) | 512 | 0.02 | 0.65% | 0.94% | 11.69% | 1.23% | 46.45% | 6.36 | 1.40% |
| PCAH 256 solo contenido (L2H) | 256 | 0.0 | 0.21% | 0.31% | 3.83% | 0.27% | 38.99% | 3.57 | 1.65% |
| PCAH 512 solo contenido (L2H) | 512 | 0.0 | 0.26% | 0.43% | 5.04% | 0.42% | 46.16% | 3.26 | 1.55% |
