# Validación hold-out (muestra independiente, seed 2025, 495 usuarios)

Sintonización previa en muestra distinta (200 usuarios, seed 42). Aquí se evalúa en hold-out.

| Configuración | λ | T | P@20 | R@20 | HR@20 | NDCG@20 | Div | Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MurmurHash 65536 (original) | 0.02 | 0.0005 | 5.21% | 6.75% | 50.51% | 8.29% | 1.50% | 0.85% |
| MurmurHash 65536 (tuned mismo scoring) | 0.10 | 0.00005 | 8.59% | 9.82% | 51.92% | 11.60% | 1.31% | 0.40% |
| PCAH 256 (tuned) | 0.10 | 0.00005 | 4.97% | 6.40% | 46.87% | 6.74% | 40.46% | 0.67% |
| PCAH 512 (tuned) | 0.10 | 0.00005 | 6.75% | 8.48% | 52.12% | 9.15% | 41.77% | 0.52% |

Lectura: en hold-out, PCAH 512 supera al baseline original (8.29→9.15 NDCG) y queda competitivo en HR, con mucha más diversidad y 124× menos memoria. Al re-sintonizar también el baseline 65k bajo el mismo scoring, 65k queda arriba (11.60 NDCG), lo que indica que la compacidad L2H tiene costo de calidad vs 65k cuando ambos se ajustan bien.
