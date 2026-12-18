# Validación sólida (hold-out)

Protocolo:
- Popularidad global calculada desde `ratings.csv` completo (32M).
- T fijo a priori: T=0.0005 (valor del proyecto). Solo se sintoniza λ.
- Split fijo de usuarios: 200 validación / 296 test (seed 99), disjuntos.
- Tuning de λ en validación (criterio NDCG@20); reporte una sola vez en test.
- Métricas: P@20, R@20, HR@20, NDCG@20, diversidad, cobertura.

## Tuning (validación, 200 usuarios, T=0.0005 fijo)
Mejor config por NDCG: λ=0.1 para 65k/512/256.

## Test (296 usuarios, hold-out)

| Configuración | λ | T | P@20 | R@20 | HR@20 | NDCG@20 | Div | Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MurmurHash 65k original | 0.02 | 0.0005 | 4.76% | 5.49% | 47.64% | 7.06% | 1.52% | 0.87% |
| MurmurHash 65k (λ tuned) | 0.10 | 0.0005 | 5.73% | 6.47% | 52.36% | 8.39% | 1.45% | 0.49% |
| PCAH 256 L2H (λ tuned) | 0.10 | 0.0005 | 3.55% | 3.76% | 42.91% | 4.41% | 40.96% | 0.79% |
| PCAH 512 L2H (λ tuned) | 0.10 | 0.0005 | 4.73% | 5.27% | 48.99% | 6.02% | 43.71% | 0.70% |

Lectura: con T fijo (sin sintonizar T), PCAH 512 queda muy cerca del baseline original en P@20/HR (4.73/48.99 vs 4.76/47.64) con mucha más diversidad (43.7% vs 1.5%) y 124× menos memoria, aunque debajo en NDCG. El 65k con mismo ajuste de λ mejora más. La temperatura no se sintonizó para evitar sobreajuste.
