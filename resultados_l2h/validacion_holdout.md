# Validación sólida (hold-out)

Protocolo:
- Popularidad global calculada desde `ratings.csv` completo (32M).
- Split fijo de usuarios: 200 validación / 296 test (seed 99), disjuntos.
- Tuning de λ,T en validación; reporte una sola vez en test.
- Métricas: P@20, R@20, HR@20, NDCG@20, diversidad, cobertura.

## Tuning (validación, 200 usuarios)
Mejor config por NDCG: λ=0.1, T=0.000025 (Tscale=0.05) para 65k/512/256.

## Test (296 usuarios, hold-out)

| Configuración | λ | T | P@20 | R@20 | HR@20 | NDCG@20 | Div | Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MurmurHash 65k original | 0.02 | 0.0005 | 4.76% | 5.49% | 47.64% | 7.06% | 1.52% | 0.87% |
| MurmurHash 65k tuned | 0.10 | 0.000025 | 9.93% | 12.06% | 37.84% | 12.94% | 0.88% | 0.46% |
| PCAH 256 tuned (L2H) | 0.10 | 0.000025 | 4.43% | 5.30% | 32.09% | 5.59% | 32.04% | 0.53% |
| PCAH 512 tuned (L2H) | 0.10 | 0.000025 | 5.12% | 5.84% | 36.15% | 6.17% | 26.58% | 0.51% |

Lectura: con protocolo sólido, PCAH 512 queda cerca del baseline original en P@20 (5.12% vs 4.76%) pero debajo en HR/NDCG (6.17 vs 7.06), a cambio de mucha más diversidad (26.6% vs 1.5%) y 124× menos memoria/menor latencia. El 65k re-sintonizado maximiza P/NDCG pero reduce HR/diversidad. Los resultados varían según split; se reporta este protocolo para evitar sobreajuste de selección.
