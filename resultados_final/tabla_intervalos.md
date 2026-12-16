**Intervalos de confianza de Hoeffding (95%, n=25) y cotas de Chernoff para la ocupación del espacio de hash.**

| Métrica | Media / mu | Límite inferior | Límite superior | Cota / método |
| --- | --- | --- | --- | --- |
| P@20 | 2.80% | 0.00% | 29.96% | Hoeffding 95% (n=25) |
| R@20 | 3.08% | 0.00% | 30.24% | Hoeffding 95% (n=25) |
| nDCG@20 | 4.36% | 0.00% | 31.52% | Hoeffding 95% (n=25) |
| Ocupación hash (delta=1%) | 56740.7 bits | 56173.3 | 57308.1 | Chernoff: cota <= 3.017e-01 |
| Ocupación hash (delta=5%) | 56740.7 bits | 53903.7 | 59577.8 | Chernoff: cota <= 5.833e-21 |
