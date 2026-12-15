**Latencia de la versión optimizada frente a la referencia (mismo top-20). Top-20 idéntico: sí.**

| Motor | Mediana (ms) | p95 (ms) | Speedup |
| --- | --- | --- | --- |
| Referencia (naive, 1 hilo) | 99.02 | 123.34 | 1.00x |
| Optimizada (top-K + OpenMP) | 29.75 | 48.64 | 3.33x |
