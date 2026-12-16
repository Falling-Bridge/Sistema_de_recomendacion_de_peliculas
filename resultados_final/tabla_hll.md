**Estimación de cardinalidades con HyperLogLog (m=1024 registros, 6 bits; 768 bytes).**

| Conjunto | Exacto | Estimado (HLL) | Error relativo (%) |
| --- | --- | --- | --- |
| Tags normalizados distintos | 131620 | 132723 | 0.8378 |
| Usuarios distintos en ratings | 200948 | 202612 | 0.8283 |
| Películas distintas en ratings | 84432 | 82764 | 1.9750 |
