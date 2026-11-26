**Memoria de las representaciones sobre MovieLens 32M.**

| Representación | Memoria (MiB) | Escalabilidad |
| --- | --- | --- |
| Vocabulario explícito (diccionario) | 14.35 | O(V · longitud) |
| Matriz dispersa etiqueta–película (CSR) | 5.44 | O(nnz) |
| Total enfoque explícito | 19.79 | O(V + nnz) |
| Hashing binario $2^{16}$ (bits empaquetados) | 684.26 | O(M · d/8), independiente de V |
