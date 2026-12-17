# Sistema de recomendación de películas (feature hashing + Hamming)

Sistema de recomendación de contenido basado en los tags y ratings de MovieLens 32M. Cada película se codifica como un vector binario de $2^{16}$ bits con feature hashing (MurmurHash3) y el perfil del usuario se compara por distancia de Hamming. El muestreo probabilista sobre el top-30 aporta diversidad; los hiperparámetros fueron sintonizados empíricamente.

**Entregables finales:** `doc/informe_final.pdf` (11 páginas) y `doc/presentacion_final.pdf` (14 láminas). Instrucciones de compilación, ejemplos y conjunto de datos de prueba en `readme.txt`.

## Arquitectura

```
CSV (MovieLens) → ETL C++ → artifacts/ → motor C++/OpenMP → serve.py → recomendación
```

- `engine_cpp/etl.cpp`: normaliza tags, hashea a bits, precalcula popcounts y escribe los artefactos.
- `engine_cpp/hamming_engine.cpp`: ponderación $w(r)$ sintonizada, perfil binario, Hamming paralelo con top-30 por hilo, score híbrido $\mathrm{Sim}_H + \lambda\,\mathrm{popnorm}$ con $\lambda=0.02$, softmax a temperatura $T=5\cdot10^{-4}$ y muestreo sin reemplazo.
- `engine_cpp/hamming_engine_naive.cpp`: versión de referencia (sin optimizaciones) para medir speedup.
- `serve.py`: orquestador con `np.memmap`, normalización de popularidad e interfaz interactiva.

## Datos

Descargar MovieLens 32M desde <https://files.grouplens.org/datasets/movielens/ml-32m.zip> y dejar `movies.csv`, `tags.csv` y `ratings.csv` en `ml-32m/` (también se acepta el layout anidado del zip). El directorio está ignorado por Git.

Para probar sin descargar el dataset completo: `datos_prueba/` contiene 150 películas, 490 tags y 500 calificaciones de 20 usuarios (ver `make run_test`).

## Ejecución

Desde la raíz del proyecto:

```bash
make build          # compila libhamming.so y ejecuta el ETL
make run            # recomendador interactivo (ingresar un userId)
make run_test       # ídem sobre datos_prueba/ con artifacts_prueba/
make sintonizar     # barrido de hiperparámetros → resultados_final/
make mejoras        # LSH, Count-Min, bandits, HyperLogLog y cotas del curso
make popularidad    # barrido y validación de lambda (popularidad en el ranking)
make evaluacion     # calidad, diversidad y ablaciones → resultados_final/
make escalabilidad  # latencia vs. catálogo, historial e hilos
make speedup        # comparación contra el motor de referencia
make informe_final presentacion_final   # regenera los PDF finales
```

Experimentos del avance: `make analisis`, `make benchmark`, `make sensibilidad`, `make velocidad`, `make informe`, `make presentacion`. `make avance` ejecuta todos los del avance; `make final` ejecuta los de la entrega final.

Requisitos: Python 3 con numpy, pandas, matplotlib y scipy; g++ con OpenMP; pdflatex para los PDF.

## Resultados principales

- 32 000 204 calificaciones, 131 620 tags normalizados, 51 323 películas con tags.
- $d=2^{16}$: ocupación 86.52% (teórica 86.58%), pérdida media por colisión 0.019% por película.
- Memoria: 684.26 MiB de códigos binarios vs. 19.79 MiB con vocabulario explícito; el costo del hashing es independiente de $V$ y los vectores se consultan con `np.memmap`.
- Calidad (split temporal, 117 usuarios), configuración de contenido sintonizada: P@20 3.12% vs. 0.17% aleatorio; el baseline popular alcanza 6.67% (sesgo de popularidad). El híbrido con término de popularidad ($\lambda=0.02$) sube a P@20 6.92% y nDCG@20 9.38%, superando al baseline popular (6.67% / 8.89%) con mayor novedad y cobertura, a costa de la cobertura del sistema de contenido puro (1.14% → 0.28%). Validación en muestra independiente: P@20 3.54% → 7.04%, nDCG 5.17% → 9.89%.
- Desempeño: ~30 ms mediana en el catálogo completo; 3.33× de aceleración sobre la versión de referencia con el mismo top-20.

La discusión crítica de estas compensaciones está en `informe_final.pdf`.

## Estructura

- `serve.py`: recomendador interactivo (punto de entrada).
- `avance_utils.py`: normalización compartida y generación de tablas/figuras.
- `l2h_hash.py`: hashing aprendido (PCAH/ITQ) para la rama L2H.
- `engine_cpp/`: motor C++/OpenMP y ETL.
- `scripts/`: experimentos y benchmarks (avance, final y L2H).
- `doc/`: informe/presentaciones LaTeX y PDFs generados.
- `resultados_avance/`, `resultados_final/`, `resultados_l2h/`: tablas (CSV/Markdown/LaTeX) y figuras generadas.
- Repositorio: <https://github.com/Falling-Bridge/Sistema_de_recomendacion_de_peliculas>
