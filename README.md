# Sistema_de_recomendacion_de_pel-culas
Se muestra un sistema de recomendación de contenido (películas en este caso) mediante el uso de los tags y los ratings que los usuarios le han dado a una película que han visto; con el fin de recomendar contenido similar. También se realiza un corte para no recomendar siempre las mismas 'n' películas

## Avance del proyecto

Esta entrega cubre sólo las actividades de avance de la propuesta inicial:

1. Análisis descriptivo de MovieLens 32M y extracción/limpieza de etiquetas (`analisis_datos.py`).
2. Pipeline de HashingVectorizer ($2^{16}$) sobre tags y cuantización binaria (`etl_rust/`).
3. Evaluación preliminar de colisiones y benchmarking de RAM (`benchmark_colisiones.py`).

El informe es `informe_avance.pdf` y la presentación `presentacion_avance.pdf`. Las tablas y figuras usadas por ambos se generan automáticamente en `resultados_avance/`.

## Datos

Descargar MovieLens 32M desde <https://files.grouplens.org/datasets/movielens/ml-32m.zip> y dejar los CSV en `ml-32m/` (movies.csv, tags.csv, ratings.csv), tal como los lee el ETL en Rust. También se acepta el layout anidado `ml-32m/ml-32m/` del zip original. El directorio está ignorado por Git.

## Ejecución de experimentos

Desde la raíz del proyecto:

```bash
make analisis     # estadísticas y limpieza de tags
make benchmark    # colisiones y memoria
make sensibilidad # justificación del valor de d
make build        # compila el motor y regenera los artefactos (incluye movie_popcounts.bin)
make velocidad    # latencia del motor (usa los artefactos ya generados)
make informe      # regenera informe_avance.pdf
make presentacion # regenera presentacion_avance.pdf
```

Opcionalmente, `make avance` ejecuta todos los pasos. Los scripts requieren Python 3 con numpy, pandas, matplotlib y scipy. Las calificaciones se procesan por bloques para no cargar los 32 millones de filas en memoria.

## Resultados del avance

- 32 000 204 calificaciones, 2 000 066 aplicaciones de etiquetas y 131 620 etiquetas distintas normalizadas.
- Con $d=2^{16}$: ocupación 86.5173% observada vs. 86.5794% teórica; pérdida media por colisión en vectores de película: 0.019%. La sensibilidad medida para $d=2^{18}\dots2^{13}$ está en `resultados_avance/tabla_sensibilidad`.
- Memoria: 684.26 MiB para los códigos binarios frente a 19.79 MiB del enfoque con vocabulario explícito. El costo del hashing es independiente del tamaño del vocabulario y los vectores se consultan con `np.memmap`. La temperatura se reescaló a $2\cdot10^{-4}$ para mantener $d\,T$ constante.

## Estructura

- `avance_utils.py`: normalización de tags compartida y escritura de tablas/figuras.
- `analisis_datos.py`, `benchmark_colisiones.py`, `sensibilidad_d.py` y `benchmark_velocidad.py`: experimentos y microbenchmark.
- `resultados_avance/`: tablas (CSV/Markdown/LaTeX) y figuras generadas.
- `etl_rust/`: ETL en Rust con MurmurHash3, empaquetado binario y `movie_popcounts.bin` precalculado.
- `engine_cpp/` y `serve.py`: motor y orquestador de la arquitectura general (entrega final). El motor usa una máscara plana de películas vistas, salta películas sin tags y mantiene un top-30 acotado por hilo.
