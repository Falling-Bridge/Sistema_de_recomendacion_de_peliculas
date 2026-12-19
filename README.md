# Sistema de recomendación de películas (feature hashing + L2H)

Sistema de recomendación de contenido sobre MovieLens 32M. Las películas se representan a partir de sus tags y el perfil de un usuario se compara contra el catálogo para recomendar ítems relevantes.

El proyecto incluye dos formas de construir la representación binaria:

- **Baseline (feature hashing):** cada tag se normaliza y se proyecta con MurmurHash3 a un vector binario de $d=2^{16}$ bits. La similitud se calcula por distancia de Hamming en un motor C++/OpenMP.
- **Extensión L2H (Learning to Hash, propuesta):** la función hash se aprende desde la matriz TF-IDF película–tag (PCAH/ITQ, two-stage) siguiendo a Luo et al., *Learning to Hash for Recommendation: A Survey* (arXiv:2412.03875). Genera artefactos compatibles con el mismo motor/serving.

**Entregables finales:** [`doc/informe_final.pdf`](doc/informe_final.pdf) y [`doc/presentacion_final.pdf`](doc/presentacion_final.pdf).  
**Repositorio:** <https://github.com/Falling-Bridge/Sistema_de_recomendacion_de_peliculas>

## Arquitectura

```text
CSV (MovieLens) -> ETL C++ / l2h_hash.py -> artifacts/ -> motor C++/OpenMP -> serve.py -> recomendación
```

- `engine_cpp/etl.cpp`: normaliza tags, hashea a bits (MurmurHash3), precalcula popcounts y escribe artefactos binarios.
- `l2h_hash.py`: aprende códigos binarios (PCAH/ITQ) desde TF-IDF y exporta artefactos compatibles (`l2h_manifest.json`, vectores, popcounts, metadata).
- `engine_cpp/hamming_engine.cpp`: ponderación $w(r)$ sintonizada, perfil de usuario, Hamming paralelo con top-30 por hilo, score híbrido $\mathrm{Sim}_H + \lambda\,\mathrm{popnorm}$ ($\lambda=0.02$), softmax con temperatura $T=5\cdot10^{-4}$ y muestreo sin reemplazo. Soporta `num_bits` variable y scoring continuo por dot product para códigos densos (L2H).
- `engine_cpp/hamming_engine_naive.cpp`: versión de referencia (sin optimizaciones) para medir speedup.
- `serve.py`: orquestador con `np.memmap`, normalización de popularidad e interfaz interactiva. Usa `ARTIFACTS_DIR` y `NUM_BITS` (o `l2h_manifest.json`) para cargar artefactos.

## Datos

Descargar MovieLens 32M desde <https://files.grouplens.org/datasets/movielens/ml-32m.zip> y dejar `movies.csv`, `tags.csv` y `ratings.csv` en `ml-32m/` (también se acepta el layout anidado del zip). El directorio está ignorado por Git.

Para probar sin descargar el dataset completo, el repo incluye `datos_prueba/` (subconjunto real de MovieLens 32M):

- `datos_prueba/movies.csv`: 150 películas
- `datos_prueba/tags.csv`: 490 aplicaciones de etiquetas
- `datos_prueba/ratings.csv`: 500 calificaciones de 20 usuarios

## Requisitos

- Python 3 con `numpy`, `pandas`, `matplotlib` y `scipy`
- Compilador C++ con soporte OpenMP (`g++`)
- `pdflatex` para regenerar los PDF (opcional)

## Ejecución rápida (dataset de prueba)

```bash
make run_test
```

Esto compila el ETL, genera artefactos en `artifacts_prueba/` desde `datos_prueba/` y abre el recomendador. Ejemplo de usuario: `9085` (otros: `15875`, `39321`, `43703`, `75772`).

## Ejecución (dataset completo)

```bash
make build          # compila libhamming.so y ejecuta el ETL sobre ml-32m/
make run            # recomendador interactivo (ingresar un userId)
```

Equivalente manual:

```bash
g++ -O3 -march=native -fopenmp -shared -fPIC engine_cpp/hamming_engine.cpp -o libhamming.so
g++ -O3 -march=native -std=c++17 engine_cpp/etl.cpp -o etl
./etl
python3 serve.py
```

El ETL también acepta rutas por argumento:

```bash
./etl datos_prueba artifacts_prueba
ARTIFACTS_DIR=artifacts_prueba python3 serve.py
```

## L2H (hash aprendido)

Generar artefactos L2H (ejemplo PCAH, 512 bits, dataset completo):

```bash
python3 l2h_hash.py --data ml-32m --out artifacts_l2h_512 --bits 512 --method pcah
ARTIFACTS_DIR=artifacts_l2h_512 NUM_BITS=512 python3 serve.py
```

Prueba rápida con el subconjunto incluido:

```bash
make l2h_test
ARTIFACTS_DIR=artifacts_l2h_prueba NUM_BITS=64 python3 serve.py
```

Targets disponibles en `Makefile`: `make l2h`, `make l2h_test`, `make run_l2h` (ver variables `L2H_DATA`, `L2H_OUT`, `L2H_BITS`, `L2H_METHOD`).

## Experimentos y documentos

```bash
make analisis        # estadísticas descriptivas y limpieza de tags
make benchmark       # colisiones y memoria
make sensibilidad    # justificación de d = 2^16
make velocidad       # latencia del motor optimizado
make sintonizar      # barrido de hiperparámetros
make mejoras         # LSH, Count-Min, bandits, HyperLogLog y cotas
make popularidad     # barrido y validación de lambda (popularidad en ranking)
make evaluacion      # calidad, diversidad y ablaciones
make escalabilidad   # latencia vs. catálogo, historial e hilos
make speedup         # comparación contra motor de referencia naive
make informe_final   # regenera doc/informe_final.pdf
make presentacion_final  # regenera doc/presentacion_final.pdf
```

Atajos: `make avance` (experimentos del avance) y `make final` (evaluación/escalabilidad/speedup + PDFs finales).

## Resultados principales

- 32 000 204 calificaciones, 131 620 tags normalizados, 51 323 películas con tags.
- $d=2^{16}$: ocupación 86.52% (teórica 86.58%), pérdida media por colisión 0.019% por película.
- Memoria: 684.26 MiB de códigos binarios vs. 19.79 MiB con vocabulario explícito; el costo de hashing es independiente de $V$ y los vectores se consultan con `np.memmap`.
- **Baseline contenido (sintonizado, split temporal):** P@20 3.12% vs. 0.17% aleatorio. El híbrido $\mathrm{Sim}_H + \lambda\,\mathrm{popnorm}$ con $\lambda=0.02$ sube a P@20 6.92% y nDCG@20 9.38% (baseline popular: 6.67% / 8.89%), con mayor novedad/cobertura pero menor cobertura de sistema que el contenido puro. Validación en muestra independiente: P@20 3.54% → 7.04%, nDCG 5.17% → 9.89%.
- **Desempeño:** ~30 ms de latencia mediana en el catálogo completo; 3.33× de aceleración sobre la versión de referencia con el mismo top-20.
- **L2H (PCAH/ITQ, evaluación sólida hold-out):** en recuperación de vecinos (Recall@20/NDCG@20, coseno TF-IDF), PCAH 256 bits mejora 2.65× el recall@20 de MurmurHash al mismo presupuesto (0.239 vs 0.090). En recomendación end-to-end, PCAH 512+pop queda cerca del baseline original en P@20/HR (4.73%/48.99% vs 4.76%/47.64%) con mucha mayor diversidad (43.7% vs 1.5%) y 124× menos memoria (5.5 MB vs 684 MB), aunque por debajo en NDCG; con mismo ajuste de $\lambda$, 65 536 mejora más (NDCG 8.39%), mostrando un tradeoff compacidad/calidad. El costo L2H es offline (PCA/SVD).

La discusión crítica y el detalle experimental están en [`doc/informe_final.pdf`](doc/informe_final.pdf).

## Estructura del repositorio

```text
.
├── README.md
├── readme.txt                     # instrucciones de compilación/ejecución (entrega)
├── Makefile
├── serve.py                       # recomendador interactivo (punto de entrada)
├── avance_utils.py                # utilidades compartidas
├── l2h_hash.py                    # hashing aprendido (PCAH/ITQ) para L2H
├── datos_prueba/                  # subconjunto de prueba (movies/tags/ratings)
├── engine_cpp/
│   ├── etl.cpp                    # ETL y generación de artefactos
│   ├── hamming_engine.cpp         # motor optimizado C++/OpenMP
│   └── hamming_engine_naive.cpp   # baseline naive para speedup
├── scripts/                       # análisis, benchmarks, evaluación y mejoras
├── doc/
│   ├── informe_final.pdf / .tex
│   └── presentacion_final.pdf / .tex
├── resultados_avance/             # tablas/figuras del avance
└── resultados_final/              # tablas/figuras de la entrega final
```

## Notas

- `ml-32m/`, `artifacts*/` y binarios compilados están ignorados por Git (ver `.gitignore`).
- Los resultados numéricos se escriben en `resultados_avance/` y `resultados_final/` (CSV/Markdown/LaTeX/PNG).
