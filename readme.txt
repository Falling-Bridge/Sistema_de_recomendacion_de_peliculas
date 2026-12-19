================================================================================
SISTEMA DE RECOMENDACION DE PELICULAS BASADO EN FEATURE HASHING
Topicos en Grandes Volumenes de Datos - Entrega final
================================================================================

Repositorio: https://github.com/Falling-Bridge/Sistema_de_recomendacion_de_peliculas

El sistema recomienda peliculas similares al historial de un usuario usando
tags convertidos en vectores binarios (feature hashing con MurmurHash3 sobre
d = 2^16 bits) y busqueda por distancia de Hamming. Consta de tres capas:

  1. ETL en C++ .......... engine_cpp/etl.cpp
  2. Motor C++/OpenMP .... engine_cpp/hamming_engine.cpp  -> libhamming.so
  3. Orquestador Python .. serve.py

--------------------------------------------------------------------------------
1. REQUISITOS
--------------------------------------------------------------------------------

  - Python 3 con numpy, pandas, matplotlib y scipy
  - Compilador C++ con soporte OpenMP (g++)
  - pdflatex para regenerar los documentos PDF (opcional)

--------------------------------------------------------------------------------
2. DATOS COMPLETOS (MovieLens 32M)
--------------------------------------------------------------------------------

  Descargar https://files.grouplens.org/datasets/movielens/ml-32m.zip y dejar
  movies.csv, tags.csv y ratings.csv dentro de ml-32m/ (se acepta tambien el
  layout anidado ml-32m/ml-32m/ del zip original). El directorio esta ignorado
  por Git.

--------------------------------------------------------------------------------
3. COMPILACION Y EJECUCION (dataset completo)
--------------------------------------------------------------------------------

  Desde la raiz del repositorio:

      make build        # compila el motor/ETL en C++ y genera artifacts/
      make run          # inicia el recomendador interactivo

  Equivalente manual:

      g++ -O3 -march=native -fopenmp -shared -fPIC \
          engine_cpp/hamming_engine.cpp -o libhamming.so
      g++ -O3 -march=native -std=c++17 engine_cpp/etl.cpp -o etl
      ./etl
      python3 serve.py

  En el prompt se ingresa un userId, por ejemplo:

      Ingresa el userId a recomendar (o 'salir'): 11958
      #01 | Fight Club (1999) | Prob: 12.25% | Hamming: 6532
      ...

  Escribir 'salir', 'exit' o 'q' para terminar.

--------------------------------------------------------------------------------
4. CONJUNTO DE DATOS DE PRUEBA
--------------------------------------------------------------------------------

  El directorio datos_prueba/ contiene un subconjunto real y reducido de
  MovieLens 32M, listo para probar el pipeline completo en segundos:

      datos_prueba/movies.csv    150 peliculas (movieId,title,genres)
      datos_prueba/tags.csv      490 aplicaciones de etiquetas
      datos_prueba/ratings.csv   500 calificaciones de 20 usuarios

  El ETL acepta rutas por argumento:

      g++ -O3 -march=native -std=c++17 engine_cpp/etl.cpp -o etl
      ./etl datos_prueba artifacts_prueba

  Luego se sirve el recomendador apuntando a esos artefactos:

      ARTIFACTS_DIR=artifacts_prueba python3 serve.py

  Ejemplo de sesion (userId 9085):

      Ingresa el userId a recomendar (o 'salir'): 9085
      #01 | Shining, The (1980) | Prob: 4.11% | Hamming: 69
      ...

  Otros userIds presentes: 15875, 39321, 43703, 75772.

--------------------------------------------------------------------------------
5. EXPERIMENTOS Y DOCUMENTOS
--------------------------------------------------------------------------------

  make analisis        # estadisticas descriptivas y limpieza de tags
  make benchmark       # colisiones y memoria (avance)
  make sensibilidad    # justificacion de d = 2^16
  make velocidad       # latencia del motor optimizado
  make evaluacion      # calidad, diversidad y ablaciones (entrega final)
  make escalabilidad   # latencia vs. catalogo, historial e hilos
  make speedup         # comparacion contra el motor de referencia naive
  make sintonizar      # barrido de slice, temperatura y exponentes de w(r)
  make mejoras         # LSH, Count-Min, bandits, HyperLogLog y cotas (curso)
  make popularidad     # barrido y validacion de lambda (popularidad en ranking)
  make informe_final   # genera informe_final.pdf
  make presentacion_final  # genera presentacion_final.pdf
  make avance          # todos los experimentos del avance

  Los resultados numericos se escriben en resultados_avance/ y
  resultados_final/ (tablas en CSV/Markdown/LaTeX y figuras PNG).

  Speedup manual (requiere compilar el baseline):

      g++ -O3 -march=native -shared -fPIC engine_cpp/hamming_engine_naive.cpp \
          -o /tmp/libhamming_naive.so
      python3 benchmark_velocidad.py --baseline /tmp/libhamming_naive.so

--------------------------------------------------------------------------------
6. ESTRUCTURA DE ARTEFACTOS
--------------------------------------------------------------------------------

  artifacts/movie_vectors.bin      vectores binarios (684 MiB, np.memmap)
  artifacts/movie_popcounts.bin    bits encendidos por pelicula (u16)
  artifacts/metadata.bin           indices, titulos e historiales (bincode)

  Hiperparametros sintonizados (ver make sintonizar y make popularidad):
    T = 5e-4 (d*T = 32.768), slice_start = 0 (top-30 completo),
    w(r) = (r-3)^1.8 / -(3-r)^2.5, lambda = 0.02 para el termino de
    popularidad: score(m) = Sim_H(m) + lambda * log1p(pop_m)/log1p(max_pop).

  Extension L2H (rama l2h-aprender-hash, paper arXiv:2412.03875): la funcion
  hash puede aprenderse desde los tags (PCAH/ITQ, two-stage) en vez de
  MurmurHash aleatorio. Genera artefactos compatibles (mismo formato):
      python3 l2h_hash.py --data ml-32m --out artifacts_l2h_512 --bits 512 --method pcah
      ARTIFACTS_DIR=artifacts_l2h_512 NUM_BITS=512 python3 serve.py
  (make l2h / make l2h_test / make run_l2h). El motor C++ acepta num_bits
  variable y usa scoring continuo (dot product) para codigos densos.
================================================================================
