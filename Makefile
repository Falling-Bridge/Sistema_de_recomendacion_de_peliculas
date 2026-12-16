PYTHON ?= python3
PYTHON3 ?= $(PYTHON)
CXX ?= g++

ifeq ($(OS),Windows_NT)
    TARGET_LIB := libhamming.dll
    ETL_BIN := etl.exe
    CXXFLAGS := -O3 -march=native -fopenmp -shared -static
    ETLFLAGS := -O3 -march=native -std=c++17
else
    TARGET_LIB := libhamming.so
    ETL_BIN := ./etl
    CXXFLAGS := -O3 -march=native -fopenmp -shared -fPIC
    ETLFLAGS := -O3 -march=native -std=c++17
endif

.PHONY: build run clean analisis benchmark sensibilidad velocidad evaluacion escalabilidad speedup sintonizar mejoras popularidad informe presentacion informe_final presentacion_final avance final build_test

build:
	@echo "Compilando motor C++ y ETL..."
	$(CXX) $(CXXFLAGS) engine_cpp/hamming_engine.cpp -o $(TARGET_LIB)
	$(CXX) $(ETLFLAGS) engine_cpp/etl.cpp -o $(ETL_BIN)
	@echo "Ejecutando ETL..."
	$(ETL_BIN)

run:
	@echo "Ejecutando recomendador..."
	$(PYTHON) serve.py

build_test:
	@echo "Generando artefactos del conjunto de datos de prueba..."
	$(CXX) $(ETLFLAGS) engine_cpp/etl.cpp -o $(ETL_BIN)
	$(ETL_BIN) datos_prueba artifacts_prueba

run_test: build_test
	@echo "Ejecutando recomendador sobre datos_prueba..."
	ARTIFACTS_DIR=artifacts_prueba $(PYTHON) serve.py

clean:
	@echo "Limpiando compilados y artefactos..."
	$(PYTHON) -c "import os, shutil; \
for p in ['$(TARGET_LIB)', 'etl', 'etl.exe']: \
    os.path.exists(p) and os.remove(p); \
shutil.rmtree('artifacts', ignore_errors=True)"

# --- Avance ---
analisis:
	@echo "Analizando MovieLens 32M y limpiando etiquetas..."
	$(PYTHON3) analisis_datos.py

benchmark:
	@echo "Evaluando colisiones y memoria..."
	$(PYTHON3) benchmark_colisiones.py

sensibilidad:
	@echo "Midiendo sensibilidad al tamaño de d..."
	$(PYTHON3) sensibilidad_d.py

velocidad:
	@echo "Midiendo latencia del motor de recomendación..."
	$(PYTHON3) benchmark_velocidad.py

evaluacion:
	@echo "Evaluando calidad, diversidad y ablaciones..."
	$(PYTHON3) evaluacion_final.py

escalabilidad:
	@echo "Midiendo escalabilidad y latencia..."
	$(PYTHON3) benchmark_escalabilidad.py

speedup:
	@echo "Compilando motor de referencia y comparando speedup..."
	$(CXX) -O3 -march=native -shared -fPIC engine_cpp/hamming_engine_naive.cpp -o /tmp/libhamming_naive.so
	$(PYTHON3) benchmark_velocidad.py --baseline /tmp/libhamming_naive.so --guardar

sintonizar:
	@echo "Sintonizando hiperparámetros..."
	$(PYTHON3) sintonizar.py

mejoras:
	@echo "Evaluando mejoras derivadas del curso..."
	$(PYTHON3) mejoras_hll_ci.py
	$(PYTHON3) mejoras_lsh.py
	$(PYTHON3) mejoras_popularidad_bandit.py

popularidad:
	@echo "Evaluando popularidad en el ranking..."
	$(PYTHON3) popularidad_ranking.py

informe:
	@echo "Generando informe_avance.pdf..."
	pdflatex -interaction=nonstopmode informe_avance.tex > /dev/null
	pdflatex -interaction=nonstopmode informe_avance.tex > /dev/null

presentacion:
	@echo "Generando presentacion_avance.pdf..."
	pdflatex -interaction=nonstopmode presentacion_avance.tex > /dev/null
	pdflatex -interaction=nonstopmode presentacion_avance.tex > /dev/null

informe_final:
	@echo "Generando informe_final.pdf..."
	pdflatex -interaction=nonstopmode informe_final.tex > /dev/null
	pdflatex -interaction=nonstopmode informe_final.tex > /dev/null

presentacion_final:
	@echo "Generando presentacion_final.pdf..."
	pdflatex -interaction=nonstopmode presentacion_final.tex > /dev/null
	pdflatex -interaction=nonstopmode presentacion_final.tex > /dev/null

avance: analisis benchmark sensibilidad informe presentacion

final: evaluacion escalabilidad speedup informe_final presentacion_final


#cambiar la ruta de python para que funcione general
