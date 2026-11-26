PYTHON ?= python3
PYTHON3 ?= $(PYTHON)
CXX ?= g++

ifeq ($(OS),Windows_NT)
    TARGET_LIB := libhamming.dll
    CXXFLAGS := -O3 -march=native -fopenmp -shared -static
    export PATH := $(USERPROFILE)/.cargo/bin:$(PATH)
else
    TARGET_LIB := libhamming.so
    CXXFLAGS := -O3 -march=native -fopenmp -shared -fPIC
endif

.PHONY: build run clean analisis benchmark sensibilidad velocidad informe presentacion avance

build:
	@echo "Compilando C++ y ejecutando ETL en Rust..."
	$(CXX) $(CXXFLAGS) engine_cpp/hamming_engine.cpp -o $(TARGET_LIB)
	cd etl_rust && cargo run --release

run:
	@echo "Ejecutando recomendador..."
	$(PYTHON) serve.py

clean:
	@echo "Limpiando compilados y artefactos..."
	$(PYTHON) -c "import os, shutil; os.path.exists('$(TARGET_LIB)') and os.remove('$(TARGET_LIB)'); shutil.rmtree('artifacts', ignore_errors=True)"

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

informe:
	@echo "Generando informe_avance.pdf..."
	pdflatex -interaction=nonstopmode informe_avance.tex > /dev/null
	pdflatex -interaction=nonstopmode informe_avance.tex > /dev/null

presentacion:
	@echo "Generando presentacion_avance.pdf..."
	pdflatex -interaction=nonstopmode presentacion_avance.tex > /dev/null
	pdflatex -interaction=nonstopmode presentacion_avance.tex > /dev/null

avance: analisis benchmark sensibilidad informe presentacion


#cambiar la ruta de python para que funcione general