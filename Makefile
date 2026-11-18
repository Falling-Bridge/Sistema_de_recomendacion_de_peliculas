PYTHON := "C:/Users/hiref/AppData/Local/Python/pythoncore-3.15-64/python.exe"
CXX := g++
CXXFLAGS := -O3 -march=native -fopenmp -shared -static
TARGET_LIB := libhamming.dll

export PATH := $(USERPROFILE)/.cargo/bin:$(PATH)

.PHONY: build run clean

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


#cambiar la ruta de python para que funcione general