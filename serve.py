"""Recomendador interactivo de películas.

Carga los artefactos generados por el ETL (C++), llama al motor en C++ y
muestra el top-20 para el userId que se ingrese.
"""

import ctypes
import json
import os
import struct
import sys
import time
from dataclasses import dataclass

import numpy as np

DEFAULT_NUM_BITS = 2**16
NUM_BITS = DEFAULT_NUM_BITS
NUM_WORDS = NUM_BITS // 64
TEMPERATURE = 0.0005  # Sintonizada para d=2^16: Sim_H = 1 - (D_H / 2^16); d*T = 32.768
POPULARITY_WEIGHT = 0.02  # lambda en score = Sim_H + lambda * popnorm (validado)


@dataclass
class RecommendationArtifacts:
    """Contenedor de artefactos cargados para el recomendador."""

    movie_titles: list[str]
    user_ratings: dict
    movie_vectors: np.ndarray
    movie_popcounts: np.ndarray
    movie_popularity: np.ndarray
    num_bits: int

    def __iter__(self):
        """Permite desempacar como tupla para compatibilidad retro."""
        yield self.movie_titles
        yield self.user_ratings
        yield self.movie_vectors
        yield self.movie_popcounts
        yield self.movie_popularity
        yield self.num_bits


class BincodeMetadataReader:
    """Lee metadata.bin (formato bincode) sin dependencias externas."""

    @staticmethod
    def load(path: str):
        """Lee metadata.bin y retorna (idx_to_movie_id, movie_titles, user_ratings)."""
        with open(path, "rb") as f:
            data = f.read()

        offset = 0

        def read_u64():
            nonlocal offset
            valor = struct.unpack_from("<Q", data, offset)[0]
            offset += 8
            return valor

        # 1. idx_to_movie_id: Vec<u32>
        n_movies = read_u64()
        idx_to_movie_id = np.frombuffer(
            data, dtype=np.uint32, count=n_movies, offset=offset
        )
        offset += n_movies * 4

        # 2. movie_titles: Vec<String>
        n_titles = read_u64()
        movie_titles = []
        for _ in range(n_titles):
            largo = read_u64()
            titulo = data[offset : offset + largo].decode("utf-8", errors="replace")
            offset += largo
            movie_titles.append(titulo)

        # 3. user_ratings: HashMap<u32, Vec<(u32, f32)>>
        n_users = read_u64()
        user_ratings = {}
        for _ in range(n_users):
            uid = struct.unpack_from("<I", data, offset)[0]
            offset += 4
            n_ratings = read_u64()

            # Cada tupla (índice u32, rating f32) ocupa 8 bytes.
            historial = np.frombuffer(
                data,
                dtype=np.dtype([("idx", "<u4"), ("rating", "<f4")]),
                count=n_ratings,
                offset=offset,
            )
            offset += n_ratings * 8
            user_ratings[uid] = historial

        return idx_to_movie_id, movie_titles, user_ratings


def load_bincode_metadata(path: str):
    """Wrapper compatible: lee metadata.bin."""
    return BincodeMetadataReader.load(path)


def _resolver_num_bits(artifacts_dir: str) -> int:
    """Determina la dimensión de los códigos binarios.

    Prioridad: variable de entorno NUM_BITS > l2h_manifest.json > default 2^16.
    Permite usar artefactos L2H aprendidos (p. ej. 256 bits) con el mismo motor.
    """
    env = os.environ.get("NUM_BITS")
    if env:
        return int(env)
    manifest = os.path.join(artifacts_dir, "l2h_manifest.json")
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as f:
            return int(json.load(f)["num_bits"])
    return DEFAULT_NUM_BITS


# HAMMING_LIB permite al microbenchmark comparar dos versiones del motor.
lib_name = os.environ.get(
    "HAMMING_LIB", "libhamming.dll" if os.name == "nt" else "libhamming.so"
)


class HammingEngine:
    """Wrapper ctypes del motor C++ de recomendación por Hamming."""

    def __init__(self, library_path: str | None = None):
        path = os.path.abspath(library_path or lib_name)
        self.lib = ctypes.CDLL(path)
        self._configurar_argtypes()

    def _configurar_argtypes(self) -> None:
        """Declara firmas C para compatibilidad (13 args) y L2H (14 args)."""
        # Firma original (13 args, num_bits=65536 implícito) para compatibilidad.
        self.lib.recommend_for_user.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.recommend_for_user.restype = None

        # Firma extendida L2H (14 args): acepta num_bits para códigos aprendidos.
        if hasattr(self.lib, "recommend_for_user_nb"):
            self.lib.recommend_for_user_nb.argtypes = [
                ctypes.POINTER(ctypes.c_uint64),  # movie_vectors
                ctypes.POINTER(ctypes.c_uint16),  # movie_popcounts
                ctypes.POINTER(ctypes.c_float),   # movie_popularity (NULL si no se usa)
                ctypes.c_size_t,                  # num_movies
                ctypes.POINTER(ctypes.c_uint32),  # watched_indices
                ctypes.POINTER(ctypes.c_float),   # watched_ratings
                ctypes.c_size_t,                  # num_watched
                ctypes.c_float,                   # temperature
                ctypes.c_float,                   # popularity_weight
                ctypes.c_uint32,                  # seed
                ctypes.POINTER(ctypes.c_uint32),  # out_top20_indices
                ctypes.POINTER(ctypes.c_uint32),  # out_top20_dists
                ctypes.POINTER(ctypes.c_float),   # out_top20_probs
                ctypes.c_size_t,                  # num_bits (0 => 65536)
            ]
            self.lib.recommend_for_user_nb.restype = None

    def recommend(
        self,
        movie_vectors,
        movie_popcounts,
        movie_popularity,
        watched_idx,
        watched_rat,
        temperature: float,
        popularity_weight: float,
        seed: int,
        num_bits: int,
    ):
        """Ejecuta la recomendación nativa y devuelve buffers de salida."""
        out_indices = np.zeros(20, dtype=np.uint32)
        out_dists = np.zeros(20, dtype=np.uint32)
        out_probs = np.zeros(20, dtype=np.float32)

        fn = getattr(self.lib, "recommend_for_user_nb", self.lib.recommend_for_user)
        args = [
            _puntero(movie_vectors, ctypes.c_uint64),
            _puntero(movie_popcounts, ctypes.c_uint16),
            _puntero(movie_popularity, ctypes.c_float),
            len(movie_popcounts),
            _puntero(watched_idx, ctypes.c_uint32),
            _puntero(watched_rat, ctypes.c_float),
            len(watched_idx),
            ctypes.c_float(temperature),
            ctypes.c_float(popularity_weight),
            ctypes.c_uint32(seed),
            _puntero(out_indices, ctypes.c_uint32),
            _puntero(out_dists, ctypes.c_uint32),
            _puntero(out_probs, ctypes.c_float),
        ]
        if fn is getattr(self.lib, "recommend_for_user_nb", None):
            args.append(ctypes.c_size_t(int(num_bits)))
        fn(*args)
        return out_indices, out_dists, out_probs


def configurar_argtypes(biblioteca):
    """Wrapper compatible: configura tipos de la librería C++."""
    engine = HammingEngine.__new__(HammingEngine)
    engine.lib = biblioteca
    engine._configurar_argtypes()
    return biblioteca


def _puntero(array, tipo):
    """Devuelve un puntero ctypes al primer elemento de un array de NumPy."""
    return array.ctypes.data_as(ctypes.POINTER(tipo))


def normalizar_popularidad(user_ratings, num_movies):
    """Popularidad por película normalizada a [0, 1] con log1p, en float32."""
    conteos = np.zeros(num_movies, dtype=np.float64)
    for historial in user_ratings.values():
        if len(historial):
            np.add.at(conteos, historial["idx"].astype(np.int64), 1.0)

    maximo = float(conteos.max()) if conteos.size else 0.0
    if maximo <= 0.0:
        return np.zeros(num_movies, dtype=np.float32)

    return np.ascontiguousarray(
        np.log1p(conteos) / np.log1p(maximo), dtype=np.float32
    )


class HammingRecommender:
    """Orquesta carga de artefactos y consultas al motor nativo."""

    def __init__(self, artifacts: RecommendationArtifacts, engine: HammingEngine):
        self.artifacts = artifacts
        self.engine = engine

    @classmethod
    def from_artifacts_dir(cls, artifacts_dir: str, library_path: str | None = None) -> "HammingRecommender":
        artifacts = cargar_artefactos(artifacts_dir)
        engine = HammingEngine(library_path=library_path)
        return cls(artifacts, engine)

    def recomendar(self, user_id: int, seed: int | None = None):
        """Devuelve (índices, distancias, probabilidades) del top-20 del usuario."""
        historial = self.artifacts.user_ratings[user_id]
        watched_idx = np.ascontiguousarray(historial["idx"], dtype=np.uint32)
        watched_rat = np.ascontiguousarray(historial["rating"], dtype=np.float32)

        # Semilla por defecto: permite variar el muestreo entre ejecuciones.
        if seed is None:
            seed = int(time.time() * 1000) & 0xFFFFFFFF

        # Escala temperatura para mantener d*T constante cuando cambia num_bits.
        temperature = TEMPERATURE * (DEFAULT_NUM_BITS / float(self.artifacts.num_bits))

        return self.engine.recommend(
            movie_vectors=self.artifacts.movie_vectors,
            movie_popcounts=self.artifacts.movie_popcounts,
            movie_popularity=self.artifacts.movie_popularity,
            watched_idx=watched_idx,
            watched_rat=watched_rat,
            temperature=temperature,
            popularity_weight=POPULARITY_WEIGHT,
            seed=seed,
            num_bits=self.artifacts.num_bits,
        )


def cargar_artefactos(artifacts_dir):
    """Carga metadata, vectores, popcounts y popularidad desde el directorio."""
    idx_to_movie_id, movie_titles, user_ratings = load_bincode_metadata(
        os.path.join(artifacts_dir, "metadata.bin")
    )
    num_movies = len(idx_to_movie_id)
    num_bits = _resolver_num_bits(artifacts_dir)
    num_words = num_bits // 64

    # memmap: lee vectores desde disco bajo demanda (no carga todo a RAM).
    movie_vectors = np.memmap(
        os.path.join(artifacts_dir, "movie_vectors.bin"),
        dtype=np.uint64,
        mode="r",
        shape=(num_movies, num_words),
    )
    movie_popcounts = np.memmap(
        os.path.join(artifacts_dir, "movie_popcounts.bin"),
        dtype=np.uint16,
        mode="r",
        shape=(num_movies,),
    )
    movie_popularity = normalizar_popularidad(user_ratings, num_movies)

    return RecommendationArtifacts(
        movie_titles=movie_titles,
        user_ratings=user_ratings,
        movie_vectors=movie_vectors,
        movie_popcounts=movie_popcounts,
        movie_popularity=movie_popularity,
        num_bits=num_bits,
    )


def recomendar(
    user_id,
    movie_titles,
    user_ratings,
    movie_vectors,
    movie_popcounts,
    movie_popularity,
    num_bits=DEFAULT_NUM_BITS,
    seed=None,
):
    """Wrapper compatible: recomienda usando el motor nativo."""
    artifacts = RecommendationArtifacts(
        movie_titles=movie_titles,
        user_ratings=user_ratings,
        movie_vectors=movie_vectors,
        movie_popcounts=movie_popcounts,
        movie_popularity=movie_popularity,
        num_bits=num_bits,
    )
    engine = HammingEngine()
    recommender = HammingRecommender(artifacts, engine)
    return recommender.recomendar(user_id, seed=seed)


def imprimir_recomendaciones(out_indices, out_dists, out_probs, movie_titles):
    """Imprime el top-20 con el mismo formato usado en el readme."""
    for rank in range(len(out_indices)):
        pelicula = int(out_indices[rank])
        titulo = movie_titles[pelicula]
        distancia = int(out_dists[rank])
        probabilidad = float(out_probs[rank])
        print(
            f"#{rank + 1:02d} | {titulo[:45]:<45} | "
            f"Prob: {probabilidad * 100:5.2f}% | Hamming: {distancia:>5}"
        )


if os.name == "nt" and hasattr(os, "add_dll_directory"):
    _here = os.path.dirname(os.path.abspath(__file__))
    os.add_dll_directory(_here)

lib = configurar_argtypes(ctypes.CDLL(os.path.abspath(lib_name)))


def main():
    artifacts_dir = os.environ.get("ARTIFACTS_DIR", "artifacts")
    print(f"Cargando artefactos binarios desde {artifacts_dir}...")
    t_load = time.perf_counter()

    recommender = HammingRecommender.from_artifacts_dir(artifacts_dir)
    artifacts = recommender.artifacts

    print(
        f"Sistema listo en {(time.perf_counter() - t_load) * 1000:.2f} ms "
        f"({len(artifacts.movie_popcounts)} películas, num_bits={artifacts.num_bits})."
    )

    while True:
        entrada = input("\nIngresa el userId a recomendar (o 'salir'): ").strip()
        if entrada.lower() in {"salir", "exit", "q"}:
            break

        try:
            target_uid = int(entrada)
        except ValueError:
            print("Por favor ingresa un número entero válido.")
            continue

        if target_uid not in artifacts.user_ratings:
            print(f"El usuario {target_uid} no tiene calificaciones registradas.")
            continue

        out_indices, out_dists, out_probs = recommender.recomendar(target_uid)
        imprimir_recomendaciones(out_indices, out_dists, out_probs, artifacts.movie_titles)


if __name__ == "__main__":
    main()