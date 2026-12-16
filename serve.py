"""Recomendador interactivo de películas.

Carga los artefactos generados por el ETL en Rust, llama al motor en C++ y
muestra el top-20 para el userId que se ingrese.
"""

import ctypes
import os
import struct
import time

import numpy as np

NUM_BITS = 2**16
NUM_WORDS = NUM_BITS // 64
TEMPERATURE = 0.0005  # Sintonizada: Sim_H = 1 - (D_H / 2^16); d*T = 32.768
POPULARITY_WEIGHT = 0.02  # lambda en score = Sim_H + lambda * popnorm (validado)

# HAMMING_LIB permite al microbenchmark comparar dos versiones del motor.
lib_name = os.environ.get(
    "HAMMING_LIB", "libhamming.dll" if os.name == "nt" else "libhamming.so"
)


def configurar_argtypes(biblioteca):
    """Declara los tipos de la función C++ recommend_for_user."""
    biblioteca.recommend_for_user.argtypes = [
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
    ]
    biblioteca.recommend_for_user.restype = None
    return biblioteca


def normalizar_popularidad(user_ratings, num_movies):
    """Popularidad por película normalizada a [0, 1] con log1p, en float32.

    Se calcula una vez al cargar los artefactos a partir de los historiales de
    metadata.bin (todas las calificaciones) y se pasa al motor como vector
    contiguo. popnorm = log1p(conteo) / log1p(max_conteo).
    """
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


def load_bincode_metadata(path: str):
    """Lee metadata.bin (bincode) sin dependencias externas.

    Layout: (Vec<u32> idx_to_movie_id, Vec<String> títulos,
             HashMap<u32, Vec<(u32, f32)>> historiales por usuario).
    """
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


def _puntero(array, tipo):
    """Devuelve un puntero ctypes al primer elemento de un array de NumPy."""
    return array.ctypes.data_as(ctypes.POINTER(tipo))


lib = configurar_argtypes(ctypes.CDLL(os.path.abspath(lib_name)))


def cargar_artefactos(artifacts_dir):
    """Carga metadata, vectores, popcounts y popularidad desde el directorio."""
    idx_to_movie_id, movie_titles, user_ratings = load_bincode_metadata(
        os.path.join(artifacts_dir, "metadata.bin")
    )
    num_movies = len(idx_to_movie_id)

    movie_vectors = np.memmap(
        os.path.join(artifacts_dir, "movie_vectors.bin"),
        dtype=np.uint64,
        mode="r",
        shape=(num_movies, NUM_WORDS),
    )
    movie_popcounts = np.memmap(
        os.path.join(artifacts_dir, "movie_popcounts.bin"),
        dtype=np.uint16,
        mode="r",
        shape=(num_movies,),
    )
    movie_popularity = normalizar_popularidad(user_ratings, num_movies)

    return (
        movie_titles,
        user_ratings,
        movie_vectors,
        movie_popcounts,
        movie_popularity,
    )


def recomendar(
    user_id,
    movie_titles,
    user_ratings,
    movie_vectors,
    movie_popcounts,
    movie_popularity,
    seed=None,
):
    """Devuelve (índices, distancias, probabilidades) del top-20 del usuario."""
    historial = user_ratings[user_id]
    watched_idx = np.ascontiguousarray(historial["idx"], dtype=np.uint32)
    watched_rat = np.ascontiguousarray(historial["rating"], dtype=np.float32)

    out_indices = np.zeros(20, dtype=np.uint32)
    out_dists = np.zeros(20, dtype=np.uint32)
    out_probs = np.zeros(20, dtype=np.float32)

    if seed is None:
        seed = int(time.time() * 1000) & 0xFFFFFFFF

    lib.recommend_for_user(
        _puntero(movie_vectors, ctypes.c_uint64),
        _puntero(movie_popcounts, ctypes.c_uint16),
        _puntero(movie_popularity, ctypes.c_float),
        len(movie_popcounts),
        _puntero(watched_idx, ctypes.c_uint32),
        _puntero(watched_rat, ctypes.c_float),
        len(watched_idx),
        ctypes.c_float(TEMPERATURE),
        ctypes.c_float(POPULARITY_WEIGHT),
        ctypes.c_uint32(seed),
        _puntero(out_indices, ctypes.c_uint32),
        _puntero(out_dists, ctypes.c_uint32),
        _puntero(out_probs, ctypes.c_float),
    )
    return out_indices, out_dists, out_probs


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


def main():
    artifacts_dir = os.environ.get("ARTIFACTS_DIR", "artifacts")
    print(f"Cargando artefactos binarios desde {artifacts_dir}...")
    t_load = time.perf_counter()

    (
        movie_titles,
        user_ratings,
        movie_vectors,
        movie_popcounts,
        movie_popularity,
    ) = cargar_artefactos(artifacts_dir)

    print(
        f"Sistema listo en {(time.perf_counter() - t_load) * 1000:.2f} ms "
        f"({len(movie_popcounts)} películas)."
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

        if target_uid not in user_ratings:
            print(f"El usuario {target_uid} no tiene calificaciones registradas.")
            continue

        out_indices, out_dists, out_probs = recomendar(
            target_uid,
            movie_titles,
            user_ratings,
            movie_vectors,
            movie_popcounts,
            movie_popularity,
        )
        imprimir_recomendaciones(out_indices, out_dists, out_probs, movie_titles)


if __name__ == "__main__":
    main()
