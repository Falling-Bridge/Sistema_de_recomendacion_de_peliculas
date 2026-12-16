import ctypes
import os
import struct
import time
import numpy as np

NUM_BITS = 2**16
NUM_WORDS = NUM_BITS // 64
TEMPERATURE = 0.0005  # Sintonizada: Sim_H = 1 - (D_H / 2^16); d*T = 32.768
POPULARITY_WEIGHT = 0.02  # lambda en score = Sim_H + lambda * popnorm (validado)

# 1. Cargar librería compilada de C++ (Linux/macOS o Windows).
#    HAMMING_LIB permite al microbenchmark comparar dos versiones del motor.
lib_name = os.environ.get(
    "HAMMING_LIB", "libhamming.dll" if os.name == "nt" else "libhamming.so"
)


def configurar_argtypes(biblioteca):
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
    """Popularidad por película normalizada a [0,1] con log1p, en float32.

    Se calcula una vez al cargar los artefactos a partir de los historiales de
    metadata.bin (todas las calificaciones) y se pasa al motor como vector
    contiguo. popnorm = log1p(conteo) / log1p(max_conteo).
    """
    conteos = np.zeros(num_movies, dtype=np.float64)
    for hist in user_ratings.values():
        if len(hist):
            np.add.at(conteos, hist["idx"].astype(np.int64), 1.0)
    maximo = float(conteos.max()) if conteos.size else 0.0
    if maximo <= 0.0:
        return np.zeros(num_movies, dtype=np.float32)
    return np.ascontiguousarray(
        np.log1p(conteos) / np.log1p(maximo), dtype=np.float32
    )


lib = configurar_argtypes(ctypes.CDLL(os.path.abspath(lib_name)))


def load_bincode_metadata(path: str):
    """Deserializa metadata.bin generado por Rust en puro Python sin dependencias extra."""
    with open(path, "rb") as f:
        data = f.read()

    offset = 0

    def read_u64():
        nonlocal offset
        val = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        return val

    # 1. idx_to_movie_id: Vec<u32>
    n_movies = read_u64()
    idx_to_movie_id = np.frombuffer(data, dtype=np.uint32, count=n_movies, offset=offset)
    offset += n_movies * 4

    # 2. movie_titles: Vec<String>
    n_titles = read_u64()
    movie_titles = []
    for _ in range(n_titles):
        str_len = read_u64()
        title = data[offset : offset + str_len].decode("utf-8", errors="replace")
        offset += str_len
        movie_titles.append(title)

    # 3. user_ratings: HashMap<u32, Vec<(u32, f32)>>
    n_users = read_u64()
    user_ratings = {}
    for _ in range(n_users):
        uid = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        n_rats = read_u64()
        # Cada tupla (u32, f32) ocupa 8 bytes
        raw = np.frombuffer(
            data,
            dtype=np.dtype([("idx", "<u4"), ("rating", "<f4")]),
            count=n_rats,
            offset=offset,
        )
        offset += n_rats * 8
        user_ratings[uid] = raw

    return idx_to_movie_id, movie_titles, user_ratings


if __name__ == "__main__":
    artifacts_dir = os.environ.get("ARTIFACTS_DIR", "artifacts")
    print(f"Cargando artefactos binarios desde {artifacts_dir}...")
    t_load = time.perf_counter()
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
    print(f"Sistema listo en {(time.perf_counter() - t_load) * 1000:.2f} ms ({num_movies} películas).")

    while True:
        user_input = input("\nIngresa el userId a recomendar (o 'salir'): ").strip()
        if user_input.lower() in {"salir", "exit", "q"}:
            break

        try:
            target_uid = int(user_input)
        except ValueError:
            print("Por favor ingresa un número entero válido.")
            continue

        if target_uid not in user_ratings:
            print(f"El usuario {target_uid} no tiene calificaciones registradas.")
            continue

        t0 = time.perf_counter()
        history = user_ratings[target_uid]
        watched_idx = np.ascontiguousarray(history["idx"], dtype=np.uint32)
        watched_rat = np.ascontiguousarray(history["rating"], dtype=np.float32)

        out_indices = np.zeros(20, dtype=np.uint32)
        out_dists = np.zeros(20, dtype=np.uint32)
        out_probs = np.zeros(20, dtype=np.float32)

        seed = int(time.time() * 1000) & 0xFFFFFFFF

        lib.recommend_for_user(
            movie_vectors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            movie_popcounts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            movie_popularity.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            num_movies,
            watched_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            watched_rat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(watched_idx),
            ctypes.c_float(TEMPERATURE),
            ctypes.c_float(POPULARITY_WEIGHT),
            ctypes.c_uint32(seed),
            out_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_dists.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000

        for rank in range(20):
            m_idx = out_indices[rank]
            title = movie_titles[m_idx]
            dist = out_dists[rank]
            prob = out_probs[rank]
            print(f"#{rank+1:02d} | {title[:45]:<45} | Prob: {prob*100:5.2f}% | Hamming: {dist:>5}")