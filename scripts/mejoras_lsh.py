"""Índice LSH por bandas sobre vectores binarios vs. escaneo exacto.

Uso:
    python3 mejoras_lsh.py

Construye una sola vez un índice invertido de bandas de 16 bits (2 bandas por
palabra de 64 bits, 2048 bandas en total) sobre `artifacts/movie_vectors.bin`.
Para cada usuario se consultan sólo `b` bandas espaciadas de forma
determinista, se recupera la unión de películas que comparten el valor exacto
de alguna de esas bandas y se verifica la distancia de Hamming únicamente sobre
ese conjunto de candidatos. Se compara contra el escaneo completo de las
87 585 películas en precisión (recall@30) y latencia.

Escribe en resultados_final/: tabla_lsh.csv/.md/.tex y
lsh_recall_latencia.png.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pathlib import Path
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import avance_utils
import evaluacion_final as ef

# Redirigimos las salidas al directorio de resultados finales.
avance_utils.RUTA_RESULTADOS = Path("resultados_final")
guardar_tabla = avance_utils.guardar_tabla
guardar_figura = avance_utils.guardar_figura

SEED = 42
N_USUARIOS = 20
TOP_K = 30
NUM_BITS = 2**16
N_PALABRAS = NUM_BITS // 64               # 1024
BANDS_POR_PALABRA = 2                     # 16 bits por banda, 2 por palabra
N_BANDAS = N_PALABRAS * BANDS_POR_PALABRA  # 2048
REJILLA_B = [64, 128, 256]
B_EXTRA = 512                             # se añade si recall@64 es bajo

# banda k = 2*i + j  ->  uint16 número j de la palabra i (little endian).
_K = np.arange(N_BANDAS, dtype=np.int64)
COL_BANDA = 4 * (_K // 2) + (_K % 2)
BANDA_ID = np.arange(N_BANDAS, dtype=np.uint32)


# ---------------------------------------------------------------------------
# Índice invertido de bandas (CSR con arrays de numpy)
# ---------------------------------------------------------------------------
def construir_indice(movie_vectors):
    """Devuelve (claves_ordenadas, pelletculas_ordenadas).

    La clave de cada entrada es ``(band_id << 16) | valor_de_16_bits``. Sólo
    se indexan bandas cuyos 16 bits son distintos de cero, tal como pide el
    diseño. El resultado se ordena por clave para poder consultar cada banda
    con dos búsquedas binarias (searchsorted).
    """
    n = movie_vectors.shape[0]
    trozos_clave, trozos_peli = [], []
    ini_t = time.perf_counter()
    paso = 4096
    for ini in range(0, n, paso):
        fin = min(n, ini + paso)
        # view(uint16) -> 4 uint16 por palabra; tomamos los 2 primeros.
        u = np.asarray(movie_vectors[ini:fin]).view(np.uint16)[:, COL_BANDA]
        filas, bandas = np.nonzero(u != 0)
        if filas.size == 0:
            continue
        valores = u[filas, bandas].astype(np.uint32)
        trozos_clave.append((BANDA_ID[bandas] << 16) | valores)
        trozos_peli.append((filas + ini).astype(np.uint32))

    claves = np.concatenate(trozos_clave)
    pelis = np.concatenate(trozos_peli)
    orden = np.argsort(claves, kind="stable")
    claves, pelis = claves[orden], pelis[orden]
    print(
        f"   índice: {claves.size:,} entradas en "
        f"{(time.perf_counter() - ini_t) * 1000:.0f} ms "
        f"({claves.size / n:.1f} bandas no nulas por película)"
    )
    return claves, pelis


def seleccionar_bandas(b):
    """Subconjunto determinista y espaciado de las 2048 bandas."""
    return np.rint(np.linspace(0, N_BANDAS - 1, b)).astype(np.int64)


def generar_candidatos(perfil, bandas, claves, pelis):
    """Unión de películas que comparten banda exacta con el perfil."""
    valores = np.asarray(perfil).view(np.uint16)[COL_BANDA[bandas]]
    nz = valores != 0
    if not np.any(nz):
        return np.empty(0, dtype=np.uint32)
    consultas = (bandas[nz].astype(np.uint32) << 16) | valores[nz].astype(np.uint32)
    izq = np.searchsorted(claves, consultas, side="left")
    der = np.searchsorted(claves, consultas, side="right")
    trozos = [pelis[a:z] for a, z in zip(izq, der) if z > a]
    if not trozos:
        return np.empty(0, dtype=np.uint32)
    return np.unique(np.concatenate(trozos))


def verificar(movie_vectors, candidatos, perfil, vistas, popcounts):
    """Hamming exacto sobre los candidatos; devuelve el top-30 y su tamaño."""
    m = candidatos.size
    if m == 0:
        return np.empty(0, dtype=np.uint32), 0
    dist = np.empty(m, dtype=np.uint32)
    paso = 8192
    for ini in range(0, m, paso):
        fin = min(m, ini + paso)
        x = np.bitwise_xor(movie_vectors[candidatos[ini:fin]], perfil)
        dist[ini:fin] = np.bitwise_count(x.view(np.uint8)).sum(axis=1, dtype=np.uint32)
    dist[vistas[candidatos] | (popcounts[candidatos] == 0)] = NUM_BITS
    top = np.argsort(dist, kind="stable")[:TOP_K]
    return candidatos[top], m


# ---------------------------------------------------------------------------
# Experimento
# ---------------------------------------------------------------------------
def main():
    print("1. Cargando artefactos y muestreando usuarios...")
    _, id_a_idx, movie_vectors, popcounts, num_movies = ef.cargar()
    # Semilla fija (SEED=42 dentro de muestrear_usuarios). Pedimos algunos
    # usuarios de más porque la función descarta los que no tienen suficiente
    # historial o relevancias en el split de prueba.
    usuarios, _ = ef.muestrear_usuarios(
        "ml-32m/ratings.csv", id_a_idx, n=N_USUARIOS + 5
    )
    uids = list(usuarios)[:N_USUARIOS]
    print(f"   {len(uids)} usuarios | {num_movies:,} películas")

    print("2. Construyendo el índice LSH (una sola vez)...")
    claves, pelis = construir_indice(movie_vectors)

    # Perfiles y vistas: el perfil usa la ponderación alpha=1.8, beta=1.5 de
    # evaluacion_final.construir_perfil.
    print("3. Preparando perfiles y referencia exacta...")
    perfiles, vistas, exactos, lat_exacta = [], [], [], []
    for uid in uids:
        ti, tr, _, _, _ = usuarios[uid]
        perfil, vistos = ef.construir_perfil(ti, tr, movie_vectors, num_movies)
        perfiles.append(perfil)
        vistas.append(vistos)
    # Calentamiento: la primera pasada sobre el memmap es la más lenta.
    ef.distancias(movie_vectors, perfiles[0])
    for perfil, vistos in zip(perfiles, vistas):
        t0 = time.perf_counter()
        d = ef.distancias(movie_vectors, perfil)
        top = ef.candidatos(d, vistos, popcounts)
        lat_exacta.append((time.perf_counter() - t0) * 1000)
        exactos.append(set(int(x) for x in top))
    print(f"   exacto: {np.mean(lat_exacta):.1f} ms/usuario")

    def medir_b(b):
        bandas = seleccionar_bandas(b)
        recalls, candidatos_n, latencias = [], [], []
        for perfil, vistos, ref in zip(perfiles, vistas, exactos):
            t0 = time.perf_counter()
            cand = generar_candidatos(perfil, bandas, claves, pelis)
            top, m = verificar(movie_vectors, cand, perfil, vistos, popcounts)
            latencias.append((time.perf_counter() - t0) * 1000)
            candidatos_n.append(m)
            recalls.append(len(set(int(x) for x in top) & ref) / TOP_K)
        return {
            "b": b,
            "cand": float(np.mean(candidatos_n)),
            "recall": float(np.mean(recalls)),
            "lat": float(np.mean(latencias)),
        }

    print("4. Evaluando LSH...")
    resultados = [medir_b(b) for b in REJILLA_B]
    if resultados[0]["recall"] < 0.50:
        print(f"   recall@64 bajo ({resultados[0]['recall']*100:.1f}%): "
              f"se añade b={B_EXTRA} para mostrar la compensación.")
        resultados.append(medir_b(B_EXTRA))

    exacto_ms = float(np.mean(lat_exacta))
    filas = []
    for r in resultados:
        speed = exacto_ms / r["lat"] if r["lat"] > 0 else float("inf")
        filas.append((
            r["b"],
            f"{r['cand']:.0f}",
            f"{r['recall'] * 100:.1f}",
            f"{r['lat']:.1f}",
            f"{exacto_ms:.1f}",
            f"{speed:.2f}x",
        ))

    columnas = ["bandas_b", "candidatos_promedio", "recall_top30_pct",
                "latencia_lsh_ms", "latencia_exacta_ms", "speedup"]
    print("5. Guardando resultados en resultados_final/...")
    guardar_tabla(
        filas, "tabla_lsh", columnas,
        "Índice LSH por bandas frente al escaneo exacto (20 usuarios, top-30).",
        "tab:lsh",
    )

    bs = [r[0] for r in filas]
    recalls = [float(r[2]) for r in filas]
    speeds = [float(r[5].rstrip("x")) for r in filas]
    fig, ax1 = plt.subplots(figsize=(7.0, 4.0))
    ax1.plot(bs, recalls, "o-", color="#1f77b4", label="Recall@30 (%)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(bs)
    ax1.set_xticklabels([str(b) for b in bs])
    ax1.set_xlabel("Bandas consultadas b")
    ax1.set_ylabel("Recall@30 (%)", color="#1f77b4")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(bs, speeds, "s--", color="#b22222", label="Speedup")
    ax2.set_ylabel("Speedup vs. escaneo exacto", color="#b22222")
    guardar_figura(fig, "lsh_recall_latencia")

    print("\n=== Resumen final (medias sobre 20 usuarios) ===")
    print(" | ".join(columnas))
    for fila in filas:
        print(" | ".join(str(v) for v in fila))
    assert all(r["recall"] > 0 for r in resultados), "recall nulo: revisar el índice"
    print("\nTabla y figura escritas en resultados_final/ (tabla_lsh.*, "
          "lsh_recall_latencia.png).")


if __name__ == "__main__":
    main()
