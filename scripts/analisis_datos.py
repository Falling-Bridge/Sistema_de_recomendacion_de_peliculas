"""Avance 1: análisis descriptivo de MovieLens 32M y limpieza de etiquetas.

Uso:
    python3 analisis_datos.py

Lee ml-32m/ y deja las tablas y figuras en resultados_avance/. El muestreo de
ratings se hace por bloques para no cargar los 32 millones de filas en memoria.
"""

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from avance_utils import RUTA_DATOS, guardar_figura, guardar_tabla, normalizar_tag

TAMANO_BLOQUE = 2_000_000


def analizar_ratings():
    """Recuento de calificaciones, usuarios y dispersión, en bloques."""
    conteo = {}
    total = 0
    suma = 0.0
    usuarios = set()
    peliculas = set()

    for bloque in pd.read_csv(
        RUTA_DATOS / "ratings.csv",
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32},
        chunksize=TAMANO_BLOQUE,
    ):
        total += len(bloque)
        suma += float(bloque["rating"].sum())
        for valor, cantidad in bloque["rating"].value_counts().items():
            conteo[float(valor)] = conteo.get(float(valor), 0) + int(cantidad)
        usuarios.update(int(u) for u in bloque["userId"].unique())
        peliculas.update(int(m) for m in bloque["movieId"].unique())

    return {
        "total": total,
        "media": suma / total,
        "conteo": dict(sorted(conteo.items())),
        "usuarios": len(usuarios),
        "peliculas": len(peliculas),
    }


def analizar_tags(ratings_info):
    """Extracción, normalización y métricas de limpieza del espacio de tags."""
    tags = pd.read_csv(
        RUTA_DATOS / "tags.csv",
        usecols=["userId", "movieId", "tag"],
        dtype={"userId": np.int32, "movieId": np.int32, "tag": str},
        keep_default_na=False,
    )
    tags["norm"] = tags["tag"].map(normalizar_tag)
    vacias = int((tags["norm"] == "").sum())
    tags = tags[tags["norm"] != ""].copy()

    crudo = tags["tag"]
    norm = tags["norm"]
    longitud = norm.str.len()

    pares = tags[["tag", "norm"]].drop_duplicates()
    variantes = pares.groupby("norm")["tag"].nunique()

    return tags, {
        "aplicaciones": len(tags),
        "usuarios": int(tags["userId"].nunique()),
        "peliculas": int(tags["movieId"].nunique()),
        "distintas_crudas": int(crudo.nunique()),
        "distintas_norm": int(norm.nunique()),
        "bordes": int((crudo != crudo.str.strip()).sum()),
        "espacios_internos": int(crudo.str.contains(r"\S\s{2,}\S", regex=True).sum()),
        "mayusculas": int(crudo.str.contains(r"[A-Z]", regex=True).sum()),
        "formas_con_variantes": int((variantes > 1).sum()),
        "vacias": vacias,
        "duplicados": int(tags.duplicated(["userId", "movieId", "norm"]).sum()),
        "long_media": float(longitud.mean()),
        "long_mediana": float(longitud.median()),
        "long_p95": float(np.percentile(longitud, 95)),
        "long_max": int(longitud.max()),
        "tags_por_pelicula": tags.groupby("movieId")["norm"].nunique(),
        "top_tags": norm.value_counts().head(15),
    }


def main():
    print("1. Analizando ratings (32 M de filas, por bloques)...")
    ratings_info = analizar_ratings()

    print("2. Extrayendo y limpiando etiquetas (tags.csv)...")
    tags, tags_info = analizar_tags(ratings_info)

    print("3. Escribiendo tablas y figuras en resultados_avance/...")
    num_peliculas = len(
        pd.read_csv(RUTA_DATOS / "movies.csv", usecols=["movieId"])
    )
    dispersion = 100.0 * ratings_info["total"] / (ratings_info["usuarios"] * ratings_info["peliculas"])

    guardar_tabla(
        [
            ("Películas en movies.csv", f"{num_peliculas:,}"),
            ("Calificaciones", f"{ratings_info['total']:,}"),
            ("Usuarios con calificaciones", f"{ratings_info['usuarios']:,}"),
            ("Películas calificadas", f"{ratings_info['peliculas']:,}"),
            ("Calificaciones por usuario", f"{ratings_info['total'] / ratings_info['usuarios']:.2f}"),
            ("Calificaciones por película", f"{ratings_info['total'] / ratings_info['peliculas']:.2f}"),
            ("Dispersión usuario–película (%)", f"{dispersion:.4f}"),
            ("Calificación media", f"{ratings_info['media']:.4f}"),
            ("Aplicaciones de etiquetas", f"{tags_info['aplicaciones']:,}"),
            ("Usuarios con etiquetas", f"{tags_info['usuarios']:,}"),
            ("Películas con etiquetas", f"{tags_info['peliculas']:,}"),
            (
                "Aplicaciones de etiquetas por película etiquetada",
                f"{tags_info['aplicaciones'] / tags_info['peliculas']:.2f}",
            ),
            ("Etiquetas distintas (crudas)", f"{tags_info['distintas_crudas']:,}"),
            ("Etiquetas distintas (normalizadas)", f"{tags_info['distintas_norm']:,}"),
            (
                "Cobertura de tags sobre películas (%)",
                f"{100.0 * tags_info['peliculas'] / num_peliculas:.2f}",
            ),
        ],
        "tabla_descriptiva",
        ["Métrica", "Valor"],
        "Estadísticas descriptivas de MovieLens 32M.",
        "tab:descriptiva",
    )

    guardar_tabla(
        [
            ("Etiquetas con espacios al inicio o final", f"{tags_info['bordes']:,}"),
            ("Etiquetas con espacios internos repetidos", f"{tags_info['espacios_internos']:,}"),
            ("Etiquetas que contienen mayúsculas", f"{tags_info['mayusculas']:,}"),
            (
                "Variantes de caso/espaciado eliminadas",
                f"{tags_info['distintas_crudas'] - tags_info['distintas_norm']:,}",
            ),
            ("Formas normalizadas con más de una variante", f"{tags_info['formas_con_variantes']:,}"),
            ("Etiquetas vacías descartadas", f"{tags_info['vacias']:,}"),
            ("Duplicados usuario–película–etiqueta", f"{tags_info['duplicados']:,}"),
            ("Longitud media (caracteres)", f"{tags_info['long_media']:.2f}"),
            ("Longitud mediana (caracteres)", f"{tags_info['long_mediana']:.0f}"),
            ("Longitud p95 (caracteres)", f"{tags_info['long_p95']:.0f}"),
            ("Longitud máxima (caracteres)", f"{tags_info['long_max']:,}"),
        ],
        "tabla_limpieza",
        ["Métrica", "Valor"],
        "Efecto de la limpieza de etiquetas (recortar, colapsar espacios y minúsculas).",
        "tab:limpieza",
    )

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    valores = list(ratings_info["conteo"].values())
    ax.bar([str(v) for v in ratings_info["conteo"]], valores, color="#3568a8")
    ax.set_xlabel("Calificación")
    ax.set_ylabel("Cantidad")
    ax.set_yscale("log")
    ax.set_title("Distribución de calificaciones (escala logarítmica)")
    ax.grid(axis="y", alpha=0.3)
    guardar_figura(fig, "distribucion_ratings")

    por_pelicula = tags_info["tags_por_pelicula"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(np.log10(por_pelicula.to_numpy() + 1), bins=40, color="#2e8b72")
    ax.set_xlabel(r"$\log_{10}(1+$ etiquetas distintas por película$)$")
    ax.set_ylabel("Películas")
    ax.set_title("Etiquetas por película etiquetada")
    ax.grid(alpha=0.3)
    guardar_figura(fig, "tags_por_pelicula")

    longitudes = tags["norm"].str.len().to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(longitudes[longitudes <= 60], bins=30, color="#b07a2e")
    ax.set_xlabel("Longitud de la etiqueta normalizada (caracteres)")
    ax.set_ylabel("Aplicaciones")
    ax.set_title("Longitud de etiquetas (longitudes ≤ 60)")
    ax.grid(alpha=0.3)
    guardar_figura(fig, "longitud_tags")

    top = tags_info["top_tags"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh(top.index, top.to_numpy(), color="#7a4fa3")
    ax.set_xlabel("Aplicaciones")
    ax.set_title("15 etiquetas más frecuentes")
    ax.grid(axis="x", alpha=0.3)
    guardar_figura(fig, "top_tags")

    print(f"Listo: {tags_info['aplicaciones']:,} aplicaciones, "
          f"{tags_info['distintas_norm']:,} etiquetas distintas normalizadas.")


if __name__ == "__main__":
    main()
