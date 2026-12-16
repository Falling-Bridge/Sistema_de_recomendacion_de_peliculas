//! ETL del recomendador: lee los CSV de MovieLens y genera tres artefactos:
//!   - movie_vectors.bin: un vector binario de 2^16 bits por película (tags hasheados),
//!   - movie_popcounts.bin: bits encendidos por película (u16),
//!   - metadata.bin: índices, títulos e historiales de usuario (bincode).

use murmur3::murmur3_32;
use std::collections::HashMap;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const NUM_BITS: usize = 1 << 16;        // 65.536 bits por película
const NUM_BYTES: usize = NUM_BITS / 8;  // 8.192 bytes por película

type MovieIdToIndex = HashMap<u32, u32>;
type UserRatings = HashMap<u32, Vec<(u32, f32)>>;

// Limpieza compartida con analisis_datos.py:
// recortar, colapsar espacios internos y pasar a minúsculas.
fn normalizar_tag(tag: &str) -> String {
    tag.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn hash_tag(tag: &str) -> usize {
    let hash = murmur3_32(&mut Cursor::new(tag.as_bytes()), 0).unwrap_or(0);
    (hash as usize) % NUM_BITS
}

// 1. Leer catálogo de películas (movies.csv).
fn leer_catalogo(
    ruta_datos: &Path,
) -> Result<(MovieIdToIndex, Vec<u32>, Vec<String>), Box<dyn Error>> {
    println!("1. Leyendo catálogo de películas (movies.csv)...");

    let mut reader = csv::Reader::from_path(ruta_datos.join("movies.csv"))?;
    let mut movie_id_to_idx: MovieIdToIndex = HashMap::new();
    let mut idx_to_movie_id: Vec<u32> = Vec::new();
    let mut movie_titles: Vec<String> = Vec::new();

    for result in reader.records() {
        let record = result?;
        let movie_id: u32 = record[0].parse()?;
        let titulo = record[1].to_string();
        let idx = idx_to_movie_id.len() as u32;

        movie_id_to_idx.insert(movie_id, idx);
        idx_to_movie_id.push(movie_id);
        movie_titles.push(titulo);
    }

    Ok((movie_id_to_idx, idx_to_movie_id, movie_titles))
}

// 2. Convertir tags en bits mediante MurmurHash3 (tags.csv).
fn construir_vectores(
    ruta_datos: &Path,
    movie_id_to_idx: &MovieIdToIndex,
    num_movies: usize,
) -> Result<Vec<u8>, Box<dyn Error>> {
    println!("2. Procesando tags con MurmurHash3 (tags.csv)...");

    let mut movie_vectors = vec![0u8; num_movies * NUM_BYTES];
    let mut reader = csv::Reader::from_path(ruta_datos.join("tags.csv"))?;

    for result in reader.records() {
        let record = result?;
        let movie_id: u32 = record[1].parse()?;

        if let Some(&idx) = movie_id_to_idx.get(&movie_id) {
            let tag_normalizado = normalizar_tag(&record[2]);
            if tag_normalizado.is_empty() {
                continue;
            }

            let bit = hash_tag(&tag_normalizado);
            let byte = bit / 8;
            let offset = bit % 8;
            movie_vectors[idx as usize * NUM_BYTES + byte] |= 1 << offset;
        }
    }

    Ok(movie_vectors)
}

// 3. Indexar calificaciones por usuario (ratings.csv).
fn indexar_ratings(
    ruta_datos: &Path,
    movie_id_to_idx: &MovieIdToIndex,
) -> Result<UserRatings, Box<dyn Error>> {
    println!("3. Indexando historial de usuarios (ratings.csv)...");

    let mut reader = csv::Reader::from_path(ruta_datos.join("ratings.csv"))?;
    let mut user_ratings: UserRatings = HashMap::new();

    for result in reader.records() {
        let record = result?;
        let user_id: u32 = record[0].parse()?;
        let movie_id: u32 = record[1].parse()?;
        let rating: f32 = record[2].parse()?;

        if let Some(&movie_idx) = movie_id_to_idx.get(&movie_id) {
            user_ratings
                .entry(user_id)
                .or_default()
                .push((movie_idx, rating));
        }
    }

    Ok(user_ratings)
}

// 4. Escribir los tres artefactos binarios.
fn guardar_artefactos(
    ruta_salida: &Path,
    movie_vectors: &[u8],
    idx_to_movie_id: &[u32],
    movie_titles: &[String],
    user_ratings: &UserRatings,
) -> Result<(), Box<dyn Error>> {
    println!(
        "4. Guardando archivos binarios en {}...",
        ruta_salida.display()
    );

    let mut vec_file = BufWriter::new(File::create(ruta_salida.join("movie_vectors.bin"))?);
    vec_file.write_all(movie_vectors)?;

    // El popcount es estático por película: precalcularlo permite saltar
    // películas sin tags durante la consulta.
    println!("   Precalculando popcount de cada película...");
    let mut pop_file = BufWriter::new(File::create(ruta_salida.join("movie_popcounts.bin"))?);
    for vector in movie_vectors.chunks_exact(NUM_BYTES) {
        let total: u32 = vector
            .iter()
            .map(|byte| byte.count_ones() as u32)
            .sum();
        let total = total.min(u16::MAX as u32) as u16;
        pop_file.write_all(&total.to_le_bytes())?;
    }

    let meta_file = BufWriter::new(File::create(ruta_salida.join("metadata.bin"))?);
    bincode::serialize_into(meta_file, &(idx_to_movie_id, movie_titles, user_ratings))?;

    Ok(())
}

fn resolver_ruta_datos(argumento: Option<&String>) -> PathBuf {
    let ruta = PathBuf::from(argumento.map(String::as_str).unwrap_or("../ml-32m"));

    // Aceptar también el layout anidado ml-32m/ml-32m/ del zip original.
    if !ruta.join("movies.csv").exists() && ruta.join("ml-32m").join("movies.csv").exists() {
        ruta.join("ml-32m")
    } else {
        ruta
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let inicio = Instant::now();
    let args: Vec<String> = std::env::args().collect();

    // Uso: cargo run --release -- [directorio_datos] [directorio_salida]
    let ruta_datos = resolver_ruta_datos(args.get(1));
    let ruta_salida = PathBuf::from(args.get(2).map(String::as_str).unwrap_or("../artifacts"));
    fs::create_dir_all(&ruta_salida)?;

    let (movie_id_to_idx, idx_to_movie_id, movie_titles) = leer_catalogo(&ruta_datos)?;
    let movie_vectors = construir_vectores(
        &ruta_datos,
        &movie_id_to_idx,
        idx_to_movie_id.len(),
    )?;
    let user_ratings = indexar_ratings(&ruta_datos, &movie_id_to_idx)?;
    guardar_artefactos(
        &ruta_salida,
        &movie_vectors,
        &idx_to_movie_id,
        &movie_titles,
        &user_ratings,
    )?;

    println!(
        "ETL finalizado en {:.2}s | {} películas | {} usuarios indexados.",
        inicio.elapsed().as_secs_f64(),
        idx_to_movie_id.len(),
        user_ratings.len()
    );

    Ok(())
}
