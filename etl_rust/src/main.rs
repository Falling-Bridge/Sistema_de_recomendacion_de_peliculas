use murmur3::murmur3_32;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Write};
use std::path::PathBuf;
use std::time::Instant;

const NUM_BITS: usize = 1 << 16;      // 65,536 bits
const NUM_BYTES: usize = NUM_BITS / 8; // 8,192 bytes

// Limpieza compartida con analisis_datos.py: recortar, colapsar espacios y minúsculas.
fn normalizar_tag(tag: &str) -> String {
    tag.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn hash_tag_murmur3(tag: &str) -> usize {
    let hash = murmur3_32(&mut Cursor::new(tag.as_bytes()), 0).unwrap_or(0);
    (hash as usize) % NUM_BITS
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start_total = Instant::now();

    // Rutas configurables: cargo run --release -- [directorio_datos] [directorio_salida]
    // Por defecto se mantiene el layout original del proyecto.
    let args: Vec<String> = std::env::args().collect();
    let mut ruta_datos = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("../ml-32m"));
    if !ruta_datos.join("movies.csv").exists()
        && ruta_datos.join("ml-32m").join("movies.csv").exists()
    {
        ruta_datos = ruta_datos.join("ml-32m");
    }
    let ruta_salida = PathBuf::from(args.get(2).map(String::as_str).unwrap_or("../artifacts"));
    fs::create_dir_all(&ruta_salida)?;

    // 1. Leer catálogo de películas
    println!("1. Leyendo catálogo de películas (movies.csv)...");
    let mut movies_rdr = csv::Reader::from_path(ruta_datos.join("movies.csv"))?;
    let mut movie_id_to_idx: HashMap<u32, u32> = HashMap::new(); 
    let mut idx_to_movie_id: Vec<u32> = Vec::new(); 
    let mut movie_titles: Vec<String> = Vec::new();

    for result in movies_rdr.records() {
        let record = result?;
        let mid: u32 = record[0].parse()?;
        let title = record[1].to_string();
        let idx = idx_to_movie_id.len() as u32;

        movie_id_to_idx.insert(mid, idx);
        idx_to_movie_id.push(mid);
        movie_titles.push(title);
    }

    let num_movies = idx_to_movie_id.len();
    let mut movie_vectors = vec![0u8; num_movies * NUM_BYTES];

    // 2. Hashear tags y encender bits
    println!("2. Procesando tags con MurmurHash3 (tags.csv)...");
    let mut tags_rdr = csv::Reader::from_path(ruta_datos.join("tags.csv"))?;
    for result in tags_rdr.records() {
        let record = result?;
        let mid: u32 = record[1].parse()?;
        if let Some(&idx) = movie_id_to_idx.get(&mid) {
            let tag_norm = normalizar_tag(&record[2]);
            if tag_norm.is_empty() {
                continue;
            }
            let bit_idx = hash_tag_murmur3(&tag_norm);
            let byte_idx = bit_idx / 8;
            let bit_offset = bit_idx % 8;
            movie_vectors[(idx as usize) * NUM_BYTES + byte_idx] |= 1 << bit_offset;
        }
    }

    // 3. Indexar 32M de ratings por usuario
    println!("3. Indexando historial de usuarios (ratings.csv)...");
    let mut ratings_rdr = csv::Reader::from_path(ruta_datos.join("ratings.csv"))?;
    let mut user_ratings: HashMap<u32, Vec<(u32, f32)>> = HashMap::new();

    for result in ratings_rdr.records() {
        let record = result?;
        let uid: u32 = record[0].parse()?;
        let mid: u32 = record[1].parse()?;
        let rating: f32 = record[2].parse()?;

        if let Some(&m_idx) = movie_id_to_idx.get(&mid) {
            user_ratings.entry(uid).or_default().push((m_idx, rating));
        }
    }

    // 4. Guardar artefactos binarios en ../artifacts/
    println!("4. Guardando archivos binarios en {}...", ruta_salida.display());
    let mut vec_file = BufWriter::new(File::create(ruta_salida.join("movie_vectors.bin"))?);
    vec_file.write_all(&movie_vectors)?;

    // El número de bits encendidos es estático por película. Guardarlo evita
    // calcularlo en cada consulta y permite saltar las películas sin tags.
    println!("   Precalculando popcount de cada película...");
    let mut pop_file = BufWriter::new(File::create(ruta_salida.join("movie_popcounts.bin"))?);
    for vector in movie_vectors.chunks_exact(NUM_BYTES) {
        let total: u32 = vector.iter().map(|byte| byte.count_ones() as u32).sum();
        let total = total.min(u16::MAX as u32) as u16;
        pop_file.write_all(&total.to_le_bytes())?;
    }

    let meta_file = BufWriter::new(File::create(ruta_salida.join("metadata.bin"))?);
    bincode::serialize_into(meta_file, &(&idx_to_movie_id, &movie_titles, &user_ratings))?;

    println!(
        "ETL finalizado en {:.2}s | {} películas | {} usuarios indexados.",
        start_total.elapsed().as_secs_f64(),
        num_movies,
        user_ratings.len()
    );
    Ok(())
}