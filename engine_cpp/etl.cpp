// ETL del recomendador: lee los CSV de MovieLens y genera tres artefactos:
//   - movie_vectors.bin: un vector binario de 2^16 bits por película (tags hasheados)
//   - movie_popcounts.bin: bits encendidos por película (u16)
//   - metadata.bin: índices, títulos e historiales de usuario (formato bincode)

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

constexpr size_t NUM_BITS = 1 << 16;       // 65.536 bits por película
constexpr size_t NUM_BYTES = NUM_BITS / 8; // 8.192 bytes por película

struct Rating {
    uint32_t movie_idx;
    float rating;
};

using MovieIdToIndex = std::unordered_map<uint32_t, uint32_t>;
using UserRatings = std::unordered_map<uint32_t, std::vector<Rating>>;

// ---------- utilidades binarias (little-endian, compatible con bincode v1) ----------

template <typename T>
void escribir_le(std::ofstream& out, T valor) {
    out.write(reinterpret_cast<const char*>(&valor), sizeof(T));
}

void escribir_u64(std::ofstream& out, uint64_t valor) { escribir_le(out, valor); }
void escribir_u32(std::ofstream& out, uint32_t valor) { escribir_le(out, valor); }
void escribir_u16(std::ofstream& out, uint16_t valor) { escribir_le(out, valor); }
void escribir_f32(std::ofstream& out, float valor) { escribir_le(out, valor); }

void escribir_string(std::ofstream& out, const std::string& texto) {
    escribir_u64(out, static_cast<uint64_t>(texto.size()));
    out.write(texto.data(), static_cast<std::streamsize>(texto.size()));
}

// ---------- CSV simple (soporta campos entre comillas) ----------

std::vector<std::string> parsear_linea_csv(const std::string& linea) {
    std::vector<std::string> campos;
    std::string campo;
    bool entre_comillas = false;

    for (size_t i = 0; i < linea.size(); ++i) {
        char c = linea[i];
        if (entre_comillas) {
            if (c == '"') {
                // Comilla escapada "" dentro de un campo entrecomillado.
                if (i + 1 < linea.size() && linea[i + 1] == '"') {
                    campo.push_back('"');
                    ++i;
                } else {
                    entre_comillas = false;
                }
            } else {
                campo.push_back(c);
            }
        } else {
            if (c == '"') {
                entre_comillas = true;
            } else if (c == ',') {
                campos.push_back(campo);
                campo.clear();
            } else if (c == '\r' || c == '\n') {
                // ignorar saltos de línea finales
            } else {
                campo.push_back(c);
            }
        }
    }
    campos.push_back(campo);
    return campos;
}

// Lee un CSV y llama a `fn(columnas)` por cada fila (salta encabezado).
template <typename Fn>
void leer_csv(const fs::path& ruta, Fn fn) {
    std::ifstream in(ruta);
    if (!in) {
        throw std::runtime_error("No se pudo abrir: " + ruta.string());
    }

    std::string linea;
    if (!std::getline(in, linea)) return; // encabezado

    while (std::getline(in, linea)) {
        if (linea.empty()) continue;
        // Manejar filas con salto de línea dentro de comillas (raro, pero seguro).
        while (std::count(linea.begin(), linea.end(), '"') % 2 != 0) {
            std::string extra;
            if (!std::getline(in, extra)) break;
            linea += "\n";
            linea += extra;
        }
        fn(parsear_linea_csv(linea));
    }
}

// ---------- normalización y hash ----------

// Limpieza compartida con analisis_datos.py:
// recortar, colapsar espacios internos y pasar a minúsculas.
std::string normalizar_tag(const std::string& tag) {
    std::string salida;
    salida.reserve(tag.size());

    bool en_espacio = true; // para recortar espacios iniciales
    for (unsigned char c : tag) {
        if (std::isspace(c)) {
            if (!en_espacio && !salida.empty()) {
                salida.push_back(' ');
                en_espacio = true;
            }
        } else {
            salida.push_back(static_cast<char>(std::tolower(c)));
            en_espacio = false;
        }
    }

    // Recortar espacio final si quedó uno.
    if (!salida.empty() && salida.back() == ' ') salida.pop_back();
    return salida;
}

// MurmurHash3 x86_32 (seed configurable), mismo algoritmo usado por el ETL.
uint32_t murmur3_32(const uint8_t* data, size_t len, uint32_t seed) {
    const uint32_t c1 = 0xcc9e2d51;
    const uint32_t c2 = 0x1b873593;
    uint32_t h1 = seed;

    const size_t nblocks = len / 4;
    for (size_t i = 0; i < nblocks; ++i) {
        uint32_t k1;
        std::memcpy(&k1, data + i * 4, sizeof(uint32_t)); // little-endian
        k1 *= c1;
        k1 = (k1 << 15) | (k1 >> 17);
        k1 *= c2;

        h1 ^= k1;
        h1 = (h1 << 13) | (h1 >> 19);
        h1 = h1 * 5 + 0xe6546b64;
    }

    const uint8_t* tail = data + nblocks * 4;
    uint32_t k1 = 0;
    switch (len & 3) {
        case 3: k1 ^= static_cast<uint32_t>(tail[2]) << 16; [[fallthrough]];
        case 2: k1 ^= static_cast<uint32_t>(tail[1]) << 8;  [[fallthrough]];
        case 1:
            k1 ^= static_cast<uint32_t>(tail[0]);
            k1 *= c1;
            k1 = (k1 << 15) | (k1 >> 17);
            k1 *= c2;
            h1 ^= k1;
    }

    h1 ^= static_cast<uint32_t>(len);
    // fmix32
    h1 ^= h1 >> 16;
    h1 *= 0x85ebca6b;
    h1 ^= h1 >> 13;
    h1 *= 0xc2b2ae35;
    h1 ^= h1 >> 16;
    return h1;
}

size_t hash_tag(const std::string& tag) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(tag.data());
    return static_cast<size_t>(murmur3_32(bytes, tag.size(), 0)) % NUM_BITS;
}

// ---------- etapas del ETL ----------

void leer_catalogo(
    const fs::path& ruta_datos,
    MovieIdToIndex& movie_id_to_idx,
    std::vector<uint32_t>& idx_to_movie_id,
    std::vector<std::string>& movie_titles
) {
    std::cout << "1. Leyendo catálogo de películas (movies.csv)...\n";

    leer_csv(ruta_datos / "movies.csv", [&](const std::vector<std::string>& cols) {
        if (cols.size() < 2) return;
        uint32_t movie_id = static_cast<uint32_t>(std::stoul(cols[0]));
        std::string titulo = cols[1];

        uint32_t idx = static_cast<uint32_t>(idx_to_movie_id.size());
        movie_id_to_idx[movie_id] = idx;
        idx_to_movie_id.push_back(movie_id);
        movie_titles.push_back(std::move(titulo));
    });
}

std::vector<uint8_t> construir_vectores(
    const fs::path& ruta_datos,
    const MovieIdToIndex& movie_id_to_idx,
    size_t num_movies
) {
    std::cout << "2. Procesando tags con MurmurHash3 (tags.csv)...\n";
    std::vector<uint8_t> movie_vectors(num_movies * NUM_BYTES, 0);

    leer_csv(ruta_datos / "tags.csv", [&](const std::vector<std::string>& cols) {
        if (cols.size() < 3) return;
        uint32_t movie_id = static_cast<uint32_t>(std::stoul(cols[1]));
        auto it = movie_id_to_idx.find(movie_id);
        if (it == movie_id_to_idx.end()) return;

        std::string tag = normalizar_tag(cols[2]);
        if (tag.empty()) return;

        size_t bit = hash_tag(tag);
        size_t byte = bit / 8;
        size_t offset = bit % 8;
        movie_vectors[static_cast<size_t>(it->second) * NUM_BYTES + byte] |=
            static_cast<uint8_t>(1u << offset);
    });

    return movie_vectors;
}

UserRatings indexar_ratings(
    const fs::path& ruta_datos,
    const MovieIdToIndex& movie_id_to_idx
) {
    std::cout << "3. Indexando historial de usuarios (ratings.csv)...\n";
    UserRatings user_ratings;

    leer_csv(ruta_datos / "ratings.csv", [&](const std::vector<std::string>& cols) {
        if (cols.size() < 3) return;
        uint32_t user_id = static_cast<uint32_t>(std::stoul(cols[0]));
        uint32_t movie_id = static_cast<uint32_t>(std::stoul(cols[1]));
        float rating = std::stof(cols[2]);

        auto it = movie_id_to_idx.find(movie_id);
        if (it == movie_id_to_idx.end()) return;

        user_ratings[user_id].push_back({it->second, rating});
    });

    return user_ratings;
}

void guardar_artefactos(
    const fs::path& ruta_salida,
    const std::vector<uint8_t>& movie_vectors,
    const std::vector<uint32_t>& idx_to_movie_id,
    const std::vector<std::string>& movie_titles,
    const UserRatings& user_ratings
) {
    std::cout << "4. Guardando archivos binarios en " << ruta_salida.string() << "...\n";

    // movie_vectors.bin
    {
        std::ofstream out(ruta_salida / "movie_vectors.bin", std::ios::binary);
        if (!out) throw std::runtime_error("No se pudo crear movie_vectors.bin");
        out.write(reinterpret_cast<const char*>(movie_vectors.data()),
                  static_cast<std::streamsize>(movie_vectors.size()));
    }

    // movie_popcounts.bin (u16 por película)
    std::cout << "   Precalculando popcount de cada película...\n";
    {
        std::ofstream out(ruta_salida / "movie_popcounts.bin", std::ios::binary);
        if (!out) throw std::runtime_error("No se pudo crear movie_popcounts.bin");
        for (size_t i = 0; i < idx_to_movie_id.size(); ++i) {
            const uint8_t* base = movie_vectors.data() + i * NUM_BYTES;
            uint32_t total = 0;
            for (size_t b = 0; b < NUM_BYTES; ++b) {
                total += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(base[b])));
            }
            uint16_t total16 = static_cast<uint16_t>(std::min<uint32_t>(total, 65535u));
            escribir_u16(out, total16);
        }
    }

    // metadata.bin (formato bincode v1: Vec<u32>, Vec<String>, HashMap<u32, Vec<(u32,f32)>>)
    {
        std::ofstream out(ruta_salida / "metadata.bin", std::ios::binary);
        if (!out) throw std::runtime_error("No se pudo crear metadata.bin");

        escribir_u64(out, idx_to_movie_id.size());
        for (uint32_t id : idx_to_movie_id) escribir_u32(out, id);

        escribir_u64(out, movie_titles.size());
        for (const auto& titulo : movie_titles) escribir_string(out, titulo);

        escribir_u64(out, user_ratings.size());
        for (const auto& [user_id, historial] : user_ratings) {
            escribir_u32(out, user_id);
            escribir_u64(out, historial.size());
            for (const auto& r : historial) {
                escribir_u32(out, r.movie_idx);
                escribir_f32(out, r.rating);
            }
        }
    }
}

fs::path resolver_ruta_datos(const std::string& argumento) {
    fs::path ruta = argumento.empty() ? fs::path("../ml-32m") : fs::path(argumento);
    if (!fs::exists(ruta / "movies.csv") && fs::exists(ruta / "ml-32m" / "movies.csv")) {
        return ruta / "ml-32m";
    }
    return ruta;
}

int main(int argc, char** argv) {
    try {
        auto inicio = std::chrono::steady_clock::now();

        std::string arg_datos = (argc > 1) ? argv[1] : "";
        std::string arg_salida = (argc > 2) ? argv[2] : "../artifacts";

        fs::path ruta_datos = resolver_ruta_datos(arg_datos);
        fs::path ruta_salida = arg_salida;
        fs::create_directories(ruta_salida);

        MovieIdToIndex movie_id_to_idx;
        std::vector<uint32_t> idx_to_movie_id;
        std::vector<std::string> movie_titles;

        leer_catalogo(ruta_datos, movie_id_to_idx, idx_to_movie_id, movie_titles);
        auto movie_vectors = construir_vectores(ruta_datos, movie_id_to_idx, idx_to_movie_id.size());
        auto user_ratings = indexar_ratings(ruta_datos, movie_id_to_idx);
        guardar_artefactos(ruta_salida, movie_vectors, idx_to_movie_id, movie_titles, user_ratings);

        auto fin = std::chrono::steady_clock::now();
        double segundos = std::chrono::duration<double>(fin - inicio).count();
        std::cout << "ETL finalizado en " << std::fixed << std::setprecision(2) << segundos
                  << "s | " << idx_to_movie_id.size() << " películas | "
                  << user_ratings.size() << " usuarios indexados.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
