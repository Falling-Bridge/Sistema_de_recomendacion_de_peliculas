// Motor de recomendación basado en distancia de Hamming.
//
// Etapas de una consulta:
//   1. Acumular los ratings del usuario en un vector de 2^16 floats.
//   2. Binarizar el perfil (> 0 -> 1).
//   3. Calcular la distancia de Hamming con OpenMP y conservar el top-30.
//   4. Seleccionar el segmento de candidatos que se va a muestrear.
//   5. Calcular probabilidades softmax con temperatura.
//   6. Muestrear 20 candidatos sin reemplazo y ordenarlos.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <random>
#include <vector>

constexpr size_t NUM_BITS = 65536;
constexpr size_t NUM_WORDS = NUM_BITS / 64;  // 1.024 palabras de 64 bits
constexpr size_t TOP_K = 30;                 // candidatos que se conservan
constexpr size_t SLICE_START = 0;            // sintonizado: muestrear desde el top-30 completo
constexpr size_t NUM_RESULTS = 20;           // recomendaciones que se devuelven

struct Candidate {
    uint32_t movie_idx;
    uint32_t hamming_dist;
    double score;  // Sim_H + lambda * popularidad normalizada; mayor es mejor
};

struct RankedResult {
    uint32_t movie_idx;
    uint32_t hamming_dist;
    float prob;
};

struct alignas(64) PerfilBinario {
    uint64_t words[NUM_WORDS] = {0};
};

// Orden "mejor primero": mayor score y, en empate, menor índice.
inline bool es_mejor(const Candidate& a, const Candidate& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.movie_idx < b.movie_idx;
}

// std::priority_queue deja en el tope el elemento "mayor" según el comparador.
// Con es_mejor, ese tope es el peor candidato del heap: el que se descarta
// cuando llega un candidato mejor.
struct ComparadorHeap {
    bool operator()(const Candidate& a, const Candidate& b) const {
        return es_mejor(a, b);
    }
};

using HeapCandidatos =
    std::priority_queue<Candidate, std::vector<Candidate>, ComparadorHeap>;

// Inserta un candidato manteniendo como máximo los TOP_K mejores.
inline void ofrecer_candidato(HeapCandidatos& heap, const Candidate& candidato) {
    if (heap.size() < TOP_K) {
        heap.push(candidato);
        return;
    }
    if (es_mejor(candidato, heap.top())) {
        heap.pop();
        heap.push(candidato);
    }
}

// Peso no lineal según el rating explícito.
// Las líneas de std::pow mantienen el formato que espera aplicar_hiperparametros.py.
inline float weight_rating(float r) {
    if (r > 3.0f) return std::pow(r - 3.0f, 1.8f);
    if (r < 3.0f) return -std::pow(3.0f - r, 2.5f);
    return 0.0f;
}

inline uint32_t hamming_distance(
    const PerfilBinario& perfil,
    const uint64_t* vector_pelicula
) {
    uint32_t distancia = 0;
    for (size_t w = 0; w < NUM_WORDS; ++w) {
        distancia += __builtin_popcountll(perfil.words[w] ^ vector_pelicula[w]);
    }
    return distancia;
}

// 1. Acumular preferencias y marcar las películas ya vistas.
//    La máscara "vistas" evita hacer búsquedas hash dentro del bucle de consulta.
std::vector<float> acumular_preferencias(
    const uint64_t* movie_vectors,
    const uint32_t* watched_indices,
    const float* watched_ratings,
    size_t num_watched,
    size_t num_movies,
    std::vector<uint8_t>& vistas
) {
    std::vector<float> acumulador(NUM_BITS, 0.0f);
    vistas.assign(num_movies, 0);

    for (size_t i = 0; i < num_watched; ++i) {
        uint32_t m_idx = watched_indices[i];
        vistas[m_idx] = 1;

        float w = weight_rating(watched_ratings[i]);
        if (w == 0.0f) continue;

        const uint64_t* vector_pelicula =
            movie_vectors + static_cast<size_t>(m_idx) * NUM_WORDS;

        for (size_t word = 0; word < NUM_WORDS; ++word) {
            uint64_t bits = vector_pelicula[word];
            while (bits) {
                int bit = __builtin_ctzll(bits);
                acumulador[word * 64 + bit] += w;
                bits &= (bits - 1);
            }
        }
    }

    return acumulador;
}

// 2. Binarizar el perfil: un bit queda encendido si su suma es > 0.
PerfilBinario binarizar_perfil(const std::vector<float>& acumulador) {
    PerfilBinario perfil;

    for (size_t word = 0; word < NUM_WORDS; ++word) {
        uint64_t packed = 0;
        for (size_t bit = 0; bit < 64; ++bit) {
            if (acumulador[word * 64 + bit] > 0.0f) {
                packed |= (1ULL << bit);
            }
        }
        perfil.words[word] = packed;
    }

    return perfil;
}

// 3. Recorrer el catálogo en paralelo y conservar los TOP_K mejores candidatos
//    por hilo; luego fusionar los heaps locales en uno global.
std::vector<Candidate> buscar_candidatos(
    const uint64_t* movie_vectors,
    const uint16_t* movie_popcounts,
    const float* movie_popularity,
    size_t num_movies,
    const PerfilBinario& perfil,
    const std::vector<uint8_t>& vistas,
    float popularity_weight
) {
    std::vector<HeapCandidatos> heaps_por_hilo;

    #pragma omp parallel
    {
        HeapCandidatos heap_local;

        #pragma omp for nowait
        for (size_t m = 0; m < num_movies; ++m) {
            // Saltar películas ya vistas o sin tags (popcount = 0).
            if (vistas[m] || movie_popcounts[m] == 0) continue;

            uint32_t distancia = hamming_distance(
                perfil, movie_vectors + m * NUM_WORDS
            );
            double similitud = 1.0 - static_cast<double>(distancia) / NUM_BITS;
            double popularidad =
                (movie_popularity != nullptr) ? movie_popularity[m] : 0.0;
            double score =
                similitud + static_cast<double>(popularity_weight) * popularidad;

            ofrecer_candidato(
                heap_local,
                {static_cast<uint32_t>(m), distancia, score}
            );
        }

        #pragma omp critical
        heaps_por_hilo.push_back(std::move(heap_local));
    }

    HeapCandidatos heap_global;
    for (auto& heap_local : heaps_por_hilo) {
        while (!heap_local.empty()) {
            ofrecer_candidato(heap_global, heap_local.top());
            heap_local.pop();
        }
    }

    // El heap devuelve el peor primero: invertir para dejar el mejor al frente.
    std::vector<Candidate> candidatos;
    candidatos.reserve(heap_global.size());
    while (!heap_global.empty()) {
        candidatos.push_back(heap_global.top());
        heap_global.pop();
    }
    std::reverse(candidatos.begin(), candidatos.end());

    return candidatos;
}

// 4. Seleccionar el segmento [slice_start, TOP_K) de los candidatos.
std::vector<Candidate> seleccionar_slice(
    const std::vector<Candidate>& candidatos,
    size_t slice_start = SLICE_START,
    size_t max_rank = TOP_K
) {
    size_t top_n = std::min<size_t>(max_rank, candidatos.size());
    if (top_n <= slice_start) return {};

    return std::vector<Candidate>(
        candidatos.begin() + slice_start,
        candidatos.begin() + top_n
    );
}

// 5. Calcular probabilidades softmax con temperatura sobre el score.
std::vector<double> calcular_probabilidades(
    const std::vector<Candidate>& slice,
    float temperature
) {
    size_t n = slice.size();

    std::vector<double> logits(n);
    double max_logit = -1e9;
    for (size_t i = 0; i < n; ++i) {
        logits[i] = slice[i].score / static_cast<double>(temperature);
        max_logit = std::max(max_logit, logits[i]);
    }

    std::vector<double> probs(n);
    double suma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        probs[i] = std::exp(logits[i] - max_logit);
        suma += probs[i];
    }
    for (double& p : probs) p /= suma;

    return probs;
}

// 6. Muestrear NUM_RESULTS candidatos sin reemplazo y ordenarlos por probabilidad.
std::vector<RankedResult> muestrear_y_ordenar(
    const std::vector<Candidate>& slice,
    const std::vector<double>& probs,
    uint32_t seed
) {
    std::vector<double> pesos = probs;
    std::mt19937 rng(seed);

    std::vector<RankedResult> ranking;
    const size_t n_out = std::min(NUM_RESULTS, slice.size());
    ranking.reserve(n_out);

    for (size_t k = 0; k < n_out; ++k) {
        std::discrete_distribution<size_t> dist(pesos.begin(), pesos.end());
        size_t elegido = dist(rng);

        ranking.push_back({
            slice[elegido].movie_idx,
            slice[elegido].hamming_dist,
            static_cast<float>(probs[elegido])
        });

        pesos[elegido] = 0.0;  // sin reemplazo
    }

    std::sort(
        ranking.begin(),
        ranking.end(),
        [](const RankedResult& a, const RankedResult& b) {
            if (a.prob != b.prob) return a.prob > b.prob;
            return a.movie_idx < b.movie_idx;
        }
    );

    return ranking;
}

// Punto de entrada FFI para Python.
extern "C" {

void recommend_for_user(
    const uint64_t* movie_vectors,
    const uint16_t* movie_popcounts,
    const float* movie_popularity,
    size_t num_movies,
    const uint32_t* watched_indices,
    const float* watched_ratings,
    size_t num_watched,
    float temperature,
    float popularity_weight,
    uint32_t seed,
    uint32_t* out_top20_indices,
    uint32_t* out_top20_dists,
    float* out_top20_probs
) {
    std::vector<uint8_t> vistas;

    auto acumulador = acumular_preferencias(
        movie_vectors, watched_indices, watched_ratings,
        num_watched, num_movies, vistas
    );
    auto perfil = binarizar_perfil(acumulador);
    auto candidatos = buscar_candidatos(
        movie_vectors, movie_popcounts, movie_popularity,
        num_movies, perfil, vistas, popularity_weight
    );
    auto slice = seleccionar_slice(candidatos);
    if (slice.empty()) return;

    auto probs = calcular_probabilidades(slice, temperature);
    auto ranking = muestrear_y_ordenar(slice, probs, seed);

    const size_t n_write = std::min(NUM_RESULTS, ranking.size());
    for (size_t k = 0; k < n_write; ++k) {
        out_top20_indices[k] = ranking[k].movie_idx;
        out_top20_dists[k] = ranking[k].hamming_dist;
        out_top20_probs[k] = ranking[k].prob;
    }
}

}  // extern "C"
