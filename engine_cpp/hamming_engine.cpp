#include <vector>
#include <array>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <queue>
#include <random>

constexpr size_t NUM_BITS = 65536;
constexpr size_t NUM_WORDS = NUM_BITS / 64; // 1,024 palabras de 64 bits
constexpr size_t TOP_K = 30;                // se conservan 30 candidatos
constexpr size_t SLICE_START = 0;          // sintonizado: muestrear desde el top-30 completo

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

struct alignas(64) PackedBitVector {
    uint64_t words[NUM_WORDS] = {0};
};

// Orden "mejor primero": mayor score y, en empate, menor índice.
// std::priority_queue coloca en el tope el elemento mayor según este orden,
// es decir, el peor candidato; ése es el que se descarta al superar TOP_K.
struct MejorPrimero {
    bool operator()(const Candidate& a, const Candidate& b) const {
        if (a.score != b.score) return a.score > b.score;
        return a.movie_idx < b.movie_idx;
    }
};

using TopHeap = std::priority_queue<Candidate, std::vector<Candidate>, MejorPrimero>;

inline bool es_mejor(const Candidate& a, const Candidate& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.movie_idx < b.movie_idx;
}

// Inserta un candidato manteniendo como máximo los TOP_K mejores.
inline void ofrecer_candidato(TopHeap& heap, const Candidate& candidato) {
    if (heap.size() < TOP_K) {
        heap.push(candidato);
        return;
    }
    // El tope es el peor de los conservados; se reemplaza si llega algo mejor.
    if (es_mejor(candidato, heap.top())) {
        heap.pop();
        heap.push(candidato);
    }
}

// 1. Ponderación no lineal según rating explícito w(r)
inline float weight_rating(float r) {
    if (r > 3.0f) return std::pow(r - 3.0f, 1.8f);
    if (r < 3.0f) return -std::pow(3.0f - r, 2.5f);
    return 0.0f;
}

// 2. Acumulación continua de preferencias y máscara directa de películas vistas.
//    La máscara sustituye a un unordered_set: evita una búsqueda hash por
//    película en el bucle de consulta.
std::vector<float> accumulate_user_preferences(
    const uint64_t* movie_vectors,
    const uint32_t* watched_indices,
    const float* watched_ratings,
    size_t num_watched,
    size_t num_movies,
    std::vector<uint8_t>& out_watched
) {
    std::vector<float> user_acc(NUM_BITS, 0.0f);
    out_watched.assign(num_movies, 0);

    for (size_t i = 0; i < num_watched; ++i) {
        uint32_t m_idx = watched_indices[i];
        out_watched[m_idx] = 1;

        float w = weight_rating(watched_ratings[i]);
        if (w == 0.0f) continue;

        const uint64_t* m_vec = movie_vectors + (static_cast<size_t>(m_idx) * NUM_WORDS);
        for (size_t word = 0; word < NUM_WORDS; ++word) {
            uint64_t bits = m_vec[word];
            while (bits) {
                int bit_pos = __builtin_ctzll(bits);
                user_acc[word * 64 + bit_pos] += w;
                bits &= (bits - 1);
            }
        }
    }
    return user_acc;
}

// 3. Binarización estricta (> 0 -> 1, <= 0 -> 0) y empaquetado en palabras de 64 bits
PackedBitVector binarize_profile(const std::vector<float>& user_acc) {
    PackedBitVector user_bin;
    for (size_t word = 0; word < NUM_WORDS; ++word) {
        uint64_t packed = 0;
        for (size_t b = 0; b < 64; ++b) {
            if (user_acc[word * 64 + b] > 0.0f) {
                packed |= (1ULL << b);
            }
        }
        user_bin.words[word] = packed;
    }
    return user_bin;
}

// 4. Búsqueda paralela por distancia de Hamming (excluyendo vistas y sin tags).
//    movie_popcounts viene precalculado del ETL: permite saltar las películas
//    sin tags antes del bucle y calcula una sola popcount por palabra.
//    movie_popularity (opcional, NULL si no se usa) es la popularidad normalizada
//    en [0,1]; popularity_weight es lambda en score = Sim_H + lambda*pop.
std::vector<Candidate> find_hamming_candidates(
    const uint64_t* movie_vectors,
    const uint16_t* movie_popcounts,
    const float* movie_popularity,
    size_t num_movies,
    const PackedBitVector& user_bin,
    const std::vector<uint8_t>& watched,
    float popularity_weight
) {
    TopHeap global;
    std::vector<TopHeap> locales;

    #pragma omp parallel
    {
        TopHeap local;

        #pragma omp for nowait
        for (size_t m = 0; m < num_movies; ++m) {
            if (watched[m] || movie_popcounts[m] == 0) continue;

            const uint64_t* m_vec = movie_vectors + (m * NUM_WORDS);
            uint32_t dist = 0;
            for (size_t w = 0; w < NUM_WORDS; ++w) {
                dist += __builtin_popcountll(user_bin.words[w] ^ m_vec[w]);
            }
            double sim = 1.0 - static_cast<double>(dist) / NUM_BITS;
            double pop = (movie_popularity != nullptr) ? movie_popularity[m] : 0.0;
            double score = sim + static_cast<double>(popularity_weight) * pop;
            ofrecer_candidato(local, {static_cast<uint32_t>(m), dist, score});
        }

        #pragma omp critical
        locales.push_back(std::move(local));
    }

    for (auto& local : locales) {
        while (!local.empty()) {
            ofrecer_candidato(global, local.top());
            local.pop();
        }
    }

    // El heap devuelve el peor primero; se invierte para dejar el mejor al frente.
    std::vector<Candidate> candidatos;
    candidatos.reserve(global.size());
    while (!global.empty()) {
        candidatos.push_back(global.top());
        global.pop();
    }
    std::reverse(candidatos.begin(), candidatos.end());
    return candidatos;
}

// 5. Segmento de candidatos [slice_start..30] (sintonizado: slice_start = 0)
std::vector<Candidate> select_candidate_slice(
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

// 6. Cálculo de probabilidades Softmax con Temperatura T sobre Sim_H = 1 - (D_H / d)
std::vector<double> compute_softmax_probs(
    const std::vector<Candidate>& slice,
    float temperature
) {
    size_t len = slice.size();
    std::vector<double> logits(len);
    double max_logit = -1e9;

    for (size_t i = 0; i < len; ++i) {
        logits[i] = slice[i].score / static_cast<double>(temperature);
        if (logits[i] > max_logit) max_logit = logits[i];
    }

    std::vector<double> probs(len);
    double sum_exp = 0.0;
    for (size_t i = 0; i < len; ++i) {
        probs[i] = std::exp(logits[i] - max_logit);
        sum_exp += probs[i];
    }
    for (size_t i = 0; i < len; ++i) {
        probs[i] /= sum_exp;
    }

    return probs;
}

// 7. Muestreo estocástico sin reemplazo y ordenamiento final de mayor a menor afinidad
std::vector<RankedResult> sample_and_rank(
    const std::vector<Candidate>& slice,
    const std::vector<double>& probs,
    uint32_t seed
) {
    size_t len = slice.size();
    std::vector<double> weights = probs;
    std::mt19937 rng(seed);
    std::vector<RankedResult> ranked;
    ranked.reserve(len);

    const size_t n_out = std::min<size_t>(20, len);
    for (size_t k = 0; k < n_out; ++k) {
        std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
        size_t chosen = dist(rng);

        ranked.push_back({
            slice[chosen].movie_idx,
            slice[chosen].hamming_dist,
            static_cast<float>(probs[chosen])
        });

        weights[chosen] = 0.0;
    }

    std::sort(
        ranked.begin(),
        ranked.end(),
        [](const RankedResult& a, const RankedResult& b) {
            if (a.prob != b.prob) return a.prob > b.prob;
            return a.movie_idx < b.movie_idx;
        }
    );

    return ranked;
}

// Punto de entrada FFI para Python (Orquestador limpio)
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
    std::vector<uint8_t> watched;

    auto user_acc   = accumulate_user_preferences(
        movie_vectors, watched_indices, watched_ratings,
        num_watched, num_movies, watched
    );
    auto user_bin   = binarize_profile(user_acc);
    auto candidatos = find_hamming_candidates(
        movie_vectors, movie_popcounts, movie_popularity,
        num_movies, user_bin, watched, popularity_weight
    );
    auto slice      = select_candidate_slice(candidatos);

    if (slice.empty()) return;

    auto probs      = compute_softmax_probs(slice, temperature);
    auto final_list = sample_and_rank(slice, probs, seed);

    const size_t n_write = std::min<size_t>(20, final_list.size());
    for (size_t k = 0; k < n_write; ++k) {
        out_top20_indices[k] = final_list[k].movie_idx;
        out_top20_dists[k]   = final_list[k].hamming_dist;
        out_top20_probs[k]   = final_list[k].prob;
    }
}

} // extern "C"
