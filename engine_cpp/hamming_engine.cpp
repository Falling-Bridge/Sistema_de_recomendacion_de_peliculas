#include <vector>
#include <array>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <unordered_set>
#include <random>

constexpr size_t NUM_BITS = 262144;
constexpr size_t NUM_WORDS = NUM_BITS / 64; // 4,096 palabras de 64 bits

struct Candidate {
    uint32_t movie_idx;
    uint32_t hamming_dist;
};

struct RankedResult {
    uint32_t movie_idx;
    uint32_t hamming_dist;
    float prob;
};

struct alignas(64) PackedBitVector {
    uint64_t words[NUM_WORDS] = {0};
};

// 1. Ponderación no lineal según rating explícito w(r)
inline float weight_rating(float r) {
    if (r > 3.0f) return std::pow(r - 3.0f, 1.8f);
    if (r < 3.0f) return -std::pow(3.0f - r, 1.5f);
    return 0.0f;
}

// 2. Acumulación continua de preferencias y registro de películas vistas
std::vector<float> accumulate_user_preferences(
    const uint64_t* movie_vectors,
    const uint32_t* watched_indices,
    const float* watched_ratings,
    size_t num_watched,
    std::unordered_set<uint32_t>& out_watched_set
) {
    std::vector<float> user_acc(NUM_BITS, 0.0f);
    out_watched_set.reserve(num_watched);

    for (size_t i = 0; i < num_watched; ++i) {
        uint32_t m_idx = watched_indices[i];
        out_watched_set.insert(m_idx);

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

// 4. Búsqueda paralela por Distancia de Hamming (excluyendo vistas y sin tags)
std::vector<Candidate> find_hamming_candidates(
    const uint64_t* movie_vectors,
    size_t num_movies,
    const PackedBitVector& user_bin,
    const std::unordered_set<uint32_t>& watched_set
) {
    std::vector<Candidate> candidates;
    candidates.reserve(num_movies);

    #pragma omp parallel
    {
        std::vector<Candidate> local_cands;
        local_cands.reserve(num_movies / 4);

        #pragma omp for nowait
        for (size_t m = 0; m < num_movies; ++m) {
            if (watched_set.count(static_cast<uint32_t>(m))) continue;

            const uint64_t* m_vec = movie_vectors + (m * NUM_WORDS);
            uint32_t dist = 0;
            uint32_t m_pop = 0;

            for (size_t w = 0; w < NUM_WORDS; ++w) {
                dist += __builtin_popcountll(user_bin.words[w] ^ m_vec[w]);
                m_pop += __builtin_popcountll(m_vec[w]);
            }

            if (m_pop == 0) continue;

            local_cands.push_back({static_cast<uint32_t>(m), dist});
        }

        #pragma omp critical
        candidates.insert(candidates.end(), local_cands.begin(), local_cands.end());
    }

    return candidates;
}

// 5. Ordenación parcial del Top 30 y recorte del segmento [11..30]
std::vector<Candidate> select_candidate_slice(
    std::vector<Candidate>& candidates,
    size_t slice_start = 10,
    size_t max_rank = 30
) {
    size_t top_n = std::min<size_t>(max_rank, candidates.size());
    if (top_n <= slice_start) return {};

    std::partial_sort(
        candidates.begin(),
        candidates.begin() + top_n,
        candidates.end(),
        [](const Candidate& a, const Candidate& b) {
            if (a.hamming_dist != b.hamming_dist) return a.hamming_dist < b.hamming_dist;
            return a.movie_idx < b.movie_idx;
        }
    );

    return std::vector<Candidate>(
        candidates.begin() + slice_start,
        candidates.begin() + top_n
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
        double sim_h = 1.0 - (static_cast<double>(slice[i].hamming_dist) / NUM_BITS);
        logits[i] = sim_h / static_cast<double>(temperature);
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

    for (size_t k = 0; k < len; ++k) {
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
    size_t num_movies,
    const uint32_t* watched_indices,
    const float* watched_ratings,
    size_t num_watched,
    float temperature,
    uint32_t seed,
    uint32_t* out_top20_indices,
    uint32_t* out_top20_dists,
    float* out_top20_probs
) {
    std::unordered_set<uint32_t> watched_set;

    auto user_acc   = accumulate_user_preferences(movie_vectors, watched_indices, watched_ratings, num_watched, watched_set);
    auto user_bin   = binarize_profile(user_acc);
    auto candidates = find_hamming_candidates(movie_vectors, num_movies, user_bin, watched_set);
    auto slice      = select_candidate_slice(candidates, 10, 30);

    if (slice.empty()) return;

    auto probs      = compute_softmax_probs(slice, temperature);
    auto final_list = sample_and_rank(slice, probs, seed);

    for (size_t k = 0; k < final_list.size(); ++k) {
        out_top20_indices[k] = final_list[k].movie_idx;
        out_top20_dists[k]   = final_list[k].hamming_dist;
        out_top20_probs[k]   = final_list[k].prob;
    }
}

} // extern "C"