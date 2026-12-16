// Versión de referencia (sin optimizaciones) usada como baseline en el
// benchmark de velocidad. Implementa el mismo algoritmo y la misma FFI que
// hamming_engine.cpp, pero:
//   - usa unordered_set para las películas vistas,
//   - no salta las películas sin tags,
//   - ordena todos los candidatos en lugar de mantener un top-K acotado,
//   - es de un solo hilo (sin OpenMP).
// Con la misma semilla devuelve exactamente el mismo top-20 que la versión
// optimizada; sólo cambia el costo computacional.

#include <vector>
#include <array>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <unordered_set>
#include <random>

constexpr size_t NUM_BITS = 65536;
constexpr size_t NUM_WORDS = NUM_BITS / 64;
constexpr size_t TOP_K = 30;
constexpr size_t SLICE_START = 0;

struct Candidate {
    uint32_t movie_idx;
    uint32_t hamming_dist;
    double score;
};

inline float weight_rating(float r) {
    if (r > 3.0f) return std::pow(r - 3.0f, 1.8f);
    if (r < 3.0f) return -std::pow(3.0f - r, 2.5f);
    return 0.0f;
}

extern "C" {

void recommend_for_user(
    const uint64_t* movie_vectors,
    const uint16_t* /*movie_popcounts*/,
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
    std::vector<float> user_acc(NUM_BITS, 0.0f);
    std::unordered_set<uint32_t> watched;

    for (size_t i = 0; i < num_watched; ++i) {
        uint32_t m = watched_indices[i];
        watched.insert(m);
        float w = weight_rating(watched_ratings[i]);
        if (w == 0.0f) continue;
        const uint64_t* vec = movie_vectors + static_cast<size_t>(m) * NUM_WORDS;
        for (size_t word = 0; word < NUM_WORDS; ++word) {
            uint64_t bits = vec[word];
            while (bits) {
                int bit = __builtin_ctzll(bits);
                user_acc[word * 64 + bit] += w;
                bits &= (bits - 1);
            }
        }
    }

    std::array<uint64_t, NUM_WORDS> user_bin{};
    for (size_t word = 0; word < NUM_WORDS; ++word) {
        uint64_t packed = 0;
        for (size_t b = 0; b < 64; ++b)
            if (user_acc[word * 64 + b] > 0.0f) packed |= (1ULL << b);
        user_bin[word] = packed;
    }

    std::vector<Candidate> all;
    all.reserve(num_movies);
    for (size_t m = 0; m < num_movies; ++m) {
        if (watched.count(static_cast<uint32_t>(m))) continue;
        const uint64_t* vec = movie_vectors + m * NUM_WORDS;
        uint32_t dist = 0;
        for (size_t w = 0; w < NUM_WORDS; ++w)
            dist += __builtin_popcountll(user_bin[w] ^ vec[w]);
        double sim = 1.0 - static_cast<double>(dist) / NUM_BITS;
        double pop = (movie_popularity != nullptr) ? movie_popularity[m] : 0.0;
        double score = sim + static_cast<double>(popularity_weight) * pop;
        all.push_back({static_cast<uint32_t>(m), dist, score});
    }
    std::sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.movie_idx < b.movie_idx;
    });

    size_t top = std::min(TOP_K, all.size());
    if (top <= SLICE_START) return;
    std::vector<Candidate> slice(all.begin() + SLICE_START, all.begin() + top);

    std::vector<double> logits(slice.size());
    double max_logit = -1e9;
    for (size_t i = 0; i < slice.size(); ++i) {
        logits[i] = slice[i].score / static_cast<double>(temperature);
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    std::vector<double> probs(slice.size());
    double sum = 0.0;
    for (size_t i = 0; i < slice.size(); ++i) {
        probs[i] = std::exp(logits[i] - max_logit);
        sum += probs[i];
    }
    for (double& p : probs) p /= sum;

    std::mt19937 rng(seed);
    struct Resultado { uint32_t idx, dist; float prob; };
    std::vector<Resultado> elegidos;
    const size_t n_out = std::min<size_t>(20, slice.size());
    for (size_t k = 0; k < n_out; ++k) {
        std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
        size_t chosen = dist(rng);
        elegidos.push_back({slice[chosen].movie_idx, slice[chosen].hamming_dist,
                            static_cast<float>(probs[chosen])});
        probs[chosen] = 0.0;
    }
    std::sort(elegidos.begin(), elegidos.end(), [](const Resultado& a, const Resultado& b) {
        if (a.prob != b.prob) return a.prob > b.prob;
        return a.idx < b.idx;
    });
    for (size_t k = 0; k < elegidos.size(); ++k) {
        out_top20_indices[k] = elegidos[k].idx;
        out_top20_dists[k] = elegidos[k].dist;
        out_top20_probs[k] = elegidos[k].prob;
    }
}

} // extern "C"
