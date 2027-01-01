#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>

namespace river1 {

constexpr int experts = 1536;
constexpr int top_k = 16;
constexpr int latent = 4096;
constexpr int hidden = 2048;

struct routing {
    std::array<int32_t, top_k> ids;
    std::array<float, top_k> weights;
};

// The caller supplies the reference precision (including BF16 bias rounding after layer zero).
inline routing route(const float * logits, const float * bias) {
    std::array<int32_t, experts> order;
    std::iota(order.begin(), order.end(), 0);
    std::array<float, experts> scores;
    for (int i = 0; i < experts; ++i) {
        scores[i] = logits[i] + bias[i];
        if (!std::isfinite(scores[i])) {
            throw std::invalid_argument("nonfinite router score");
        }
    }
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });

    routing result;
    float sum = 0;
    for (int i = 0; i < top_k; ++i) {
        result.ids[i] = order[i];
        // Bias only affects selection.
        sum += result.weights[i] = 1.0f / (1.0f + std::exp(-logits[order[i]]));
    }
    for (float & weight : result.weights) {
        weight *= 2.5f / (sum + 1e-9f);
    }
    return result;
}

struct engram_layout {
    std::array<uint64_t, 4> multipliers;
    std::array<uint64_t, 24> offsets;
    std::array<uint64_t, 24> primes;
    uint64_t rows;

    // Compressed ids, newest first. The caller pads across document boundaries.
    std::array<uint64_t, 24> addresses(const std::array<uint32_t, 4> & grams) const {
        std::array<uint64_t, 24> result;
        uint64_t rolling = grams[0] * multipliers[0];
        for (size_t shift = 1; shift < grams.size(); ++shift) {
            rolling ^= grams[shift] * multipliers[shift];
            for (size_t head = 0; head < 8; ++head) {
                const size_t j = (shift - 1) * 8 + head;
                if (offsets[j] >= rows || primes[j] == 0 || primes[j] > rows - offsets[j]) {
                    throw std::invalid_argument("invalid Engram bucket");
                }
                result[j] = offsets[j] + rolling % primes[j];
            }
        }
        return result;
    }
};

} // namespace river1
