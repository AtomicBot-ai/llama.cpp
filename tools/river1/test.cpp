#include "river1.h"
#include <limits>

int main() {
    using namespace river1;
    std::array<float, experts> x{}, b{};
    x.back() = -2;
    b.back() = 3;
    auto r = route(x.data(), b.data());
    if (r.ids.front() != 1535 || r.ids.back() != 14 || r.weights.front() >= r.weights.back()) {
        return 1;
    }
    if (std::abs(std::accumulate(r.weights.begin(), r.weights.end(), 0.0f) - 2.5f) > 1e-5f) {
        return 2;
    }
    x[0] = std::numeric_limits<float>::quiet_NaN();
    try {
        route(x.data(), b.data());
        return 3;
    } catch (const std::invalid_argument &) {}
    engram_layout table{{1, 2, 3, 4}, {}, {}, 240};
    for (size_t j = 0; j < 24; ++j) {
        table.offsets[j] = j * 10;
        table.primes[j] = 7;
    }
    auto rows = table.addresses({4, 3, 2, 1});
    if (rows[0] != 2 || rows[8] != 84 || rows[23] != 230) {
        return 4;
    }
    table.primes.back() = 11;
    try {
        table.addresses({1, 2, 3, 4});
        return 5;
    } catch (const std::invalid_argument &) {}
    return 0;
}
