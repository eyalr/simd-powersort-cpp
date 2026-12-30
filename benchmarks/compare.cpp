// Compare complete sorts of the same records. Intel's column-only time is separate.
#include "../fourway.hpp"
#include "competitors.hpp"
#include "workloads.hpp"
#ifdef POWERSORT_BENCH_INTEL
#include "intel.hpp"
#endif
#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace {
using namespace workload;
struct Method {
    const char* name;
    void (*sort)(Record*, size_t);
    bool stable;
};

constexpr Method methods[] = {
    {"four", powersort::sort4, true},
    {"std_sort", competitors::standard, false},
    {"stable_sort", competitors::stable, true},
    {"pdq", competitors::pdq_default, false},
    {"pdq_branchless", competitors::pdq, false},
    {"radix", competitors::radix, true},
#ifdef POWERSORT_BENCH_INTEL
    {"intel", competitors::intel, false},
    {"columns", nullptr, false},
#endif
};
constexpr unsigned count = std::size(methods);
constexpr unsigned rounds = 24;
static_assert(count % 2 == 0 && count <= 10 && rounds % count == 0);
using Order = std::array<unsigned, count>;

// Even-order Williams design. In each block, each method runs once in
// each position and immediately follows each other method exactly once.
auto schedule(std::mt19937& rng) {
    std::array<Order, rounds> orders;
    Order labels;
    std::iota(labels.begin(), labels.end(), 0u);
    for (unsigned start = 0; start < rounds; start += count) {
        std::shuffle(labels.begin(), labels.end(), rng);
        for (unsigned i = 0; i < count; ++i) {
            for (unsigned j = 0; j < count; ++j) {
                unsigned offset = j % 2 ? (j + 1) / 2 : count - j / 2;
                orders[start + i][j] = labels[(i + offset) % count];
            }
        }
        std::shuffle(orders.begin() + start, orders.begin() + start + count, rng);
    }
    return orders;
}

// Each payload encodes a distinct input position. Equal keys may move only
// for the unstable methods. Check the complete permutation in both cases.
void verify(const Rows& input, const Rows& expected, const Rows& result,
            std::vector<unsigned char>& seen, bool stable) {
    constexpr uint32_t inverse = 244002641u;
    static_assert(inverse * payload_multiplier == 1u);
    std::fill(seen.begin(), seen.end(), 0);
    for (size_t i = 0; i < result.size(); ++i) {
        uint32_t pos = result[i].payload * inverse;
        if (pos >= input.size() || seen[pos] || input[pos] != result[i] ||
            result[i].key != expected[i].key || (stable && result[i] != expected[i]))
            throw std::runtime_error("incorrect key, payload, permutation or tie order");
        seen[pos] = 1;
    }
}

void measure(std::string_view name, size_t n, uint32_t seed, std::mt19937& rng) {
    const auto input = generate(name, n, seed);
    Rows expected = input, work(n);
    competitors::stable(expected.data(), n);
    std::vector<unsigned char> seen(n);
#ifdef POWERSORT_BENCH_INTEL
    std::vector<uint32_t> keys(n), values(n);
#endif
    const auto orders = schedule(rng);
    for (int r = -1; r < int(rounds); ++r) {
        const Order& order = r < 0 ? orders.back() : orders[r];
        std::array<uint64_t, count> elapsed{};
        for (auto m : order) {
#ifdef POWERSORT_BENCH_INTEL
            if (!methods[m].sort) {
                // Diagnostic only. Start and finish in the library's native layout.
                for (size_t i = 0; i < n; ++i) {
                    keys[i] = input[i].key;
                    values[i] = input[i].payload;
                }
                auto t = cpu_ns();
                competitors::intel_columns(keys.data(), values.data(), n);
                elapsed[m] = cpu_ns() - t;
                for (size_t i = 0; i < n; ++i) work[i] = {values[i], keys[i]};
            } else
#endif
            {
                std::copy(input.begin(), input.end(), work.begin());
                auto t = cpu_ns();
                methods[m].sort(work.data(), n);
                elapsed[m] = cpu_ns() - t;
            }
            verify(input, expected, work, seen, methods[m].stable);
            if (!elapsed[m]) throw std::runtime_error("insufficient CPU clock resolution");
        }
        if (r < 0) continue;
        std::printf("%s,%zu,%u,%d,", name.data(), n, unsigned(seed), r);
        for (auto m : order) std::printf("%u", m);
        for (auto t : elapsed) std::printf(",%llu", (unsigned long long)t);
        std::putchar('\n');
    }
}
} // namespace

int main() {
#ifdef POWERSORT_BENCH_INTEL
    auto intel = competitors::intel_backend();
#else
    auto intel = "none";
#endif
    std::fprintf(stderr, "%s %s\n", powersort::simd_backend(), intel);
    std::printf("case,n,seed,round,order");
    for (auto method : methods) std::printf(",%s_ns", method.name);
    std::putchar('\n');
    std::mt19937 cases(61813), orders(90210);
    auto patterns = workload::families;
    for (auto n : workload::sizes)
        for (auto seed : workload::seeds) {
            std::shuffle(patterns.begin(), patterns.end(), cases);
            for (auto name : patterns) measure(name, n, seed, orders);
        }
    return std::fflush(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
