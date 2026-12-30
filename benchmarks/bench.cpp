// Compare stable, binary, run-adaptive Powersort with sort4 on the same records.
#include "../fourway.hpp"
#include "workloads.hpp"
#include <cstdio>
#include <cstdlib>

namespace {
using namespace workload;
using Sort = void (*)(Record*, size_t);

constexpr Sort methods[] = {
    powersort::sort<false, powersort::Merge::branching>,
    powersort::sort<false, powersort::Merge::scalar>,
    powersort::sort4
};
constexpr unsigned rounds = 12;

void measure(std::string_view name, size_t n, uint32_t seed, std::mt19937& rng) {
    auto input = generate(name, n, seed);
    auto expected = input;
    std::stable_sort(expected.begin(), expected.end(),
                     [](Record a, Record b) { return a.key < b.key; });
    Rows work(n);
    std::array<unsigned,3> order{0, 1, 2};
    auto trial = [&](int round) {
        uint64_t elapsed[3]{};
        for (unsigned m : order) {
            std::copy(input.begin(), input.end(), work.begin());
            auto t = cpu_ns();
            methods[m](work.data(), n);
            elapsed[m] = cpu_ns() - t;
            if (expected != work || elapsed[m] == 0)
                throw std::runtime_error("wrong key/payload order or clock resolution too low");
        }
        if (round >= 0)
            std::printf("%s,%zu,%u,%d,%u%u%u,%llu,%llu,%llu\n",
                        name.data(), n, unsigned(seed), round, order[0], order[1], order[2],
                        (unsigned long long)elapsed[0], (unsigned long long)elapsed[1],
                        (unsigned long long)elapsed[2]);
    };
    trial(-1);
    // Each group of six contains every permutation once.
    for (unsigned r = 0; r < rounds; ++r) {
        if (r % 6 == 0) std::shuffle(order.begin(), order.end(), rng);
        trial(int(r));
        std::next_permutation(order.begin(), order.end());
    }
}
} // namespace

int main() {
    std::fprintf(stderr, "%s\n", powersort::simd_backend());
    std::puts("case,n,seed,round,order,regular_ns,conditional_ns,four_ns");
    std::mt19937 random(61813);
    auto patterns = workload::families;
    for (auto n : workload::sizes)
        for (unsigned seed : workload::seeds) {
            std::shuffle(patterns.begin(), patterns.end(), random);
            for (auto name : patterns) measure(name, n, seed, random);
        }
    return std::fflush(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
