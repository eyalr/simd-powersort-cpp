// Build the two Intel entry points in separate shared objects so that their
// template specializations cannot be merged by the linker.
#ifdef ENTRY
#include "../intel.hpp"
extern "C" __attribute__((visibility("default")))
void ENTRY(powersort::Record* input, std::size_t n) {
    competitors::intel(input, n);
}
#else
#include "../../fourway.hpp"
#include "../workloads.hpp"
#include <cstdio>
#include <cstdlib>

using namespace workload;

extern "C" void stock(Record*, size_t);
extern "C" void split(Record*, size_t);

void measure(std::string_view family, size_t n, uint32_t seed, std::mt19937& order_rng) {
    using Sort = void (*)(Record*, size_t);
    constexpr Sort sorts[] = {powersort::sort4, stock, split};
    const auto input = generate(family, n, seed);
    auto expected = input;
    std::stable_sort(expected.begin(), expected.end(),
                     [](Record a, Record b) { return a.key < b.key; });
    Rows work(n), other(n);
    std::vector<unsigned char> seen(n);
    std::array<unsigned, 3> order{0, 1, 2};
    constexpr uint32_t inverse = 244002641u;
    static_assert(inverse * payload_multiplier == 1u);
    for (int r = -1; r < 12; ++r) {
        if (r % 6 == 0) std::shuffle(order.begin(), order.end(), order_rng);
        uint64_t elapsed[3]{};
        bool first = true;
        for (auto id : order) {
            std::copy(input.begin(), input.end(), work.begin());
            auto t = cpu_ns();
            sorts[id](work.data(), n);
            elapsed[id] = cpu_ns() - t;
            std::fill(seen.begin(), seen.end(), 0);
            for (size_t i = 0; i < n; ++i) {
                auto pos = work[i].payload * inverse;
                if (pos >= n || seen[pos] || work[i] != input[pos] ||
                    work[i].key != expected[i].key)
                    throw std::runtime_error("wrong permutation or key");
                seen[pos] = 1;
            }
            if (id == 0) {
                if (work != expected) throw std::runtime_error("stability error");
            } else if (first) {
                other = work;
                first = false;
            } else if (work != other) {
                throw std::runtime_error("store change altered the output");
            }
        }
        if (r >= 0)
            std::printf("%s,%zu,%u,%d,%u%u%u,%llu,%llu,%llu\n",
                family.data(), n, unsigned(seed), r, order[0], order[1], order[2],
                (unsigned long long)elapsed[0], (unsigned long long)elapsed[1],
                (unsigned long long)elapsed[2]);
        std::next_permutation(order.begin(), order.end());
    }
}

int main() {
    std::puts("case,n,seed,round,order,four_ns,stock_ns,split_ns");
    std::mt19937 cases(61813), orders(518);
    auto patterns = families;
    for (auto n : sizes)
        for (auto seed : seeds) {
            std::shuffle(patterns.begin(), patterns.end(), cases);
            for (auto family : patterns) measure(family, n, seed, orders);
        }
    return std::fflush(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
#endif
