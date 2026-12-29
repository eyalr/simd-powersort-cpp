// Compare stable, binary, run-adaptive Powersort with sort4 on the same records.
#include "../fourway.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using powersort::Record;
using std::size_t;
using Sort = void (*)(Record*, size_t);
using Rows = std::vector<Record>;
using std::uint32_t;
using std::uint64_t;

constexpr Sort methods[] = {
    powersort::sort<false, powersort::Merge::branching>,
    powersort::sort<false, powersort::Merge::scalar>,
    powersort::sort4
};
constexpr std::array<std::string_view, 7> families = {
    "random32", "ties16", "runs16", "near", "streak12", "sorted", "descending"
};
constexpr unsigned rounds = 12;

uint64_t cpu_ns() {
    timespec now{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now))
        throw std::runtime_error("thread CPU clock unavailable");
    return uint64_t(now.tv_sec) * 1000000000 + now.tv_nsec;
}

Rows generate(std::string_view family, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> keys(n);
    for (auto& k : keys) k = rng();
    if (family == "ties16") {
        for (auto& k : keys) k %= 16;
    } else if (family == "runs16") {
        for (size_t i = 0; i < n; i += n / 16)
            std::sort(keys.begin() + i, keys.begin() + i + n / 16);
    } else if (family == "streak12") {
        // Rank order alternates between the two runs every 12 records.
        // Small random gaps vary the keys while preserving that order.
        uint32_t value = 0;
        size_t out = 0;
        std::vector<uint32_t> other;
        for (size_t i = 0; i < n; ++i) {
            value += 1 + rng() % 4;
            if ((i / 12) % 2 == 0) keys[out++] = value;
            else other.push_back(value);
        }
        std::copy(other.begin(), other.end(), keys.begin() + out);
    } else if (family != "random32") {
        std::sort(keys.begin(), keys.end());
        if (family == "descending") std::reverse(keys.begin(), keys.end());
        if (family == "near") {
            for (size_t i = 0; i < n / 1000; ++i) {
                auto a = rng() % n;
                auto b = rng() % n;
                std::swap(keys[a], keys[b]);
            }
        }
    }
    Rows rows(n);
    for (size_t i = 0; i < n; ++i) rows[i] = {uint32_t(i) * 2654435761u, keys[i]};
    return rows;
}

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
    auto patterns = families;
    for (auto n : {4096u, 65536u, 262144u})
        for (unsigned seed : {241u, 457u, 883u}) {
            std::shuffle(patterns.begin(), patterns.end(), random);
            for (auto name : patterns) measure(name, n, seed, random);
        }
    return std::fflush(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
