#pragma once

#include "../record.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <ctime>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace workload {
using powersort::Record;
using Rows = std::vector<Record>;
using std::size_t;
using std::uint32_t;
using std::uint64_t;

inline constexpr uint32_t payload_multiplier = 2654435761u;
inline constexpr std::array<std::string_view, 7> families = {
    "random32", "ties16", "runs16", "near", "streak12", "sorted", "descending"
};
inline constexpr std::array sizes = {4096u, 65536u, 262144u};
inline constexpr std::array seeds = {241u, 457u, 883u};

inline uint64_t cpu_ns() {
    timespec now{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now))
        throw std::runtime_error("thread CPU clock unavailable");
    return uint64_t(now.tv_sec) * 1000000000 + now.tv_nsec;
}

inline Rows generate(std::string_view family, size_t n, uint32_t seed) {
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
    for (size_t i = 0; i < n; ++i) rows[i] = {uint32_t(i) * payload_multiplier, keys[i]};
    return rows;
}

} // namespace workload
