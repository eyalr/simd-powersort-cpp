#include "sort4.hpp"
#include "../fourway.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

namespace {
using powersort::Record;
using powersort::runtime::Backend;
namespace runtime = powersort::runtime;
constexpr std::array backends{Backend::vec128,Backend::avx2,Backend::avx512};
constexpr std::array names{"vec128","avx2","avx512"};

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

void check(const std::vector<Record>& input) {
    auto expected = input;
    std::stable_sort(expected.begin(),expected.end(),[](const Record& a, const Record& b) {
        return a.key < b.key;
    });
    auto actual = input;
    runtime::sort4(actual.data(),actual.size());
    require(actual == expected,"automatic runtime dispatch");

    actual = input;
    powersort::sort4(actual.data(),actual.size());
    require(actual == expected,"header and runtime APIs coexist");

    for (std::size_t i = 0; i < backends.size(); ++i) {
        actual = input;
        bool used = runtime::sort4(actual.data(),actual.size(),backends[i]);
        require(used == runtime::supported(backends[i]),"forced backend availability");
        require(actual == (used ? expected : input),names[i]);
    }
}
} // namespace

int main() {
    auto chosen = Backend::vec128;
    for (Backend backend : backends) {
        if (runtime::supported(backend)) chosen = backend;
    }
    require(chosen == runtime::selected_backend(),"fastest available backend");
    std::mt19937 rng(427);
    for (unsigned trial = 0; trial < 200; ++trial) {
        unsigned n = trial < 64 ? trial : rng()%8192;
        std::vector<Record> input(n);
        for (unsigned i = 0; i < n; ++i) {
            std::uint32_t key = rng();
            if (trial%3 == 0) key %= 17;
            if (trial%3 == 1) key = 0x80000000u + key%128;
            input[i] = {i,key};
        }
        check(input);
    }
    std::cout << "Validated runtime dispatch (" << names[static_cast<unsigned>(chosen)] << ").\n";
}
