#include "leaves.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

namespace {
using powersort::Record;
using powersort::uint32_t;
using Records = std::vector<Record>;

void check(const Records& input) {
    auto expected = input;
    auto actual = input;
    auto expected_end = powersort::detail::make_run<true>(expected.data(), expected.size());
    auto actual_end = powersort::opt::make_run(actual.data(), actual.size());
    if (actual_end != expected_end || actual != expected) {
        std::cerr << "Input of " << input.size() << " records, expected run length "
                  << expected_end << ", got " << actual_end << '\n';
        std::abort();
    }
}

void exhaustive_short_inputs() {
    for (unsigned pattern = 0; pattern < 65536; ++pattern) {
        Records data;
        for (unsigned i = 0; i < 8; ++i) {
            data.emplace_back(i, (pattern >> (2*i)) & 3);
        }
        check(data);
    }
}

void randomized_inputs() {
    std::mt19937 rng(716);
    for (unsigned trial = 0; trial < 500000; ++trial) {
        Records data;
        unsigned n = rng() % 256;
        uint32_t key = rng();
        for (unsigned i = 0; i < n; ++i) {
            switch (trial % 6) {
            case 0: key -= rng() % 2; break;
            case 1: key -= rng() % 20; break;
            case 2: key += rng() % 2; break;
            case 3: key = rng() % 20; break;
            case 4: key = rng(); break;
            case 5: if (rng() % 15 == 0) --key; break;
            }
            data.emplace_back(i, key);
        }
        if (n && trial % 20 == 0) data[rng() % n].key = rng();
        check(data);
    }
}

void descending_plateaus() {
    for (unsigned n = 0; n < 256; ++n) {
        for (unsigned width = 1; width < 140; ++width) {
            Records data;
            for (unsigned i = 0; i < n; ++i) data.emplace_back(i, UINT32_MAX - i/width);
            check(data);
        }
    }

    // A longer plateau, a singleton, or an ascending edge can end the
    // paired prefix at either alignment of the four-record scan.
    for (unsigned pairs = 2; pairs < 64; ++pairs) {
        for (unsigned width = 1; width <= 8; ++width) {
            Records data;
            for (unsigned i = 0; i < 2*pairs; ++i)
                data.emplace_back(0x9e3779b9u * i,256-i/2);
            for (unsigned i = 0; i < width; ++i)
                data.emplace_back(0x7f4a7c15u * i,256-pairs);
            check(data);
            data.emplace_back(0xffffffffu,512);
            check(data);
        }
    }
}

#if POWERSORT_VEC128 || defined(__AVX2__) || defined(__AVX512F__)
using CompactBlock = std::array<Record,32>;
constexpr uint32_t compact_span = 1u << 27;

void check_compact(const CompactBlock& input) {
    auto less_key = [](const Record& a, const Record& b) { return a.key < b.key; };
    auto [minimum, maximum] = std::minmax_element(input.begin(), input.end(), less_key);
    const bool eligible = maximum->key - minimum->key < compact_span;

    std::array<Record,34> expected{};
    expected.front() = {0x12345678,0x87654321};
    expected.back() = {0xfedcba98,0x89abcdef};
    std::copy(input.begin(), input.end(), expected.begin()+1);
    auto actual = expected;
    if (eligible) std::stable_sort(expected.begin()+1, expected.end()-1, less_key);

#if defined(__AVX512F__)
    bool accepted = powersort::opt::compact512::sort32(actual.data()+1);
#elif POWERSORT_VEC128
    bool accepted = powersort::vec128::compact::sort32(actual.data()+1);
#else
    bool accepted = powersort::opt::compact::sort32(actual.data()+1);
#endif
    if (accepted != eligible || actual != expected) {
        std::cerr << "Compact leaf failed for keys " << minimum->key << " through "
                  << maximum->key << ", expected acceptance " << eligible
                  << ", got " << accepted << '\n';
        std::abort();
    }
}

CompactBlock compact_input(std::mt19937& rng, uint32_t low, uint32_t high,
                           unsigned low_slot, unsigned high_slot) {
    std::uniform_int_distribution<uint32_t> key(low,high);
    std::array<uint32_t,8> palette;
    for (auto& entry : palette) entry = key(rng);
    CompactBlock input;
    for (unsigned i = 0; i < input.size(); ++i) {
        input[i] = {i * 0x9e3779b9u, palette[rng() % palette.size()]};
    }
    input[low_slot].key = low;
    input[high_slot].key = high;
    return input;
}

void compact_leaves() {
    std::mt19937 rng(943);
    unsigned cases = 0;
    for (uint32_t width : {0u, 1u, 7u, compact_span-1, compact_span, compact_span+1,
                          compact_span+4096, UINT32_MAX}) {
        uint32_t max_base = UINT32_MAX-width;
        for (uint32_t base : {0u, max_base/2, max_base}) {
            check_compact(compact_input(rng,base,base+width,0,1));
            auto late_endpoints = compact_input(rng,base,base+width,7,27);
            late_endpoints[1].key = late_endpoints[0].key;
            check_compact(late_endpoints);
            cases += 2;
        }
    }
    for (unsigned trial = 0; trial < 256; ++trial) {
        uint32_t width = trial % 2 ? rng() : rng() % compact_span;
        uint32_t base = rng() % (std::uint64_t{UINT32_MAX}-width+1);
        unsigned low_slot = rng() % 32;
        unsigned high_slot = (low_slot+1+rng()%31) % 32;
        check_compact(compact_input(rng,base,base+width,low_slot,high_slot));
        ++cases;
    }
    CompactBlock wrapping;
    for (unsigned i = 0; i < wrapping.size(); ++i) {
        wrapping[i] = {i,UINT32_MAX-7u+i%16u};
    }
    check_compact(wrapping);
    std::cout << cases+1 << " compact leaf cases matched exact eligibility and stable sorting.\n";
}
#endif

#if POWERSORT_VEC128
namespace vec = powersort::vec128;
using Window = std::array<Record, vec::lanes>;
using GuardedWindow = std::array<Record, vec::lanes+2>;
constexpr Record canary{0x12345678u, 0x87654321u};

template<bool Back>
void check_window(const Window& left, const Window& right) {
    std::array<Record, 2*vec::lanes> merged;
    std::merge(left.begin(), left.end(), right.begin(), right.end(), merged.begin(),
               [](Record a, Record b) { return a.key < b.key; });
    auto from = merged.begin()+(Back ? vec::lanes : 0);
    auto remaining_left = static_cast<std::size_t>(std::count_if(
        from, from+vec::lanes, [](Record x) { return x.payload < 0x80000000u; }));
    GuardedWindow result, expected;
    result.fill(canary);
    expected.fill(canary);
    if (remaining_left && remaining_left != vec::lanes)
        std::copy_n(from, vec::lanes, expected.begin()+1);
    auto taken = vec::window<Back>(result.data()+1, left.data(), right.data());
    if (taken != remaining_left || result != expected) {
        std::cerr << "Portable window failed with Back=" << Back << ", expected "
                  << remaining_left << " left records, got " << taken << '\n';
        std::abort();
    }
}

void exhaustive_windows() {
    constexpr std::array<uint32_t, 8> keys{
        0, 1, 2, 0x7fffffffu, 0x80000000u, 0x80000001u, UINT32_MAX-1, UINT32_MAX};
    std::vector<Window> left_windows;
    for (auto a : keys) {
        for (auto b : keys) {
            for (auto c : keys) {
                for (auto d : keys) {
                    if (a <= b && b <= c && c <= d)
                        left_windows.push_back({Record{0x3272u,a}, {9,b}, {267,c}, {19,d}});
                }
            }
        }
    }
    for (const auto& left : left_windows) {
        for (auto right : left_windows) {
            for (auto& record : right) record.payload |= 0x80000000u;
            check_window<false>(left, right);
            check_window<true>(left, right);
        }
    }
    std::cout << left_windows.size()*left_windows.size()*2
              << " portable windows matched stable merge and output canaries.\n";
}

void threshold_masks() {
    for (uint32_t key : {0u, 1u, 0x7fffffffu, 0x80000000u, UINT32_MAX-1, UINT32_MAX}) {
        for (bool include_equal : {false, true}) {
            for (unsigned fail = 0; fail < (1u << vec::lanes); ++fail) {
                // These extreme limits admit only a single possible comparison mask.
                if (include_equal && key == UINT32_MAX && fail != 0) continue;
                if (!include_equal && key == 0 && fail != (1u << vec::lanes)-1) continue;
                Window data;
                std::size_t expected = vec::lanes;
                for (std::size_t i = 0; i < vec::lanes; ++i) {
                    bool exceeds = fail & (1u << i);
                    uint32_t lane_key = include_equal ? key + exceeds : key - !exceeds;
                    data[i] = {static_cast<uint32_t>(0x9e3779b9u*i), lane_key};
                    if (exceeds && i < expected) expected = i;
                }
                if (vec::threshold_prefix(data.data(), key, include_equal) != expected) {
                    std::cerr << "Portable threshold failed with key " << key
                              << ", include_equal=" << include_equal << ", mask=" << fail << '\n';
                    std::abort();
                }
            }
        }
    }
}

template<bool Back>
void check_interleave(const Window& s, const std::array<Record, vec::lanes+1>& t) {
    std::array<Record, 2*vec::lanes+1> merged;
    auto less = [](Record a, Record b) { return a.key < b.key; };
    if constexpr (Back) std::merge(t.begin(), t.end(), s.begin(), s.end(), merged.begin(), less);
    else std::merge(s.begin(), s.end(), t.begin(), t.end(), merged.begin(), less);
    std::array<Record, 2*vec::lanes+2> output, expected;
    output.fill(canary);
    expected.fill(canary);
    auto out = Back ? output.end()-1 : output.begin()+1;
    const Record* s_pos = Back ? s.data()+s.size() : s.data();
    const Record* t_pos = Back ? t.data()+t.size() : t.data();
    std::copy_n(merged.begin()+(Back ? 1 : 0), 2*vec::lanes, expected.begin()+1);
    if (!vec::interleave<Back>(out, s_pos, t_pos) || output != expected) {
        std::cerr << "Portable interleave failed with Back=" << Back << '\n';
        std::abort();
    }

    auto bad_neighbor = t;
    if constexpr (Back) bad_neighbor[0].key = s.front().key+1;
    else bad_neighbor.back().key = s.back().key-1;
    output.fill(canary);
    expected.fill(canary);
    t_pos = Back ? bad_neighbor.data()+bad_neighbor.size() : bad_neighbor.data();
    if (vec::interleave<Back>(out, s_pos, t_pos) || output != expected) {
        std::cerr << "Portable interleave accepted a bad neighbor with Back=" << Back << '\n';
        std::abort();
    }
}

void interleave_lookahead() {
    Window left{{{6,2}, {1,5}, {17,8}, {11,11}}};
    Window right{{{8,3}, {3,6}, {9,9}, {13,12}}};
    check_interleave<false>(left, {{{5,0}, {7,2}, {1,5}, {14,8}, {18,11}}});
    check_interleave<true>(right, {{{4,2}, {0,5}, {7,8}, {2,11}, {15,14}}});
}
#endif
}  // namespace

int main() {
    exhaustive_short_inputs();
    randomized_inputs();
    descending_plateaus();
#if POWERSORT_VEC128 || defined(__AVX2__) || defined(__AVX512F__)
    compact_leaves();
#endif
#if POWERSORT_VEC128
    exhaustive_windows();
    threshold_masks();
    if constexpr (vec::record_interleaving) interleave_lookahead();
#endif
    std::cout << "Run lengths, record order, tie stability, and suffixes match ("
              << powersort::simd_backend() << ").\n";
}
