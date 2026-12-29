#include "fourway.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <random>
#include <string_view>
#include <vector>

namespace {
using powersort::Record;
using powersort::size_t;
using powersort::uint32_t;
using Records = std::vector<Record>;

constexpr auto less_key = [](Record left, Record right) { return left.key < right.key; };
constexpr bool simd_enabled = std::string_view(powersort::simd_backend()) != "scalar";

size_t checks = 0;
powersort::FourWayStats coverage;
std::mt19937 rng(439573);

void require(bool condition, const char* label) {
    if (!condition) {
        std::fprintf(stderr,"%s failed at check %zu\n",label,checks);
        std::exit(EXIT_FAILURE);
    }
}

void verify(const Records& actual, const Records& expected, const char* label) {
    auto mismatch = std::mismatch(actual.begin(),actual.end(),expected.begin(),expected.end());
    if (mismatch.first != actual.end() && mismatch.second != expected.end()) {
        std::fprintf(stderr,
            "%s at n=%zu, index %zu, got (%u,%u), expected (%u,%u)\n",
            label,actual.size(),static_cast<size_t>(mismatch.first-actual.begin()),
            mismatch.first->key,mismatch.first->payload,
            mismatch.second->key,mismatch.second->payload);
    }
    require(actual == expected,label);
    ++checks;
}

powersort::FourWayStats check_sort(const Records& input) {
    Records expected = input;
    std::stable_sort(expected.begin(),expected.end(),less_key);

    Records actual = input;
    powersort::sort(actual.data(),actual.size());
    verify(actual,expected,"frozen binary Powersort");

    actual = input;
    powersort::sort4(actual.data(),actual.size());
    verify(actual,expected,"four-way Powersort");

    actual = input;
    powersort::FourWayStats stats{1,1,1,1,1,1};
    powersort::sort4(actual.data(),actual.size(),stats);
    verify(actual,expected,"four-way Powersort with diagnostics");
    coverage.binary_nodes += stats.binary_nodes;
    coverage.ternary_nodes += stats.ternary_nodes;
    coverage.quaternary_nodes += stats.quaternary_nodes;
    coverage.fused_nodes += stats.fused_nodes;
    coverage.direct_nodes += stats.direct_nodes;
    coverage.binary_dispatch += stats.binary_dispatch;
    return stats;
}

Records tied_runs(std::initializer_list<size_t> lengths) {
    Records result;
    for (size_t length : lengths) {
        for (size_t i=0; i<length; ++i) {
            // Every run reaches the same extrema, with ties and a drop at
            // each concatenation boundary. Payloads identify original order.
            uint32_t key = static_cast<uint32_t>(7*i/(length-1));
            result.push_back({0x9e3779b9u*static_cast<uint32_t>(result.size()),key});
        }
    }
    return result;
}

#if defined(__AVX2__) && !defined(__AVX512F__)
// Every interleaving of eight left and eight right records, then the
// same streams with ties across the sign boundary and both extremes.
void test_avx2_windows() {
    using powersort::fourway_detail::merge_window;
    constexpr uint32_t keys[] = {0, 0x7fffffffu, 0x80000000u, UINT32_MAX};
    size_t cases = 0;
    for (unsigned pattern = 0; pattern < (1u<<16); ++pattern) {
        if (std::popcount(pattern) != 8) continue;
        for (bool ties : {false, true}) {
            std::array<Record,8> left, right;
            size_t l = 0, r = 0;
            for (unsigned i = 0; i < 16; ++i) {
                auto& slot = pattern & (1u<<i) ? left[l++] : right[r++];
                slot = {0x9e3779b9u*i, ties ? keys[i/4] : i};
            }
            std::array<Record,16> merged;
            std::merge(left.begin(),left.end(),right.begin(),right.end(),merged.begin(),less_key);
            for (bool back : {false,true}) {
                auto start = merged.begin() + (back ? 8 : 0);
                size_t count = std::count_if(start,start+8,[&](Record v) {
                    return std::find(left.begin(),left.end(),v) != left.end();
                });
                std::array<Record,10> out, expected;
                out.fill({0xcafef00du,0xfeedfaceu});
                expected = out;
                if (count && count != 8) std::copy_n(start,8,expected.begin()+1);
                auto window = back ? merge_window<true> : merge_window<false>;
                require(window(out.data()+1,left.data(),right.data()) == count && out == expected,
                        "AVX2 window routing, one-sided bypass and canaries");
                ++cases;
            }
        }
    }
    std::printf("Passed %zu AVX2 window checks.\n",cases);
}
#endif

void test_schedule() {
    const auto empty = check_sort({});
    require(empty.binary_nodes == 0 && empty.ternary_nodes == 0 &&
            empty.quaternary_nodes == 0 && empty.fused_nodes == 0 &&
            empty.direct_nodes == 0 && empty.binary_dispatch == 0,"reset empty diagnostics");

    // Four equal runs have binary boundary powers 2,1,2. They must collapse
    // as one quaternary node because the first two binary digits form one
    // base-4 digit.
    using powersort::detail::power;
    require(power(0,32,64,128) == 2 && power(32,64,96,128) == 1 &&
            power(64,96,128,128) == 2,"coincident base-4 boundary powers");
    for (const auto& input : {tied_runs({32,32,32,32}),tied_runs({40,40,32,32})}) {
        const auto stats = check_sort(input);
        require(stats.binary_nodes == 0 && stats.ternary_nodes == 0 &&
                stats.quaternary_nodes == 1 && stats.fused_nodes == size_t(simd_enabled),
                "single quaternary node, both traversal directions");
    }

    const auto skewed = check_sort(tied_runs({32,32,32,80,128,128,128}));
    // The first node has |D|=80 and only |A|+|B|=64 available records
    // before its live right pair. Its parent can still use the fused path.
    require(skewed.binary_nodes == 0 && skewed.ternary_nodes == 0 &&
            skewed.quaternary_nodes == 2 && skewed.fused_nodes == size_t(simd_enabled),
            "skewed child falls back and parent fuses");

    check_sort(tied_runs({32,160,32}));
    check_sort(tied_runs({160,32,32}));

    Records nearly_ordered(4096);
    for (size_t i=0; i<nearly_ordered.size(); ++i)
        nearly_ordered[i] = {static_cast<uint32_t>(i),static_cast<uint32_t>(i)};
    for (size_t i=3; i<nearly_ordered.size(); i+=127)
        std::swap(nearly_ordered[i-1].key,nearly_ordered[i].key);
    const auto dispatched = check_sort(nearly_ordered);
    require(dispatched.binary_dispatch == 1 && dispatched.binary_nodes == 0 &&
            dispatched.ternary_nodes == 0 && dispatched.quaternary_nodes == 0 &&
            dispatched.fused_nodes == 0 && dispatched.direct_nodes == 0,
            "sparse disorder dispatches with matching diagnostics");

    auto plateaus = tied_runs({256,256,256,256,256,256,256,256,
                               256,256,256,256,256,256,256,256});
    for (auto& record : plateaus) {
        if (record.key > 3) record.key += UINT32_MAX-8;
    }
    for (size_t i=255; i<plateaus.size(); i+=512) plateaus[i].key = UINT32_MAX;
    const auto tournament = check_sort(plateaus);
    require(tournament.binary_dispatch == 0 && tournament.quaternary_nodes == 5 &&
            tournament.direct_nodes == (simd_enabled ? 4 : 0) &&
            tournament.fused_nodes == (simd_enabled ? 5 : 0),
            "plateau-rich children directly merge four streams");
}

bool check_four_merge(const Records& input, const std::array<size_t,4>& lengths) {
    size_t a = lengths[0], ab = a+lengths[1], abc = ab+lengths[2];
    Records actual = input;
    powersort::detail::Workspace workspace(actual.size());
    bool fused = powersort::fourway_detail::merge_four(
        actual.data(),a,ab,abc,actual.size(),workspace);
    if (fused) {
        Records expected = input;
        std::stable_sort(expected.begin(),expected.end(),less_key);
        verify(actual,expected,"direct fused merge");
        require(workspace.capacity <= actual.size()/2,"scratch bound");
    } else {
        verify(actual,input,"fused merge decline left inputs intact");
        require(workspace.capacity == 0,"no scratch on decline");
    }
    return fused;
}

template<bool Back>
void check_merge_tail(const Records& input, const Records& expected, size_t a) {
    using powersort::fourway_detail::merge_to;
    constexpr Record guard{0x12345678u,0xabcdef01u};
    size_t n = input.size(), b = n-a;
    Records left(input.begin(),input.begin()+a), right(input.begin()+a,input.end());
    Records disjoint(n+2,guard), expected_disjoint = disjoint;
    std::copy(expected.begin(),expected.end(),expected_disjoint.begin()+1);
    merge_to<Back>(disjoint.data()+1+(Back ? n : 0),
                             left.data()+(Back ? a : 0),a,right.data()+(Back ? b : 0),b);
    verify(disjoint,expected_disjoint,Back ? "disjoint backward tail" : "disjoint forward tail");

    // Use the minimum gap that lets the destination overlap the input
    // array safely for any key order.
    size_t gap = Back ? a : b;
    size_t source = 1+(Back ? 0 : gap), destination = 1+(Back ? gap : 0);
    Records overlap(n+gap+2,guard);
    std::copy(input.begin(),input.end(),overlap.begin()+source);
    Records expected_overlap = overlap;
    std::copy(expected.begin(),expected.end(),expected_overlap.begin()+destination);
    merge_to<Back>(overlap.data()+destination+(Back ? n : 0),
                               overlap.data()+source+(Back ? a : 0),a,
                               overlap.data()+source+a+(Back ? b : 0),b);
    verify(overlap,expected_overlap,Back ? "overlapping backward tail" : "overlapping forward tail");
}

void test_merge_tails() {
    constexpr std::array<size_t,13> lengths{1,2,3,4,5,6,7,8,9,10,13,17,31};
    constexpr std::array<uint32_t,5> keys{0,1,0x80000000u,UINT32_MAX-1,UINT32_MAX};
    for (size_t a : lengths) for (size_t b : lengths) {
        for (unsigned pattern=0; pattern<4; ++pattern) {
            Records input(a+b);
            for (size_t i=0; i<input.size(); ++i) {
                uint32_t key = keys[(i*3+(i>=a))%keys.size()];
                if (pattern==1) key = 0;
                if (pattern==2) key = UINT32_MAX;
                if (pattern==3) key = i<a ? UINT32_MAX : 0;
                input[i] = {0x9e3779b9u*static_cast<uint32_t>(i),key};
            }
            std::stable_sort(input.begin(),input.begin()+a,less_key);
            std::stable_sort(input.begin()+a,input.end(),less_key);
            Records expected = input;
            std::inplace_merge(expected.begin(),expected.begin()+a,expected.end(),less_key);
            check_merge_tail<false>(input,expected,a);
            check_merge_tail<true>(input,expected,a);
        }
    }
}

void test_trimmed_binary_merge() {
    for (bool back : {false,true}) {
        const size_t m = back ? 128 : 96;
        Records input(224);
        // Both untouched ends have ties at the trimming boundaries.
        for (size_t i=0; i<input.size(); ++i) {
            size_t key = i<m ? i/(back ? 3 : 2) : 16+(i-m)/(back ? 2 : 3);
            input[i] = {static_cast<uint32_t>(i),static_cast<uint32_t>(key)};
        }
        auto expected = input;
        std::inplace_merge(expected.begin(),expected.begin()+m,expected.end(),less_key);
        powersort::detail::Workspace workspace(input.size());
        powersort::fourway_detail::merge_binary(input.data(),m,input.size(),workspace);
        verify(input,expected,"trimmed binary merge with ties");
        require(workspace.capacity <= input.size()/2,"binary scratch bound");
    }
}

template<powersort::Merge Mode>
void test_split_binary_merge() {
    for (bool longer_left : {false,true}) {
        size_t m = longer_left ? 14003 : 10007;
        Records input(24010);
        // The overlaps are unequal, with a shared key plateau across the
        // output cut and ties at both trimmed ends.
        for (size_t i = 0; i < input.size(); ++i) {
            size_t key = i < m ? i/64 : 17+(i-m)/97;
            input[i] = {static_cast<uint32_t>(i),static_cast<uint32_t>(key)};
        }
        auto expected = input;
        std::inplace_merge(expected.begin(),expected.begin()+m,expected.end(),less_key);
        require(expected[m-1].key == expected[m].key,"split cuts a shared plateau");
        size_t crossing = std::count_if(expected.begin(),expected.begin()+m,
                                        [m](Record rec) { return rec.payload >= m; });
        powersort::detail::Workspace workspace(input.size());
        powersort::fourway_detail::merge_binary<Mode>(input.data(),m,input.size(),workspace);
        verify(input,expected,"split binary merge with tied cut and unequal overlap");
        require(crossing > 0 && workspace.capacity == crossing,
                "split binary uses only crossing records as scratch");
    }
}

template<powersort::Merge Mode>
void test_rotated_binary_merge() {
    for (const auto& [a,b] : {std::pair{12011u,12011u}, std::pair{9053u,23011u},
                              std::pair{23011u,9053u}}) {
        for (bool shared_keys : {false,true}) {
            constexpr Record guard{0x12345678u,0xabcdef01u};
            Records input(a+b+2,guard);
            const auto offset = b/4 + (shared_keys ? 0 : 257) - 256;
            for (size_t i = 0; i < a; ++i)
                input[1+i] = {static_cast<uint32_t>(i),offset+static_cast<uint32_t>(i/4)};
            for (size_t i = 0; i < b; ++i)
                input[1+a+i] = {static_cast<uint32_t>(a+i),static_cast<uint32_t>(i/4)};

            auto expected = input;
            std::inplace_merge(expected.begin()+1,expected.begin()+1+a,expected.end()-1,less_key);
            powersort::detail::Workspace workspace(a+b);
            powersort::fourway_detail::merge_binary<Mode>(input.data()+1,a,a+b,workspace);
            verify(input,expected,"rotated binary merge stability and guards");
            require(workspace.capacity <= 4096,"rotated binary merge keeps a small buffer");
        }
    }
}

#if POWERSORT_VEC128
template<bool Back>
void check_interleave_pairs(const Records& input, const Records& expected,
                            size_t n, size_t expected_count) {
    constexpr Record guard{0x12345678u,0xabcdef01u};
    Records output(2*n+2,guard), expected_output = output;
    size_t start = Back ? 2*(n-expected_count) : 0;
    std::copy_n(expected.begin()+start,2*expected_count,expected_output.begin()+1+start);
    size_t count = powersort::vec128::interleave_pairs<Back>(
        output.data()+1+(Back ? 2*n : 0), input.data()+(Back ? n : 0),
        input.data()+n+(Back ? n : 0),n);
    require(count == expected_count,"pair-interleave progress");
    verify(output,expected_output,"pair-interleave records and guards");
}
#endif

void test_interleaved_merges() {
    for (size_t block : {1,2}) for (size_t n : {128,129}) {
        for (bool left_first : {false,true}) {
            Records input(2*n);
            size_t left_offset = left_first ? 0 : block, right_offset = left_first ? block : 0;
            auto key_of = [=](size_t index, size_t offset) {
                size_t key = 2*(index/block)*block + index%block + offset;
                // Include equal keys where a left pair precedes a right pair.
                if (block == 2 && left_first && key%4 >= 2) --key;
                return static_cast<uint32_t>(key);
            };
            for (size_t i=0; i<n; ++i) {
                input[i] = {static_cast<uint32_t>(i),key_of(i,left_offset)};
                input[n+i] = {static_cast<uint32_t>(n+i),key_of(i,right_offset)};
            }
            Records expected = input;
            std::inplace_merge(expected.begin(),expected.begin()+n,expected.end(),less_key);
            check_merge_tail<false>(input,expected,n);
            check_merge_tail<true>(input,expected,n);
#if POWERSORT_VEC128
            if (powersort::vec128::record_interleaving && n%2 == 0) {
                size_t count = block == 2 ? n-2 : 0;
                check_interleave_pairs<false>(input,expected,n,count);
                check_interleave_pairs<true>(input,expected,n,count);
            }
#endif
        }
    }
}

void check_three_merge(const Records& input, size_t a, size_t b, size_t limit, bool should_fuse) {
    Records actual = input;
    powersort::detail::Workspace workspace(2*limit);
    bool fused = powersort::fourway_detail::merge_three(
        actual.data(),a,a+b,actual.size(),workspace);
    require(fused == should_fuse,"ternary merge eligibility");
    if (fused) {
        Records expected = input;
        std::stable_sort(expected.begin(),expected.end(),less_key);
        verify(actual,expected,"fused ternary merge");
        require(workspace.capacity <= limit,"ternary scratch bound");
    } else {
        verify(actual,input,"ternary merge decline left inputs intact");
        require(workspace.capacity == 0,"no ternary scratch on decline");
    }
}

void test_ternary_merge() {
    for (bool back : {false,true}) {
        size_t a = back ? 13 : 5, c = back ? 5 : 13;
        Records input = tied_runs({a,7,c});
        for (auto& record : input) {
            if (record.key==7) record.key = UINT32_MAX;
            else if (record.key>=4) record.key += 0x80000000u;
        }
        check_three_merge(input,a,7,12,simd_enabled);
        check_three_merge(input,a,7,11,false);
    }

    Records ordered(96);
    for (size_t i=0; i<ordered.size(); ++i)
        ordered[i] = {static_cast<uint32_t>(i),static_cast<uint32_t>(i)};
    check_three_merge(ordered,32,32,64,false);
    // The scratch pair overlaps, while the third run overlaps it only at
    // the boundary. This must keep the trimmed binary reductions eligible.
    for (size_t i=0; i<ordered.size(); ++i)
        ordered[i].key = static_cast<uint32_t>(30*(i/64)+i%32);
    check_three_merge(ordered,32,32,64,false);
    Records mirrored(101);
    for (size_t i=0; i<mirrored.size(); ++i) {
        uint32_t key = static_cast<uint32_t>(i<37 ? i : 35+(i-37)%32);
        mirrored[i] = {static_cast<uint32_t>(i),key};
    }
    check_three_merge(mirrored,37,32,64,false);
}

void test_quarter_merge() {
#if defined(__AVX512F__) || defined(__AVX2__) || POWERSORT_VEC128
    constexpr Record guard{0x12345678u,0xabcdef01u};
    std::mt19937 local(93017);
    size_t accepted = 0;
    for (size_t trial=0; trial<1200; ++trial) {
        Records records{guard};
        std::array<size_t,4> length;
        for (auto& count : length) {
            count = trial%4 == 0 ? 257 : 1+local()%512;
            size_t start = records.size();
            for (size_t i=0; i<count; ++i) {
                uint32_t key = local();
                if (trial%3 == 0) key %= 7;
                if (trial%13 == 0) key = UINT32_MAX;
                records.push_back({uint32_t(records.size()*0x9e3779b9u),key});
            }
            std::sort(records.begin()+start,records.end(),less_key);
        }
        records.push_back(guard);
        size_t n = records.size()-2;
        auto [a,b,c,d] = length;
        auto expected = records;
        powersort::detail::Workspace workspace(n);
        if (powersort::fourway_detail::merge_quarters(
                records.data()+1,a,a+b,a+b+c,n,workspace)) {
            ++accepted;
            require(workspace.capacity <= n/4+n/32,"bounded four-run scratch");
            std::stable_sort(expected.begin()+1,expected.end()-1,less_key);
        } else {
            require(!workspace.capacity,"quarter merge allocated on decline");
        }
        verify(records,expected,"quarter merge, cross-run ties and guards");
    }
    require(accepted > 300,"quarter merge accepts unbalanced runs");
#endif
}

void test_fused_merge() {
    require(!check_four_merge(tied_runs({32,32,32,80}),{32,32,32,80}),
            "forward overlap guard");
    require(!check_four_merge(tied_runs({80,32,32,32}),{80,32,32,32}),
            "backward overlap guard");
    require(check_four_merge(tied_runs({32,32,32,64}),{32,32,32,64}) == simd_enabled,
            "forward overlap guard equality");
    require(check_four_merge(tied_runs({64,32,32,32}),{64,32,32,32}) == simd_enabled,
            "backward overlap guard equality");

    Records ordered(128);
    for (size_t i=0; i<ordered.size(); ++i)
        ordered[i] = {static_cast<uint32_t>(i),static_cast<uint32_t>(i)};
    require(!check_four_merge(ordered,{32,32,32,32}),"ordered-pair fast exit");
    for (size_t i=0; i<ordered.size(); ++i)
        ordered[i].key = static_cast<uint32_t>(30*(i/32)+i%32);
    require(!check_four_merge(ordered,{32,32,32,32}),"trim first and last pair");
    for (size_t i=0; i<ordered.size(); ++i)
        ordered[i].key = static_cast<uint32_t>(30*(i/64)+i%32);
    require(!check_four_merge(ordered,{32,32,32,32}),"trim final pair");

    size_t fused_forward = 0, fused_backward = 0;
    for (size_t trial=0; trial<5000; ++trial) {
        std::array<size_t,4> lengths;
        size_t limit = trial%5 == 0 ? 16 : 256;
        Records input;
        for (size_t& length : lengths) {
            length = 1+rng()%limit;
            size_t start = input.size();
            for (size_t i=0; i<length; ++i) {
                uint32_t key = static_cast<uint32_t>(rng());
                if (trial%3 == 0) key %= 3;
                input.push_back({static_cast<uint32_t>(input.size()),key});
            }
            std::stable_sort(input.begin()+start,input.end(),less_key);
        }
        if (check_four_merge(input,lengths)) {
            if (lengths[0]+lengths[1] <= lengths[2]+lengths[3]) ++fused_forward;
            else ++fused_backward;
        }
    }
    require((fused_forward > 100) == simd_enabled &&
            (fused_backward > 100) == simd_enabled,"direct merge direction coverage");
    std::printf("Direct fused merges: %zu forward, %zu backward.\n",
                fused_forward,fused_backward);
}

void test_random_sorts() {
    for (size_t trial=0; trial<1400; ++trial) {
        size_t n = trial < 300 ? trial : rng()%10000;
        Records input(n);
        for (size_t i=0; i<n; ++i) {
            uint32_t key = static_cast<uint32_t>(rng());
            switch (trial%8) {
            case 0: key = UINT32_MAX; break;
            case 1: key = static_cast<uint32_t>(i); break;
            case 2: key = static_cast<uint32_t>(n-i); break;
            case 3: key = static_cast<uint32_t>((n-i)/3); break;
            case 4: key = key%2 ? UINT32_MAX : 0; break;
            case 5: key %= 5; break;
            default: break;
            }
            input[i] = {static_cast<uint32_t>(i),key};
        }
        if (trial%11 == 0) {
            for (size_t start=0; start<n;) {
                size_t end = std::min(n,start+1+rng()%513);
                std::stable_sort(input.begin()+start,input.begin()+end,less_key);
                start = end;
            }
        }
        check_sort(input);
    }
}
} // namespace

int main() {
#if defined(__AVX2__) && !defined(__AVX512F__)
    test_avx2_windows();
#endif
    test_schedule();
    test_merge_tails();
    test_trimmed_binary_merge();
    test_split_binary_merge<powersort::Merge::simd>();
    test_split_binary_merge<powersort::Merge::branching>();
    test_rotated_binary_merge<powersort::Merge::simd>();
    test_rotated_binary_merge<powersort::Merge::branching>();
    test_interleaved_merges();
    test_ternary_merge();
    test_quarter_merge();
    test_fused_merge();
    test_random_sorts();
    require(coverage.binary_nodes > 0 && coverage.ternary_nodes > 0 &&
            coverage.quaternary_nodes > 0 && (coverage.fused_nodes > 0) == simd_enabled,
            "end-to-end node coverage");
    std::printf("Passed %zu full-output checks (%s). Nodes: %zu binary, %zu ternary, "
                "%zu quaternary (%zu fused, of which %zu direct). Binary dispatches: %zu.\n",
                checks,powersort::simd_backend(),coverage.binary_nodes,coverage.ternary_nodes,
                coverage.quaternary_nodes,coverage.fused_nodes,
                coverage.direct_nodes,coverage.binary_dispatch);
}
