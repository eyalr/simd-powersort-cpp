#include "fourway.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using powersort::Record;
using powersort::detail::Workspace;
using Records = std::vector<Record>;
using Runs = std::array<std::size_t,4>;

constexpr auto by_key = [](const Record& a, const Record& b) { return a.key < b.key; };

void require(bool ok, const char* what, const Runs& lengths) {
    if (ok) return;
    std::fprintf(stderr,"%s failed for runs %zu %zu %zu %zu\n",
                 what,lengths[0],lengths[1],lengths[2],lengths[3]);
    std::abort();
}

Records reference(Records data) {
    std::stable_sort(data.begin(),data.end(),by_key);
    return data;
}

Records random_runs(const Runs& lengths, std::mt19937& gen, unsigned mode) {
    Records data;
    constexpr std::uint32_t extremes[]{0,1,0x7fffffffu,0x80000000u,0xfffffffeu,0xffffffffu};
    for (std::size_t run = 0; run < lengths.size(); ++run) {
        auto begin = data.size();
        for (std::size_t i = 0; i < lengths[run]; ++i) {
            std::uint32_t key = gen();
            switch (mode) {
                case 1: key = extremes[key%std::size(extremes)]; break;
                case 2: key = 0xffffffffu; break;
                case 3: key = 100000*run + (key%100000); break;
                case 4: key = 0xffffffffu-key%257; break;
            }
            data.push_back({static_cast<std::uint32_t>(data.size()) ^ 0x87654321u,key});
        }
        std::stable_sort(data.begin()+begin,data.end(),by_key);
    }
    return data;
}

#if defined(__AVX512F__) || defined(__AVX2__) || POWERSORT_VEC128
void check_regular() {
    for (std::size_t k : {2,3,4,7,8,9,11,16,63,128,133,258,4096}) {
        Runs lengths{k,k,k,k};
        std::array<unsigned,4> order{0,1,2,3};
        do {
            Records data;
            for (std::size_t run = 0; run < 4; ++run) {
                for (std::size_t i = 0; i < k; ++i) {
                    std::uint32_t key = 0x80000000u-2*k+4*i+order[run];
                    data.push_back({static_cast<std::uint32_t>(data.size()) ^ 0xface1234u,key});
                }
            }
            auto sorted = reference(data);
            auto copy = data;
            if constexpr (powersort::fourway_detail::record_interleaving) {
                Workspace temp(data.size());
                require(powersort::fourway_detail::merge_four_regular(data.data(),k,temp),
                        "regular acceptance",lengths);
                require(data == sorted && temp.capacity <= (4*k+8)/3,
                        "regular stable output and scratch",lengths);

                // Break a single cyclic step without breaking any run's order.
                for (std::size_t i : {std::size_t(0),k/2,k-1}) {
                    auto near = copy;
                    auto later = std::find(order.begin(),order.end(),1)-order.begin();
                    --near[later*k+i].key;
                    data = near;
                    Workspace reject(data.size());
                    require(!powersort::fourway_detail::merge_four_regular(near.data(),k,reject) &&
                            near == data && reject.capacity == 0,
                            "regular rejection without writes",lengths);
                }
            }
            if (k >= 128) {
                data = copy;
                powersort::FourWayStats stats;
                powersort::sort4(data.data(),data.size(),stats);
                size_t expected_direct = powersort::fourway_detail::record_interleaving ? 1 : 0;
                require(data == sorted && stats.quaternary_nodes == 1 &&
                        stats.fused_nodes == 1 && stats.direct_nodes == expected_direct &&
                        stats.cyclic_nodes == expected_direct,
                        "regular scheduler selection",lengths);
            }
        } while (std::next_permutation(order.begin(),order.end()));
    }
}
#endif

void check_general(const Runs& lengths, std::mt19937& gen, unsigned mode) {
    auto data = random_runs(lengths,gen,mode);
    auto expected = reference(data);
#if defined(__AVX512F__)
    auto a = lengths[0], ab = a+lengths[1], abc = ab+lengths[2], n = data.size();
    auto copy = data;
    Workspace temp(2*n);
    powersort::fourway_detail::merge_four_frontier(copy.data(),a,ab,abc,n,temp);
    require(copy == expected && temp.capacity <= temp.limit,
            "frontier stable output and scratch",lengths);
#endif
    powersort::sort4(data.data(),data.size());
    require(data == expected,"four-way scheduling",lengths);
}
#if defined(__AVX512F__)
// Exercise full vector batches, long equal prefixes, a return to mixed
// output, and the point where one child has less than a vector left.
void check_frontier_transitions() {
    constexpr Record guard{0x13579bdfu,0x2468ace0u};
    for (size_t k : {255,256,257,511,512,513,1024}) {
        Runs lengths{k,k,k,k};
        Records data;
        for (size_t run = 0; run < 4; ++run) {
            for (size_t i = 0; i < k; ++i) {
                auto offset = i%256;
                // Each group starts with a plateau shared by all four runs.
                uint32_t key = uint32_t(i/256*1024);
                if (offset >= 96) key += uint32_t(1+4*(offset-96)+run);
                if (i+8 >= k) key = UINT32_MAX;
                data.push_back({uint32_t(data.size()) ^ 0xd15ea5edu,key});
            }
        }
        const Record* p = data.data();
        const Record* begin[] = {p,p+k,p+2*k,p+3*k};
        const Record* end[] = {p+k,p+2*k,p+3*k,p+4*k};
        Records output(data.size()+2,guard);
        powersort::fourway_detail::merge_frontier_to(output.data()+1,begin,end,data.size());
        auto expected = reference(data);
        require(output.front() == guard && output.back() == guard &&
                std::equal(expected.begin(),expected.end(),output.begin()+1),
                "frontier transitions and output bounds",lengths);
    }
}

void check_wide_windows() {
    // Choose every source pattern in the low half. Its complement in the
    // high half gives 16 items per input and covers all backward patterns.
    for (unsigned pattern = 0; pattern < (1u << 16); ++pattern) {
        Record x[32], expected[32];
        unsigned l = 0, r = 16;
        for (unsigned i = 0; i < 32; ++i) {
            bool left = ((pattern >> (i%16)) & 1u) != (i >= 16);
            expected[i] = {i ^ 0xcab055edu, i*0x08421084u};
            x[left ? l++ : r++] = expected[i];
        }
        unsigned low = std::popcount(pattern);
        Runs test{pattern,low,16-low,0};
        Record output[32]{};
        using powersort::fourway_detail::wide_window;
        require(wide_window<false>(output,x,x+16) == low &&
                wide_window<true>(output+16,x,x+16) == 16-low,
                "wide source counts",test);
        if (low && low < 16)
            require(std::equal(output,output+32,expected),"wide payloads",test);
    }
    // Equal keys must choose the left record first, including the seam
    // between the two output registers. Exercise both extreme key values.
    for (uint32_t base : {0u,UINT32_MAX-7}) {
        Record x[32], out[32];
        for (uint32_t i = 0; i < 32; ++i) x[i] = {31-i,base+i%16/2};
        using powersort::fourway_detail::wide_window;
        Runs test{16,16,0,0};
        require(wide_window<false>(out,x,x+16) == 8 &&
                wide_window<true>(out+16,x,x+16) == 8,
                "wide equal-key counts",test);
        std::stable_sort(x,x+32,by_key);
        require(std::equal(out,out+32,x),"wide equal-key payloads",test);
    }
}

void check_traffic() {
    using namespace powersort::fourway_detail;
    constexpr size_t k = 1024, n = 4*k;
    constexpr Runs lengths{k,k,k,k};
    constexpr Record guard{1234567,7654321};
    Records input;
    for (unsigned run = 0; run < 4; ++run) {
        for (unsigned i = 0; i < k; ++i) {
            // 44-record chunks leave four records at each transition.
            // Equal keys cross the chunk boundaries in both directions.
            uint32_t v = (4*(i/44)+run)*44 + i%44;
            input.push_back({uint32_t(input.size()) ^ 0xd15ea5edu,
                             i+8 >= k ? UINT32_MAX : v/3});
        }
    }
    auto expected = reference(input);
    const Record* base = input.data();
    const Record* cursor[] = {base,base+k,base+2*k,base+3*k};
    const Record* end[] = {base+k,base+2*k,base+3*k,base+n};
    Records out(n+2,guard);
    size_t prefix = merge_frontier_to(out.data()+1,cursor,end,n,cursor);
    size_t consumed = 0;
    for (unsigned i = 0; i < 4; ++i) consumed += cursor[i]-(base+i*k);
    require(544 < prefix && prefix <= 640 && prefix == consumed &&
            std::equal(out.begin()+1,out.begin()+1+prefix,expected.begin()) &&
            out.front() == guard && out.back() == guard,
            "scheduled frontier prefix and cursors",lengths);

    FrontierTraffic fresh{n+k,n}, previous{n+k,100000}, lookahead{300000,n};
    require(fresh.recent(n) && !previous.recent(n) && !lookahead.recent(n) &&
            !FrontierTraffic{}.recent(n), "scheduler traffic budget",lengths);
    for (auto traffic : {fresh,previous,lookahead,FrontierTraffic{}}) {
        auto data = input;
        data.insert(data.begin(),guard);
        data.push_back(guard);
        Workspace temp(2*n);
        merge_scheduled_frontier(data.data()+1,k,2*k,3*k,n,temp,traffic);
        require(data.front() == guard && data.back() == guard &&
                std::equal(expected.begin(),expected.end(),data.begin()+1) &&
                temp.capacity <= temp.limit,"traffic and stable staged finish",lengths);
    }

    // Same first two chunks per source, then densely interleaved keys.
    // The first batch is unchanged but the second must veto staging.
    for (unsigned run = 0; run < 4; ++run) {
        for (unsigned i = 88; i < k; ++i)
            input[run*k+i].key = 352 + 4*(i-88) + run;
        cursor[run] = base + run*k;
    }
    expected = reference(input);
    prefix = merge_frontier_to(out.data()+1,cursor,end,n,cursor);
    require(prefix == n && std::equal(expected.begin(),expected.end(),out.begin()+1) &&
            out.front() == guard && out.back() == guard,
            "second batch veto",lengths);
}


void check_frontier_schedule(std::mt19937& gen) {
    constexpr size_t length = 1024;
    Runs lengths{length,length,length,length};
    Records data;
    for (size_t i = 0; i < 4; ++i) {
        auto runs = random_runs(lengths,gen,0);
        data.insert(data.end(),runs.begin(),runs.end());
    }
    auto expected = reference(data);
    powersort::FourWayStats stats;
    powersort::sort4(data.data(),data.size(),stats);
    // Four children use the frontier. The balanced root is now fused too,
    // using a quarter-size buffer instead of three binary reductions.
    require(data == expected,"frontier and staged-root output",lengths);
    require(stats.frontier_nodes == 4 && stats.direct_nodes == 4 &&
            stats.fused_nodes == 5 && stats.quaternary_nodes == 5,
            "frontier subnodes and bounded fused root",lengths);
}
#endif

#if defined(__AVX512F__) || defined(__AVX2__) || POWERSORT_VEC128
void check_alternating_runs() {
    constexpr Record guard{0x13579bdfu,0x2468ace0u};
    for (size_t k : {1027,1031}) {
        Runs lengths{k,k,k,k};
        Records data{guard};
        for (size_t run = 0; run < 16; ++run) {
            for (size_t i = 0; i < k; ++i) {
                // Each phase has long single-run streaks, a shared plateau,
                // and dense interleaving. Rotate the order of the streaks.
                size_t offset = i%256;
                size_t rank = (run+5*(i/256))%16;
                uint32_t key = uint32_t(8192*(i/256));
                if (offset < 96) key += uint32_t(128*rank+offset);
                else if (offset < 117) key += 2048;
                else key += uint32_t(2049+16*(offset-117)+rank/2);
                // Alternate the last key so the sparse-disorder sample sees
                // drops at run boundaries. Every other run ties at UINT32_MAX.
                if (i >= 1024) key = UINT32_MAX-uint32_t(run%2);
                data.push_back({uint32_t(data.size()) ^ 0xd15ea5edu,key});
            }
        }
        data.push_back(guard);
        size_t n = data.size()-2;
        auto expected = data;
        std::stable_sort(expected.begin()+1,expected.end()-1,by_key);

        auto merged = data;
        Workspace temp(n);
        // Replay the balanced tree with the same scratch budget as sort4.
        for (size_t start = 0; start < n; start += 4*k) {
            require(powersort::fourway_detail::merge_four(merged.data()+1+start,
                                                         k,2*k,3*k,4*k,temp) &&
                    temp.capacity <= n/2,"alternating child merge and scratch",lengths);
        }
        require(powersort::fourway_detail::merge_four(merged.data()+1,4*k,8*k,12*k,n,temp) &&
                merged == expected && temp.capacity <= n/2,
                "alternating fused root, stable output and scratch",lengths);

        powersort::FourWayStats stats;
        powersort::sort4(data.data()+1,n,stats);
        require(data == expected && stats.quaternary_nodes == 5 && stats.fused_nodes == 5,
                "alternating scheduler and stable output",lengths);
    }
}
#endif

#if (defined(__AVX2__) && !defined(__AVX512F__)) || \
    (defined(POWERSORT_EXPERIMENT_NEON_COMPACT) && defined(__aarch64__) && \
     defined(__ARM_NEON) && !defined(__AARCH64EB__) && POWERSORT_VEC128 && !POWERSORT_SCALABLE)
#define TEST_COMPACT_PAIR 1
void check_compact_pairs() {
    using namespace powersort::fourway_detail;
    constexpr unsigned w = POWERSORT_VEC128 ? 8 : 16;
    constexpr uint32_t span = 1u << (32-std::bit_width(2*w-1));
    // Every source pattern in the forward half, and its complement in the
    // backward half. Use the full span of legal offsets near UINT32_MAX.
    for (unsigned pattern = 0; pattern < (1u<<w); ++pattern) {
        Record x[2*w], expected[2*w], out[2*w]{};
        constexpr uint32_t lower = UINT32_MAX-(span-1);
        unsigned l = 0, r = w;
        for (unsigned i = 0; i < 2*w; ++i) {
            bool left = ((pattern >> (i%w)) & 1u) != (i >= w);
            auto offset = uint32_t(uint64_t(i)*(span-1)/(2*w-1));
            expected[i] = {i*0x83b522afU,lower+offset};
            x[left ? l++ : r++] = expected[i];
        }
        unsigned count = std::popcount(pattern);
        Runs test{pattern,count,w-count,0};
        require(compact_window<false>(out,x,x+w,lower) == count &&
                compact_window<true>(out+w,x,x+w,lower) == w-count,
                "compact counts",test);
        if (count && count != w)
            require(std::equal(out,out+2*w,expected),"compact payloads",test);
    }
#if defined(__AVX2__) && !defined(__AVX512F__)
    // Start a merge at every phase of a repeating pattern. Equal keys
    // on opposite sides exercise both stable tie rules. The source in
    // the destination buffer is live until its cursor passes it.
    for (unsigned s = 7; s <= 17; ++s) {
        const unsigned n = 270*s;
        Records left(n), right(n), out(2*n), reference(2*n);
        for (unsigned phase = 0; phase < s; ++phase) {
            for (unsigned i = 0; i < n; ++i) {
                left[i] = {i,(i+phase)/s};
                right[i] = {n+i,(i+phase)/s};
            }
            std::merge(left.begin(),left.end(),right.begin(),right.end(),
                       reference.begin(),by_key);
            std::copy(right.begin(),right.end(),out.begin()+n);
            merge_to<false>(out.data(),left.data(),n,out.data()+n,n);
            require(out == reference,"periodic forward",{s,phase,n,0});
            std::copy(left.begin(),left.end(),out.begin());
            merge_to<true>(out.data()+2*n,out.data()+n,n,right.data()+n,n);
            require(out == reference,"periodic backward",{s,phase,n,0});
        }
    }
    // A mixed batch ending in every possible split of the last 17
    // winners, followed by a streak from either side. A skipped probe
    // must be safe even when the following labels break the pattern.
    for (unsigned count = 1; count <= 16; ++count) {
        for (unsigned side = 0; side < 2; ++side) {
            Records left, right, expected;
            for (unsigned i = 0; i < 1024; ++i) {
                bool l;
                if (i < 240) l = i%6 < 3;
                else if (i < 256) l = i-240 < std::min(count,15u);
                else if (i == 256) l = count == 16;
                else l = (i-257)/10 % 2 == side;
                Record record{i,i};
                (l ? left : right).push_back(record);
                expected.push_back(record);
            }
            auto a = left.size(), b = right.size();
            Records out(a+b);
            std::copy(right.begin(),right.end(),out.begin()+a);
            merge_to<false>(out.data(),left.data(),a,out.data()+a,b);
            require(out == expected,"sample forward",{count,side,a,b});
            std::copy(left.begin(),left.end(),out.begin());
            merge_to<true>(out.data()+a+b,out.data()+a,a,right.data()+b,b);
            require(out == expected,"sample backward",{count,side,a,b});
        }
    }
#endif
    // Duplicate keys at both limits. The first illegal offset must take
    // the full-key path. The runs are long enough to enter the new loop.
    for (uint32_t distance : {span-1,span,span+1,UINT32_MAX}) {
        for (unsigned n : {127,128,129,257}) {
            Records x(2*n), out(2*n);
            for (unsigned i = 0; i < 2*n; ++i) {
                uint32_t key = (i%n < n/2) ? 0 : distance;
                x[i] = {i^0xbeef0123u,key};
            }
            auto expected = x;
            std::stable_sort(expected.begin(),expected.end(),by_key);
            merge_to<false>(out.data(),x.data(),n,x.data()+n,n);
            require(out == expected,"compact limit forward",{n,n,distance,0});
            std::fill(out.begin(),out.end(),Record{});
            merge_to<true>(out.data()+2*n,x.data()+n,n,x.data()+2*n,n);
            require(out == expected,"compact limit backward",{n,n,distance,0});
        }
    }
}
#endif

}  // namespace

int main() {
#if defined(TEST_COMPACT_PAIR)
    check_compact_pairs();
#endif
#if defined(__AVX512F__) || defined(__AVX2__) || POWERSORT_VEC128
    check_regular();
    check_alternating_runs();
#endif
    std::mt19937 gen(0x1230211);
#if defined(__AVX512F__)
    check_frontier_transitions();
    check_wide_windows();
    check_traffic();
    check_frontier_schedule(gen);
#endif
    for (Runs lengths : {Runs{1,1,1,1},Runs{1,2,3,1},Runs{2,2,3,1},Runs{4,4,5,6},
                         Runs{7,8,8,9},Runs{8,8,8,8},Runs{31,127,128,129},
                         Runs{1,64,1,1024},Runs{1001,513,1027,1369},
                         Runs{8192,8192,8192,8192},Runs{8193,9,127,8195}}) {
        for (unsigned mode = 0; mode < 5; ++mode)
            check_general(lengths,gen,mode);
    }
    for (unsigned trial = 0; trial < 500; ++trial) {
        Runs lengths;
        for (auto& len : lengths) len = 1+gen()%299;
        check_general(lengths,gen,trial%5);
    }
    std::puts("four-stream tests passed");
}
