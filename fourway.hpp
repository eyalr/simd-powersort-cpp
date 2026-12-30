#pragma once
#include "fourway_merge.hpp"
#include "run_schedule.hpp"

namespace powersort {
namespace fourway_detail {

template<Merge Mode>
struct OptimizedRuns {
    Record* records;
    detail::Workspace workspace;

    size_t make_run(size_t start, size_t length) {
        return opt::make_run(records+start,length);
    }

    void merge_two(size_t start, size_t middle, size_t end) {
        merge_binary<Mode>(records+start,middle-start,end-start,workspace);
    }
};

// Sparse disorder uses the binary schedule with the selected SIMD builder.
template<Merge Mode = Merge::simd>
inline void sort_sparse(Record* x, size_t n) {
    OptimizedRuns<Mode> backend{x,detail::Workspace(n)};
    detail::schedule_runs<2,detail::power>(n,backend);
}

inline bool sparsely_disordered(const Record* x, size_t n) {
    constexpr size_t intervals = 16;
    size_t step = (n-1)/intervals, remainder = (n-1)%intervals;
    uint32_t previous = x[0].key;
    unsigned drops = 0;
    for (size_t i=1; i<=intervals; ++i) {
        uint32_t current = x[i*step + i*remainder/intervals].key;
        if (current < previous && ++drops == 2) return false;
        previous = current;
    }
    return true;
}

#if POWERSORT_VEC128 && defined(__SSE2__)
inline bool short_ascending_runs_with_shared_keys(const Record* x) {
    constexpr size_t sample = 16*detail::min_run;
    size_t run_start = 0;
    size_t starts[2]{}, ends[2]{};
    unsigned drops = 0, rises = 0, runs = 0;
    for (size_t i = 1; i < sample; ++i) {
        uint32_t before = x[i-1].key, after = x[i].key;
        if (after < before) {
            if (++drops > 16) return false;
            if (runs < 2 && i-run_start >= detail::min_run) {
                starts[runs] = run_start;
                ends[runs++] = i;
            }
            run_start = i;
        }
        rises += after > before;
    }
    if (runs < 2 || rises <= sample/2) return false;

    // Repeated shared keys favor taking a predictable branch while merging.
    // Require overlap on more than one part of the runs before dispatching.
    unsigned hits = 0;
    size_t quarter = (ends[1]-starts[1])/4;
    for (size_t j = 1; j <= 3; ++j) {
        uint32_t key = x[starts[1]+j*quarter].key;
        auto match = std::lower_bound(x+starts[0], x+ends[0], key,
                                      [](const Record& item, uint32_t k) { return item.key < k; });
        hits += match != x+ends[0] && match->key == key;
    }
    return hits >= 2;
}
#endif

template<bool Count>
struct QuaternaryRuns : OptimizedRuns<Merge::simd> {
    FourWayStats* stats;

    void merge_two(size_t start, size_t middle, size_t end) {
        OptimizedRuns::merge_two(start,middle,end);
        if constexpr (Count) ++stats->binary_nodes;
    }

    void merge_three(size_t start, size_t second, size_t third, size_t end) {
        Record* node = records+start;
        if (!fourway_detail::merge_three(node,second-start,third-start,end-start,workspace)) {
            if (second-start <= end-third) {
                OptimizedRuns::merge_two(start,second,third);
                OptimizedRuns::merge_two(start,third,end);
            } else {
                OptimizedRuns::merge_two(second,third,end);
                OptimizedRuns::merge_two(start,second,end);
            }
        }
        if constexpr (Count) ++stats->ternary_nodes;
    }

    void merge_four(size_t start, size_t second, size_t third, size_t fourth, size_t end,
                    [[maybe_unused]] size_t previous, [[maybe_unused]] size_t lookahead_end) {
        if constexpr (Count) ++stats->quaternary_nodes;
        Record* node = records+start;
#if defined(__AVX512F__)
        FrontierTraffic traffic{lookahead_end-start,end-previous};
        bool fused = fourway_detail::merge_four<Count>(node,second-start,third-start,fourth-start,
                                                      end-start,workspace,stats,traffic);
#else
        bool fused = fourway_detail::merge_four<Count>(node,second-start,third-start,fourth-start,
                                                      end-start,workspace,stats);
#endif
        if (fused) {
            if constexpr (Count) ++stats->fused_nodes;
        } else {
            OptimizedRuns::merge_two(start,second,third);
            OptimizedRuns::merge_two(third,fourth,end);
            OptimizedRuns::merge_two(start,third,end);
        }
    }
};

// Keep the base-4 stack out of the sparse dispatcher's frame.
template<bool Count>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline void sort_quaternary(Record* x, size_t n, FourWayStats* stats) {
    QuaternaryRuns<Count> backend{{x,detail::Workspace(n)},stats};
    detail::schedule_runs<4,detail::power>(n,backend);
}

template<bool Count>
inline void sort(Record* x, size_t n, FourWayStats* stats) {
    if constexpr (Count) *stats = {};
    if (n < 2) return;
#if POWERSORT_VEC128 && defined(__riscv_v_min_vlen) && __riscv_v_min_vlen == 32
    // The portable four-lane shuffles can miscompile on Zve at VLEN=32.
    // Vector lengths of at least 64 bits can use the four-way sorter.
    size_t vector_bytes;
    __asm__("csrr %0, vlenb" : "=r"(vector_bytes));
    if (vector_bytes == sizeof(uint32_t)) {
        if constexpr (Count) stats->binary_dispatch = 1;
        return powersort::sort<false,Merge::branching>(x,n);
    }
#endif
    if (n >= 1024 && sparsely_disordered(x,n)) {
        if constexpr (Count) stats->binary_dispatch = 1;
#if defined(__AVX2__) || POWERSORT_VEC128
        return sort_sparse(x,n);
#else
        return powersort::sort(x,n);
#endif
    }
#if POWERSORT_VEC128 && defined(__SSE2__)
    if (n >= 1024 && short_ascending_runs_with_shared_keys(x)) {
        if constexpr (Count) stats->binary_dispatch = 1;
        return sort_sparse<Merge::branching>(x,n);
    }
#endif
    sort_quaternary<Count>(x,n,stats);
}
} // namespace fourway_detail

inline void sort4(Record* x, size_t n) {
    fourway_detail::sort<false>(x,n,nullptr);
}

inline void sort4(Record* x, size_t n, FourWayStats& stats) {
    fourway_detail::sort<true>(x,n,&stats);
}
} // namespace powersort
