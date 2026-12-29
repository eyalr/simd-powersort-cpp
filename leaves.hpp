#pragma once

#include "baseline/powersort.hpp"

// GCC and Clang lower these fixed-width vectors to the target's SIMD ISA.
// The x86 AVX backends keep their existing intrinsics.
#define POWERSORT_VEC128 0
#if !defined(__AVX512F__) && !defined(__AVX2__) && !defined(POWERSORT_FORCE_SCALAR) && \
    (defined(__GNUC__) || defined(__clang__)) && defined(__has_builtin)
#if __has_builtin(__builtin_shufflevector) && \
    (defined(POWERSORT_ENABLE_VEC128) || defined(__SSE2__) || \
     defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__ARM_FEATURE_SVE) || \
     (defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)) || \
     defined(__wasm_simd128__) || \
     defined(__ALTIVEC__) || defined(__VSX__) || defined(__VEC__) || \
     (defined(__s390x__) && defined(__VX__)) || \
     (defined(__riscv_vector) && \
      (defined(__riscv_v) || defined(__riscv_zve32x) || defined(__riscv_zve64x))) || \
     defined(__mips_msa) || defined(__loongarch_sx))
#undef POWERSORT_VEC128
#define POWERSORT_VEC128 1
#endif
#endif

#define POWERSORT_SCALABLE 0
#if POWERSORT_VEC128 && !defined(POWERSORT_FORCE_FIXED128)
#if defined(__ARM_FEATURE_SVE) && !defined(__AARCH64EB__)
#undef POWERSORT_SCALABLE
#define POWERSORT_SCALABLE 1
#include "sve.hpp"
#elif defined(__riscv_vector) && __riscv_v_intrinsic >= 12000 && __riscv_v_elen >= 32
#undef POWERSORT_SCALABLE
#define POWERSORT_SCALABLE 1
#include "rvv.hpp"
#endif
#endif

#if POWERSORT_VEC128
#include "vec128.hpp"
#endif

namespace powersort {
inline constexpr const char* simd_backend() noexcept {
#if defined(__AVX512F__)
    return "avx512";
#elif defined(__AVX2__)
    return "avx2";
#elif POWERSORT_SCALABLE && defined(__ARM_FEATURE_SVE)
    return "sve";
#elif POWERSORT_SCALABLE
    return "rvv";
#elif POWERSORT_VEC128
    return "vec128";
#else
    return "scalar";
#endif
}
} // namespace powersort

namespace powersort::opt {
namespace leaves {

#if defined(__AVX512F__) || defined(__AVX2__)
inline constexpr unsigned lanes = detail::lanes_per_register;
inline constexpr unsigned all_edges = (1u << lanes) - 1;

struct Permutation {
    unsigned char slots[8]{};
};

// Bit j joins records j and j+1 into the same equal-key group.
inline constexpr auto plateau_permutations = [] {
    struct Table { Permutation entries[1u << (lanes - 1)]{}; } table;
    for (unsigned mask = 0; mask < (1u << (lanes - 1)); ++mask) {
        auto& slots = table.entries[mask].slots;
        for (unsigned first = 0; first < lanes;) {
            unsigned last = first;
            while (mask & (1u << last)) ++last;
            for (unsigned i = first; i <= last; ++i) {
                unsigned source = last - (i - first);
#if defined(__AVX512F__)
                slots[i] = source;
#else
                slots[2*i] = 2*source;
                slots[2*i+1] = 2*source+1;
#endif
            }
            first = last+1;
        }
    }
    return table;
}();

inline void reverse_plateaus(Record* out, detail::V records, unsigned ties) {
    const auto& slots = plateau_permutations.entries[ties].slots;
    __m128i indices = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(slots));
#if defined(__AVX512F__)
    auto reversed = _mm512_permutexvar_epi64(_mm512_cvtepu8_epi64(indices), records);
#else
    auto reversed = _mm256_permutevar8x32_epi32(records, _mm256_cvtepu8_epi32(indices));
#endif
    detail::store(out,reversed);
}

inline void reverse_records(Record* first, Record* last) {
    while (last-first >= 2*lanes) {
        auto front = detail::load(first), back = detail::load(last-lanes);
        last -= lanes;
        detail::store(first, detail::flip(back));
        detail::store(last, detail::flip(front));
        first += lanes;
    }
    if (last-first >= lanes) {
        auto front = detail::load(first), back = detail::load(last-lanes);
        detail::store(first, detail::flip(back));
        detail::store(last-lanes, detail::flip(front));
#if defined(__AVX512F__)
    } else if (last-first >= 4) {
        auto front = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(first));
        auto back = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(last-4));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(first), _mm256_permute4x64_epi64(back,0x1b));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(last-4), _mm256_permute4x64_epi64(front,0x1b));
#endif
    } else {
        std::reverse(first, last);
    }
}

// The edge into first is known to descend. Reverse plateaus on the way to
// the first ascending edge, leaving the run itself in descending order.
inline size_t finish_descending(Record* x, size_t first, size_t n) {
    size_t pending = first;
    for (; n-first > lanes; first += lanes) {
        auto a = detail::load(x+first), b = detail::load(x+first+1);
#if defined(__AVX512F__)
        unsigned rises = _mm512_cmplt_epu64_mask(
            _mm512_srli_epi64(a,32), _mm512_srli_epi64(b,32));
        unsigned ties = _mm512_cmpeq_epi64_mask(
            _mm512_srli_epi64(a,32), _mm512_srli_epi64(b,32));
#else
        auto a_keys = _mm256_srli_epi64(a,32), b_keys = _mm256_srli_epi64(b,32);
        unsigned rises = _mm256_movemask_pd(
            _mm256_castsi256_pd(_mm256_cmpgt_epi64(b_keys,a_keys)));
        unsigned ties = _mm256_movemask_pd(
            _mm256_castsi256_pd(_mm256_cmpeq_epi64(a_keys,b_keys)));
#endif
        unsigned valid = rises ? (2u << std::countr_zero(rises))-1 : all_edges;
        unsigned boundaries = ~ties & valid;
        if (!boundaries) continue;

        // The first group can start in a previous vector. The last group can
        // continue in the next vector. Permute only groups that fit entirely.
        unsigned length = std::bit_width(boundaries);
        ties &= (1u << (length-1)) - 1;
        if (pending<first) {
            unsigned head = std::countr_zero(boundaries)+1;
            ties &= ~((1u << head) - 1);
            if (ties) reverse_plateaus(x+first,a,ties);
            reverse_records(x+pending,x+first+head);
        } else if (ties) {
            reverse_plateaus(x+first,a,ties);
        }
        pending = first+length;
        if (rises) return pending;
    }
    size_t end = first+1;
    for (; pending<n; pending=end, ++end) {
        while (end<n && x[end-1].key==x[end].key) ++end;
        if (end-pending>1) reverse_records(x+pending,x+end);
        if (end==n || x[end-1].key<x[end].key) return end;
    }
    return pending;
}

#if defined(__AVX2__) && !defined(__AVX512F__)
inline detail::V adjacent_order(const Record* x) {
    auto left = detail::load(x-1), right = detail::load(x);
    return _mm256_cmpeq_epi32(_mm256_max_epu32(left,right),right);
}

inline unsigned ascending_drops(detail::V order) {
    return ~_mm256_movemask_ps(_mm256_castsi256_ps(order)) & 0xaa;
}

inline size_t scan_ascending(const Record* x, size_t i, size_t n) {
    // Check one window before unrolling, so short natural runs still stop
    // at their first vector. Only key lanes can contribute drop bits.
    if (n-i >= lanes) {
        if (unsigned drops = ascending_drops(adjacent_order(x+i)))
            return i+std::countr_zero(drops)/2;
        i += lanes;
    }
    for (; n-i >= 4*lanes; i += 4*lanes) {
        auto a = adjacent_order(x+i), b = adjacent_order(x+i+lanes);
        auto c = adjacent_order(x+i+2*lanes), d = adjacent_order(x+i+3*lanes);
        auto ordered = _mm256_and_si256(_mm256_and_si256(a,b),_mm256_and_si256(c,d));
        if (ascending_drops(ordered)) {
            if (unsigned drops = ascending_drops(a)) return i+std::countr_zero(drops)/2;
            if (unsigned drops = ascending_drops(b)) return i+lanes+std::countr_zero(drops)/2;
            if (unsigned drops = ascending_drops(c)) return i+2*lanes+std::countr_zero(drops)/2;
            return i+3*lanes+std::countr_zero(ascending_drops(d))/2;
        }
    }
    for (; n-i >= lanes; i += lanes) {
        if (unsigned drops = ascending_drops(adjacent_order(x+i)))
            return i+std::countr_zero(drops)/2;
    }
    return detail::scan<detail::Order::increasing,false>(x,i,n);
}
#endif

inline size_t natural(Record* x, size_t n) {
    if (n<2) return n;
    size_t i = 1;
    if (x[0].key==x[1].key) i = detail::scan<detail::Order::equal,true>(x,2,n);
    if (i==n) return n;
#if defined(__AVX512F__)
    if (x[i-1].key<x[i].key) return detail::scan<detail::Order::increasing,true>(x,i+1,n);
#else
    if (x[i-1].key<x[i].key) return scan_ascending(x,i+1,n);
#endif

#if defined(__AVX2__) && !defined(__AVX512F__)
    if (i == lanes) {
        detail::store(x,detail::flip(detail::load(x)));
        auto key_bits = _mm256_set1_epi64x(-4294967296ll);
        // A drop establishes the next group's boundary. Verify all keys
        // inside this group before reversing it and committing that boundary.
        for (; n-i > lanes && x[i+lanes].key < x[i].key; i += lanes) {
            auto group = detail::load(x+i);
            auto first = _mm256_permute4x64_epi64(group,0);
            if (!_mm256_testz_si256(_mm256_xor_si256(group,first),key_bits)) break;
            detail::store(x+i,detail::flip(group));
        }
    } else
#endif
    if (i>1) reverse_records(x,x+i);
    i = detail::scan<detail::Order::decreasing,true>(x,i+1,n);
    if (i<n && x[i-1].key==x[i].key) i = finish_descending(x,i-1,n);
    reverse_records(x,x+i);
    return i;
}
#endif

} // namespace leaves

#if defined(__AVX2__) && !defined(__AVX512F__)
namespace compact {
using detail::V;

inline V swap_halves(V x) {
    return _mm256_permute2x128_si256(x,x,1);
}

template<int Distance, int High>
inline V exchange(V x) {
    V y;
    if constexpr (Distance==1) y = _mm256_shuffle_epi32(x,0xb1);
    if constexpr (Distance==2) y = _mm256_shuffle_epi32(x,0x4e);
    if constexpr (Distance==4) y = swap_halves(x);
    return _mm256_blend_epi32(_mm256_min_epu32(x,y),_mm256_max_epu32(x,y),High);
}

inline V bitonic(V x) {
    return exchange<1,0xaa>(exchange<2,0xcc>(exchange<4,0xf0>(x)));
}

inline V sort8(V x) {
    x = exchange<1,0x66>(x);
    x = exchange<2,0x3c>(x);
    return bitonic(exchange<1,0x5a>(x));
}

inline V reverse8(V x) {
    return _mm256_permutevar8x32_epi32(x,_mm256_setr_epi32(7,6,5,4,3,2,1,0));
}

inline void split(V& a, V& b) {
    auto low = _mm256_min_epu32(a,b);
    b = _mm256_max_epu32(a,b);
    a = low;
}

inline void merge8(V& a, V& b) {
    b = reverse8(b);
    split(a,b);
    a = bitonic(a);
    b = bitonic(b);
}

inline V keys(const Record* x) {
    auto a = _mm256_castsi256_ps(detail::load(x));
    auto b = _mm256_castsi256_ps(detail::load(x+4));
    return _mm256_castps_si256(_mm256_shuffle_ps(a,b,0xdd));
}

inline V pack(V keys, V minimum, int base) {
    // The key extraction interleaves two lanes from each source register.
    auto slots = _mm256_setr_epi32(base,base+1,base+4,base+5,base+2,base+3,base+6,base+7);
    return _mm256_or_si256(_mm256_slli_epi32(_mm256_sub_epi32(keys,minimum),5),slots);
}

inline bool sort32(Record* x) {
    constexpr uint32_t span_limit = 1u << 27;
    // Reject wide pairs early. Pairs near the wraparound boundary are
    // accepted by this filter and tested by the exact range check below.
    uint32_t gap = x[0].key-x[1].key;
    if (gap>=span_limit && -gap>=span_limit) return false;

    auto a = keys(x), b = keys(x+8), c = keys(x+16), d = keys(x+24);
    auto minimum = _mm256_min_epu32(_mm256_min_epu32(a,b),_mm256_min_epu32(c,d));
    auto maximum = _mm256_max_epu32(_mm256_max_epu32(a,b),_mm256_max_epu32(c,d));
    minimum = _mm256_min_epu32(minimum,swap_halves(minimum));
    minimum = _mm256_min_epu32(minimum,_mm256_shuffle_epi32(minimum,0x4e));
    minimum = _mm256_min_epu32(minimum,_mm256_shuffle_epi32(minimum,0xb1));
    auto high = _mm256_srli_epi32(_mm256_sub_epi32(maximum,minimum),27);
    if (!_mm256_testz_si256(high,high)) return false;

    a = sort8(pack(a,minimum,0));
    b = sort8(pack(b,minimum,8));
    c = sort8(pack(c,minimum,16));
    d = sort8(pack(d,minimum,24));
    merge8(a,b);
    merge8(c,d);
    c = reverse8(c);
    d = reverse8(d);
    split(a,d);
    split(b,c);
    split(a,b);
    split(c,d);

    uint32_t tokens[32];
    _mm256_storeu_si256(reinterpret_cast<V*>(tokens),bitonic(a));
    _mm256_storeu_si256(reinterpret_cast<V*>(tokens+8),bitonic(b));
    _mm256_storeu_si256(reinterpret_cast<V*>(tokens+16),bitonic(c));
    _mm256_storeu_si256(reinterpret_cast<V*>(tokens+24),bitonic(d));
    Record ordered[32];
    for (size_t i=0; i<32; ++i) ordered[i] = x[tokens[i] & 31u];
    std::memcpy(x,ordered,sizeof(ordered));
    return true;
}
} // namespace compact
#endif

#if defined(__AVX512F__)
namespace compact512 {
using detail::V;

template<unsigned Distance, unsigned High>
inline V exchange(V x) {
    V y;
    if constexpr (Distance == 8) y = _mm512_shuffle_i32x4(x,x,0x4e);
    if constexpr (Distance == 4) y = _mm512_shuffle_i32x4(x,x,0xb1);
    if constexpr (Distance == 2) y = _mm512_shuffle_epi32(x,static_cast<_MM_PERM_ENUM>(0x4e));
    if constexpr (Distance == 1) y = _mm512_shuffle_epi32(x,static_cast<_MM_PERM_ENUM>(0xb1));
    return _mm512_mask_max_epu32(_mm512_min_epu32(x,y),High,x,y);
}

inline V bitonic(V x) {
    return exchange<1,0xaaaa>(exchange<2,0xcccc>(exchange<4,0xf0f0>(exchange<8,0xff00>(x))));
}

inline V sort16(V x) {
    x = exchange<1,0x6666>(x);
    x = exchange<2,0x3c3c>(x);
    x = exchange<1,0x5a5a>(x);
    x = exchange<4,0x0ff0>(x);
    x = exchange<2,0x33cc>(x);
    x = exchange<1,0x55aa>(x);
    return bitonic(x);
}

inline V keys(V lo, V hi) {
    auto odd = _mm512_setr_epi32(1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31);
    return _mm512_permutex2var_epi32(lo,odd,hi);
}

inline void store16(Record* dst, V a, V b, V c, V d, V tokens) {
    auto first = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(tokens));
    auto second = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(tokens,1));
    detail::store(dst,detail::fetch(a,b,c,d,first));
    detail::store(dst+8,detail::fetch(a,b,c,d,second));
}

inline bool sort32(Record* x) {
    constexpr uint32_t span_limit = 1u << 27;
    // A wide first pair rules out compact tokens. Preserve candidates
    // near unsigned wraparound for the exact check.
    uint32_t gap = x[0].key-x[1].key;
    if (gap >= span_limit && -gap >= span_limit) return false;

    auto a = detail::load(x), b = detail::load(x+8), c = detail::load(x+16), d = detail::load(x+24);
    auto left = keys(a,b), right = keys(c,d);
    auto prefix = _mm512_set1_epi32(x[0].key >> 27);
    auto left_delta = left, right_delta = right;

    // A common high prefix can be discarded by the token shift itself.
    // Blocks crossing a prefix boundary can still have a narrow span.
    if (_mm512_cmpneq_epu32_mask(_mm512_srli_epi32(left,27),prefix) |
        _mm512_cmpneq_epu32_mask(_mm512_srli_epi32(right,27),prefix)) {
        uint32_t minimum = _mm512_reduce_min_epu32(_mm512_min_epu32(left,right));
        uint32_t maximum = _mm512_reduce_max_epu32(_mm512_max_epu32(left,right));
        if (maximum-minimum >= span_limit) return false;
        auto offset = _mm512_set1_epi32(minimum);
        left_delta = _mm512_sub_epi32(left,offset);
        right_delta = _mm512_sub_epi32(right,offset);
    }

    // The low five bits resolve equal keys in original order. They also
    // index the original records in the final permutes.
    auto slots = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    auto t0 = sort16(_mm512_or_si512(_mm512_slli_epi32(left_delta,5),slots));
    auto t1 = sort16(_mm512_or_si512(_mm512_slli_epi32(right_delta,5),
                                    _mm512_or_si512(slots,_mm512_set1_epi32(16))));
    auto reversed = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    t1 = _mm512_permutexvar_epi32(reversed,t1);
    store16(x,a,b,c,d,bitonic(_mm512_min_epu32(t0,t1)));
    store16(x+16,a,b,c,d,bitonic(_mm512_max_epu32(t0,t1)));
    return true;
}
} // namespace compact512
#endif

inline size_t make_run(Record* x, size_t n) {
#if defined(__AVX512F__) || defined(__AVX2__)
    size_t i = leaves::natural(x,n);
    size_t end = std::min(n,detail::min_run);
    if (i>=end) return i;
    if (end==detail::min_run && i<detail::min_run/2) {
#if defined(__AVX512F__)
        if (compact512::sort32(x)) return end;
#elif defined(__AVX2__)
        if (compact::sort32(x)) return end;
#endif
        detail::sort32(x);
        return end;
    }
    for (; i<end; ++i) {
        Record value = x[i];
        size_t j = i;
        while (j && value.key<x[j-1].key) {
            x[j] = x[j-1];
            --j;
        }
        x[j] = value;
    }
    return end;
#elif POWERSORT_VEC128
    return vec128::make_run(x,n);
#else
    return detail::make_run<true>(x,n);
#endif
}

} // namespace powersort::opt
