#pragma once
#include "four_scratch.hpp"

#if POWERSORT_VEC128
#include "vec128.hpp"
#endif

#if defined(__AVX512F__) || defined(__AVX2__) || POWERSORT_VEC128
namespace powersort::fourway_detail {

#if POWERSORT_VEC128
inline constexpr size_t regular_lanes = 2;
#else
inline constexpr size_t regular_lanes = detail::lanes_per_register;
#endif

inline bool regular_four_order(const Record* w, const Record* x, const Record* y,
                               const Record* z) {
#if POWERSORT_VEC128
    auto a = vec128::keys(w), b = vec128::keys(x);
    auto c = vec128::keys(y), d = vec128::keys(z);
    auto next = vec128::keys(w+1);
    return !vec128::any(vec128::greater_equal(a,b) | vec128::greater_equal(b,c) |
                        vec128::greater_equal(c,d) | vec128::greater_equal(d,next));
#else
    auto a = detail::load(w), b = detail::load(x), c = detail::load(y), d = detail::load(z);
    auto next = detail::load(w+1);
#if defined(__AVX512F__)
    unsigned mask = _mm512_cmplt_epu32_mask(a,b) & _mm512_cmplt_epu32_mask(b,c) &
                    _mm512_cmplt_epu32_mask(c,d) & _mm512_cmplt_epu32_mask(d,next);
    return (mask & 0xaaaa) == 0xaaaa;
#else
    auto bias = _mm256_set1_epi32(INT32_MIN);
    a = _mm256_xor_si256(a,bias);
    b = _mm256_xor_si256(b,bias);
    c = _mm256_xor_si256(c,bias);
    d = _mm256_xor_si256(d,bias);
    next = _mm256_xor_si256(next,bias);
    auto first = _mm256_and_si256(_mm256_cmpgt_epi32(b,a),_mm256_cmpgt_epi32(c,b));
    auto second = _mm256_and_si256(_mm256_cmpgt_epi32(d,c),_mm256_cmpgt_epi32(next,d));
    auto mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(first,second)));
    return (mask & 0xaa) == 0xaa;
#endif
#endif
}

inline void transpose_four(Record* out, const Record* a, const Record* b,
                           const Record* c, const Record* d, size_t length) {
    constexpr size_t lanes = regular_lanes;
    size_t i = 0;
    for (; i+lanes <= length; i += lanes) {
#if POWERSORT_VEC128
        auto w = vec128::load_pair(a+i), x = vec128::load_pair(b+i);
        auto y = vec128::load_pair(c+i), z = vec128::load_pair(d+i);
        vec128::store_pair(out+4*i,__builtin_shufflevector(w,x,0,1,4,5));
        vec128::store_pair(out+4*i+2,__builtin_shufflevector(y,z,0,1,4,5));
        vec128::store_pair(out+4*i+4,__builtin_shufflevector(w,x,2,3,6,7));
        vec128::store_pair(out+4*i+6,__builtin_shufflevector(y,z,2,3,6,7));
#else
        auto w = detail::load(a+i), x = detail::load(b+i);
        auto y = detail::load(c+i), z = detail::load(d+i);
#if defined(__AVX512F__)
        auto lower_pairs = _mm512_setr_epi64(0,8,1,9,2,10,3,11);
        auto upper_pairs = _mm512_setr_epi64(4,12,5,13,6,14,7,15);
        auto lo = _mm512_setr_epi64(0,1,8,9,2,3,10,11);
        auto hi = _mm512_setr_epi64(4,5,12,13,6,7,14,15);
        auto wx_lo = _mm512_permutex2var_epi64(w,lower_pairs,x);
        auto wx_hi = _mm512_permutex2var_epi64(w,upper_pairs,x);
        auto yz_lo = _mm512_permutex2var_epi64(y,lower_pairs,z);
        auto yz_hi = _mm512_permutex2var_epi64(y,upper_pairs,z);
        detail::store(out+4*i,_mm512_permutex2var_epi64(wx_lo,lo,yz_lo));
        detail::store(out+4*i+lanes,_mm512_permutex2var_epi64(wx_lo,hi,yz_lo));
        detail::store(out+4*i+2*lanes,_mm512_permutex2var_epi64(wx_hi,lo,yz_hi));
        detail::store(out+4*i+3*lanes,_mm512_permutex2var_epi64(wx_hi,hi,yz_hi));
#else
        auto wx_even = _mm256_unpacklo_epi64(w,x);
        auto wx_odd = _mm256_unpackhi_epi64(w,x);
        auto yz_even = _mm256_unpacklo_epi64(y,z);
        auto yz_odd = _mm256_unpackhi_epi64(y,z);
        detail::store(out+4*i, _mm256_permute2x128_si256(wx_even,yz_even,0x20));
        detail::store(out+4*i+lanes, _mm256_permute2x128_si256(wx_odd,yz_odd,0x20));
        detail::store(out+4*i+2*lanes, _mm256_permute2x128_si256(wx_even,yz_even,0x31));
        detail::store(out+4*i+3*lanes, _mm256_permute2x128_si256(wx_odd,yz_odd,0x31));
#endif
#endif
    }
    for (; i < length; ++i) {
        Record w = a[i], x = b[i], y = c[i], z = d[i];
        out[4*i] = w;
        out[4*i+1] = x;
        out[4*i+2] = y;
        out[4*i+3] = z;
    }
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline bool merge_four_regular(Record* x, size_t length, detail::Workspace& workspace) {
    if (length < 2) return false;
#if POWERSORT_VEC128
    constexpr size_t lanes = vec128::lanes;
#else
    constexpr size_t lanes = regular_lanes;
#endif
    const Record* runs[] = {x,x+length,x+2*length,x+3*length};
    unsigned order[] = {0,1,2,3};
    auto compare = [&](size_t a, size_t b) {
        if (runs[order[a]][0].key > runs[order[b]][0].key)
            std::swap(order[a],order[b]);
    };
    compare(0,1);
    compare(2,3);
    compare(0,2);
    compare(1,3);
    compare(1,2);
    const auto* a = runs[order[0]];
    const auto* b = runs[order[1]];
    const auto* c = runs[order[2]];
    const auto* d = runs[order[3]];
    if (d[0].key >= a[1].key || d[length-2].key >= a[length-1].key ||
        a[length-1].key >= b[length-1].key || b[length-1].key >= c[length-1].key ||
        c[length-1].key >= d[length-1].key) return false;

    size_t i = 0;
    for (; i+lanes < length; i += lanes)
        if (!regular_four_order(a+i,b+i,c+i,d+i)) return false;
    for (; i+1 < length; ++i)
        if (a[i].key >= b[i].key || b[i].key >= c[i].key ||
            c[i].key >= d[i].key || d[i].key >= a[i+1].key) return false;

    // Each 4*i-record output prefix can read B in place through L/3
    // records per run and C through 2*L/3. Save the remaining records
    // from a run only when the next phase starts writing across it.
    size_t first = length/3, second = 2*length/3-first;
    size_t last = length-first-second;
    size_t padding = 2*last-first-second;
    Record* temp = reserve_exact(workspace,padding+length+last);
    Record* saved_a = temp+padding;
    Record* saved_b = saved_a+length;
    std::memcpy(saved_a,runs[0],length*sizeof(Record));
    const Record* initial[] = {saved_a,runs[1],runs[2],runs[3]};
    transpose_four(x,initial[order[0]],initial[order[1]],initial[order[2]],
                   initial[order[3]],first);

    // B's next segment fits in A's consumed prefix. Its final segment
    // goes beyond A so the final phase can read both without overlap.
    size_t prefix = first+second;
    std::memcpy(temp,runs[1]+first,second*sizeof(Record));
    std::memcpy(saved_b,runs[1]+prefix,last*sizeof(Record));
    const Record* middle[] = {saved_a+first,temp,runs[2]+first,runs[3]+first};
    transpose_four(x+4*first,middle[order[0]],middle[order[1]],middle[order[2]],
                   middle[order[3]],second);

    // Padding covers the rounding difference when the two remaining
    // C/D segments together are longer than A's consumed prefix.
    std::memcpy(temp,runs[2]+prefix,last*sizeof(Record));
    std::memcpy(temp+last,runs[3]+prefix,last*sizeof(Record));
    const Record* remaining[] = {saved_a+prefix,saved_b,temp,temp+last};
    transpose_four(x+4*prefix,remaining[order[0]],remaining[order[1]],
                   remaining[order[2]],remaining[order[3]],last);
    return true;
}

}  // namespace powersort::fourway_detail
#endif
