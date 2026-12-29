#pragma once
#include "leaves.hpp"

#if defined(__AVX2__) && !defined(__AVX512F__)
#define POWERSORT_COMPACT_PAIR 1
namespace powersort::fourway_detail {

// A 27-bit key offset leaves five bits for the original slot of each
// record in two 16-record windows. Slots put all left ties first.
template<bool Back>
inline size_t compact_window(Record* out, const Record* left, const Record* right,
                             uint32_t lower) {
    using detail::V;
    V minimum = _mm256_set1_epi32(lower);
    struct Inputs { V lo, hi; };
    auto load = [](const Record* p) -> Inputs {
        return {detail::load(p),detail::load(p+4)};
    };
    // The two-lane groups after shuffle_ps are in order 0, 2, 1, 3.
    // Restore ascending order on the left and descending on the right.
    auto reversed = [](V x) {
        return _mm256_permutevar8x32_epi32(x,_mm256_setr_epi32(7,6,3,2,5,4,1,0));
    };
    auto tags = [&](Inputs x, int base) {
        auto keys = _mm256_castps_si256(_mm256_shuffle_ps(
            _mm256_castsi256_ps(x.lo),_mm256_castsi256_ps(x.hi),0xdd));
        auto t = opt::compact::pack(keys,minimum,base);
        return base >= 16 ? reversed(t) : _mm256_permute4x64_epi64(t,0xd8);
    };
    Inputs a = load(left), b = load(left+8), c = load(right), d = load(right+8);
    V x = tags(a,0), y = tags(b,8), u = tags(d,24), v = tags(c,16);
    V lo = Back ? _mm256_max_epu32(x,u) : _mm256_min_epu32(x,u);
    V hi = Back ? _mm256_max_epu32(y,v) : _mm256_min_epu32(y,v);
    V m = _mm256_cmpeq_epi32(lo,x), n = _mm256_cmpeq_epi32(hi,y);
    // Only the count matters. Each winning 16-bit mask contributes two bits.
    unsigned mask = _mm256_movemask_epi8(_mm256_packs_epi32(m,n));
    unsigned count = std::popcount(mask)/2;
    if (!count || count == 16) return count;

    auto payloads = [&](Inputs l, Inputs r, V select) {
        auto unpack = [](Inputs p) {
            return _mm256_castps_si256(_mm256_shuffle_ps(
                _mm256_castsi256_ps(p.lo),_mm256_castsi256_ps(p.hi),0x88));
        };
        V lhs = _mm256_permute4x64_epi64(unpack(l),0xd8);
        return _mm256_blendv_epi8(reversed(unpack(r)),lhs,select);
    };
    V first = payloads(a,d,m), last = payloads(b,c,n);
    auto store = [&](Record* dst, V t) {
        V sorted = opt::compact::bitonic(t);
        // The winning payload for slot i is at i on the left or 31-i on
        // the right. Complement the low four bits for right-hand slots.
        V from_right = _mm256_srai_epi32(_mm256_slli_epi32(sorted,27),31);
        V index = _mm256_xor_si256(sorted,from_right);
        V value = _mm256_castps_si256(_mm256_blendv_ps(
            _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(first,index)),
            _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(last,index)),
            _mm256_castsi256_ps(_mm256_slli_epi32(index,28))));
        V keys = _mm256_add_epi32(_mm256_srli_epi32(sorted,5),minimum);
        V low = _mm256_unpacklo_epi32(value,keys), high = _mm256_unpackhi_epi32(value,keys);
        detail::store(dst,_mm256_permute2x128_si256(low,high,0x20));
        detail::store(dst+4,_mm256_permute2x128_si256(low,high,0x31));
    };
    opt::compact::split(lo,hi);
    store(out,lo);
    store(out+8,hi);
    return count;
}

} // namespace powersort::fourway_detail

#elif defined(POWERSORT_EXPERIMENT_NEON_COMPACT) && defined(__aarch64__) && \
      defined(__ARM_NEON) && !defined(__AARCH64EB__) && POWERSORT_VEC128 && !POWERSORT_SCALABLE
#include <arm_neon.h>
#define POWERSORT_COMPACT_PAIR 1
namespace powersort::fourway_detail {

// Both input key ranges fit in a common 28-bit span. A tag names the
// original record, so a table lookup can recover its payload after ranking.
template<bool Back>
inline size_t compact_window(Record* out, const Record* left, const Record* right,
                             uint32_t lower) {
    using vec128::U32;
    auto a = vec128::load(left), b = vec128::load(left+4);
    auto c = vec128::load(right), d = vec128::load(right+4);
    auto tokens = [=](vec128::Block v, U32 positions) {
        return ((vec128::keys(v)-lower)<<4) | positions;
    };
    auto x = tokens(a,U32{0,1,2,3}), y = tokens(b,U32{4,5,6,7});
    auto u = vec128::reverse(tokens(d,U32{12,13,14,15}));
    auto v = vec128::reverse(tokens(c,U32{8,9,10,11}));
    U32 lo = Back ? vmaxq_u32(x,u) : vminq_u32(x,u);
    U32 hi = Back ? vmaxq_u32(y,v) : vminq_u32(y,v);
    unsigned count = 0u-vaddvq_u32(vec128::equal(lo,x)+vec128::equal(hi,y));
    if (!count || count == 8) return count;
    uint8x16x4_t table = {{vreinterpretq_u8_u32(vec128::payloads(a)),
                           vreinterpretq_u8_u32(vec128::payloads(b)),
                           vreinterpretq_u8_u32(vec128::payloads(c)),
                           vreinterpretq_u8_u32(vec128::payloads(d))}};
    auto store = [&](Record* dst, U32 block) {
        auto p = vec128::partner<2>(block);
        U32 step = vbslq_u32(U32{0,0,~0u,~0u}, vmaxq_u32(block,p), vminq_u32(block,p));
        p = vec128::partner<1>(step);
        U32 sorted = vbslq_u32(U32{0,~0u,0,~0u}, vmaxq_u32(step,p), vminq_u32(step,p));
        // Four consecutive byte addresses for each payload in the table.
        U32 index = (sorted & 15u)*0x04040404u + 0x03020100u;
        auto payload = vqtbl4q_u8(table,vreinterpretq_u8_u32(index));
        vec128::store(dst,(sorted>>4)+lower,vreinterpretq_u32_u8(payload));
    };
    store(out,vminq_u32(lo,hi));
    store(out+4,vmaxq_u32(lo,hi));
    return count;
}

} // namespace powersort::fourway_detail
#endif
