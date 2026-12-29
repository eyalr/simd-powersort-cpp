#pragma once

#include <arm_sve.h>

#include "baseline/powersort.hpp"

namespace powersort::scalable {

inline size_t lanes() {
    size_t width = svcntw();
    // Prevent LLVM from treating the ACLE count as a power of two. Linux
    // can select widths such as 384 bits, which require the padded network.
    __asm__("" : "+r"(width));
    return width;
}

inline svuint32x2_t load(svbool_t active, const Record* x) {
    // LD2 reads the two actual uint32_t fields of each covered Record.
    return svld2_u32(active, &x->payload);
}

inline size_t first_true(svbool_t active, svbool_t matches) {
    return svcntp_b32(active, svbrkb_b_z(active, matches));
}

template<bool Back, bool Padded>
inline void bitonic(svbool_t active, svuint32_t indices, size_t k,
                    svuint32_t& keys, svuint32_t& slots) {
    for (size_t step = std::bit_floor(k-1); step; step >>= 1) {
        auto partners = sveor_n_u32_x(active, indices, step);
        auto other_key = svtbl_u32(keys, partners);
        auto other_slot = svtbl_u32(slots, partners);
        auto greater = svcmpgt_u32(active, keys, other_key);
        auto equal = svcmpeq_u32(active, keys, other_key);
        greater = svorr_b_z(active, greater, svcmpgt_u32(equal, slots, other_slot));
        auto high = svcmpne_n_u32(active, svand_n_u32_x(active, indices, step), 0);
        if constexpr (!Back && Padded) high = svnot_b_z(active, high);
        auto take_partner = sveor_b_z(active, greater, high);
        if constexpr (Padded)
            take_partner = svand_b_z(active, take_partner, svcmplt_n_u32(active, partners, k));
        keys = svsel_u32(take_partner, other_key, keys);
        slots = svsel_u32(take_partner, other_slot, slots);
    }
}

// A single-sided result leaves the output untouched so the caller can gallop.
// Both inputs and the mixed output are in ascending memory order.
template<bool Back>
inline size_t window(Record* out, const Record* left, const Record* right, size_t k) {
    auto active = svptrue_b32();
    auto indices = svindex_u32(0, 1);
    auto a = load(active, left);
    auto b = load(active, right);
    auto left_key = svget2_u32(a, 1);
    auto right_key = svrev_u32(svget2_u32(b, 1));
    auto take_left = Back ? svcmpgt_u32(active, left_key, right_key)
                          : svcmple_u32(active, left_key, right_key);
    size_t count = svcntp_b32(active, take_left);
    if (!count || count == k) return count;

    auto right_slots = svsub_u32_x(active, svdup_n_u32(2*k-1), indices);
    auto keys = svsel_u32(take_left, left_key, right_key);
    auto slots = svsel_u32(take_left, indices, right_slots);
    if (std::has_single_bit(k)) {
        bitonic<Back, false>(active, indices, k, keys, slots);
    } else {
        // For uneven widths, pad the conceptual power-of-two window with
        // sentinels that preserve its shape. A forward split takes the
        // minima and makes a peak, so the sentinels belong after a
        // descending sort. A backward split makes a valley and uses the
        // ascending sort. Missing lanes cannot displace a real record.
        bitonic<Back, true>(active, indices, k, keys, slots);
        if constexpr (!Back) {
            keys = svrev_u32(keys);
            slots = svrev_u32(slots);
        }
    }

    auto from_right = svcmpge_n_u32(active, slots, k);
    auto payloads = svsel_u32(from_right,
        svtbl_u32(svget2_u32(b, 0), svsub_n_u32_x(active, slots, k)),
        svtbl_u32(svget2_u32(a, 0), slots));
    svst2_u32(active, &out->payload, svcreate2_u32(payloads, keys));
    return count;
}

inline size_t threshold_prefix(const Record* x, uint32_t key, bool include_equal, size_t k) {
    auto active = svwhilelt_b32(size_t{0}, k);
    auto keys = svget2_u32(load(active, x), 1);
    auto bad = include_equal ? svcmpgt_n_u32(active, keys, key)
                             : svcmpge_n_u32(active, keys, key);
    return first_true(active, bad);
}

template<detail::Order Order>
inline size_t scan(const Record* x, size_t i, size_t n) {
    const size_t k = lanes();
    auto first = svptrue_pat_b32(SV_VL1);
    while (i < n) {
        auto active = svwhilelt_b32(i, n);
        auto current = svget2_u32(load(active, x+i), 1);
        auto previous = svsplice_u32(first, svdup_n_u32(x[i-1].key), current);
        svbool_t bad;
        if constexpr (Order == detail::Order::increasing) bad = svcmpgt_u32(active, previous, current);
        else if constexpr (Order == detail::Order::decreasing) bad = svcmple_u32(active, previous, current);
        else bad = svcmpne_u32(active, previous, current);
        if (svptest_any(active, bad)) return i+first_true(active, bad);
        i += std::min(k,n-i);
    }
    return n;
}

} // namespace powersort::scalable
