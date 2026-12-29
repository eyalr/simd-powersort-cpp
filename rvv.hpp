#pragma once

#include <riscv_vector.h>

#include "baseline/powersort.hpp"

namespace powersort::scalable {

inline size_t lanes() {
    return __riscv_vsetvlmax_e32m1();
}

// Each stream of the segmented load/store accesses a uint32_t member
// at its actual address. Record stride and member order follow record.hpp.
inline vuint32m1x2_t load_records(const Record* x, size_t vl) {
    return __riscv_vlseg2e32_v_u32m1x2(&x->payload, vl);
}

inline vuint32m1_t load_keys(const Record* x, size_t vl) {
    return __riscv_vlse32_v_u32m1(&x->key, sizeof(Record), vl);
}

inline vuint32m1_t choose(vuint32m1_t a, vuint32m1_t b, vbool32_t take_b, size_t vl) {
    return __riscv_vmerge_vvm_u32m1(a, b, take_b, vl);
}

// k is the power-of-two window size, up to the native e32m1 lane count.
// In either direction a mixed window is stored in ascending stable order.
// For a single-sided window the caller transfers the records.
template<bool Back>
inline size_t window(Record* out, const Record* left, const Record* right, size_t k) {
    if (k == 1) return Back ? left->key > right->key : left->key <= right->key;
    auto l = load_records(left, k);
    auto r = load_records(right, k);
    auto indices = __riscv_vid_v_u32m1(k);
    auto reversed = __riscv_vrsub_vx_u32m1(indices, k-1, k);
    auto lkey = __riscv_vget_v_u32m1x2_u32m1(l, 1);
    auto rkey = __riscv_vrgather_vv_u32m1(__riscv_vget_v_u32m1x2_u32m1(r, 1), reversed, k);
    auto take_left = Back ? __riscv_vmsgtu_vv_u32m1_b32(lkey, rkey, k)
                          : __riscv_vmsleu_vv_u32m1_b32(lkey, rkey, k);
    size_t consumed = __riscv_vcpop_m_b32(take_left, k);
    if (consumed == 0 || consumed == k) return consumed;

    auto key = choose(rkey, lkey, take_left, k);
    auto slot = choose(__riscv_vadd_vx_u32m1(reversed, k, k), indices, take_left, k);

    // Pairing the ascending left window with the reversed right window
    // selects a bitonic sequence. Split it with a butterfly, comparing
    // original slots on equal keys so every exchange preserves stability.
    for (size_t distance = k/2; distance != 0; distance /= 2) {
        auto partner = __riscv_vxor_vx_u32m1(indices, distance, k);
        auto other_key = __riscv_vrgather_vv_u32m1(key, partner, k);
        auto other_slot = __riscv_vrgather_vv_u32m1(slot, partner, k);
        auto greater = __riscv_vmsgtu_vv_u32m1_b32(key, other_key, k);
        auto equal = __riscv_vmseq_vv_u32m1_b32(key, other_key, k);
        auto later_slot = __riscv_vmsgtu_vv_u32m1_b32(slot, other_slot, k);
        auto other_first = __riscv_vmor_mm_b32(greater, __riscv_vmand_mm_b32(equal, later_slot, k), k);
        auto high = __riscv_vmsgtu_vv_u32m1_b32(indices, partner, k);
        auto swap = __riscv_vmxor_mm_b32(other_first, high, k);
        key = choose(key, other_key, swap, k);
        slot = choose(slot, other_slot, swap, k);
    }
    auto from_right = __riscv_vmsgeu_vx_u32m1_b32(slot, k, k);
    auto right_slot = __riscv_vsub_vx_u32m1(slot, k, k);
    auto lvalue = __riscv_vrgather_vv_u32m1(__riscv_vget_v_u32m1x2_u32m1(l, 0), slot, k);
    auto rvalue = __riscv_vrgather_vv_u32m1(__riscv_vget_v_u32m1x2_u32m1(r, 0), right_slot, k);
    auto value = choose(lvalue, rvalue, from_right, k);
    auto result = __riscv_vset_v_u32m1_u32m1x2(l, 0, value);
    result = __riscv_vset_v_u32m1_u32m1x2(result, 1, key);
    __riscv_vsseg2e32_v_u32m1x2(&out->payload, result, k);
    return consumed;
}

inline size_t threshold_prefix(const Record* x, uint32_t key, bool include_equal, size_t k) {
    if (k == 0) return 0;
    auto current = load_keys(x, k);
    auto bad = include_equal ? __riscv_vmsgtu_vx_u32m1_b32(current, key, k)
                             : __riscv_vmsgeu_vx_u32m1_b32(current, key, k);
    auto first = __riscv_vfirst_m_b32(bad, k);
    return first < 0 ? k : static_cast<size_t>(first);
}

template<detail::Order Order>
inline size_t scan(const Record* x, size_t i, size_t n) {
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n-i);
        auto current = load_keys(x+i, vl);
        auto previous = __riscv_vslide1up_vx_u32m1(current, x[i-1].key, vl);
        vbool32_t bad;
        if constexpr (Order == detail::Order::increasing)
            bad = __riscv_vmsgtu_vv_u32m1_b32(previous, current, vl);
        else if constexpr (Order == detail::Order::decreasing)
            bad = __riscv_vmsleu_vv_u32m1_b32(previous, current, vl);
        else
            bad = __riscv_vmsne_vv_u32m1_b32(previous, current, vl);
        auto first = __riscv_vfirst_m_b32(bad, vl);
        if (first >= 0) return i + static_cast<size_t>(first);
        i += vl;
    }
    return i;
}

} // namespace powersort::scalable
