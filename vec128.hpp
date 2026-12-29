#pragma once

#include "baseline/powersort.hpp"

#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace powersort::vec128 {

inline constexpr size_t lanes = 4;

// MIPS64 builds use merge windows for interleaving inputs because the
// record-pair shuffles produced incorrect output under QEMU I6400.
#if defined(__mips64) || defined(__mips64__)
inline constexpr bool record_interleaving = false;
#else
inline constexpr bool record_interleaving = true;
#endif

using U32 = uint32_t __attribute__((vector_size(16)));
using I32 = std::int32_t __attribute__((vector_size(16)));
using U64 = std::uint64_t __attribute__((vector_size(16)));

// Clang's PowerPC source compatibility modes disagree on whether a
// comparison produces per-lane masks. These builtins always do.
inline U32 greater(U32 a, U32 b) {
#if defined(__clang__) && defined(__ALTIVEC__)
    return __builtin_bit_cast(U32, __builtin_altivec_vcmpgtuw(a,b));
#else
    return U32(a > b);
#endif
}

inline I32 greater(I32 a, I32 b) {
#if defined(__clang__) && defined(__ALTIVEC__)
    return __builtin_bit_cast(I32, __builtin_altivec_vcmpgtsw(a,b));
#else
    return a > b;
#endif
}

inline U32 equal(U32 a, U32 b) {
#if defined(__clang__) && defined(__ALTIVEC__)
    return __builtin_bit_cast(U32,
        __builtin_altivec_vcmpequw(__builtin_bit_cast(I32,a), __builtin_bit_cast(I32,b)));
#else
    return U32(a == b);
#endif
}

inline U32 less_equal(U32 a, U32 b) {
#if defined(__clang__) && defined(__ALTIVEC__)
    return ~greater(a, b);
#else
    return U32(a <= b);
#endif
}

inline U32 greater_equal(U32 a, U32 b) {
#if defined(__clang__) && defined(__ALTIVEC__)
    return ~greater(b, a);
#else
    return U32(a >= b);
#endif
}

inline U32 not_equal(U32 a, U32 b) {
#if defined(__clang__) && defined(__ALTIVEC__)
    return ~equal(a, b);
#else
    return U32(a != b);
#endif
}

struct Block {
    U32 lo, hi;
};

inline U32 load_pair(const Record* p) {
    U32 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_pair(Record* p, U32 v) {
    __builtin_memcpy(p, &v, sizeof(v));
}

inline Block load(const Record* p) {
    return {load_pair(p), load_pair(p+2)};
}

// Record words are (payload, key) in native memory order. Extracting
// 32-bit words keeps the layout independent of byte order.
inline U32 keys(Block v) {
    return __builtin_shufflevector(v.lo, v.hi, 1, 3, 5, 7);
}

inline U32 payloads(Block v) {
    return __builtin_shufflevector(v.lo, v.hi, 0, 2, 4, 6);
}

inline U32 keys(const Record* p) {
    return keys(load(p));
}

inline void store(Record* p, U32 k, U32 v) {
    store_pair(p, __builtin_shufflevector(v, k, 0, 4, 1, 5));
    store_pair(p+2, __builtin_shufflevector(v, k, 2, 6, 3, 7));
}

inline U32 choose(U32 a, U32 b, U32 use_b) {
    return (a & ~use_b) | (b & use_b);
}

inline bool any(U32 mask) {
    U64 words;
    __builtin_memcpy(&words, &mask, sizeof(words));
    return (words[0] | words[1]) != 0;
}

inline size_t first_true(U32 mask) {
    U32 bits = mask & U32{1, 2, 4, 8};
    return std::min(4, std::countr_zero(bits[0] | bits[1] | bits[2] | bits[3]));
}

inline U32 reverse(U32 v) {
    return __builtin_shufflevector(v, v, 3, 2, 1, 0);
}

struct Tagged {
    U32 key, payload, slot;
};

template<int Distance>
inline U32 partner(U32 v) {
    if constexpr (Distance == 2) return __builtin_shufflevector(v, v, 2, 3, 0, 1);
    else return __builtin_shufflevector(v, v, 1, 0, 3, 2);
}

#if defined(__ARMEB__) || defined(__MIPSEB__)
// Broadcast the selected comparison to each pair on big-endian Armv7 and MIPS. This avoids
// materializing the alternating lane mask through an endian-sensitive
// narrowing and shuffle sequence.
template<int Distance, bool DescendSecond = false, class Mask>
inline Mask pair_swap_mask(Mask greater) {
    if constexpr (Distance == 2)
        return __builtin_shufflevector(greater, greater, 0, 1, 0, 1);
    else if constexpr (DescendSecond)
        return __builtin_shufflevector(greater, greater, 0, 0, 3, 3);
    else
        return __builtin_shufflevector(greater, greater, 0, 0, 2, 2);
}
#endif

template<int Distance>
inline Tagged exchange(Tagged v, [[maybe_unused]] U32 high) {
    U32 other_key = partner<Distance>(v.key);
    U32 other_slot = partner<Distance>(v.slot);
    U32 other_first = greater(v.key, other_key) |
                      (equal(v.key, other_key) & greater(v.slot, other_slot));
#if defined(__ARMEB__) || defined(__MIPSEB__)
    U32 swap = pair_swap_mask<Distance>(other_first);
#else
    U32 swap = other_first ^ high;
#endif
    return {choose(v.key, other_key, swap),
            choose(v.payload, partner<Distance>(v.payload), swap),
            choose(v.slot, other_slot, swap)};
}

inline Tagged bitonic(Tagged v) {
    return exchange<1>(exchange<2>(v, U32{0, 0, ~0u, ~0u}), U32{0, ~0u, 0, ~0u});
}

// Inputs are four consecutive records each, numbered in memory order.
// Return the number taken from the left and leave a single-sided transfer
// to the caller. In either direction, a mixed result is stored in ascending
// stable order.
template<bool Back>
inline size_t window(Record* out, const Record* left, const Record* right) {
    Block l = load(left), r = load(right);
    U32 x = keys(l), y = reverse(keys(r));
    U32 take_left = Back ? greater(x, y) : less_equal(x, y);
    // With one side reversed, the left-winning comparisons form a prefix
    // (forward) or suffix (backward). The endpoints detect full windows.
    if (!take_left[Back ? 3 : 0]) return 0;
    if (take_left[Back ? 0 : 3]) return lanes;

    U32 slots_left{0, 1, 2, 3}, slots_right{7, 6, 5, 4};
    Tagged selected{choose(y, x, take_left),
                    choose(reverse(payloads(r)), payloads(l), take_left),
                    choose(slots_right, slots_left, take_left)};
    auto v = bitonic(selected);
    store(out, v.key, v.payload);
    return 1 + size_t(bool(take_left[1])) + size_t(bool(take_left[2]));
}

// s is left when moving forward and right when moving backward. Only t
// needs a fifth record in the direction of travel.
template<bool Back>
inline bool interleave(Record* out, const Record* s, const Record* t) {
    const Record* left = Back ? t-lanes : s;
    const Record* right = Back ? s-lanes : t;
    Block l = load(left), r = load(right);
    U32 x = keys(l), y = keys(r);
    U32 bad = less_equal(x, y);
    if constexpr (Back) {
        U32 key{left[-1].key};
        U32 previous = __builtin_shufflevector(key, x, 0, 4, 5, 6);
        bad |= greater(previous, y);
    } else {
        U32 key{right[lanes].key};
        U32 next = __builtin_shufflevector(y, key, 1, 2, 3, 4);
        bad |= greater(x, next);
    }
    if (any(bad)) return false;

    if constexpr (Back) out -= 2*lanes;
    store_pair(out, __builtin_shufflevector(r.lo, l.lo, 0, 1, 4, 5));
    store_pair(out+2, __builtin_shufflevector(r.lo, l.lo, 2, 3, 6, 7));
    store_pair(out+4, __builtin_shufflevector(r.hi, l.hi, 0, 1, 4, 5));
    store_pair(out+6, __builtin_shufflevector(r.hi, l.hi, 2, 3, 6, 7));
    return true;
}

// A pair from each run can sometimes move in lockstep. Check the
// selected pairs and the one neighboring record that could displace them.
template<bool Back, bool LeftFirst>
inline size_t interleave_pairs(Record* out, const Record* left,
                               const Record* right, size_t available) {
    size_t count = 0;
    for (; available-count >= lanes; count += 2) {
        const Record* l = Back ? left-count-lanes : left+count;
        const Record* r = Back ? right-count-lanes : right+count;
        const Record* l_pair = l + (Back ? 2 : 0);
        const Record* r_pair = r + (Back ? 2 : 0);
        if constexpr (LeftFirst) {
            if (l_pair[1].key > r_pair[0].key || r[1].key >= l[2].key) break;
        } else {
            if (r_pair[1].key >= l_pair[0].key || l[1].key > r[2].key) break;
        }

        auto a = load_pair(l_pair), b = load_pair(r_pair);
        Record* dst = Back ? out-2*count-lanes : out+2*count;
        store_pair(dst,LeftFirst ? a : b);
        store_pair(dst+2,LeftFirst ? b : a);
    }
    return count;
}

template<bool Back>
inline size_t interleave_pairs(Record* out, const Record* left,
                               const Record* right, size_t available) {
    if (available < lanes) return 0;
    bool left_first = detail::at<Back>(left,0).key <= detail::at<Back>(right,0).key;
    return left_first ? interleave_pairs<Back,true>(out,left,right,available)
                      : interleave_pairs<Back,false>(out,left,right,available);
}

inline size_t threshold_prefix(const Record* x, uint32_t key, bool include_equal) {
    U32 current = keys(x);
    U32 limit{key, key, key, key};
    return first_true(include_equal ? greater(current, limit) : greater_equal(current, limit));
}

template<detail::Order Order>
inline U32 failures(U32 previous, U32 current) {
    U32 before = __builtin_shufflevector(previous, current, 3, 4, 5, 6);
    if constexpr (Order == detail::Order::increasing) return greater(before, current);
    else if constexpr (Order == detail::Order::decreasing) return less_equal(before, current);
    else return not_equal(before, current);
}

#if defined(__SSE2__)
inline __m128i signed_adjacent_drops(const Record* x) {
    auto prev = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x-1));
    auto next = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
    return _mm_cmpgt_epi32(prev,next);
}
#endif

template<detail::Order Order>
inline size_t scan(const Record* x, size_t i, size_t n) {
#if POWERSORT_SCALABLE
    if (n-i >= lanes && scalable::lanes() >= lanes) return scalable::scan<Order>(x,i,n);
#endif
    if (n-i >= lanes) {
        U32 previous{0, 0, 0, x[i-1].key};
        U32 current = keys(x+i);
        if (U32 bad = failures<Order>(previous, current); any(bad))
            return i+first_true(bad);
        i += lanes;
        previous = current;
#if defined(__SSE2__)
        if constexpr (Order == detail::Order::increasing) {
            const size_t first = i;
            constexpr size_t width = 8;
            for (; n-i >= width; i += width) {
                auto a = signed_adjacent_drops(x+i), b = signed_adjacent_drops(x+i+2);
                auto c = signed_adjacent_drops(x+i+4), d = signed_adjacent_drops(x+i+6);
                auto bad = _mm_or_si128(_mm_or_si128(a,b),_mm_or_si128(c,d));
                // If the block is increasing in signed order and its endpoints
                // have the same sign, every key lies in one unsigned half.
                if ((_mm_movemask_ps(_mm_castsi128_ps(bad)) & 0xa) ||
                    ((x[i-1].key ^ x[i+width-1].key) >> 31)) break;
            }
            if (i != first && n-i >= lanes) previous = keys(x+i-lanes);
        }
#endif

        for (; n-i >= 4*lanes; i += 4*lanes) {
            U32 a = keys(x+i), b = keys(x+i+lanes);
            U32 c = keys(x+i+2*lanes), d = keys(x+i+3*lanes);
            U32 bad_a = failures<Order>(previous, a), bad_b = failures<Order>(a, b);
            U32 bad_c = failures<Order>(b, c), bad_d = failures<Order>(c, d);
            if (any(bad_a | bad_b | bad_c | bad_d)) {
                if (any(bad_a)) return i+first_true(bad_a);
                if (any(bad_b)) return i+lanes+first_true(bad_b);
                if (any(bad_c)) return i+2*lanes+first_true(bad_c);
                return i+3*lanes+first_true(bad_d);
            }
            previous = d;
        }
        for (; n-i >= lanes; i += lanes) {
            current = keys(x+i);
            if (U32 bad = failures<Order>(previous, current); any(bad))
                return i+first_true(bad);
            previous = current;
        }
    }
    return detail::scan<Order, false>(x, i, n);
}

inline size_t scan_ascending(const Record* x, size_t i, size_t n) {
    return scan<detail::Order::increasing>(x, i, n);
}

inline U32 flip_pair(U32 records) {
    return __builtin_shufflevector(records, records, 2, 3, 0, 1);
}

inline void reverse_records(Record* first, Record* last) {
    while (last-first >= 8) {
        auto front = load(first);
        auto back = load(last-4);
        last -= 4;
        store_pair(first, flip_pair(back.hi));
        store_pair(first+2, flip_pair(back.lo));
        store_pair(last, flip_pair(front.hi));
        store_pair(last+2, flip_pair(front.lo));
        first += 4;
    }
#if defined(__SSE2__)
    if (last-first >= 4) {
        auto front = load_pair(first), back = load_pair(last-2);
        store_pair(first,flip_pair(back));
        store_pair(last-2,flip_pair(front));
        if (last-first >= 6) std::swap(first[2],last[-3]);
        return;
    }
#endif
    std::reverse(first, last);
}

#if defined(__SSE2__)
[[gnu::noinline]]
inline size_t reverse_descending_pairs(Record* x, size_t n) {
    size_t i = 0;
    U32 within_pair{UINT32_MAX, 0, UINT32_MAX, 0};
    for (; n-i > lanes; i += lanes) {
        U32 before = keys(x+i), after = keys(x+i+1);
        if (any(choose(less_equal(before,after),not_equal(before,after),within_pair)))
            break;
    }
    while (n-i >= 2 && x[i].key == x[i+1].key) {
        if (n-i > 2 && x[i+1].key == x[i+2].key) return 0;
        i += 2;
        if (i < n && x[i-1].key < x[i].key) break;
    }
    if (i < 4 || (i < n && x[i-1].key >= x[i].key)) return 0;

    // Reverse the order of the pairs while preserving the records in them.
    Record* first = x;
    Record* last = x+i;
    while (last-first >= 8) {
        last -= 4;
        auto front = load(first), back = load(last);
        store_pair(first,back.hi);
        store_pair(first+2,back.lo);
        store_pair(last,front.hi);
        store_pair(last+2,front.lo);
        first += 4;
    }
    if (last-first >= 4) {
        auto a = load_pair(first), b = load_pair(last-2);
        store_pair(first,b);
        store_pair(last-2,a);
    }
    return i;
}

// The first tie begins at i-1. Handle short groups in registers and skip
// whole vectors on long groups. Leave the final run reversal to natural().
[[gnu::noinline]]
inline size_t finish_descending(Record* x, size_t i, size_t n) {
    using detail::Order;
    do {
        size_t first = i-1;
        uint32_t key = x[i].key;
        ++i;
        if (n-i >= 4) {
            if (x[i].key != key) {
                std::swap(x[first],x[first+1]);
            } else if (x[i+1].key != key) {
                std::swap(x[first],x[i]);
                ++i;
            } else if (x[i+2].key != key) {
                auto a = load_pair(x+first), b = load_pair(x+i);
                store_pair(x+first,flip_pair(b));
                store_pair(x+i,flip_pair(a));
                i += 2;
            } else if (x[i+3].key != key) {
                auto a = load_pair(x+first), b = load_pair(x+i+1);
                store_pair(x+first,flip_pair(b));
                store_pair(x+i+1,flip_pair(a));
                i += 3;
            } else if (n-i >= 6 && x[i+4].key == key && x[i+5].key == key &&
                       (n-i == 6 || x[i+6].key != key)) {
                // One complete eight-record reversal fits in registers.
                auto a = load(x+first), b = load(x+first+lanes);
                store_pair(x+first,flip_pair(b.hi));
                store_pair(x+first+2,flip_pair(b.lo));
                store_pair(x+first+lanes,flip_pair(a.hi));
                store_pair(x+first+lanes+2,flip_pair(a.lo));
                i += 6;
            } else {
                i += 4;
                U32 expected{key,key,key,key};
                for (; n-i >= lanes; i += lanes) {
                    U32 bad = not_equal(keys(x+i),expected);
                    unsigned mask = _mm_movemask_ps(_mm_castsi128_ps(std::bit_cast<__m128i>(bad)));
                    if (mask) {
                        i += std::countr_zero(mask);
                        break;
                    }
                }
                while (i < n && x[i].key == key) ++i;
                reverse_records(x+first,x+i);
            }
        } else {
            while (i < n && x[i].key == key) ++i;
            reverse_records(x+first,x+i);
        }
        if (i == n || key < x[i].key) break;
        i = detail::scan<Order::decreasing,false>(x,i+1,n);
    } while (i < n && x[i-1].key == x[i].key);
    return i;
}
#endif

inline size_t natural(Record* x, size_t n) {
    using detail::Order;
    if (n < 2) return n;
    size_t i = 1;
    if (x[0].key == x[1].key) i = scan<Order::equal>(x, 2, n);
    if (i == n) return n;
    if (x[i-1].key < x[i].key) return scan_ascending(x, i+1, n);

#if defined(__SSE2__)
    if (i == 2 && n >= 32 && x[2].key == x[3].key)
        if (size_t length = reverse_descending_pairs(x,n)) return length;
#endif

    // Reverse ties twice so the descending run's original tie order survives.
#if defined(__SSE2__)
    if (i > 1) reverse_records(x,x+i);
    i = scan<Order::decreasing>(x,i+1,n);
    if (i < n && x[i-1].key == x[i].key) i = finish_descending(x,i,n);
#else
    if (i > 1) std::reverse(x, x+i);
    i = scan<Order::decreasing>(x, i+1, n);
    while (i < n && x[i-1].key == x[i].key) {
        size_t first = i-1;
        uint32_t key = x[i].key;
        ++i;
        // The next four keys can establish the ends of short plateaus.
        // Use fixed swaps for those groups and scan only when a group continues.
        if (n-i >= 4) {
            if (x[i].key != key) {
                if (x[i].key < key && x[i].key == x[i+1].key && x[i].key != x[i+2].key) {
                    U32 a = load_pair(x+first), b = load_pair(x+i);
                    store_pair(x+first, flip_pair(a));
                    store_pair(x+i, flip_pair(b));
                    i += 2;
                } else {
                    std::swap(x[first], x[first+1]);
                }
            } else if (x[i+1].key != key) {
                std::swap(x[first], x[i]);
                ++i;
            } else if (x[i+2].key != key) {
                auto records = load(x+first);
                store_pair(x+first, flip_pair(records.hi));
                store_pair(x+first+2, flip_pair(records.lo));
                i += 2;
            } else if (x[i+3].key != key) {
                std::swap(x[first], x[i+2]);
                std::swap(x[first+1], x[i+1]);
                i += 3;
            } else {
                i += 4;
#if POWERSORT_SCALABLE
                i = scan<Order::equal>(x, i, n);
#else
                for (; i < n && x[i].key == key; ++i) {}
#endif
                reverse_records(x+first, x+i);
            }
        } else {
            for (; i < n && x[i].key == key; ++i) {}
            std::reverse(x+first, x+i);
        }
        if (i == n || x[i-1].key < x[i].key) break;
#if POWERSORT_SCALABLE
        i = scan<Order::decreasing>(x, i+1, n);
#else
        i = detail::scan<Order::decreasing, false>(x, i+1, n);
#endif
    }
#endif
    reverse_records(x, x+i);
    return i;
}

namespace compact {

inline constexpr uint32_t span = (1u << 27) - 1u;

inline U32 minimum(U32 a, U32 b) {
    return choose(a, b, greater(a, b));
}

inline I32 as_signed(U32 value) {
    I32 signed_value;
    __builtin_memcpy(&signed_value, &value, sizeof(value));
    return signed_value;
}

inline void split(I32& a, I32& b) {
    I32 swap = (a ^ b) & greater(a, b);
    a ^= swap;
    b ^= swap;
}

template<int Distance, bool DescendSecond = false>
inline I32 exchange(I32 value, [[maybe_unused]] I32 high) {
    I32 other = as_signed(partner<Distance>(std::bit_cast<U32>(value)));
    I32 mask = greater(value, other);
#if defined(__ARMEB__) || defined(__MIPSEB__)
    I32 swap = pair_swap_mask<Distance, DescendSecond>(mask);
#else
    I32 swap = mask ^ high;
#endif
    return value ^ ((value ^ other) & swap);
}

inline I32 bitonic(I32 value) {
    return exchange<1>(exchange<2>(value, I32{0, 0, -1, -1}), I32{0, -1, 0, -1});
}

template<size_t Vectors>
inline void bitonic_merge(I32* block) {
    if constexpr (Vectors == 1) {
        block[0] = bitonic(block[0]);
    } else {
        constexpr size_t half = Vectors / 2;
        for (size_t i = 0; i < half; ++i) split(block[i], block[i+half]);
        bitonic_merge<half>(block);
        bitonic_merge<half>(block+half);
    }
}

template<size_t Vectors>
inline void merge(I32* block) {
    for (size_t i = 0; i < Vectors/2; ++i)
        std::swap(block[Vectors+i], block[2*Vectors-1-i]);
    for (size_t i = 0; i < Vectors; ++i)
        block[Vectors+i] = as_signed(reverse(std::bit_cast<U32>(block[Vectors+i])));
    bitonic_merge<2*Vectors>(block);
}

inline bool sort32(Record* x) {
    // Reject clearly wide inputs before loading and reducing the full block.
    uint32_t lo = std::min(x[0].key, x[1].key);
    uint32_t hi = std::max(x[0].key, x[1].key);
    if (hi-lo > span) return false;

    static_assert(detail::min_run == 32);
    constexpr size_t vectors = detail::min_run / lanes;
    U32 values[vectors];
    U32 minimums = keys(x);
    values[0] = minimums;
    for (size_t i = 1; i < vectors; ++i) {
        values[i] = keys(x+i*lanes);
        minimums = minimum(minimums, values[i]);
    }
    minimums = minimum(minimums, partner<2>(minimums));
    minimums = minimum(minimums, partner<1>(minimums));
    // Normalize by the exact minimum. Any excess delta bit rules out
    // carrying both the full key difference and its five-bit stable slot.
    U32 all_bits{};
    for (auto& value : values) {
        value -= minimums;
        all_bits |= value;
    }
    if (any(all_bits >> 27)) return false;

    I32 sorted[vectors];
    for (size_t i = 0; i < vectors; ++i) {
        uint32_t base = static_cast<uint32_t>(i*lanes);
        U32 slots{base, base+1, base+2, base+3};
        // Bias the token to use the target's signed vector comparison.
        U32 tokens = ((values[i] << 5) | slots) ^ (1u << 31);
        sorted[i] = bitonic(exchange<1, true>(as_signed(tokens), I32{0, -1, -1, 0}));
    }
    merge<1>(sorted);
    merge<1>(sorted+2);
    merge<1>(sorted+4);
    merge<1>(sorted+6);
    merge<2>(sorted);
    merge<2>(sorted+4);
    merge<4>(sorted);

    Record output[detail::min_run];
    for (size_t i = 0; i < vectors; ++i) {
        U32 slots = std::bit_cast<U32>(sorted[i]) & 31u;
        for (size_t j = 0; j < lanes; ++j) output[i*lanes+j] = x[slots[j]];
    }
    __builtin_memcpy(x, output, sizeof(output));
    return true;
}

} // namespace compact

inline size_t make_run(Record* x, size_t n) {
    size_t i = natural(x, n);
    size_t end = std::min(n, detail::min_run);
    if (i >= end) return i;
    if (end == detail::min_run && i < detail::min_run/2 && compact::sort32(x))
        return end;
    for (; i < end; ++i) {
        Record value = x[i];
        size_t j = i;
        while (j && value.key < x[j-1].key) {
            x[j] = x[j-1];
            --j;
        }
        x[j] = value;
    }
    return end;
}

} // namespace powersort::vec128
