#pragma once
#include "leaves.hpp"
#include "four_streams.hpp"
#include "four_frontier.hpp"
#include "four_scratch.hpp"
#include "four_compact.hpp"

namespace powersort {
struct FourWayStats {
    size_t binary_nodes = 0;
    size_t ternary_nodes = 0;
    size_t quaternary_nodes = 0;
    size_t fused_nodes = 0;
    size_t direct_nodes = 0;
    size_t binary_dispatch = 0;
    size_t cyclic_nodes = 0;
    size_t frontier_nodes = 0;
};

namespace fourway_detail {
#if POWERSORT_VEC128
inline constexpr bool record_interleaving = vec128::record_interleaving;
#else
inline constexpr bool record_interleaving = true;
#endif

#if defined(__AVX512F__)
template<bool Back>
inline __mmask8 tail_mask(size_t count) {
    if constexpr (Back) return 255u << (8-count);
    return (1u << count) - 1;
}

template<bool Back>
inline detail::V tail_load(Record* p, size_t count, __mmask8 valid) {
    if (count==8) return detail::load(detail::chunk<Back>(p,8));
    // Backward windows put their valid records in the high lanes. Expand
    // from the actual start of the tail, which can be less than eight away.
    if constexpr (Back) return _mm512_maskz_expandloadu_epi64(valid,p-count);
    return _mm512_maskz_loadu_epi64(valid,p);
}

// Return how many left records are consumed. In a full window supplied
// completely by one stream, the caller gallops and performs the transfer.
template<bool Back>
inline size_t merge_tail_window(Record* out, Record* left, size_t a,
                                Record* right, size_t b, size_t count) {
    constexpr auto k = detail::width;
    size_t left_count = std::min(a,k), right_count = std::min(b,k);
    auto ml = tail_mask<Back>(left_count), mr = tail_mask<Back>(right_count);
    auto l = tail_load<Back>(left,left_count,ml), r = tail_load<Back>(right,right_count,mr);
    auto sentinel = _mm512_set1_epi64(Back ? 0 : -1);
    // Valid slot tags fall strictly between the sentinels even at extreme
    // keys. Permutex2var uses just the tags' low four bits.
    auto x = _mm512_mask_blend_epi64(ml,sentinel,detail::tokens(l,16));
    auto y = detail::flip(_mm512_mask_blend_epi64(mr,sentinel,detail::tokens(r,24)));
    size_t taken_left = left_count;
    if (count==k) {
        unsigned mask = _mm512_cmplt_epu64_mask(x,y);
        taken_left = std::popcount(Back ? mask ^ 255u : mask);
        if (taken_left==0 || taken_left==k) return taken_left;
    }
    auto tokens = detail::bitonic(Back ? _mm512_max_epu64(x,y) : _mm512_min_epu64(x,y));
    auto records = _mm512_permutex2var_epi64(l,tokens,r);
    if (count==k) detail::store(detail::chunk<Back>(out,k),records);
    else if constexpr (Back) _mm512_mask_compressstoreu_epi64(out-count,tail_mask<true>(count),records);
    else _mm512_mask_storeu_epi64(out,tail_mask<false>(count),records);
    return taken_left;
}
#elif defined(__AVX2__)
template<bool Back>
inline size_t merge_window(Record* out, const Record* left, const Record* right) {
    using detail::V;
    V l0 = detail::load(left), l1 = detail::load(left+4);
    V r0 = detail::load(right), r1 = detail::load(right+4);
    auto tokens = [](V records, int base) {
        V slots = _mm256_setr_epi64x(2*base,2*base+2,2*base+4,2*base+6);
        return _mm256_xor_si256(_mm256_blend_epi32(slots,records,0xaa),
                                _mm256_set1_epi64x(INT64_MIN));
    };
    V x0 = tokens(l0,0), x1 = tokens(l1,4);
    V y0 = detail::flip(tokens(r1,12)), y1 = detail::flip(tokens(r0,8));
    V m0 = _mm256_cmpgt_epi64(y0,x0), m1 = _mm256_cmpgt_epi64(y1,x1);
    unsigned mask = _mm256_movemask_pd(_mm256_castsi256_pd(m0))
                  | (_mm256_movemask_pd(_mm256_castsi256_pd(m1))<<4);
    if (mask != 0 && mask != 255) {
        V q0 = Back ? detail::choose(x0,y0,m0) : detail::choose(y0,x0,m0);
        V q1 = Back ? detail::choose(x1,y1,m1) : detail::choose(y1,x1,m1);
        detail::split(q0,q1);

        // At most one run contributes more than four of the eight records.
        // Build one extra register for those records from either input.
        V extra = Back ? detail::choose(l0,r0,detail::flip(m1)) : detail::choose(r1,l1,m1);
        auto route = [&](V ordered) {
            // A slot encodes twice its record index so its low bits can
            // route the payload and key together as neighboring words.
            V same = _mm256_shuffle_epi32(ordered,0xa0);
            V slots = _mm256_add_epi32(same,_mm256_set1_epi64x(1ll<<32));
            V primary = detail::choose(_mm256_permutevar8x32_epi32(Back ? l1 : l0,slots),
                                       _mm256_permutevar8x32_epi32(Back ? r1 : r0,slots),
                                       _mm256_slli_epi64(ordered,59));
            V extras = _mm256_permutevar8x32_epi32(extra,slots);
            V high_half = _mm256_slli_epi64(ordered,60);
            return Back ? detail::choose(extras,primary,high_half)
                        : detail::choose(primary,extras,high_half);
        };
        detail::store(out,route(detail::bitonic(q0)));
        detail::store(out+4,route(detail::bitonic(q1)));
    }
    return std::popcount(Back ? mask ^ 255u : mask);
}

template<bool Back>
inline size_t merge_tail_window(Record* out, Record* left, Record* right) {
    constexpr size_t k = detail::lanes_per_register;
    auto l = detail::load(detail::chunk<Back>(left,k));
    auto r = detail::load(detail::chunk<Back>(right,k));
    auto x = detail::tokens(l,0), y = detail::flip(detail::tokens(r,k));
    auto left_first = _mm256_cmpgt_epi64(y,x);
    unsigned mask = _mm256_movemask_pd(_mm256_castsi256_pd(left_first));
    if (mask != 0 && mask != 15) {
        auto idx = detail::bitonic(Back ? detail::choose(x,y,left_first)
                                       : detail::choose(y,x,left_first));
        // Route each 64-bit record as two 32-bit lanes. Index bit two
        // chooses the right register, outside the lane permute's range.
        auto slots = _mm256_shuffle_epi32(idx,0xa0);
        auto lanes = _mm256_add_epi32(_mm256_slli_epi32(slots,1),_mm256_set1_epi64x(1ll<<32));
        auto a = _mm256_permutevar8x32_epi32(l,lanes);
        auto b = _mm256_permutevar8x32_epi32(r,lanes);
        detail::store(detail::chunk<Back>(out,k),detail::choose(a,b,_mm256_slli_epi64(idx,61)));
    }
    return std::popcount(Back ? mask ^ 15u : mask);
}
#endif

#if (defined(__AVX2__) && !defined(__AVX512F__)) || \
    (POWERSORT_VEC128 && !POWERSORT_SCALABLE && (defined(__ARM_NEON) || defined(__ARM_NEON__)))
#define POWERSORT_BLOCK_GALLOP 1
// Locate the final partial vector of a winning streak. One full vector
// has already won. At the end of a run the last probe can overlap that
// prefix, so it never needs a masked load.
template<bool Back, bool Left>
inline size_t winning_prefix(const Record* src, size_t length, uint32_t key) {
#if POWERSORT_VEC128
    constexpr size_t width = vec128::lanes;
#else
    constexpr size_t width = detail::width;
#endif
    // Equal keys belong to the left stream in forward order. Walking
    // backward selects the complementary suffix, including right ties.
    auto wins = [&](size_t j) {
        uint32_t v = detail::at<Back>(src,(j+1)*width-1).key;
        bool before = Left ? v <= key : v < key;
        return Back ? !before : before;
    };
#if defined(__AVX2__) && !defined(__AVX512F__)
    // Nearby endpoints are 64 bytes apart. Scan in order so their
    // addresses do not depend on the comparison results. A win at the far
    // endpoint proves the entire prefix and lets us resume galloping.
    constexpr size_t far_block = 24;
    const size_t full = length/width;
    size_t blocks = 1;
    constexpr size_t nearby = 4;
    while (blocks < std::min(full,nearby) && wins(blocks)) ++blocks;
    if (blocks == nearby) {
        if (full >= far_block && wins(far_block-1)) {
            blocks = detail::gallop(full,far_block,wins);
        } else {
            while (blocks < full && wins(blocks)) ++blocks;
        }
    }
#else
    size_t blocks = detail::gallop(length/width,1,wins);
#endif
    if (blocks == length/width && length%width == 0) return length;
    size_t pos = std::min(blocks*width,length-width);
    const Record* p = Back ? src-pos-width : src+pos;
#if POWERSORT_VEC128
    size_t count = vec128::threshold_prefix(p,key,Left);
#else
    // The order of the eight high words is immaterial to a population count.
    auto raw = _mm256_shuffle_ps(_mm256_castsi256_ps(detail::load(p)),
                                 _mm256_castsi256_ps(detail::load(p+4)),0xdd);
    auto v = _mm256_castps_si256(raw);
    auto limit = _mm256_set1_epi32(key);
    // max(v,key)==key means v<=key. Complement max(v,key)==v for v<key.
    auto equal = _mm256_cmpeq_epi32(_mm256_max_epu32(v,limit),Left ? limit : v);
    unsigned mask = _mm256_movemask_ps(_mm256_castsi256_ps(equal));
    size_t count = Left ? std::popcount(mask) : std::popcount(mask ^ 255u);
#endif
    return pos+(Back ? width-count : count);
}
#endif

#if defined(__AVX512F__)
// The left record at i belongs to the low half iff its key is at most
// the right key at 15-i. Compare all 16 pairs before moving either cursor.
template<bool Back>
inline unsigned wide_window(Record* out, const Record* left, const Record* right) {
    auto a = detail::load(left), b = detail::load(left+8);
    auto c = detail::load(right), d = detail::load(right+8);
    // Bits 0..2 select the lane, bit 3 selects the child and bit 4 the
    // register. Bit 5 puts all right tags after all left tags on ties.
    auto x = detail::tokens(a,0), y = detail::tokens(b,16);
    auto u = detail::flip(detail::tokens(d,56)), v = detail::flip(detail::tokens(c,40));

    // Pack the high words in opposite orders. One mask covers both vectors.
    auto lidx = _mm512_setr_epi32(1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31);
    auto ridx = _mm512_setr_epi32(31,29,27,25,23,21,19,17,15,13,11,9,7,5,3,1);
    auto lkeys = _mm512_permutex2var_epi32(a,lidx,b);
    auto rkeys = _mm512_permutex2var_epi32(c,ridx,d);
    unsigned mask = _mm512_cmple_epu32_mask(lkeys,rkeys);
    unsigned count = std::popcount(mask);
    // The caller gallops on pure windows. The low or high half of a
    // mixed window is bitonic and needs one cross-register split.
    if (count && count != 16) {
        auto lo = Back ? _mm512_max_epu64(x,u) : _mm512_min_epu64(x,u);
        auto hi = Back ? _mm512_max_epu64(y,v) : _mm512_min_epu64(y,v);
        detail::split(lo,hi);
        lo = detail::bitonic(lo);
        hi = detail::bitonic(hi);
        // The first eight winners must come from the two first registers.
        // Symmetrically the last eight must come from the last registers.
        auto mixed = Back ? lo : hi;
        auto first = _mm512_permutex2var_epi64(a,mixed,c);
        auto last = _mm512_permutex2var_epi64(b,mixed,d);
        auto upper = _mm512_test_epi64_mask(mixed,_mm512_set1_epi64(16));
        auto records = _mm512_mask_blend_epi64(upper,first,last);
        detail::store(out,Back ? records : _mm512_permutex2var_epi64(a,lo,c));
        detail::store(out+8,Back ? _mm512_permutex2var_epi64(b,hi,d) : records);
    }
    return Back ? 16-count : count;
}
#endif

// The input pointers always refer to the original left and right streams.
// For Back, the input and output pointers start one past their last records.
// Use overlap-safe transfers so each direction shares one merge kernel.
template<bool Back>
inline void merge_to(Record* out, Record* left, size_t a, Record* right, size_t b) {
    auto left_first = [](uint32_t l, uint32_t r) {
        return Back ? l > r : l <= r;
    };
    auto from_left = [&](size_t i) {
        return left_first(detail::at<Back>(left,i).key, detail::at<Back>(right,0).key);
    };
    auto from_right = [&](size_t i) {
        return !left_first(detail::at<Back>(left,0).key, detail::at<Back>(right,i).key);
    };
#if POWERSORT_VEC128
    constexpr size_t k = vec128::lanes;
    constexpr size_t lanes = k;
    using vec128::interleave;
#else
    constexpr size_t k = detail::width;
#if defined(__AVX512F__) || defined(__AVX2__)
    constexpr size_t lanes = detail::lanes_per_register;
    using detail::interleave;
#endif
#endif
#if defined(__AVX512F__) || defined(__AVX2__) || POWERSORT_VEC128
    if (record_interleaving && a >= 64 && b >= 64) {
        // The shuffle expects the right lane first in memory order. Peel
        // the opposite head when the next keys already match that pattern.
        if constexpr (Back) {
            if (left[-1].key <= right[-1].key && right[-2].key < left[-1].key &&
                left[-2].key <= right[-2].key) {
                *--out = *--right;
                --b;
            }
        } else if (left[0].key <= right[0].key && right[0].key < left[1].key &&
                   left[1].key <= right[1].key) {
            *out++ = *left++;
            --a;
        }
        while ((Back ? a > lanes && b >= lanes : a >= lanes && b > lanes) &&
               interleave<Back>(out,Back ? right : left,Back ? left : right)) {
            detail::advance<Back>(left,lanes);
            detail::advance<Back>(right,lanes);
            detail::advance<Back>(out,2*lanes);
            a -= lanes;
            b -= lanes;
        }
#if POWERSORT_VEC128
        size_t paired = vec128::interleave_pairs<Back>(out,left,right,std::min(a,b));
        detail::advance<Back>(left,paired);
        detail::advance<Back>(right,paired);
        detail::advance<Back>(out,2*paired);
        a -= paired;
        b -= paired;
#endif
    }
#if POWERSORT_SCALABLE
    const size_t wide = scalable::lanes();
    while (wide >= k && a >= wide && b >= wide) {
        size_t taken_left = scalable::window<Back>(
            detail::chunk<Back>(out,wide), detail::chunk<Back>(left,wide),
            detail::chunk<Back>(right,wide), wide);
        if (taken_left == wide) {
            detail::transfer<Back,false>(out,left,a,detail::gallop(a,wide,from_left));
        } else if (taken_left == 0) {
            detail::transfer<Back,false>(out,right,b,detail::gallop(b,wide,from_right));
        } else {
            detail::advance<Back>(left,taken_left);
            detail::advance<Back>(right,wide-taken_left);
            detail::advance<Back>(out,wide);
            a -= taken_left;
            b -= wide-taken_left;
        }
    }
#endif
#if defined(__AVX512F__)
    // Amortize the wider network on long pairs, then use ordinary tails.
    if (std::min(a,b) >= 128) {
        while (a >= 16 && b >= 16) {
            size_t taken_left = wide_window<Back>(detail::chunk<Back>(out,16),
                detail::chunk<Back>(left,16),detail::chunk<Back>(right,16));
            if (taken_left == 16) {
                detail::transfer<Back,false>(out,left,a,detail::gallop(a,16,from_left));
            } else if (taken_left == 0) {
                detail::transfer<Back,false>(out,right,b,detail::gallop(b,16,from_right));
            } else {
                detail::advance<Back>(left,taken_left);
                detail::advance<Back>(right,16-taken_left);
                detail::advance<Back>(out,16);
                a -= taken_left;
                b -= 16-taken_left;
            }
        }
    }
#endif
#if defined(POWERSORT_BLOCK_GALLOP)
    // Keep both cursors in the merge loop across successive streaks.
    auto copy_streaks = [&](bool take_left)
#if defined(__GNUC__) || defined(__clang__)
        __attribute__((always_inline))
#endif
    {
        // Only enter after a complete window has won. After its maximal
        // prefix, the other stream must win next. Check its kth record
        // before bypassing the network for another full window.
        do {
            if (take_left) {
                auto key = detail::at<Back>(right,0).key;
                detail::transfer<Back,false>(out,left,a,
                    winning_prefix<Back,true>(left,a,key));
            } else {
                auto key = detail::at<Back>(left,0).key;
                detail::transfer<Back,false>(out,right,b,
                    winning_prefix<Back,false>(right,b,key));
            }
            take_left = !take_left;
        } while (take_left ? b && a >= k && from_left(k-1)
                           : a && b >= k && from_right(k-1));
    };
#endif
#if defined(POWERSORT_COMPACT_PAIR)
    // Each run is sorted. Its endpoints certify a common offset for all
    // remaining keys, even after a backward step or a gallop.
    if (std::min(a,b) >= 128) {
        constexpr size_t width = 2*k;
        constexpr unsigned tag_bits = std::bit_width(unsigned(2*width-1));
        auto x = detail::chunk<Back>(left,a), y = detail::chunk<Back>(right,b);
        uint32_t lo = std::min(x[0].key,y[0].key);
        uint32_t hi = std::max(x[a-1].key,y[b-1].key);
        if (hi-lo < (1u << (32-tag_bits))) {
#if defined(__AVX2__) && !defined(__AVX512F__)
            // At entry probe the head winner. After a mixed batch use the
            // last window and the extra record to decide whether to probe.
            // If one side supplied ten or more, test the other side only.
            constexpr size_t trigger = 10;
            size_t recent_left = from_left(0) ? 0 : width;
            while (a >= width && b >= width) {
                bool test_left = recent_left <= width+1-trigger;
                if (!((test_left || recent_left >= trigger) &&
                      (test_left ? from_left(trigger-1) : from_right(trigger-1)))) {
                    // No step takes more than width from either input. A pure
                    // window can gallop farther, so end the batch immediately.
                    size_t steps = std::min(std::min(a,b)/width,size_t(16));
                    do {
                        recent_left = compact_window<Back>(detail::chunk<Back>(out,width),
                            detail::chunk<Back>(left,width),detail::chunk<Back>(right,width),lo);
                        if (!recent_left || recent_left == width) break;
                        detail::advance<Back>(left,recent_left);
                        detail::advance<Back>(right,width-recent_left);
                        detail::advance<Back>(out,width);
                        a -= recent_left;
                        b -= width-recent_left;
                    } while (--steps);
                    if (!steps) {
                        // All windows mixed. Each input has at least one record
                        // left. Advance by one to sample a new phase next time.
                        // The full stride of 257 is coprime to lengths 10..16.
                        bool l = from_left(0);
                        *detail::chunk<Back>(out,1) = detail::at<Back>(l ? left : right,0);
                        detail::advance<Back>(left,l);
                        detail::advance<Back>(right,!l);
                        detail::advance<Back>(out,1);
                        a -= l;
                        b -= !l;
                        recent_left += l;
                        continue;
                    }
                    test_left = recent_left != 0;
                }
                // A probe and a pure window reach the same gallop loop.
                // A failed continuation rules out another probe here.
                copy_streaks(test_left);
                recent_left = k;
            }
#else
            while (a >= width && b >= width) {
                size_t take = compact_window<Back>(detail::chunk<Back>(out,width),
                    detail::chunk<Back>(left,width),detail::chunk<Back>(right,width),lo);
                if (!take || take == width) {
                    copy_streaks(take != 0);
                } else {
                    detail::advance<Back>(left,take);
                    detail::advance<Back>(right,width-take);
                    detail::advance<Back>(out,width);
                    a -= take;
                    b -= width-take;
                }
            }
#endif
        }
    }
#endif
    while (a >= k && b >= k) {
#if POWERSORT_VEC128
        size_t taken_left = vec128::window<Back>(
            detail::chunk<Back>(out,k), detail::chunk<Back>(left,k),
            detail::chunk<Back>(right,k));
#elif defined(__AVX512F__)
        size_t taken_left = detail::window<Back>(
            detail::chunk<Back>(out,k), detail::chunk<Back>(left,k),
            detail::chunk<Back>(right,k));
        if constexpr (Back) taken_left = k-taken_left;
#else
        size_t taken_left = merge_window<Back>(
            detail::chunk<Back>(out,k), detail::chunk<Back>(left,k),
            detail::chunk<Back>(right,k));
#endif
#if defined(POWERSORT_BLOCK_GALLOP)
        if (taken_left == 0 || taken_left == k) {
            copy_streaks(taken_left != 0);
#else
        if (taken_left == k) {
            detail::transfer<Back,false>(out,left,a,detail::gallop(a,k,from_left));
        } else if (taken_left == 0) {
            detail::transfer<Back,false>(out,right,b,detail::gallop(b,k,from_right));
#endif
        } else {
            detail::advance<Back>(left,taken_left);
            detail::advance<Back>(right,k-taken_left);
            detail::advance<Back>(out,k);
            a -= taken_left;
            b -= k-taken_left;
        }
    }
#endif
#if defined(__AVX512F__)
    while (a && b) {
        size_t count = std::min(k,a+b);
        size_t taken_left = merge_tail_window<Back>(out,left,a,right,b,count);
        if (count<k) return;
        if (taken_left==k) {
            detail::transfer<Back,false>(out,left,a,detail::gallop(a,k,from_left));
        } else if (taken_left==0) {
            detail::transfer<Back,false>(out,right,b,detail::gallop(b,k,from_right));
        } else {
            detail::advance<Back>(left,taken_left);
            detail::advance<Back>(right,k-taken_left);
            detail::advance<Back>(out,k);
            a -= taken_left;
            b -= k-taken_left;
        }
    }
#else
#if defined(__AVX2__)
    while (a >= lanes && b >= lanes) {
        size_t taken_left = merge_tail_window<Back>(out,left,right);
        if (taken_left==lanes) {
            detail::transfer<Back,false>(out,left,a,detail::gallop(a,lanes,from_left));
        } else if (taken_left==0) {
            detail::transfer<Back,false>(out,right,b,detail::gallop(b,lanes,from_right));
        } else {
            detail::advance<Back>(left,taken_left);
            detail::advance<Back>(right,lanes-taken_left);
            detail::advance<Back>(out,lanes);
            a -= taken_left;
            b -= lanes-taken_left;
        }
    }
#endif
    while (a && b) {
        if (a >= k && from_left(k-1)) {
            detail::transfer<Back,false>(
                out,left,a,detail::gallop(a,k,from_left));
        } else if (b >= k && from_right(k-1)) {
            detail::transfer<Back,false>(
                out,right,b,detail::gallop(b,k,from_right));
        } else if (from_left(0)) {
            *detail::chunk<Back>(out,1) = detail::at<Back>(left,0);
            detail::advance<Back>(left,1);
            detail::advance<Back>(out,1);
            --a;
        } else {
            *detail::chunk<Back>(out,1) = detail::at<Back>(right,0);
            detail::advance<Back>(right,1);
            detail::advance<Back>(out,1);
            --b;
        }
    }
#endif
    if (a && out != left) detail::transfer<Back,false>(out,left,a,a);
    if (b && out != right) detail::transfer<Back,false>(out,right,b,b);
}
#undef POWERSORT_BLOCK_GALLOP
#undef POWERSORT_COMPACT_PAIR

// Only split large merges whose ordinary buffer would dominate the sort's
// scratch usage. A cut at the original split needs to save just the records
// that cross it from the left.
inline bool split_large_merge(size_t buffered, size_t threshold) {
    return buffered >= 4096 && buffered > threshold;
}

// The two runs exchange the same number of records at the cut. Find
// the smallest k that puts the last retained left record before the first
// retained right record. Minimality gives a strict opposite boundary:
// the last left-output record from B precedes the first right-output record
// from A. Equal keys therefore retain their original run order.
inline size_t crossing_count(const Record* left, size_t a, const Record* right, size_t b) {
    size_t lo = 0, hi = std::min(a,b);
    while (lo < hi) {
        size_t k = lo+(hi-lo)/2;
        if (left[a-1-k].key <= right[k].key) hi = k;
        else lo = k+1;
    }
    return lo;
}

template<Merge Mode>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline void merge_split(Record* middle, size_t a, size_t b, size_t k,
                        detail::Workspace& workspace) {
    Record* buf = reserve_exact(workspace,k);
    std::memcpy(buf,middle-k,k*sizeof(Record));

    // B's prefix is disjoint from the left output, and its suffix starts
    // k records beyond the right output. Both merges can write in place.
#if POWERSORT_VEC128 || defined(__AVX2__) || defined(__AVX512F__)
    if constexpr (Mode == Merge::simd) {
        merge_to<true>(middle,middle-k,a-k,middle+k,k);
        merge_to<false>(middle,buf,k,middle+k,b-k);
        return;
    }
#endif
    detail::combine<true,Mode>(middle,middle+k,k,middle-k,a-k);
    detail::combine<false,Mode>(middle,buf,k,middle+k,b-k);
}

inline void swap_disjoint(Record* left, Record* right, size_t n) {
    size_t i = 0;
#if defined(__AVX512F__) || defined(__AVX2__)
    constexpr size_t width = detail::lanes_per_register;
    auto load = detail::load;
    auto store = detail::store;
#elif POWERSORT_VEC128
    constexpr size_t width = 2;
    auto load = vec128::load_pair;
    auto store = vec128::store_pair;
#endif
#if defined(__AVX512F__) || defined(__AVX2__) || POWERSORT_VEC128
    for (; n-i >= width; i += width) {
        auto l = load(left+i), r = load(right+i);
        store(left+i,r);
        store(right+i,l);
    }
#endif
    for (; i < n; ++i) std::swap(left[i],right[i]);
}

// Exchange adjacent runs in contiguous blocks until one remainder fits
// into the existing workspace. Finish with two copies and one memmove.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline void rotate_bounded(Record* start, size_t a, size_t b, detail::Workspace& workspace) {
    if (!a || !b) return;
    if (a == b) {
        swap_disjoint(start,start+a,a);
        return;
    }
    size_t available = std::max(workspace.capacity,size_t{4096});
    while (std::min(a,b) > available) {
        if (a <= b) {
            swap_disjoint(start,start+a,a);
            start += a;
            b -= a;
            if (!b) return;
        } else {
            swap_disjoint(start+a-b,start+a,b);
            a -= b;
        }
    }
    Record* mid = start+a;
    Record* buf = workspace.reserve(std::min(a,b));
    if (a <= b) {
        std::memcpy(buf,start,a*sizeof(Record));
        std::memmove(start,mid,b*sizeof(Record));
        std::memcpy(start+b,buf,a*sizeof(Record));
    } else {
        std::memcpy(buf,mid,b*sizeof(Record));
        std::memmove(start+b,start,a*sizeof(Record));
        std::memcpy(start,buf,b*sizeof(Record));
    }
}

// With a heavily imbalanced merge, one side can contribute a long
// prefix for almost every record from the small buffer. Reuse the last
// prefix length as a hint and return to the normal kernel on short streaks.
template<bool Back>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline void merge_imbalanced(Record*& out, Record*& small, size_t& a,
                             Record*& large, size_t& b) {
    Record* dst = out;
    Record* from_small = small;
    Record* from_large = large;
    size_t smaller = a, larger = b;
    size_t hint = detail::width;
    size_t short_streaks = 0;
    while (smaller && larger && short_streaks < detail::width) {
        uint32_t key = detail::at<Back>(from_small,0).key;
        auto before_small = [=](size_t i) {
            return !detail::first<Back>(key,detail::at<Back>(from_large,i).key);
        };
        if (hint >= detail::width && smaller >= 2 && hint <= (larger-1)/2) {
            uint32_t next_key = detail::at<Back>(from_small,1).key;
            auto before_next = [=](size_t i) {
                return !detail::first<Back>(next_key,detail::at<Back>(from_large,i).key);
            };
            if (before_small(hint-1) && !before_small(hint) &&
                before_next(2*hint-1) && !before_next(2*hint)) {
                detail::transfer<Back,false>(dst,from_large,larger,hint);
                *detail::chunk<Back>(dst,1) = detail::at<Back>(from_small,0);
                detail::advance<Back>(dst,1);
                detail::transfer<Back,false>(dst,from_large,larger,hint);
                *detail::chunk<Back>(dst,1) = detail::at<Back>(from_small,1);
                detail::advance<Back>(dst,1);
                detail::advance<Back>(from_small,2);
                smaller -= 2;
                continue;
            }
        }
        size_t prefix = std::min(hint,larger);
        if (!before_small(prefix-1)) prefix = 0;
        size_t count = detail::gallop(larger,prefix,before_small);
        if (count) detail::transfer<Back,false>(dst,from_large,larger,count);
        *detail::chunk<Back>(dst,1) = detail::at<Back>(from_small,0);
        detail::advance<Back>(dst,1);
        detail::advance<Back>(from_small,1);
        --smaller;
        short_streaks += count < detail::width;
        hint = std::max(size_t{1},count);
    }
    out = dst;
    small = from_small;
    large = from_large;
    a = smaller;
    b = larger;
}

#if POWERSORT_VEC128 || (defined(__AVX2__) && !defined(__AVX512F__))
inline constexpr bool use_merge_to = true;
#else
inline constexpr bool use_merge_to = false;
#endif

template<Merge Mode = Merge::simd>
inline void merge_binary(Record* x, size_t m, size_t n, detail::Workspace& workspace);

template<Merge Mode>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline void merge_bounded(Record* start, size_t a, size_t b, size_t crossing, size_t bound,
                          detail::Workspace& workspace) {
    Record* middle = start+a;
    // Prefer the original boundary when exchanging equal blocks leaves
    // two merges that already fit. Otherwise halve the output interval.
    size_t rank = a, left = a-crossing;
    if (std::max(a-crossing,b-crossing) > bound) {
        rank = (a+b)/2;
        // The last right record before the cut must precede the next left
        // record strictly, because the left run wins ties.
        size_t lo = rank > b ? rank-b : 0, hi = std::min(rank,a);
        while (lo < hi) {
            size_t i = lo+(hi-lo)/2, j = rank-i;
            if (middle[j-1].key < start[i].key) hi = i;
            else lo = i+1;
        }
        left = lo;
    }
    size_t right = rank-left;
    rotate_bounded(start+left,a-left,right,workspace);
    if (left && right) merge_binary<Mode>(start,left,rank,workspace);
    if (left < a && right < b) merge_binary<Mode>(start+rank,a-left,a+b-rank,workspace);
}

template<Merge Mode>
inline void merge_binary(Record* x, size_t m, size_t n, detail::Workspace& workspace) {
    if (x[m-1].key <= x[m].key) return;
    size_t skip = detail::gallop(m,0,[&](size_t i) { return x[i].key <= x[m].key; });
    size_t tail = detail::gallop(n-m,0,[&](size_t i) { return x[n-1-i].key >= x[m-1].key; });
    size_t a = m-skip, b = n-m-tail, buffered = std::min(a,b);
    Record* start = x+skip;
    Record* middle = x+m;
    size_t bound = std::max({size_t{4096},workspace.limit/16,workspace.capacity});
    if (buffered > bound) {
        size_t crossing = crossing_count(start,a,middle,b);
        // Rotating pays off when the cut would copy almost the entire
        // smaller run. Continue to stream merges with lighter overlap.
        if (crossing <= bound || crossing <= buffered-buffered/5)
            return merge_split<Mode>(middle,a,b,crossing,workspace);
        return merge_bounded<Mode>(start,a,b,crossing,bound,workspace);
    }
    Record* buf = workspace.reserve(buffered);
    if (a <= b) {
        std::memcpy(buf,start,a*sizeof(Record));
        if constexpr (Mode == Merge::simd) {
            if (a >= detail::min_run && b/16 >= a)
                merge_imbalanced<false>(start,buf,a,middle,b);
        }
        if constexpr (use_merge_to && Mode == Merge::simd)
            merge_to<false>(start,buf,a,middle,b);
        else
            detail::combine<false,Mode>(start,buf,a,middle,b);
    } else {
        std::memcpy(buf,middle,b*sizeof(Record));
        Record* end = middle+b;
        Record* buffered_end = buf+b;
        if constexpr (Mode == Merge::simd) {
            if (b >= detail::min_run && a/16 >= b)
                merge_imbalanced<true>(end,buffered_end,b,middle,a);
        }
        if constexpr (use_merge_to && Mode == Merge::simd)
            merge_to<true>(end,middle,a,buffered_end,b);
        else
            detail::combine<true,Mode>(end,buffered_end,b,middle,a);
    }
}

#if defined(__AVX512F__) || defined(__AVX2__) || POWERSORT_VEC128
inline bool long_plateaus(const Record* x, size_t n) {
    if (n < 128) return false;
    size_t q = n/4;
    unsigned hits = (x[q].key == x[q+15].key) +
                    (x[2*q].key == x[2*q+15].key) +
                    (x[3*q].key == x[3*q+15].key);
    return hits >= 2;
}

inline size_t threshold_prefix(const Record* x, uint32_t key, bool include_equal) {
#if defined(__AVX512F__)
    auto raw = detail::load(x);
    auto limit = _mm512_set1_epi64(static_cast<std::uint64_t>(key)<<32);
    unsigned fail = include_equal ? _mm512_cmpgt_epu32_mask(raw,limit)
                                  : _mm512_cmpge_epu32_mask(raw,limit);
    return std::min(8,std::countr_zero(fail & 0xaaaa)/2);
#elif defined(__AVX2__)
    auto raw = detail::load(x);
    auto high = _mm256_set1_epi64x(-4294967296ll);
    auto bias = _mm256_set1_epi64x(INT64_MIN);
    auto keys = _mm256_xor_si256(_mm256_and_si256(raw,high),bias);
    auto limit = _mm256_set1_epi64x(static_cast<std::uint64_t>(key ^ 0x80000000u)<<32);
    auto exceed = include_equal ? _mm256_cmpgt_epi64(keys,limit) : _mm256_cmpgt_epi64(limit,keys);
    unsigned mask = _mm256_movemask_pd(_mm256_castsi256_pd(exceed));
    return std::min(4,std::countr_zero(include_equal ? mask : mask ^ 15));
#else
    return vec128::threshold_prefix(x,key,include_equal);
#endif
}

// Each tournament round takes a maximal prefix, ending at the next
// competing head. A packed head orders equal keys by original child index.
inline void merge_four_direct(Record* x, size_t a, size_t ab, size_t abc, size_t n,
                              detail::Workspace& workspace) {
    constexpr auto inactive = std::numeric_limits<std::uint64_t>::max();
    const Record* cursor[4] = {x,x+a,x+ab,x+abc};
    const Record* end[4] = {x+a,x+ab,x+abc,x+n};
    auto head = [&](unsigned i) {
        return cursor[i] == end[i] ? inactive :
               (static_cast<std::uint64_t>(cursor[i]->key)<<32) | i;
    };
    std::uint64_t heads[4] = {head(0),head(1),head(2),head(3)};
    Record* temp = reserve_output_scratch(workspace,n);
    Record* out = temp;
#if POWERSORT_SCALABLE
    const size_t lanes = scalable::lanes();
#elif POWERSORT_VEC128
    constexpr size_t lanes = vec128::lanes;
#else
    constexpr size_t lanes = detail::lanes_per_register;
#endif
    while (true) {
        auto left = std::min(heads[0],heads[1]);
        auto right = std::min(heads[2],heads[3]);
        auto winner = std::min(left,right);
        auto runner_up = left < right ? std::min(std::max(heads[0],heads[1]),right)
                                      : std::min(std::max(heads[2],heads[3]),left);
        unsigned i = winner & 3u;
        size_t length = end[i]-cursor[i];
        if (runner_up == inactive) {
            std::memcpy(out,cursor[i],length*sizeof(Record));
            break;
        }
        uint32_t key = runner_up>>32;
        bool include_equal = i < (runner_up & 3u);
        auto in_prefix = [&](size_t j) {
            uint32_t v = cursor[i][j].key;
            return include_equal ? v <= key : v < key;
        };
#if POWERSORT_SCALABLE
        size_t width = std::min(lanes,length);
        size_t count = scalable::threshold_prefix(cursor[i],key,include_equal,width);
        if (count == lanes) count = detail::gallop(length,count,in_prefix);
#else
        size_t count = length >= lanes ? threshold_prefix(cursor[i],key,include_equal) : 1;
        if (count == lanes || length < lanes)
            count = detail::gallop(length,count,in_prefix);
#endif
        std::memcpy(out,cursor[i],count*sizeof(Record));
        out += count;
        cursor[i] += count;
        heads[i] = head(i);
    }
    std::memcpy(x,temp,n*sizeof(Record));
}

inline bool mixed_pair(const Record* left, size_t a, const Record* right, size_t b) {
    uint32_t lo_left = left[0].key, lo_right = right[0].key;
    uint32_t hi_left = left[a-1].key, hi_right = right[b-1].key;
    if (hi_left <= lo_right || hi_right < lo_left) return false;
    if (lo_left < lo_right && left[a/4].key <= lo_right) return false;
    if (hi_left < hi_right && right[b-1-b/4].key >= hi_left) return false;
    return true;
}

inline bool merge_three(Record* x, size_t a, size_t ab, size_t n,
                        detail::Workspace& workspace) {
    size_t b = ab-a, c = n-ab;
    size_t pair = b+std::min(a,c);
    // A ternary node stages only one pair beneath the largest binary merge.
    // Allow it half the global scratch bound so medium pairs can stay fused.
    if (pair > workspace.limit || split_large_merge(pair,workspace.limit/2)) return false;
    if (a <= c) {
        if (!mixed_pair(x,a,x+a,b)) return false;
        uint32_t lo_left = std::min(x[0].key,x[a].key);
        uint32_t hi_left = std::max(x[a-1].key,x[ab-1].key);
        uint32_t lo_right = x[ab].key, hi_right = x[n-1].key;
        if (hi_left <= lo_right || hi_right < lo_left) return false;
        if (lo_left < lo_right && x[a/4].key <= lo_right && x[a+b/4].key <= lo_right)
            return false;
        if (hi_left < hi_right && x[n-1-c/4].key >= hi_left) return false;

        Record* buf = workspace.reserve(ab);
        merge_to<false>(buf,x,a,x+a,b);
#if POWERSORT_VEC128 || (defined(__AVX2__) && !defined(__AVX512F__))
        merge_to<false>(x,buf,ab,x+ab,c);
#else
        detail::combine<false,Merge::simd>(x,buf,ab,x+ab,c);
#endif
    } else {
        size_t bc = n-a;
        if (!mixed_pair(x+a,b,x+ab,c)) return false;
        uint32_t lo_left = x[0].key, hi_left = x[a-1].key;
        uint32_t lo_right = std::min(x[a].key,x[ab].key);
        uint32_t hi_right = std::max(x[ab-1].key,x[n-1].key);
        if (hi_left <= lo_right || hi_right < lo_left) return false;
        if (lo_left < lo_right && x[a/4].key <= lo_right) return false;
        if (hi_left < hi_right && x[ab-1-b/4].key >= hi_left && x[n-1-c/4].key >= hi_left)
            return false;

        Record* buf = workspace.reserve(bc);
        merge_to<true>(buf+bc,x+ab,b,x+n,c);
#if POWERSORT_VEC128 || (defined(__AVX2__) && !defined(__AVX512F__))
        merge_to<true>(x+n,x+a,a,buf+bc,bc);
#else
        detail::combine<true,Merge::simd>(x+n,buf+bc,bc,x+a,a);
#endif
    }
    return true;
}

// Store the low part of A+B in scratch, then stream its high part into
// the vacated prefix. C+D can follow it because its initial gap covers D.
inline bool merge_quarters(Record* x, size_t a, size_t ab, size_t abc, size_t n,
                           detail::Workspace& workspace) {
    size_t b = ab-a, d = n-abc;
    size_t low = std::max({b,d,(ab+1)/2});
    // Allow one eighth above a quarter for slightly uneven runs. A larger
    // buffer from a previous node can be reused without any growth.
    size_t budget = workspace.limit/2 + workspace.limit/16;
    if (low >= ab || low > std::max(workspace.capacity,budget)) return false;
    size_t high = ab-low;
    size_t gap = std::max(d,high);

    // Find the stable co-rank of the cut within A+B.
    size_t lo = low-b, hi = std::min(a,low);
    while (lo < hi) {
        size_t i = lo+(hi-lo)/2;
        if (x[a+low-i-1].key < x[i].key) hi = i;
        else lo = i+1;
    }
    size_t i = lo, j = low-i;
    Record* tmp = reserve_exact(workspace,low);
    merge_to<false>(tmp,x,i,x+a,j);
    merge_to<false>(x,x+i,a-i,x+a+j,b-j);
    Record* cd = x+ab-gap;
    merge_to<false>(cd,x+ab,abc-ab,x+abc,d);

    // Keep ties with the first high key in the upper merge so A+B wins.
    // The free suffix covers all of the high part, so backward merging
    // cannot overwrite unread records. A short shift may be necessary
    // before streaming the low part into the remaining prefix.
    size_t cut = detail::gallop(n-ab,0,[&](size_t r) { return cd[r].key < x[0].key; });
    merge_to<true>(x+n,x+high,high,cd+(n-ab),n-ab-cut);
    if (gap > high) std::memmove(x+low,cd,cut*sizeof(Record));
    merge_to<false>(x,tmp,low,x+low,cut);
    return true;
}

#if defined(__AVX512F__)
// Charge one read/write pair per scanned record and two per scheduled
// merge level. A new leaf may be read before the previous sibling is
// collapsed. Include that sibling and the current lookahead in the bound.
struct FrontierTraffic {
    size_t scanned = 0;  // From the first leaf through the lookahead.
    size_t span = 0;     // Previous pending run through the current node.

    bool recent(size_t half_input) const {
        constexpr size_t budget = (4u << 20)/(2*sizeof(Record));
        if (!scanned || scanned > budget || span > budget) return false;
        // Adjacent midpoints are at least min_run/2 apart. The workspace
        // limit is floor(n/2), so 2*half_input + 1 bounds the full length.
        size_t depth = (std::bit_width(2*half_input/(detail::min_run/2))+1)/2;
        return scanned + 2*depth*span <= budget;
    }
};

// The prefix is final. Both pairs must consume the remaining input before
// writing any suffix back to x. This uses only the existing output buffer.
[[gnu::noinline]] inline void merge_scheduled_frontier(
        Record* x, size_t a, size_t ab, size_t abc, size_t n,
        detail::Workspace& workspace, FrontierTraffic traffic) {
    constexpr size_t footprint = 128u << 10;
    if (n > footprint/(2*sizeof(Record)) || !traffic.recent(workspace.limit))
        return merge_four_frontier(x,a,ab,abc,n,workspace);

    const Record* cursor[] = {x,x+a,x+ab,x+abc};
    const Record* end[] = {x+a,x+ab,x+abc,x+n};
    Record* tmp = reserve_output_scratch(workspace,n);
    size_t prefix = merge_frontier_to(tmp,cursor,end,n,cursor);
    if (prefix != n) {
        Record* p = x+(cursor[0]-x);
        Record* q = x+(cursor[1]-x);
        Record* r = x+(cursor[2]-x);
        Record* s = x+(cursor[3]-x);
        size_t left = (end[0]-p)+(end[1]-q);
        Record* pairs = tmp+prefix;
        merge_to<false>(pairs,p,end[0]-p,q,end[1]-q);
        merge_to<false>(pairs+left,r,end[2]-r,s,end[3]-s);
        merge_to<false>(x+prefix,pairs,left,pairs+left,n-prefix-left);
    }
    std::memcpy(x,tmp,prefix*sizeof(Record));
}
#endif

template<bool Count = false>
inline bool merge_four(Record* x, size_t a, size_t ab, size_t abc, size_t n,
#if defined(__AVX512F__)
                       detail::Workspace& workspace, FourWayStats* stats = nullptr,
                       FrontierTraffic traffic = {}) {
#else
                       detail::Workspace& workspace, FourWayStats* stats = nullptr) {
#endif
    size_t cd = n-ab, d = n-abc;
    if (record_interleaving && a >= 128 && ab-a == a && abc-ab == a && d == a &&
        merge_four_regular(x,a,workspace)) {
        if constexpr (Count) {
            ++stats->cyclic_nodes;
            ++stats->direct_nodes;
        }
        return true;
    }
    if (!mixed_pair(x,a,x+a,ab-a) || !mixed_pair(x+ab,abc-ab,x+abc,d)) return false;

    // Bound the merged pairs' quartiles using the separate child quartiles.
    // Retain the trimmed binary path when it will leave a long prefix or
    // suffix in place, including runs whose ranges only touch at one end.
    uint32_t lo_left = std::min(x[0].key,x[a].key);
    uint32_t hi_left = std::max(x[a-1].key,x[ab-1].key);
    uint32_t lo_right = std::min(x[ab].key,x[abc].key);
    uint32_t hi_right = std::max(x[abc-1].key,x[n-1].key);
    if (hi_left <= lo_right || hi_right < lo_left) return false;
    if (lo_left < lo_right && x[a/4].key <= lo_right && x[a+(ab-a)/4].key <= lo_right)
        return false;
    if (hi_left < hi_right && x[abc-1-(abc-ab)/4].key >= hi_left && x[n-1-d/4].key >= hi_left)
        return false;

    // A disjoint tournament can save a pass when each child has long
    // plateaus. Its output must still fit the global scratch bound.
    if (n >= 512 && n <= workspace.limit &&
        long_plateaus(x,a) && long_plateaus(x+a,ab-a) &&
        long_plateaus(x+ab,abc-ab) && long_plateaus(x+abc,d)) {
        merge_four_direct(x,a,ab,abc,n,workspace);
        if constexpr (Count) ++stats->direct_nodes;
        return true;
    }

#if defined(__AVX512F__)
    // A full SIMD frontier pays off when all four children contribute
    // throughout the node. Sample the shared key range and local repeats.
    auto distinct_center = [](const Record* run, size_t length) {
        size_t mid = length/2;
        return run[mid-1].key < run[mid].key && run[mid].key < run[mid+1].key;
    };
    auto balanced_overlap = [&] {
        size_t b = ab-a, c = abc-ab;
        if (std::min({a,b,c,d}) < (n+5)/6) return false;
        uint32_t lower = std::max({x[a/4].key,x[a+b/4].key,x[ab+c/4].key,x[abc+d/4].key});
        uint32_t upper = std::min({x[a-a/4-1].key,x[ab-b/4-1].key,
                                   x[abc-c/4-1].key,x[n-d/4-1].key});
        return lower < upper;
    };
    if (n >= 1024 && n <= workspace.limit && std::min({a,ab-a,abc-ab,d}) >= 32 &&
        distinct_center(x,a) && distinct_center(x+a,ab-a) &&
        distinct_center(x+ab,abc-ab) && distinct_center(x+abc,d) && balanced_overlap()) {
        merge_scheduled_frontier(x,a,ab,abc,n,workspace,traffic);
        if constexpr (Count) {
            ++stats->frontier_nodes;
            ++stats->direct_nodes;
        }
        return true;
    }
#endif

    // Moving the right pair forward into the vacated left pair shrinks the
    // gap to unread C by at most |D|. The backward move has the mirror bound.
    if (split_large_merge(std::min(ab,cd),workspace.limit/4))
        return merge_quarters(x,a,ab,abc,n,workspace);
    bool forward = ab <= cd;
    if ((forward && d > ab) || (!forward && a > cd)) return false;
    if (forward) {
        Record* temp = workspace.reserve(ab);
        merge_to<false>(temp,x,a,x+a,ab-a);
        merge_to<false>(x,x+ab,abc-ab,x+abc,d);
        merge_to<true>(x+n,temp+ab,ab,x+cd,cd);
    } else {
        Record* temp = workspace.reserve(cd);
        merge_to<true>(temp+cd,x+abc,abc-ab,x+n,d);
        merge_to<true>(x+n,x+a,a,x+ab,ab-a);
        merge_to<false>(x,x+n-ab,ab,temp,cd);
    }
    return true;
}
#else
inline bool merge_three(Record*, size_t, size_t, size_t, detail::Workspace&) {
    return false;
}

template<bool Count = false>
inline bool merge_four(Record*, size_t, size_t, size_t, size_t,
                       detail::Workspace&, FourWayStats* = nullptr) {
    return false;
}
#endif

#if defined(__AVX2__) || POWERSORT_VEC128
// Sparse disorder uses the binary schedule with the selected SIMD builder.
template<Merge Mode = Merge::simd>
inline void sort_sparse(Record* x, size_t n) {
    struct Pending { size_t start; int power; };
    Pending stack[std::numeric_limits<size_t>::digits+1];
    size_t height = 0;
    detail::Workspace temp(n);
    size_t l = 0, m = opt::make_run(x,n);
    auto pop = [&] {
        size_t previous = stack[--height].start;
        merge_binary<Mode>(x+previous,l-previous,m-previous,temp);
        l = previous;
    };
    while (m < n) {
        size_t r = m+opt::make_run(x+m,n-m);
        int p = detail::power(l,m,r,n);
        while (height && stack[height-1].power > p) pop();
        stack[height++] = {l,p};
        l = m;
        m = r;
    }
    while (height) pop();
}
#endif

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
// Keep the base-4 stack out of the sparse dispatcher's frame.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline void sort_quaternary(Record* x, size_t n, FourWayStats* stats) {
    struct Pending { size_t start; int power; };
    constexpr size_t bits = std::numeric_limits<size_t>::digits;
    // Three boundaries can share each base-4 level.
    Pending stack[3*((bits+1)/2)];
    size_t height = 0;
    detail::Workspace temp(n);
    size_t l = 0, m = opt::make_run(x,n);
#if defined(__AVX512F__)
    size_t scanned = m;
#endif
    auto pop = [&] {
        int p = stack[height-1].power;
        size_t c = l;
        size_t b = stack[--height].start;
        if (!height || stack[height-1].power != p) {
            merge_binary(x+b,c-b,m-b,temp);
            if constexpr (Count) ++stats->binary_nodes;
            l = b;
            return;
        }
        size_t a = stack[--height].start;
        if (!height || stack[height-1].power != p) {
            if (!merge_three(x+a,b-a,c-a,m-a,temp)) {
                if (b-a <= m-c) {
                    merge_binary(x+a,b-a,c-a,temp);
                    merge_binary(x+a,c-a,m-a,temp);
                } else {
                    merge_binary(x+b,c-b,m-b,temp);
                    merge_binary(x+a,b-a,m-a,temp);
                }
            }
            if constexpr (Count) ++stats->ternary_nodes;
            l = a;
            return;
        }
        size_t start = stack[--height].start;
        if constexpr (Count) ++stats->quaternary_nodes;
#if defined(__AVX512F__)
        size_t left = height ? stack[height-1].start : start;
        FrontierTraffic traffic{scanned-start,m-left};
        if (merge_four<Count>(x+start,a-start,b-start,c-start,m-start,temp,stats,traffic)) {
#else
        if (merge_four<Count>(x+start,a-start,b-start,c-start,m-start,temp,stats)) {
#endif
            if constexpr (Count) ++stats->fused_nodes;
        } else {
            merge_binary(x+start,a-start,b-start,temp);
            merge_binary(x+b,c-b,m-b,temp);
            merge_binary(x+start,b-start,m-start,temp);
        }
        l = start;
    };

    while (m < n) {
        size_t r = m+opt::make_run(x+m,n-m);
#if defined(__AVX512F__)
        scanned = r;
#endif
        // A base-4 midpoint digit covers two consecutive binary digits.
        int p = (detail::power(l,m,r,n)+1)/2;
        while (height && stack[height-1].power > p) pop();
        stack[height++] = {l,p};
        l = m;
        m = r;
    }
    while (height) pop();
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
