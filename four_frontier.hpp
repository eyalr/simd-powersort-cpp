#pragma once
#include "four_scratch.hpp"

#if defined(__AVX512F__)
namespace powersort::fourway_detail {

inline void write_frontier(Record* out, detail::V w, detail::V x, detail::V y,
                           detail::V z, detail::V rank, size_t count) {
    auto records = detail::fetch(w,x,y,z,detail::bitonic(rank));
    constexpr size_t lanes = detail::lanes_per_register;
    if (count >= lanes) detail::store(out,records);
    else _mm512_mask_storeu_epi64(out,(1u<<count)-1,records);
}

// Every input has a complete SIMD window. The minimum of their last
// tagged records is a frontier all further records must follow.
inline size_t merge_frontier_window(Record* out, const Record*& a, const Record*& b,
                                    const Record*& c, const Record*& d) {
    constexpr size_t lanes = detail::lanes_per_register;
    auto w = detail::load(a), x = detail::load(b), y = detail::load(c), z = detail::load(d);
    auto ta = detail::tokens(w,0), tb = detail::tokens(x,lanes);
    auto tc = detail::tokens(y,2*lanes), td = detail::tokens(z,3*lanes);

    const auto last = [](const Record* child, size_t source) {
        return (static_cast<std::uint64_t>(child[lanes-1].key)<<32) | (source*lanes+lanes-1);
    };
    auto limit = std::min(std::min(last(a,0),last(b,1)),std::min(last(c,2),last(d,3)));
    auto upper = _mm512_set1_epi64(limit);
    const auto count = [&](detail::V rank) {
        return std::popcount(_mm512_cmple_epu64_mask(rank,upper));
    };
    auto ca = count(ta), cb = count(tb), cc = count(tc), cd = count(td);
    a += ca;
    b += cb;
    c += cc;
    d += cd;
    size_t total = ca+cb+cc+cd;

    detail::merge_vectors(ta,tb);
    detail::merge_vectors(tc,td);
    td = detail::flip(td);
    tc = detail::flip(tc);
    detail::split(ta,td);
    detail::split(tb,tc);
    detail::split(ta,tb);
    write_frontier(out,w,x,y,z,ta,lanes);
    if (total > lanes) write_frontier(out+lanes,w,x,y,z,tb,total-lanes);
    if (total > 2*lanes) {
        detail::split(td,tc);
        write_frontier(out+2*lanes,w,x,y,z,td,total-2*lanes);
        if (total > 3*lanes) write_frontier(out+3*lanes,w,x,y,z,tc,total-3*lanes);
    }
    return total;
}

// The same stable tournament handles both long streaks and the final
// incomplete windows. Only an early handoff can return to the network.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline Record* gallop_frontier(Record* out, const Record** cursor,
                               const Record* const* end, bool adaptive) {
    constexpr auto empty = std::numeric_limits<std::uint64_t>::max();
    const auto head = [&](unsigned i) {
        return cursor[i] == end[i] ? empty :
            (static_cast<std::uint64_t>(cursor[i]->key)<<32) | i;
    };
    std::uint64_t h[] = {head(0),head(1),head(2),head(3)};
    // Several short prefixes in a row indicate renewed interleaving.
    unsigned short_streaks = 0;
    while (true) {
        auto ab = std::min(h[0],h[1]), cd = std::min(h[2],h[3]);
        auto winner = std::min(ab,cd);
        unsigned i = winner & 3;
        auto second = ab < cd ? std::min(std::max(h[0],h[1]),cd)
                              : std::min(std::max(h[2],h[3]),ab);
        if (second == empty) {
            std::memcpy(out,cursor[i],(end[i]-cursor[i])*sizeof(Record));
            return out+(end[i]-cursor[i]);
        }
        auto first = cursor[i];
        size_t length = end[i]-first;
        auto before = [&](size_t j) {
            return ((static_cast<std::uint64_t>(first[j].key)<<32) | i) < second;
        };
        size_t take = detail::gallop(length,1,before);
        std::memcpy(out,first,take*sizeof(Record));
        out += take;
        cursor[i] += take;
        h[i] = head(i);
        short_streaks = take < detail::lanes_per_register ? short_streaks+1 : 0;
        if (adaptive && short_streaks == 4) return out;
    }
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline size_t merge_frontier_to(Record* out, const Record* const* begin,
                                const Record* const* end, size_t count,
                                const Record** resume = nullptr) {
    constexpr size_t lanes = detail::lanes_per_register;
    constexpr size_t batch = 32;
    const Record* cursor[] = {begin[0],begin[1],begin[2],begin[3]};
    const Record* first = out;
    const Record* decision_start = out;
    const Record* finish = out+count;
    while (out != finish) {
        // Keep the cursors separate so pointer updates stay scalar.
        auto p = cursor[0], q = cursor[1], r = cursor[2], s = cursor[3];
        size_t steps;
        for (;;) {
            // A step advances each child by at most one vector. The
            // shortest child bounds a safe batch without inner end tests.
            size_t shortest = std::min({end[0]-p,end[1]-q,end[2]-r,end[3]-s});
            steps = std::min(batch,shortest/lanes);
            if (!steps) break;
            Record* start = out;
            for (size_t j = 0; j < steps; ++j)
                out += merge_frontier_window(out,p,q,r,s);

            // Each mixed step emits at least one extra record. Test the
            // actual batch size, even when a short, inactive child limits
            // every batch. At least half the steps must be single-source.
            size_t emitted = out-start;
            if (emitted > steps*(lanes+2)) continue;
            if (emitted <= steps*lanes + steps/2) break;

            // Only an initial sequence of qualifying batches can switch.
            // A majority source in either prefix rules out staging.
            if (resume && start == decision_start && steps == batch && finish-out >= 512) {
                auto most = std::max({p-begin[0],q-begin[1],r-begin[2],s-begin[3]});
                size_t prefix = out-first;
                if (size_t(most) > prefix/2) continue;
                // When all four sources progress at comparable rates, a
                // direct merge can be competitive. Confirm with one more
                // ordinary batch if the initial lengths guarantee its safety.
                auto least = std::min({p-begin[0],q-begin[1],r-begin[2],s-begin[3]});
                if (start == first && shortest >= 2*batch*lanes && most <= 2*least) {
                    decision_start = out;
                    continue;
                }
                // Confirm only a sustained low yield. Across two batches
                // allow at most one extra record per window on average.
                if (start != first && prefix > 2*batch*(lanes+1)) continue;
                resume[0] = p; resume[1] = q; resume[2] = r; resume[3] = s;
                return prefix;
            }
        }
        cursor[0] = p; cursor[1] = q; cursor[2] = r; cursor[3] = s;
        out = gallop_frontier(out,cursor,end,steps != 0);
    }
    return count;
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline void merge_four_frontier(Record* x, size_t a, size_t ab, size_t abc, size_t n,
                                detail::Workspace& workspace) {
    const Record* begin[] = {x,x+a,x+ab,x+abc};
    const Record* end[] = {x+a,x+ab,x+abc,x+n};
    Record* temp = reserve_output_scratch(workspace,n);
    merge_frontier_to(temp,begin,end,n);
    std::memcpy(x,temp,n*sizeof(Record));
}

}  // namespace powersort::fourway_detail
#endif
