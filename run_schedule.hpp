#pragma once

#include <cstddef>
#include <limits>

namespace powersort::detail {

// Each stack entry stores a run start and the power of its right boundary.
// A smaller power closes the nodes to its left. Equal powers in base four
// belong to the same node, so we collapse their runs together.
// The backend builds runs and merges the half-open ranges between offsets.
// Inline the scheduler so each backend keeps direct calls in its hot path.
template<unsigned Radix, auto BinaryPower, class Backend>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::always_inline]]
#endif
inline void schedule_runs(std::size_t n, Backend& backend) {
    static_assert(Radix == 2 || Radix == 4);
    struct Pending { std::size_t start; int power; };
    constexpr auto bits = std::numeric_limits<std::size_t>::digits;
    constexpr auto capacity = Radix == 2 ? bits+1 : 3*((bits+1)/2);
    Pending stack[capacity];
    std::size_t height = 0;
    std::size_t start = 0, end = backend.make_run(0,n);

    auto collapse = [&](std::size_t lookahead_end) {
        if constexpr (Radix == 4) {
            int level = stack[height-1].power;
            std::size_t last = start;
            std::size_t penultimate = stack[--height].start;
            if (!height || stack[height-1].power != level) {
                backend.merge_two(penultimate,last,end);
                start = penultimate;
                return;
            }
            std::size_t third_from_end = stack[--height].start;
            if (!height || stack[height-1].power != level) {
                backend.merge_three(third_from_end,penultimate,last,end);
                start = third_from_end;
                return;
            }
            std::size_t first = stack[--height].start;
            std::size_t previous = height ? stack[height-1].start : first;
            backend.merge_four(first,third_from_end,penultimate,last,end,previous,lookahead_end);
            start = first;
        } else {
            std::size_t previous = stack[--height].start;
            backend.merge_two(previous,start,end);
            start = previous;
        }
    };

    while (end < n) {
        std::size_t next = end+backend.make_run(end,n-end);
        int level = BinaryPower(start,end,next,n);
        if constexpr (Radix == 4) level = (level+1)/2; // Two binary digits per base-4 digit.
        while (height && stack[height-1].power > level) collapse(next);
        stack[height++] = {start,level};
        start = end;
        end = next;
    }
    while (height) collapse(n);
}
} // namespace powersort::detail
