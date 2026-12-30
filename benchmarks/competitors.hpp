#pragma once

#include "../record.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include <pdqsort.h>

namespace competitors {
using powersort::Record;

namespace detail {
inline constexpr auto key_less = [](const Record& a, const Record& b) {
    return a.key < b.key;
};
} // namespace detail

inline void pdq(Record* data, std::size_t size) {
    if (size < 2) return;
    pdqsort_branchless(data, data + size, detail::key_less);
}

inline void pdq_default(Record* data, std::size_t size) {
    if (size < 2) return;
    pdqsort(data, data + size, detail::key_less);
}

inline void standard(Record* data, std::size_t size) {
    if (size < 2) return;
    std::sort(data, data + size, detail::key_less);
}

inline void stable(Record* data, std::size_t size) {
    if (size < 2) return;
    std::stable_sort(data, data + size, detail::key_less);
}

inline void radix(Record* data, std::size_t size) {
    if (size < 2 || std::is_sorted(data, data + size, detail::key_less)) return;

    // Digit counts are invariant under earlier passes, so count all four at once.
    std::array<std::array<std::size_t, 256>, 4> counts{};
    for (std::size_t i = 0; i < size; ++i) {
        const std::uint32_t key = data[i].key;
        ++counts[0][key & 0xffu];
        ++counts[1][(key >> 8) & 0xffu];
        ++counts[2][(key >> 16) & 0xffu];
        ++counts[3][key >> 24];
    }

    const std::uint32_t first_key = data[0].key;
    auto buffer = std::make_unique_for_overwrite<Record[]>(size);
    Record* source = data;
    Record* destination = buffer.get();
    for (unsigned byte = 0; byte < counts.size(); ++byte) {
        const unsigned shift = 8 * byte;
        auto& offsets = counts[byte];
        if (offsets[(first_key >> shift) & 0xffu] == size) continue;

        std::size_t next = 0;
        for (auto& offset : offsets) {
            const auto count = offset;
            offset = next;
            next += count;
        }
        // Forward scatter preserves the order of records in each bucket.
        for (std::size_t i = 0; i < size; ++i) {
            const Record row = source[i];
            destination[offsets[(row.key >> shift) & 0xffu]++] = row;
        }
        std::swap(source, destination);
    }
    if (source != data) std::copy_n(source, size, data);
}
} // namespace competitors
