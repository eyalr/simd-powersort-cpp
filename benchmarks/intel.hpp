#pragma once

#include "../record.hpp"

#include <memory>
#include <x86simdsort-static-incl.h>

namespace competitors {

inline constexpr const char* intel_backend() noexcept {
#if defined(__AVX512DQ__) && defined(__AVX512VL__)
    return "avx512f+dq+vl";
#else
    return "avx2";
#endif
}

inline void intel_columns(std::uint32_t* keys, std::uint32_t* payloads, std::size_t n) {
    x86simdsortStatic::keyvalue_qsort(keys, payloads, n);
}

inline void intel(powersort::Record* rows, std::size_t n) {
    if (n < 2) return;
    auto columns = std::make_unique_for_overwrite<std::uint32_t[]>(2 * n);
    auto* keys = columns.get();
    auto* payloads = keys + n;
    for (std::size_t i = 0; i < n; ++i) {
        keys[i] = rows[i].key;
        payloads[i] = rows[i].payload;
    }
    intel_columns(keys, payloads, n);
    for (std::size_t i = 0; i < n; ++i) {
        rows[i] = {payloads[i], keys[i]};
    }
}

} // namespace competitors
