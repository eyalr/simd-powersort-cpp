#pragma once
#include <cstddef>
#include <cstdint>

namespace powersort {
// The entire payload is opaque. Only key participates in comparisons.
struct Record {
    std::uint32_t payload, key;
    bool operator==(const Record&) const = default;
};
static_assert(sizeof(Record) == 8 && offsetof(Record, key) == 4);
} // namespace powersort

namespace powersort_record_detail {
using powersort::Record;
}
