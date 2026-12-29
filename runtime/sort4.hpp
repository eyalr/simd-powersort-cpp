#pragma once
#include "../record.hpp"

namespace powersort::runtime {
enum class Backend { vec128, avx2, avx512 };

Backend selected_backend() noexcept;
bool supported(Backend backend) noexcept;

void sort4(Record* x, std::size_t n);
// An unavailable backend returns false before accessing the input.
bool sort4(Record* x, std::size_t n, Backend backend);
} // namespace powersort::runtime
