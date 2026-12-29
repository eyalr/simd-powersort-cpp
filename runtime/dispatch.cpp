#include "sort4.hpp"

#if !defined(__x86_64__) || !(defined(__GNUC__) || defined(__clang__))
#error "The runtime dispatcher requires GCC or Clang targeting x86-64."
#endif

namespace powersort_runtime_vec128 { void run(powersort::Record*,std::size_t); }
namespace powersort_runtime_avx2 { void run(powersort::Record*,std::size_t); }
namespace powersort_runtime_avx512 { void run(powersort::Record*,std::size_t); }

namespace powersort::runtime {
namespace {
struct Capabilities { bool avx2, avx512; };

const Capabilities& capabilities() noexcept {
    static const Capabilities available = [] {
        __builtin_cpu_init();
        // Both ISA flags enable SSE3 through SSE4.2. GCC also enables POPCNT,
        // and Clang enables FMA and F16C with -mavx512f.
        bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")
                 && __builtin_cpu_supports("sse3") && __builtin_cpu_supports("ssse3")
                 && __builtin_cpu_supports("sse4.1") && __builtin_cpu_supports("sse4.2");
        bool avx512 = avx2 && __builtin_cpu_supports("avx512f")
                          && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
        return Capabilities{avx2,avx512};
    }();
    return available;
}

using Sort = void (*)(Record*,std::size_t);

Sort implementation(Backend backend) noexcept {
    switch (backend) {
    case Backend::vec128: return powersort_runtime_vec128::run;
    case Backend::avx2: return powersort_runtime_avx2::run;
    case Backend::avx512: return powersort_runtime_avx512::run;
    }
    return nullptr;
}
} // namespace

Backend selected_backend() noexcept {
    const auto& available = capabilities();
    if (available.avx512) return Backend::avx512;
    if (available.avx2) return Backend::avx2;
    return Backend::vec128;
}

bool supported(Backend backend) noexcept {
    switch (backend) {
    case Backend::vec128: return true;
    case Backend::avx2: return capabilities().avx2;
    case Backend::avx512: return capabilities().avx512;
    }
    return false;
}

void sort4(Record* x, std::size_t n) {
    static const Sort run = implementation(selected_backend());
    run(x,n);
}

bool sort4(Record* x, std::size_t n, Backend backend) {
    if (!supported(backend)) return false;
    implementation(backend)(x,n);
    return true;
}
} // namespace powersort::runtime
