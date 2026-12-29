#include "sort4.hpp"

#ifndef POWERSORT_RUNTIME_VARIANT
#error "Compile this file with a private namespace for the selected SIMD variant."
#endif

// Record was declared above in its public namespace. The implementation
// headers put all ISA-dependent functions in this variant's own namespace.
#define powersort POWERSORT_RUNTIME_VARIANT
#include "../fourway.hpp"
#undef powersort

namespace POWERSORT_RUNTIME_VARIANT {
void run(::powersort::Record* x, std::size_t n) {
    sort4(x,n);
}
}
