#pragma once
#include "baseline/powersort.hpp"

namespace powersort::fourway_detail {

// A large merge that saves only part of a run can reuse available scratch.
// If it needs to grow, preserve the saving instead of rounding up.
inline Record* reserve_exact(detail::Workspace& workspace, size_t need) {
    if (need > workspace.capacity) {
        workspace.buf.reset();
        workspace.buf.reset(new Record[need]);
        workspace.capacity = need;
    }
    return workspace.buf.get();
}

// Direct merges already know their full output size. Use narrower growth
// steps for large nodes while allowing nearby requests to reuse scratch.
inline Record* reserve_output_scratch(detail::Workspace& workspace, size_t need) {
    if (need < 131072) return workspace.reserve(need);
    if (need <= workspace.capacity) return workspace.buf.get();
    size_t step = std::bit_floor(need)/8;
    size_t remainder = need % step;
    if (remainder) need += std::min(step-remainder,workspace.limit-need);
    return reserve_exact(workspace,need);
}

} // namespace powersort::fourway_detail
