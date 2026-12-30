# Four-way SIMD Powersort

Stable C++20 sorting for records with a 32-bit unsigned key and a 32-bit payload. The payload can hold a row index. Equal keys keep their input order.

## Quick start

Include `fourway.hpp` and keep the other headers and `baseline/` alongside it. Build every translation unit that includes these headers for the same CPU target.

```cpp
#include "fourway.hpp"

int main() {
    powersort::Record rows[] = {{10, 2}, {20, 1}, {30, 2}};
    powersort::sort4(rows, 3);  // arguments are a writable array and its length
    return rows[0].payload == 20 && rows[1].payload == 10 && rows[2].payload == 30 ? 0 : 1;
}
```

The record initializer takes **payload first, then key**. The array holds the result. The sorter allocates scratch on demand, with a limit of half the input in records, rounded down.

## Build and test

```sh
make example
make check
```

For the AVX2 path studied in the paper, run `make check CXXFLAGS="-O3 -march=x86-64-v3"` on an x86-64-v3 machine. On compatible x86-64 machines, `make runtime` tests the optional runtime dispatcher and builds `runtime/build/libpowersort_runtime.a`. Its public interface is `runtime/sort4.hpp`. Other header builds select a backend at compile time. Only run executables on CPUs that support the target instructions.

## Benchmarks

[Compare against regular binary Powersort](benchmarks/README.md) or run `python3 benchmarks/run.py --matrix` on a supported host. The recorded overall throughput ratios for scalar, SSE2, SSE4.2, AVX, AVX2 and AVX-512F builds are 0.858×, 1.554×, 1.664×, 1.801×, 2.169× and 2.636× on one x86-64 CPU. Every build uses its own binary baseline. The benchmark includes raw CPU times and checks every output against a stable reference.

## What the implementation does

Powersort identifies existing runs and groups up to four neighboring runs at a time. Depending on their shape, a group can use a direct merge or a sequence of pair merges. The AVX2 pair merge can process sixteen outputs at once. A shorter endpoint test lets it find blocks worth copying even when those windows mix the two runs. Both ways of starting a copy share a search loop. The test steers the work, while exact key comparisons enforce stability.

The four-way sorter and its binary sparse-input path share the run scheduler in `run_schedule.hpp`. The scheduler chooses which runs to merge. The backends supply run building, scratch management and merge kernels. The implementation builds on research snapshot `e23b88dd2e40820166551c98bfac84f521b1b70d` and can be used as a self-contained set of headers.

## Background

- [Nearly-Optimal Mergesorts](https://doi.org/10.4230/LIPIcs.ESA.2018.63) by Munro and Wild.
- [Multiway Powersort](https://doi.org/10.1137/1.9781611977561.ch16) by Cawley Gelling, Nebel, Smith and Wild.
- [Galloping in Fast-Growth Natural Merge Sorts](https://doi.org/10.4230/LIPIcs.ICALP.2022.68) by Ghasemi, Jugé and Khalighinejad.

## License

[MIT](LICENSE). Copyright © 2026 Eyal Reuveni.
