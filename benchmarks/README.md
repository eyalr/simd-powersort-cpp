# Native comparisons with binary Powersort

For the C++ library, pdqsort, radix and Intel comparisons, see [other sorting algorithms](comparison/README.md). The [AVX-512 store experiment](store_control/README.md) checks one surprising result.

All numbers below compare the stable four-way sorter to the repository’s own **binary Powersort** on the same data and compiler target. Each cell is the median paired CPU time of the baseline divided by that of `sort4` for one input, combined by geometric mean over inputs. Values above 1× favor `sort4`. A speed ratio is relative to the baseline in the same build. To compare absolute times across builds, see the raw CSVs.

- **Regular** is `powersort::sort<false, powersort::Merge::branching>`, with scalar run detection, insertion extension, ordinary branching two-way merging and galloping. Every workload column uses Regular.
- **Conditional** uses `Merge::scalar` with a conditional value selection and cursor increments. This alternate baseline appears in one overall column.
- **Four** is `powersort::sort4`, including run formation, schedule selection, allocation, merging and any fallbacks. All three methods compile in the same translation unit. Normal compiler optimizations are enabled, including automatic vectorization.

## Recorded native results

These earlier timings use the sorter in [935e68b](https://github.com/eyalr/simd-powersort-cpp/commit/935e68b3e59fe2150ed324f075423de831500565), before the run scheduler was moved to a shared header. The [other algorithm comparisons](comparison/README.md) use the revised scheduler. Each experiment times its own baselines on the same inputs.

Linux x86-64 on one AMD EPYC 9V74 VM, GCC 14.2, C++20, `-O3 -DNDEBUG`, pinned to logical CPU 4. The rows are target builds on this host. They do not establish performance on older processors with those ISA limits. The precise flags and raw samples are in [results](results/).

| Build | Backend | All vs regular | All vs conditional | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scalar | scalar | 0.858× | 0.853× | 1.011× | 1.012× | 0.995× | 0.990× | 0.837× | 0.514× | 0.792× |
| sse2 | vec128 | 1.554× | 1.334× | 1.230× | 1.398× | 1.039× | 1.273× | 1.379× | 3.334× | 2.095× |
| sse4_2 | vec128 | 1.664× | 1.480× | 1.338× | 1.541× | 1.351× | 1.322× | 1.442× | 3.733× | 1.781× |
| avx | vec128 | 1.801× | 1.582× | 1.398× | 1.631× | 1.517× | 1.388× | 1.617× | 4.058× | 1.950× |
| avx2 | avx2 | 2.169× | 2.244× | 2.617× | 2.449× | 2.586× | 1.436× | 1.564× | 3.186× | 1.901× |
| avx512f | avx512 | 2.636× | 2.661× | 4.424× | 2.657× | 4.440× | 1.541× | 1.473× | 3.232× | 2.307× |

SSE2, SSE4.2 and AVX use the 128-bit backend. AVX2 uses the pair-merge policy from the paper. AVX-512F has its own kernels. Scalar disables the explicit four-way SIMD paths. It lost overall. This measures a full implementation change, including run detection on sorted inputs. It does not isolate the contribution of sampling, vector width or the merge policy.

## Reproduce

From the top-level directory, using Python 3.9+ and a C++20 compiler on a system with a POSIX thread CPU clock, run

```sh
python3 benchmarks/run.py --summarize --out benchmarks/results
python3 benchmarks/run.py --matrix --out build/local
```

On Linux, prefix the second command with `taskset -c NUM` for a CPU allowed on your system. The matrix selects supported targets on Linux x86-64 and tests a portable build and NEON on AArch64. It adds SVE when all reported Linux CPU feature lists include it. Set `CXX` to choose another compiler. Other examples for suitable hardware include

```sh
python3 benchmarks/run.py --out build/host --label host --flags=-march=native
python3 benchmarks/run.py --out build/arm --label neon --flags=-march=armv8-a+simd
python3 benchmarks/run.py --out build/arm --label sve --flags=-march=armv8-a+sve
python3 benchmarks/run.py --out build/riscv --label rvv --flags=-march=rv64gcv
```

Use explicit flags only on supporting CPUs. Run each comparison natively. This release contains no emulation timings. A requested named target must select the expected backend. Choose an empty output directory for new measurements.

## Workloads and checks

The seven families use random 32-bit keys, sixteen distinct key values, sixteen sorted batches, one random swap per thousand records, two runs with alternating twelve-record wins, sorted keys and descending keys. Each runs at 4,096, 65,536 and 262,144 records with three fixed seeds, for 63 inputs. Each record is a 32-bit key with a unique 32-bit payload. The same generators and seeds are used for every target.

Each input has one unmeasured warm-up per method, then twelve timed rounds. Each of the six possible orders occurs twice. The `order` field uses 0 for Regular, 1 for Conditional and 2 for Four. The timer uses `CLOCK_THREAD_CPUTIME_ID` and includes scratch allocation. Copying the input and comparing every output record with `std::stable_sort` are outside the timed interval. There are 2,268 timed sorts per target. Family summaries give equal weight to the nine size and seed combinations. Every family receives the same weight in the overall score.
