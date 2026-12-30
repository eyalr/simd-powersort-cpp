# Powersort against C++ library sorts, pdqsort, radix sort and x86-simd-sort

These are paired, single-thread CPU times for sorting **eight-byte records** by a 32-bit unsigned key. Each has an opaque 32-bit payload. A ratio of **2×** means the other method took twice as much CPU time as four-way Powersort. A ratio of **0.5×** means it took half as much.

**Read the workload tables before choosing a sorter.** Each of the seven input families has the same weight, including already sorted and descending inputs. A sorter that recognizes runs can finish a sorted input with one scan. The aggregate describes this mix. The random32 column is a better starting point for uniformly random keys.

**The Intel AVX-512 result needs a caveat.** On this AMD host, one change to the partition stores made the Intel sorter 8.03× as fast in a [separate paired experiment](../store_control/README.md). That change reversed the ranking on random and 16-value keys. The results below use the unmodified library.

[Overall ratios and workload tables](#whole-sort-ratios) · [Reproduction](#how-to-reproduce) · [Binary Powersort](../README.md)

## What was measured

| CSV prefix | Method | Keeps equal keys in order? |
| --- | --- | --- |
| four | This repository’s four-way `powersort::sort4` | Yes |
| std_sort | `std::sort` from libstdc++ | No guarantee |
| stable_sort | `std::stable_sort` from libstdc++ | Yes |
| pdq | Stock `pdqsort` with the record comparator | No guarantee |
| pdq_branchless | Explicit `pdqsort_branchless` with the same comparator | No guarantee |
| radix | [LSD8](../competitors.hpp), a stable least-significant-digit radix sort | Yes |
| intel | [x86-simd-sort](../intel.hpp) with record conversion and scratch allocation | No guarantee |
| columns | Same Intel routine, starting and ending with separate key and payload arrays | No guarantee |

The radix sort checks for sorted keys, counts four byte histograms in one pass, skips constant digits and copies back after an odd number of passes. It allocates an eight-byte buffer per record on unsorted input. This is one implementation of radix sort. The other external methods use their upstream code unchanged. The LSD8 implementation uses four 256-entry histograms of native-sized counters. The earlier research comparison used its own radix routines.

For Intel we use the static `keyvalue_qsort<uint32_t, uint32_t>` entry point. The **records** column includes allocating a temporary buffer, separating fields, sorting both arrays together, rebuilding records and freeing the buffer. The **columns** diagnostic times the native sort alone with the two arrays already prepared. Its denominator remains the time to sort records with Powersort. It is useful when the application can supply and consume columns directly. Neither measurement uses payloads to break ties.

## Machine and instruction sets

All builds ran on one Linux x86-64 AMD EPYC 9V74 VM with GCC 14.2 and libstdc++, C++20, `-O3 -DNDEBUG`. The first seven rows start with `-march=x86-64`. The last uses a separate tuning target. Each build applies the same extra flags to all methods. These are instruction-set choices on a shared machine. They do not predict performance on older CPUs. No OpenMP or emulation was used.

| Build | Additional flags | Powersort backend | Intel backend |
| --- | --- | --- | --- |
| scalar | `-DPOWERSORT_FORCE_SCALAR` | scalar | unavailable |
| sse2 | none | 128-bit | unavailable |
| sse4_2 | `-msse4.2` | 128-bit | unavailable |
| avx | `-mavx` | 128-bit | unavailable |
| avx2 | `-mavx2` | AVX2 | AVX2 |
| avx512f | `-mavx512f` | AVX-512 | AVX2 |
| avx512dq_vl | `-mavx512f -mavx512dq -mavx512vl` | AVX-512 | AVX-512 |
| skylake_avx512 | `-march=skylake-avx512` | AVX-512 | AVX-512 |

The scalar setting disables hand-written SIMD in Powersort. Compiler vectorization remains enabled throughout. The seventh row adds DQ and VL to exercise the [AVX-512 path in the pinned static API](https://github.com/numpy/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/src/x86simdsort-static-incl.h#L205). AVX-512F alone selects Intel’s AVX2 algorithm, though the compiler can still emit AVX-512F instructions. A dash means that this API has no backend for that target.

## How to reproduce

From the repository root, use Python 3.9 or later. You can audit the recorded samples without a compiler or third-party dependencies.

```sh
python3 benchmarks/compare.py --summarize --out benchmarks/comparison
python3 benchmarks/test_compare.py
```

For new runs, place the two pinned projects under `build/deps`. The runner checks header digests before compilation. Both dependencies are optional for building and using Powersort. [pdqsort](https://github.com/orlp/pdqsort/tree/b1ef26a55cdb60d236a5cb199c4234c704f46726) and [x86-simd-sort v8.0](https://github.com/numpy/x86-simd-sort/tree/a96a61d788a4cfacb50d182052186a8c36da5269) retain their own licenses.

```sh
mkdir -p build/deps
git clone https://github.com/orlp/pdqsort.git build/deps/pdqsort
git -C build/deps/pdqsort checkout --detach b1ef26a55cdb60d236a5cb199c4234c704f46726
git clone https://github.com/numpy/x86-simd-sort.git build/deps/x86-simd-sort
git -C build/deps/x86-simd-sort checkout --detach a96a61d788a4cfacb50d182052186a8c36da5269
python3 benchmarks/compare.py --out build/comparison
```

The default runs the supported native matrix on Linux x86-64 or AArch64. To repeat the [Intel project’s suggested compiler target](https://github.com/numpy/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/src/README.md) as well, use `python3 benchmarks/compare.py --target skylake_avx512 --out build/comparison` on a CPU that supports the full target. Choose one build with `--target avx2`, change the compiler with `CXX`, or use a different dependency directory with `--deps`. To pin a run, prefix the Python command with `taskset -c NUM` using a logical CPU available to the process. Use a new directory for each repeat.

## Inputs, timing and checks

The [workloads](../workloads.hpp) are shared with the [binary Powersort comparison](../README.md). They use 4,096, 65,536 and 262,144 records and seeds 241, 457 and 883. The seven families are random unsigned keys, 16 possible keys, 16 sorted batches, sorted keys with one random swap per thousand rows, two runs that alternate wins in groups of 12, ascending keys and descending keys. They give 63 inputs. The Powersort headers in this comparison come from [743e1a1](https://github.com/eyalr/simd-powersort-cpp/commit/743e1a158a2595e6ec39ed65e1a3a0db11510246), including the shared run scheduler. An [earlier run](https://github.com/eyalr/simd-powersort-cpp/tree/8f864c0cc70303b336566d08077230c52d16f302/benchmarks/comparison) has the same inputs and execution order on the preceding sorter. The binary comparison uses a separate driver.

Each input has one warm-up per method and 24 timed rounds. Each method occupies every position equally often and follows each other method equally often within rounds. The [driver](../compare.cpp) randomizes the method labels and row order of each balanced block. The `order` field lists zero-based method indices in CSV column order, starting with 0 for Powersort.

The clock is `CLOCK_THREAD_CPUTIME_ID`. Input reset, reference generation and result verification are outside the timer. All methods receive freshly copied inputs. Allocation and required copy-back are inside the timer. For every warm-up and timed output, the verifier checks sorted keys, the original key for each payload and exactly one occurrence of every record. Stable methods must also match the reference order of all ties.

For each input, take the median of 24 ratios of competitor CPU nanoseconds to Powersort CPU nanoseconds in the same round. Take the geometric mean over the nine size and seed combinations per family, then over families. The paired raw times and metadata are in each build’s CSV and JSON files. The 84,672 timings include 6,048 column-only diagnostics. Each build ran on one pinned logical CPU. Up to four builds ran concurrently on different logical CPUs. Treat small differences cautiously on this shared VM.

## AVX2 results by input

Powersort had the lower median paired CPU time on all 63 inputs against both standard library sorts, on 62 against ordinary pdqsort and on 54 against branchless pdqsort. The one loss to ordinary pdqsort was at 262,144 records with 16 values and seed 883. Against stable radix sort and Intel’s record sorter, Powersort won on 45 inputs each. The two disordered families account for all 18 losses to each.

All 49 AVX2 comparisons by family (seven families and seven columns) gave the same winner in the earlier run. That includes the Intel column-only diagnostic. Individual case timings varied. The two runs used different scheduler revisions and experienced different load on the shared VM, so their difference cannot isolate the cost of the scheduler refactor.

## Whole-sort ratios

Each entry is the named comparator’s time divided by four-way Powersort’s time. Above 1× favors Powersort. Only the last column uses pre-separated arrays.

| Build | std::sort | std::stable_sort | pdqsort | pdqsort_branchless | LSD8 | Intel records | Intel columns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scalar | 3.972× | 3.412× | 1.543× | 1.291× | 1.020× | — | — |
| sse2 | 6.476× | 5.709× | 2.476× | 2.091× | 1.603× | — | — |
| sse4_2 | 6.914× | 6.054× | 2.644× | 2.229× | 1.730× | — | — |
| avx | 7.228× | 6.345× | 2.973× | 2.350× | 1.811× | — | — |
| avx2 | 9.858× | 8.338× | 4.041× | 3.251× | 2.506× | 4.082× | 3.524× |
| avx512f | 11.512× | 10.434× | 4.783× | 3.798× | 2.991× | 4.859× | 4.178× |
| avx512dq_vl | 11.509× | 10.256× | 4.753× | 3.713× | 2.878× | 30.142× | 29.304× |
| skylake_avx512 | 11.414× | 10.217× | 4.395× | 3.703× | 2.966× | 31.555× | 30.268× |

### scalar

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 0.925× | 0.848× | 2.030× | 4.723× | 30.811× | 10.056× | 6.700× |
| std::stable_sort | 0.987× | 1.111× | 1.387× | 5.350× | 5.904× | 9.849× | 11.385× |
| pdqsort | 0.797× | 0.451× | 1.747× | 1.738× | 13.382× | 1.008× | 1.414× |
| pdqsort_branchless | 0.430× | 0.177× | 1.563× | 1.849× | 15.351× | 1.011× | 1.755× |
| LSD8 | 0.169× | 0.115× | 0.572× | 5.124× | 4.511× | 0.490× | 9.184× |

### sse2

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 1.086× | 1.208× | 2.766× | 6.281× | 43.780× | 35.258× | 13.585× |
| std::stable_sort | 1.258× | 1.611× | 1.858× | 7.329× | 8.418× | 33.772× | 25.188× |
| pdqsort | 1.015× | 0.639× | 2.313× | 2.301× | 18.061× | 3.143× | 2.912× |
| pdqsort_branchless | 0.535× | 0.243× | 2.233× | 2.451× | 21.469× | 3.154× | 3.634× |
| LSD8 | 0.209× | 0.151× | 0.807× | 6.377× | 5.893× | 1.568× | 18.169× |

### sse4_2

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 1.214× | 1.317× | 3.251× | 6.236× | 44.160× | 36.303× | 14.529× |
| std::stable_sort | 1.363× | 1.737× | 2.136× | 7.476× | 8.246× | 34.472× | 27.725× |
| pdqsort | 1.115× | 0.679× | 2.667× | 2.350× | 17.836× | 3.461× | 3.082× |
| pdqsort_branchless | 0.568× | 0.255× | 2.503× | 2.559× | 21.549× | 3.481× | 3.928× |
| LSD8 | 0.234× | 0.171× | 0.900× | 6.383× | 6.208× | 1.663× | 19.464× |

### avx

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 1.215× | 1.390× | 3.360× | 6.511× | 46.243× | 39.124× | 15.418× |
| std::stable_sort | 1.489× | 1.912× | 2.216× | 7.439× | 8.278× | 36.555× | 29.162× |
| pdqsort | 1.200× | 0.740× | 2.830× | 2.577× | 18.767× | 4.592× | 3.677× |
| pdqsort_branchless | 0.606× | 0.292× | 2.641× | 2.431× | 22.124× | 3.813× | 4.133× |
| LSD8 | 0.225× | 0.185× | 0.942× | 6.477× | 6.429× | 1.899× | 20.546× |

### avx2

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 2.386× | 2.071× | 6.516× | 6.698× | 53.590× | 52.747× | 14.838× |
| std::stable_sort | 2.729× | 2.733× | 4.259× | 7.348× | 9.614× | 50.972× | 24.499× |
| pdqsort | 2.250× | 1.103× | 5.455× | 2.637× | 21.500× | 6.744× | 3.401× |
| pdqsort_branchless | 1.200× | 0.426× | 5.391× | 2.580× | 25.618× | 5.441× | 3.876× |
| LSD8 | 0.458× | 0.282× | 1.711× | 6.974× | 7.505× | 2.733× | 19.667× |
| Intel records | 0.499× | 0.209× | 2.219× | 6.944× | 10.477× | 56.373× | 19.837× |
| Intel columns | 0.463× | 0.146× | 1.969× | 6.090× | 9.513× | 48.214× | 18.113× |

### avx512f

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 4.031× | 2.206× | 9.565× | 6.625× | 48.412× | 53.781× | 18.256× |
| std::stable_sort | 4.635× | 2.965× | 6.773× | 8.439× | 9.779× | 58.093× | 30.173× |
| pdqsort | 3.700× | 1.167× | 8.428× | 2.740× | 19.782× | 6.467× | 4.489× |
| pdqsort_branchless | 1.894× | 0.450× | 7.863× | 2.667× | 23.796× | 5.213× | 5.137× |
| LSD8 | 0.745× | 0.317× | 2.772× | 7.273× | 7.062× | 2.503× | 25.459× |
| Intel records | 0.844× | 0.218× | 3.348× | 7.169× | 9.705× | 57.107× | 26.087× |
| Intel columns | 0.758× | 0.146× | 2.944× | 6.477× | 9.089× | 49.038× | 23.645× |

### avx512dq_vl

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 3.872× | 2.241× | 10.348× | 6.452× | 48.699× | 54.211× | 17.493× |
| std::stable_sort | 4.369× | 3.039× | 7.022× | 8.002× | 10.002× | 56.146× | 28.487× |
| pdqsort | 3.711× | 1.164× | 8.529× | 2.708× | 19.568× | 6.527× | 4.297× |
| pdqsort_branchless | 1.886× | 0.442× | 8.198× | 2.569× | 22.661× | 5.187× | 4.715× |
| LSD8 | 0.753× | 0.297× | 2.751× | 6.384× | 6.799× | 2.606× | 23.515× |
| Intel records | 4.645× | 2.563× | 21.824× | 37.854× | 53.700× | 307.907× | 138.997× |
| Intel columns | 4.494× | 2.342× | 20.834× | 37.064× | 54.086× | 305.828× | 138.077× |

### skylake_avx512

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 4.128× | 2.267× | 9.797× | 6.334× | 45.166× | 50.477× | 19.065× |
| std::stable_sort | 4.615× | 3.105× | 6.787× | 7.918× | 8.704× | 49.333× | 35.149× |
| pdqsort | 3.837× | 1.230× | 8.225× | 2.361× | 18.878× | 4.849× | 3.776× |
| pdqsort_branchless | 1.908× | 0.466× | 7.712× | 2.570× | 23.448× | 4.845× | 4.767× |
| LSD8 | 0.767× | 0.362× | 2.699× | 6.497× | 6.284× | 2.536× | 26.012× |
| Intel records | 5.135× | 2.666× | 21.664× | 40.491× | 51.016× | 318.266× | 159.794× |
| Intel columns | 4.876× | 2.463× | 20.554× | 38.805× | 51.134× | 311.008× | 152.751× |
