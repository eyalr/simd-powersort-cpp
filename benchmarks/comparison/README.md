# Powersort against C++ library sorts, pdqsort and stable radix sort

These are paired, single-thread CPU times for sorting **eight-byte records** by a 32-bit unsigned key. Each has an opaque 32-bit payload. A ratio of **2×** means the other method took twice as much CPU time as four-way Powersort. A ratio of **0.5×** means it took half as much.

**Read the workload tables before choosing a sorter.** Each of the seven input families has the same weight, including already sorted and descending inputs. A sorter that recognizes runs can finish a sorted input with one scan. The aggregate describes this mix. The random32 column is a better starting point for uniformly random keys.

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

The radix sort checks for sorted keys, counts four byte histograms in one pass, skips constant digits and copies back after an odd number of passes. It allocates an eight-byte buffer per record on unsorted input. This is one implementation of radix sort. The other external methods use their upstream code unchanged. The LSD8 implementation uses four 256-entry histograms of native-sized counters. The earlier research comparison used its own radix routines.

## Machine and instruction sets

All builds ran on one Linux x86-64 AMD EPYC 9V74 VM with GCC 14.2 and libstdc++, C++20, `-O3 -DNDEBUG`. The first seven rows start with `-march=x86-64`. The last uses a separate tuning target. Each build applies the same extra flags to all methods. These are instruction-set choices on a shared machine. They do not predict performance on older CPUs. No OpenMP or emulation was used.

| Build | Additional flags | Powersort backend |
| --- | --- | --- |
| scalar | `-DPOWERSORT_FORCE_SCALAR` | scalar |
| sse2 | none | 128-bit |
| sse4_2 | `-msse4.2` | 128-bit |
| avx | `-mavx` | 128-bit |
| avx2 | `-mavx2` | AVX2 |
| avx512f | `-mavx512f` | AVX-512 |
| avx512dq_vl | `-mavx512f -mavx512dq -mavx512vl` | AVX-512 |
| skylake_avx512 | `-march=skylake-avx512` | AVX-512 |

The scalar setting disables hand-written SIMD in Powersort. Compiler vectorization remains enabled throughout. The last two rows test additional instruction and tuning flags. They ran on the same AMD CPU.

## How to reproduce

From the repository root, use Python 3.9 or later. You can audit the recorded samples without a compiler or third-party dependencies.

```sh
python3 benchmarks/compare.py --summarize --out benchmarks/comparison
python3 benchmarks/test_compare.py
```

To run the comparison, install the pinned [pdqsort header](https://github.com/orlp/pdqsort/tree/b1ef26a55cdb60d236a5cb199c4234c704f46726) under `build/deps`. The runner checks its digest before compilation. This dependency keeps its own license. The Powersort library and tests are self-contained.

```sh
mkdir -p build/deps
git clone https://github.com/orlp/pdqsort.git build/deps/pdqsort
git -C build/deps/pdqsort checkout --detach b1ef26a55cdb60d236a5cb199c4234c704f46726
python3 benchmarks/compare.py --out build/comparison
```

The default runs the supported native targets on Linux x86-64 or AArch64. Add the supplementary compiler target with `python3 benchmarks/compare.py --target skylake_avx512 --out build/comparison` on a compatible CPU. Choose a single build with `--target avx2`, change the compiler with `CXX`, or set the dependency directory with `--deps`. To pin a run, prefix the Python command with `taskset -c NUM` using a logical CPU available to the process. Use a fresh directory for each repeat.

## Inputs, timing and checks

The [workloads](../workloads.hpp) are shared with the [binary Powersort comparison](../README.md). They use 4,096, 65,536 and 262,144 records and seeds 241, 457 and 883. The seven families are random unsigned keys, 16 possible keys, 16 sorted batches, sorted keys with one random swap per thousand rows, two runs that alternate wins in groups of 12, ascending keys and descending keys. They give 63 inputs. The Powersort headers in this comparison come from [743e1a1](https://github.com/eyalr/simd-powersort-cpp/commit/743e1a158a2595e6ec39ed65e1a3a0db11510246), including the shared run scheduler. The earlier binary comparison had its own driver.

Each input has one warm-up per method and 24 timed rounds. Each method occupies every position equally often and follows each other method equally often within rounds. The [driver](../compare.cpp) randomizes the method labels and row order of each balanced block. The `order` field lists zero-based method indices in CSV column order, starting with 0 for Powersort.

The clock is `CLOCK_THREAD_CPUTIME_ID`. Input reset, reference generation and result verification are outside the timer. All methods receive freshly copied inputs. Allocation and required copy-back are inside the timer. For every warm-up and timed output, the verifier checks sorted keys, the original key for each payload and exactly one occurrence of every record. Stable methods must also match the reference order of all ties.

For each input, take the median of 24 ratios of competitor CPU nanoseconds to Powersort CPU nanoseconds in the same round. Take the geometric mean over the nine size and seed combinations per family, then over families. The paired raw times and metadata are in each build’s CSV and JSON files. The archive contains 72,576 timings across eight builds, 63 inputs, 24 rounds and six methods. Each build ran on one pinned logical CPU. Up to four builds ran concurrently on different logical CPUs. Treat small differences cautiously on this shared VM.

## Whole-sort ratios

Each entry is the named comparator’s time divided by four-way Powersort’s time. Above 1× favors Powersort. Read the family breakdowns below the first table before generalizing an average.

| Build | std::sort | std::stable_sort | pdqsort | pdqsort_branchless | LSD8 |
| --- | --- | --- | --- | --- | --- |
| scalar | 3.972× | 3.412× | 1.543× | 1.291× | 1.020× |
| sse2 | 6.476× | 5.709× | 2.476× | 2.091× | 1.603× |
| sse4_2 | 6.914× | 6.054× | 2.644× | 2.229× | 1.730× |
| avx | 7.228× | 6.345× | 2.973× | 2.350× | 1.811× |
| avx2 | 9.983× | 8.559× | 4.045× | 3.271× | 2.687× |
| avx512f | 11.986× | 10.859× | 4.892× | 3.819× | 2.999× |
| avx512dq_vl | 11.851× | 11.065× | 4.872× | 3.919× | 3.108× |
| skylake_avx512 | 11.846× | 10.765× | 4.579× | 3.792× | 3.074× |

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
| std::sort | 2.490× | 2.219× | 6.164× | 6.795× | 48.806× | 55.453× | 15.774× |
| std::stable_sort | 2.747× | 2.807× | 4.099× | 7.365× | 9.609× | 53.842× | 27.933× |
| pdqsort | 2.279× | 1.128× | 5.064× | 2.569× | 20.335× | 7.058× | 3.691× |
| pdqsort_branchless | 1.116× | 0.455× | 5.039× | 2.616× | 25.421× | 5.703× | 4.125× |
| LSD8 | 0.480× | 0.308× | 1.882× | 7.199× | 7.972× | 2.756× | 23.011× |

### avx512f

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 4.140× | 2.284× | 10.522× | 7.149× | 47.752× | 54.197× | 19.313× |
| std::stable_sort | 4.653× | 3.027× | 6.873× | 8.869× | 10.170× | 63.391× | 32.167× |
| pdqsort | 3.821× | 1.191× | 8.376× | 2.968× | 19.985× | 6.177× | 4.797× |
| pdqsort_branchless | 1.995× | 0.477× | 7.941× | 2.737× | 23.175× | 4.851× | 5.089× |
| LSD8 | 0.778× | 0.308× | 2.810× | 7.480× | 6.655× | 2.480× | 26.264× |

### avx512dq_vl

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 4.040× | 2.298× | 10.347× | 6.786× | 45.856× | 54.576× | 20.117× |
| std::stable_sort | 4.889× | 3.028× | 7.320× | 8.292× | 9.510× | 64.922× | 36.606× |
| pdqsort | 3.737× | 1.196× | 8.995× | 2.768× | 19.213× | 6.592× | 4.622× |
| pdqsort_branchless | 1.984× | 0.473× | 8.748× | 2.676× | 22.207× | 5.513× | 5.274× |
| LSD8 | 0.788× | 0.316× | 3.046× | 7.426× | 6.646× | 2.786× | 26.868× |

### skylake_avx512

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 4.172× | 2.359× | 10.063× | 6.534× | 48.322× | 53.632× | 19.529× |
| std::stable_sort | 4.727× | 3.131× | 6.830× | 8.071× | 9.881× | 56.216× | 36.972× |
| pdqsort | 3.790× | 1.228× | 8.570× | 2.559× | 19.743× | 5.264× | 3.977× |
| pdqsort_branchless | 1.868× | 0.472× | 7.849× | 2.593× | 23.985× | 5.214× | 5.025× |
| LSD8 | 0.765× | 0.313× | 2.983× | 7.420× | 7.065× | 2.600× | 26.612× |
