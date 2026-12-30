# Powersort against C++ library sorts, pdqsort, radix sort and x86-simd-sort

These are paired, single-thread CPU times for sorting **eight-byte records** by a 32-bit unsigned key. Each has an opaque 32-bit payload. A ratio of **2×** means the other method took twice as much CPU time as four-way Powersort. A ratio of **0.5×** means it took half as much.

**Read the workload tables before choosing a sorter.** Each of the seven input families has the same weight, including already sorted and descending inputs. A sorter that recognizes runs can finish a sorted input with one scan. The aggregate describes this mix. The random32 column is a better starting point for uniformly random keys.

**The Intel AVX-512 result needs a caveat.** On this AMD host, one change to the partition stores made the Intel sorter 7.87× as fast in a [separate paired experiment](../store_control/README.md). That change reversed the ranking on random and 16-value keys. The results below use the unmodified library.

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

The radix sort checks for sorted keys, counts four byte histograms in one pass, skips constant digits and copies back after an odd number of passes. It allocates an eight-byte buffer per record on unsorted input. This is one implementation of radix sort. The other external methods use their upstream code unchanged.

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

The [workloads](../workloads.hpp) are shared with the [binary Powersort comparison](../README.md). They use 4,096, 65,536 and 262,144 records and seeds 241, 457 and 883. The seven families are random unsigned keys, 16 possible keys, 16 sorted batches, sorted keys with one random swap per thousand rows, two runs that alternate wins in groups of 12, ascending keys and descending keys. They give 63 inputs. The binary comparison remains a separate experiment with its own execution order.

Each input has one warm-up per method and 24 timed rounds. Each method occupies every position equally often and follows each other method equally often within rounds. The [driver](../compare.cpp) randomizes the method labels and row order of each balanced block. The `order` field lists zero-based method indices in CSV column order, starting with 0 for Powersort.

The clock is `CLOCK_THREAD_CPUTIME_ID`. Input reset, reference generation and result verification are outside the timer. All methods receive freshly copied inputs. Allocation and required copy-back are inside the timer. For every warm-up and timed output, the verifier checks sorted keys, the original key for each payload and exactly one occurrence of every record. Stable methods must also match the reference order of all ties.

For each input, take the median of 24 ratios of competitor CPU nanoseconds to Powersort CPU nanoseconds in the same round. Take the geometric mean over the nine size and seed combinations per family, then over families. The paired raw times and metadata are in each build’s CSV and JSON files. The 84,672 timings include 6,048 column-only diagnostics. Each build ran on one pinned logical CPU. Up to four builds ran concurrently on different logical CPUs. Treat small differences cautiously on this shared VM.

## Whole-sort ratios

Each entry is the named comparator’s time divided by four-way Powersort’s time. Above 1× favors Powersort. Only the last column uses pre-separated arrays.

| Build | std::sort | std::stable_sort | pdqsort | pdqsort_branchless | LSD8 | Intel records | Intel columns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scalar | 3.988× | 3.406× | 1.557× | 1.301× | 1.005× | — | — |
| sse2 | 6.454× | 5.476× | 2.502× | 2.120× | 1.642× | — | — |
| sse4_2 | 7.041× | 5.921× | 2.705× | 2.266× | 1.730× | — | — |
| avx | 7.193× | 7.136× | 2.938× | 2.369× | 1.855× | — | — |
| avx2 | 9.974× | 8.360× | 4.094× | 3.307× | 2.519× | 4.130× | 3.623× |
| avx512f | 11.669× | 10.137× | 4.865× | 3.845× | 2.932× | 4.913× | 4.228× |
| avx512dq_vl | 11.424× | 10.276× | 4.738× | 3.749× | 2.846× | 31.163× | 30.256× |
| skylake_avx512 | 11.342× | 10.183× | 4.444× | 3.737× | 2.906× | 30.720× | 29.771× |

### scalar

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 0.882× | 0.850× | 2.049× | 4.721× | 31.528× | 10.336× | 6.786× |
| std::stable_sort | 0.989× | 1.113× | 1.332× | 5.542× | 6.015× | 9.930× | 10.947× |
| pdqsort | 0.824× | 0.463× | 1.706× | 1.694× | 13.623× | 1.013× | 1.458× |
| pdqsort_branchless | 0.420× | 0.173× | 1.637× | 1.813× | 16.075× | 1.004× | 1.809× |
| LSD8 | 0.167× | 0.117× | 0.573× | 5.004× | 4.392× | 0.496× | 8.533× |

### sse2

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 1.102× | 1.210× | 2.704× | 6.441× | 40.764× | 34.608× | 14.226× |
| std::stable_sort | 1.228× | 1.531× | 1.831× | 7.169× | 8.058× | 31.790× | 23.344× |
| pdqsort | 1.001× | 0.627× | 2.379× | 2.377× | 17.407× | 3.311× | 3.000× |
| pdqsort_branchless | 0.538× | 0.262× | 2.178× | 2.476× | 19.901× | 3.289× | 3.860× |
| LSD8 | 0.204× | 0.174× | 0.796× | 6.007× | 6.239× | 1.657× | 18.292× |

### sse4_2

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 1.248× | 1.344× | 3.204× | 6.611× | 42.084× | 37.956× | 15.109× |
| std::stable_sort | 1.342× | 1.702× | 2.121× | 7.329× | 8.006× | 34.894× | 25.725× |
| pdqsort | 1.145× | 0.702× | 2.730× | 2.431× | 17.918× | 3.572× | 3.102× |
| pdqsort_branchless | 0.569× | 0.281× | 2.536× | 2.568× | 21.209× | 3.525× | 3.936× |
| LSD8 | 0.228× | 0.182× | 0.901× | 6.138× | 5.852× | 1.730× | 19.911× |

### avx

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 1.263× | 1.357× | 3.378× | 6.418× | 44.211× | 39.906× | 15.206× |
| std::stable_sort | 1.489× | 2.050× | 2.581× | 9.983× | 10.203× | 41.000× | 28.637× |
| pdqsort | 1.195× | 0.721× | 2.796× | 2.527× | 18.626× | 4.753× | 3.507× |
| pdqsort_branchless | 0.601× | 0.283× | 2.701× | 2.533× | 22.480× | 3.849× | 4.152× |
| LSD8 | 0.245× | 0.204× | 1.000× | 6.489× | 6.226× | 1.874× | 19.966× |

### avx2

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 2.426× | 2.135× | 6.373× | 6.732× | 52.952× | 56.568× | 14.754× |
| std::stable_sort | 2.695× | 2.768× | 4.231× | 7.367× | 9.901× | 52.866× | 23.441× |
| pdqsort | 2.252× | 1.160× | 5.533× | 2.588× | 21.703× | 6.892× | 3.446× |
| pdqsort_branchless | 1.185× | 0.459× | 5.123× | 2.657× | 26.996× | 5.543× | 3.911× |
| LSD8 | 0.458× | 0.292× | 1.820× | 6.934× | 7.247× | 2.747× | 19.152× |
| Intel records | 0.486× | 0.217× | 2.275× | 6.992× | 10.771× | 57.775× | 19.615× |
| Intel columns | 0.452× | 0.148× | 2.028× | 6.490× | 9.906× | 51.628× | 18.227× |

### avx512f

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 3.987× | 2.300× | 9.844× | 6.912× | 45.815× | 57.447× | 17.932× |
| std::stable_sort | 4.566× | 3.050× | 6.565× | 7.858× | 8.851× | 52.091× | 33.207× |
| pdqsort | 3.784× | 1.192× | 8.449× | 2.836× | 19.667× | 6.916× | 4.392× |
| pdqsort_branchless | 1.977× | 0.479× | 8.039× | 2.702× | 22.465× | 5.607× | 4.799× |
| LSD8 | 0.747× | 0.312× | 2.755× | 6.634× | 6.598× | 2.773× | 23.873× |
| Intel records | 0.850× | 0.234× | 3.465× | 7.158× | 9.867× | 57.243× | 24.837× |
| Intel columns | 0.737× | 0.156× | 3.124× | 6.609× | 8.869× | 51.557× | 22.255× |

### avx512dq_vl

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 3.978× | 2.205× | 10.430× | 6.044× | 47.248× | 53.735× | 18.089× |
| std::stable_sort | 4.571× | 2.958× | 7.225× | 7.274× | 8.871× | 53.191× | 36.081× |
| pdqsort | 3.801× | 1.183× | 8.530× | 2.486× | 19.719× | 6.694× | 4.258× |
| pdqsort_branchless | 1.853× | 0.451× | 8.233× | 2.482× | 23.660× | 5.520× | 4.665× |
| LSD8 | 0.726× | 0.292× | 2.764× | 6.224× | 6.509× | 2.687× | 23.729× |
| Intel records | 4.814× | 2.542× | 21.903× | 37.385× | 54.265× | 358.290× | 146.519× |
| Intel columns | 4.558× | 2.423× | 21.081× | 36.989× | 52.244× | 346.832× | 148.763× |

### skylake_avx512

| Baseline | random32 | ties16 | runs16 | near | streak12 | sorted | descending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std::sort | 4.182× | 2.196× | 9.861× | 6.348× | 44.383× | 50.893× | 18.602× |
| std::stable_sort | 4.616× | 3.001× | 6.682× | 7.916× | 9.460× | 54.883× | 29.849× |
| pdqsort | 3.725× | 1.218× | 8.259× | 2.426× | 18.997× | 5.048× | 3.930× |
| pdqsort_branchless | 1.952× | 0.462× | 7.865× | 2.565× | 23.007× | 5.091× | 4.782× |
| LSD8 | 0.758× | 0.306× | 2.873× | 6.480× | 6.415× | 2.596× | 24.287× |
| Intel records | 4.766× | 2.566× | 21.698× | 37.029× | 53.981× | 327.892× | 148.491× |
| Intel columns | 4.765× | 2.430× | 21.003× | 36.219× | 52.278× | 313.155× | 143.728× |
