# AVX-512 store experiment

**An extra control for the surprising [stock x86-simd-sort timings](../comparison/README.md).** This experiment changes one storage operation in a temporary copy of x86-simd-sort v8.0. Neither the pinned checkout nor the public Powersort headers are modified. The comparison with the stock library is reported separately.

The stock unsigned 32-bit partition compresses selected keys and payloads directly into memory. The experimental version compresses into a register and writes exactly the low `popcount(mask)` lanes with a masked store. This preserves unselected neighboring words. [Daniel Lemire described a related issue for 16-bit values on Zen 4](https://lemire.me/blog/2025/02/14/avx-512-gotcha-avoid-compressing-words-to-memory-with-amd-zen-4-processors/). This experiment uses 32-bit keys and payloads.

## What changed on this host

The experimental Intel key-value sort ran **8.03×** as fast as stock in this local comparison. In an [earlier run](https://github.com/eyalr/simd-powersort-cpp/tree/8f864c0cc70303b336566d08077230c52d16f302/benchmarks/store_control) on the same VM, the ratio was 7.87×. The modified version beat four-way Powersort on random 32-bit keys and 16-value inputs. Powersort retained its lead on the other five families. This is an AMD EPYC 9V74 result. CPUs with different store implementations can behave differently.

Each cell is the second method’s CPU time divided by the first method’s time. Higher than 1× favors the first. **Four** is four-way Powersort. **Stock** and **Split** are the original and experimental x86-simd-sort, including allocation and conversion from and back to records. These ratios are medians of paired rounds followed by geometric means over inputs.

| Family | Split vs stock | Four vs stock | Four vs split |
| --- | --- | --- | --- |
| all | 8.033× | 31.634× | 3.983× |
| random32 | 7.973× | 5.210× | 0.674× |
| ties16 | 12.090× | 2.984× | 0.247× |
| runs16 | 8.102× | 23.437× | 2.836× |
| near | 6.997× | 36.654× | 5.410× |
| streak12 | 7.210× | 53.535× | 7.625× |
| sorted | 7.245× | 293.957× | 41.578× |
| descending | 7.564× | 150.810× | 19.649× |

## Checks and reproduction

The [runner](run_control.py) verifies the dependency digests and edits only the unsigned 32-bit specialization in its temporary directory. The [mask test](check_masks.cpp) checks all 65,536 masks at all 16 word offsets within a cache line against scalar packing, including the untouched words. The runner builds two shared objects with hidden internals to keep the implementations separate. Disassembly counted 64 memory destinations for `vpcompressd` in Stock and 64 register destinations in Split. These are static code sites. The accompanying mask and store instructions also change, so the observed ratio measures the whole rewrite.

Both libraries and Powersort run in one process on one pinned logical CPU. The [driver](driver.cpp) runs the same 63 cases with one warm-up and twelve timed rounds, using all six execution orders twice per case. It checks every output for sorted keys and exact record permutation. Powersort must preserve tie order. The two Intel outputs must also be byte-for-byte equivalent to each other on the test set. Neither Intel version promises stability.

From the repository root, follow the [dependency setup](../comparison/README.md#how-to-reproduce). A new run uses Linux x86-64, GCC, GNU objdump and a CPU supporting AVX-512F, DQ and VL. Choose an available logical CPU in place of 2. Summarizing the archived data requires only Python.

```sh
taskset -c 2 python3 benchmarks/store_control/run_control.py --out build/control
python3 benchmarks/store_control/run_control.py --summarize --out benchmarks/store_control
```
