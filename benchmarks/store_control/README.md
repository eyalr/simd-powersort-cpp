# AVX-512 store experiment

**An extra control for the surprising [stock x86-simd-sort timings](../comparison/README.md).** This experiment changes one storage operation in a temporary copy of x86-simd-sort v8.0. Neither the pinned checkout nor the public Powersort headers are modified. The comparison with the stock library is reported separately.

The stock unsigned 32-bit partition compresses selected keys and payloads directly into memory. The experimental version compresses into a register and writes exactly the low `popcount(mask)` lanes with a masked store. This preserves unselected neighboring words. [Daniel Lemire described a related issue for 16-bit values on Zen 4](https://lemire.me/blog/2025/02/14/avx-512-gotcha-avoid-compressing-words-to-memory-with-amd-zen-4-processors/). This experiment uses 32-bit keys and payloads.

## What changed on this host

The experimental Intel key-value sort ran **7.87×** as fast as stock in this local comparison. The modified version beat four-way Powersort on random 32-bit keys and 16-value inputs. Powersort retained its lead on the other five families. This is an AMD EPYC 9V74 result. CPUs with different store implementations can behave differently.

Each cell is the second method’s CPU time divided by the first method’s time. Higher than 1× favors the first. **Four** is four-way Powersort. **Stock** and **Split** are the original and experimental x86-simd-sort, including allocation and conversion from and back to records. These ratios are medians of paired rounds followed by geometric means over inputs.

| Family | Split vs stock | Four vs stock | Four vs split |
| --- | --- | --- | --- |
| all | 7.872× | 31.674× | 4.049× |
| random32 | 7.576× | 5.102× | 0.679× |
| ties16 | 11.883× | 2.807× | 0.235× |
| runs16 | 8.625× | 23.138× | 2.685× |
| near | 6.890× | 39.676× | 5.775× |
| streak12 | 7.226× | 56.020× | 7.945× |
| sorted | 7.297× | 300.189× | 43.075× |
| descending | 6.642× | 144.627× | 21.099× |

## Checks and reproduction

The [runner](run_control.py) verifies the dependency digests and edits only the unsigned 32-bit specialization in its temporary directory. The [mask test](check_masks.cpp) checks all 65,536 masks at all 16 word offsets within a cache line against scalar packing, including the untouched words. The runner builds two shared objects with hidden internals to keep the implementations separate. Disassembly counted 64 memory destinations for `vpcompressd` in Stock and 64 register destinations in Split. These are static code sites. The accompanying mask and store instructions also change, so the observed ratio measures the whole rewrite.

Both libraries and Powersort run in one process on one pinned logical CPU. The [driver](driver.cpp) runs the same 63 cases with one warm-up and twelve timed rounds, using all six execution orders twice per case. It checks every output for sorted keys and exact record permutation. Powersort must preserve tie order. The two Intel outputs must also be byte-for-byte equivalent to each other on the test set. Neither Intel version promises stability.

From the repository root, follow the [dependency setup](../comparison/README.md#how-to-reproduce). A new run uses Linux x86-64, GCC, GNU objdump and a CPU supporting AVX-512F, DQ and VL. Choose an available logical CPU in place of 2. Summarizing the archived data requires only Python.

```sh
taskset -c 2 python3 benchmarks/store_control/run_control.py --out build/control
python3 benchmarks/store_control/run_control.py --summarize --out benchmarks/store_control
```
