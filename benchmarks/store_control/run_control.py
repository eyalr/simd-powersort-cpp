"""Paired local control for the Intel AVX-512 partition stores. Linux x86-64."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import re
import shlex
from statistics import geometric_mean, median
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict

here = Path(__file__).resolve().parent
if __package__ and "." in __package__:
    from .. import compare
else:
    sys.path.insert(0, str(here.parent))
    import compare

flags = ['-std=c++20', '-O3', '-DNDEBUG', '-march=x86-64',
         '-mavx512f', '-mavx512dq', '-mavx512vl']


def split_store(source):
    # Only the uint32_t specialization. Write exactly popcount(mask) lanes,
    # including the cases of an empty and a full mask.
    prefix, body = source.split('struct zmm_vector<uint32_t> {')
    before = 'return _mm512_mask_compressstoreu_epi32(mem, mask, x);'
    after = '''const auto packed = _mm512_maskz_compress_epi32(mask, x);
        const auto low = (__mmask16)((1u << _mm_popcnt_u32(mask)) - 1u);
        _mm512_mask_storeu_epi32(mem, low, packed);'''
    if body.count(before) != 1:
        raise ValueError('expected one unsigned 32-bit store')
    return prefix + 'struct zmm_vector<uint32_t> {' + body.replace(before, after)


def check_masks(cxx, root, headers):
    exe = root / 'masks'
    subprocess.run(cxx + flags + ['-isystem', headers, here / 'check_masks.cpp', '-o', exe], check=True)
    subprocess.run([exe], check=True)


def run(deps, out):
    if not {'avx512f', 'avx512dq', 'avx512vl'} <= compare.x86_features():
        raise SystemExit('AVX-512F, DQ and VL required')
    compare.verify_deps(deps, True)
    src = deps / 'x86-simd-sort' / 'src'
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ('times.csv', 'meta.json')):
        raise SystemExit('Choose an empty output directory')
    cxx = shlex.split(os.environ.get('CXX', 'c++'))
    counts = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        altered = root / 'headers'
        altered.mkdir()
        for p in compare.xss_headers(src):
            data = p.read_text()
            if p.name == 'avx512-32bit-qsort.hpp':
                data = split_store(data)
            (altered / p.name).write_text(data)
        check_masks(cxx, root, altered)
        for name, headers in [('stock', src), ('split', altered)]:
            lib = root / ('lib' + name + '.so')
            subprocess.run(cxx + flags + ['-isystem', headers, '-DENTRY=' + name,
                           '-fPIC', '-shared', '-fvisibility=hidden', '-Wl,-Bsymbolic',
                           here / 'driver.cpp', '-o', lib], check=True)
            asm = subprocess.check_output(['objdump', '-d', '-Mintel', lib], text=True)
            sites = re.findall(r'\bvpcompressd\s+([^,]+),', asm)
            counts[name] = dict(memory=sum('[' in s for s in sites),
                                register=sum('[' not in s for s in sites))
            print(name, counts[name], flush=True)
        if (not counts['stock']['memory'] or counts['split']['memory']
                or not counts['split']['register']):
            raise SystemExit('compiler did not isolate the intended store forms')
        exe = root / 'control'
        subprocess.run(cxx + flags + [here / 'driver.cpp', '-L', root, '-lstock', '-lsplit',
                       '-Wl,-rpath,$ORIGIN', '-o', exe], check=True)
        raw = subprocess.check_output([exe], text=True)
    meta = dict(compiler=subprocess.check_output(cxx + ['--version'], text=True).splitlines()[0],
                flags=flags, cpu=compare.cpu(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                x86_simd_sort=compare.xss_rev, vpcompressd_sites=counts)
    (out / 'times.csv').write_text(raw)
    (out / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')


def summarize(path):
    cases = defaultdict(list)
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['case', 'n', 'seed', 'round', 'order', 'four_ns', 'stock_ns', 'split_ns']:
            raise ValueError('wrong store control columns')
        for r in reader:
            if None in r or None in r.values():
                raise ValueError('invalid samples')
            cases[r['case'], int(r['n']), int(r['seed'])].append(r)
    if set(cases) != set(itertools.product(compare.families, (4096, 65536, 262144), (241, 457, 883))):
        raise ValueError('incomplete data')
    orders = Counter({''.join(p): 2 for p in itertools.permutations('012')})
    groups = defaultdict(list)
    for (family, _, _), rows in sorted(cases.items()):
        if ([int(r['round']) for r in rows] != list(range(12))
                or Counter(r['order'] for r in rows) != orders
                or any(int(r[m + '_ns']) <= 0 for r in rows for m in ('four', 'stock', 'split'))):
            raise ValueError('invalid samples')
        ratios = [median(int(r[a]) / int(r[b]) for r in rows)
                  for a, b in [('stock_ns', 'split_ns'), ('stock_ns', 'four_ns'), ('split_ns', 'four_ns')]]
        groups[family].append(ratios)
        groups['all'].append(ratios)
    return {k: [geometric_mean(col) for col in zip(*groups[k])] for k in ['all'] + compare.families}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deps', type=Path, default=Path('build/deps'))
    parser.add_argument('--out', type=Path, default=Path('build/control'))
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if not args.summarize:
        run(args.deps, args.out)
    print('| Family | Split vs stock | Four vs stock | Four vs split |')
    print('| --- | --- | --- | --- |')
    for name, row in summarize(args.out / 'times.csv').items():
        print('| ' + name + ' | ' + ' | '.join(f'{v:.3f}×' for v in row) + ' |')
