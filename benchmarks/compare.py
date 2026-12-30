#!/usr/bin/env python3
"""Native head-to-head sorts. With --summarize, only Python and the results are needed."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess
import tempfile
from collections import Counter, defaultdict

if __package__:
    from .run import cpu, families, native_targets, x86_features
else:
    from run import cpu, families, native_targets, x86_features

here = Path(__file__).resolve().parent
pdq_rev = 'b1ef26a55cdb60d236a5cb199c4234c704f46726'
xss_rev = 'a96a61d788a4cfacb50d182052186a8c36da5269'
rounds = 24
base = ['four', 'std_sort', 'stable_sort', 'pdq', 'pdq_branchless', 'radix']
intel = ['intel', 'columns']
builds = {
    'scalar': ('scalar', 'none'), 'sse2': ('vec128', 'none'),
    'sse4_2': ('vec128', 'none'), 'avx': ('vec128', 'none'),
    'avx2': ('avx2', 'avx2'), 'avx512f': ('avx512', 'avx2'),
    'avx512dq_vl': ('avx512', 'avx512f+dq+vl'),
    'skylake_avx512': ('avx512', 'avx512f+dq+vl'),
    'neon': ('vec128', 'none'), 'sve': ('sve', 'none'),
}
gm = statistics.geometric_mean


def xss_headers(src):
    # Include only the pinned static header and its transitive local includes.
    pending = [src / 'x86simdsort-static-incl.h']
    seen = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for name in re.findall(r'^#include "([^"]+)"', path.read_text(), re.MULTILINE):
            pending.append(src / name)
    return sorted(seen)


def verify_deps(root, use_intel):
    pdq = root / 'pdqsort' / 'pdqsort.h'
    if hashlib.sha256(pdq.read_bytes()).hexdigest() != (
            '1916aff237fc7ecc638dec6397662334552a1b6f823fa65011a8dfe831237fc0'):
        raise SystemExit(f'Expected pdqsort revision {pdq_rev}')
    include = ['-isystem', pdq.parent]
    if use_intel:
        src = root / 'x86-simd-sort' / 'src'
        digest = hashlib.sha256()
        for p in xss_headers(src):
            digest.update(p.name.encode() + b'\0' + p.read_bytes() + b'\0')
        if digest.hexdigest() != '7755ee02872a48902191020a41a24595db60d3add10464f319167e18da6b8144':
            raise SystemExit(f'Expected x86-simd-sort revision {xss_rev}')
        include += ['-isystem', src, '-DPOWERSORT_BENCH_INTEL']
    return include


def options(args):
    choices = native_targets()
    if 'avx512f' in choices and {'avx512dq', 'avx512vl'} <= x86_features():
        choices['avx512dq_vl'] = choices['avx512f'] + ['-mavx512dq', '-mavx512vl']
    # Supplemental compiler tuning control. Only run on an explicit request.
    if args.target == 'skylake_avx512' and 'avx512dq_vl' in choices:
        if {'avx512cd', 'avx512bw', 'avx2', 'bmi1', 'bmi2', 'fma', 'f16c'} <= x86_features():
            choices[args.target] = ['-march=skylake-avx512']
    if args.target:
        if args.target not in choices:
            raise SystemExit(f'{args.target} unavailable on this host')
        return {args.target: choices[args.target]}
    return choices


def run(args):
    cxx = shlex.split(os.environ.get('CXX', 'c++'))
    args.out.mkdir(parents=True, exist_ok=True)
    for label, flags in options(args).items():
        output = args.out / (label + '.csv')
        meta = output.with_suffix('.json')
        if output.exists() or meta.exists():
            raise SystemExit(f'{label} already recorded. Select another directory.')
        four, xss = builds[label]
        dep_flags = verify_deps(args.deps, xss != 'none')
        opts = ['-std=c++20', '-O3', '-DNDEBUG'] + flags
        print(f'Building {label}', flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'compare'
            subprocess.run(cxx + opts + dep_flags + [here / 'compare.cpp', '-o', exe], check=True)
            result = subprocess.run([exe], capture_output=True, text=True)
            if result.returncode or result.stderr.split() != [four, xss]:
                raise SystemExit(f'{label}: benchmark or backend check failed: {result.stderr}')
            raw = Path(tmp) / 'samples.csv'
            raw.write_text(result.stdout)
            data = summarize(raw, label)
        attrs = dict(label=label, flags=opts, backend=four, intel_backend=xss,
                     pdqsort=pdq_rev, x86_simd_sort=xss_rev if xss != 'none' else None,
                     compiler=subprocess.check_output(cxx + ['--version'], text=True).splitlines()[0],
                     cpu=cpu(), machine=platform.machine(), system=platform.system(),
                     cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None)
        output.write_text(result.stdout)
        meta.write_text(json.dumps(attrs, indent=2) + '\n')
        print(label, {k: round(v['all'], 3) for k, v in data.items()}, flush=True)


def summarize(path, label):
    methods = base + (intel if builds[label][1] != 'none' else [])
    cases = defaultdict(list)
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['case', 'n', 'seed', 'round', 'order'] + [m + '_ns' for m in methods]:
            raise ValueError(f'{path}: wrong methods or columns')
        for r in reader:
            if None in r or min(int(r[m + '_ns']) for m in methods) <= 0:
                raise ValueError('invalid sample')
            cases[r['case'], int(r['n']), int(r['seed'])].append(r)
    if set(cases) != set(itertools.product(families, (4096, 65536, 262144), (241, 457, 883))):
        raise ValueError('incomplete benchmark matrix')
    k = len(methods)
    digits = ''.join(map(str, range(k)))
    balanced = Counter({pair: rounds // k for pair in itertools.permutations(digits, 2)})
    ratios = {m: defaultdict(list) for m in methods[1:]}
    for (family, n, seed), rows in sorted(cases.items()):
        if [int(r['round']) for r in rows] != list(range(rounds)):
            raise ValueError('missing or repeated round')
        orders = [r['order'] for r in rows]
        if any(''.join(sorted(order)) != digits for order in orders):
            raise ValueError('invalid method order')
        positions = Counter({digit: rounds // k for digit in digits})
        pairs = Counter(pair for order in orders for pair in zip(order, order[1:]))
        if pairs != balanced or any(Counter(col) != positions for col in zip(*orders)):
            raise ValueError('unbalanced positions or predecessors')
        for m, groups in ratios.items():
            groups[family].append(statistics.median(int(r[m + '_ns']) / int(r['four_ns']) for r in rows))
    result = {}
    for m, groups in ratios.items():
        values = {family: gm(groups[family]) for family in families}
        result[m] = dict(all=gm(values.values()), **values)
    return result


def load(directory):
    paths = list(directory.glob('*.csv'))
    if not paths:
        raise SystemExit('no samples found')
    result = {}
    for path in sorted(paths, key=lambda p: list(builds).index(p.stem)):
        label = path.stem
        meta = json.loads(path.with_suffix('.json').read_text())
        expected_xss = None if builds[label][1] == 'none' else xss_rev
        if (meta['label'] != label or (meta['backend'], meta['intel_backend']) != builds[label]
                or meta['pdqsort'] != pdq_rev or meta['x86_simd_sort'] != expected_xss):
            raise ValueError('backend metadata mismatch')
        result[label] = summarize(path, label)
    return result


def report(data):
    def fmt(v):
        return f'{v:.3f}×'

    names = ['std::sort', 'std::stable_sort', 'pdqsort', 'pdqsort_branchless', 'LSD8', 'Intel records', 'Intel columns']
    titles = dict(zip(base[1:] + intel, names))
    print('| Build | ' + ' | '.join(names) + ' |')
    print('|' + ' --- |' * 8)
    for label, stats in data.items():
        cells = [fmt(stats[m]['all']) if m in stats else '—' for m in base[1:] + intel]
        print('| ' + ' | '.join([label] + cells) + ' |')
    for label, stats in data.items():
        print(f'\n### {label}\n')
        print('| Baseline | ' + ' | '.join(families) + ' |')
        print('|' + ' --- |' * (1 + len(families)))
        for m, ratios in stats.items():
            print('| ' + ' | '.join([titles[m]] + [fmt(ratios[f]) for f in families]) + ' |')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=builds, help='one supported target (defaults to the native matrix)')
    parser.add_argument('--deps', type=Path, default=Path('build/deps'))
    parser.add_argument('--out', type=Path, default=Path('build/comparison'))
    parser.add_argument('--summarize', action='store_true', help='validate and summarize existing samples')
    args = parser.parse_args()
    if not args.summarize:
        run(args)
    report(load(args.out))
