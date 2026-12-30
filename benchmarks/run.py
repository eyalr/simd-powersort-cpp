#!/usr/bin/env python3
"""Reproduce the native comparison or summarize archived CSVs, using only the standard library."""
import argparse, csv, itertools, json, os, platform, shlex, statistics, subprocess, tempfile
from collections import defaultdict, Counter
from pathlib import Path

here = Path(__file__).resolve().parent
families = ['random32', 'ties16', 'runs16', 'near', 'streak12', 'sorted', 'descending']
gm = statistics.geometric_mean

def summarize(path):
    by_case = defaultdict(list)
    with path.open() as src:
        for r in csv.DictReader(src):
            by_case[r['case'], int(r['n']), int(r['seed'])].append(r)
    want = set(itertools.product(families, (4096, 65536, 262144), (241, 457, 883)))
    if set(by_case) != want:
        raise ValueError('incomplete benchmark matrix')
    by_family = defaultdict(list)
    other = []
    for (family, n, seed), rows in sorted(by_case.items()):
        if [int(r['round']) for r in rows] != list(range(12)):
            raise ValueError('missing round')
        if Counter(r['order'] for r in rows) != Counter({''.join(p):2 for p in itertools.permutations('012')}):
            raise ValueError('unbalanced execution order')
        def ratio(col):
            return statistics.median(int(r[col]) / int(r['four_ns']) for r in rows)
        by_family[family].append(ratio('regular_ns'))
        other.append(ratio('conditional_ns'))
    groups = {k:gm(by_family[k]) for k in families}
    return [gm(groups.values()), gm(other)] + list(groups.values())

def cpu():
    info = Path('/proc/cpuinfo')
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith(('model name', 'Hardware')):
                return line.split(':', 1)[-1].strip()
    return platform.processor() or platform.machine()

def x86_features():
    lines = Path('/proc/cpuinfo').read_text().splitlines()
    per_cpu = [set(line.split(':', 1)[1].split()) for line in lines if line.startswith('flags')]
    return set.intersection(*per_cpu) if per_cpu else set()

def native_targets():
    if platform.machine().lower() in ('aarch64','arm64'):
        result = {'scalar':['-DPOWERSORT_FORCE_SCALAR'], 'neon':['-march=armv8-a+simd']}
        info = Path('/proc/cpuinfo')
        if info.exists():
            feats = [line.split(':',1)[1].split() for line in info.read_text().splitlines()
                     if line.startswith('Features') and ':' in line]
            if feats and all('sve' in x for x in feats):
                result['sve'] = ['-march=armv8-a+sve']
        return result
    if platform.machine() not in ('x86_64', 'amd64') or not Path('/proc/cpuinfo').exists():
        raise SystemExit('Automatic target selection covers Linux x86-64 and AArch64.')
    flags = x86_features()
    choices = {'scalar':['-march=x86-64','-DPOWERSORT_FORCE_SCALAR'],
               'sse2':['-march=x86-64']}
    for feat in ('sse4_2','avx','avx2','avx512f'):
        if feat in flags:
            choices[feat] = ['-march=x86-64', '-m' + feat.replace('_','.')]
    return choices

def run(args):
    options = native_targets() if args.matrix else {args.label: shlex.split(args.flags)}
    if any(not k.replace('_','').replace('-','').isalnum() for k in options):
        raise SystemExit('invalid target label')
    cxx = shlex.split(os.environ.get('CXX', 'c++'))
    args.out.mkdir(parents=True, exist_ok=True)
    for label, flags in options.items():
        output = args.out / (label + '.csv')
        meta = output.with_suffix('.json')
        if output.exists() or meta.exists():
            raise SystemExit(f'{output.stem} already recorded. Select another directory.')
        opts = ['-std=c++20','-O3','-DNDEBUG'] + flags
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'bench'
            subprocess.run(cxx + opts + [here / 'bench.cpp','-o',exe], check=True)
            v = subprocess.run([exe], capture_output=True, text=True, check=True)
        expected = {'scalar':'scalar', 'sse2':'vec128', 'sse4_2':'vec128', 'avx':'vec128',
                    'avx2':'avx2', 'avx512f':'avx512', 'neon':'vec128', 'sve':'sve', 'rvv':'rvv'}
        if label in expected and v.stderr.strip() != expected[label]:
            raise RuntimeError(f'{label} selected an unexpected backend: {v.stderr.strip()}')
        output.write_text(v.stdout)
        attrs = dict(label=label, flags=opts, backend=v.stderr.strip(),
                     compiler=subprocess.check_output(cxx + ['--version'], text=True).splitlines()[0],
                     cpu=cpu(), machine=platform.machine(), system=platform.system(),
                     cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None)
        meta.write_text(json.dumps(attrs,indent=2) + '\n')
        print(label,attrs['backend'],f'{summarize(output)[0]:.3f}x',flush=True)

def report(directory):
    labels = ['scalar','sse2','sse4_2','avx','avx2','avx512f','neon','sve','rvv']
    paths = list(directory.glob('*.csv'))
    if not paths: raise SystemExit('no samples found')
    def order(p):
        return (labels.index(p.stem) if p.stem in labels else len(labels), p.stem)
    print('| Build | Backend | All vs regular | All vs conditional | ' + ' | '.join(families) + ' |')
    print('|' + ' --- |' * (4 + len(families)))
    for path in sorted(paths,key=order):
        meta = json.loads(path.with_suffix('.json').read_text())
        print('| ' + meta['label'] + ' | ' + meta['backend'] + ' | ' +
              ' | '.join(f'{v:.3f}×' for v in summarize(path)) + ' |')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--matrix', action='store_true')
    ap.add_argument('--label', default='default')
    ap.add_argument('--flags', default='')
    ap.add_argument('--out', type=Path, default=Path('build/bench'))
    ap.add_argument('--summarize', action='store_true')
    args = ap.parse_args()
    if not args.summarize: run(args)
    report(args.out)
