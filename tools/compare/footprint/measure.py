import csv
import re
import subprocess
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

phase = Path(sys.argv[1])
baseline = phase.parent / 'paired0' / 'memory.csv'
backends = ['scalar', 'simd']
sizes = [256, 480, 1023, 1024, 1025, 1200, 1201, 4096, 65536]
layouts = ['split', 'interleaved']
runs = 15
rows = []
refs = None
if phase != baseline.parent:
    with baseline.open() as f:
        refs = {(int(r['n']), r['backend'], r['precision'], r['layout']): r for r in csv.DictReader(f)}


def inline_sizes(bits):
    # Compiler-provided sret sizes include padding and all inline Vec headers.
    # Both backends share the types; use the infallible scalar constructor's ABI.
    ir = '\n'.join(p.read_text() for p in Path(f'ir-scalar-{bits}').glob('*.ll'))
    def sizeof(name):
        matches = set(re.findall(r'^define .*?\.' + name + r'\$.*?sret\(%S_\w+\) align \d+ dereferenceable\((\d+)\)', ir, re.M))
        assert len(matches) == 1, (name, matches)
        return int(matches.pop())
    return sizeof('build_plan(?:_64)?'), sizeof(r'Planner(?:64)?\.scalar')


def drops(output, marker):
    block = output.split(marker + '\n')[1].split('E\n')[0]
    buffers = Counter()
    for line in block.splitlines():
        tag, cap, stride = line.split()
        assert tag == 'D'
        buffers[int(cap), int(stride)] += 1
    assert buffers, output
    return buffers


def payload(buffers):
    return sum(cap * stride * count for (cap, stride), count in buffers.items())


def footprint(layout, n, expected=None):
    rss = []
    for _ in range(runs):
        result = subprocess.run(['/usr/bin/time', '-f', '%M', './' + layout, str(n)],
                                check=True, capture_output=True, text=True)
        mem, energy = result.stdout.split()
        if expected is None:
            expected = int(mem)
        assert int(mem) == expected and abs(float(energy) / n - 1) < 1e-4, result
        rss.append(int(result.stderr.strip()))
    return median(rss), min(rss), max(rss), Path(layout).stat().st_size, expected


if phase == baseline.parent:
    with (phase / 'rust.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['n', 'backend', 'median_peak_rss_kib', 'min_peak_rss_kib',
                         'max_peak_rss_kib', 'stripped_elf_bytes', 'scratch_bytes'])
        for n in sizes:
            for backend in backends:
                writer.writerow([n, backend, *footprint(f'rust-{backend}', n)])


inline = {bits: inline_sizes(bits) for bits in [32, 64]}
for bits, backend in product(inline, backends):
    plan_inline, cache_inline = inline[bits]
    cumulative = Counter()
    previous = cache_inline
    for count, n in enumerate(sizes, 1):
        trace = subprocess.check_output([f'./heap-{backend}-{bits}', str(n), 'cache'], text=True, stderr=subprocess.STDOUT)
        plan = drops(trace, 'P')
        cache = drops(trace, 'C')
        cumulative.update(plan)
        assert cumulative <= cache, trace
        assert any(stride == plan_inline and cap >= count for cap, stride in cache), trace
        retained = plan_inline + payload(plan)
        cached = cache_inline + payload(cache)
        times = []
        for _ in range(runs):
            timing = subprocess.check_output([f'./cold-{backend}-{bits}', str(n)], text=True)
            tag, ns, split, inter = timing.splitlines()[0].split()
            assert tag == 'T' and int(ns) > 0
            times.append(int(ns))
        for layout, slots in zip(layouts, [split, inter]):
            precision = f'f{bits}'
            scratch = int(slots) * (bits // 4)
            rss, low, high, elf, _ = footprint(f'{layout}-{backend}', n, scratch) if bits == 32 else ('',)*5
            ref = refs[n, backend, precision, layout] if refs is not None else None
            plan_limit = int(ref['retained_plan_bytes'] if ref else retained) * 110 // 100
            elf_limit = 384 * 1024 if elf else ''
            rows.append(dict(n=n, backend=backend, precision=precision, layout=layout, scratch_bytes=scratch,
                             scratch_ok=not ref or scratch <= int(ref['scratch_bytes']),
                             plan_inline_bytes=plan_inline, plan_vec_bytes=payload(plan),
                             retained_plan_bytes=retained, plan_limit_bytes=plan_limit, plan_ok=retained <= plan_limit,
                             cache_entries=count, cache_bytes=cached, cache_growth_bytes=cached-previous,
                             median_cold_plan_ns=median(times), median_peak_rss_kib=rss,
                             min_peak_rss_kib=low, max_peak_rss_kib=high, stripped_elf_bytes=elf,
                             binary_limit_bytes=elf_limit, binary_ok=elf <= elf_limit if elf else ''))
        previous = cached

with open('memory.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
Path('memory.csv').replace(phase / 'memory.csv')
failed = [r for r in rows if not r['scratch_ok'] or not r['plan_ok'] or r['binary_ok'] is False]
print(phase / 'memory.csv', len(rows), 'rows;', len(failed), 'over budget')
for r in failed:
    print(r['n'], r['backend'], r['precision'], r['layout'], 'scratch_ok:', r['scratch_ok'],
          'plan_ok:', r['plan_ok'], 'binary_ok:', r['binary_ok'])
sys.exit(1 if failed else 0)
