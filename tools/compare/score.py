"""Report alternating rounds, check first place, or compare Blood snapshots."""
import argparse
import csv
import hashlib
import re
import sys
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path
from statistics import geometric_mean, median

PHASES = Path(__file__).resolve().parents[2] / '.amp/in/orb-backup/phases'
SCORED = {256, 480, 1023, 1024, 1025, 1200, 1201, 4096, 65536}
HOLDOUTS = {512, 2048, 16384, 960, 1440, 992, 1054, 984, 1066, 1153, 1297}
BACKENDS = ('scalar', 'simd')
PRECISIONS = ('f32', 'f64')
LAYOUTS = ('split', 'interleaved')
MODES = {'bench': 'forward', 'inverse': 'inverse'}
HEADER = 'backend,precision,n,signal,layout,blood_median_ns,rust_median_ns,blood_over_rust'.split(',')
EXPECTED = set(product(BACKENDS, PRECISIONS, map(str, SCORED | HOLDOUTS),
                       ('zero', 'nonzero'), LAYOUTS))
MEAN_LIMIT = Fraction(95, 100)
MAX_LIMIT = Fraction(105, 100)


def read_timings(path):
    missing = EXPECTED.copy()
    with path.open(newline='') as f:
        rows = csv.reader(f, strict=True)
        if next(rows, None) != HEADER:
            raise ValueError(f'Invalid header: {path}')
        for row in rows:
            key = tuple(row[:5])
            if len(row) != len(HEADER) or key not in missing:
                raise ValueError(f'{path}:{rows.line_num}: unexpected or duplicate row {key}')
            missing.remove(key)
            if not all(re.fullmatch('[1-9][0-9]{0,38}', v) for v in row[5:7]):
                raise ValueError(f'{path}:{rows.line_num}: invalid duration')
            blood, rust = map(int, row[5:7])
            if row[7] != f'{float(blood) / float(rust):.6f}':
                raise ValueError(f'{path}:{rows.line_num}: inconsistent ratio')
            yield key, (blood, rust)
    if missing:
        raise ValueError(f'{path}: missing timing {missing.pop()}')


def load(folder, require_identity):
    marker = folder / 'rounds.complete'
    if not marker.is_file():
        raise ValueError(f'Incomplete benchmark run: {folder.name}; rerun rounds.sh')
    completed = marker.stat()
    identity = marker.read_text().split()
    if identity or require_identity:
        if len(identity) != 2 or not re.fullmatch(r'[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}', identity[0]):
            raise ValueError(f'Missing or invalid run identity: {folder.name}; rerun rounds.sh')
        if hashlib.sha256((folder / 'blood-compare').read_bytes()).hexdigest() != identity[1]:
            raise ValueError(f'Binary differs from timed build: {folder.name}; rerun rounds.sh')
    samples = {}
    for mode, direction in MODES.items():
        for run in range(1, 6):
            path = folder / f'{mode}{run}.csv'
            if path.stat().st_mtime_ns > completed.st_mtime_ns:
                raise ValueError(f'Stale rounds.complete: {path}')
            for key, timing in read_timings(path):
                samples.setdefault((direction, *key), []).append(timing)
    # Reading the identity can update atime without changing the run.
    current = marker.stat()
    if completed.st_ino != current.st_ino or completed.st_ctime_ns != current.st_ctime_ns:
        raise ValueError(f'Run changed while reading {folder}')
    return samples, identity


def meets_mean(ratios):
    # Compare products exactly, even when every observation is on the boundary.
    return prod(ratios) <= MEAN_LIMIT ** len(ratios)


def report(snapshots, first_place):
    output = csv.writer(sys.stdout)
    output.writerow(['phase', 'backend', 'direction', 'precision', 'n', 'suite', 'signal', 'layout',
                     'blood_ns', 'rust_ns', 'blood_over_rust'])
    passed = True
    for phase, samples in snapshots.items():
        suites = {key: [] for key in product(MODES.values(), BACKENDS, PRECISIONS)}
        for (direction, backend, precision, n, signal, layout), runs in samples.items():
            blood, rust = map(median, zip(*runs))
            suite = 'score' if int(n) in SCORED else 'holdout'
            output.writerow([phase, backend, direction, precision, n, suite, signal, layout,
                             blood, rust, round(blood / rust, 6)])
            if suite == 'score' and signal == 'nonzero' and layout == 'interleaved':
                suites[direction, backend, precision].append(Fraction(blood, rust))
        for (direction, backend, precision), values in suites.items():
            ok = meets_mean(values) and max(values) <= MAX_LIMIT
            passed &= ok
            status = (' PASS' if ok else ' FAIL') if first_place else ''
            print(f'{phase} {backend} {direction} {precision}: mean {geometric_mean(values):.3f}x,'
                  f' worst {float(max(values)):.3f}x{status}', file=sys.stderr)
    return int(first_place and not passed)


def comparison(parent, candidate, backend, lengths, selected_layout):
    targets = []
    regressions = {}
    for (direction, b, precision, n, signal, layout), runs in candidate.items():
        if (b, signal, layout) != (backend, 'nonzero', selected_layout):
            continue
        before = [t for t, _ in parent[direction, b, precision, n, signal, layout]]
        after = [t for t, _ in runs]
        ratio = Fraction(median(after), median(before))
        rounds = [Fraction(a, p) for a, p in zip(after, before)]
        if int(n) in lengths:
            targets.append((ratio, *rounds))
        if ratio > MAX_LIMIT:
            regressions[direction, precision, n] = sum(r > MAX_LIMIT for r in rounds)
    if not lengths:
        return regressions
    medians, *rounds = zip(*targets)
    wins = sum(prod(r) < 1 for r in rounds)
    print(f'{backend}: candidate/parent mean {geometric_mean(medians):.9f}x, improved {wins}/5 rounds',
          file=sys.stderr)
    return meets_mean(medians), wins, regressions


def retain(pairs, backend, lengths, layout):
    results = [comparison(parent, candidate, backend, lengths, layout) for parent, candidate in pairs]
    failed = not all(ok for ok, _, _ in results)
    rerun = len(results) == 1 and results[0][1] < 4
    initial, latest = results[0][2], results[-1][2]
    for key in sorted(initial.keys() | latest.keys()):
        confirmed = (max(initial.get(key, 0), latest.get(key, 0)) >= 4 or
                     (len(results) == 2 and key in initial and key in latest))
        if confirmed:
            failed = True
            status = 'confirmed'
        elif key in latest:
            rerun = True
            status = 'tentative; rerun'
        else:
            status = 'not reproduced'
        print(backend, *key, f'>5% regression ({status})', file=sys.stderr)
    print(layout, 'FAIL' if failed else 'RERUN' if rerun else 'PASS', file=sys.stderr)
    return int(failed or rerun)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phases', nargs='*')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--first-place', action='store_true')
    mode.add_argument('--control', nargs=2, metavar=('BUILD', 'COPY'))
    mode.add_argument('--retain', nargs=2, metavar=('PARENT', 'CANDIDATE'))
    parser.add_argument('--backend', choices=BACKENDS)
    parser.add_argument('--layout', choices=LAYOUTS, help='control or retention layout (default: interleaved)')
    parser.add_argument('--lengths', nargs='+', type=int)
    parser.add_argument('--repeat', nargs=2, metavar=('PARENT2', 'CANDIDATE2'))
    args = parser.parse_args(argv)
    if args.control:
        if args.phases or args.backend or args.lengths or args.repeat:
            parser.error('--control compares two identical binaries across both backends')
        names = args.control
    elif args.retain:
        if args.phases or not args.backend or not args.lengths:
            parser.error('--retain requires --backend and --lengths, not positional phases')
        if not set(args.lengths) <= SCORED or len(set(args.lengths)) != len(args.lengths):
            parser.error('targets must be distinct scored lengths')
        names = args.retain + (args.repeat or [])
    else:
        if args.layout:
            parser.error('--layout requires --control or --retain')
        if not args.phases or args.backend or args.lengths or args.repeat:
            parser.error('provide phase names only, or use --retain')
        names = args.phases
    if not all(re.fullmatch('[a-zA-Z0-9_-]+', name) for name in names):
        parser.error('invalid phase name')
    try:
        if len({(PHASES / name).resolve() for name in names}) != len(names):
            parser.error('use distinct snapshots')
        snapshots = {}
        identities = {}
        for name in names:
            snapshots[name], identities[name] = load(PHASES / name, bool(args.control or args.retain or args.first_place))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    if args.control or args.retain:
        layout = args.layout or 'interleaved'
        runs, builds = zip(*identities.values())
        if runs[::2] != runs[1::2]:
            parser.error('measure each pair together in one rounds.sh invocation')
        if args.repeat and (runs[0] == runs[2] or builds[:2] != builds[2:]):
            parser.error('repeat must measure the same two builds in a separate run')
        if args.control and builds[0] != builds[1]:
            parser.error('control binaries differ')
    if args.control:
        noisy = False
        for backend in BACKENDS:
            for before, after in (names, names[::-1]):
                flags = comparison(snapshots[before], snapshots[after], backend, (), layout)
                for key, count in sorted(flags.items()):
                    if count >= 4:
                        print(after, backend, *key, 'false regression on identical code', file=sys.stderr)
                        noisy = True
        print(layout, 'NOISY' if noisy else 'PASS', file=sys.stderr)
        return int(noisy)
    if args.retain:
        pairs = [(snapshots[p], snapshots[c]) for p, c in zip(names[::2], names[1::2])]
        return retain(pairs, args.backend, args.lengths, layout)
    return report(snapshots, args.first_place)


if __name__ == '__main__':
    sys.exit(main())
