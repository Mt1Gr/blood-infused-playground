"""CLI checks using synthetic five-round snapshots, never the benchmark binaries."""
import csv
import hashlib
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import median as launches
import score


BASE = 10_000_000
RETAIN = '--retain parent candidate --backend simd --lengths 256'
REPEAT = ' --repeat parent2 candidate2'


class Scorer(unittest.TestCase):
    def setUp(self):
        scratch = score.PHASES.parent
        scratch.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        phases = patch.object(score, 'PHASES', self.root)
        phases.start()
        self.addCleanup(phases.stop)

    def snapshot(self, name, target=None, holdout=(BASE,) * 5, rust=BASE, baseline=BASE,
                 run=1, binary=b'build', changed_layout='interleaved'):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        (folder / 'blood-compare').write_bytes(binary)
        for mode in score.MODES:
            for i in range(5):
                with (folder / f'{mode}{i+1}.csv').open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(score.HEADER)
                    for key in sorted(score.EXPECTED):
                        b, p, n, signal, layout = key
                        blood = baseline
                        if (signal, layout) == ('nonzero', changed_layout):
                            if target and n == '256' and b == 'simd':
                                blood = target[i]
                            if (mode, b, p, n) == ('inverse', 'simd', 'f64', '992'):
                                blood = holdout[i]
                        writer.writerow([*key, blood, rust, f'{blood / rust:.6f}'])
        (folder / 'rounds.complete').write_text(
            f'00000000-0000-0000-0000-{run:012x} {hashlib.sha256(binary).hexdigest()}\n')
        return folder

    def check_cli(self, command, expected):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                code = score.main(command.split())
            except SystemExit as error:
                code = error.code
        self.assertEqual(code, expected, stderr.getvalue())
        self.assertEqual(len(stdout.getvalue().splitlines()),
                         0 if expected == 2 or '--retain' in command or '--control' in command else 641)
        return stderr.getvalue()

    def test_launch_medians_are_independent_and_require_complete_inputs(self):
        folder = self.snapshot('multi', target=[100, 300, 200, 500, 400])
        for i, rust in enumerate([200, 100, 500, 300, 400], 1):
            path = folder / f'bench.{i}.csv'
            with (folder / f'bench{i}.csv').open() as source, path.open('w') as dest:
                rows = csv.reader(source)
                writer = csv.writer(dest)
                writer.writerow(next(rows))
                for row in rows:
                    writer.writerow([*row[:6], rust, f'{int(row[5]) / rust:.6f}'])
        out = io.StringIO()
        with redirect_stdout(out):
            launches.combine(folder / 'bench')
        self.assertIn('simd,f32,256,nonzero,interleaved,300,300,1.000000\n', out.getvalue())
        self.assertIn('scalar,f64,512,nonzero,split,10000000,300,33333.333333\n', out.getvalue())
        path.write_text(path.read_text().splitlines()[0] + '\n')
        with self.assertRaises(ValueError):
            launches.combine(folder / 'bench')

    def test_control_checks_both_orders_and_binary_identity(self):
        self.snapshot('a')
        self.snapshot('b')
        self.check_cli('--control a b', 0)
        self.snapshot('a', holdout=[10_500_001] * 4 + [BASE])
        self.assertIn('a simd inverse f64 992', self.check_cli('--control a b', 1))
        b = self.snapshot('b', binary=b'other')
        self.check_cli('--control a b', 2)
        (b / 'blood-compare').write_bytes(b'build')
        self.assertIn('differs from timed build', self.check_cli('--control a b', 2))

    def test_split_gate_is_independent_of_interleaved(self):
        self.snapshot('parent')
        self.snapshot('candidate', holdout=[11_000_000] * 4 + [BASE], changed_layout='split')
        control = '--control parent candidate'
        self.assertIn('interleaved PASS', self.check_cli(control, 0))
        self.assertIn('split NOISY', self.check_cli(control + ' --layout split', 1))
        self.assertIn('992 >5% regression', self.check_cli(RETAIN + ' --layout split', 1))
        self.snapshot('candidate', target=[9_000_000] * 5, changed_layout='split')
        self.assertIn('split PASS', self.check_cli(RETAIN + ' --layout split', 0))
        self.assertIn('interleaved FAIL', self.check_cli(RETAIN, 1))
        self.check_cli('--first-place parent --layout split', 2)

    def test_pair_provenance(self):
        self.snapshot('parent')
        self.snapshot('candidate', run=2)
        self.check_cli(RETAIN, 2)
        self.check_cli('--control parent candidate', 2)
        self.snapshot('candidate')
        self.snapshot('parent2')
        self.snapshot('candidate2')
        self.check_cli(RETAIN + REPEAT, 2)
        self.snapshot('parent2', run=2)
        self.snapshot('candidate2', run=2, binary=b'other')
        self.check_cli(RETAIN + REPEAT, 2)

    def test_legacy_results_are_report_only(self):
        folder = self.snapshot('old')
        (folder / 'rounds.complete').write_text('')
        self.check_cli('old', 0)
        self.check_cli('--first-place old', 2)

    def test_first_place_mean_and_independent_suites(self):
        # 19/20 everywhere except a slow holdout and then one suite 1 ns over.
        folder = self.snapshot('test', holdout=[3 * BASE] * 5, baseline=9_500_000)
        self.assertEqual(self.check_cli('--first-place test', 0).count('PASS'), 8)
        for path in folder.glob('inverse*.csv'):
            path.write_text(path.read_text().replace('simd,f64,256,nonzero,interleaved,9500000',
                                                     'simd,f64,256,nonzero,interleaved,9500001'))
        (folder / 'rounds.complete').touch()
        self.assertEqual(self.check_cli('--first-place test', 1).count('FAIL'), 1)
        self.assertNotIn('FAIL', self.check_cli('test', 0))

    def test_first_place_max_before_rounding(self):
        for extra in (0, 1):
            self.snapshot('test', [12_600_000 + extra] * 5, rust=12_000_000)
            self.check_cli('--first-place test', extra)

    def test_retention_uses_blood_not_rust(self):
        self.snapshot('parent')
        for extra in (1, 0):
            self.snapshot('candidate', [9_500_000 + extra] * 4 + [BASE], rust=BASE // 2)
            self.check_cli(RETAIN, extra)
        self.check_cli(RETAIN + ' 480', 1)
        self.check_cli(RETAIN + ' 992', 2)

    def test_repeat_and_holdout(self):
        target = [9_000_000] * 3 + [BASE] * 2
        noise = [10_500_001] * 3 + [BASE] * 2
        self.snapshot('parent')
        self.snapshot('candidate', target)
        self.assertIn('RERUN', self.check_cli(RETAIN, 1))
        self.check_cli(RETAIN + ' --repeat parent candidate', 2)
        self.snapshot('parent2', run=2)
        self.snapshot('candidate2', target, run=2)
        self.check_cli(RETAIN + REPEAT, 0)
        self.snapshot('candidate', target, noise)
        self.assertIn('992 >5% regression (tentative', self.check_cli(RETAIN, 1))
        self.assertIn('not reproduced', self.check_cli(RETAIN + REPEAT, 0))
        self.snapshot('candidate2', target, noise, run=2)
        self.assertIn('confirmed', self.check_cli(RETAIN + REPEAT, 1))
        for extra in (0, 1):
            self.snapshot('candidate', [9_000_000] * 5, [10_500_000 + extra] * 4 + [BASE])
            self.check_cli(RETAIN, extra)

    def test_reading_marker_can_update_access_time(self):
        marker = self.snapshot('valid') / 'rounds.complete'
        os.utime(marker, ns=(1_000_000_000, marker.stat().st_mtime_ns))
        self.check_cli('valid', 0)

    def test_incomplete_stale_or_malformed(self):
        folder = self.snapshot('test')
        marker = folder / 'rounds.complete'
        identity = marker.read_text()
        marker.unlink()
        self.check_cli('test', 2)
        marker.write_text(identity)
        os.utime(marker, (1, 1))
        self.check_cli('test', 2)
        path = folder / 'inverse5.csv'
        original = path.read_text()
        for bad in (original.replace(',992,', ',999,'), original.replace(',256,', ',480,'),
                    original.replace(',10000000,', ',0,'), original.replace('1.000000', 'nan'),
                    original.rsplit('\n', 2)[0]):
            path.write_text(bad)
            marker.touch()
            self.check_cli('--first-place test', 2)
