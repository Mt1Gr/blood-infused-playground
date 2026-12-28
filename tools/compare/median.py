"""Combine five independent checker outputs without pooling individual trials."""
import csv
import sys
from pathlib import Path
from statistics import median

from score import EXPECTED, HEADER, read_timings


def combine(prefix):
    samples = {key: [] for key in EXPECTED}
    for launch in range(1, 6):
        for key, timing in read_timings(Path(f'{prefix}.{launch}.csv')):
            samples[key].append(timing)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(HEADER)
    for key, values in sorted(samples.items()):
        blood, rust = map(median, zip(*values))
        writer.writerow([*key, blood, rust, f'{blood / rust:.6f}'])


if __name__ == '__main__':
    combine(sys.argv[1])
