"""Audit the comparison archive without building any sorter."""
import csv
import itertools
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import compare
else:
    import compare


class ComparisonTest(unittest.TestCase):
    directory = Path(__file__).resolve().parent / 'comparison'

    def test_archive(self):
        data = compare.load(self.directory)
        self.assertEqual(list(data), ['scalar', 'sse2', 'sse4_2', 'avx', 'avx2',
                                      'avx512f', 'avx512dq_vl', 'skylake_avx512'])
        for target, stats in data.items():
            self.assertEqual('intel' in stats, compare.builds[target][1] != 'none')

    def setUp(self):
        with (self.directory / 'avx2.csv').open(newline='') as f:
            self.rows = list(csv.reader(f))

    def summarize(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.csv'
            with path.open('w', newline='') as out:
                csv.writer(out).writerows(rows)
            return compare.summarize(path, 'avx2')

    def test_paired_ratio(self):
        # The paired median is 2. Dividing the two medians would give 4.
        pairs = itertools.cycle([(10, 20), (20, 80), (100, 100)])
        for row, (four, other) in zip(self.rows[1:], pairs):
            row[5:7] = str(four), str(other)
        self.assertAlmostEqual(self.summarize(self.rows)['std_sort']['all'], 2.0)

    def test_missing_case_or_round(self):
        for missing in (1, compare.rounds):
            with self.assertRaises(ValueError):
                self.summarize(self.rows[:-missing])

    def test_unbalanced_predecessors(self):
        # Cyclic shifts balance positions, but each sorter follows only one other.
        for row in self.rows[1:]:
            row[4] = ''.join(str((i + int(row[3])) % 8) for i in range(8))
        with self.assertRaisesRegex(ValueError, 'predecessors'):
            self.summarize(self.rows)

    def test_zero_duration(self):
        self.rows[1][5] = '0'
        with self.assertRaisesRegex(ValueError, 'invalid sample'):
            self.summarize(self.rows)


if __name__ == '__main__':
    unittest.main()
