"""Regression tests for CSV-only DBM Restore reports."""

import contextlib
import csv
import io
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import read_addition_dbm_restore as reader
from addition_pipeline_utils import write_csv
from read_addition_restore import GRID, REGIMES


class DBMRestoreReportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, lam, basis, seed=0):
        folder = self.root / f"lambda_{lam:g}" / basis / f"dbm_seed_{seed}"
        rows = []
        for regime, (c, t) in product(REGIMES, GRID):
            inv = regime == "invariance"
            # Controlled has one valid pair. Sensitive adds one success
            # to every pair and therefore has a different denominator.
            n = 10 if inv else int((c, t) == GRID[0]) + int(regime == "sensitive")
            k = 5 if inv else int(regime == "sensitive")
            rows.append(dict(dbm_lambda=lam, basis=basis, seed=seed, method="dbm", C_layer=c,
                             T_layer=t, regime=regime, denominator="all" if inv else "successful_C_change",
                             n_total=20 if regime == "sensitive" else 10,
                             n_eligible=n, n_restored=k, restore_pct=100 * k / n if n else None))
        write_csv(folder / "per_config.csv", rows)
        return folder, rows

    def run_report(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            reader.main(["--root", str(self.root), *args])
        return out.getvalue()

    def read(self, name):
        with (self.root / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_csv_only_sweep(self):
        for lam, basis in product(reader.LAMBDAS, reader.BASES):
            self.write(lam, basis)
        output = self.run_report()
        self.assertIn("valid=1/27", output)
        self.assertIn("SD=N/A", output)
        self.assertEqual(len(self.read("per_config.csv")), 972)
        summary = self.read("summary.csv")
        self.assertEqual(len(summary), 36)
        for row in summary:
            self.assertIn(row["basis"], reader.BASES)
            self.assertIn(float(row["dbm_lambda"]), reader.LAMBDAS)
            if row["regime"] == "controlled":
                self.assertEqual(int(row["valid_configs"]), 1)
                self.assertEqual(float(row["mean_pct"]), 0)
                self.assertEqual(row["sd_pp"], "")
            elif row["regime"] == "sensitive":
                self.assertAlmostEqual(float(row["mean_pct"]), 100 - 50 / 27)
                self.assertAlmostEqual(float(row["sd_pp"]), 50 / 27**.5)
            else:
                self.assertEqual(float(row["mean_pct"]), 50)

    def test_subset_and_aliases(self):
        self.write(1, "pca_std_rfull", seed=1)
        self.run_report("--seed", "1", "--lambdas", "1", "1.0", "--basis", "pca", "pca_std_rfull")
        self.assertEqual(len(self.read("per_config.csv")), 81)
        rows = self.read("summary.csv")
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["basis"] == "pca_std_rfull" and r["seed"] == "1" for r in rows))

    def test_missing_or_mislabeled_runs(self):
        folder, rows = self.write(0.1, "native")
        with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            self.run_report("--lambdas", "0.1")
        self.assertIn("pca_std_rfull", errors.getvalue())
        changes = [dict(basis="sae"), dict(dbm_lambda=1), dict(seed=1), dict(method="SDAS"),
                   dict(n_restored=2), dict(restore_pct=50)]
        invalid = [rows[:-1], rows + rows[:1]]
        invalid.extend([dict(rows[0], **change)] + rows[1:] for change in changes)
        for bad in invalid:
            write_csv(folder / "per_config.csv", bad)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_report("--lambdas", "0.1", "--basis", "native")
        self.assertFalse((self.root / "summary.csv").exists())
        self.assertFalse((self.root / "per_config.csv").exists())


if __name__ == "__main__":
    unittest.main()
