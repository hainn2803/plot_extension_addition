"""Test the Restore reader without model weights or torch."""
import contextlib
import csv
import io
from itertools import product
from pathlib import Path
import tempfile
import unittest

import read_addition_restore as reader
from addition_pipeline_utils import write_csv, write_json


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = []
        for method, regime, (c, t) in product(reader.METHODS, reader.REGIMES, reader.GRID):
            inv = regime == "invariance"
            n = 10 if inv else 2 if (c, t) == reader.GRID[0] else 1
            k = 0 if inv or n == 1 else 2
            self.rows.append(dict(dim=32, seed=0, method=method, regime=regime, C_layer=c, T_layer=t,
                                  denominator="all" if inv else "successful_C_change",
                                  n_total=20 if regime == "sensitive" else 10,
                                  n_eligible=n, n_restored=k, restore_pct=100 * k / n))
        self.folder = self.root / "d32" / "seed_0" / "SDAS"
        self.args = ["--root", str(self.root), "--dims", "32", "--seeds", "0", "1"]

    def write_jobs(self, rows, dim=32, seed=0):
        for method in reader.METHODS:
            folder = self.root / f"d{dim}" / f"seed_{seed}" / method
            write_json(folder / "settings.json", dict(test_pairs_sha256=f"pairs-{dim}-{seed}"))
            write_csv(folder / "per_config.csv", [dict(r, dim=dim) for r in rows if r["method"] == method])

    def test_default_twelve_jobs_and_mismatched_banks(self):
        for dim in reader.DIMS:
            self.write_jobs(self.rows, dim)
        with contextlib.redirect_stdout(io.StringIO()):
            reader.main(["--root", str(self.root)])
        with (self.root / "per_config.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 972)
        with (self.root / "summary.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 36)
        write_json(self.folder / "settings.json", dict(test_pairs_sha256="wrong"))
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            reader.main(["--root", str(self.root)])
        self.assertIn("Different TEST pairs", err.getvalue())

    def test_mean_and_sd_are_averaged_over_seeds(self):
        self.write_jobs(self.rows)
        seed1 = [dict(r, seed=1, n_restored=r["n_eligible"], restore_pct=100) for r in self.rows]
        for r in seed1:
            if r["method"] == "GDAS-R" and r["regime"] != "invariance":
                r.update(n_eligible=0, n_restored=0, restore_pct=None)
        self.write_jobs(seed1, seed=1)
        with contextlib.redirect_stdout(io.StringIO()):
            reader.main(self.args)
        with (self.root / "per_config.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 486)
        with (self.root / "summary.csv").open() as stream:
            rows = {(r["method"], r["regime"]): r for r in csv.DictReader(stream)}
        self.assertEqual(len(rows), 9)
        row = rows["SDAS", "controlled"]
        self.assertAlmostEqual(float(row["mean_pct"]), (100 / 27 + 100) / 2)
        self.assertAlmostEqual(float(row["sd_pp"]), 50 / 27**.5)
        self.assertEqual(rows["GDAS-R", "sensitive"]["mean_pct"], "")
        self.assertEqual(rows["GDAS-R", "sensitive"]["valid_configs"], "27")
        self.assertEqual(float(rows["GDAS-R", "invariance"]["mean_pct"]), 50.)

    def test_incomplete_seed_and_bad_counts(self):
        self.write_jobs(self.rows)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            reader.main(self.args)
        self.assertIn("seed_1", err.getvalue())
        self.assertFalse((self.root / "summary.csv").exists())
        rows = [r for r in self.rows if r["method"] == "SDAS"]
        for bad in [rows[:-1], rows + rows[:1]]:
            write_csv(self.folder / "per_config.csv", bad)
            with self.assertRaises(ValueError):
                reader.read_method(self.folder, 32, 0, "SDAS")
        for update in (dict(n_eligible=1), dict(restore_pct=1), dict(seed=1), dict(method="GDAS-O"),
                       dict(denominator="all"),
                       dict(n_restored=1, restore_pct=50, n_eligible=2, n_total=20)):
            write_csv(self.folder / "per_config.csv", [dict(rows[0], **update)] + rows[1:])
            with self.assertRaises(ValueError):
                reader.read_method(self.folder, 32, 0, "SDAS")


if __name__ == "__main__":
    unittest.main()
