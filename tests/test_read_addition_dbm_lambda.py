"""Exercise reporting without loading the model or requiring PyTorch."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from addition_pipeline_utils import write_csv, write_json
import read_addition_dbm_lambda as reader


class DBMReaderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "lambda_1/pca_std_rfull/dbm_seed_0"
        self.out = self.run / "eval_configs_all_example"
        write_json(self.run / "run_manifest.json", dict(
            method="dbm", seed=0, params={"dbm_regularization": 1.0}, feature_basis="pca",
            pca_mode="standardized_full", variable_layers=reader.SDAS_LAYERS))
        write_csv(self.run / "summary.csv", [
            dict(variable=v, layer=l, seed=0, dbm_lambda=1, width=int(l == 16),
                 feature_dim=128, cal_iia=.8)
            for v, layers in reader.SDAS_LAYERS.items() for l in layers])
        write_json(self.out / "settings.json", dict(
            seed=0, test_pair_mode="all", recipient_conditions=["different"],
            layer_pairs=reader.GRID, test_pairs_sha256="test", invariance_pairs_sha256="inv"))
        self.rows = []
        for c, t in reader.GRID:
            row = dict(method="dbm", C_layer=c, T_layer=t, test_pair_mode="all",
                       C_cal_iia=.8, T_cal_iia=.8, C_invariance_clean_T_wrong_to_correct_count=7)
            for v, metrics in reader.METRICS.items():
                for suffix in reader.REGIMES.values():
                    row[f"{v}_{suffix}_n_pairs"] = 100
                    for metric in metrics.values():
                        row[f"{v}_{suffix}_{metric}"] = .5
            row["C_sensitive_Y_after_C_recipient_different"] = .1
            row["C_sensitive_Y_via_T_replay_recipient_different"] = float((c, t) == (16, 18))
            self.rows.append(row)
        write_csv(self.out / "config_summary.csv", self.rows)

    def test_report(self):
        with contextlib.redirect_stdout(io.StringIO()):
            reader.main(["--root", str(self.root), "--lambdas", "1.0", "--basis", "pca"])
        folder = self.root / "addition_dbm_seed0_1_pca_std_rfull"
        with zipfile.ZipFile(str(folder) + ".zip") as archive:
            self.assertEqual(archive.read("summary.csv"), (folder / "summary.csv").read_bytes())
        rows = reader.csv_rows(folder / "summary.csv")
        self.assertEqual(len(rows), 21)
        row, = [r for r in rows if r["metric"] == "Recipient_T" and r["regime"] == "sensitive"]
        self.assertAlmostEqual(float(row["mean_pct"]), 100 / 27)
        self.assertAlmostEqual(float(row["sd_pp"]), 100 / 27**.5)
        self.assertAlmostEqual(float(row["mean_active"]), 6 / 27)
        details = reader.csv_rows(folder / "per_config.csv")
        self.assertEqual(len(details), 81)
        self.assertEqual(details[-1]["C.clean_T_wrong_to_correct_count"], "7")

    def test_missing_duplicate_and_ambiguous(self):
        for rows in [self.rows[:-1], self.rows[:-1] + self.rows[:1]]:
            write_csv(self.out / "config_summary.csv", rows)
            with self.assertRaisesRegex(ValueError, "27 distinct"):
                reader.read_run(self.run, 1., "pca_std_rfull", 0)
        write_csv(self.run / "eval_configs_all_other/config_summary.csv", self.rows)
        with self.assertRaisesRegex(ValueError, "--profile"):
            reader.read_run(self.run, 1., "pca_std_rfull", 0)
