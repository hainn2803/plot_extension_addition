"""Dependency-free CAL tests. The selection step should not even import the LM."""

from tempfile import TemporaryDirectory
import unittest

from addition_mask_pipeline import parse_args, run_dir, select_layers
from addition_pipeline_utils import handle_paths, read_json, write_csv, write_json


class MaskSelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = parse_args(["--result-root", tmp.name, "--stage", "select",
                                "--seeds", "0", "3", "--threshold-pct", "3"])
        for seed in self.args.seeds:
            root = run_dir(self.args, "plot", seed)
            write_json(root / "run_manifest.json",
                       dict(seed=seed, method="plot", layers=[0, 1, 2], params={"plot_layer_top_k": 6}))
            write_json(root / "coarse_layers.json", dict(
                layers=[0, 1, 2], shortlist={"C": [0, 1, 2], "T": [0, 1, 2]}))
            # Layer 1 wins for C on seed 0 only. T layer 1 sits on the cutoff.
            scores = {"C": [0.9, 1.0 if seed == 0 else 0.6, 0.2], "T": [0.2, 0.87, 0.9]}
            rows = []
            for var, values in scores.items():
                for layer, score in enumerate(values):
                    rows.append(dict(variable=var, layer=layer, seed=seed,
                                     cal_iia=score, readout_cal_acc=1-score))
                    for path in handle_paths(root, var, layer):
                        path.parent.mkdir(exist_ok=True, parents=True)
                        path.touch()
            write_csv(root / "summary.csv", rows)
        self.root = root
        self.rows = rows

    def test_mean_across_seeds_and_separate_variables(self):
        result = select_layers(self.args, "plot")
        self.assertEqual(result["layers"], {"C": [0], "T": [1, 2]})
        self.assertEqual(result["pairs"], [{"C_layer": 0, "T_layer": t} for t in (1, 2)])
        for seed in self.args.seeds:
            path = run_dir(self.args, "plot", seed) / "selected_layers_plot.json"
            self.assertEqual(read_json(path), result)

    def test_only_common_variable_specific_shortlists_contribute(self):
        for seed in self.args.seeds:
            root = run_dir(self.args, "plot", seed)
            manifest = root / "run_manifest.json"
            write_json(manifest, dict(read_json(manifest), params={"plot_layer_top_k": 2}))
            chosen = {"C": [0, 1 if seed == 0 else 2], "T": [1, 2]}
            write_json(root / "coarse_layers.json", dict(layers=[0, 1, 2], shortlist=chosen))
            write_csv(root / "summary.csv", [
                dict(row, seed=seed, cal_iia=1.0 if row["layer"] == 1 else 0.9)
                for row in self.rows if row["layer"] in chosen[row["variable"]]])
        result = select_layers(self.args, "plot")
        self.assertEqual(result["common_shortlist"], {"C": [0], "T": [1, 2]})
        self.assertEqual(result["pairs"], [{"C_layer": 0, "T_layer": 1}])

    def test_no_partial_or_duplicate_sweeps(self):
        for bad in (self.rows[:-1], self.rows + self.rows[:1]):
            write_csv(self.root / "summary.csv", bad)
            with self.assertRaises(ValueError):
                select_layers(self.args, "plot")

    def test_different_training_data_rejected(self):
        path = self.root / "run_manifest.json"
        write_json(path, dict(read_json(path), data="other"))
        with self.assertRaisesRegex(ValueError, "Cannot pool"):
            select_layers(self.args, "plot")

    def test_invalid_order_does_not_fall_back_to_test(self):
        for seed in self.args.seeds:
            rows = [dict(row, seed=seed, cal_iia=float(row["layer"] == 1))
                    for row in self.rows]
            write_csv(run_dir(self.args, "plot", seed) / "summary.csv", rows)
        with self.assertRaisesRegex(ValueError, "no C<T"):
            select_layers(self.args, "plot")
