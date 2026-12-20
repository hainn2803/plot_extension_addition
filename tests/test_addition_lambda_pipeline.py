"""Exercise all 27 fixed SDAS pairs with the real DBM and IF pipeline on CPU."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import addition_generation as generation
from addition_pipeline_utils import handle_paths, read_json
try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Addition lambda integration requires PyTorch")

from test_mask_pipeline import DigitTokenizer, TinyAddition


class FixedGridPcaTest(unittest.TestCase):
    def test_standardizes_train_columns_and_keeps_centered_shape_limit(self):
        from addition_pca import fit_dbm_pca
        states = torch.tensor([[1., 300., 1., 7., 2.], [0., 200., 1., 7., 3.],
                               [0., 400., 2., 7., 3.], [2., 100., 0., 7., 5.]])
        bank = {f"{side}_{field}": None for side in ("base", "source")
                for field in ("input_ids", "attention_mask", "positions")}
        with patch("addition_pca.collect_layer_states", side_effect=states.chunk(2)):
            u = fit_dbm_pca(None, bank, 16, 2)
        self.assertEqual(u.shape, (5, 3))
        normalized = (states - states.mean(0)) / states.std(0).clamp_min(1e-6)
        cov = normalized.T @ normalized
        eigenvalues = torch.linalg.eigvalsh(cov).flip(0)[:3]
        torch.testing.assert_close(u.T @ u, torch.eye(3))
        torch.testing.assert_close(u.T @ cov @ u, torch.diag(eigenvalues))


class GridBlocks(torch.nn.Module):
    """Expose all SDAS sites and deliberately make late C interventions ineffective."""

    def __init__(self, arithmetic):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(26))
        # Carry is consumed between L21 and L22. At L22, C_only donors
        # already have the base tens digit and swapping C cannot work.
        self.arithmetic = arithmetic
        arithmetic.layers = torch.nn.ModuleList([
            torch.nn.Sequential(*self.layers[:22]),
            torch.nn.Sequential(*self.layers[22:]),
        ])

    def forward(self, *args, **kwargs):
        return self.arithmetic(*args, **kwargs)


class LambdaPipelineTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        previous = {k: v for k, v in sys.modules.items() if k.startswith("addition_")}

        def clear():
            for name in list(sys.modules):
                if name.startswith("addition_"):
                    del sys.modules[name]

        self.addCleanup(sys.modules.update, previous)
        self.addCleanup(clear)
        clear()
        model = TinyAddition()
        model.model = GridBlocks(model.model)
        sys.modules["addition_neural_network"] = SimpleNamespace(
            load_gemma_model=lambda device: (model.eval(), DigitTokenizer()))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        pools = generation.split_problem_pool(generation.build_problem_pool(), seed=0)
        for split, seed in (("train", 11), ("validation", 23), ("test", 37)):
            rows = generation.build_rows(pools[split], 32, seed, split, repeats_per_base=1)
            generation.write_jsonl(rows, self.root / f"{split}.jsonl")

    def test_native(self):
        self.check_basis("native", 8)

    def test_pca(self):
        self.check_basis("pca", 8)

    def test_sae(self):
        from addition_sae import _JumpReLU
        w = torch.cat([torch.eye(8), -torch.eye(8)])
        sae = _JumpReLU(dict(W_enc=w.T, W_dec=w, b_enc=torch.zeros(16),
                             b_dec=torch.zeros(8), threshold=torch.zeros(16)))
        with patch("addition_sae.load_sae", return_value=sae):
            self.check_basis("sae", 16)

    def check_basis(self, basis, features):
        import addition_mask_pipeline as pipeline
        import addition_mask_training as training

        argv = ["--methods", "dbm", "--stage", "all", "--sdas27", "--seeds", "0",
                "--dbm-regularization", "0.1", "--feature-basis", basis, "--device", "cpu",
                "--epochs", "1", "--generation-cap", "2", "--invariance-size", "4",
                "--data-dir", str(self.root), "--result-root", str(self.root / "lambda_0.1"),
                "--cache-dir", str(self.root / "cache"), "--invariance-cache", str(self.root / "inv")]
        with patch.object(training, "train_dbm", wraps=training.train_dbm) as fit:
            pipeline.main(argv)
            self.assertEqual(fit.call_count, 13)
            for call in fit.call_args_list:
                self.assertEqual(call.kwargs["regularization_coefficient"], .1)
        run = pipeline.run_dir(pipeline.parse_args(argv), "dbm", 0)
        with self.assertRaisesRegex(ValueError, "lambda"):
            pipeline.calibration_selection(pipeline.parse_args(argv + ["--dbm-regularization", "10"]), "dbm")
        expected = [(c, t) for t in range(18, 24) for c in range(16, 23) if c < t]
        selection = read_json(run / "selected_layers_dbm.json")
        self.assertEqual([(p["C_layer"], p["T_layer"]) for p in selection["pairs"]], expected)
        with (run / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertCountEqual([(r["variable"], int(r["layer"])) for r in rows],
                              [("C", c) for c in range(16, 23)] + [("T", t) for t in range(18, 24)])
        for row in rows:
            var, layer = row["variable"], int(row["layer"])
            self.assertEqual(float(row["dbm_lambda"]), .1)
            self.assertEqual(int(row["feature_dim"]), features)
            handle, probe = handle_paths(run, var, layer)
            ckpt = torch.load(handle, map_location="cpu", weights_only=False)
            readout = torch.load(probe, map_location="cpu", weights_only=False)
            width = int(row["width"])
            self.assertEqual(ckpt["feature_basis"], basis)
            self.assertEqual(ckpt["mask_logits"].numel(), features)
            self.assertEqual(int((ckpt["mask_logits"] > 0).sum()), width)
            self.assertEqual(readout[f"W_{var}"].shape[1], max(1, width))
            if var == "C" and layer == 22:
                self.assertEqual(float(row["cal_iia"]), 0.)
                self.assertEqual(width, 0)
        out, = run.glob("eval_configs_all_*")
        self.assertEqual(len(list(out.glob("*/metrics.json"))), 27)
        for c, t in expected:
            result = read_json(out / f"T_L{t}__C_L{c}" / "metrics.json")
            for var in ("C", "T"):
                for mode, n in (("only", 32), ("sensitive", 64), ("invariance", 4)):
                    family = f"{var}_{mode}"
                    self.assertEqual(result["pair_counts"][family], n)
                    scores = result["metrics"][var][family]
                    self.assertIn(f"Y_after_{var}", scores)
                    self.assertIn(f"T_after_{var}", scores)
                    self.assertIn("Joint_C_T_Y_after_C" if var == "C" else "Joint_T_Y_after_T", scores)
                    if var == "C":
                        for key in ("C_after_C", "Y_via_T_replay", "Y_restored_via_T"):
                            self.assertIn(key, scores)
                    transfers = result["recipient"][var][family]
                    self.assertIn("Y_via_T_replay_recipient_different", transfers)
                    self.assertFalse(any(k.endswith("_same") for k in transfers))
            if basis != "pca" and c == 16 and t == 23:
                self.assertEqual(result["metrics"]["C"]["C_only"]["Y_via_T_replay"], 1.)
                self.assertEqual(result["metrics"]["C"]["C_only"]["Y_restored_via_T"], 1.)
        with patch.object(training, "train_dbm", side_effect=AssertionError("retrained")), \
                patch("addition_eval_all.evaluate", side_effect=AssertionError("reevaluated")):
            pipeline.main(argv)

        # Reuse the real DBM checkpoints and the saved TEST bank, with no probes
        # or training required for the conditional restoration measurement.
        import addition_eval_dbm_restore as restore
        from read_addition_restore import read_records

        opts = ["--lambda", "0.1", "--basis", basis, "--seed", "0",
                "--result-root", str(self.root), "--output-dir", str(self.root / "restore"),
                "--generation-cap", "2", "--device", "cpu"]
        with patch.object(training, "train_dbm", side_effect=AssertionError("retrained")), \
                patch("addition_eval_all.evaluate", side_effect=AssertionError("full evaluation ran")):
            restore.main(opts)
        folder = self.root / "restore" / run.relative_to(self.root)
        rows = read_records(folder, seed=0, method="dbm", dbm_lambda=.1, basis=run.parent.name)
        self.assertEqual(len(rows), 81)
        for row in rows:
            c, t = row["C_layer"], row["T_layer"]
            scores = read_json(out / f"T_L{t}__C_L{c}" / "metrics.json")["metrics"]["C"]
            if row["regime"] == "invariance":
                self.assertEqual(row["n_eligible"], 4)
                self.assertEqual(row["restore_pct"], 100 * scores["C_invariance"]["Y_restored_via_T"])
            else:
                # This model answers every clean input correctly, so eligibility
                # on changing pairs coincides with correct direct C interventions.
                family, n = ("C_only", 32) if row["regime"] == "controlled" else ("C_sensitive", 64)
                self.assertEqual(row["n_total"], n)
                self.assertEqual(row["n_eligible"], round(n * scores[family]["Y_after_C"]))
                if c == 22:
                    self.assertEqual(row["n_eligible"], 0)
                    self.assertIsNone(row["restore_pct"])
                if basis != "pca" and (c, t) == (16, 23):
                    self.assertEqual(row["restore_pct"], 100.)
        self.assertEqual(len(list(folder.glob("T_L*__C_L*.json"))), 27)
        with patch.object(GridBlocks, "forward", side_effect=AssertionError("cached job reran")):
            restore.main(opts)
