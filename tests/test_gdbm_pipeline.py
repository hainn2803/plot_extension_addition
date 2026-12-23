"""Native, hybrid and PCA GDBM using the real Addition train and test paths."""

import csv
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import addition_gdbm as g
import addition_generation as generation
import addition_mask_pipeline as dbm
from addition_pipeline_utils import gradual_paths, handle_paths, read_json, write_json


class GridTest(unittest.TestCase):
    def test_default_and_shared_grid_are_read_only(self):
        with TemporaryDirectory() as tmp:
            flags = ["--baseline-root", tmp, "--result-root", tmp]
            a = g.parse_args(flags)
            self.assertEqual((a.seed, a.coef, a.epochs, a.variant), (0, 1, 20, "gdbm_r"))
            for seed in (0, 1):
                root = Path(tmp) / f"dbm_seed_{seed}"
                write_json(root / "run_manifest.json", dict(seed=seed, method="dbm", layers=[0, 1, 2]))
                rows = []
                for v, values in (("C", [.9, .89 if seed == 0 else .5, 0]), ("T", [0, .5, .8])):
                    for layer, score in enumerate(values):
                        for p in handle_paths(root, v, layer):
                            p.parent.mkdir(parents=True, exist_ok=True)
                            p.touch()
                        rows.append(dict(variable=v, layer=layer, seed=seed, cal_iia=score))
                g.write_csv(root / "summary.csv", rows)
            saved = a.native / "selected_layers_dbm.json"
            self.assertEqual(len(g.dbm_grid(a)["pairs"]), 2)
            self.assertFalse(saved.exists())
            write_json(saved, dict(method="dbm", seeds=[0], pairs=[dict(C_layer=1, T_layer=2)]))
            self.assertEqual(g.dbm_grid(a)["pairs"], [dict(C_layer=1, T_layer=2)])
            shared = g.parse_args(flags + ["--selection-seeds", "0", "1"])
            self.assertEqual(g.dbm_grid(shared)["pairs"], [dict(C_layer=0, T_layer=2)])
            self.assertEqual(read_json(saved)["pairs"][0]["C_layer"], 1)
            write_json(saved, dict(method="dbm", seeds=[0], pairs=[dict(C_layer=2, T_layer=2)]))
            with self.assertRaisesRegex(ValueError, "C < T"):
                g.dbm_grid(a)


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("GDBM integration requires PyTorch")
        from test_mask_pipeline import TinyAddition, DigitTokenizer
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
        sys.modules["addition_neural_network"] = SimpleNamespace(
            load_gemma_model=lambda device: (TinyAddition().eval(), DigitTokenizer()))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.base = self.data / "dbm"
        self.out = self.data / "results"
        self.pools = generation.split_problem_pool(generation.build_problem_pool(), seed=0)
        for split, seed in [("train", 11), ("validation", 23)]:
            self.make_data(split, seed)
        self.dbm = ["--methods", "dbm", "--seeds", "0", "--layers", "0:2", "--device", "cpu",
                    "--epochs", "1", "--data-dir", tmp.name, "--result-root", str(self.base),
                    "--cache-dir", str(self.base / "cache/dbm_seed_0/filtered"),
                    "--invariance-cache", str(self.base / "inv"), "--generation-cap", "2",
                    "--invariance-size", "4"]
        self.opts = ["--baseline-root", str(self.base), "--result-root", str(self.out),
                     "--data-dir", tmp.name, "--device", "cpu", "--epochs", "2",
                     "--invariance-size", "4"]

    def make_data(self, split, seed):
        pairs = generation.build_rows(self.pools[split], 32, seed, split, repeats_per_base=1)
        generation.write_jsonl(pairs, self.data / f"{split}.jsonl")

    def test_complete_runs_and_portable_resume(self):
        import torch
        for basis in ([], ["--feature-basis", "pca", "--pca-rank", "1"]):
            dbm.main(self.dbm + basis + ["--stage", "train"])
        dbm.main(self.dbm + ["--stage", "select"])
        native = self.base / "dbm_seed_0"
        jobs = []
        for basis in ("native", "hybrid", "pca"):
            for variant, coef in (("gdbm_r", "1"), ("gdbm_o", "2")):
                opts = self.opts + ["--variant", variant, "--coef", coef, "--feature-basis", basis]
                if basis != "native":
                    opts += ["--pca-rank", "1"]
                a = g.parse_args(opts)
                jobs.append((opts, a))
                g.main(opts + ["--check"])
                self.assertFalse(a.root.exists())
                g.main(opts + ["--stage", "train"])
                cfile, ro = gradual_paths(a.root, 0, 1)
                ck = torch.load(cfile, weights_only=False)
                self.assertEqual((ck["T_layer"], ck["layer"], ck["method"]), (1, 0, variant))
                self.assertEqual(ck["mask_logits"].numel(), 8 if basis == "native" else 1)
                self.assertEqual(ck["lambda_med"], 0. if variant == "gdbm_r" else 2.)
                self.assertEqual(len(ck["history"]), 2)
                self.assertTrue(ro.is_file())
                for src, dst in zip(handle_paths(a.t_root, "T", 1), handle_paths(a.root, "T", 1)):
                    self.assertEqual(src.read_bytes(), dst.read_bytes())
                with (a.root / "summary.csv").open() as f:
                    row, = csv.DictReader(f)
                    self.assertEqual((row["C_basis"], row["T_basis"]), (a.c_basis, a.t_basis))
        self.assertEqual(len({a.root for _, a in jobs}), 6)
        self.assertFalse(list(self.out.rglob("metrics.json")))
        self.assertFalse((self.data / "test.jsonl").exists())
        self.make_data("test", 37)
        dbm.main(self.dbm + ["--stage", "eval"])
        baseline = read_json(next(native.glob("eval_configs_all_*/T_L1__C_L0/metrics.json")))
        before = {p: p.stat().st_mtime_ns for p in self.base.rglob("*") if p.is_file()}
        with patch("addition_gdbm_training.train_gdbm", side_effect=AssertionError("retrained C")):
            for opts, a in jobs:
                g.main(opts)
                path, = a.root.glob("eval_configs_all_*/T_L1__C_L0/metrics.json")
                actual = read_json(path)
                self.assertEqual(actual["method"], a.variant)
                self.assertEqual(actual["signature"]["profile_sha256"], baseline["signature"]["profile_sha256"])
                self.assertEqual(actual["invariance_recipient_schedule_sha256"],
                                 baseline["invariance_recipient_schedule_sha256"])
                if a.t_basis == "native":
                    self.assertEqual(actual["metrics"]["T"], baseline["metrics"]["T"])
                for regime in ("C_only", "C_sensitive", "C_invariance"):
                    for metric in ("Y_after_C", "T_after_C", "C_after_C", "Joint_C_T_Y_after_C",
                                   "Y_via_T_replay", "Y_restored_via_T"):
                        self.assertIn(metric, actual["metrics"]["C"][regime])
                    recipient = actual["recipient"]["C"][regime]
                    self.assertIn("Y_via_T_replay_recipient_different", recipient)
                    self.assertFalse(any(key.endswith("_same") for key in recipient))
                self.assertTrue((path.parent.parent / "all_config_metrics.csv").exists())
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.base.rglob("*") if p.is_file()})
        self.base.rename(self.data / "archived")
        with patch("addition_eval_all.evaluate", side_effect=AssertionError("recomputed")):
            g.main(jobs[0][0] + ["--stage", "eval"])
        root = jobs[0][1].root
        # Even with the right T, reject swapping C artifacts between experiments.
        meta = gradual_paths(root, 0, 1)[0].parent / "train_signature.json"
        previous = read_json(meta)
        write_json(meta, dict(previous, run_sha256="different coefficients"))
        with self.assertRaisesRegex(RuntimeError, "training signature"):
            g.main(jobs[0][0] + ["--stage", "eval", "--force"])
        write_json(meta, previous)
        t_path, _ = handle_paths(root, "T", 1)
        t_path.write_bytes(b"changed T")
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            g.main(jobs[0][0] + ["--stage", "eval"])

    def test_unselected_baseline_and_stale_run(self):
        dbm.main(self.dbm + ["--stage", "train"])
        g.main(self.opts + ["--stage", "train"])
        self.assertFalse((self.base / "dbm_seed_0/selected_layers_dbm.json").exists())
        with self.assertRaisesRegex(ValueError, "Changed GDBM"):
            g.main(self.opts + ["--stage", "train", "--epochs", "3"])
        with self.assertRaises(FileNotFoundError):
            g.main(self.opts + ["--feature-basis", "pca", "--check"])
        plan = g.parse_args(self.opts).root / "selected_layers_gdbm_r.json"
        write_json(plan, dict(read_json(plan), pairs=[]))
        with self.assertRaisesRegex(ValueError, "Changed GDBM evaluation grid"):
            g.main(self.opts + ["--stage", "eval"])
