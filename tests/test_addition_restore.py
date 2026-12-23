"""Check conditional C -> T scoring, original invariance and the full Slurm grid."""

import csv
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import addition_eval_restore as restore
import addition_generation as gen
from addition_pipeline_utils import file_hash, handle_paths, read_json, write_json


class RestoreTest(unittest.TestCase):
    def test_eligibility(self):
        # Only example 0 has a correct clean answer AND a correct changing swap.
        for name in ("C_only", "C_T"):
            self.assertEqual(restore.eligible_indices(
                name, [34] * 6, [44, 44, 44, 44, 34, 44],
                [34, 34, 34, 35, 34, 34], [44, 34, 45, 44, 34, None]), [0])
        self.assertEqual(restore.eligible_indices("C_invariance", [34, 45], [34, 45], None, None), [0, 1])

    def test_pool_by_eligible_counts(self):
        def group(n, k):
            return dict(n_total=5, eligible_indices=list(range(n)), n_restored=k)
        f = {"C_only": group(2, 1), "C_T": group(3, 3), "C_invariance": group(5, 4)}
        ctrl, sens, inv = restore.regime_rows(f)
        self.assertEqual([r["restore_pct"] for r in (ctrl, sens, inv)], [50, 80, 80])
        f["C_only"] = group(0, 0)
        ctrl, sens, _ = restore.regime_rows(f)
        self.assertIsNone(ctrl["restore_pct"])
        self.assertEqual(sens["restore_pct"], 100)

    def test_twelve_independent_jobs(self):
        repo = Path(__file__).resolve().parents[1]
        script = repo / "eval_addition_restore.slurm"
        self.assertIn("#SBATCH --time=01:00:00", script.read_text())
        self.assertNotIn("#SBATCH --array", script.read_text())
        with TemporaryDirectory() as tmp:
            for name in ("module", "conda", "python3", "sbatch"):
                path = Path(tmp) / name
                path.write_text("#!/bin/sh\n" + ('echo "$@"' if name in ("python3", "sbatch") else "exit 0"))
                path.chmod(0o755)
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"], SLURM_SUBMIT_DIR=tmp)
            jobs = subprocess.check_output(["bash", str(repo / "submit_addition_restore.sh")],
                                           env=env, text=True).splitlines()
            calls = []
            for line in jobs:
                if not line.startswith("--job-name"):
                    continue
                _, worker, method, dim = line.split()
                self.assertEqual(worker, script.name)
                cmd = subprocess.check_output(["bash", str(script), method, dim], env=env, text=True).split()
                self.assertEqual(cmd[:2], ["-u", "addition_eval_restore.py"])
                args = restore.parse_args(cmd[2:])
                self.assertEqual(args.seed, 0)
                self.assertEqual(args.out, Path(f"results_addition_restore/d{dim}/seed_0/{method}"))
                calls.append((args.dim, args.method))
            self.assertCountEqual(calls, product((32, 64, 128, 256), ("SDAS", "GDAS-R", "GDAS-O")))

    def test_tiny_model(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional for the CPU bookkeeping tests")
        from test_mask_pipeline import DigitTokenizer, TinyAddition

        with TemporaryDirectory() as tmp, patch.dict(sys.modules):
            sys.modules["addition_neural_network"] = SimpleNamespace(load_gemma_model=None)
            from addition_data_load import build_c_only_pair, build_c_t_pair
            root = Path(tmp)
            run = root / "sdas_seed_0"
            # 14+20=34, 17+17=34 and 17+27=44. Both C interventions target 44.
            raw = gen.build_row(*(gen.get_variables(a, b) for a, b in
                                  [(14, 20), (17, 17), (24, 20), (17, 27)]), "test", 0)
            predictions = {gen.make_prompt(a, b): {"prediction": a + b}
                           for a, b in [(14, 20), (17, 17), (24, 20), (17, 27)]}
            inv = dict(pair_type="C_invariance", base_input=gen.make_prompt(14, 20),
                       source_input=gen.make_prompt(24, 20), base_C=0, source_C=0,
                       base_Y=34, source_Y=44, Y_after_C_intervene=34, T_after_C_intervene=3)
            banks = dict(C_only=[build_c_only_pair(raw, predictions)],
                         C_T=[build_c_t_pair(raw, predictions)], C_invariance=[inv])
            profile = run / "eval_configs_all_example"
            write_json(profile / "test_pairs.json", banks)
            write_json(profile / "settings.json", dict(seed=0, test_pairs_sha256=restore.json_digest(banks)))
            write_json(root / "fixed_selection.json", dict(pairs=[dict(C_layer=0, T_layer=1)]))
            for v, layer, coord in [("C", 0, 0), ("T", 1, 4)]:
                path = handle_paths(run, v, layer)[0]
                path.parent.mkdir(parents=True)
                torch.save(dict(variable=v, layer=layer, subspace_dim=1, method="standard", seed=0,
                                lambda_med=0, lambda_readout=0, basis=torch.eye(8)[:, coord:coord+1],
                                metric_version="free_autoregressive_numeric_v2"), path)
            opts = ["--method", "SDAS", "--dim", "1", "--result-root", tmp,
                    "--invariance-size", "1", "--output-dir", str(root / "out"), "--generation-cap", "2"]
            loaded = TinyAddition().eval(), DigitTokenizer()
            restore.main(opts, loaded=loaded)
            out = root / "out/d1/seed_0"
            with (out / "SDAS" / "per_config.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["n_eligible"] for r in rows], ["1", "2", "1"])
            self.assertEqual([float(r["restore_pct"]) for r in rows], [100, 100, 100])
            with patch.object(loaded[0].model, "forward", side_effect=AssertionError("resume reran")):
                restore.main(opts, loaded=loaded)
            profile_hash = file_hash(profile / "test_pairs.json")
            c = handle_paths(run, "C", 0)[0]
            cp = torch.load(c, weights_only=False)
            cp["basis"] = torch.eye(8)[:, 2:3]  # no change to the answer
            torch.save(cp, c)
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                restore.main(opts, loaded=loaded)
            restore.main(opts + ["--force"], loaded=loaded)
            data = read_json(out / "SDAS/T_L1__C_L0.json")["families"]
            self.assertEqual(data["C_only"]["eligible_indices"], [])
            self.assertEqual(data["C_invariance"]["n_restored"], 1)
            self.assertEqual(file_hash(profile / "test_pairs.json"), profile_hash)


if __name__ == "__main__":
    unittest.main()
