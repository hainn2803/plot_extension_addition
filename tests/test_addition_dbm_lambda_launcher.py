"""Test all Addition DBM Slurm entry points without a scheduler or GPU."""

import itertools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class DBMLambdaLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, PATH=tmp.name + os.pathsep + os.environ["PATH"],
                        SLURM_SUBMIT_DIR=tmp.name)
        repo = Path(__file__).resolve().parents[1]
        self.script = "submit_addition_dbm_lambda.sh"
        shutil.copy(repo / self.script, self.root)
        shutil.copytree(repo / "dbm_lambda", self.root / "dbm_lambda")
        for cmd, body in (("sbatch", 'echo "$@" >> jobs'), ("module", ":"), ("conda", ":"),
                          ("python", 'printf "%s\\n" "$@"')):
            path = self.root / cmd
            path.write_text("#!/bin/bash\n" + body + "\n")
            path.chmod(0o755)

    def shell(self, *args, check=True):
        return subprocess.run(["bash", *args], cwd=self.root, env=self.env, check=check,
                              capture_output=True, text=True)

    def test_all_jobs(self):
        filtered = self.root / "addition_filtered_cache"
        filtered.mkdir()
        (filtered / "manifest.json").write_text("{}")
        self.shell(self.script)
        jobs = (self.root / "jobs").read_text().splitlines()
        expected = {f"dbm_lambda/{basis}_lambda_{lam}.sbatch": (lam, basis)
                    for lam, basis in itertools.product(("0.1", "1", "5", "10"), ("native", "pca", "sae"))}
        self.assertCountEqual(jobs, list(expected))
        seen = set()
        for script in jobs:
            lam, basis = expected[script]
            content = (self.root / script).read_text()
            self.assertIn("#SBATCH --gres=gpu:1", content)
            self.assertNotIn("--array", content)
            self.assertNotIn("--dependency", content)
            args = self.shell(script).stdout.splitlines()
            root = f"results_addition_dbm_lambda/lambda_{lam}"
            cache = f"{root}/cache/{basis}_seed_0"
            self.assertEqual(args, [
                "-u", "addition_mask_pipeline.py", "--stage", "all", "--methods", "dbm",
                "--seeds", "0", "--sdas27", "--feature-basis", basis,
                "--dbm-regularization", lam, "--epochs", "10", "--result-root", root,
                "--cache-dir", cache + "/filtered", "--invariance-cache", cache + "/invariance"])
            manifest = self.root / cache / "filtered" / "manifest.json"
            self.assertEqual(manifest.read_text(), "{}")
            self.assertFalse(manifest.samefile(filtered / "manifest.json"))
            seen.add(manifest.resolve())
        self.assertEqual(len(seen), 12)

    def test_single_job_and_invalid_input(self):
        for args in (("100",), ("5", "invalid"), ("1", "native", "extra")):
            self.assertNotEqual(self.shell(self.script, *args, check=False).returncode, 0)
        self.assertFalse((self.root / "jobs").exists())
        self.shell(self.script, "1.0", "pca")
        script = (self.root / "jobs").read_text().strip()
        self.assertEqual(script, "dbm_lambda/pca_lambda_1.sbatch")
        self.assertIn("--sdas27", self.shell(script).stdout)
