"""Exercise Addition GDBM submission and worker arguments without Slurm or a GPU."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class GDBMLauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "calls"
        self.env = dict(os.environ, PATH=tmp.name + os.pathsep + os.environ["PATH"],
                        SLURM_SUBMIT_DIR=tmp.name, FAIL_PREFLIGHT="")
        for name in ("submit_gdbm.sh", "run_gdbm.slurm"):
            shutil.copy(Path(__file__).resolve().parents[1] / name, self.root)
        for name in ("module", "conda", "python3", "sbatch"):
            path = self.root / name
            body = "#!/bin/bash\nexit 0\n"
            if name in ("python3", "sbatch"):
                body = f"#!{sys.executable}\n" + """
import json, os, sys
with open('calls', 'a') as out:
    print(json.dumps([os.path.basename(sys.argv[0]), *sys.argv[1:]]), file=out)
if '--check' in sys.argv and os.environ['FAIL_PREFLIGHT'] == sys.argv[sys.argv.index('--seed')+1]:
    sys.exit(1)
"""
            path.write_text(body)
            path.chmod(0o755)

    def shell(self, *args):
        return subprocess.run(["bash", *args], cwd=self.root, env=self.env,
                              capture_output=True, text=True)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_grid_and_worker(self):
        for opts, seeds, coefs, basis, extra in [
            ([], [0], [1], "native", []),
            (["0", "both", "hybrid", "--pca-rank", "128"], [0], [1, 2], "hybrid",
             ["--pca-rank", "128"]),
            (["both", "both", "pca", "--baseline-root", "my data"], [0, 1], [1, 2], "pca",
             ["--selection-seeds", "0", "1", "--baseline-root", "my data"]),
            (["both", "2", "--selection=custom.json"], [0, 1], [2], "native",
             ["--selection=custom.json"]),
            (["both", "--selection-seeds", "1", "0"], [0, 1], [1], "native",
             ["--selection-seeds", "1", "0"]),
        ]:
            with self.subTest(opts=opts):
                self.log.unlink(missing_ok=True)
                result = self.shell("submit_gdbm.sh", *opts)
                self.assertEqual(result.returncode, 0, result.stderr)
                jobs = [["--variant", var, "--seed", str(s), "--coef", str(w),
                         "--feature-basis", basis, "--epochs", "20", *extra]
                        for s in seeds for w in coefs for var in ("gdbm_r", "gdbm_o")]
                calls = self.calls()
                self.assertEqual(calls[:len(jobs)], [
                    ["python3", "addition_gdbm.py", *job, "--check"] for job in jobs])
                submitted = calls[len(jobs):]
                self.assertEqual(len({cmd[1] for cmd in submitted}), len(jobs))
                self.assertEqual([[cmd[0], *cmd[2:]] for cmd in submitted],
                                 [["sbatch", "run_gdbm.slurm", *job] for job in jobs])
                # Execute a submitted worker with the same fake environment.
                result = self.shell(*submitted[-1][2:])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.calls()[-1], ["python3", "-u", "addition_gdbm.py", *jobs[-1]])

    def test_invalid_or_failed_preflight_never_submits(self):
        for opts in [("3",), ("1", "3"), ("0", "1", "unknown"), ("--check",),
                     ("--variant=gdbm_o",), ("0", "--seed", "1"), ("--coef", "2"),
                     ("--epochs=10",), ("--feature-basis", "pca")]:
            with self.subTest(opts=opts):
                self.assertNotEqual(self.shell("submit_gdbm.sh", *opts).returncode, 0)
                self.assertFalse(self.log.exists())
        self.env["FAIL_PREFLIGHT"] = "1"
        self.assertNotEqual(self.shell("submit_gdbm.sh", "both").returncode, 0)
        self.assertEqual([cmd[0] for cmd in self.calls()], ["python3"] * 3)
