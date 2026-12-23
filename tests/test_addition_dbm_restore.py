"""Exercise the DBM Restore preflight and bank choice without Gemma or Torch."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import addition_eval_dbm_restore as restore
from addition_pipeline_utils import handle_paths, write_json


class DBMRestoreTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.opts = ["--result-root", str(root / "results_addition_dbm_lambda"),
                     "--output-dir", str(root / "results_addition_dbm_restore"),
                     "--basis", "pca", "--lambda", "1.0"]
        with patch.dict(os.environ, ADDITION_RESTORE_TEST_PAIRS=""):
            self.args = restore.parse_args(self.opts)
        self.bank = root / "results_addition_restore/d64/seed_0/SDAS/test_pairs.json"
        self.fallback = self.args.result_root / "lambda_0.1/native/dbm_seed_0/eval_configs_all_a/test_pairs.json"
        self.data = {k: [{"pair_type": k}] for k in restore.FAMILIES}
        write_json(self.fallback, self.data)

    def test_shared_pairs_and_resume(self):
        a = self.args
        self.assertEqual(a.run.relative_to(a.result_root), Path("lambda_1/pca_std_rfull/dbm_seed_0"))
        self.assertEqual(restore.test_bank_path(a), self.fallback)
        write_json(self.bank, self.data)
        self.assertEqual(restore.test_bank_path(a), self.bank)
        a.test_pairs = self.fallback
        self.assertEqual(restore.test_bank_path(a), self.fallback)
        write_json(a.out / "test_pairs.json", self.data)
        self.assertEqual(restore.test_bank_path(a), a.out / "test_pairs.json")
        a.force = True
        self.assertEqual(restore.test_bank_path(a), self.fallback)

    def test_preflight_needs_all_thirteen_handles_and_three_families(self):
        a = self.args
        with self.assertRaisesRegex(FileNotFoundError, "C_L16"):
            restore.inputs(a)
        for var, layers in restore.SDAS_LAYERS.items():
            for layer in layers:
                ckpt = handle_paths(a.run, var, layer)[0]
                ckpt.parent.mkdir(parents=True)
                ckpt.touch()
        write_json(self.bank, {**self.data, "C_T": []})
        with self.assertRaisesRegex(ValueError, "C_T"):
            restore.inputs(a)
        write_json(self.bank, self.data)
        write_json(self.bank.parent / "settings.json", {"test_pairs_sha256": "obsolete"})
        handles, path, pairs = restore.inputs(a)
        self.assertEqual((len(handles), path, pairs), (13, self.bank, self.data))
        self.assertFalse(a.out.exists())
