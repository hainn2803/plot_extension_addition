"""Train-only PCA and equivalence to the shared evaluator's residual patch."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("PCA tests require PyTorch")

from addition_das import run_das_intervention
from addition_dbm import gate_to_basis, run_mask_intervention
from addition_mask_pipeline import parse_args
from addition_pca import fit_pca, layer_pca
from test_addition_dbm import example


class MaskPCATests(unittest.TestCase):
    def test_centered_order_and_rank_checks(self):
        x = torch.tensor([[10., -2., 8.], [10., 2., 8.], [9., 0., 8.], [11., 0., 8.]])
        u = fit_pca(x, 2)["components"]
        torch.testing.assert_close(u.abs(), torch.eye(3)[:, [1, 0]])
        with self.assertRaises(ValueError):
            fit_pca(x, 3)

    def test_training_matches_export_and_gradient(self):
        model, _, bank = example()
        donor = torch.tensor([[0., 1., 0.]])
        u = torch.tensor([[1., 0.], [0., 1.], [1., 0.]])
        u[:, 0] /= 2**0.5
        for mask in ([0., 0.], [1., 0.], [0.3, 1.6]):
            gate = torch.tensor(mask, requires_grad=True)
            direct = run_mask_intervention(model, bank, donor, gate, 0, u)
            q = gate_to_basis(gate, u)
            exported = run_das_intervention(model, bank, donor, q, 0)
            torch.testing.assert_close(direct, exported)
            torch.testing.assert_close(q @ q.T, u @ torch.diag(gate) @ u.T)
            direct.sum().backward()
            torch.testing.assert_close(gate.grad, torch.tensor([-1., 1.]))

    def test_shared_train_only_cache(self):
        model, _, _ = example()
        banks = {v + "_factual": {"train": dict(input_ids=v, attention_mask=None, positions=None)}
                 for v in ("C", "T")}
        manifest = dict(pca_rank=2, data={"model":"tiny"}, pca_revision=None,
                        pca_train_sha256="train", eval_batch_size=2)
        with TemporaryDirectory() as tmp, patch("addition_pca.collect_layer_states",
                side_effect=[torch.eye(3), torch.eye(3)]) as collect:
            a = layer_pca(model, banks, 0, manifest, Path(tmp)/"dbm_seed_0")
            b = layer_pca(model, banks, 0, manifest, Path(tmp)/"plot_seed_1")
            self.assertEqual(collect.call_count, 2)
            self.assertEqual(a[1], b[1])
            torch.testing.assert_close(a[0], b[0])

    def test_separate_outputs(self):
        a = parse_args([])
        b = parse_args(["--feature-basis", "pca"])
        self.assertEqual(a.feature_basis, "native")
        self.assertEqual(b.result_root, a.result_root / "pca_r512")
        c = parse_args(["--feature-basis", "pca", "--pca-rank", "64"])
        self.assertEqual(c.result_root, a.result_root / "pca_r64")
