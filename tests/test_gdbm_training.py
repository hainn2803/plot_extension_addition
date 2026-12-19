"""Gradient and checkpoint tests using the Addition pipeline's CPU arithmetic model."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("GDBM tests require PyTorch")

from addition_das import collect_layer_states
from addition_data_load import build_pair_bank, get_answer_prefix_ids
from addition_dbm import hard_mask_basis
from addition_gdbm_training import _losses, train_gdbm
from test_addition_dbm import stub_loader
from test_mask_pipeline import DigitTokenizer, TinyAddition


class GDBMTrainingTests(unittest.TestCase):
    def setUp(self):
        self.model = TinyAddition().eval().requires_grad_(False)
        self.tokenizer = DigitTokenizer()
        # Both answers are 35 and only the source has a carry. C swaps should give 45.
        pairs = [dict(base_input="12 + 23", source_input="17 + 18",
                      Y_after_C_intervene=45, T_after_C_intervene=4)]
        self.bank = build_pair_bank(self.tokenizer, pairs, "C", get_answer_prefix_ids(self.tokenizer))
        q = torch.eye(8)[:, 4:5].requires_grad_()
        digits = torch.arange(10, dtype=torch.float)
        self.ckpt = dict(method="dbm", variable="T", layer=1, seed=0, basis=q)
        self.probe = dict(layer=1, basis=q, W_T=(2 * digits[:, None]).requires_grad_(),
                          b_T=(-digits.square()).requires_grad_())
        self.args = SimpleNamespace(variant="gdbm_o", coef=2, epochs=3, seed=0, lr=.01,
                                    train_batch_size=1, eval_batch_size=1, generation_cap=2,
                                    dbm_regularization=0.)
        # A non-axis-aligned two-component C basis, deliberately excluding the T site.
        self.pcs = torch.zeros(8, 2)
        self.pcs[:2] = torch.tensor([[1., 1.], [1., -1.]]) / (2 ** .5)

    def fit(self, components=None):
        with stub_loader():
            return train_gdbm(self.model, self.tokenizer, self.bank, self.bank,
                              self.ckpt, self.probe, 0, self.args, components)

    def test_individual_losses_differentiate_to_mask(self):
        b = self.bank
        source = collect_layer_states(self.model, b["source_input_ids"], b["source_attention_mask"],
                                      b["source_positions"], 0)
        q, w, bias = self.ckpt["basis"], self.probe["W_T"], self.probe["b_T"]
        for pcs in (None, self.pcs):
            theta = torch.zeros(8 if pcs is None else 2, requires_grad=True)

            def terms(z, basis=q):
                return _losses(self.model, b, source, z.sigmoid(), 0, 1, (basis, w, bias), True, pcs)

            values = terms(theta)
            self.assertEqual(set(values), {"direct", "readout_T", "replay_T"})
            for name, value in values.items():
                grad, = torch.autograd.grad(value, theta, retain_graph=True)
                self.assertGreater(grad.norm().item(), 0, name)
                step = .01 * grad / grad.norm()
                diff = (terms(theta + step)[name] - terms(theta - step)[name]) / .02
                torch.testing.assert_close(diff, grad.norm(), rtol=.003, atol=.0001)
            # Disconnecting T must cancel both auxiliary gradients and preserve direct CE.
            masked = terms(theta, torch.zeros_like(q))
            for name, value in masked.items():
                grad, = torch.autograd.grad(value, theta, retain_graph=True)
                self.assertEqual(grad.norm().item() > 0, name == "direct")
            self.assertFalse(any(layer._forward_hooks for layer in self.model.model.layers))

    def test_hard_calibration_and_frozen_handles(self):
        for pcs in (None, self.pcs):
            for variant in ("gdbm_r", "gdbm_o"):
                self.args.variant = variant
                result = self.fit(pcs)
                self.assertEqual(result["validation_direct_iia"], 1.)
                self.assertEqual(result["validation_T_readout_acc"], 1.)
                self.assertEqual(result["validation_T_mediator_iia"], 1.)
                self.assertEqual(result["best_epoch"], 1)
                self.assertEqual(result["history"][-1]["temperature"], .01)
                self.assertEqual(result["mask_logits"].numel(), 8 if pcs is None else 2)
                torch.testing.assert_close(result["basis"], hard_mask_basis(result["mask_logits"], pcs))
                for row in result["history"]:
                    values = row["losses"]
                    self.assertEqual("replay_T" in values, variant == "gdbm_o")
                    expected = values["direct"] + 2 * (values["readout_T"] + values.get("replay_T", 0.))
                    self.assertAlmostEqual(row["loss"], expected, places=5)
                for param in (*self.model.parameters(), self.ckpt["basis"],
                              self.probe["W_T"], self.probe["b_T"]):
                    self.assertIsNone(param.grad)
                self.assertFalse(any(layer._forward_hooks for layer in self.model.model.layers))

    def test_calibration_uses_enabled_losses_only(self):
        self.args.coef = 1
        scores = [dict(direct_numeric_iia=d, t_readout_acc=r, mediator_numeric_iia=y)
                  for d, r, y in [(.8, .9, .2), (.7, .9, .9), (.9, .7, .9)]]
        with stub_loader():
            for variant, expected in (("gdbm_r", (1, .8)), ("gdbm_o", (2, .7))):
                self.args.variant = variant
                with patch("addition_train_gradual_grid.evaluate_c_validation_free", side_effect=scores):
                    ckpt = self.fit()
                self.assertEqual((ckpt["best_epoch"], ckpt["validation_score"]), expected)
                self.assertEqual(ckpt["lambda_readout"], 1.)
                self.assertEqual(ckpt["lambda_med"], float(variant == "gdbm_o"))
