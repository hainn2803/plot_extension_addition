"""Check nonlinear DBM swaps and probe coordinates without model downloads."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("SAE tests require PyTorch")

import addition_sae as sae
from addition_das import handle_delta, handle_features, load_handle, readout_matches


class TestSaeHandles(unittest.TestCase):
    def setUp(self):
        self.dictionary = sae._JumpReLU(dict(
            W_enc=torch.eye(3), W_dec=2 * torch.eye(3),
            b_enc=torch.zeros(3), b_dec=torch.ones(3), threshold=torch.full((3,), .5),
        ))
        self.checkpoint = dict(
            feature_basis="sae", basis=None, gate=torch.tensor([True, False, True]),
            sae_release=sae.DEFAULT_RELEASE, sae_id=sae.DEFAULT_ID_TEMPLATE.format(layer=0),
            layer=0,
        )
        self.base = torch.tensor([[.4, 1., 2.]])
        self.source = torch.tensor([[1., 8., .2]])

    def test_nonlinear_masked_swap_and_readout(self):
        with patch.object(sae, "load_sae", return_value=self.dictionary):
            handle = load_handle(self.checkpoint, "cpu")
        torch.testing.assert_close(handle_features(handle, self.base), torch.tensor([[0., 2.]]))
        # Decoder bias cancels and the base residual survives below threshold.
        changed = self.base + handle_delta(handle, self.base, self.source)
        torch.testing.assert_close(changed, torch.tensor([[2.4, 1., -2.]]))
        # Subsequent replays must encode the newly intervened state.
        torch.testing.assert_close(handle_features(handle, changed), torch.tensor([[2.4, 0.]]))

    def test_empty_gate(self):
        with patch.object(sae, "load_sae", return_value=self.dictionary):
            handle = load_handle(dict(self.checkpoint, gate=torch.zeros(3)), "cpu")
        torch.testing.assert_close(handle_features(handle, self.base), torch.zeros(1, 1))
        torch.testing.assert_close(handle_delta(handle, self.base, self.source), torch.zeros(1, 3))

    def test_checkpoint_alignment(self):
        cp = self.checkpoint
        self.assertTrue(readout_matches(cp, cp.copy()))
        self.assertFalse(readout_matches(cp, dict(cp, gate=~cp["gate"])))
        self.assertFalse(readout_matches(cp, dict(cp, sae_id="other")))
        with self.assertRaisesRegex(ValueError, "layer"):
            load_handle(dict(cp, layer=1), "cpu")
