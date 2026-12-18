"""CPU-only DBM checks, with no HF model, token or dataset dependency."""

import sys
import unittest
from types import SimpleNamespace
from contextlib import contextmanager

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("DBM tests require PyTorch")

from addition_das import run_das_intervention
from addition_dbm import gate_to_basis, hard_mask_basis, run_mask_intervention, train_dbm


@contextmanager
def stub_loader():
    # Avoid patch.dict(sys.modules), which would also unload PyTorch's lazy imports.
    key = "addition_neural_network"
    keys = (key, "addition_train_standard_grid", "addition_train_t")
    previous = {k: sys.modules.get(k) for k in keys}
    sys.modules[key] = SimpleNamespace(load_gemma_model=None)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class TinyDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding.from_pretrained(torch.eye(3))
        self.layers = torch.nn.ModuleList([torch.nn.Identity()])

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=self.layers[0](self.embed(input_ids)))


def example():
    model = torch.nn.Module()
    model.model = TinyDecoder()
    model.config = SimpleNamespace(hidden_size=3)
    model.lm_head = torch.nn.Identity()
    tokenizer = SimpleNamespace(
        eos_token_id=2,
        decode=lambda ids, **kwargs: "".join(map(str, ids)),
    )
    bank = {
        "base_input_ids": torch.tensor([[0]]),
        "base_attention_mask": torch.tensor([[1]]),
        "base_positions": torch.tensor([0]),
        "source_input_ids": torch.tensor([[1]]),
        "source_attention_mask": torch.tensor([[1]]),
        "source_positions": torch.tensor([0]),
        "teacher_input_ids": torch.tensor([[0, 1]]),
        "teacher_attention_mask": torch.tensor([[1, 1]]),
        "intervention_positions": torch.tensor([0]),
        "label_positions": torch.tensor([[0, 1]]),
        "target_answer_ids": torch.tensor([[1, 1]]),
        "target_answer_mask": torch.tensor([[True, True]]),
        "target_y": torch.tensor([11]),
    }
    return model, tokenizer, bank


class TestAdditionDBM(unittest.TestCase):
    def test_noop_and_strict_threshold(self):
        for values in ([0., 0., 0.], [-2., 0., 1.], [1., 1., 1.]):
            logits = torch.tensor(values)
            q = hard_mask_basis(logits)
            torch.testing.assert_close(q @ q.T, torch.diag((logits > 0).float()))

    def test_fractional_gate(self):
        weights = torch.tensor([0., 0.6, 0.02, 1.])
        q = gate_to_basis(weights)
        self.assertEqual(q.shape, (4, 3))
        torch.testing.assert_close(q @ q.T, torch.diag(weights))
        with self.assertRaises(ValueError):
            gate_to_basis(-weights)

    def test_soft_training_and_exact_hard_export(self):
        model, _, bank = example()
        donor = torch.tensor([[0., 1., 0.]])
        gate = torch.tensor([[0.1, 0.8, 0.3]], requires_grad=True)
        logits = run_mask_intervention(model, bank, donor, gate, 0)
        torch.testing.assert_close(logits, torch.tensor([[[0.9, 0.8, 0.], [0., 1., 0.]]]))
        logits.sum().backward()
        torch.testing.assert_close(gate.grad, torch.tensor([[-1., 1., 0.]]))
        raw = torch.tensor([-1., 1., 0.])
        direct = run_mask_intervention(model, bank, donor, raw > 0, 0)
        saved = run_das_intervention(model, bank, donor, hard_mask_basis(raw), 0)
        torch.testing.assert_close(direct, saved)
        self.assertFalse(model.model.layers[0]._forward_hooks)

    def test_best_epoch_selected_on_numeric_calibration(self):
        model, tokenizer, train = example()
        # Stub only the unused HF loader, keeping the real free generation and scoring.
        with stub_loader():
            for variable in ("C", "T"):
                for target, expected_iia in ((11, 1.0), (10, 0.0)):
                    cal = dict(train, target_y=torch.tensor([target]))
                    ckpt = train_dbm(model, tokenizer, train, cal, 0, variable, 2, .01, 1, 1, 2, 0)
                    self.assertEqual(ckpt["validation_iia"], expected_iia)
                    self.assertEqual(ckpt["best_epoch"], 1)
                    self.assertEqual(ckpt["selected_feature_count"], 2)
                    self.assertEqual(ckpt["mask_logits"][2].item(), 0.0)
                    self.assertEqual(len(ckpt["history"]), 2)
                    torch.testing.assert_close(ckpt["basis"], torch.eye(3)[:, :2])
                    self.assertFalse(model.model.layers[0]._forward_hooks)

    def test_identical_source_leaves_empty_mask(self):
        model, tokenizer, train = example()
        train["source_input_ids"] = train["base_input_ids"]
        with stub_loader():
            ckpt = train_dbm(model, tokenizer, train, train, 0, "T", 1, .01, 1, 1, 2, 0)
        self.assertEqual(ckpt["selected_feature_count"], 0)
        self.assertEqual(ckpt["basis"].count_nonzero().item(), 0)
