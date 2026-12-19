"""Offline end-to-end mask baselines on a tiny, exactly solvable causal model."""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import addition_generation as generation

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("CPU integration test requires PyTorch")


class DigitTokenizer:
    name_or_path = "test-digits"
    pad_token_id = 10
    eos_token_id = 11

    def __call__(self, text, **kwargs):
        if isinstance(text, list):
            return {"input_ids": torch.tensor([self(s)["input_ids"] for s in text])}
        digits = list(map(int, re.findall(r"\d", text)))
        return {"input_ids": ([12] if text.startswith(" ") else []) + digits}

    def decode(self, ids, **kwargs):
        return "".join(str(int(i)) for i in ids if i < 10)

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row) for row in rows]


class ArithmeticBlocks(torch.nn.Module):
    """A carry in block 0 feeds the tens digit in block 1."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    def forward(self, input_ids, **kwargs):
        a, b, c, d = input_ids[:, :4].unbind(1)
        h = torch.zeros(*input_ids.shape, 8)
        h[:, 4, 0] = (b + d) // 10
        h[:, 4, 4] = a + c
        if h.size(1) > 5:
            h[:, 5, 4] = (b + d) % 10
        carry = self.layers[0](h)
        out = torch.zeros_like(h)
        out[..., 4] = carry[..., 4] + carry[..., 0]
        return SimpleNamespace(last_hidden_state=self.layers[1](out))


class TinyAddition(torch.nn.Module):
    device = torch.device("cpu")
    config = SimpleNamespace(hidden_size=8, _name_or_path="tiny-addition")

    def __init__(self):
        super().__init__()
        self.model = ArithmeticBlocks()
        # The score for digit k is -(k - value)^2 up to a common constant.
        self.lm_head = torch.nn.Linear(8, 10)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[:, 4] = 2 * torch.arange(10)
            self.lm_head.bias.copy_(-torch.arange(10).square())

    def generate(self, input_ids, **kwargs):
        # The clean-answer filter expects " " followed by both digits.
        ids = torch.cat([input_ids, torch.full_like(input_ids[:, :1], 12)], dim=1)
        for _ in range(2):
            h = self.model(ids).last_hidden_state[:, -1]
            ids = torch.cat([ids, self.lm_head(h).argmax(-1, keepdim=True)], dim=1)
        return ids


class MaskPipelineTest(unittest.TestCase):
    def test_end_to_end(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # Import the production pipeline against a local loader without requiring
        # credentials, transformers or model downloads. Restore other tests' imports.
        previous = {k: v for k, v in sys.modules.items() if k.startswith("addition_")}

        def clear():
            for name in list(sys.modules):
                if name.startswith("addition_"):
                    del sys.modules[name]

        self.addCleanup(sys.modules.update, previous)
        self.addCleanup(clear)
        clear()
        sys.modules["addition_neural_network"] = SimpleNamespace(
            load_gemma_model=lambda device: (TinyAddition().eval(), DigitTokenizer())
        )
        import addition_mask_pipeline as pipeline

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pools = generation.split_problem_pool(generation.build_problem_pool(), seed=0)
            for split, seed in [("train", 11), ("validation", 23)]:
                rows = generation.build_rows(pools[split], 32, seed, split, repeats_per_base=1)
                generation.write_jsonl(rows, root / f"{split}.jsonl")
            argv = [
                "--methods", "plot", "dbm", "--layers", "0:2", "--seeds", "0",
                "--threshold-pct", "0", "--device", "cpu", "--epochs", "1",
                "--result-root", tmp, "--data-dir", tmp, "--cache-dir", str(root / "cache"),
                "--train-batch-size", "32", "--eval-batch-size", "32", "--generation-cap", "2",
                "--invariance-cache", str(root / "inv"), "--invariance-size", "4",
                "--plot-block-size", "4", "--plot-top-k", "1", "2",
                "--plot-signature-mode", "transition_label_delta_norm", "--plot-strengths", "1",
            ]
            # No held-out pairs exist until calibration selection is complete.
            pipeline.main(argv + ["--stage", "train"])
            controlled = json.loads((root / "cache" / "mask_controlled.json").read_text())["rows"]
            self.assertEqual(set(controlled), {"train", "validation"})
            for banks in controlled.values():
                self.assertEqual(set(banks), {"C_only", "T_only"})
            pipeline.main(argv + ["--stage", "select"])
            self.assertFalse((root / "test.jsonl").exists())
            self.assertFalse(list(root.rglob("metrics.json")))
            test_rows = generation.build_rows(pools["test"], 32, 37, "test", repeats_per_base=1)
            generation.write_jsonl(test_rows, root / "test.jsonl")
            pipeline.main(argv + ["--stage", "eval"])
            for method in ("plot", "dbm"):
                run = pipeline.run_dir(pipeline.parse_args(argv), method, 0)
                self.assertEqual((run / "coarse_layers.json").exists(), method == "plot")
                choice = json.loads((run / f"selected_layers_{method}.json").read_text())
                self.assertEqual(choice["layers"], {"C": [0], "T": [0, 1]})
                self.assertEqual(choice["pairs"], [{"C_layer": 0, "T_layer": 1}])
                path, = run.glob("eval_configs_all_*/T_L1__C_L0/metrics.json")
                result = json.loads(path.read_text())
                self.assertEqual(result["method"], method)
                self.assertEqual(result["test_pair_mode"], "all")
                self.assertEqual(result["calibration"], {"C_cal_iia": 1.0, "T_cal_iia": 1.0})
                for var in ("C", "T"):
                    for regime, count in [("only", 32), ("sensitive", 64), ("invariance", 4)]:
                        family = f"{var}_{regime}"
                        self.assertEqual(result["pair_counts"][family], count)
                        scores = result["metrics"][var][family]
                        self.assertEqual(scores[f"Y_after_{var}"], 1.0)
                        self.assertIn(f"T_after_{var}", scores)
                        self.assertIn("Joint_C_T_Y_after_C" if var == "C" else "Joint_T_Y_after_T", scores)
                        if var == "C":
                            self.assertIn("C_after_C", scores)
                            self.assertEqual(scores["Y_via_T_replay"], 1.0)
                            self.assertEqual(scores["Y_restored_via_T"], 1.0)
                        transfer = result["recipient"][var][family]
                        self.assertFalse(any(key.endswith("_same") for key in transfer))
                        self.assertEqual(transfer["Y_via_T_replay_recipient_different"], 1.0)
                        if var == "C":
                            self.assertEqual(transfer["Y_after_C_recipient_different"], 1.0)
                            self.assertIn("T_after_C_recipient_different", transfer)
                            self.assertIn("Joint_T_Y_after_C_recipient_different", transfer)

            # Restrict each row to one layer. Stage B must not silently
            # produce extra handles for a variable outside its shortlist.
            import csv
            small = root / "top1"
            pipeline.main(argv + ["--stage", "train", "--methods", "plot",
                                  "--plot-layer-top-k", "1", "--result-root", str(small)])
            folder = small / "plot_uot_seed_0"
            coarse = json.loads((folder / "coarse_layers.json").read_text())
            self.assertEqual(len(coarse["trials"]), 4)
            with (folder / "summary.csv").open() as f:
                fitted = [(r["variable"], int(r["layer"])) for r in csv.DictReader(f)]
            self.assertCountEqual(fitted, [(v, coarse["shortlist"][v][0]) for v in ("C", "T")])

            # Reuse Stage A and calibrate independent block sizes and top-k.
            from unittest.mock import patch
            from addition_pipeline_utils import handle_paths
            sweep = root / "sweep"
            opts = argv.copy()
            opts[opts.index("--plot-block-size")] = "--plot-block-sizes"
            opts.insert(opts.index("--plot-top-k"), "2")
            opts += ["--methods", "plot", "--result-root", str(sweep), "--reuse-coarse-root", tmp]
            with patch("addition_mask_training.localize_layers", side_effect=AssertionError):
                pipeline.main(opts)
            folder = sweep / "plot_uot_seed_0"
            with (folder / "summary.csv").open() as f:
                for row in csv.DictReader(f):
                    path, _ = handle_paths(folder, row["variable"], int(row["layer"]))
                    ckpt = torch.load(path, map_location="cpu", weights_only=False)
                    self.assertEqual([m["width"] for m in ckpt["history"]], [4, 8, 2, 4])
                    best = max(ckpt["history"], key=lambda m: m["cal_iia"])
                    self.assertEqual(ckpt["fit"]["block_size"], best["block_size"])
                    for k in ("block_size", "top_k", "strength", "width"):
                        self.assertEqual(float(row[k]), best[k])
            with self.assertRaisesRegex(ValueError, "Incompatible Stage A"):
                pipeline.main(opts + ["--plot-layer-epsilon", "2", "--result-root", str(root / "bad")])

            def artifacts():
                files = [*root.rglob("*.pt"), *root.rglob("metrics.json")]
                return {p: p.stat().st_mtime_ns for p in files}

            before = artifacts()
            pipeline.main(argv)
            self.assertEqual(artifacts(), before)
