"""CPU checks for native-coordinate PLOT on controlled Addition pairs."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from addition_plot import _transport, fit_plot, plot_candidates


@unittest.skipIf(torch is None, "PLOT requires torch")
class PlotTests(unittest.TestCase):
    def setUp(self):
        self.labels = {"C": ([3, 4], [4, 5]), "T": ([3, 4, 5], [7, 8, 9])}

    def _logits(self, var, mask):
        # H=5, block width=2. Block 0 realizes C, block 2 realizes T.
        # Block 1 has no effect. Shared logit shifts must cancel.
        b, t = (torch.eye(10)[ids] for ids in self.labels[var])
        if mask is None:
            return b
        return b + 3 + mask[..., 0 if var == "C" else 4, None, None] * (t - b)

    def test_uot_ranks_actual_layer_ids_and_deduplicates_cal(self):
        from addition_plot import coarse_shortlist

        layers = [2, 5, 7, 8, 10, 11, 14, 17]
        cost = torch.tensor([list(range(8)), list(reversed(range(8)))])
        calls = []
        def score(var, layer):
            calls.append((var, layer))
            return 0.5

        result = coarse_shortlist(layers, cost, 0.5, [0.1, 0.3, 1., 3.], 6, score)
        self.assertEqual(result["shortlist"], {"C": layers[:6], "T": layers[::-1][:6]})
        self.assertEqual(len(calls), 12)
        self.assertEqual(result["selected_beta"], 0.1)
        masses = torch.tensor(result["trials"][0]["transport"])
        torch.testing.assert_close(masses.sum(1), torch.full((2,), 0.5))
        self.assertGreater(masses.sum(0).std().item(), 0.01)

    def test_default_soft_support_matches_das64(self):
        from addition_mask_pipeline import parse_args

        for flags, width in [([], 2304), (["--feature-basis", "pca"], 512)]:
            args = parse_args(flags)
            self.assertEqual((args.plot_block_size, args.plot_top_k), (16, [4]))
            self.assertEqual(args.plot_strengths, [0.5, 1., 2., 4., 8., 16.])
            mass = torch.arange(1, width // 16 + 1, dtype=torch.float64)
            fit = dict(hidden_size=width, block_size=args.plot_block_size,
                       transport=torch.stack([mass, mass.flip(0)]) / (2 * mass.sum()),
                       signature_mode=args.plot_signature_mode,
                       epsilon=args.plot_epsilon, beta=args.plot_beta)
            for var in ("C", "T"):
                candidates = list(plot_candidates(fit, var))
                self.assertEqual([m["strength"] for _, m in candidates], args.plot_strengths)
                for gate, meta in candidates:
                    self.assertEqual(meta["top_k"], 4)
                    self.assertEqual(int(gate.count_nonzero()), 64)
                    self.assertEqual(gate[gate > 0].unique().numel(), 4)
                    self.assertAlmostEqual(float(gate[::16].sum()), meta["strength"], places=5)

    def test_joint_matching_with_zero_effect_on_other_bank(self):
        fit = fit_plot(5, 2, self._logits, self.labels)
        torch.testing.assert_close(fit["cost"], torch.tensor([[0., 1., 2.], [2., 1., 0.]]))
        for var, expected in [("C", [1., 1., 0., 0., 0.]), ("T", [0., 0., 0., 0., 1.])]:
            gate, meta = next(plot_candidates(fit, var, (1,), (2.,)))
            torch.testing.assert_close(gate, torch.tensor(expected) * 2)
            self.assertEqual(meta["top_k"], 1)
        batched = fit_plot(5, 2, self._logits, self.labels, mask_batch_size=2)
        torch.testing.assert_close(fit["transport"], batched["transport"])

    def test_transport_agrees_with_sinkhorn_iterations(self):
        cost = torch.tensor([[0., 1., 2.], [1., .3, 4.]], dtype=torch.float64)
        for beta in (None, 0.3, 1., 3.):
            epsilon = 0.5
            kernel = torch.exp(-cost / epsilon)
            rho = 1. if beta is None else beta / (beta + epsilon)
            v = torch.ones_like(cost[0])
            for _ in range(500):
                u = 0.5 / (kernel @ v)
                v = ((1 / 3) / (kernel.T @ u)) ** rho
            expected = u[:, None] * kernel * v[None, :]
            torch.testing.assert_close(_transport(cost, epsilon, beta), expected)

    def test_calibration_truncates_and_normalizes_balanced_rows_only(self):
        for beta in (None, 1.):
            fit = fit_plot(5, 2, self._logits, self.labels, beta=beta)
            candidates = list(plot_candidates(fit, "C", (2, 3, 4), (1.,)))
            self.assertEqual(len(candidates), 2)
            gate, record = candidates[0]
            self.assertEqual(record["block_indices"], [0, 1])
            self.assertEqual(float(gate[-1]), 0.)
            self.assertGreater(float(gate[0]), float(gate[2]))
            expected = 1. if beta is None else record["selected_mass"]
            self.assertAlmostEqual(float(gate[0] + gate[2]), expected, places=6)

    def test_optional_transition_groups_prevent_opposite_shift_cancellation(self):
        self.labels = {"C": ([3, 4], [4, 3]), "T": ([5, 8], [8, 5])}
        with self.assertWarnsRegex(UserWarning, "mean label delta is zero"):
            fit_plot(5, 2, self._logits, self.labels)
        fit = fit_plot(5, 2, self._logits, self.labels,
                       signature_mode="transition_label_delta_norm")
        torch.testing.assert_close(fit["cost"], torch.tensor([[0., 1., 2.], [2., 1., 0.]]))

    def test_rejects_invariance_pairs_during_fit(self):
        self.labels["C"] = ([1], [1])
        with self.assertRaisesRegex(ValueError, "controlled C_only"):
            fit_plot(5, 2, self._logits, self.labels)


if __name__ == "__main__":
    unittest.main()
