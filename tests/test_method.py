import itertools
import math
import os
from pathlib import Path
import tempfile
import unittest
import torch
from aoa.dp import exact_depth_dp
from aoa.models import StructuredMarginalUtility, structured_score_table, structured_loss, candidate_path_scores
from aoa.gate import GatePolicy, decide
from aoa.bitstream import pack, unpack, HEADER
from aoa.demo import ToyCodec, make_allocator
from aoa.training import train, channel_statistics
from aoa.checkpoints import load_member
from aoa.pipeline import send, receive


torch.set_num_threads(1)


class MethodTests(unittest.TestCase):
    def test_dp_matches_exhaustive_search(self):
        generator = torch.Generator().manual_seed(12)
        for t, k in ((1, 3), (3, 3), (4, 3)):
            scores = torch.randn(t, k, generator=generator)
            for budget in range(t, t * k + 1):
                for penalty in (0.0, 0.1, 1.5):
                    def objective(path):
                        return sum(float(scores[i, d - 1]) for i, d in enumerate(path)) - penalty * sum(abs(a - b) for a, b in zip(path, path[1:]))
                    feasible = [p for p in itertools.product(range(1, k + 1), repeat=t) if sum(p) == budget]
                    result = exact_depth_dp(scores, budget, penalty)
                    self.assertEqual(int(result.sum()), budget)
                    self.assertAlmostEqual(objective(result.tolist()), max(map(objective, feasible)), places=5)

    def test_dp_ties_and_invalid_inputs(self):
        self.assertEqual(exact_depth_dp(torch.zeros(3, 3), 6, 0.0).tolist(), [3, 2, 1])
        for scores, budget in ((torch.zeros(2, 3), 1), (torch.zeros(0, 3), 0), (torch.full((2, 3), float("nan")), 4)):
            with self.assertRaises(ValueError):
                exact_depth_dp(scores, budget, 0.1)

    def test_zero_initialization_and_bounded_correction(self):
        torch.manual_seed(1)
        model = StructuredMarginalUtility(8, 16, 4, (2,))
        q1, base = torch.randn(2, 8, 7), torch.randn(2, 7, 4)
        rate = torch.tensor([2, 2])
        scores, marginal = structured_score_table(model, q1, rate, base)
        self.assertTrue(torch.allclose(scores, base, atol=1e-6))
        self.assertTrue(torch.equal(marginal, base[:, :, 1:] - base[:, :, :-1]))
        with torch.no_grad():
            model.rate_heads["2"].bias.fill_(100)
        _, corrected = structured_score_table(model, q1, rate, base)
        original = base[:, :, 1:] - base[:, :, :-1]
        bound = 0.35 * original.flatten(1).std(1, unbiased=False).clamp_min(1e-4)
        self.assertTrue(((corrected - original).abs() <= bound[:, None, None] + 1e-6).all())

    def test_ensemble_averages_utilities(self):
        codec, allocator = ToyCodec(), make_allocator()
        q1 = codec.prefix_lookup(torch.arange(7)[None])
        base, proposal = allocator.score(q1, 2)
        expected = torch.stack([member(q1, 2, base) for member in allocator.members]).mean(0)
        self.assertTrue(torch.equal(proposal, expected))
        self.assertTrue(torch.equal(allocator.allocate(q1, 2).proposal, exact_depth_dp(expected, 14, 0.1)))
        for component in (allocator.reference, *allocator.members):
            self.assertTrue(all(not p.requires_grad for p in component.parameters()))

    def test_gate_strict_boundaries(self):
        policy = GatePolicy(2.0, 0.25)
        self.assertFalse(decide(policy, 1.0, 0.5, 3.0, 3.1).accepted)
        self.assertFalse(decide(policy, 1.0, 0.4, 3.0, 3.0).accepted)
        self.assertTrue(decide(policy, 1.0, 0.4, 3.0, 3.1).accepted)
        self.assertFalse(decide(GatePolicy(2.0, None, True), 1.0, 0.0, 3.0, 4.0).accepted)
        with self.assertRaises(ValueError):
            decide(policy, math.nan, 0.0, 3.0, 4.0)

    def test_ref_and_proposal_roundtrip(self):
        codec, sender, receiver = ToyCodec(), make_allocator(), make_allocator()
        codes = torch.randint(0, 16, (4, 9), generator=torch.Generator().manual_seed(77))
        allocations = sender.allocate(codec.prefix_lookup(codes[:1]), 2)
        for mode in ("reference", "proposal"):
            depths = getattr(allocations, mode)
            payload = pack(codes, depths, 2, 4, "dac", mode)
            restored, actual, selected = unpack(payload, "dac", 4, 4, codec.prefix_lookup, receiver)
            self.assertEqual(selected, mode)
            self.assertEqual(len(payload), HEADER.size + 9)
            self.assertTrue(torch.equal(depths, actual))
            self.assertTrue(torch.equal(codec.decode_indices(codes, depths), codec.decode_indices(restored, actual)))
            for stage in range(4):
                self.assertTrue(torch.equal(codes[stage, depths > stage], restored[stage, depths > stage]))

    def test_bit_order_matches_prf1_fixture(self):
        codes = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]])
        payload = pack(codes, torch.tensor([1, 3]), 2, 4, "dac", "proposal")
        self.assertEqual(payload[HEADER.size:], bytes.fromhex("1246"))
        self.assertEqual(HEADER.unpack_from(payload), (b"PRF1", 1, 3, 94, 4, 4, 2, 2, 16))

    def test_stream_rejects_corruption(self):
        codec, allocator = ToyCodec(), make_allocator()
        codes = torch.zeros(4, 2, dtype=torch.long)
        depths = allocator.allocate(codec.prefix_lookup(codes[:1]), 2).reference
        payload = pack(codes, depths, 2, 4, "dac", "reference")
        for corrupt in (payload[:10], payload[:-1], payload + b"\0", b"FAIL" + payload[4:]):
            with self.assertRaises(ValueError):
                unpack(corrupt, "dac", 4, 4, codec.prefix_lookup, allocator)
        with self.assertRaises(ValueError):
            pack(codes, torch.tensor([1, 1]), 2, 4, "dac", "reference")

    def test_pipeline_both_decisions(self):
        codec, allocator = ToyCodec(), make_allocator()
        source = torch.randint(0, 16, (4, 7), generator=torch.Generator().manual_seed(98))
        for accept in (False, True):
            mel_values = iter((1.0, 0.5))
            mos_values = iter((3.0, 3.1 if accept else 2.9))
            packet = send(source, 2, codec, allocator, GatePolicy(1.0, 0.2),
                          lambda a, b: next(mel_values), lambda a: next(mos_values))
            decoded, depths, mode = receive(packet.payload, codec, make_allocator())
            self.assertEqual(mode, "proposal" if accept else "reference")
            self.assertTrue(torch.equal(depths, packet.depths))
            self.assertTrue(torch.equal(decoded, codec.decode_indices(source, depths)))

    def test_normalization_excludes_selection(self):
        q = torch.cat([torch.ones(2, 8, 4), torch.full((2, 8, 4), 100.0)])
        mean, std = channel_statistics(q, torch.tensor([0, 1]))
        self.assertTrue(torch.equal(mean, torch.ones_like(mean)))
        self.assertTrue(torch.allclose(std, torch.full_like(std, 1e-5)))

    @unittest.skipUnless(os.getenv("AOA_TEST_TRAINING") == "1", "optional training smoke test")
    def test_training_loss_and_checkpoint_smoke(self):
        torch.manual_seed(25)
        bank = {"q1": torch.randn(4, 8, 4), "base_scores": torch.randn(4, 4, 4),
                "sample_rows": torch.arange(4), "speech_indices": torch.arange(4),
                "rates": torch.full((4,), 2), "pesq": torch.tensor([[2.0, 2.1, 2.2]]).repeat(4, 1),
                "candidate_schedules": torch.tensor([[[2, 2, 2, 2], [1, 3, 1, 3], [3, 1, 3, 1]]]).repeat(4, 1, 1)}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "member.pt"
            history = train(bank, path, 11, steps=2, batch_size=2, fit_items=2, eval_every=1, hidden=16)
            self.assertEqual(len(history), 2)
            member = load_member(path)
            self.assertEqual(member(bank["q1"][:1], 2, bank["base_scores"][0]).shape, (4, 4))

    def test_path_score_and_loss_gradients(self):
        scores = torch.randn(2, 4, 4, requires_grad=True)
        paths = torch.tensor([[[2, 2, 2, 2], [1, 3, 1, 3]]]).repeat(2, 1, 1)
        result = candidate_path_scores(scores, paths)
        self.assertTrue(torch.allclose(result[:, 0], scores[:, :, 1].sum(1)))
        loss, terms = structured_loss(result, torch.tensor([[2.0, 2.1], [2.2, 2.0]]), scores[:, :, 1:] - scores[:, :, :-1])
        loss.backward()
        self.assertEqual(set(terms), {"listwise", "regression", "diminishing", "nonnegative"})
        self.assertTrue(torch.isfinite(scores.grad).all())


if __name__ == "__main__":
    unittest.main()
