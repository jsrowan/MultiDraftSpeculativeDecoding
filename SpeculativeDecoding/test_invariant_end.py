"""Regression tests for the active-row branch of Algorithm 2, CPU only.

Place beside strategy.py or add SpeculativeDecoding to PYTHONPATH.
"""

import unittest
from types import SimpleNamespace

import torch
from strategy import InvariantMultiDraftStrategy
from utils import LogitsProcessor, gumbel_sample


class Constant:
    device = torch.device("cpu")

    def __init__(self, probabilities):
        self.logits = torch.tensor(probabilities).log()

    def __call__(self, input_ids, past_key_values, **kwargs):
        entry = input_ids[:, None, :, None].float()
        past_key_values.update(entry, entry, 0)
        shape = (*input_ids.shape, len(self.logits))
        return SimpleNamespace(
            logits=self.logits.expand(shape), past_key_values=past_key_values
        )


def block(probabilities, uniforms, offset=0):
    rn = torch.tensor(uniforms, dtype=torch.float32)
    length, width, vocab = rn.shape
    if offset:
        rn = torch.cat((torch.full((offset, width, vocab), 0.5), rn))
    model = InvariantMultiDraftStrategy(
        Constant([0.5, 0.5]),
        Constant(probabilities),
        SimpleNamespace(vocab_size=vocab),
        length - 1,
        width,
    )
    proc = LogitsProcessor(1.0, 0.0, vocab)
    ids = torch.tensor([[1]])
    before = torch.random.get_rng_state()
    draft = model.generate_draft(ids, None, proc, offset, rn)
    out = model.verify_draft(
        draft.sequences,
        None,
        draft.draft_past_key_values,
        draft.draft_probs,
        proc,
        offset,
        rn,
    )
    return out, torch.equal(before, torch.random.get_rng_state())


class Stops(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        self.old_rng = torch.random.get_rng_state()
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(1)

    def tearDown(self):
        torch.random.set_rng_state(self.old_rng)
        torch.set_num_threads(self.threads)

    def test_miss_keeps_the_rejected_target(self):
        # With q=(0.9,0.1) both drafts are 0. The active target draw is 1.
        out, same = block(
            [0.9, 0.1], [[[0.6, 0.8], [0.5, 0.7]], [[0.2, 0.1], [0.2, 0.1]]]
        )
        self.assertEqual((out.sequences.tolist(), out.accept_count), ([[1, 1]], 1))
        self.assertTrue(same)

    def test_late_miss_after_one_row_dropped(self):
        # First draw keeps row 1 only. Row 0 would change the second target
        # to 0 if reused. The surviving proposal is 0 but its target is 1.
        out, same = block(
            [0.9, 0.1],
            [
                [[0.001, 0.9], [0.95, 0.1]],
                [[0.99, 0.1], [0.6, 0.8]],
                [[0.2, 0.1], [0.2, 0.1]],
            ],
            offset=3,
        )
        self.assertEqual((out.sequences.tolist(), out.accept_count), ([[1, 0, 1]], 2))
        self.assertTrue(same)

    def test_bonus_ignores_inactive_noise(self):
        out, same = block(
            [0.9, 0.1], [[[0.001, 0.9], [0.95, 0.1]], [[0.99, 0.1], [0.6, 0.8]]]
        )
        self.assertEqual((out.sequences.tolist(), out.accept_count), ([[1, 0, 1]], 2))
        self.assertTrue(same)

    def test_bonus_keeps_every_matching_row(self):
        out, same = block(
            [1.0, 0.0], [[[0.9, 0.1], [0.8, 0.2]], [[0.7, 0.6], [0.1, 0.8]]]
        )
        self.assertEqual((out.sequences.tolist(), out.accept_count), ([[1, 0, 1]], 2))
        self.assertTrue(same)

    def test_reference_on_differing_row_sets(self):
        # An independent implementation of the mask recurrence, using the
        # same fixed logits and no candidate re-sampling.
        for n in (1, 2, 4, 8):
            for steps in (1, 2, 4):
                for _ in range(25):
                    u = torch.rand((steps + 1, n, 2))
                    live = list(range(n))
                    reference = [1]
                    for t in range(steps + 1):
                        chosen = u[t, live].max(dim=0).values.argmax().item()
                        reference.append(chosen)
                        if t == steps:
                            break
                        xs = gumbel_sample(torch.tensor([0.9, 0.1]).log(), u[t])
                        live = [j for j in live if int(xs[j]) == chosen]
                        if not live:
                            break
                    out, same = block([0.9, 0.1], u.tolist(), offset=2)
                    self.assertEqual(out.sequences.tolist(), [reference])
                    self.assertEqual(out.accept_count, len(reference) - 1)
                    self.assertTrue(same)


if __name__ == "__main__":
    unittest.main()
