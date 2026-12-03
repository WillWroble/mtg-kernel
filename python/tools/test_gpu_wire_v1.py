"""gpu_wire_v1.ppo_terms against hand-computed values: whole decisions, the clip, and GAE's gradient at ratio one."""
import math
import unittest

import torch

from gpu_wire_v1 import gae_terms, ppo_terms

# Three rows, two decisions: decision 0 is rows 0 and 1 (a two-step choice), decision 1 is row 2.
LOGITS = [2.0, 0.0, 1.0, -1.0, 0.5, 0.0, 0.0]
RANGES = [(0, 2), (2, 4), (4, 7)]
ROWS = [{"selected": 0, "advantage": 1.5, "value_target": 1.0, "first": 1.0},
        {"selected": 1, "advantage": 1.5, "value_target": 1.0, "first": 0.0},
        {"selected": 2, "advantage": -0.5, "value_target": -1.0, "first": 1.0}]
VALUES = [0.25, 9.0, -0.5]  # row 1's value is not a decision's first: no value term


def log_softmax(row, k):
    return row[k] - math.log(sum(math.exp(v) for v in row))


JOINT = [log_softmax(LOGITS[0:2], 0) + log_softmax(LOGITS[2:4], 1), log_softmax(LOGITS[4:7], 2)]
VALUE = ((0.25 - 1.0) ** 2 + (-0.5 + 1.0) ** 2) / 2


def terms(behavior, clip=0.2):
    logits = torch.tensor(LOGITS, dtype=torch.float64, requires_grad=True)
    policy, value, ratio = ppo_terms(logits, torch.tensor(VALUES, dtype=torch.float64), RANGES, ROWS,
                                     torch.tensor(behavior, dtype=torch.float64), clip)
    policy.backward()
    return policy.item(), value.item(), ratio.tolist(), logits.grad


class PpoTermsTests(unittest.TestCase):
    def test_at_ratio_one_its_gradient_is_the_gae_loss_gradient(self):
        policy, value, ratio, grad = terms(JOINT)
        self.assertAlmostEqual(policy, -(1.5 - 0.5) / 2)  # -mean(r A) at r = 1; only its gradient is GAE's
        self.assertAlmostEqual(value, VALUE)
        self.assertEqual([round(r, 12) for r in ratio], [1.0, 1.0])
        logits = torch.tensor(LOGITS, dtype=torch.float64, requires_grad=True)
        gae_terms(logits, torch.tensor(VALUES, dtype=torch.float64), RANGES, ROWS, 2)[0].backward()
        self.assertTrue(torch.allclose(grad, logits.grad))

    def test_the_clip_stops_the_gradient_past_it(self):
        # Decision 0 (advantage +) at ratio 1.5 is past 1 + clip: clipped, no gradient to its logits;
        # decision 1 (advantage -) at ratio 0.9 is inside: unclipped.
        behavior = [JOINT[0] - math.log(1.5), JOINT[1] - math.log(0.9)]
        policy, _, ratio, grad = terms(behavior)
        self.assertAlmostEqual(ratio[0], 1.5)
        self.assertAlmostEqual(policy, -(1.2 * 1.5 + 0.9 * -0.5) / 2)
        self.assertTrue(torch.all(grad[0:4] == 0) and torch.any(grad[4:7] != 0))


if __name__ == "__main__":
    unittest.main()
