import unittest
from unittest.mock import patch

import numpy as np
import torch

from learning_credit import centered_action_values, expected_clipped_loss
from strict_local_independent_mappo import StrictLocalIndependentMAPPO
from ver2 import gym_env


class FeasibleAllocationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2027)
        self.sim = gym_env(seed=(214,), channel_seed=2027)
        self.sim.reset(options={"ue_seed": 214})
        sites = [(500, 500), (200, 200), (800, 200), (200, 800), (800, 800)]
        positions = {tuple(row[:4]): i for i, row in enumerate(self.sim.candidate_positions)}
        self.state, *_ = self.sim.step(np.array([positions[x, y, 250, 60] for x, y in sites]))
        # Find a real urban link with two rate-feasible powers at the same PRB count.
        self.u, k, self.n = map(int, np.argwhere(self.sim.feasible_pair_masks.sum(axis=-1) >= 2)[0])
        while self.sim.current_ue < k:
            self.state, *_ = self.sim.step(np.zeros((self.sim.num_uavs, 3), dtype=int))
        self.low, self.high = map(int, np.flatnonzero(self.sim.feasible_pair_masks[self.u, k, self.n])[[0, -1]])
        self.policy = StrictLocalIndependentMAPPO.from_env(self.sim, embed_dim=16)

    def test_dominated_power_is_selectable_and_receives_counterfactual_credit(self):
        actor = self.policy.allocation_actors[self.u]
        # Make just this UAV bid, and make its preferred bid the dominated one.
        with torch.no_grad():
            for bidder in self.policy.allocation_actors:
                bidder.participate_head.weight.zero_()
                bidder.participate_head.bias.copy_(torch.tensor([2., 0.]))
            actor.participate_head.bias.copy_(torch.tensor([0., 2.]))
            for head, index in ((actor.prb_head[-1], self.n), (actor.power_head[-1], self.high)):
                head.weight.zero_()
                head.bias.zero_()
                head.bias[index] = 2.

        actions, record = self.policy.act_allocation(
            self.state, self.sim.get_actor_observations(), deterministic=True
        )
        np.testing.assert_array_equal(actions[self.u], [1, self.n, self.high])
        self.assertEqual(actions[:, 0].sum(), 1)
        decision = record.decisions[self.u]
        catalog = decision.counterfactual_actions
        expected_pairs = torch.nonzero(decision.pair_mask, as_tuple=False)
        torch.testing.assert_close(catalog[0], torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(catalog[1:, 1:], expected_pairs)
        old = decision.counterfactual_probabilities
        self.assertTrue(bool((old > 0).all()))
        torch.testing.assert_close(old.sum(), torch.tensor(1.))
        log_prob, entropy, h_bid, h_prb, h_power = self.policy._allocation_policy_terms(actor, decision)
        torch.testing.assert_close(log_prob, decision.old_log_prob)
        torch.testing.assert_close(entropy, h_bid + h_prb + h_power)
        self.assertGreater(h_power.item(), 0.)

        before = (self.sim.current_ue, self.sim.shared_prbs_remaining)
        power_before = self.sim.remaining_power_w.copy()
        with patch.object(self.sim, "preview_allocation_step", wraps=self.sim.preview_allocation_step) as preview:
            self.policy.prepare_counterfactuals(self.sim, record)
            self.assertGreater(preview.call_count, 1)
        self.assertEqual((self.sim.current_ue, self.sim.shared_prbs_remaining), before)
        np.testing.assert_array_equal(self.sim.remaining_power_w, power_before)
        rewards = record.outcome_rewards[decision.counterfactual_outcomes]
        bids = (catalog[:, 0] == 1) & (catalog[:, 1] == self.n)
        self.assertGreater(rewards[bids & (catalog[:, 2] == self.low)].item(),
                           rewards[bids & (catalog[:, 2] == self.high)].item())
        advantages = centered_action_values(rewards, old)
        self.assertAlmostEqual((old * advantages).sum().item(), 0., places=6)
        _, probabilities = self.policy._allocation_action_catalog(
            actor, decision.observation, decision.action_mask, decision.pair_mask)
        loss, _ = expected_clipped_loss(probabilities, old, advantages, self.policy.clip_epsilon)
        power_grad, = torch.autograd.grad(loss, actor.power_head[-1].bias)
        self.assertGreater(power_grad.abs().max().item(), 1e-8)
        _, reward, terminated, truncated, _ = self.sim.step(actions)
        self.policy.store_allocation_outcome(record, team_reward=reward, done=terminated or truncated)

    def test_remaining_budgets_and_forced_rejection(self):
        self.sim.remaining_power_w[self.u] = self.sim.power_levels_w[self.low]
        self.sim.shared_prbs_remaining = self.n + 1
        pairs = self.sim.get_allocation_action_masks()["pair"][self.u]
        self.assertTrue(pairs[self.n, self.low])
        self.assertFalse(pairs[self.n, self.high])
        self.assertFalse(pairs[self.n + 1:].any())

        self.sim.shared_prbs_remaining = 0
        actions, record = self.policy.act_allocation(self.sim._get_obs(), self.sim.get_actor_observations())
        self.assertFalse(actions.any())
        for actor, decision in zip(self.policy.allocation_actors, record.decisions):
            torch.testing.assert_close(decision.counterfactual_probabilities, torch.ones(1))
            *_, h_power = self.policy._allocation_policy_terms(actor, decision)
            self.assertEqual(h_power.item(), 0.)


if __name__ == "__main__":
    unittest.main()
