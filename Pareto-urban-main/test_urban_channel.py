import unittest

import numpy as np

import env
from urban_channel import los_probability
from ver2 import gym_env


class UrbanChannelTest(unittest.TestCase):
    def setUp(self):
        self.sim = gym_env(seed=(214,))
        self.catalog = {tuple(row[:4]): i for i, row in enumerate(self.sim.candidate_positions)}
        self.sites = [(500, 500), (200, 200), (800, 200), (200, 800), (800, 800)]

    def place(self, angle=60, channel_seed=7, reverse=False):
        self.sim.reset(options={"ue_seed": 214, "channel_seed": channel_seed})
        order = self.sites[::-1] if reverse else self.sites
        self.sim.step(np.array([self.catalog[x, y, 250, angle] for x, y in order]))
        return self.sim.link_gains.copy()

    def test_same_physical_link_keeps_its_shadowing(self):
        self.assertAlmostEqual(los_probability(30), 0.7309790961)
        wide = self.place()
        np.testing.assert_array_equal(self.place(reverse=True)[::-1], wide)
        narrow = self.place(angle=30)
        covered = narrow > 0
        self.assertTrue(covered.any() and (~covered).any())
        np.testing.assert_allclose(narrow[covered] / wide[covered],
                                   env.antenna_gain(30) / env.antenna_gain(60))
        self.assertFalse(np.array_equal(wide, self.place(channel_seed=8)))
        self.sim.shuffle_ue_order = False
        stable = self.place()
        self.sim.shuffle_ue_order = True
        shuffled = self.place()
        np.testing.assert_array_equal(shuffled, stable[:, [ue.id for ue in self.sim.ues]])

    def test_actor_mask_and_arbiter_share_the_realized_gain(self):
        gains = self.place()
        u, k = np.argwhere(gains > 0)[0]
        self.sim.current_ue = int(k)
        self.assertTrue(np.all(gains[self.sim.link_features[:, :, 1] == 0] == 0))
        normalized = (10 * np.log10(gains[u, k]) - self.sim.MIN_GAIN_DB) / (
            self.sim.MAX_GAIN_DB - self.sim.MIN_GAIN_DB)
        self.assertAlmostEqual(self.sim.link_features[u, k, 2], normalized, places=6)
        pareto = self.sim.pareto_pair_masks[u, k]
        cheapest_power_index = self.sim.num_power_levels
        for n in range(1, self.sim.max_prbs + 1):
            feasible = []
            for i, power in enumerate(self.sim.power_levels_w):
                rate, _ = env.data_rate_mbps(power, n, gains[u, k])
                proposal = self.sim._evaluate_allocation_proposal(u, i, n, power)
                self.assertAlmostEqual(proposal["rate_mbps"], rate)
                if rate >= self.sim.ues[k].require_mbps:
                    feasible.append(i)
            expected = []
            if feasible and feasible[0] < cheapest_power_index:
                cheapest_power_index = feasible[0]
                expected = [feasible[0]]
            self.assertEqual(np.flatnonzero(pareto[n - 1]).tolist(), expected)


if __name__ == "__main__":
    unittest.main()
