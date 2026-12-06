"""Kiểm chứng đầu vào của actor và mẫu số PPO trong code Pareto chính.

Chạy từ workspace: python -B Notes/kiem_chung_draft_pareto.py
Phép thử dùng môi trường và learner mới cho mục đích kiểm tra phương pháp.
"""

from math import isclose
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Pareto-urban-main"))

import strict_local_independent_mappo as main_policy
from ver2 import gym_env


MAP_SEED = 434
POSITIONS = [
    (0, 500, 290, 50),
    (0, 0, 290, 50),
    (1000, 0, 290, 50),
    (0, 1000, 290, 50),
    (1000, 1000, 290, 50),
]


def new_case():
    sim = gym_env(seed=(MAP_SEED,), channel_model="urban", channel_seed=2027)
    state, _ = sim.reset(options={"ue_seed": MAP_SEED})
    lookup = {tuple(row[:4]): index for index, row in enumerate(sim.candidate_positions)}
    placement = np.asarray([lookup[pose] for pose in POSITIONS], dtype=int)
    agent = main_policy.StrictLocalIndependentMAPPO.from_env(
        sim, embed_dim=16, allocation_ppo_epochs=1, allocation_minibatch_size=50
    )
    return sim, state, placement, agent


def prove_rank():
    sim, state, placement, agent = new_case()
    ue_ids = [ue.id for ue in sim.ues]
    assert ue_ids == np.random.default_rng(MAP_SEED).permutation(sim.num_ues).tolist()
    expected_rank = torch.linspace(0, 1, sim.num_ues)
    seen = {}

    def capture(name):
        def hook(_module, inputs):
            seen[name] = inputs[0].detach().cpu().clone()
        return hook

    obs = sim.get_actor_observations()
    hook = agent.placement_actors[0].ue_encoder.register_forward_pre_hook(capture("placement"))
    try:
        agent.act_placement(
            state, obs, deterministic=True, store_for_update=False,
            selection_order=tuple(range(sim.num_uavs))
        )
    finally:
        hook.remove()
    torch.testing.assert_close(seen["placement"][:, :-1], torch.from_numpy(obs[0]["ue_features"]))
    torch.testing.assert_close(seen["placement"][:, -1], expected_rank)

    state, _, _, _, _ = sim.step(placement)
    obs = sim.get_actor_observations()
    visible = obs[0]["local_ue_mask"].astype(bool)
    assert 0 < int(visible.sum()) < sim.num_ues
    hook = agent.allocation_actors[0].local_ue_encoder.encoder.register_forward_pre_hook(
        capture("allocation")
    )
    try:
        agent.act_allocation(state, obs, deterministic=True, store_for_update=False)
    finally:
        hook.remove()
    torch.testing.assert_close(seen["allocation"][:, :-1], torch.from_numpy(obs[0]["local_ue_features"][visible]))
    torch.testing.assert_close(seen["allocation"][:, -1], expected_rank[visible])
    print("UE IDs for first 5 service positions:", ue_ids[:5])
    print("Placement actual encoder input:", list(seen["placement"].shape),
          "first 5 ranks:", seen["placement"][:5, -1].tolist())
    print("Allocation actual encoder input (UAV 0):", list(seen["allocation"].shape),
          "first 5 retained global positions:", np.flatnonzero(visible)[:5].tolist(),
          "their ranks:", seen["allocation"][:5, -1].tolist())


def prove_actor_average():
    sim, _, placement, agent = new_case()
    sim.step(placement)
    covered = sim.link_features[:, :, 1] > 0
    assert covered[0, 0]
    sim.link_gains[:] = np.where(covered, 1e-13, 0.0)
    sim.link_gains[0, 0] = 5e-10
    safe_gain = np.maximum(sim.link_gains, np.finfo(float).tiny)
    sim.link_features[:, :, 2] = np.clip((10 * np.log10(safe_gain) + 200) / 300, 0, 1)
    sim._build_pareto_pair_masks()
    state = sim._get_obs()
    active = np.zeros(sim.num_uavs, dtype=int)

    for _ in range(sim.num_ues):
        proposals, record = agent.act_allocation(
            state, sim.get_actor_observations(), deterministic=False, store_for_update=True
        )
        active += [len(decision.counterfactual_probabilities) > 1 for decision in record.decisions]
        agent.prepare_counterfactuals(sim, record)
        state, reward, terminated, truncated, _ = sim.step(proposals)
        agent.store_allocation_outcome(record, team_reward=reward, done=terminated or truncated)
    assert active.tolist() == [1, 0, 0, 0, 0]
    assert terminated and not truncated

    # Shift the live policy after rollout so that the clipped surrogate is nonzero.
    with torch.no_grad():
        agent.allocation_actors[0].participate_head.bias[1].add_(0.10)

    real_loss = main_policy.expected_clipped_loss
    values = []

    def observe_loss(*args, **kwargs):
        value, fraction = real_loss(*args, **kwargs)
        values.append(float(value.detach()))
        return value, fraction

    with patch.object(main_policy, "expected_clipped_loss", side_effect=observe_loss):
        metrics = agent.update_allocation_rollout(bootstrap_global_state=None, bootstrap_done=True)
    assert len(values) == 1
    assert metrics["allocation_policy_sample_uses"] == 1
    assert abs(values[0]) > 1e-7
    assert isclose(metrics["allocation_actor_loss"], values[0], rel_tol=1e-7)
    print("Non-forced steps per UAV in 50-step test:", active.tolist())
    print("Actor terms evaluated:", len(values), "actor sample uses:",
          metrics["allocation_policy_sample_uses"])
    print("Reported actor PPO loss, active-state term, all-50-step mean:",
          metrics["allocation_actor_loss"], values[0], values[0] / 50)


if __name__ == "__main__":
    torch.manual_seed(2027)
    torch.set_num_threads(1)
    prove_rank()
    prove_actor_average()
