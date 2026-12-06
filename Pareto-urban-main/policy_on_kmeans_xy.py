"""Diagnostic: the trained placement policy restricted to the K-means horizontal sites (it picks h, theta per UAV)."""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kmeans_baseline import kmeans_centers, kmeans_placement
from policy_guided_search import load_learner, resolve_checkpoint
from strict_local_independent_mappo import _copy_tensor, _masked_distribution
from train_strict_local_mappo import cyclic_placement_order
from urban_same_allocator import run_masked
from ver2 import gym_env
torch.set_num_threads(1)
run_dir = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2]); seeds_c = [int(v) for v in sys.argv[3].split(",")]
cfg = json.loads((run_dir / "training_config.json").read_text())
maps = list(cfg["test_seeds"])
env = gym_env(seed=tuple(maps), shuffle_ue_order=not cfg.get("no_shuffle_ue_order", False),
              coordination_mode=cfg.get("coordination_mode", "none"), shared_prb_pool=cfg.get("shared_prb_pool", True),
              channel_model=cfg.get("channel_model", "urban"), channel_seed=int(cfg.get("channel_seed", 0)))
L, _ = load_learner(run_dir, env, resolve_checkpoint(run_dir, None))
cat = env.candidate_positions

@torch.no_grad()
def restricted(obs, order, site_xy):
    actions = np.zeros(L.num_uavs, dtype=np.int64); previous = []
    for u in order:
        o = L._placement_observation_to_tensors(obs[u])
        o["previous_placements"] = torch.stack(previous) if previous else torch.empty((0, 5 + L.num_uavs))
        mask = _copy_tensor(obs[u]["action_mask"][: L.num_candidates], device=L.device, dtype=torch.bool)
        same = torch.as_tensor(np.all(np.isclose(cat[: L.num_candidates, :2], site_xy[u]), axis=1))
        a = int(_masked_distribution(L.placement_actors[u](o), mask & same).probs.argmax())
        actions[u] = a
        previous.append(torch.cat((o["candidate_features"][a], o["agent_id_one_hot"])).clone())
    return actions

with out.open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["map_seed", "channel_seed", "heights", "thetas", "sum_reward", "served_count", "total_used_prbs", "total_used_power_w"])
    for i, s in enumerate(maps):
        order = cyclic_placement_order(i, env.num_uavs)
        env.reset(options={"ue_seed": s})
        centers = kmeans_centers(np.asarray([(u.x_m, u.y_m) for u in env.ues]), env.num_uavs, ue_seed=s)
        base = kmeans_placement(env, centers, height=250.0, theta=30.0, assignment_order=order)
        site_xy = cat[base, :2]
        env.reset(options={"ue_seed": s})
        pl = restricted(env.get_actor_observations(), order, site_xy)
        hs = " ".join(f"{cat[a,2]:g}" for a in pl); ts = " ".join(f"{cat[a,3]:g}" for a in pl)
        for c in seeds_c:
            w.writerow([s, c, hs, ts, *run_masked(env, L, s, c, pl)])
print("done")
