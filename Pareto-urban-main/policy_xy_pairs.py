"""Diagnostic: the learned policy's horizontal sites with each fleet-wide (h, theta) pair (masked allocator)."""
import csv, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy_guided_search import load_learner, propose_placement, resolve_checkpoint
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
learner, _ = load_learner(run_dir, env, resolve_checkpoint(run_dir, None))
cat = env.candidate_positions
pairs = [(float(h), float(t)) for h, t in np.unique(cat[:, 2:4], axis=0)]
lookup = {tuple(float(v) for v in row[:4]): i for i, row in enumerate(cat)}
t0 = time.perf_counter()
with out.open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["map_seed", "height_m", "theta_deg", "channel_seed", "sum_reward", "served_count", "total_used_prbs", "total_used_power_w"])
    for i, s in enumerate(maps):
        env.reset(options={"ue_seed": s})
        own, _ = propose_placement(learner, env.get_actor_observations(), cyclic_placement_order(i, env.num_uavs), temperature=None, generator=None)
        xy = cat[own, :2]
        for h, t in pairs:
            pl = np.asarray([lookup[(float(x), float(y), h, t)] for x, y in xy], dtype=np.int64)
            for c in seeds_c:
                w.writerow([s, h, t, c, *run_masked(env, learner, s, c, pl)])
        f.flush(); print(f"{i+1}/{len(maps)} ({time.perf_counter()-t0:.0f}s)", flush=True)
