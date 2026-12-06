"""Same-allocator placement comparison under the urban channel (inference only).

For each map, every fleet-wide (altitude, half-angle) pair at the K-means sites
and the learned placement are run under several channel realizations with
both the trained masked allocator and the greedy allocator. One CSV row per
(map, placement, channel seed, allocator). Selection rules (fixed pair on
validation, Monte Carlo search, oracle search) are applied afterwards by
``urban_same_allocator_summary.py`` so every baseline reuses the same runs.

Channel seeds:
  --eval-seeds       realizations every method is assessed on (test); the
                     training run's own test used seed 2027
  --selection-seeds  independent realizations used only to choose a pair
                     (Monte Carlo search, validation-selected fixed pair)

Placement never observes the channel: the policy's placement observation is
the UE map and candidate set, and K-means uses UE positions only. The
allocators observe realized link gains after placement.

Example (one shard of two, test maps):
  python -B -u urban_same_allocator.py --run-dir training_outputs_pareto_urban_seed2027_710global \
      --split test --shard 0 --num-shards 2 --out urban_same_alloc/test_0.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from kmeans_baseline import evaluate_greedy_placement, kmeans_centers, kmeans_placement  # noqa: E402
from policy_guided_search import load_learner, propose_placement, resolve_checkpoint  # noqa: E402
from strict_local_independent_mappo import evaluate_fixed_placement_episode  # noqa: E402
from train_strict_local_mappo import cyclic_placement_order  # noqa: E402
from ver2 import gym_env  # noqa: E402

FIELDS = (
    "split", "map_seed", "problem_index", "placement", "height_m", "theta_deg",
    "channel_seed", "allocator", "sum_reward", "served_count", "total_used_prbs",
    "total_used_power_w", "uav_heights", "uav_thetas", "wall_s",
)


def parse_ints(raw: str) -> list[int]:
    return [int(v) for v in raw.split(",") if v.strip()]


def run_masked(env, learner, map_seed, channel_seed, placement):
    env.channel_seed = int(channel_seed)  # evaluate_fixed_placement_episode resets with ue_seed only
    m = evaluate_fixed_placement_episode(env, learner, ue_seed=int(map_seed), placement_actions=placement)
    info = m["final_info"]
    return (float(m["placement_return"]), int(m["served_count"]),
            int(info["total_used_prbs"]), float(info["total_used_power_w"]))


def run_greedy(env, map_seed, channel_seed, placement):
    env.reset(options={"ue_seed": int(map_seed), "channel_seed": int(channel_seed)})
    m = evaluate_greedy_placement(env, placement)
    return (float(m["sum_reward"]), int(m["served_count"]),
            int(m["total_used_prbs"]), float(m["total_used_power_w"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--split", choices=("test", "validation"), required=True)
    p.add_argument("--eval-seeds", type=parse_ints, default=parse_ints("2027,2028,2030,2032,2034"))
    p.add_argument("--selection-seeds", type=parse_ints, default=parse_ints("2029,2031,2033"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-maps", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--torch-num-threads", type=int, default=1)
    args = p.parse_args()
    if set(args.eval_seeds) & set(args.selection_seeds):
        p.error("evaluation and selection channel seeds must be disjoint")
    torch.set_num_threads(args.torch_num_threads)

    run_dir = Path(args.run_dir).resolve()
    cfg = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    seeds = list(cfg["test_seeds"] if args.split == "test" else cfg["validation_seeds"])
    if args.max_maps:
        seeds = seeds[: args.max_maps]
    # Validation maps are only used to pick a fixed pair, so they need selection seeds only.
    channel_seeds = (args.eval_seeds + args.selection_seeds) if args.split == "test" else args.selection_seeds
    env = gym_env(
        seed=tuple(seeds),
        shuffle_ue_order=not bool(cfg.get("no_shuffle_ue_order", False)),
        coordination_mode=str(cfg.get("coordination_mode", "none")),
        shared_prb_pool=bool(cfg.get("shared_prb_pool", True)),
        channel_model=str(cfg.get("channel_model", "urban")),
        channel_seed=int(cfg.get("channel_seed", 0)),
    )
    learner, episode = load_learner(run_dir, env, resolve_checkpoint(run_dir, None))
    catalog = env.candidate_positions
    pairs = [(float(h), float(t)) for h, t in np.unique(catalog[:, 2:4], axis=0)]
    lookup = {tuple(float(v) for v in row[:4]): i for i, row in enumerate(catalog)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    jobs = [(i, s) for i, s in enumerate(seeds)][args.shard::args.num_shards]
    print(f"checkpoint {episode}; {args.split}: {len(jobs)} maps x ({len(pairs)} pairs + policy) x "
          f"{len(channel_seeds)} channel seeds x 2 allocators", flush=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for done, (problem_index, map_seed) in enumerate(jobs, 1):
            order = cyclic_placement_order(problem_index, env.num_uavs)
            env.reset(options={"ue_seed": int(map_seed)})
            centers = kmeans_centers(np.asarray([(u.x_m, u.y_m) for u in env.ues]),
                                     env.num_uavs, ue_seed=int(map_seed))
            base = kmeans_placement(env, centers, height=pairs[0][0], theta=pairs[0][1],
                                    assignment_order=order)
            xy = catalog[base, :2]
            candidates = []
            for h, t in pairs:
                placement = np.asarray([lookup[(float(x), float(y), h, t)] for x, y in xy], dtype=np.int64)
                candidates.append(("kmeans", h, t, placement))
            if args.split == "test":
                env.reset(options={"ue_seed": int(map_seed)})
                observations = env.get_actor_observations()
                own, _ = propose_placement(learner, observations, order, temperature=None, generator=None)
                candidates.append(("policy", float("nan"), float("nan"), own))
            for kind, h, t, placement in candidates:
                heights = " ".join(f"{catalog[a, 2]:g}" for a in placement)
                thetas = " ".join(f"{catalog[a, 3]:g}" for a in placement)
                for c in channel_seeds:
                    for allocator in ("masked", "greedy"):
                        t0 = time.perf_counter()
                        if allocator == "masked":
                            r = run_masked(env, learner, map_seed, c, placement)
                        else:
                            r = run_greedy(env, map_seed, c, placement)
                        writer.writerow({
                            "split": args.split, "map_seed": map_seed, "problem_index": problem_index,
                            "placement": kind, "height_m": h, "theta_deg": t, "channel_seed": c,
                            "allocator": allocator, "sum_reward": r[0], "served_count": r[1],
                            "total_used_prbs": r[2], "total_used_power_w": r[3],
                            "uav_heights": heights, "uav_thetas": thetas,
                            "wall_s": time.perf_counter() - t0,
                        })
            handle.flush()
            print(f"  {done}/{len(jobs)} map {map_seed} ({time.perf_counter() - started:.0f}s)", flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
