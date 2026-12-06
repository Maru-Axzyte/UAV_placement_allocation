"""End-to-end online runtime per map for the main-table methods (urban channel).

Protocol (as in the paper's Table 2): the first 10 test maps, 3 repetitions,
one CPU thread, one untimed warm-up per method. Each timed call covers the
whole online decision for one map, from reset to the final allocation run:

  ours                       reset, learned placement pass, 1 masked allocation run
  kmeans_fixed_masked        reset, K-means, fixed (290 m, 50 deg), 1 masked run
  kmeans_fixed_greedy        reset, K-means, fixed (290 m, 50 deg), 1 greedy run
  kmeans_mc_search_greedy    reset, K-means, 42 pairs x M selection draws scored
                             with greedy, then 1 greedy run of the chosen pair
  kmeans_oracle_greedy       reset, K-means, 42 greedy runs on the evaluation draw
  kmeans_oracle_masked       reset, K-means, 42 masked runs on the evaluation draw
                             (oracle rows are upper bounds; not implementable)

Checkpoint loading is excluded. Run it when no training is using the CPU.

  python -B -u benchmark_urban.py training_outputs_pareto_urban_seed2027_710global
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from kmeans_baseline import kmeans_centers, kmeans_placement  # noqa: E402
from policy_guided_search import load_learner, propose_placement, resolve_checkpoint  # noqa: E402
from train_strict_local_mappo import cyclic_placement_order  # noqa: E402
from urban_same_allocator import run_greedy, run_masked  # noqa: E402
from ver2 import gym_env  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir")
    p.add_argument("--maps", type=int, default=10)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--selection-seeds", default="2029,2031,2033")
    p.add_argument("--fixed-pair", default="290,50")
    p.add_argument("--skip-oracle", action="store_true")
    p.add_argument("--only", default="", help="comma-separated subset of methods to time")
    p.add_argument("--torch-num-threads", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(args.torch_num_threads)
    sel_seeds = [int(v) for v in args.selection_seeds.split(",")]
    fh, ft = (float(v) for v in args.fixed_pair.split(","))

    run_dir = Path(args.run_dir).resolve()
    cfg = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    maps = list(cfg["test_seeds"])[: args.maps]
    env = gym_env(
        seed=tuple(maps),
        shuffle_ue_order=not bool(cfg.get("no_shuffle_ue_order", False)),
        coordination_mode=str(cfg.get("coordination_mode", "none")),
        shared_prb_pool=bool(cfg.get("shared_prb_pool", True)),
        channel_model=str(cfg.get("channel_model", "urban")),
        channel_seed=int(cfg.get("channel_seed", 0)),
    )
    learner, _ = load_learner(run_dir, env, resolve_checkpoint(run_dir, None))
    pairs = [(float(h), float(t)) for h, t in np.unique(env.candidate_positions[:, 2:4], axis=0)]
    c = args.eval_seed

    def kmeans_sites(i, s):
        env.reset(options={"ue_seed": s, "channel_seed": c})
        centers = kmeans_centers(np.asarray([(u.x_m, u.y_m) for u in env.ues]), env.num_uavs, ue_seed=s)
        return centers, cyclic_placement_order(i, env.num_uavs)

    def place(centers, order, h, t):
        return kmeans_placement(env, centers, height=h, theta=t, assignment_order=order)

    def ours(i, s):
        env.reset(options={"ue_seed": s, "channel_seed": c})
        pl, _ = propose_placement(learner, env.get_actor_observations(), cyclic_placement_order(i, env.num_uavs),
                                  temperature=None, generator=None)
        return run_masked(env, learner, s, c, pl)

    def fixed_masked(i, s):
        centers, order = kmeans_sites(i, s)
        return run_masked(env, learner, s, c, place(centers, order, fh, ft))

    def fixed_greedy(i, s):
        centers, order = kmeans_sites(i, s)
        return run_greedy(env, s, c, place(centers, order, fh, ft))

    def mc_greedy(i, s):
        centers, order = kmeans_sites(i, s)
        best, best_j = None, -np.inf
        for h, t in pairs:
            pl = place(centers, order, h, t)
            j = np.mean([run_greedy(env, s, d, pl)[0] for d in sel_seeds])
            if j > best_j + 1e-12:
                best, best_j = pl, j
        return run_greedy(env, s, c, best)

    def oracle_masked(i, s):
        centers, order = kmeans_sites(i, s)
        return max((run_masked(env, learner, s, c, place(centers, order, h, t)) for h, t in pairs),
                   key=lambda r: r[0])

    def oracle_greedy(i, s):
        centers, order = kmeans_sites(i, s)
        return max((run_greedy(env, s, c, place(centers, order, h, t)) for h, t in pairs),
                   key=lambda r: r[0])

    methods = {
        "ours": ours,
        "kmeans_fixed_masked": fixed_masked,
        "kmeans_fixed_greedy": fixed_greedy,
        "kmeans_mc_search_greedy": mc_greedy,
    }
    if not args.skip_oracle:
        methods["kmeans_oracle_greedy"] = oracle_greedy
        methods["kmeans_oracle_masked"] = oracle_masked
    if args.only:
        methods = {k: v for k, v in methods.items() if k in args.only.split(",")}

    results = {}
    for name, fn in methods.items():
        fn(0, maps[0])  # warm-up, not timed
        wall, cpu = [], []
        for _ in range(args.repeats):
            for i, s in enumerate(maps):
                w0, c0 = time.perf_counter(), time.process_time()
                fn(i, s)
                wall.append(time.perf_counter() - w0)
                cpu.append(time.process_time() - c0)
        results[name] = {"wall_s_per_map": float(np.mean(wall)), "cpu_s_per_map": float(np.mean(cpu)),
                         "timed_maps": len(wall)}
        print(f"{name:<26} wall {np.mean(wall):8.3f} s/map   cpu {np.mean(cpu):8.3f} s/map", flush=True)
    out = run_dir / ("urban_benchmark.json" if not args.only else f"urban_benchmark_{args.only.replace(',', '_')}.json")
    out.write_text(json.dumps({"protocol": {"maps": maps, "repeats": args.repeats, "threads": torch.get_num_threads(),
                                            "eval_channel_seed": c, "selection_seeds": sel_seeds,
                                            "fixed_pair": [fh, ft]}, "results": results}, indent=2), encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
