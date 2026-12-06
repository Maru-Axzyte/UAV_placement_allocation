"""Search fleet-wide geometry with K-means + greedy under a sampled urban channel."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

from kmeans_baseline import evaluate_greedy_placement, kmeans_centers, kmeans_placement
from urban_channel import parameters
from ver2 import gym_env


def evaluate_pair(environment, map_seed, placement, channel_seeds):
    records = []
    for channel_seed in channel_seeds:
        environment.reset(options={"ue_seed": map_seed, "channel_seed": channel_seed})
        result = evaluate_greedy_placement(environment, placement)
        records.append(dict(channel_seed=channel_seed, served=result["served_count"],
                            prbs=result["total_used_prbs"], power_w=result["total_used_power_w"]))
    return records


def summarize(records, environment):
    served = mean(r["served"] for r in records)
    prbs = mean(r["prbs"] for r in records)
    power = mean(r["power_w"] for r in records)
    return dict(mean_served=served, served_pct=100 * served / environment.num_ues,
                mean_prbs=prbs, mean_power_w=power,
                mean_common_return=served - 0.5 * prbs / environment.total_max_prbs
                                          - 0.5 * power / environment.total_max_power_w)


def search_map(environment, map_index, map_seed, selection_seeds, assessment_seeds):
    environment.reset(options={"ue_seed": map_seed})
    centers = kmeans_centers(np.array([(u.x_m, u.y_m) for u in environment.ues]),
                             environment.num_uavs, ue_seed=map_seed)
    catalog = environment.candidate_positions
    geometries = np.unique(catalog[:, 2:4], axis=0)
    order = np.roll(np.arange(environment.num_uavs), map_index)
    slots = kmeans_placement(environment, centers, height=geometries[0, 0],
                             theta=geometries[0, 1], assignment_order=order)
    xy = catalog[slots, :2]
    lookup = {tuple(row[:4]): i for i, row in enumerate(catalog)}

    def placement(height, theta):
        return np.array([lookup[x, y, height, theta] for x, y in xy])

    trials = []
    for height, theta in geometries:
        records = evaluate_pair(environment, map_seed, placement(height, theta), selection_seeds)
        trials.append(dict(height_m=float(height), theta_deg=float(theta),
                           **summarize(records, environment)))
    best = max(trials, key=lambda r: (round(r["mean_common_return"], 12),
                                      -r["height_m"], -r["theta_deg"]))
    records = evaluate_pair(environment, map_seed, placement(best["height_m"], best["theta_deg"]),
                            assessment_seeds)
    return dict(map_seed=map_seed, xy_m=xy.tolist(), selection_trials=trials,
                height_m=best["height_m"], theta_deg=best["theta_deg"],
                assessment=records, **summarize(records, environment))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", nargs="+", type=int, default=[214, 215],
                        help="UE map seeds, e.g. 214 215 (validation) or 434 435 (test).")
    parser.add_argument("--realizations", type=int, default=3,
                        help="Channel draws per candidate, and fresh draws to assess the selected pair.")
    parser.add_argument("--channel-seed", type=int, default=2027)
    args = parser.parse_args()
    if args.realizations <= 0 or min(args.channel_seed, *args.maps) < 0:
        parser.error("Use positive realizations and nonnegative seeds.")
    if len(set(args.maps)) != len(args.maps):
        parser.error("Map seeds must be distinct.")

    # Interleaving keeps selection and assessment disjoint as the sample count grows.
    selection = [args.channel_seed + 2 * i for i in range(args.realizations)]
    assessment = [s + 1 for s in selection]
    # Match the paper's K-means + greedy bid: n/135 + p/10. The 42 geometries
    # are scored by the paper's common objective in summarize(), as before.
    environment = gym_env(seed=args.maps, channel_model="urban", prb_weight=1.0, power_weight=1.0)
    maps = []
    for i, map_seed in enumerate(args.maps):
        row = search_map(environment, i, map_seed, selection, assessment)
        maps.append(row)
        print(f"Map {map_seed}: {len(row['selection_trials'])} pairs, "
              f"h={row['height_m']:g} m theta={row['theta_deg']:g} deg; "
              f"assessment served={row['mean_served']:.2f}/{environment.num_ues} "
              f"({row['served_pct']:.2f}%)", flush=True)
    summary = summarize([r for m in maps for r in m["assessment"]], environment)
    report = dict(channel_model="urban", urban_parameters=parameters(),
                  selection_channel_seeds=selection, assessment_channel_seeds=assessment,
                  selection_rule="max mean common return, ties favor lower altitude then angle",
                  maps=maps, summary=summary)
    directory = Path(__file__).resolve().parent / "kmeans_urban_results"
    directory.mkdir(exist_ok=True)
    path = directory / f"kmeans_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"Mean served={summary['served_pct']:.2f}%, PRBs={summary['mean_prbs']:.2f}, "
          f"power={summary['mean_power_w']:.3f} W\n{path}")


if __name__ == "__main__":
    main()
