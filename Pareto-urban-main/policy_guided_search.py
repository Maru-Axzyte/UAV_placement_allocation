"""Policy-guided placement search for trained Pareto-masked MAPPO checkpoints.

The trained placement policy proposes up to ``k`` distinct fleet placements for
each test map. The trained (deterministic) allocator runs once per proposal and
the proposal with the highest team return J_our is kept. ``k = 1`` is exactly the
single-pass policy reported in the paper (deterministic placement under the
evaluation's cyclic UAV order), so the curve starts at the published numbers.

Nothing is trained and no checkpoint or existing output is modified. Results go
to ``<run-dir>/<--run-subdir>/`` (default ``policy_guided_search``) (one folder per run directory) and, when
several run directories are given, an across-seed summary and a figure go to
``--output-dir``.

Candidate order (``--candidates``):
  orders         deterministic placement under the U right-cyclic UAV orders,
                 starting with the evaluation order (at most U candidates)
  sample         deterministic evaluation-order placement, then temperature
                 samples (UAV order cycles with the sample index)
  orders+sample  the U deterministic orders first, then temperature samples
                 (default)

Duplicate placements are skipped, so ``k`` always counts distinct allocation
runs. Proposals are generated in a fixed order that does not depend on ``k``;
the result for k is therefore the best of the first k proposals, which lets one
pass with k_max produce the whole curve. Runtime is measured separately by
``--benchmark-maps``: the complete search (reset, proposals, k allocation runs
and selection) is timed end to end for every k, single-threaded by default.

Example (PowerShell, from this folder):

  python -B -u policy_guided_search.py `
      --run-dirs training_outputs_pareto_w05_seed2027_710global `
                 training_outputs_pareto_w05_seed2028_710global_manual `
                 training_outputs_pareto_w05_seed2029_710global_manual `
      --output-dir policy_guided_search_results

Quick smoke test (a few minutes):

  python -B -u policy_guided_search.py `
      --run-dirs training_outputs_pareto_w05_seed2027_710global `
      --max-maps 5 --k-values 1,2,5 --benchmark-maps 2 --benchmark-repeats 1 `
      --output-dir pgs_smoke
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path, PureWindowsPath
from typing import Any, Iterator, Sequence

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from strict_local_independent_mappo import (  # noqa: E402
    StrictLocalIndependentMAPPO,
    _copy_tensor,
    _masked_distribution,
    evaluate_fixed_placement_episode,
)
from train_strict_local_mappo import (  # noqa: E402
    DEFAULT_TEST_SEEDS,
    cyclic_placement_order,
    format_placement_order,
)
from ver2 import gym_env  # noqa: E402

# Table 2 of the ICISN draft (single-thread CPU, s/map; served %). "Our placement
# + greedy" (0.189 s, 93.72%) is an allocation ablation and is left off the figure.
# Label offsets are in points relative to the marker.
PAPER_BASELINES = (
    {"label": "K-means search + MAPPO", "wall_s": 11.613, "served_pct": 98.80,
     "marker": "s", "offset": (-6, -11), "ha": "right"},
    {"label": "K-means search + greedy", "wall_s": 2.425, "served_pct": 98.76,
     "marker": "D", "offset": (0, 7), "ha": "center"},
    {"label": "K-means fixed + MAPPO", "wall_s": 0.393, "served_pct": 97.36,
     "marker": "^", "offset": (6, -3), "ha": "left"},
    {"label": "MAPPO (no Pareto mask)", "wall_s": 0.504, "served_pct": 96.40,
     "marker": "v", "offset": (6, -3), "ha": "left"},
)

CANDIDATE_FIELDS = (
    "ue_seed", "problem_index", "candidate_index", "source", "uav_order",
    "temperature", "placement_actions", "placement_log_prob", "sum_reward",
    "served_count", "served_pct", "total_used_prbs", "total_used_power_w",
    "proposal_wall_s", "allocation_wall_s",
)
BY_K_FIELDS = (
    "ue_seed", "problem_index", "k", "distinct_candidates", "selected_index",
    "selected_source", "sum_reward", "served_count", "served_pct",
    "total_used_prbs", "total_used_power_w", "estimated_wall_s",
)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def parse_int_list(raw: str) -> tuple[int, ...]:
    values = tuple(int(part) for part in raw.split(",") if part.strip())
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected positive comma-separated integers")
    return tuple(sorted(set(values)))


def parse_seed_list(raw: str) -> tuple[int, ...]:
    values = tuple(int(part) for part in raw.split(",") if part.strip())
    if not values or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("expected distinct comma-separated seeds")
    return values  # order matters: it sets each map's cyclic UAV order


def resolve_checkpoint(run_dir: Path, explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = run_dir / path
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    summary_path = run_dir / "best_validation_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"{summary_path} is missing; pass --checkpoint explicitly"
        )
    stored = json.loads(summary_path.read_text(encoding="utf-8"))["checkpoint_path"]
    candidates = [Path(stored)]
    name = PureWindowsPath(stored).name if "\\" in stored else Path(stored).name
    candidates.append(run_dir / "checkpoints" / name)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Best-validation checkpoint not found at {stored} or {candidates[-1]}"
    )


def build_environment(config: dict[str, Any], seeds: Sequence[int]) -> gym_env:
    return gym_env(
        seed=tuple(int(seed) for seed in seeds),
        shuffle_ue_order=not bool(config.get("no_shuffle_ue_order", False)),
        coordination_mode=str(config.get("coordination_mode", "none")),
        shared_prb_pool=bool(config.get("shared_prb_pool", True)),
    )


def load_learner(
    run_dir: Path, environment: gym_env, checkpoint: Path
) -> tuple[StrictLocalIndependentMAPPO, int]:
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    keys = (
        "embed_dim", "num_heads", "actor_lr", "critic_lr",
        "placement_entropy_coef", "placement_popart_beta",
        "allocation_entropy_coef", "gamma", "placement_batch_episodes",
        "placement_minibatch_size", "placement_ppo_epochs",
        "allocation_ppo_epochs", "allocation_minibatch_size", "target_kl",
    )
    kwargs = {key: config[key] for key in keys if key in config}
    learner = StrictLocalIndependentMAPPO.from_env(
        environment, device=torch.device("cpu"), **kwargs
    )
    episode = learner.load_checkpoint(checkpoint, map_location="cpu")
    learner.eval()
    return learner, int(episode)


# --------------------------------------------------------------------------
# Proposals
# --------------------------------------------------------------------------

@torch.no_grad()
def propose_placement(
    learner: StrictLocalIndependentMAPPO,
    actor_observations: Sequence[dict[str, Any]],
    order: Sequence[int],
    *,
    temperature: float | None,
    generator: torch.Generator | None,
) -> tuple[np.ndarray, float]:
    """Mirror ``act_placement``; ``temperature=None`` takes the argmax.

    Returns the joint placement (indexed by UAV) and the summed log-probability
    of the chosen candidates under the untempered policy.
    """

    num_uavs = learner.num_uavs
    actions = np.zeros(num_uavs, dtype=np.int64)
    available = torch.ones(learner.num_candidates, dtype=torch.bool, device=learner.device)
    previous: list[torch.Tensor] = []
    log_prob = 0.0
    for uav_index in order:
        actor = learner.placement_actors[uav_index]
        raw = actor_observations[uav_index]
        observation = learner._placement_observation_to_tensors(raw)
        observation["previous_placements"] = (
            torch.stack(previous)
            if previous
            else torch.empty((0, 5 + num_uavs), device=learner.device)
        )
        mask = _copy_tensor(
            raw["action_mask"][: learner.num_candidates],
            device=learner.device,
            dtype=torch.bool,
        ) & available
        logits = actor(observation)
        distribution = _masked_distribution(logits, mask)
        if temperature is None:
            action = distribution.probs.argmax(dim=-1)
        else:
            tempered = _masked_distribution(logits / float(temperature), mask)
            action = torch.multinomial(tempered.probs, 1, generator=generator).squeeze(-1)
        log_prob += float(distribution.log_prob(action).item())
        actions[uav_index] = int(action.item())
        previous.append(
            torch.cat(
                (observation["candidate_features"][action], observation["agent_id_one_hot"])
            ).clone()
        )
        selected_xyz = observation["candidate_features"][action, :3]
        same_xyz = torch.isclose(
            observation["candidate_features"][:, :3],
            selected_xyz.unsqueeze(0),
            rtol=0.0,
            atol=1e-7,
        ).all(dim=-1)
        available &= ~same_xyz
    return actions, log_prob


def iter_candidates(
    learner: StrictLocalIndependentMAPPO,
    actor_observations: Sequence[dict[str, Any]],
    *,
    problem_index: int,
    ue_seed: int,
    mode: str,
    temperature: float,
    sample_seed: int,
    max_sample_attempts: int,
) -> Iterator[dict[str, Any]]:
    """Yield distinct proposals in a fixed, k-independent order."""

    num_uavs = learner.num_uavs
    seen: set[tuple[int, ...]] = set()
    deterministic_offsets = range(num_uavs) if mode in ("orders", "orders+sample") else range(1)
    for offset in deterministic_offsets:
        order = cyclic_placement_order(problem_index + offset, num_uavs)
        actions, log_prob = propose_placement(
            learner, actor_observations, order, temperature=None, generator=None
        )
        key = tuple(int(value) for value in actions)
        if key in seen:
            continue
        seen.add(key)
        yield {
            "actions": actions, "log_prob": log_prob, "order": order,
            "source": "policy" if offset == 0 else f"order+{offset}",
            "temperature": "",
        }
    if mode == "orders":
        return
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(sample_seed) * 1_000_003 + int(ue_seed))
    for attempt in range(max_sample_attempts):
        order = cyclic_placement_order(problem_index + attempt, num_uavs)
        actions, log_prob = propose_placement(
            learner, actor_observations, order,
            temperature=temperature, generator=generator,
        )
        key = tuple(int(value) for value in actions)
        if key in seen:
            continue
        seen.add(key)
        yield {
            "actions": actions, "log_prob": log_prob, "order": order,
            "source": "sample", "temperature": float(temperature),
        }


def placement_observations(environment: gym_env, ue_seed: int) -> list[dict[str, Any]]:
    environment.reset(options={"ue_seed": int(ue_seed)})
    return copy.deepcopy(environment.get_actor_observations())


def policy_guided_search(
    environment: gym_env,
    learner: StrictLocalIndependentMAPPO,
    *,
    ue_seed: int,
    problem_index: int,
    k: int,
    args: argparse.Namespace,
    record: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the complete search for one map; best J over the first k proposals."""

    started = time.perf_counter()
    observations = placement_observations(environment, ue_seed)
    best: dict[str, Any] | None = None
    proposals = iter_candidates(
        learner, observations,
        problem_index=problem_index, ue_seed=ue_seed, mode=args.candidates,
        temperature=args.temperature, sample_seed=args.sample_seed,
        max_sample_attempts=args.max_sample_attempts,
    )
    count = 0
    while count < k:
        proposal_started = time.perf_counter()
        try:
            proposal = next(proposals)
        except StopIteration:
            break
        proposal_wall = time.perf_counter() - proposal_started
        allocation_started = time.perf_counter()
        metrics = evaluate_fixed_placement_episode(
            environment, learner, ue_seed=int(ue_seed),
            placement_actions=proposal["actions"],
        )
        allocation_wall = time.perf_counter() - allocation_started
        info = metrics["final_info"]
        result = {
            "candidate_index": count,
            "source": proposal["source"],
            "uav_order": format_placement_order(proposal["order"]),
            "temperature": proposal["temperature"],
            "placement_actions": " ".join(str(int(v)) for v in proposal["actions"]),
            "placement_log_prob": proposal["log_prob"],
            "sum_reward": float(metrics["placement_return"]),
            "served_count": int(metrics["served_count"]),
            "served_pct": 100.0 * float(metrics["served_ratio"]),
            "total_used_prbs": int(info["total_used_prbs"]),
            "total_used_power_w": float(info["total_used_power_w"]),
            "proposal_wall_s": proposal_wall,
            "allocation_wall_s": allocation_wall,
        }
        if record is not None:
            record.append(result)
        # Ties keep the earlier proposal (the policy's own choice first).
        if best is None or result["sum_reward"] > best["sum_reward"] + 1e-12:
            best = result
        count += 1
    if best is None:
        raise RuntimeError(f"No placement proposal for UE seed {ue_seed}")
    return {**best, "distinct_candidates": count, "wall_s": time.perf_counter() - started}


# --------------------------------------------------------------------------
# Per-run evaluation and benchmark
# --------------------------------------------------------------------------

def best_of_prefix(candidates: Sequence[dict[str, Any]], k: int) -> dict[str, Any]:
    best = None
    for row in candidates[:k]:
        if best is None or row["sum_reward"] > best["sum_reward"] + 1e-12:
            best = row
    return best


def write_csv(path: Path, fields: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evaluate_run(run_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    seeds = tuple(int(s) for s in (args.test_seeds or config.get("test_seeds") or DEFAULT_TEST_SEEDS))
    if args.max_maps:
        seeds = seeds[: args.max_maps]
    environment = build_environment(config, seeds)
    checkpoint = resolve_checkpoint(run_dir, args.checkpoint)
    learner, episode = load_learner(run_dir, environment, checkpoint)
    out_dir = run_dir / args.run_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    k_values = args.k_values
    k_max = max(k_values)
    training_seed = config.get("training_seed")
    print(f"[{run_dir.name}] checkpoint episode {episode}, {len(seeds)} maps, k={list(k_values)}", flush=True)

    # Sanity: k = 1 must reproduce the deterministic evaluation placement.
    probe = placement_observations(environment, seeds[0])
    reference = learner.act_placement(
        environment._get_obs(), probe, deterministic=True, store_for_update=False,
        selection_order=cyclic_placement_order(0, learner.num_uavs),
    )
    mine, _ = propose_placement(
        learner, probe, cyclic_placement_order(0, learner.num_uavs),
        temperature=None, generator=None,
    )
    if not np.array_equal(reference, mine):
        raise RuntimeError("Proposal code does not reproduce act_placement; aborting")

    candidate_rows: list[dict[str, Any]] = []
    by_k_rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for problem_index, ue_seed in enumerate(seeds):
        record: list[dict[str, Any]] = []
        policy_guided_search(
            environment, learner, ue_seed=ue_seed, problem_index=problem_index,
            k=k_max, args=args, record=record,
        )
        for row in record:
            candidate_rows.append({"ue_seed": ue_seed, "problem_index": problem_index, **row})
        elapsed = 0.0
        for k in k_values:
            best = best_of_prefix(record, k)
            used = record[:k]
            elapsed = sum(r["proposal_wall_s"] + r["allocation_wall_s"] for r in used)
            by_k_rows.append({
                "ue_seed": ue_seed, "problem_index": problem_index, "k": k,
                "distinct_candidates": len(used),
                "selected_index": best["candidate_index"],
                "selected_source": best["source"],
                "sum_reward": best["sum_reward"],
                "served_count": best["served_count"],
                "served_pct": best["served_pct"],
                "total_used_prbs": best["total_used_prbs"],
                "total_used_power_w": best["total_used_power_w"],
                "estimated_wall_s": elapsed,
            })
        k1 = record[0]
        print(
            f"  map {problem_index + 1:>2}/{len(seeds)} seed {ue_seed}: "
            f"k=1 served {k1['served_count']}, k={k_max} served "
            f"{best_of_prefix(record, k_max)['served_count']} "
            f"({len(record)} distinct, {time.perf_counter() - started:.0f}s)",
            flush=True,
        )
    write_csv(out_dir / "candidates.csv", CANDIDATE_FIELDS, candidate_rows)
    write_csv(out_dir / "by_k.csv", BY_K_FIELDS, by_k_rows)

    summary_by_k = {}
    for k in k_values:
        rows = [r for r in by_k_rows if r["k"] == k]
        summary_by_k[str(k)] = {
            "maps": len(rows),
            "mean_served_pct": float(np.mean([r["served_pct"] for r in rows])),
            "mean_sum_reward": float(np.mean([r["sum_reward"] for r in rows])),
            "mean_total_used_prbs": float(np.mean([r["total_used_prbs"] for r in rows])),
            "mean_total_used_power_w": float(np.mean([r["total_used_power_w"] for r in rows])),
            "mean_distinct_candidates": float(np.mean([r["distinct_candidates"] for r in rows])),
            "maps_with_fewer_than_k_candidates": int(sum(r["distinct_candidates"] < k for r in rows)),
            "fraction_selected_not_policy": float(np.mean([r["selected_index"] != 0 for r in rows])),
            "mean_estimated_wall_s": float(np.mean([r["estimated_wall_s"] for r in rows])),
        }

    benchmark = None
    if args.benchmark_maps and (args.benchmark_all_runs or args.is_first_run):
        benchmark = run_benchmark(environment, learner, seeds, args)
        (out_dir / "benchmark.json").write_text(json.dumps(benchmark, indent=2), encoding="utf-8")

    summary = {
        "run_dir": str(run_dir),
        "training_seed": training_seed,
        "checkpoint": str(checkpoint),
        "checkpoint_episode": episode,
        "test_seeds": list(seeds),
        "candidates": args.candidates,
        "temperature": args.temperature,
        "sample_seed": args.sample_seed,
        "selection": "highest team return J_our over the first k distinct proposals; ties keep the earlier proposal",
        "torch_num_threads": torch.get_num_threads(),
        "evaluation_wall_s": time.perf_counter() - started,
        "by_k": summary_by_k,
        "benchmark": benchmark,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{run_dir.name}] wrote {out_dir}", flush=True)
    for k in k_values:
        s = summary_by_k[str(k)]
        print(
            f"  k={k:>2}: served {s['mean_served_pct']:.2f}%  J {s['mean_sum_reward']:.3f}  "
            f"PRB {s['mean_total_used_prbs']:.2f}  P {s['mean_total_used_power_w']:.3f} W  "
            f"distinct {s['mean_distinct_candidates']:.2f}",
            flush=True,
        )
    return summary


def run_benchmark(
    environment: gym_env,
    learner: StrictLocalIndependentMAPPO,
    seeds: Sequence[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Time the complete search end to end, as in the paper's protocol."""

    maps = tuple(seeds[: args.benchmark_maps])
    policy_guided_search(environment, learner, ue_seed=maps[0], problem_index=0, k=1, args=args)
    results = {}
    for k in args.k_values:
        wall, cpu = [], []
        for _ in range(args.benchmark_repeats):
            for problem_index, ue_seed in enumerate(maps):
                wall_started, cpu_started = time.perf_counter(), time.process_time()
                policy_guided_search(
                    environment, learner, ue_seed=ue_seed,
                    problem_index=problem_index, k=k, args=args,
                )
                wall.append(time.perf_counter() - wall_started)
                cpu.append(time.process_time() - cpu_started)
        results[str(k)] = {
            "mean_wall_s_per_map": float(np.mean(wall)),
            "mean_cpu_s_per_map": float(np.mean(cpu)),
            "timed_searches": len(wall),
        }
        print(
            f"  benchmark k={k:>2}: {results[str(k)]['mean_wall_s_per_map']:.3f} s/map wall, "
            f"{results[str(k)]['mean_cpu_s_per_map']:.3f} s/map CPU",
            flush=True,
        )
    return {
        "maps": list(maps),
        "repeats": args.benchmark_repeats,
        "torch_num_threads": torch.get_num_threads(),
        "includes": "reset, placement proposals, k allocation runs (each with its own reset), selection",
        "excludes": "checkpoint loading, one warm-up search",
        "by_k": results,
    }


# --------------------------------------------------------------------------
# Aggregation and figure
# --------------------------------------------------------------------------

def aggregate(summaries: Sequence[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmark = next((s["benchmark"] for s in summaries if s.get("benchmark")), None)
    rows = []
    for k in args.k_values:
        def values(key: str) -> list[float]:
            return [s["by_k"][str(k)][key] for s in summaries]

        def stat(key: str) -> tuple[float, float]:
            v = values(key)
            return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")

        served, served_sd = stat("mean_served_pct")
        reward, reward_sd = stat("mean_sum_reward")
        prbs, prbs_sd = stat("mean_total_used_prbs")
        power, power_sd = stat("mean_total_used_power_w")
        distinct, _ = stat("mean_distinct_candidates")
        estimated, _ = stat("mean_estimated_wall_s")
        wall = cpu = None
        if benchmark and str(k) in benchmark["by_k"]:
            wall = benchmark["by_k"][str(k)]["mean_wall_s_per_map"]
            cpu = benchmark["by_k"][str(k)]["mean_cpu_s_per_map"]
        rows.append({
            "k": k, "seeds": len(summaries),
            "served_pct_mean": served, "served_pct_sd": served_sd,
            "sum_reward_mean": reward, "sum_reward_sd": reward_sd,
            "prbs_mean": prbs, "prbs_sd": prbs_sd,
            "power_w_mean": power, "power_w_sd": power_sd,
            "distinct_candidates_mean": distinct,
            "benchmark_wall_s_per_map": wall, "benchmark_cpu_s_per_map": cpu,
            "estimated_wall_s_per_map": estimated,
        })
    write_csv(out_dir / "policy_guided_search_summary.csv", tuple(rows[0]), rows)
    result = {
        "runs": [s["run_dir"] for s in summaries],
        "training_seeds": [s["training_seed"] for s in summaries],
        "candidates": args.candidates,
        "temperature": args.temperature,
        "std_note": "sample standard deviation across training seeds of per-seed map means",
        "wall_time_source": "end-to-end benchmark of the first run" if benchmark else "per-candidate timing during evaluation (estimate)",
        "rows": rows,
    }
    (out_dir / "policy_guided_search_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=True), encoding="utf-8"
    )
    print("\nAcross seeds:")
    for row in rows:
        time_value = row["benchmark_wall_s_per_map"] or row["estimated_wall_s_per_map"]
        sd = row["served_pct_sd"]
        sd_text = f" ({sd:.2f})" if not math.isnan(sd) else ""
        print(
            f"  k={row['k']:>2}: served {row['served_pct_mean']:.2f}%{sd_text}  "
            f"PRB {row['prbs_mean']:.2f}  P {row['power_w_mean']:.3f} W  "
            f"{time_value:.3f} s/map",
            flush=True,
        )
    if not args.no_plot:
        plot(rows, out_dir, args)
    return result


def plot(rows: Sequence[dict[str, Any]], out_dir: Path, args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ink, muted, grid = "#1f1f1f", "#6b6b6b", "#e3e3e3"
    accent = "#257de0"
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.edgecolor": muted,
        "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
    })
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    x = [r["benchmark_wall_s_per_map"] or r["estimated_wall_s_per_map"] for r in rows]
    y = [r["served_pct_mean"] for r in rows]
    sd = [0.0 if math.isnan(r["served_pct_sd"]) else r["served_pct_sd"] for r in rows]
    ax.errorbar(
        x, y, yerr=sd if any(sd) else None, color=accent, marker="o", markersize=4,
        linewidth=1.6, capsize=2, elinewidth=0.9, zorder=3,
        label="Our policy-guided search (best of k proposals)",
    )
    k_values = [r["k"] for r in rows]
    labelled = {k_values[0], k_values[-1]} | ({5} if 5 in k_values else set())
    for xi, yi, r in zip(x, y, rows):
        if r["k"] in labelled:
            ax.annotate(f"k={r['k']}", (xi, yi), textcoords="offset points",
                        xytext=(0, -11), ha="center", fontsize=6.5, color=ink)
    if not args.no_paper_baselines:
        for base in PAPER_BASELINES:
            ax.scatter(base["wall_s"], base["served_pct"], marker=base["marker"], s=20,
                       facecolor="white", edgecolor=muted, linewidth=1.1, zorder=2)
            ax.annotate(base["label"], (base["wall_s"], base["served_pct"]),
                        textcoords="offset points", xytext=base["offset"],
                        ha=base["ha"], va="center", fontsize=6.2, color=muted)
    ax.set_xscale("log")
    ticks = [0.2, 0.5, 1, 2, 5, 10, 20]
    lo, hi = ax.get_xlim()
    ax.xaxis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Wall time per map (s, one CPU thread, log scale)")
    ax.set_ylabel("Served UEs (%)")
    ax.grid(True, which="major", color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="center right", frameon=False, fontsize=7)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"served_vs_runtime.{suffix}", dpi=300)
    plt.close(fig)
    print(f"Figure: {out_dir / 'served_vs_runtime.pdf'}", flush=True)


# --------------------------------------------------------------------------

def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dirs", nargs="+", required=True,
                        help="training output folders (one per training seed)")
    parser.add_argument("--checkpoint", default=None,
                        help="checkpoint path (only with one run dir); default: best validation")
    parser.add_argument("--output-dir", default="policy_guided_search_results")
    parser.add_argument("--run-subdir", default="policy_guided_search",
                        help="per-run output folder name inside each run dir")
    parser.add_argument("--k-values", type=parse_int_list, default=parse_int_list("1,2,3,4,5,8,16"))
    parser.add_argument("--candidates", choices=("orders", "sample", "orders+sample"),
                        default="orders+sample")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--max-sample-attempts", type=int, default=200)
    parser.add_argument("--test-seeds", type=parse_seed_list, default=None,
                        help="default: test seeds stored in training_config.json (434-483)")
    parser.add_argument("--max-maps", type=int, default=0, help="limit maps (smoke test)")
    parser.add_argument("--benchmark-maps", type=int, default=10)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--benchmark-all-runs", action="store_true",
                        help="benchmark every run (default: first run only, like the paper)")
    parser.add_argument("--torch-num-threads", type=int, default=1)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-paper-baselines", action="store_true")
    args = parser.parse_args(argv)
    if args.checkpoint and len(args.run_dirs) != 1:
        parser.error("--checkpoint can only be used with a single --run-dirs entry")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_arguments(argv)
    torch.set_num_threads(args.torch_num_threads)
    summaries = []
    for index, run_dir in enumerate(args.run_dirs):
        args.is_first_run = index == 0
        summaries.append(evaluate_run(Path(run_dir).resolve(), args))
    aggregate(summaries, args)


if __name__ == "__main__":
    main()
