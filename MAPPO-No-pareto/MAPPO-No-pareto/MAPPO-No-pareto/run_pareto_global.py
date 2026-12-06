"""Train 710 global batches of 10 distinct maps, preserving the legacy trainer.

The backend retains map-level resume counters. This profile records the global
budget in the configuration/fingerprint and supplies global progress and plots.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np

import run_pareto_old as launcher
import train_strict_local_mappo as trainer


MAPS_PER_GLOBAL = 10
DEFAULT_OUTPUT = "training_outputs_urban_no_pareto_seed2027_710global"
_BASE_PARSER = trainer.build_argument_parser
_BASE_PROVENANCE = trainer.runtime_provenance
_BASE_VALIDATION_PLOT = trainer.plot_validation_returns
_EXTRA_FIELDS = ("outer_global_episode", "map_episode", "map_in_global")


def distinct_training_seeds(count: int, held_out) -> tuple[int, ...]:
    excluded = set(held_out)
    seeds = []
    candidate = 14
    while len(seeds) < count:
        if candidate not in excluded:
            seeds.append(candidate)
        candidate += 1
    return tuple(seeds)


def parse_arguments(arguments=None) -> argparse.Namespace:
    parser = _BASE_PARSER()
    parser.description = "Train global episodes of 10 distinct UE maps; map trajectories remain separate."
    parser.add_argument("--global-episodes", type=int, default=710)
    parser.add_argument("--warmup-global-episodes", type=int, default=10)
    parser.add_argument("--checkpoint-every-global", type=int, default=20)
    parser.add_argument("--evaluation-every-global", type=int, default=20)
    parser.add_argument("--progress-every-global", type=int, default=1)
    parser.set_defaults(
        placement_episodes=None, train_seeds=None, training_seed=None,
        device="cpu", channel_seed=2027, output_dir=DEFAULT_OUTPUT,
        checkpoint_every=None, evaluation_every=None, progress_every=None,
        plot_tick_interval=200,
    )
    args = parser.parse_args(arguments)
    if args.global_episodes <= 0 or not 0 <= args.warmup_global_episodes < args.global_episodes:
        parser.error("Require global-episodes > warmup-global-episodes >= 0.")
    if args.placement_batch_episodes != MAPS_PER_GLOBAL or args.allocation_batch_episodes != MAPS_PER_GLOBAL:
        parser.error("This profile requires exactly 10 maps per global episode.")
    if args.episodes_per_seed != 1 or args.placement_only_episodes != 0:
        parser.error("This profile uses each map once and has no placement-only phase.")
    total_maps = args.global_episodes * MAPS_PER_GLOBAL
    if args.placement_episodes not in (None, total_maps):
        parser.error("Use --global-episodes; placement-episodes must equal global-episodes * 10.")
    args.placement_episodes = total_maps
    for name in ("checkpoint", "evaluation", "progress"):
        interval = getattr(args, f"{name}_every_global")
        if interval <= 0:
            parser.error(f"{name}-every-global must be positive.")
        expected = interval * MAPS_PER_GLOBAL
        if getattr(args, f"{name}_every") not in (None, expected):
            parser.error(f"Use --{name}-every-global to set this interval.")
        setattr(args, f"{name}_every", expected)
    if args.train_seeds is None:
        args.train_seeds = distinct_training_seeds(
            total_maps, (*args.validation_seeds, *args.diagnostic_seeds, *args.test_seeds)
        )
    if len(args.train_seeds) != total_maps or len(set(args.train_seeds)) != total_maps:
        parser.error("Provide exactly one unique training map per map episode.")
    if args.training_seed is None:
        configuration = Path(args.output_dir).expanduser().resolve() / "training_config.json"
        args.training_seed = (
            int(json.loads(configuration.read_text(encoding="utf-8"))["training_seed"])
            if args.resume and configuration.is_file() else 2027
        )
    args.maps_per_global_episode = MAPS_PER_GLOBAL
    args.training_profile = "distinct_maps_global_v1"
    return args


class GlobalDictWriter(csv.DictWriter):
    def writerow(self, rowdict):
        row = dict(rowdict)
        raw = row.get("global_episode")
        if "outer_global_episode" in self.fieldnames and raw not in (None, "global_episode"):
            map_episode = int(raw)
            row.update(
                outer_global_episode=math.ceil(map_episode / MAPS_PER_GLOBAL),
                map_episode=map_episode,
                map_in_global=(map_episode - 1) % MAPS_PER_GLOBAL + 1,
            )
        return super().writerow(row)

    def writerows(self, rowdicts):
        for row in rowdicts:
            self.writerow(row)


class GlobalProgress:
    def __init__(self, stream):
        self.stream = stream

    def write(self, value):
        value = re.sub(
            r"global=(\d+)/(\d+)",
            lambda m: (f"global={math.ceil(int(m[1]) / 10):04d}/{int(m[2]) // 10} "
                       f"map={(int(m[1]) - 1) % 10 + 1:02d}/10 map_episode={int(m[1]):05d}/{m[2]}"),
            value,
        )
        value = re.sub(r"validation global=(\d+)",
                       lambda m: f"validation global={int(m[1]) // 10:04d}", value)
        value = re.sub(r"placement=(\d+)/(\d+)", r"map_episode=\1/\2", value)
        value = re.sub(r"best_episode=(\d+)",
                       lambda m: f"best_global={math.ceil(int(m[1]) / 10)}", value)
        return self.stream.write(value)

    def flush(self):
        return self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def global_provenance(device):
    result = _BASE_PROVENANCE(device)
    for name in ("run_pareto_global.py", "run_pareto_old.py"):
        result["source_sha256"][name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    return result


def save_global_plots(rewards, args, output_directory):
    complete = len(rewards) // MAPS_PER_GLOBAL
    means = np.asarray(rewards[:complete * 10], dtype=np.float64).reshape(-1, 10).mean(axis=1)
    figure, axis = trainer.plt.subplots(figsize=(14, 6))
    axis.plot(np.arange(1, complete + 1), means, linewidth=1.3)
    axis.set(title="Mean map return per global episode", xlabel="Global episode (10 maps)",
             ylabel="Mean map return")
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_directory / "global_episode_mean_reward.png", dpi=160)
    trainer.plt.close(figure)
    with (output_directory / "global_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("global_episode", "training_phase", "maps", "mean_map_return"))
        writer.writeheader()
        writer.writerows({
            "global_episode": index, "maps": 10, "mean_map_return": float(value),
            "training_phase": "allocation_warmup" if index <= args.warmup_global_episodes else "joint_placement_allocation",
        } for index, value in enumerate(means, 1))


def plot_global_validation(rewards_by_seed, seed_order, tick_interval, output_path):
    converted = {seed: [(episode // 10, reward) for episode, reward in values]
                 for seed, values in rewards_by_seed.items()}
    return _BASE_VALIDATION_PLOT(converted, seed_order, max(1, tick_interval // 10), output_path)


@contextmanager
def global_backend(args):
    changes = {
        "ALLOCATION_WARMUP_BATCHES": args.warmup_global_episodes,
        "build_argument_parser": lambda: SimpleNamespace(parse_args=lambda: args),
        "runtime_provenance": global_provenance,
        "save_plots": save_global_plots,
        "plot_validation_returns": plot_global_validation,
        "csv": SimpleNamespace(DictReader=csv.DictReader, DictWriter=GlobalDictWriter),
    }
    for name in ("CSV_FIELDS", "ALLOCATION_CSV_FIELDS", "EVALUATION_CSV_FIELDS", "UAV_PLACEMENT_CSV_FIELDS"):
        changes[name] = (*getattr(trainer, name), *_EXTRA_FIELDS)
    previous = {name: getattr(trainer, name) for name in changes}
    original_replace, original_stdout = os.replace, sys.stdout
    try:
        for name, value in changes.items():
            setattr(trainer, name, value)
        os.replace = launcher.replace_with_retry
        sys.stdout = GlobalProgress(original_stdout)
        yield
    finally:
        os.replace, sys.stdout = original_replace, original_stdout
        for name, value in previous.items():
            setattr(trainer, name, value)


def main():
    args = parse_arguments()
    with global_backend(args):
        trainer.validate_arguments(args)
        trainer.validate_seed_splits(args.train_seeds, args.validation_seeds, args.test_seeds, args.diagnostic_seeds)
        print(f"Plan: {args.global_episodes} global episodes x 10 distinct maps = {args.placement_episodes} maps; "
              f"warm-up={args.warmup_global_episodes}, joint={args.global_episodes - args.warmup_global_episodes}; "
              f"training_seed={args.training_seed}", flush=True)
        trainer.main()


if __name__ == "__main__":
    main()
