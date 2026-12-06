"""Run the unchanged trainer with retries for transient Windows file locks.

Keeping the trainer source unchanged preserves exact-resume source fingerprints
for existing runs. All replacements remain atomic; the previous destination is
never deleted to work around a lock.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time


_ORIGINAL_REPLACE = os.replace
_RETRY_SECONDS = 30.0
_WINDOWS_LOCK_ERRORS = {5, 32, 33}
DEFAULT_NEW_TRAINING_SEED = 2027


def training_arguments(arguments: list[str]) -> list[str]:
    """Use a new seed for fresh runs and the saved seed for exact resume."""

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--training-seed", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("training_outputs_urban_no_pareto_shared_10_700_joint"))
    known, _ = parser.parse_known_args(arguments)
    if known.training_seed is not None:
        return list(arguments)
    seed = DEFAULT_NEW_TRAINING_SEED
    if known.resume is not None:
        configuration = known.output_dir.expanduser().resolve() / "training_config.json"
        if not configuration.is_file():
            # Let the trainer report its existing missing-configuration error.
            return list(arguments)
        seed = int(json.loads(configuration.read_text(encoding="utf-8"))["training_seed"])
    return ["--training-seed", str(seed), *arguments]


def replace_with_retry(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
    """Retry Windows access/sharing/lock errors, retaining both files on failure."""

    deadline = time.monotonic() + _RETRY_SECONDS
    failures = 0
    while True:
        try:
            return _ORIGINAL_REPLACE(
                src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd
            )
        except OSError as error:
            if os.name != "nt" or getattr(error, "winerror", None) not in _WINDOWS_LOCK_ERRORS:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                error.add_note(
                    f"Atomic replacement still blocked after {_RETRY_SECONDS:g}s. "
                    f"Source retained at {os.fspath(src)!r}; "
                    f"previous destination retained at {os.fspath(dst)!r}."
                )
                raise
            failures += 1
            if failures == 1:
                print(
                    f"[checkpoint I/O] Windows blocked replacement of {os.fspath(dst)!r}; "
                    f"retrying for up to {_RETRY_SECONDS:g}s without deleting the destination.",
                    file=sys.stderr, flush=True,
                )
            time.sleep(min(0.1 * 2 ** min(failures - 1, 4), 1.0, remaining))


def main() -> None:
    trainer = Path(__file__).resolve().with_name("train_strict_local_mappo.py")
    original_argv = sys.argv
    original_replace = os.replace
    sys.argv = [str(trainer), *training_arguments(original_argv[1:])]
    os.replace = replace_with_retry
    try:
        runpy.run_path(str(trainer), run_name="__main__")
    finally:
        os.replace = original_replace
        sys.argv = original_argv


if __name__ == "__main__":
    main()
