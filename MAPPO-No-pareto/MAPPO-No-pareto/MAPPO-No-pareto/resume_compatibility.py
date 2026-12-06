"""Strict configuration checks and explicit source compatibility for I/O fixes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


_LEGACY_EXCLUDED = frozenset({
    "resume", "output_dir", "progress_every", "checkpoint_every",
    "plot_tick_interval", "benchmark_inference_episodes", "no_greedy_baseline",
    "no_kmeans_baseline", "kmeans_baseline_only",
})
_CADENCE_EXCLUDED = frozenset({"progress_every_global", "checkpoint_every_global"})


def configuration_fingerprint(args: argparse.Namespace, *, legacy: bool = False) -> str:
    """Ignore display/save cadence; retain validation cadence and all learning options."""

    excluded = _LEGACY_EXCLUDED if legacy else _LEGACY_EXCLUDED | _CADENCE_EXCLUDED
    values = {key: value for key, value in vars(args).items() if key not in excluded}
    payload = json.dumps(values, sort_keys=True, default=list).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_resume_configuration(
    saved_configuration: Mapping[str, Any], args: argparse.Namespace,
) -> frozenset[str]:
    """Validate the original CLI values, then accept its old or new hash format.

    Returning both hashes supports an untouched original training_config.json
    together with newer checkpoints. No stored configuration needs rewriting.
    """

    missing = set(vars(args)) - set(saved_configuration)
    if missing:
        raise ValueError(f"Original run configuration is missing CLI fields: {sorted(missing)}")
    saved_args = argparse.Namespace(**{key: saved_configuration[key] for key in vars(args)})
    accepted = frozenset({configuration_fingerprint(saved_args),
                          configuration_fingerprint(saved_args, legacy=True)})
    if saved_configuration.get("configuration_fingerprint") not in accepted:
        raise ValueError("Original run configuration fingerprint is inconsistent")
    if configuration_fingerprint(saved_args) != configuration_fingerprint(args):
        raise ValueError("Resume configuration does not match the original run")
    return accepted


def compatible_source_hashes(saved: Any, current: Any) -> bool:
    """Accept identical sources or one exact, documented old-to-patched hash pair.

    The allowlist binds BOTH source versions. Changing any current or saved
    training source invalidates this compatibility path until explicitly audited.
    """

    if not isinstance(saved, dict) or not isinstance(current, dict) or not saved or not current:
        return False
    if saved == current:
        return True
    manifest_path = Path(__file__).with_name("resume_compatibility.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if manifest.get("schema_version") != 1:
        return False
    return any(saved == item.get("legacy_source_sha256")
               and current == item.get("patched_source_sha256")
               for item in manifest.get("transitions", []))
