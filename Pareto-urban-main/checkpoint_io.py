"""Stage checkpoint writes beside their destination before atomic replacement."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

import torch

from run_pareto_old import replace_with_retry


def atomic_torch_save(payload: Any, destination: str | Path) -> None:
    """Keep the previous checkpoint intact on serialization or replace failure.

    Incomplete staging files are removed after serialization failure. A complete
    staging file is retained if replacement fails, so it can be recovered. The
    staging handle is closed before replacement, as required on Windows.
    """

    destination = Path(destination)
    staged = tempfile.NamedTemporaryFile(
        mode="w+b", dir=destination.parent,
        prefix=f".{destination.name}.", suffix=".tmp", delete=False,
    )
    staged_path = Path(staged.name)
    try:
        with staged:
            torch.save(payload, staged)
            staged.flush()
            os.fsync(staged.fileno())
    except BaseException as error:
        try:
            staged_path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            error.add_note(f"Incomplete checkpoint retained at {staged_path}: {cleanup_error}")
        raise
    try:
        replace_with_retry(staged_path, destination)
    except OSError as error:
        error.add_note(f"Completed staged checkpoint retained at {staged_path}")
        raise
