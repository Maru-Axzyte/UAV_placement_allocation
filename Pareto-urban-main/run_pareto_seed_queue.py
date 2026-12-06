"""Resume the 2027 Pareto run and train seeds 2028 and 2029 in sequence."""
from datetime import datetime
import json
import msvcrt
from pathlib import Path
import subprocess
import sys

import psutil


ROOT = Path(__file__).resolve().parent
TRAINER = ROOT / "run_pareto_global.py"
LOGS = ROOT / "seed_queue_logs"
RUN_PREFIX = "training_outputs_pareto_urban_seed"
SEEDS = (2027, 2028, 2029)


def note(message):
    with (LOGS / "queue.log").open("a", encoding="utf-8") as stream:
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}", file=stream)


def active_trainer(output):
    launcher = None
    for proc in psutil.process_iter(["name"]):
        name = (proc.info["name"] or "").lower()
        if name not in {"python.exe", "pythonw.exe", "py.exe"}:
            continue
        try:
            args = proc.cmdline()
            script = next((arg for arg in args[1:] if Path(arg).name.lower() == TRAINER.name), None)
            if script is None:
                continue
            cwd = Path(proc.cwd())
            if (cwd / script).resolve() != TRAINER:
                continue
            arguments = args[args.index(script) + 1:]
            target = f"{RUN_PREFIX}2027_710global"  # The trainer's default output.
            for i, arg in enumerate(arguments):
                if arg == "--output-dir" and i + 1 < len(arguments):
                    target = arguments[i + 1]
                elif arg.startswith("--output-dir="):
                    target = arg.split("=", 1)[1]
            if (cwd / target).resolve() == output:
                if name != "py.exe":
                    return proc
                launcher = proc
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return launcher


def completed(output):
    # The trainer saves final_model before testing and writes paired K-means results last.
    if not (output / "checkpoints" / "final_model.pt").is_file():
        return False
    try:
        test = json.loads((output / "test_summary.json").read_text(encoding="utf-8"))
        baseline = json.loads((output / "kmeans_baseline_summary.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return len(test.get("test_seeds", [])) == 50 and (
        "learned_placement_learned_allocation" in baseline.get("paired_comparisons", {})
    )


def run_seed(seed):
    output = ROOT / f"{RUN_PREFIX}{seed}_710global"
    worker = active_trainer(output)
    if worker is not None:
        note(f"Waiting for the existing seed {seed} trainer (PID {worker.pid}).")
        status = worker.wait()
        note(f"Existing seed {seed} trainer exited (code {status}).")
    if completed(output):
        note(f"Seed {seed} complete, including test and baseline results.")
        return

    checkpoint = output / "checkpoints" / "latest_resume.pt"
    resume = checkpoint.is_file()
    if seed == 2027 and not resume:
        raise RuntimeError(f"Seed 2027 requires its existing checkpoint: {checkpoint}")
    args = [sys.executable, "-u", str(TRAINER),
            "--training-seed", str(seed), "--channel-model", "urban", "--channel-seed", "2027",
            "--global-episodes", "710", "--warmup-global-episodes", "10", "--coordination-mode", "none",
            "--device", "cpu", "--torch-num-threads", "4", "--output-dir", str(output)]
    if resume:
        args.extend(["--resume", str(checkpoint)])
    log = LOGS / f"seed_{seed}.log"
    note(f"{'Resuming' if resume else 'Starting'} seed {seed}. Trainer log: {log.name}")
    with log.open("ab") as stream:
        subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                       creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    if not completed(output):
        raise RuntimeError(f"Seed {seed} ended before the expected evaluation results were saved.")
    note(f"Seed {seed} complete, including test and baseline results.")


def main():
    LOGS.mkdir(exist_ok=True)
    with (LOGS / "queue.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            note("A queue is already running. Skipping this duplicate launch.")
            return
        note("Queue started: 2027 -> 2028 -> 2029.")
        try:
            for seed in SEEDS:
                run_seed(seed)
        except Exception as error:
            note(f"Queue stopped: {error}")
            raise
        note("All three seeds are complete.")


if __name__ == "__main__":
    main()
