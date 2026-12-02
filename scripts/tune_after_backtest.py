"""Linux watcher: start deadline-bounded tuning after a successful backtest.

Run in a detached tmux session. Only completed full round-robin CSVs unlock
tuning; PID start times prevent accidentally waiting on a recycled process ID.
"""

import argparse
import csv
import fcntl
import json
import os
import pickle
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def process_identity(pid):
    try:
        # The command in parentheses can itself contain spaces or parentheses.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return None


def verify_backtest(path, agents, games_per_agent):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != agents or len({row["agent"] for row in rows}) != agents:
        raise ValueError("backtest CSV does not contain the expected complete agent pool")
    for row in rows:
        games = int(row["games"])
        if games != games_per_agent or sum(int(row[k]) for k in ("W", "D", "L")) != games:
            raise ValueError("backtest CSV is incomplete; tuning was not started")


def run_command(command, cutoff, cwd):
    remaining = cutoff - time.time()
    if remaining <= 0:
        raise TimeoutError("evening cutoff reached")
    process = subprocess.Popen(command, cwd=cwd, start_new_session=True)
    try:
        code = process.wait(timeout=remaining)
        if code:
            raise RuntimeError(f"command exited with status {code}")
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def stop(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--agents", type=int, default=6)
    parser.add_argument("--games-per-agent", type=int, default=480)
    parser.add_argument("--run", type=Path, default=Path("results/weights-deadline"))
    parser.add_argument("--stop-at", required=True, help="ISO timestamp with explicit timezone")
    parser.add_argument("--search-hours", type=float, default=12)
    parser.add_argument("--reserve-finalization-hours", type=float, default=16)
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.stop_at)
    if deadline.tzinfo is None:
        parser.error("stop-at must include a timezone")
    cutoff = deadline.timestamp()
    if cutoff <= time.time() or min(args.search_hours, args.reserve_finalization_hours) <= 0:
        parser.error("deadline must be in the future and budgets must be positive")
    root = Path(__file__).resolve().parents[1]
    args.run = (root / args.run).resolve()
    args.csv = (root / args.csv).resolve()
    identity = process_identity(args.pid)
    if identity is None:
        parser.error(
            "backtest process is not running; inspect its results before starting manually"
        )
    command = Path(f"/proc/{args.pid}/cmdline").read_bytes()
    if b"round_robin.py" not in command:
        parser.error("PID is not the expected round-robin process")
    status_path = args.run.with_name(args.run.name + "-hook.json")
    status_path.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, stop)

    def status(phase, **details):
        value = dict(
            phase=phase,
            updated_utc=datetime.now(timezone.utc).isoformat(),
            watcher_pid=os.getpid(),
            backtest_pid=args.pid,
            backtest_start=identity,
            run=str(args.run),
            stop_at=deadline.isoformat(),
            **details,
        )
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(status_path)
        print(f"[{value['updated_utc']}] {phase}: {details}", flush=True)

    with args.run.with_name(args.run.name + "-hook.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.run.exists():
                raise ValueError("use a fresh run directory for this one-shot hook")
            plan = [
                sys.executable,
                str(root / "scripts/tune_weights.py"),
                "--run",
                str(args.run),
                "--mode",
                "plan",
                "--population",
                "6",
                "--promote",
                "1",
                "--screen-setups",
                "3",
                "--finalists",
                "1",
                "--budgets",
                "1.0",
                "1.9",
            ]
            run_command(plan, cutoff, root)
            tuner = args.run / "snapshot/scripts/tune_weights.py"
            status("waiting_for_backtest")
            while process_identity(args.pid) == identity:
                remaining = cutoff - time.time()
                if remaining <= 0:
                    raise TimeoutError("backtest did not finish before the evening cutoff")
                time.sleep(min(30, remaining))
            verify_backtest(args.csv, args.agents, args.games_per_agent)
            available = (cutoff - time.time()) / 3600
            search_hours = min(args.search_hours, available - args.reserve_finalization_hours)
            if search_hours < 1:
                raise TimeoutError("insufficient time for search plus reserved final evaluation")
            status("search", hours=search_hours, workers=4)
            run_command(
                [
                    sys.executable,
                    "-u",
                    str(tuner),
                    "--run",
                    str(args.run),
                    "--workers",
                    "4",
                    "--hours",
                    str(search_hours),
                ],
                cutoff,
                root,
            )
            state = pickle.loads((args.run / "checkpoint.pkl").read_bytes())
            if state["generation"] == 0:
                raise RuntimeError("no generation completed; keep the existing baseline")
            available = (cutoff - time.time()) / 3600
            status("finalization", hours=available, workers=2)
            run_command(
                [
                    sys.executable,
                    "-u",
                    str(tuner),
                    "--run",
                    str(args.run),
                    "--mode",
                    "finalize",
                    "--validation-workers",
                    "2",
                    "--hours",
                    str(available),
                ],
                cutoff,
                root,
            )
            state = pickle.loads((args.run / "checkpoint.pkl").read_bytes())
            if state["phase"] != "complete":
                raise TimeoutError("final evaluation incomplete; checkpoints are preserved")
            status("complete", report=str(args.run / "final_report.json"))
        except KeyboardInterrupt:
            status("cancelled")
            return 130
        except Exception as exc:
            status("stopped", reason=str(exc))
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
