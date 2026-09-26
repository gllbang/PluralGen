from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.pluralgen.formal_experiment_matrix import all_groups, validate_groups
from benchmark.pluralgen.anonymity import portable_arguments, portable_path


def main() -> None:
    args = parse_args()
    visible_device = _visible_device()
    groups = all_groups()
    validate_groups(groups)
    selected = set(args.experiments)
    groups = [group for group in groups if group.experiment in selected]
    if args.group_ids:
        known = {group.group_id for group in groups}
        unknown = sorted(set(args.group_ids) - known)
        if unknown:
            raise ValueError(f"unknown formal group ids: {unknown}")
        requested = set(args.group_ids)
        groups = [group for group in groups if group.group_id in requested]
    if args.exclude_group_ids:
        known = {group.group_id for group in groups}
        unknown = sorted(set(args.exclude_group_ids) - known)
        if unknown:
            raise ValueError(f"unknown excluded formal group ids: {unknown}")
        excluded = set(args.exclude_group_ids)
        groups = [group for group in groups if group.group_id not in excluded]
    if args.max_groups is not None:
        groups = groups[: args.max_groups]

    state_path = Path(args.state)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    for group in groups:
        command = (
            _forced_command(group.command, group.experiment)
            if args.force
            else group.command
        )
        artifact = Path(group.artifact)
        artifact.parent.mkdir(parents=True, exist_ok=True)
        log = artifact.with_suffix(".log")
        record = {
            **asdict(group),
            "artifact": portable_path(group.artifact),
            "command": portable_arguments(command),
            "status": "planned" if args.dry_run else "running",
            "started_unix": time.time(),
            "log": portable_path(log),
            "worker_pid": os.getpid(),
            "gpu": visible_device,
        }
        if not args.dry_run:
            _assert_gpu_idle(visible_device)
        if not _claim_record(state_path, group.group_id, record, force=args.force):
            continue
        if args.dry_run:
            continue

        started = time.perf_counter()
        try:
            with log.open("w", encoding="utf-8") as stream:
                completed = subprocess.run(
                    command,
                    cwd=PROJECT_ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=args.timeout_seconds or None,
                )
        except subprocess.TimeoutExpired:
            record.update(
                {
                    "status": "timeout",
                    "elapsed_s": time.perf_counter() - started,
                    "finished_unix": time.time(),
                }
            )
        except KeyboardInterrupt:
            record.update(
                {
                    "status": "interrupted",
                    "elapsed_s": time.perf_counter() - started,
                    "finished_unix": time.time(),
                }
            )
            _checkpoint_record(state_path, group.group_id, record)
            raise
        else:
            log_text = log.read_text(encoding="utf-8", errors="replace")
            record.update(
                {
                    "status": _classify_outcome(
                        completed.returncode, log_text, artifact.exists()
                    ),
                    "returncode": completed.returncode,
                    "elapsed_s": time.perf_counter() - started,
                    "finished_unix": time.time(),
                }
            )
        _checkpoint_record(state_path, group.group_id, record)
        print(
            json.dumps(
                {
                    "group_id": group.group_id,
                    "status": record["status"],
                    "elapsed_s": record.get("elapsed_s"),
                }
            ),
            flush=True,
        )


def _classify_outcome(returncode: int, log_text: str, artifact_exists: bool) -> str:
    if returncode == 0 and artifact_exists:
        return "completed"
    lowered = log_text.lower()
    markers = (
        "cuda out of memory",
        "torch.outofmemoryerror",
        "cuda error: out of memory",
        "out of memory. try to lower your batch size",
        "not enough memory for memory pool",
        "failed to allocate memory",
    )
    return "oom" if any(marker in lowered for marker in markers) else "error"


def _forced_command(command: tuple[str, ...], experiment: str) -> tuple[str, ...]:
    result = [argument for argument in command if argument != "--skip-existing"]
    if experiment in ("capacity", "mdh") and "--no-resume" not in result:
        result.append("--no-resume")
    return tuple(result)


def _visible_device() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or "," in visible or not visible.strip():
        raise RuntimeError("formal matrix requires exactly one visible GPU")
    return visible.strip()


def _assert_gpu_idle(visible_device: str) -> None:
    completed = subprocess.run(
        [
            "nvidia-smi",
            f"--id={visible_device}",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"cannot query GPU {visible_device} occupancy: {completed.stderr.strip()}"
        )
    occupants = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if occupants:
        raise RuntimeError(
            f"GPU {visible_device} is occupied; refusing formal run: "
            + "; ".join(occupants)
        )


def _load_state(path: Path) -> dict:
    if not path.exists():
        return {
            "schema": "pluralgen_formal_state_v1",
            "created_unix": time.time(),
            "groups": {},
        }
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("schema") != "pluralgen_formal_state_v1":
        raise ValueError("formal state has an incompatible schema")
    return state


def _state_lock_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".lock")


def _load_state_locked(path: Path) -> dict:
    lock_path = _state_lock_path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _load_state(path)


def _checkpoint_record(path: Path, group_id: str, record: dict) -> None:
    lock_path = _state_lock_path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = _load_state(path)
        state["groups"][group_id] = record
        _checkpoint(path, state)


def _claim_record(path: Path, group_id: str, record: dict, *, force: bool) -> bool:
    lock_path = _state_lock_path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = _load_state(path)
        previous = state["groups"].get(group_id)
        if not force and previous:
            if (
                previous.get("status") == "completed"
                and previous.get("command") == record["command"]
                and (PROJECT_ROOT / record["artifact"]).exists()
            ):
                return False
            if previous.get("status") == "running" and _pid_is_alive(
                previous.get("worker_pid")
            ):
                return False
        state["groups"][group_id] = record
        _checkpoint(path, state)
        return True


def _pid_is_alive(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return True


def _checkpoint(path: Path, state: dict) -> None:
    state["updated_unix"] = time.time()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=("end_to_end", "capacity", "ablation", "mdh"),
        default=("end_to_end", "capacity", "ablation", "mdh"),
    )
    parser.add_argument("--group-ids", nargs="+")
    parser.add_argument("--exclude-group-ids", nargs="+")
    parser.add_argument("--max-groups", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--timeout-seconds", type=float, default=0.0)
    parser.add_argument(
        "--state", default="artifacts/pluralgen/formal/formal_matrix_state.json"
    )
    args = parser.parse_args()
    if args.timeout_seconds < 0:
        parser.error("--timeout-seconds cannot be negative")
    return args


if __name__ == "__main__":
    main()
