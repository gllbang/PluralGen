from __future__ import annotations

import hashlib
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import torch

from benchmark.pluralgen.anonymity import portable_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def collect_reproducibility(model_path: str) -> dict:
    return _collect_reproducibility(
        str(Path(model_path).resolve()), os.environ.get("CUDA_VISIBLE_DEVICES", "")
    )


@lru_cache(maxsize=None)
def _collect_reproducibility(model_path: str, visible_device: str) -> dict:
    driver_version, power_limit_w = _gpu_metadata(visible_device)
    model_revision, revision_source, model_hashes = _model_metadata(Path(model_path))
    return {
        "driver_version": driver_version,
        "gpu_power_limit_w": power_limit_w,
        # A content hash remains stable when the source is mirrored elsewhere.
        "sglang_commit": None,
        "sglang_worktree_dirty": None,
        "source_snapshot_sha256": _source_snapshot_sha256(),
        "model_revision": model_revision,
        "model_revision_source": revision_source,
        "model_metadata_sha256": model_hashes,
        "kernel_flags": {
            "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "SGLANG_NATIVE_MOVE_KV_CACHE": os.environ.get(
                "SGLANG_NATIVE_MOVE_KV_CACHE"
            ),
            "FLASHINFER_WORKSPACE_BASE": portable_path(
                os.environ.get("FLASHINFER_WORKSPACE_BASE")
            ),
        },
    }


def _gpu_metadata(visible_device: str) -> tuple[str | None, float | None]:
    device = visible_device.split(",", 1)[0] if visible_device else "0"
    output = _command_output(
        (
            "nvidia-smi",
            f"--id={device}",
            "--query-gpu=driver_version,power.limit",
            "--format=csv,noheader,nounits",
        )
    )
    if not output:
        return None, None
    fields = [field.strip() for field in output.splitlines()[0].split(",")]
    try:
        power_limit = float(fields[1])
    except (IndexError, ValueError):
        power_limit = None
    return fields[0] or None, power_limit


def _model_metadata(path: Path) -> tuple[str | None, str, dict[str, str]]:
    hashes = {}
    for filename in ("config.json", "model.safetensors.index.json"):
        candidate = path / filename
        if candidate.is_file():
            hashes[filename] = hashlib.sha256(candidate.read_bytes()).hexdigest()

    commit = None
    config = path / "config.json"
    if config.is_file():
        try:
            commit = json.loads(config.read_text(encoding="utf-8")).get("_commit_hash")
        except (json.JSONDecodeError, OSError):
            pass
    if commit:
        return str(commit), "config._commit_hash", hashes
    fallback = hashes.get("model.safetensors.index.json") or hashes.get("config.json")
    return fallback, "local_metadata_sha256", hashes


@lru_cache(maxsize=1)
def _source_snapshot_sha256() -> str:
    digest = hashlib.sha256()
    roots = (
        PROJECT_ROOT / "benchmark" / "pluralgen",
        PROJECT_ROOT / "sglang_overlay",
    )
    for root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _command_output(command: tuple[str, ...]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()
