from __future__ import annotations

import gzip
import hashlib
import json
import sys
import weakref
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

SCHEMA_VERSION = "pluralgen-motivation-observer-v1"


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    cpu = tensor.detach().contiguous().cpu()
    return cpu.view(torch.uint8).numpy().tobytes()


def _tensor_field(tensor: torch.Tensor) -> tuple[str, tuple[int, ...], bytes]:
    return str(tensor.dtype), tuple(tensor.shape), _tensor_bytes(tensor)


@dataclass(frozen=True)
class ExactStateKey:
    """Fields that determine one particle's future transition distribution.

    Logical member IDs, request-row IDs, KV handles, ancestor IDs, and RNG slots
    are intentionally absent. Tensor values compare by dtype, shape, and bytes.
    """

    token_identity: int | tuple[int, ...]
    log_weight: tuple[str, tuple[int, ...], bytes]
    base_loglik: tuple[str, tuple[int, ...], bytes]
    finished: bool
    algorithm_state: tuple[str, tuple[int, ...], bytes]
    token_step: int
    resample_epoch: int

    @property
    def digest(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(json.dumps(self.token_identity, separators=(",", ":")).encode())
        for dtype, shape, value in (
            self.log_weight,
            self.base_loglik,
            self.algorithm_state,
        ):
            hasher.update(dtype.encode())
            hasher.update(json.dumps(shape, separators=(",", ":")).encode())
            hasher.update(value)
        hasher.update(bytes((self.finished,)))
        hasher.update(self.token_step.to_bytes(8, "little", signed=True))
        hasher.update(self.resample_epoch.to_bytes(8, "little", signed=True))
        return hasher.hexdigest()


@dataclass(frozen=True)
class _HostParticleBatch:
    multiplicity: torch.Tensor
    log_weight: torch.Tensor
    base_loglik: torch.Tensor
    finished: torch.Tensor
    algorithm_state: torch.Tensor
    logical_slot_ids: torch.Tensor
    token_step: torch.Tensor
    resample_epoch: torch.Tensor

    def group_resample_epochs(self) -> torch.Tensor:
        return self.resample_epoch


def _copy_batch_to_host(batch: Any) -> _HostParticleBatch:
    """Synchronize each observer column once instead of once per particle."""

    return _HostParticleBatch(
        multiplicity=batch.multiplicity.detach().contiguous().cpu(),
        log_weight=batch.log_weight.detach().contiguous().cpu(),
        base_loglik=batch.base_loglik.detach().contiguous().cpu(),
        finished=batch.finished.detach().contiguous().cpu(),
        algorithm_state=batch.algorithm_state.detach().contiguous().cpu(),
        logical_slot_ids=batch.logical_slot_ids.detach().contiguous().cpu(),
        token_step=batch.token_step.detach().contiguous().cpu(),
        resample_epoch=batch.group_resample_epochs().detach().contiguous().cpu(),
    )


def exact_state_key(
    prompt_token_ids: Sequence[int], req: Any, batch: Any, index: int
) -> ExactStateKey:
    epochs = batch.group_resample_epochs()
    return ExactStateKey(
        token_identity=tuple(int(token) for token in prompt_token_ids)
        + tuple(int(token) for token in req.output_ids),
        log_weight=_tensor_field(batch.log_weight[index : index + 1]),
        base_loglik=_tensor_field(batch.base_loglik[index : index + 1]),
        finished=bool(batch.finished[index].item()),
        algorithm_state=_tensor_field(batch.algorithm_state[index]),
        token_step=int(batch.token_step[index].item()),
        resample_epoch=int(epochs[index].item()),
    )


def repeated_row_statistics(microbatches: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Merge all microbatches belonging to one logical evaluation epoch."""

    effective_rows = sum(int(item["effective_transformer_rows"]) for item in microbatches)
    state_ids: set[int] = set()
    for item in microbatches:
        state_ids.update(int(value) for value in item["row_state_ids"])
    distinct_states = len(state_ids)
    return {
        "effective_transformer_rows": effective_rows,
        "distinct_complete_states": distinct_states,
        "repeated_rows": effective_rows - distinct_states,
        "repeated_row_fraction": (
            1.0 - distinct_states / effective_rows if effective_rows else None
        ),
    }


def event_window_statistics(payload: dict[str, Any]) -> dict[str, Any]:
    """Build non-overlapping k=0..K windows from raw population snapshots."""

    events = sorted(
        payload.get("resampling_events", []), key=lambda item: item["logical_step"]
    )
    if not events:
        return {"status": "no_resampling_event", "rows": [], "events": []}
    snapshots = payload.get("population_snapshots", [])
    post_by_event = {
        int(item["event_id"]): item
        for item in snapshots
        if item["phase"] == "post_resample" and item.get("event_id") is not None
    }
    pre_by_step = {
        int(item["logical_step"]): item
        for item in snapshots
        if item["phase"] == "post_token_pre_resample"
    }
    max_k = int(payload.get("max_event_k", 16))
    rows = []
    event_summaries = []
    for ordinal, event in enumerate(events):
        event_id = int(event["event_id"])
        tau = int(event["logical_step"])
        next_tau = (
            int(events[ordinal + 1]["logical_step"])
            if ordinal + 1 < len(events)
            else None
        )
        truncation_reason = "window_complete"
        observed_k = []
        for k in range(max_k + 1):
            if k > 0 and next_tau is not None and tau + k >= next_tau:
                truncation_reason = "next_resampling"
                break
            snapshot = post_by_event.get(event_id) if k == 0 else pre_by_step.get(tau + k)
            if snapshot is None:
                truncation_reason = payload.get("summary", {}).get(
                    "termination", "missing_snapshot"
                )
                break
            active = int(snapshot["active_logical_particles"])
            if active == 0:
                truncation_reason = "active_zero"
                break
            rows.append(
                {
                    "event_id": event_id,
                    "resample_step": tau,
                    "k": k,
                    "logical_step": tau + k,
                    "active_logical_particles": active,
                    "distinct_active_states": int(
                        snapshot["distinct_active_states"]
                    ),
                    "rho": float(snapshot["rho"]),
                    "snapshot_id": int(snapshot["snapshot_id"]),
                }
            )
            observed_k.append(k)
        event_summaries.append(
            {
                "event_id": event_id,
                "resample_step": tau,
                "observed_k": observed_k,
                "complete_window": observed_k == list(range(max_k + 1)),
                "truncation_reason": truncation_reason,
            }
        )
    return {"status": "ok", "rows": rows, "events": event_summaries}


class MotivationObserver:
    """Read-only structural logger for the explicit SGLang baseline."""

    def __init__(
        self,
        prompt_token_ids: Sequence[int],
        *,
        run_metadata: dict[str, Any] | None = None,
        capture_full_mapping: bool = False,
        max_event_k: int = 16,
    ) -> None:
        self.prompt_token_ids = tuple(int(token) for token in prompt_token_ids)
        self.run_metadata = dict(run_metadata or {})
        self.capture_full_mapping = bool(capture_full_mapping)
        self.max_event_k = int(max_event_k)
        if self.max_event_k < 0:
            raise ValueError("max_event_k must be non-negative")
        self._state_ids: dict[ExactStateKey, int] = {}
        self._states: list[dict[str, Any]] = []
        self._history_edges: dict[tuple[int, int], int] = {}
        self._histories: list[dict[str, Any]] = [
            {"history_id": 0, "parent_history_id": None, "token_id": None}
        ]
        self._request_histories: weakref.WeakKeyDictionary[Any, int] = (
            weakref.WeakKeyDictionary()
        )
        self._request_state_ids: weakref.WeakKeyDictionary[Any, int] = (
            weakref.WeakKeyDictionary()
        )
        self.execution_epochs: list[dict[str, Any]] = []
        self.population_snapshots: list[dict[str, Any]] = []
        self.terminal_snapshots: list[dict[str, Any]] = []
        self.resampling_events: list[dict[str, Any]] = []
        self._event_count = 0
        self._finished: dict[str, Any] = {}

    def _intern(self, req: Any, batch: Any, index: int) -> int:
        history_id = self._history_id(req)
        epochs = batch.group_resample_epochs()
        key = ExactStateKey(
            token_identity=history_id,
            log_weight=_tensor_field(batch.log_weight[index : index + 1]),
            base_loglik=_tensor_field(batch.base_loglik[index : index + 1]),
            finished=bool(batch.finished[index].item()),
            algorithm_state=_tensor_field(batch.algorithm_state[index]),
            token_step=int(batch.token_step[index].item()),
            resample_epoch=int(epochs[index].item()),
        )
        state_id = self._state_ids.get(key)
        if state_id is not None:
            return state_id
        state_id = len(self._states)
        self._state_ids[key] = state_id
        self._states.append(
            {
                "state_id": state_id,
                "sha256": key.digest,
                "prompt_ref": "request.prompt_token_ids",
                "token_history_id": history_id,
                "log_weight": _json_tensor_field(key.log_weight),
                "base_loglik": _json_tensor_field(key.base_loglik),
                "finished": key.finished,
                "algorithm_state": _json_tensor_field(key.algorithm_state),
                "token_step": key.token_step,
                "resample_epoch": key.resample_epoch,
            }
        )
        return state_id

    def _intern_history_edge(self, parent_history_id: int, token_id: int) -> int:
        edge = (int(parent_history_id), int(token_id))
        history_id = self._history_edges.get(edge)
        if history_id is not None:
            return history_id
        history_id = len(self._histories)
        self._history_edges[edge] = history_id
        self._histories.append(
            {
                "history_id": history_id,
                "parent_history_id": edge[0],
                "token_id": edge[1],
            }
        )
        return history_id

    def _history_id(self, req: Any) -> int:
        try:
            cached = self._request_histories.get(req)
        except TypeError:
            cached = None
        if cached is not None:
            return int(cached)
        history_id = 0
        for token in req.output_ids:
            history_id = self._intern_history_edge(history_id, int(token))
        self._set_request_history(req, history_id)
        return history_id

    def _set_request_history(self, req: Any, history_id: int) -> None:
        try:
            self._request_histories[req] = int(history_id)
        except TypeError:
            # Tests and external callers may use non-weak-referenceable stand-ins.
            # Runtime Req objects are weak-referenceable and use the O(1) cache.
            pass

    def register_transition(self, parent_req: Any, child_req: Any, token_id: int) -> None:
        parent_history_id = self._history_id(parent_req)
        history_id = self._intern_history_edge(parent_history_id, int(token_id))
        if len(child_req.output_ids) != len(parent_req.output_ids) + 1:
            raise ValueError("observer child history length does not extend its parent")
        if int(child_req.output_ids[-1]) != int(token_id):
            raise ValueError("observer child history does not end with transition token")
        self._set_request_history(child_req, history_id)

    def register_alias(self, source_req: Any, cloned_req: Any) -> None:
        if len(source_req.output_ids) != len(cloned_req.output_ids):
            raise ValueError("observer resampling alias changed token history length")
        self._set_request_history(cloned_req, self._history_id(source_req))

    def _state_ids_for_rows(
        self, reqs: Sequence[Any], batch: Any
    ) -> tuple[list[int], _HostParticleBatch]:
        groups = int(batch.multiplicity.numel())
        if len(reqs) != groups:
            raise ValueError("observer request rows do not align with particle groups")
        host_batch = _copy_batch_to_host(batch)
        state_ids = [
            self._intern(req, host_batch, index) for index, req in enumerate(reqs)
        ]
        for req, state_id in zip(reqs, state_ids, strict=True):
            try:
                self._request_state_ids[req] = state_id
            except TypeError:
                pass
        return state_ids, host_batch

    def _cached_execution_state_ids(
        self, reqs: Sequence[Any]
    ) -> list[int] | None:
        state_ids = []
        try:
            for req in reqs:
                state_ids.append(int(self._request_state_ids[req]))
        except (KeyError, TypeError):
            return None
        return state_ids

    def record_execution(
        self,
        *,
        eval_epoch_id: int,
        logical_step: int,
        reqs: Sequence[Any],
        batch: Any,
        lm_head_rows: int,
        microbatch_id: int = 0,
    ) -> None:
        row_state_ids = self._cached_execution_state_ids(reqs)
        host_batch = None
        if row_state_ids is None:
            row_state_ids, host_batch = self._state_ids_for_rows(reqs, batch)
        multiplicity = batch.multiplicity.detach().cpu().tolist()
        if any(int(value) != 1 for value in multiplicity):
            raise ValueError("motivation execution observer requires explicit rows")
        record: dict[str, Any] = {
            "eval_epoch_id": int(eval_epoch_id),
            "microbatch_id": int(microbatch_id),
            "logical_step": int(logical_step),
            "effective_transformer_rows": len(reqs),
            "effective_lm_head_rows": int(lm_head_rows),
            "row_state_ids": row_state_ids,
            "distinct_complete_states": len(set(row_state_ids)),
        }
        record["repeated_rows"] = (
            record["effective_transformer_rows"]
            - record["distinct_complete_states"]
        )
        if self.capture_full_mapping:
            logical_slots = (
                host_batch.logical_slot_ids
                if host_batch is not None
                else batch.logical_slot_ids.detach().cpu()
            )
            record["row_logical_slot_ids"] = [
                int(value) for value in logical_slots.tolist()
            ]
        self.execution_epochs.append(record)

    def record_population(
        self,
        *,
        phase: str,
        logical_step: int,
        reqs: Sequence[Any],
        batch: Any,
        event_id: int | None = None,
    ) -> None:
        if phase not in ("post_token_pre_resample", "post_resample"):
            raise ValueError(f"unsupported observer phase: {phase}")
        row_state_ids, host_batch = self._state_ids_for_rows(reqs, batch)
        multiplicities = [
            int(value) for value in host_batch.multiplicity.tolist()
        ]
        state_counts: Counter[int] = Counter()
        for state_id, count in zip(row_state_ids, multiplicities, strict=True):
            state_counts[state_id] += count
        active = sum(multiplicities)
        snapshot: dict[str, Any] = {
            "snapshot_id": len(self.population_snapshots),
            "phase": phase,
            "logical_step": int(logical_step),
            "event_id": event_id,
            "active_logical_particles": active,
            "distinct_active_states": len(state_counts),
            "rho": len(state_counts) / active if active else None,
            "state_counts": {
                str(state_id): count for state_id, count in sorted(state_counts.items())
            },
        }
        if self.capture_full_mapping:
            snapshot["group_state_ids"] = row_state_ids
            snapshot["group_multiplicities"] = multiplicities
            snapshot["logical_slot_ids"] = [
                int(value) for value in host_batch.logical_slot_ids.tolist()
            ]
        self.population_snapshots.append(snapshot)

    def next_event_id(self) -> int:
        event_id = self._event_count
        self._event_count += 1
        return event_id

    def record_terminal(
        self,
        *,
        logical_step: int,
        reqs: Sequence[Any],
        batch: Any,
    ) -> None:
        state_ids, host_batch = self._state_ids_for_rows(reqs, batch)
        multiplicities = [
            int(value) for value in host_batch.multiplicity.tolist()
        ]
        self.terminal_snapshots.append(
            {
                "logical_step": int(logical_step),
                "state_ids": state_ids,
                "multiplicities": multiplicities,
                "terminal_logical_particles": sum(multiplicities),
            }
        )

    def record_resampling_event(
        self,
        *,
        event_id: int,
        logical_step: int,
        active_parent_indices: Sequence[int],
        active_offspring_counts: Sequence[int],
    ) -> None:
        self.resampling_events.append(
            {
                "event_id": int(event_id),
                "logical_step": int(logical_step),
                "active_parent_indices": [
                    int(value) for value in active_parent_indices
                ],
                "active_offspring_counts": [
                    int(value) for value in active_offspring_counts
                ],
            }
        )

    def finish(self, *, steps: int, termination: str) -> None:
        self._finished = {"steps": int(steps), "termination": str(termination)}

    def to_dict(self) -> dict[str, Any]:
        execution_by_epoch: dict[int, list[dict[str, Any]]] = {}
        for item in self.execution_epochs:
            execution_by_epoch.setdefault(int(item["eval_epoch_id"]), []).append(item)
        epoch_statistics = [
            {
                "eval_epoch_id": epoch,
                "logical_step": int(items[0]["logical_step"]),
                **repeated_row_statistics(items),
            }
            for epoch, items in sorted(execution_by_epoch.items())
        ]
        total_b = sum(item["effective_transformer_rows"] for item in epoch_statistics)
        total_d = sum(item["distinct_complete_states"] for item in epoch_statistics)
        return {
            "schema_version": SCHEMA_VERSION,
            "byte_order": sys.byteorder,
            "run_metadata": self.run_metadata,
            "prompt_token_ids": list(self.prompt_token_ids),
            "token_history_dictionary": self._histories,
            "capture_full_mapping": self.capture_full_mapping,
            "max_event_k": self.max_event_k,
            "state_dictionary": self._states,
            "execution_microbatches": self.execution_epochs,
            "execution_epochs": epoch_statistics,
            "population_snapshots": self.population_snapshots,
            "terminal_snapshots": self.terminal_snapshots,
            "resampling_events": self.resampling_events,
            "summary": {
                "sum_effective_transformer_rows": total_b,
                "sum_distinct_complete_states": total_d,
                "repeated_row_fraction": 1.0 - total_d / total_b if total_b else None,
                "resampling_event_count": len(self.resampling_events),
                **self._finished,
            },
        }

    def write_json_gz(self, path: str | Path) -> dict[str, Any]:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        payload = self.to_dict()
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as handle:
            json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
            handle.write("\n")
        temporary.replace(target)
        return dict(payload["summary"])


def _json_tensor_field(
    value: tuple[str, tuple[int, ...], bytes]
) -> dict[str, Any]:
    dtype, shape, raw = value
    return {"dtype": dtype, "shape": list(shape), "bytes_hex": raw.hex()}
