from __future__ import annotations

import copy
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from sglang.srt.pluralgen.density_head.interface import OffspringCountTable
from sglang.srt.pluralgen.density_head.rng import RNGContext
from sglang.srt.pluralgen.runtime.forward import density_execution_stats
from sglang.srt.pluralgen.runtime.step import advance_from_offspring
from sglang.srt.pluralgen.runtime.weight_resample import (
    compressed_ess,
    systematic_offspring_counts,
)


@dataclass
class AbsorbedParticleGroup:
    request: Any
    multiplicity: int
    log_weight: float
    base_loglik: float
    logical_slot_ids: torch.Tensor
    request_id: int
    resample_epoch: int


@dataclass
class PluralGenSchedulerState:
    absorbed: list[AbsorbedParticleGroup] = field(default_factory=list)
    physical_transformer_rows: int = 0
    physical_lm_head_rows: int = 0
    resample_count: int = 0
    ess_history: list[float] = field(default_factory=list)
    resample_count_by_request: dict[int, int] = field(default_factory=dict)
    ess_history_by_request: dict[int, list[float]] = field(default_factory=dict)
    root_requests: dict[int, Any] = field(default_factory=dict)
    particles_by_request: dict[int, int] = field(default_factory=dict)
    configs_by_request: dict[int, Any] = field(default_factory=dict)

    def merged_with(
        self, other: PluralGenSchedulerState
    ) -> PluralGenSchedulerState:
        """Combine scheduler accounting for disjoint request cohorts."""
        overlap = set(self.resample_count_by_request) & set(
            other.resample_count_by_request
        )
        overlap.update(
            set(self.ess_history_by_request) & set(other.ess_history_by_request)
        )
        overlap.update(set(self.root_requests) & set(other.root_requests))
        if overlap:
            raise ValueError("scheduler cohorts contain overlapping request ids")
        return PluralGenSchedulerState(
            absorbed=[*self.absorbed, *other.absorbed],
            physical_transformer_rows=(
                self.physical_transformer_rows + other.physical_transformer_rows
            ),
            physical_lm_head_rows=(
                self.physical_lm_head_rows + other.physical_lm_head_rows
            ),
            resample_count=self.resample_count + other.resample_count,
            ess_history=[*self.ess_history, *other.ess_history],
            resample_count_by_request={
                **self.resample_count_by_request,
                **other.resample_count_by_request,
            },
            ess_history_by_request={
                **self.ess_history_by_request,
                **other.ess_history_by_request,
            },
            root_requests={**self.root_requests, **other.root_requests},
            particles_by_request={
                **self.particles_by_request,
                **other.particles_by_request,
            },
            configs_by_request={
                **self.configs_by_request,
                **other.configs_by_request,
            },
        )


def consume_pluralgen_result(
    schedule_batch,
    offspring: OffspringCountTable,
    *,
    is_complete: Callable[[Sequence[int]], bool] | None = None,
    min_new_tokens: int = 0,
    completion_check_window_tokens: int = 256,
    completion_candidate_token_ids: frozenset[int] | None = None,
    motivation_observer=None,
) -> None:
    """Commit an MDH result into SGLang request rows and paged KV ownership."""
    metadata = schedule_batch.pluralgen_metadata
    kv_manager = schedule_batch.pluralgen_kv_manager
    if metadata is None or kv_manager is None:
        raise ValueError("PluralGen result requires scheduler metadata and KV owner")
    if len(schedule_batch.reqs) != metadata.batch.multiplicity.numel():
        raise ValueError("physical request rows do not match folded groups")
    if schedule_batch.multimodal_inputs and any(
        item is not None for item in schedule_batch.multimodal_inputs
    ):
        raise NotImplementedError(
            "PluralGen scheduler currently supports text requests"
        )
    schedule_batch.multimodal_inputs = None
    offspring.validate(metadata.logical_particles)
    transition = advance_from_offspring(metadata.batch, offspring, metadata.plan)
    next_all = transition.batch
    next_parent = transition.parent_group
    next_token = transition.token_id
    if metadata.representation == "explicit" or not metadata.persistent_folding:
        next_all, next_parent, next_token = _expand_explicit_groups(
            next_all, next_parent, next_token
        )
    elif metadata.max_group_multiplicity is not None:
        next_all, next_parent, next_token = _cap_folded_groups(
            next_all,
            next_parent,
            next_token,
            metadata.max_group_multiplicity,
        )
    if is_complete is not None:
        if min_new_tokens < 0 or completion_check_window_tokens <= 0:
            raise ValueError("invalid PluralGen completion policy")
        completion_mask = []
        parent_host = next_parent.detach().cpu().tolist()
        token_host = next_token.detach().cpu().tolist()
        for parent_index, token in zip(parent_host, token_host, strict=True):
            prior = schedule_batch.reqs[parent_index].output_ids
            generated_length = len(prior) + 1
            if generated_length < min_new_tokens or (
                completion_candidate_token_ids is not None
                and int(token) not in completion_candidate_token_ids
            ):
                completion_mask.append(False)
                continue
            tail_start = max(0, generated_length - completion_check_window_tokens)
            tail = list(prior[tail_start:])
            tail.append(int(token))
            completion_mask.append(bool(is_complete(tail)))
        parsed_finished = torch.tensor(
            completion_mask, dtype=torch.bool, device=next_all.finished.device
        )
        next_all.finished = next_all.finished | parsed_finished
    state = schedule_batch.pluralgen_scheduler_state
    if state is not None and state.root_requests:
        service_finished = []
        for ordinal, (parent_index, token) in enumerate(
            zip(
                next_parent.detach().cpu().tolist(),
                next_token.detach().cpu().tolist(),
                strict=True,
            )
        ):
            candidate = _clone_group_request(
                schedule_batch.reqs[parent_index], int(token), None, ordinal
            )
            candidate.update_finish_state()
            service_finished.append(candidate.finished())
        next_all.finished = next_all.finished | torch.tensor(
            service_finished,
            dtype=torch.bool,
            device=next_all.finished.device,
        )
    device = next_all.finished.device
    active_indices = torch.nonzero(~next_all.finished, as_tuple=False).flatten()
    finished_indices = torch.nonzero(next_all.finished, as_tuple=False).flatten()

    parent_rows = schedule_batch.req_pool_indices
    parent_seq_lens = schedule_batch.seq_lens
    active_parents = next_parent[active_indices]
    forked = kv_manager.fork(parent_rows, parent_seq_lens, active_parents)

    if state is None:
        state = PluralGenSchedulerState()
        schedule_batch.pluralgen_scheduler_state = state
    state.physical_transformer_rows += len(schedule_batch.reqs)
    state.physical_lm_head_rows += density_execution_stats(metadata)["lm_head_rows"]

    old_reqs = schedule_batch.reqs
    active_reqs = []
    for ordinal, group_index in enumerate(active_indices.detach().cpu().tolist()):
        parent_index = int(next_parent[group_index].item())
        token = int(next_token[group_index].item())
        row = int(forked.req_pool_indices[ordinal].item())
        child = _clone_group_request(old_reqs[parent_index], token, row, ordinal)
        if motivation_observer is not None:
            motivation_observer.register_transition(
                old_reqs[parent_index], child, token
            )
        active_reqs.append(child)

    finished_reqs = []
    for group_index in finished_indices.detach().cpu().tolist():
        parent_index = int(next_parent[group_index].item())
        token = int(next_token[group_index].item())
        req = _clone_group_request(old_reqs[parent_index], token, None, group_index)
        if motivation_observer is not None:
            motivation_observer.register_transition(
                old_reqs[parent_index], req, token
            )
            finished_reqs.append(req)
        start = int(next_all.member_offsets[group_index].item())
        end = int(next_all.member_offsets[group_index + 1].item())
        state.absorbed.append(
            AbsorbedParticleGroup(
                request=req,
                multiplicity=int(next_all.multiplicity[group_index].item()),
                log_weight=float(next_all.log_weight[group_index].item()),
                base_loglik=float(next_all.base_loglik[group_index].item()),
                logical_slot_ids=next_all.logical_slot_ids[start:end].detach().cpu(),
                request_id=int(next_all.request_id[group_index].item()),
                resample_epoch=int(
                    _group_resample_epochs(next_all)[group_index].item()
                ),
            )
        )

    active_tokens = next_token[active_indices].to(torch.int64)
    active_orig_seq_lens = None
    if schedule_batch.orig_seq_lens is not None:
        active_orig_seq_lens = schedule_batch.orig_seq_lens[
            active_parents.to(schedule_batch.orig_seq_lens.device)
        ]
    active_batch = next_all.select_groups(active_indices.to(device))
    if motivation_observer is not None:
        logical_steps = torch.unique(active_batch.token_step)
        logical_step = (
            int(logical_steps.item())
            if logical_steps.numel() == 1
            else int(metadata.rng_context.token_step) + 1
        )
        motivation_observer.record_population(
            phase="post_token_pre_resample",
            logical_step=logical_step,
            reqs=active_reqs,
            batch=active_batch,
        )
        if finished_reqs:
            motivation_observer.record_terminal(
                logical_step=logical_step,
                reqs=finished_reqs,
                batch=next_all.select_groups(finished_indices.to(device)),
            )
    resample_count_before = state.resample_count
    (
        active_batch,
        active_reqs,
        forked,
        active_tokens,
        active_orig_seq_lens,
        resample_epoch,
    ) = _maybe_resample(
        metadata=metadata,
        state=state,
        kv_manager=kv_manager,
        active_batch=active_batch,
        active_reqs=active_reqs,
        active_rows=forked,
        active_tokens=active_tokens,
        active_orig_seq_lens=active_orig_seq_lens,
        motivation_observer=motivation_observer,
    )
    if motivation_observer is not None and state.resample_count > resample_count_before:
        logical_steps = torch.unique(active_batch.token_step)
        logical_step = (
            int(logical_steps.item())
            if logical_steps.numel() == 1
            else int(metadata.rng_context.token_step) + 1
        )
        event_id = int(motivation_observer.resampling_events[-1]["event_id"])
        motivation_observer.record_population(
            phase="post_resample",
            logical_step=logical_step,
            reqs=active_reqs,
            batch=active_batch,
            event_id=event_id,
        )
    if (
        metadata.representation == "folded"
        and metadata.persistent_folding
        and metadata.max_group_multiplicity is not None
    ):
        (
            active_batch,
            active_reqs,
            forked,
            active_tokens,
            active_orig_seq_lens,
        ) = _cap_active_groups(
            active_batch,
            active_reqs,
            forked,
            active_tokens,
            active_orig_seq_lens,
            metadata.max_group_multiplicity,
            kv_manager,
        )

    schedule_batch.reqs = active_reqs
    schedule_batch.req_pool_indices = forked.req_pool_indices
    schedule_batch.req_pool_indices_cpu = forked.req_pool_indices.detach().cpu()
    schedule_batch.seq_lens = forked.seq_lens
    schedule_batch.seq_lens_cpu = forked.seq_lens.detach().cpu()
    schedule_batch.input_ids = active_tokens
    schedule_batch.out_cache_loc = None
    schedule_batch.seq_lens_sum = None

    if active_orig_seq_lens is not None:
        schedule_batch.orig_seq_lens = active_orig_seq_lens
    if len(active_reqs) == 0:
        schedule_batch.pluralgen_metadata = None
        return

    schedule_batch.pluralgen_metadata = metadata.for_next_step(
        active_batch, resample_epoch=resample_epoch
    )

    # The ordinary sampler is bypassed, but ForwardBatch still consumes aligned
    # sampling tensors for request metadata and attention setup.
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    schedule_batch.sampling_info = SamplingBatchInfo.from_schedule_batch(
        schedule_batch, schedule_batch.model_config.vocab_size
    )


def _maybe_resample(
    *,
    metadata,
    state: PluralGenSchedulerState,
    kv_manager,
    active_batch,
    active_reqs,
    active_rows,
    active_tokens,
    active_orig_seq_lens,
    motivation_observer=None,
):
    config = metadata.algorithm_config
    default_epoch = metadata.rng_context.resample_epoch
    if config is None:
        return (
            active_batch,
            active_reqs,
            active_rows,
            active_tokens,
            active_orig_seq_lens,
            default_epoch,
        )
    active_request_ids = torch.unique(active_batch.request_id, sorted=True)
    if active_request_ids.numel() == 0:
        return (
            active_batch,
            active_reqs,
            active_rows,
            active_tokens,
            active_orig_seq_lens,
            default_epoch,
        )
    all_multiplicity = [active_batch.multiplicity]
    all_log_weight = [active_batch.log_weight]
    all_request_ids = [active_batch.request_id]
    all_resample_epochs = [_group_resample_epochs(active_batch)]
    if state.absorbed:
        all_multiplicity.append(
            torch.tensor(
                [group.multiplicity for group in state.absorbed],
                dtype=active_batch.multiplicity.dtype,
                device=active_batch.multiplicity.device,
            )
        )
        all_log_weight.append(
            torch.tensor(
                [group.log_weight for group in state.absorbed],
                dtype=active_batch.log_weight.dtype,
                device=active_batch.log_weight.device,
            )
        )
        all_request_ids.append(
            torch.tensor(
                [group.request_id for group in state.absorbed],
                dtype=active_batch.request_id.dtype,
                device=active_batch.request_id.device,
            )
        )
        all_resample_epochs.append(
            torch.tensor(
                [group.resample_epoch for group in state.absorbed],
                dtype=active_batch.resample_epoch.dtype,
                device=active_batch.resample_epoch.device,
            )
        )
    multiplicity = torch.cat(all_multiplicity)
    log_weight = torch.cat(all_log_weight)
    request_ids = torch.cat(all_request_ids)
    resample_epochs = torch.cat(all_resample_epochs)
    counts = multiplicity.clone()
    resampled_requests: set[int] = set()
    ess_values = []
    for request_id in active_request_ids.detach().cpu().tolist():
        active_indices = torch.nonzero(
            active_batch.request_id == request_id, as_tuple=False
        ).flatten()
        token_steps = torch.unique(active_batch.token_step[active_indices])
        if token_steps.numel() != 1:
            raise ValueError("one request cannot contain mixed active token steps")
        token_step = int(token_steps.item())
        indices = torch.nonzero(request_ids == request_id, as_tuple=False).flatten()
        request_multiplicity = multiplicity[indices]
        request_log_weight = log_weight[indices]
        ess = compressed_ess(request_multiplicity, request_log_weight)
        ess_value = float(ess.item())
        ess_values.append(ess_value)
        state.ess_history_by_request.setdefault(int(request_id), []).append(ess_value)
        population = int(request_multiplicity.sum().item())
        epochs = torch.unique(resample_epochs[indices])
        if epochs.numel() != 1:
            raise ValueError("one request cannot contain mixed resample epochs")
        epoch = int(epochs.item())
        should_resample = (
            token_step % config.block_size == 0
            and ess_value < config.ess_threshold * population
        )
        if not should_resample:
            continue
        counts[indices] = systematic_offspring_counts(
            request_multiplicity,
            request_log_weight,
            RNGContext(
                request_seed=metadata.rng_context.request_seed,
                request_id=int(request_id),
                resample_epoch=epoch,
                token_step=token_step,
            ),
        )
        resampled_requests.add(int(request_id))
        state.resample_count_by_request[int(request_id)] = (
            state.resample_count_by_request.get(int(request_id), 0) + 1
        )
    state.ess_history.append(sum(ess_values) / len(ess_values))
    if not resampled_requests:
        next_epoch = int(active_batch.group_resample_epochs().max().item())
        return (
            active_batch,
            active_reqs,
            active_rows,
            active_tokens,
            active_orig_seq_lens,
            next_epoch,
        )

    active_count = active_batch.multiplicity.numel()
    active_counts = counts[:active_count]
    if metadata.representation == "explicit":
        keep_active = torch.repeat_interleave(
            torch.arange(active_count, device=active_counts.device),
            active_counts.to(torch.int64),
        )
    else:
        keep_active = torch.nonzero(active_counts > 0, as_tuple=False).flatten()
    kept_rows = kv_manager.fork(
        active_rows.req_pool_indices, active_rows.seq_lens, keep_active
    )
    keep_host = keep_active.detach().cpu().tolist()
    if metadata.representation == "explicit":
        source_active_reqs = active_reqs
        active_reqs = [
            _clone_resampled_request(
                source_active_reqs[index],
                int(kept_rows.req_pool_indices[ordinal].item()),
                ordinal,
            )
            for ordinal, index in enumerate(keep_host)
        ]
        if motivation_observer is not None:
            for child, source_index in zip(active_reqs, keep_host, strict=True):
                motivation_observer.register_alias(
                    source_active_reqs[source_index], child
                )
    else:
        active_reqs = [active_reqs[index] for index in keep_host]
    active_tokens = active_tokens[keep_active.to(active_tokens.device)]
    if active_orig_seq_lens is not None:
        active_orig_seq_lens = active_orig_seq_lens[
            keep_active.to(active_orig_seq_lens.device)
        ]
    active_batch = active_batch.select_groups(keep_active)
    selected_counts = (
        torch.ones_like(active_counts[keep_active])
        if metadata.representation == "explicit"
        else active_counts[keep_active]
    )
    active_batch, slot_cursors = _apply_partitioned_resample(
        active_batch, selected_counts, resampled_requests
    )

    if motivation_observer is not None:
        logical_steps = torch.unique(active_batch.token_step)
        logical_step = (
            int(logical_steps.item())
            if logical_steps.numel() == 1
            else int(metadata.rng_context.token_step) + 1
        )
        # The post-resample snapshot receives the event ID after this function;
        # the ordered event arrays provide an unambiguous one-to-one mapping.
        event_id = motivation_observer.next_event_id()
        motivation_observer.record_resampling_event(
            event_id=event_id,
            logical_step=logical_step,
            active_parent_indices=keep_host,
            active_offspring_counts=active_counts.detach().cpu().tolist(),
        )

    next_absorbed = []
    for group, count in zip(
        state.absorbed, counts[active_count:].cpu().tolist(), strict=True
    ):
        if count <= 0:
            continue
        if group.request_id in resampled_requests:
            slot_cursor = slot_cursors.get(group.request_id, 0)
            group.multiplicity = int(count)
            group.log_weight = 0.0
            group.resample_epoch += 1
            group.logical_slot_ids = torch.arange(
                slot_cursor, slot_cursor + count, dtype=torch.int64
            )
            slot_cursors[group.request_id] = slot_cursor + count
        next_absorbed.append(group)
    state.absorbed = next_absorbed
    state.resample_count += len(resampled_requests)
    epoch_values = _group_resample_epochs(active_batch).detach().cpu().tolist()
    epoch_values.extend(group.resample_epoch for group in state.absorbed)
    next_epoch = max(
        (int(value) for value in epoch_values), default=default_epoch
    )
    return (
        active_batch,
        active_reqs,
        kept_rows,
        active_tokens,
        active_orig_seq_lens,
        next_epoch,
    )


def _group_resample_epochs(batch) -> torch.Tensor:
    return batch.group_resample_epochs()


def _apply_partitioned_resample(batch, counts, resampled_requests: set[int]):
    counts = counts.to(dtype=batch.multiplicity.dtype, device=batch.multiplicity.device)
    old_offsets = batch.member_offsets.clone()
    old_slots = batch.logical_slot_ids.clone()
    request_ids = batch.request_id.detach().cpu().tolist()
    resampled_mask = torch.tensor(
        [request_id in resampled_requests for request_id in request_ids],
        dtype=torch.bool,
        device=batch.log_weight.device,
    )
    batch.multiplicity = counts
    batch.log_weight = torch.where(
        resampled_mask, torch.zeros_like(batch.log_weight), batch.log_weight
    )
    epochs = _group_resample_epochs(batch).clone()
    epochs[resampled_mask] += 1
    batch.resample_epoch = epochs
    slot_cursors = {request_id: 0 for request_id in resampled_requests}
    selected_slots = []
    for index, (request_id, count) in enumerate(
        zip(request_ids, counts.detach().cpu().tolist(), strict=True)
    ):
        if request_id in resampled_requests:
            start = slot_cursors[request_id]
            selected_slots.append(
                torch.arange(
                    start,
                    start + count,
                    dtype=old_slots.dtype,
                    device=old_slots.device,
                )
            )
            slot_cursors[request_id] = start + count
        else:
            start = int(old_offsets[index].item())
            end = int(old_offsets[index + 1].item())
            selected_slots.append(old_slots[start:end])
    batch.member_offsets = torch.cat(
        [
            torch.zeros(1, dtype=torch.int64, device=counts.device),
            counts.to(torch.int64).cumsum(0),
        ]
    )
    batch.logical_slot_ids = (
        torch.cat(selected_slots)
        if selected_slots
        else old_slots.new_empty((0,))
    )
    return batch, slot_cursors


def _reset_resampled_batch(
    batch, counts: torch.Tensor, *, slot_start: int, resample_epoch: int
):
    counts = counts.to(dtype=batch.multiplicity.dtype, device=batch.multiplicity.device)
    offsets = torch.cat(
        [
            torch.zeros(1, dtype=torch.int64, device=counts.device),
            counts.to(torch.int64).cumsum(0),
        ]
    )
    population = int(counts.sum().item())
    batch.multiplicity = counts
    batch.log_weight = torch.zeros_like(batch.log_weight)
    batch.member_offsets = offsets
    batch.logical_slot_ids = torch.arange(
        slot_start,
        slot_start + population,
        dtype=batch.logical_slot_ids.dtype,
        device=batch.logical_slot_ids.device,
    )
    batch.resample_epoch = torch.tensor(
        [resample_epoch],
        dtype=batch.resample_epoch.dtype,
        device=batch.resample_epoch.device,
    )
    return batch


def _expand_explicit_groups(batch, parent_group, token_id):
    counts = batch.multiplicity.to(torch.int64)
    group_index = torch.repeat_interleave(
        torch.arange(counts.numel(), device=counts.device), counts
    )
    population = int(counts.sum().item())
    expanded = type(batch)(
        multiplicity=torch.ones(
            population, dtype=batch.multiplicity.dtype, device=counts.device
        ),
        log_weight=batch.log_weight[group_index],
        base_loglik=batch.base_loglik[group_index],
        finished=batch.finished[group_index],
        algorithm_state=batch.algorithm_state[group_index],
        member_offsets=torch.arange(
            population + 1, dtype=torch.int64, device=counts.device
        ),
        logical_slot_ids=batch.logical_slot_ids,
        request_id=batch.request_id[group_index],
        token_step=batch.token_step[group_index],
        resample_epoch=_group_resample_epochs(batch)[group_index],
    )
    return expanded, parent_group[group_index], token_id[group_index]


def _cap_folded_groups(batch, parent_group, token_id, cap: int):
    capped, group_index = _split_groups_at_multiplicity(batch, cap)
    return capped, parent_group[group_index], token_id[group_index]


def _split_groups_at_multiplicity(batch, cap: int):
    """Split large multiplicities without changing logical particle state."""
    if cap <= 0:
        raise ValueError("max_group_multiplicity must be positive")
    counts = [int(value) for value in batch.multiplicity.detach().cpu().tolist()]
    if all(count <= cap for count in counts):
        return batch, torch.arange(
            len(counts), dtype=torch.int64, device=batch.multiplicity.device
        )

    source_groups = []
    split_counts = []
    for group_index, count in enumerate(counts):
        full_chunks, remainder = divmod(count, cap)
        source_groups.extend([group_index] * (full_chunks + bool(remainder)))
        split_counts.extend([cap] * full_chunks)
        if remainder:
            split_counts.append(remainder)
    source = torch.tensor(
        source_groups, dtype=torch.int64, device=batch.multiplicity.device
    )
    multiplicity = torch.tensor(
        split_counts,
        dtype=batch.multiplicity.dtype,
        device=batch.multiplicity.device,
    )
    offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64, device=batch.member_offsets.device),
            multiplicity.to(torch.int64).cumsum(0),
        )
    )
    capped = type(batch)(
        multiplicity=multiplicity,
        log_weight=batch.log_weight[source],
        base_loglik=batch.base_loglik[source],
        finished=batch.finished[source],
        algorithm_state=batch.algorithm_state[source],
        member_offsets=offsets,
        logical_slot_ids=batch.logical_slot_ids,
        request_id=batch.request_id[source],
        token_step=batch.token_step[source],
        resample_epoch=_group_resample_epochs(batch)[source],
    )
    capped.validate()
    return capped, source


def _cap_active_groups(
    batch,
    reqs,
    rows,
    tokens,
    orig_seq_lens,
    cap: int,
    kv_manager,
):
    capped, source = _split_groups_at_multiplicity(batch, cap)
    if capped is batch:
        return batch, reqs, rows, tokens, orig_seq_lens
    capped_rows = kv_manager.fork(rows.req_pool_indices, rows.seq_lens, source)
    source_host = source.detach().cpu().tolist()
    capped_reqs = [
        _clone_resampled_request(
            reqs[parent_index],
            int(capped_rows.req_pool_indices[ordinal].item()),
            ordinal,
        )
        for ordinal, parent_index in enumerate(source_host)
    ]
    capped_tokens = tokens[source.to(tokens.device)]
    capped_orig_seq_lens = (
        None
        if orig_seq_lens is None
        else orig_seq_lens[source.to(orig_seq_lens.device)]
    )
    return capped, capped_reqs, capped_rows, capped_tokens, capped_orig_seq_lens


def _select_explicit_resampled(batch, parent_index, *, resample_epoch: int):
    population = parent_index.numel()
    selected = type(batch)(
        multiplicity=torch.ones(
            population,
            dtype=batch.multiplicity.dtype,
            device=batch.multiplicity.device,
        ),
        log_weight=torch.zeros(
            population, dtype=batch.log_weight.dtype, device=batch.log_weight.device
        ),
        base_loglik=batch.base_loglik[parent_index],
        finished=batch.finished[parent_index],
        algorithm_state=batch.algorithm_state[parent_index],
        member_offsets=torch.arange(
            population + 1,
            dtype=torch.int64,
            device=batch.member_offsets.device,
        ),
        logical_slot_ids=torch.arange(
            population,
            dtype=batch.logical_slot_ids.dtype,
            device=batch.logical_slot_ids.device,
        ),
        request_id=batch.request_id[parent_index],
        token_step=batch.token_step[parent_index],
        resample_epoch=torch.tensor(
            [resample_epoch],
            dtype=batch.resample_epoch.dtype,
            device=batch.resample_epoch.device,
        ),
    )
    return selected


def _clone_group_request(parent, token: int, req_pool_idx: int | None, ordinal: int):
    child = copy.copy(parent)
    child.output_ids = array(parent.output_ids.typecode, parent.output_ids)
    child.output_ids.append(token)
    child.full_untruncated_fill_ids = array(
        parent.full_untruncated_fill_ids.typecode, parent.full_untruncated_fill_ids
    )
    child.req_pool_idx = req_pool_idx
    child.kv = copy.copy(parent.kv)
    child.finished_reason = None
    child.finished_len = None
    child.finished_output = None
    child.to_finish = None
    child.rid = f"{parent.rid}:pf:{len(child.output_ids)}:{ordinal}"
    return child


def _clone_resampled_request(parent, req_pool_idx: int, ordinal: int):
    child = copy.copy(parent)
    child.output_ids = array(parent.output_ids.typecode, parent.output_ids)
    child.full_untruncated_fill_ids = array(
        parent.full_untruncated_fill_ids.typecode, parent.full_untruncated_fill_ids
    )
    child.req_pool_idx = req_pool_idx
    child.kv = copy.copy(parent.kv)
    child.rid = f"{parent.rid}:rs:{ordinal}"
    return child
