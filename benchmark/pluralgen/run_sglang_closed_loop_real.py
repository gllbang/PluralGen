from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time
from array import array
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(PROJECT_ROOT / ".cache"))
os.environ["PATH"] = f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}"

import torch
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.pluralgen.algorithms.config import ASMCConfig, PowerSMCConfig
from sglang.srt.pluralgen.algorithms.final_reducer import (
    FinalParticleGroup,
    asmc_weighted_reduce,
    power_smc_weighted_reduce,
)
from sglang.srt.pluralgen.density_head.rng import RNGContext
from sglang.srt.pluralgen.density_plan.compiler import DensityPlanCompiler
from sglang.srt.pluralgen.density_plan.shape_table import ShapeTable
from sglang.srt.pluralgen.density_plan.support import SupportDescriptor
from sglang.srt.pluralgen.evaluation.adapters import load_dataset_adapter
from sglang.srt.pluralgen.evaluation.resource_monitor import (
    NvmlProcessMemoryQuery,
    PeakMemoryMonitor,
)
from sglang.srt.pluralgen.runtime.forward import PluralGenForwardMetadata
from sglang.srt.pluralgen.runtime.kv import ParticleKVRowManager
from sglang.srt.pluralgen.runtime.scheduler import (
    PluralGenSchedulerState,
    consume_pluralgen_result,
)
from sglang.srt.pluralgen.runtime.state import FoldedParticleBatch
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from benchmark.pluralgen.anonymity import portable_command, portable_path
from benchmark.pluralgen.reproducibility import collect_reproducibility
from benchmark.pluralgen.resource_budget import effective_horizon
from benchmark.pluralgen.run_sglang_cached_real import (
    TreeCacheNamespace,
    _clear_runner,
    _resolve_prefill_input,
)
from benchmark.pluralgen.run_sglang_wave_real import initialize_runner
from benchmark.pluralgen.seed_schedule import resolve_seeds


@dataclass
class RequestContext:
    request_id: int
    client_id: int
    dataset_index: int
    submit_time: float
    effective_horizon: int
    admission_start_time: float | None = None


@dataclass
class PhaseTotals:
    physical_transformer_rows: int = 0
    physical_lm_head_rows: int = 0
    resample_count: int = 0

    def absorb(self, state: PluralGenSchedulerState) -> None:
        self.physical_transformer_rows += state.physical_transformer_rows
        self.physical_lm_head_rows += state.physical_lm_head_rows
        self.resample_count += state.resample_count


class ClosedLoopPhase:
    def __init__(
        self,
        *,
        runner,
        tokenizer,
        adapter,
        prompt_ids: dict[int, list[int]],
        dataset_indices: list[int],
        config,
        shape_table: ShapeTable,
        particles: int,
        concurrency: int,
        horizon: int,
        representation: str,
        seed: int,
        min_completed_requests: int,
        min_duration_seconds: float,
        max_wall_seconds: float,
        workload: str = "steady",
        arrival_rate: float = 0.0,
        burst_size: int = 1,
        slo_ms: float = 1000.0,
        cohort_batching: bool = True,
    ) -> None:
        self.runner = runner
        self.tokenizer = tokenizer
        self.adapter = adapter
        self.prompt_ids = prompt_ids
        self.dataset_indices = dataset_indices
        self.config = config
        self.shape_table = shape_table
        self.particles = particles
        self.concurrency = concurrency
        self.horizon = horizon
        self.representation = representation
        self.seed = seed
        self.min_completed_requests = min_completed_requests
        self.min_duration_seconds = min_duration_seconds
        self.max_wall_seconds = max_wall_seconds
        self.required_indices = (
            set(dataset_indices)
            if min_completed_requests >= len(dataset_indices)
            else set()
        )
        self.measured_indices: set[int] = set()
        self.workload = workload
        self.arrival_rate = arrival_rate if arrival_rate > 0 else float(concurrency)
        self.burst_size = max(1, burst_size)
        self.slo_ms = slo_ms
        self.cohort_batching = cohort_batching
        self._arrival_rng = random.Random(seed ^ 0x5EED)
        self._next_arrival_time = phase_start = time.perf_counter()
        self.kv_manager = ParticleKVRowManager(
            runner.req_to_token_pool, runner.token_to_kv_pool_allocator
        )
        self.cohorts: list[ScheduleBatch] = []
        self.requests: dict[int, RequestContext] = {}
        self.records: list[dict] = []
        self.totals = PhaseTotals()
        self.next_request_id = 1
        self.next_prompt = 0
        self.peak_active_rows = 0
        self.peak_kv_pages = 0
        self.cohort_merges = 0
        self.density_timing_events = []
        eos = tokenizer.eos_token_id
        self.eos_token_ids = tuple(
            eos if isinstance(eos, (list, tuple)) else (() if eos is None else (eos,))
        )
        self.completion_candidate_token_ids = frozenset(
            token_id
            for token, token_id in tokenizer.get_vocab().items()
            if "}" in token
        )

    def run(self) -> dict:
        phase_start = time.perf_counter()
        accepting = True
        stop_time = None
        initial_clients = list(range(self.concurrency))
        batch = self._admit(initial_clients, phase_start)
        self._execute(batch, is_prefill=True)
        completed = self._process_batch(batch, phase_start, measured=True)
        if batch.pluralgen_metadata is not None:
            self.cohorts.append(batch)
        self._observe_resources()
        if completed:
            replacement = self._admit(completed, self._scheduled_submit_time(len(completed)))
            self._execute(replacement, is_prefill=True)
            nested = self._process_batch(replacement, phase_start, measured=True)
            if nested:
                raise RuntimeError("a replacement completed during its first token")
            if replacement.pluralgen_metadata is not None:
                self.cohorts.append(replacement)

        while self.cohorts:
            now = time.perf_counter()
            if self.max_wall_seconds > 0 and now - phase_start > self.max_wall_seconds:
                raise TimeoutError("closed-loop phase exceeded max-wall-seconds")
            batch = self.cohorts.pop(0)
            batch = self._merge_ready_cohorts(batch)
            batch.prepare_for_decode()
            self._execute(batch, is_prefill=False)
            completed_clients = self._process_batch(
                batch, phase_start, measured=accepting
            )
            if batch.pluralgen_metadata is not None:
                self.cohorts.append(batch)
            self._observe_resources()

            measured_records = sum(record["measured"] for record in self.records)
            elapsed = time.perf_counter() - phase_start
            if accepting and (
                measured_records >= self.min_completed_requests
                and elapsed >= self.min_duration_seconds
                and self.required_indices.issubset(self.measured_indices)
            ):
                accepting = False
                stop_time = time.perf_counter()
            if accepting and completed_clients:
                admitted = self._admit(completed_clients, self._scheduled_submit_time(len(completed_clients)))
                self._execute(admitted, is_prefill=True)
                nested = self._process_batch(admitted, phase_start, measured=True)
                if nested:
                    raise RuntimeError("a replacement completed during its first token")
                if admitted.pluralgen_metadata is not None:
                    self.cohorts.append(admitted)
                self._observe_resources()

        if stop_time is None:
            stop_time = time.perf_counter()
        if self.requests:
            raise RuntimeError("closed-loop phase ended with live request metadata")
        if self.kv_manager.page_refcounts:
            raise RuntimeError(
                f"PluralGen KV leak: {self.kv_manager.page_refcounts}"
            )
        measured = [record for record in self.records if record["measured"]]
        latencies = [record["completion_latency_ms"] for record in measured]
        completion_times = sorted(
            record["completion_time_since_phase_start_ms"] for record in measured
        )
        admission_waits = [record["admission_wait_ms"] for record in measured]
        duration = stop_time - phase_start
        logical_tokens = sum(record["generated_tokens"] for record in measured)
        p50_ms = _percentile(latencies, 0.50)
        max_completion_gap_ms = max(
            current - previous
            for previous, current in zip(
                [0.0, *completion_times[:-1]], completion_times, strict=True
            )
        )
        return {
            "representation": self.representation,
            "duration_seconds": duration,
            "completed_requests": len(measured),
            "drained_requests": len(self.records) - len(measured),
            "requests_per_second": len(measured) / duration,
            "logical_particle_tokens_per_second": (
                logical_tokens * self.particles / duration
            ),
            "completion_latency_mean_ms": statistics.mean(latencies),
            "completion_latency_p50_ms": p50_ms,
            "completion_latency_p95_ms": _percentile(latencies, 0.95),
            "completion_latency_p99_ms": _percentile(latencies, 0.99),
            "admission_wait_mean_ms": statistics.mean(admission_waits),
            "admission_wait_p95_ms": _percentile(admission_waits, 0.95),
            "max_completion_gap_ms": max_completion_gap_ms,
            "max_completion_gap_to_p50": max_completion_gap_ms / p50_ms,
            "peak_active_rows": self.peak_active_rows,
            "peak_kv_pages": self.peak_kv_pages,
            "physical_transformer_rows": self.totals.physical_transformer_rows,
            "physical_lm_head_rows": self.totals.physical_lm_head_rows,
            "density_head_ms": _elapsed_event_ms(self.density_timing_events),
            "resample_count": self.totals.resample_count,
            "cohort_merges": self.cohort_merges,
            "cohort_batching": self.cohort_batching,
            "parsed_rate": statistics.mean(record["parsed"] for record in measured),
            "accuracy": statistics.mean(record["correct"] for record in measured),
            "slo_ms": self.slo_ms,
            "slo_violation_rate": statistics.mean(
                record["completion_latency_ms"] > self.slo_ms for record in measured
            ),
            "goodput_requests_per_second": sum(
                record["correct"] and record["completion_latency_ms"] <= self.slo_ms
                for record in measured
            ) / duration,
            "workload": self.workload,
            "arrival_rate": self.arrival_rate,
            "burst_size": self.burst_size,
            "records": self.records,
        }

    def _scheduled_submit_time(self, count: int) -> float:
        """Generate open-loop admission timestamps for the dynamic workload."""
        now = time.perf_counter()
        if self.workload == "burst":
            return now
        if self.workload == "poisson":
            self._next_arrival_time = max(now, self._next_arrival_time)
            for _ in range(max(1, count)):
                self._next_arrival_time += self._arrival_rng.expovariate(self.arrival_rate)
        else:  # steady
            self._next_arrival_time = max(now, self._next_arrival_time)
            self._next_arrival_time += max(1, count) / self.arrival_rate
        delay = self._next_arrival_time - now
        if delay > 0:
            time.sleep(delay)
        return self._next_arrival_time

    def _admit(self, client_ids: list[int], submit_time: float) -> ScheduleBatch:
        reqs = []
        contexts = []
        for client_id in client_ids:
            request_id = self.next_request_id
            self.next_request_id += 1
            dataset_index = self.dataset_indices[
                self.next_prompt % len(self.dataset_indices)
            ]
            self.next_prompt += 1
            context = RequestContext(
                request_id=request_id,
                client_id=client_id,
                dataset_index=dataset_index,
                submit_time=submit_time,
                effective_horizon=effective_horizon(
                    self.horizon,
                    len(self.prompt_ids[dataset_index]),
                    self.runner.model_config.context_len,
                ),
            )
            self.requests[request_id] = context
            contexts.append(context)
            tokens = self.prompt_ids[dataset_index]
            req = Req(
                rid=f"pf-closed-{self.representation}-{request_id}",
                origin_input_text="",
                origin_input_ids=array("q", tokens),
                sampling_params=SamplingParams(
                    temperature=1.0,
                    top_k=0,
                    top_p=1.0,
                    max_new_tokens=context.effective_horizon,
                ),
            )
            req.full_untruncated_fill_ids = array("q", tokens)
            req.logprob_start_len = -1
            req.set_extend_range(len(req.prefix_indices), len(req.origin_input_ids))
            reqs.append(req)

        tree_cache = TreeCacheNamespace(
            page_size=self.runner.server_args.page_size,
            device=self.runner.device,
            token_to_kv_pool_allocator=self.runner.token_to_kv_pool_allocator,
        )
        batch = ScheduleBatch.init_new(
            reqs=reqs,
            req_to_token_pool=self.runner.req_to_token_pool,
            token_to_kv_pool_allocator=self.runner.token_to_kv_pool_allocator,
            tree_cache=tree_cache,
            model_config=self.runner.model_config,
            enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        if not batch.multimodal_inputs:
            batch.multimodal_inputs = None
        batch.prepare_for_extend()
        _resolve_prefill_input(batch)
        self.kv_manager.adopt(batch.req_pool_indices, batch.seq_lens)
        request_ids = torch.tensor(
            [context.request_id for context in contexts],
            dtype=torch.int64,
            device=self.runner.device,
        )
        request_count = len(contexts)
        state = FoldedParticleBatch(
            multiplicity=torch.full(
                (request_count,),
                self.particles,
                dtype=torch.int32,
                device=self.runner.device,
            ),
            log_weight=torch.zeros(
                request_count, dtype=torch.float32, device=self.runner.device
            ),
            base_loglik=torch.zeros(
                request_count, dtype=torch.float32, device=self.runner.device
            ),
            finished=torch.zeros(
                request_count, dtype=torch.bool, device=self.runner.device
            ),
            algorithm_state=torch.zeros(
                (request_count, 1), dtype=torch.float32, device=self.runner.device
            ),
            member_offsets=torch.arange(
                0,
                (request_count + 1) * self.particles,
                self.particles,
                dtype=torch.int64,
                device=self.runner.device,
            ),
            logical_slot_ids=torch.arange(
                self.particles, dtype=torch.int64, device=self.runner.device
            ).repeat(request_count),
            request_id=request_ids,
            token_step=torch.zeros(
                request_count, dtype=torch.int64, device=self.runner.device
            ),
            resample_epoch=torch.zeros(
                request_count, dtype=torch.int64, device=self.runner.device
            ),
        )
        support = SupportDescriptor(
            vocab_size=self.runner.model_config.vocab_size,
            eos_token_ids=self.eos_token_ids,
            min_new_tokens=self.adapter.min_new_tokens,
        )
        compiler = DensityPlanCompiler(self.shape_table)
        plan = (
            compiler.compile_asmc(
                self.config,
                support,
                0,
                request_count,
                self.particles,
                logical_particles=request_count * self.particles,
            )
            if isinstance(self.config, ASMCConfig)
            else compiler.compile_power_smc(
                self.config,
                support,
                0,
                request_count,
                self.particles,
                logical_particles=request_count * self.particles,
            )
        )
        batch.pluralgen_metadata = PluralGenForwardMetadata(
            batch=state,
            plan=plan,
            rng_context=RNGContext(self.seed, 0, 0, 0),
            logical_particles=request_count * self.particles,
            max_multiplicity=self.particles,
            algorithm_config=self.config,
            representation=self.representation,
            shape_table=self.shape_table,
            collect_density_timing=True,
        )
        batch.pluralgen_kv_manager = self.kv_manager
        batch.pluralgen_scheduler_state = PluralGenSchedulerState()
        admission_start = time.perf_counter()
        for context in contexts:
            context.admission_start_time = admission_start
        return batch

    def _execute(self, batch: ScheduleBatch, *, is_prefill: bool) -> None:
        del is_prefill
        self.peak_active_rows = max(
            self.peak_active_rows,
            len(batch.reqs) + sum(len(cohort.reqs) for cohort in self.cohorts),
        )
        self.peak_kv_pages = max(
            self.peak_kv_pages, len(self.kv_manager.page_refcounts)
        )
        forward_batch = ForwardBatch.init_new(
            batch, self.runner, return_hidden_states_before_norm=False
        )
        output = self.runner.forward(forward_batch).logits_output
        if output.pluralgen_output is None:
            raise RuntimeError("PluralGen density output is missing")
        if output.pluralgen_density_start_event is not None:
            self.density_timing_events.append(
                (
                    output.pluralgen_density_start_event,
                    output.pluralgen_density_end_event,
                )
            )
        consume_pluralgen_result(
            batch,
            output.pluralgen_output,
            is_complete=self._is_complete,
            min_new_tokens=self.adapter.min_new_tokens,
            completion_candidate_token_ids=(
                self.completion_candidate_token_ids or None
            ),
        )

    def _process_batch(
        self, batch: ScheduleBatch, phase_start: float, *, measured: bool
    ) -> list[int]:
        state = batch.pluralgen_scheduler_state
        active_ids = (
            set(batch.pluralgen_metadata.batch.request_id.detach().cpu().tolist())
            if batch.pluralgen_metadata is not None
            else set()
        )
        represented_ids = active_ids | {group.request_id for group in state.absorbed}
        complete_ids = sorted(
            request_id for request_id in represented_ids if request_id not in active_ids
        )
        horizon_ids = set()
        if batch.pluralgen_metadata is not None:
            folded = batch.pluralgen_metadata.batch
            for request_id in active_ids:
                indices = torch.nonzero(
                    folded.request_id == request_id, as_tuple=False
                ).flatten()
                steps = torch.unique(folded.token_step[indices])
                if steps.numel() != 1:
                    raise RuntimeError(
                        "one request has mixed token steps at completion"
                    )
                if int(steps.item()) >= self.requests[request_id].effective_horizon:
                    horizon_ids.add(request_id)
            complete_ids.extend(sorted(horizon_ids))
        complete_ids = sorted(set(complete_ids))
        if not complete_ids:
            return []

        groups_by_request = self._collect_groups(batch, state, complete_ids)
        completed_clients = []
        for request_id in complete_ids:
            context = self.requests.pop(request_id)
            groups = groups_by_request[request_id]
            final, answer = self._reduce(request_id, groups, state)
            expected = self.adapter.examples[context.dataset_index].answer
            correct = (
                self.adapter.score(answer, expected) if answer is not None else False
            )
            completion_time = time.perf_counter()
            completed_clients.append(context.client_id)
            self.records.append(
                {
                    "request_id": request_id,
                    "client_id": context.client_id,
                    "dataset_index": context.dataset_index,
                    "measured": measured,
                    "completion_time_since_phase_start_ms": (
                        completion_time - phase_start
                    )
                    * 1000,
                    "completion_latency_ms": (completion_time - context.submit_time)
                    * 1000,
                    "admission_wait_ms": max(
                        0.0,
                        (
                            (context.admission_start_time or context.submit_time)
                            - context.submit_time
                        )
                        * 1000,
                    ),
                    "generated_tokens": max(len(group.trajectory) for group in groups),
                    "effective_horizon": context.effective_horizon,
                    "parsed": answer is not None,
                    "correct": correct,
                    "final_answer": answer,
                }
            )
            if measured:
                self.measured_indices.add(context.dataset_index)

        state.absorbed = [
            group for group in state.absorbed if group.request_id not in complete_ids
        ]
        if horizon_ids:
            self._remove_active_requests(batch, horizon_ids)
        if batch.pluralgen_metadata is None:
            self.totals.absorb(state)
        return completed_clients

    def _remove_active_requests(
        self, batch: ScheduleBatch, request_ids: set[int]
    ) -> None:
        metadata = batch.pluralgen_metadata
        if metadata is None:
            return
        keep = torch.tensor(
            [
                int(request_id) not in request_ids
                for request_id in metadata.batch.request_id.detach().cpu().tolist()
            ],
            dtype=torch.bool,
            device=metadata.batch.request_id.device,
        )
        remove_indices = torch.nonzero(~keep, as_tuple=False).flatten()
        self.kv_manager.release(batch.req_pool_indices[remove_indices])
        keep_indices = torch.nonzero(keep, as_tuple=False).flatten()
        if keep_indices.numel() == 0:
            batch.filter_batch(keep_indices=[])
            batch.pluralgen_metadata = None
            return
        next_folded = metadata.batch.select_groups(keep_indices)
        keep_host = keep_indices.detach().cpu().tolist()
        if batch.multimodal_inputs is not None and len(batch.multimodal_inputs) != len(
            batch.reqs
        ):
            batch.multimodal_inputs = None
        batch.filter_batch(keep_indices=keep_host)
        batch.pluralgen_metadata = metadata.for_next_step(
            next_folded,
            resample_epoch=int(next_folded.group_resample_epochs().max().item()),
        )

    def _collect_groups(self, batch, state, request_ids: list[int]):
        selected = {request_id: [] for request_id in request_ids}
        if batch.pluralgen_metadata is not None:
            folded = batch.pluralgen_metadata.batch
            for index, req in enumerate(batch.reqs):
                request_id = int(folded.request_id[index].item())
                if request_id not in selected:
                    continue
                selected[request_id].append(
                    FinalParticleGroup(
                        trajectory=tuple(int(token) for token in req.output_ids),
                        multiplicity=int(folded.multiplicity[index].item()),
                        log_weight=float(folded.log_weight[index].item()),
                        base_loglik=float(folded.base_loglik[index].item()),
                    )
                )
        for group in state.absorbed:
            if group.request_id not in selected:
                continue
            selected[group.request_id].append(
                FinalParticleGroup(
                    trajectory=tuple(int(token) for token in group.request.output_ids),
                    multiplicity=group.multiplicity,
                    log_weight=group.log_weight,
                    base_loglik=group.base_loglik,
                )
            )
        for request_id, groups in selected.items():
            if sum(group.multiplicity for group in groups) != self.particles:
                raise RuntimeError(
                    f"request {request_id} lost logical particle population"
                )
        return selected

    def _reduce(
        self,
        request_id: int,
        groups: list[FinalParticleGroup],
        state: PluralGenSchedulerState,
    ):
        if isinstance(self.config, ASMCConfig):
            output = asmc_weighted_reduce(
                groups,
                lambda tokens: self.adapter.parse(
                    self.tokenizer.decode(tokens, skip_special_tokens=True)
                ),
                target_alpha=self.config.target_alpha,
            )
            return output, output.answer
        output = power_smc_weighted_reduce(
            groups,
            RNGContext(
                self.seed,
                request_id,
                state.resample_count_by_request.get(request_id, 0),
                max(len(group.trajectory) for group in groups),
            ),
        )
        answer = self.adapter.parse(
            self.tokenizer.decode(output.trajectory, skip_special_tokens=True)
        )
        return output, answer

    def _is_complete(self, tokens) -> bool:
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return self.adapter.completion_answer(text) is not None

    def _merge_ready_cohorts(self, batch: ScheduleBatch) -> ScheduleBatch:
        if not self.cohort_batching:
            return batch
        for other in self.cohorts:
            batch.merge_batch(other)
            self.cohort_merges += 1
        self.cohorts = []
        return batch

    def _observe_resources(self) -> None:
        active_rows = sum(len(batch.reqs) for batch in self.cohorts)
        self.peak_active_rows = max(self.peak_active_rows, active_rows)
        self.peak_kv_pages = max(
            self.peak_kv_pages, len(self.kv_manager.page_refcounts)
        )


def main() -> None:
    args = parse_args()
    trace_seeds = resolve_seeds(args.seed, args.repeats, args.seeds)
    visible_device = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_device is None or "," in visible_device:
        raise RuntimeError("closed-loop benchmark requires exactly one visible GPU")
    if (
        min(
            args.particles,
            args.concurrency,
            args.horizon,
            args.repeats,
            args.min_completed_requests,
        )
        <= 0
    ):
        raise ValueError("positive benchmark sizes are required")
    if args.warmup_horizon is not None and args.warmup_horizon <= 0:
        raise ValueError("warmup-horizon must be positive when provided")
    if args.max_running_requests < 2 * args.particles * args.concurrency:
        raise ValueError("max-running-requests cannot cover resampling CoW")
    if not args.disable_cuda_graph and args.cuda_graph_max_bs <= 0:
        raise ValueError("cuda-graph-max-bs must be positive")
    os.environ.setdefault("SGLANG_NATIVE_MOVE_KV_CACHE", "1")
    torch.set_grad_enabled(False)
    runner, tokenizer = initialize_runner(args)
    adapter = load_dataset_adapter(args.dataset, PROJECT_ROOT)
    dataset_indices = (
        args.dataset_indices
        if args.dataset_indices is not None
        else list(range(len(adapter.examples)))
    )
    if not dataset_indices or any(
        index < 0 or index >= len(adapter.examples) for index in dataset_indices
    ):
        raise ValueError("dataset indices are empty or outside the pinned split")
    prompt_ids = {
        index: tokenizer.encode(adapter.format_prompt(adapter.examples[index]))
        for index in dataset_indices
    }
    config = ASMCConfig() if args.algorithm == "asmc" else PowerSMCConfig()
    shape_table = (
        ShapeTable.from_file(args.shape_table) if args.shape_table else ShapeTable()
    )
    nvml_query = (
        None
        if args.disable_nvml
        else NvmlProcessMemoryQuery(visible_device=visible_device)
    )
    representations = tuple(dict.fromkeys(args.representations))
    runs = {"explicit": [], "folded": []}
    measurement_orders = []
    try:
        for repeat, measurement_seed in enumerate(trace_seeds):
            order = (
                ("explicit", "folded") if repeat % 2 == 0 else ("folded", "explicit")
            )
            order = tuple(item for item in order if item in representations)
            measurement_orders.append(order)
            for representation in order:
                result = None
                monitor = None
                nvml_sample = None
                try:
                    _clear_runner(runner)
                    warmup = ClosedLoopPhase(
                        runner=runner,
                        tokenizer=tokenizer,
                        adapter=adapter,
                        prompt_ids=prompt_ids,
                        dataset_indices=dataset_indices,
                        config=config,
                        shape_table=shape_table,
                        particles=args.particles,
                        concurrency=args.concurrency,
                        horizon=(
                            args.horizon
                            if args.warmup_horizon is None
                            else min(args.horizon, args.warmup_horizon)
                        ),
                        representation=representation,
                        seed=10_000 + repeat,
                        min_completed_requests=args.warmup_requests,
                        min_duration_seconds=0.0,
                        max_wall_seconds=args.max_wall_seconds,
                        workload=args.workload,
                        arrival_rate=args.arrival_rate,
                        burst_size=args.burst_size,
                        slo_ms=args.slo_ms,
                        cohort_batching=not args.disable_cohort_batching,
                    )
                    warmup.run()
                    _clear_runner(runner)
                    torch.cuda.synchronize()
                    torch_allocated_baseline = torch.cuda.memory_allocated()
                    torch_reserved_baseline = torch.cuda.memory_reserved()
                    torch.cuda.reset_peak_memory_stats()
                    monitor = (
                        PeakMemoryMonitor(nvml_query, args.nvml_poll_ms)
                        if nvml_query is not None
                        else None
                    )
                    if monitor is not None:
                        monitor.start()
                    result = ClosedLoopPhase(
                        runner=runner,
                        tokenizer=tokenizer,
                        adapter=adapter,
                        prompt_ids=prompt_ids,
                        dataset_indices=dataset_indices,
                        config=config,
                        shape_table=shape_table,
                        particles=args.particles,
                        concurrency=args.concurrency,
                        horizon=args.horizon,
                        representation=representation,
                        seed=measurement_seed,
                        min_completed_requests=args.min_completed_requests,
                        min_duration_seconds=args.min_duration_seconds,
                        max_wall_seconds=args.max_wall_seconds,
                        workload=args.workload,
                        arrival_rate=args.arrival_rate,
                        burst_size=args.burst_size,
                        slo_ms=args.slo_ms,
                        cohort_batching=not args.disable_cohort_batching,
                    ).run()
                    torch.cuda.synchronize()
                except Exception as error:
                    outcome = _classify_phase_exception(error)
                    if outcome == "error":
                        raise
                    result = {
                        "representation": representation,
                        "repeat": repeat,
                        "outcome": outcome,
                        "error": f"{type(error).__name__}: {error}",
                        "completed_requests": 0,
                        "requests_per_second": 0.0,
                        "records": [],
                    }
                finally:
                    if monitor is not None:
                        nvml_sample = monitor.stop()
                if result.get("outcome") is None:
                    result.update(
                        {
                            "repeat": repeat,
                            "seed": measurement_seed,
                            "outcome": "ok",
                            "torch_allocated_baseline_bytes": torch_allocated_baseline,
                            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "torch_peak_allocated_delta_bytes": max(
                                0,
                                torch.cuda.max_memory_allocated()
                                - torch_allocated_baseline,
                            ),
                            "torch_reserved_baseline_bytes": torch_reserved_baseline,
                            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                            "torch_peak_reserved_delta_bytes": max(
                                0,
                                torch.cuda.max_memory_reserved()
                                - torch_reserved_baseline,
                            ),
                            "nvml_process_baseline_bytes": (
                                nvml_sample.baseline_bytes if nvml_sample else None
                            ),
                            "nvml_process_peak_bytes": (
                                nvml_sample.peak_bytes if nvml_sample else None
                            ),
                            "nvml_process_peak_delta_bytes": (
                                nvml_sample.delta_bytes if nvml_sample else None
                            ),
                        }
                    )
                else:
                    _clear_runner(runner)
                    torch.cuda.empty_cache()
                result["seed"] = measurement_seed
                runs[representation].append(result)
                summary = {
                    "repeat": repeat,
                    "representation": representation,
                    "outcome": result["outcome"],
                    "completed_requests": result["completed_requests"],
                    "requests_per_second": result["requests_per_second"],
                }
                if result["outcome"] == "ok":
                    summary.update(
                        {
                            "p95_ms": result["completion_latency_p95_ms"],
                            "peak_kv_pages": result["peak_kv_pages"],
                            "cohort_merges": result["cohort_merges"],
                        }
                    )
                else:
                    summary["error"] = result["error"]
                print(json.dumps(summary, sort_keys=True), flush=True)
    finally:
        if nvml_query is not None:
            nvml_query.close()

    explicit_successes = [
        record for record in runs["explicit"] if record["outcome"] == "ok"
    ]
    folded_successes = [
        record for record in runs["folded"] if record["outcome"] == "ok"
    ]
    explicit_rps = (
        statistics.median(
            record["requests_per_second"] for record in explicit_successes
        )
        if explicit_successes
        else None
    )
    folded_rps = (
        statistics.median(
            record["requests_per_second"] for record in folded_successes
        )
        if folded_successes
        else None
    )
    payload = {
        "created_unix": time.time(),
        "command": portable_command(sys.argv),
        "scope": "closed_loop_multi_request_mixed_token_step_batching",
        "cuda_visible_devices": visible_device,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "model": portable_path(args.model),
        "reproducibility": collect_reproducibility(args.model),
        "algorithm": args.algorithm,
        "algorithm_config": vars(config),
        "shape_table_source": portable_path(args.shape_table),
        "shape_table": shape_table.to_dict(),
        "dataset": adapter.name,
        "dataset_indices": dataset_indices,
        "particles_per_request": args.particles,
        "concurrency": args.concurrency,
        "horizon": args.horizon,
        "max_total_tokens": args.max_total_tokens,
        "allocated_kv_tokens": runner.max_total_num_tokens,
        "repeats": args.repeats,
        "warmup_requests": args.warmup_requests,
        "warmup_horizon": (
            args.horizon
            if args.warmup_horizon is None
            else min(args.horizon, args.warmup_horizon)
        ),
        "trace_seeds": list(trace_seeds),
        "measurement_orders": measurement_orders,
        "representations": list(representations),
        "min_completed_requests": args.min_completed_requests,
        "min_duration_seconds": args.min_duration_seconds,
        "workload": args.workload,
        "arrival_rate": args.arrival_rate,
        "burst_size": args.burst_size,
        "slo_ms": args.slo_ms,
        "cohort_batching": not args.disable_cohort_batching,
        "explicit_median_requests_per_second": explicit_rps,
        "folded_median_requests_per_second": folded_rps,
        "throughput_speedup": (
            folded_rps / explicit_rps if explicit_rps is not None else None
        ),
        "runs": runs,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"output": str(output), "throughput_speedup": payload["throughput_speedup"]}
        )
    )


def _elapsed_event_ms(events: list[tuple]) -> float:
    if events:
        events[-1][1].synchronize()
    return sum(start.elapsed_time(end) for start, end in events)


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile needs at least one value")
    position = quantile * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _classify_phase_exception(error: Exception) -> str:
    if isinstance(error, TimeoutError):
        return "timeout"
    lowered = f"{type(error).__name__}: {error}".lower()
    oom_markers = (
        "outofmemoryerror",
        "cuda out of memory",
        "out of memory. try to lower your batch size",
        "not enough memory for memory pool",
        "failed to allocate memory",
    )
    return "oom" if any(marker in lowered for marker in oom_markers) else "error"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=str(PROJECT_ROOT / "models/Qwen2.5-Math-1.5B-Instruct")
    )
    parser.add_argument("--algorithm", choices=("asmc", "power_smc"), default="asmc")
    parser.add_argument("--shape-table")
    parser.add_argument("--dataset", default="math500")
    parser.add_argument("--dataset-indices", type=int, nargs="+")
    parser.add_argument("--particles", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=3072)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--warmup-requests", type=int, default=10)
    parser.add_argument("--warmup-horizon", type=int)
    parser.add_argument("--min-completed-requests", type=int, default=200)
    parser.add_argument("--min-duration-seconds", type=float, default=900.0)
    parser.add_argument(
        "--max-wall-seconds", type=float, default=3600.0,
        help="maximum seconds per phase; 0 disables the limit",
    )
    parser.add_argument("--workload", choices=("steady", "burst", "poisson"), default="steady")
    parser.add_argument("--arrival-rate", type=float, default=0.0, help="requests/second; 0 derives from concurrency")
    parser.add_argument("--burst-size", type=int, default=1)
    parser.add_argument("--slo-ms", type=float, default=1000.0)
    parser.add_argument("--page-size", type=int, default=1)
    parser.add_argument("--mem-fraction-static", type=float, default=0.9)
    parser.add_argument("--max-total-tokens", type=int, default=65536)
    parser.add_argument("--max-running-requests", type=int, default=256)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=128)
    parser.add_argument("--attention-backend", default="triton")
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--disable-cohort-batching", action="store_true")
    parser.add_argument(
        "--representations",
        choices=("explicit", "folded"),
        nargs="+",
        default=("explicit", "folded"),
    )
    parser.add_argument("--disable-nvml", action="store_true")
    parser.add_argument("--nvml-poll-ms", type=float, default=2.0)
    parser.add_argument(
        "--output",
        default="artifacts/pluralgen/concurrency/qwen15b_closed_loop.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
