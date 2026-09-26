from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from array import array
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(PROJECT_ROOT / ".cache"))
os.environ["PATH"] = f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}"

import torch
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed.parallel_state_wrapper import ParallelState
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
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
from sglang.srt.runtime_context import publish
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.hf_transformers_utils import get_tokenizer

from benchmark.pluralgen.anonymity import portable_command, portable_path
from benchmark.pluralgen.reproducibility import collect_reproducibility
from benchmark.pluralgen.run_sglang_cached_real import (
    TreeCacheNamespace,
    _clear_runner,
    _resolve_prefill_input,
)


def main() -> None:
    args = parse_args()
    visible_device = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_device is None or "," in visible_device:
        raise RuntimeError("wave benchmark requires exactly one visible GPU")
    if min(args.particles, args.concurrency, args.horizon, args.repeats) <= 0:
        raise ValueError(
            "particles, concurrency, horizon, and repeats must be positive"
        )
    if args.max_running_requests < 2 * args.particles * args.concurrency:
        raise ValueError(
            "max-running-requests must cover two logical populations per request"
        )
    if not args.disable_cuda_graph and args.cuda_graph_max_bs < (
        args.particles * args.concurrency
    ):
        raise ValueError("cuda-graph-max-bs must cover the explicit wave")
    os.environ.setdefault("SGLANG_NATIVE_MOVE_KV_CACHE", "1")
    torch.set_grad_enabled(False)
    runner, tokenizer = initialize_runner(args)
    adapter = load_dataset_adapter(args.dataset, PROJECT_ROOT)
    indices = _resolve_indices(
        args.dataset_indices, args.concurrency, len(adapter.examples)
    )
    prompts = [
        tokenizer.encode(adapter.format_prompt(adapter.examples[i])) for i in indices
    ]
    config = ASMCConfig() if args.algorithm == "asmc" else PowerSMCConfig()
    shape_table = (
        ShapeTable.from_file(args.shape_table) if args.shape_table else ShapeTable()
    )
    nvml_query = (
        None
        if args.disable_nvml
        else NvmlProcessMemoryQuery(visible_device=visible_device)
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    try:
        for representation in ("explicit", "folded"):
            _clear_runner(runner)
            run_wave(
                runner,
                prompts,
                config,
                args.particles,
                min(args.horizon, 4),
                representation,
                seed=10_000,
                shape_table=shape_table,
            )

        timings = {"explicit": [], "folded": []}
        records = {"explicit": [], "folded": []}
        for repeat in range(args.repeats):
            order = (
                ("explicit", "folded")
                if repeat % 2 == 0
                else ("folded", "explicit")
            )
            for representation in order:
                _clear_runner(runner)
                run_wave(
                    runner,
                    prompts,
                    config,
                    args.particles,
                    args.horizon,
                    representation,
                    seed=args.seed + repeat,
                    shape_table=shape_table,
                )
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
                start = time.perf_counter()
                try:
                    record = run_wave(
                        runner,
                        prompts,
                        config,
                        args.particles,
                        args.horizon,
                        representation,
                        seed=args.seed + repeat,
                        shape_table=shape_table,
                    )
                    torch.cuda.synchronize()
                    elapsed_s = time.perf_counter() - start
                finally:
                    nvml_sample = monitor.stop() if monitor is not None else None
                record.update(
                    {
                        "latency_ms": elapsed_s * 1000,
                        "requests_per_second": args.concurrency / elapsed_s,
                        "logical_particle_tokens_per_second": (
                            args.concurrency
                            * args.particles
                            * record["steps"]
                            / elapsed_s
                        ),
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
                            torch.cuda.max_memory_reserved() - torch_reserved_baseline,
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
                        "nvml_samples": nvml_sample.samples if nvml_sample else 0,
                    }
                )
                timings[representation].append(record["latency_ms"])
                records[representation].append(record)
                print(
                    json.dumps(
                        {
                            "repeat": repeat,
                            "representation": representation,
                            "latency_ms": record["latency_ms"],
                            "requests_per_second": record["requests_per_second"],
                            "peak_unique_rows": record["peak_unique_rows"],
                            "peak_kv_pages": record["peak_kv_pages"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    finally:
        if nvml_query is not None:
            nvml_query.close()

    explicit_ms = statistics.median(timings["explicit"])
    folded_ms = statistics.median(timings["folded"])
    coupled_matches = [
        explicit["trajectory_digests"] == folded["trajectory_digests"]
        for explicit, folded in zip(records["explicit"], records["folded"], strict=True)
    ]
    payload = {
        "created_unix": time.time(),
        "command": portable_command(sys.argv),
        "scope": "synchronized_multi_request_wave_not_closed_loop",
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
        "dataset_indices": indices,
        "particles_per_request": args.particles,
        "concurrency": args.concurrency,
        "horizon": args.horizon,
        "repeats": args.repeats,
        "fixed_horizon": True,
        "cuda_graph": not args.disable_cuda_graph,
        "explicit_median_ms": explicit_ms,
        "folded_median_ms": folded_ms,
        "speedup": explicit_ms / folded_ms,
        "explicit_median_requests_per_second": (
            args.concurrency / (explicit_ms / 1000)
        ),
        "folded_median_requests_per_second": (
            args.concurrency / (folded_ms / 1000)
        ),
        "coupled_trajectory_matches": coupled_matches,
        "runs": records,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "speedup": payload["speedup"]}))


def initialize_runner(args):
    server_args = ServerArgs(
        model_path=args.model,
        tokenizer_path=args.model,
        tp_size=1,
        mem_fraction_static=args.mem_fraction_static,
        disable_cuda_graph=args.disable_cuda_graph,
        disable_radix_cache=True,
        trust_remote_code=True,
        page_size=args.page_size,
        attention_backend=args.attention_backend,
        max_total_tokens=args.max_total_tokens,
        max_running_requests=args.max_running_requests,
        return_hidden_states_mode=(None if args.disable_cuda_graph else "last"),
        enable_pluralgen_cuda_graph=not args.disable_cuda_graph,
        cuda_graph_max_bs_decode=(
            None if args.disable_cuda_graph else args.cuda_graph_max_bs
        ),
    )
    port_args = PortArgs.init_new(server_args)
    publish(server_args, role="scheduler")
    model_config = ModelConfig.from_server_args(server_args)
    runner = ModelRunner(
        model_config=model_config,
        mem_fraction_static=server_args.mem_fraction_static,
        gpu_id=0,
        ps=ParallelState.trivial(tp_size=1),
        nccl_port=port_args.nccl_port,
        server_args=server_args,
    )
    runner.alloc_memory_pool()
    runner.init_attention_backends()
    runner.init_cuda_graphs()
    tokenizer = get_tokenizer(
        server_args.tokenizer_path,
        tokenizer_mode=server_args.tokenizer_mode,
        trust_remote_code=server_args.trust_remote_code,
    )
    return runner, tokenizer


def run_wave(
    runner,
    prompt_ids: list[list[int]],
    config,
    particles: int,
    horizon: int,
    representation: str,
    seed: int,
    shape_table: ShapeTable | None = None,
) -> dict:
    requests = []
    for request_index, tokens in enumerate(prompt_ids, start=1):
        req = Req(
            rid=f"pf-wave-{representation}-{seed}-{request_index}",
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                max_new_tokens=horizon,
            ),
        )
        req.full_untruncated_fill_ids = array("q", tokens)
        req.logprob_start_len = -1
        req.set_extend_range(len(req.prefix_indices), len(req.origin_input_ids))
        requests.append(req)

    tree_cache = TreeCacheNamespace(
        page_size=runner.server_args.page_size,
        device=runner.device,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
    )
    batch = ScheduleBatch.init_new(
        reqs=requests,
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
        tree_cache=tree_cache,
        model_config=runner.model_config,
        enable_overlap=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    batch.prepare_for_extend()
    _resolve_prefill_input(batch)
    kv_manager = ParticleKVRowManager(
        runner.req_to_token_pool, runner.token_to_kv_pool_allocator
    )
    kv_manager.adopt(batch.req_pool_indices, batch.seq_lens)

    request_count = len(requests)
    request_ids = torch.arange(
        1, request_count + 1, dtype=torch.int64, device=runner.device
    )
    state = FoldedParticleBatch(
        multiplicity=torch.full(
            (request_count,), particles, dtype=torch.int32, device=runner.device
        ),
        log_weight=torch.zeros(
            request_count, dtype=torch.float32, device=runner.device
        ),
        base_loglik=torch.zeros(
            request_count, dtype=torch.float32, device=runner.device
        ),
        finished=torch.zeros(request_count, dtype=torch.bool, device=runner.device),
        algorithm_state=torch.zeros(
            (request_count, 1), dtype=torch.float32, device=runner.device
        ),
        member_offsets=torch.arange(
            0,
            (request_count + 1) * particles,
            particles,
            dtype=torch.int64,
            device=runner.device,
        ),
        logical_slot_ids=torch.arange(
            particles, dtype=torch.int64, device=runner.device
        ).repeat(request_count),
        request_id=request_ids,
        token_step=torch.zeros(request_count, dtype=torch.int64, device=runner.device),
        resample_epoch=torch.zeros(
            request_count, dtype=torch.int64, device=runner.device
        ),
    )
    support = SupportDescriptor(vocab_size=runner.model_config.vocab_size)
    shape_table = shape_table or ShapeTable()
    compiler = DensityPlanCompiler(shape_table)
    plan = (
        compiler.compile_asmc(
            config,
            support,
            0,
            request_count,
            particles,
            logical_particles=request_count * particles,
        )
        if isinstance(config, ASMCConfig)
        else compiler.compile_power_smc(
            config,
            support,
            0,
            request_count,
            particles,
            logical_particles=request_count * particles,
        )
    )
    batch.pluralgen_metadata = PluralGenForwardMetadata(
        batch=state,
        plan=plan,
        rng_context=RNGContext(seed, 0, 0, 0),
        logical_particles=request_count * particles,
        max_multiplicity=particles,
        algorithm_config=config,
        representation=representation,
        shape_table=shape_table,
    )
    batch.pluralgen_kv_manager = kv_manager
    batch.pluralgen_scheduler_state = PluralGenSchedulerState()

    trace = []
    for step in range(horizon):
        if step:
            batch.prepare_for_decode()
        forward_batch = ForwardBatch.init_new(
            batch, runner, return_hidden_states_before_norm=False
        )
        runner_output = runner.forward(forward_batch)
        result = runner_output.logits_output
        if result.pluralgen_output is None:
            raise RuntimeError("PluralGen density output is missing")
        consume_pluralgen_result(batch, result.pluralgen_output)
        scheduler_state = batch.pluralgen_scheduler_state
        trace.append(
            {
                "step": step,
                "unique_rows": len(batch.reqs),
                "kv_pages": len(kv_manager.page_refcounts),
                "resample_count": scheduler_state.resample_count,
                "cuda_graph_replay": runner_output.can_run_graph,
            }
        )

    scheduler_state = batch.pluralgen_scheduler_state
    groups_by_request = _groups_by_request(batch, scheduler_state, request_count)
    trajectory_digests = _trajectory_digests(
        batch, scheduler_state, request_count, particles
    )
    selected_masses = []
    for request_id, groups in groups_by_request.items():
        context = RNGContext(
            seed,
            request_id,
            scheduler_state.resample_count_by_request.get(request_id, 0),
            horizon,
        )
        if isinstance(config, ASMCConfig):
            reduced = asmc_weighted_reduce(
                groups, lambda _: None, target_alpha=config.target_alpha
            )
        else:
            reduced = power_smc_weighted_reduce(groups, context)
        selected_masses.append(reduced.selected_group_mass)

    if batch.req_pool_indices.numel():
        kv_manager.release(batch.req_pool_indices)
    if kv_manager.page_refcounts:
        raise RuntimeError(f"PluralGen KV leak: {kv_manager.page_refcounts}")
    return {
        "representation": representation,
        "steps": len(trace),
        "requests": request_count,
        "peak_unique_rows": max(item["unique_rows"] for item in trace),
        "peak_kv_pages": max(item["kv_pages"] for item in trace),
        "physical_transformer_rows": scheduler_state.physical_transformer_rows,
        "physical_lm_head_rows": scheduler_state.physical_lm_head_rows,
        "resample_count": scheduler_state.resample_count,
        "resample_count_by_request": scheduler_state.resample_count_by_request,
        "cuda_graph_replay_steps": sum(item["cuda_graph_replay"] for item in trace),
        "trajectory_digests": trajectory_digests,
        "final_selected_group_masses": selected_masses,
        "trace": trace,
    }


def _groups_by_request(batch, scheduler_state, request_count: int):
    grouped = {request_id: [] for request_id in range(1, request_count + 1)}
    if batch.pluralgen_metadata is not None:
        folded = batch.pluralgen_metadata.batch
        for index, req in enumerate(batch.reqs):
            request_id = int(folded.request_id[index].item())
            grouped[request_id].append(
                FinalParticleGroup(
                    trajectory=tuple(int(token) for token in req.output_ids),
                    multiplicity=int(folded.multiplicity[index].item()),
                    log_weight=float(folded.log_weight[index].item()),
                    base_loglik=float(folded.base_loglik[index].item()),
                )
            )
    for group in scheduler_state.absorbed:
        grouped[group.request_id].append(
            FinalParticleGroup(
                trajectory=tuple(int(token) for token in group.request.output_ids),
                multiplicity=group.multiplicity,
                log_weight=group.log_weight,
                base_loglik=group.base_loglik,
            )
        )
    if any(not groups for groups in grouped.values()):
        raise RuntimeError("a request lost its complete particle population")
    return grouped


def _trajectory_digests(batch, scheduler_state, request_count: int, particles: int):
    trajectories = {
        request_id: {} for request_id in range(1, request_count + 1)
    }
    if batch.pluralgen_metadata is not None:
        folded = batch.pluralgen_metadata.batch
        for index, req in enumerate(batch.reqs):
            request_id = int(folded.request_id[index].item())
            start = int(folded.member_offsets[index].item())
            end = int(folded.member_offsets[index + 1].item())
            tokens = [int(token) for token in req.output_ids]
            for slot in folded.logical_slot_ids[start:end].detach().cpu().tolist():
                trajectories[request_id][int(slot)] = tokens
    for group in scheduler_state.absorbed:
        tokens = [int(token) for token in group.request.output_ids]
        for slot in group.logical_slot_ids.tolist():
            trajectories[group.request_id][int(slot)] = tokens
    result = []
    for request_id in range(1, request_count + 1):
        if sorted(trajectories[request_id]) != list(range(particles)):
            raise RuntimeError("logical particle slots were not preserved per request")
        canonical = [trajectories[request_id][slot] for slot in range(particles)]
        result.append(
            hashlib.sha256(
                json.dumps(canonical, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        )
    return result


def _resolve_indices(indices: list[int], concurrency: int, dataset_size: int):
    if not indices:
        raise ValueError("dataset-indices cannot be empty")
    if any(index < 0 or index >= dataset_size for index in indices):
        raise ValueError("dataset index is outside the pinned split")
    return [indices[index % len(indices)] for index in range(concurrency)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=str(PROJECT_ROOT / "models/Qwen2.5-Math-1.5B-Instruct")
    )
    parser.add_argument("--algorithm", choices=("asmc", "power_smc"), default="asmc")
    parser.add_argument("--shape-table")
    parser.add_argument("--dataset", default="math500")
    parser.add_argument("--dataset-indices", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--particles", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--page-size", type=int, default=1)
    parser.add_argument("--mem-fraction-static", type=float, default=0.9)
    parser.add_argument("--max-total-tokens", type=int, default=8192)
    parser.add_argument("--max-running-requests", type=int, default=256)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=128)
    parser.add_argument("--attention-backend", default="triton")
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--disable-nvml", action="store_true")
    parser.add_argument("--nvml-poll-ms", type=float, default=2.0)
    parser.add_argument(
        "--output",
        default="artifacts/pluralgen/concurrency/qwen15b_wave.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
