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
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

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
from sglang.srt.pluralgen.density_plan.ir import DensityBackend
from sglang.srt.pluralgen.density_plan.shape_table import ShapeTable
from sglang.srt.pluralgen.density_plan.support import SupportDescriptor
from sglang.srt.pluralgen.evaluation.adapters import load_dataset_adapter
from sglang.srt.pluralgen.evaluation.resource_monitor import (
    NvmlProcessMemoryQuery,
    PeakMemoryMonitor,
)
from sglang.srt.pluralgen.motivation_observer import (
    SCHEMA_VERSION as MOTIVATION_OBSERVER_SCHEMA,
)
from sglang.srt.pluralgen.motivation_observer import MotivationObserver
from sglang.srt.pluralgen.runtime.forward import (
    PluralGenForwardMetadata,
    density_execution_stats,
)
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
from benchmark.pluralgen.resource_budget import (
    effective_horizon,
    kv_capacity_horizon,
)
from benchmark.pluralgen.seed_schedule import resolve_seeds


class TreeCacheNamespace(SimpleNamespace):
    def supports_swa(self) -> bool:
        return False

    def supports_mamba(self) -> bool:
        return False

    def is_chunk_cache(self) -> bool:
        return False

    def is_tree_cache(self) -> bool:
        return True

    def evict(self, params) -> None:
        return None

    def available_and_evictable_str(self) -> str:
        allocator = self.token_to_kv_pool_allocator
        available = allocator.available_size()
        return f"available={available}, evictable=0"

    def pretty_print(self) -> None:
        print(self.available_and_evictable_str(), flush=True)


def main() -> None:
    args = parse_args()
    resolve_seeds(args.seed, args.repeats, args.seeds)
    if args.max_group_multiplicity is not None and args.max_group_multiplicity <= 0:
        raise ValueError("max-group-multiplicity must be positive")
    if args.motivation_observer_dir is not None:
        if tuple(dict.fromkeys(args.representations)) != ("explicit",):
            raise ValueError(
                "motivation observation must run only the explicit representation"
            )
        if args.dataset is None:
            raise ValueError("motivation observation requires a pinned dataset")
    visible_device = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_device is None or "," in visible_device:
        raise RuntimeError("run_sglang_cached_real.py requires exactly one visible GPU")
    max_running_requests = args.max_running_requests or 2 * args.particles
    if max_running_requests < 2 * args.particles:
        raise ValueError(
            "max-running-requests must be at least twice particles so resampling "
            "can allocate copy-on-write destination rows before releasing sources"
        )
    cuda_graph_max_bs = args.cuda_graph_max_bs or args.particles
    if not args.disable_cuda_graph and cuda_graph_max_bs < args.particles:
        raise ValueError(
            "cuda-graph-max-bs must cover particles for a fully graphed explicit "
            "baseline"
        )
    os.environ.setdefault("SGLANG_NATIVE_MOVE_KV_CACHE", "1")
    torch.set_grad_enabled(False)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if _reuse_complete_multi_prompt(args, output):
        return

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
        max_running_requests=max_running_requests,
        return_hidden_states_mode=(None if args.disable_cuda_graph else "last"),
        enable_pluralgen_cuda_graph=not args.disable_cuda_graph,
        cuda_graph_max_bs_decode=(
            None if args.disable_cuda_graph else cuda_graph_max_bs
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
    # Disabled graph mode still installs SGLang's eager runner placeholder.
    runner.init_cuda_graphs()
    tokenizer = get_tokenizer(
        server_args.tokenizer_path,
        tokenizer_mode=server_args.tokenizer_mode,
        trust_remote_code=server_args.trust_remote_code,
    )
    nvml_query = (
        None
        if args.disable_nvml
        else NvmlProcessMemoryQuery(visible_device=visible_device)
    )
    dataset_adapter = (
        load_dataset_adapter(args.dataset, PROJECT_ROOT)
        if args.dataset is not None
        else None
    )
    if args.dataset_indices is not None and dataset_adapter is None:
        raise ValueError("dataset-indices requires --dataset")
    dataset_indices = (
        list(dict.fromkeys(args.dataset_indices))
        if args.dataset_indices is not None
        else [args.dataset_index if dataset_adapter is not None else None]
    )
    if dataset_adapter is not None and any(
        index is None or index < 0 or index >= len(dataset_adapter.examples)
        for index in dataset_indices
    ):
        raise ValueError("dataset index is outside the pinned split")

    output_dir = Path(args.output_dir) if args.output_dir is not None else None
    if args.dataset_indices is not None and output_dir is None:
        raise ValueError("multi-prompt mode requires --output-dir")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    payloads = []
    failures = []
    try:
        for dataset_index in dataset_indices:
            child_output = (
                output_dir / f"index_{dataset_index:04d}.json"
                if output_dir is not None and dataset_index is not None
                else output
            )
            if args.skip_existing and child_output.exists():
                payloads.append(json.loads(child_output.read_text(encoding="utf-8")))
                continue
            try:
                payload = benchmark_prompt(
                    args,
                    runner,
                    tokenizer,
                    nvml_query,
                    dataset_adapter,
                    dataset_index,
                    max_running_requests=max_running_requests,
                    cuda_graph_max_bs=cuda_graph_max_bs,
                )
                child_output.write_text(
                    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
                )
                payloads.append(payload)
            except Exception as error:
                failures.append({"dataset_index": dataset_index, "error": repr(error)})
                if args.dataset_indices is None:
                    raise
            if args.dataset_indices is not None:
                _write_multi_prompt_manifest(
                    output,
                    args,
                    dataset_indices,
                    output_dir,
                    payloads,
                    failures,
                )
            if failures:
                break
    finally:
        if nvml_query is not None:
            nvml_query.close()

    if args.dataset_indices is not None:
        _write_multi_prompt_manifest(
            output,
            args,
            dataset_indices,
            output_dir,
            payloads,
            failures,
        )
        print(
            json.dumps(
                {
                    "output": str(output),
                    "completed": len(payloads),
                    "failures": failures,
                }
            )
        )
        if failures:
            raise RuntimeError(f"persistent batch failed: {failures[0]}")
    else:
        print(json.dumps({"output": str(output), "speedup": payloads[0]["speedup"]}))


def _reuse_complete_multi_prompt(args, output: Path) -> bool:
    """Rebuild a manifest from completed children without loading the model."""
    if (
        not args.skip_existing
        or args.dataset_indices is None
        or args.output_dir is None
    ):
        return False
    dataset_indices = list(dict.fromkeys(args.dataset_indices))
    output_dir = Path(args.output_dir)
    child_paths = [
        output_dir / f"index_{dataset_index:04d}.json"
        for dataset_index in dataset_indices
    ]
    if not all(path.exists() for path in child_paths):
        return False
    try:
        payloads = [
            json.loads(path.read_text(encoding="utf-8")) for path in child_paths
        ]
    except (OSError, json.JSONDecodeError):
        return False
    _write_multi_prompt_manifest(
        output,
        args,
        dataset_indices,
        output_dir,
        payloads,
        [],
    )
    print(
        json.dumps(
            {"output": str(output), "completed": len(payloads), "failures": []}
        )
    )
    return True


def benchmark_prompt(
    args,
    runner,
    tokenizer,
    nvml_query,
    dataset_adapter,
    dataset_index: int | None,
    *,
    max_running_requests: int,
    cuda_graph_max_bs: int,
) -> dict:
    seeds = resolve_seeds(args.seed, args.repeats, args.seeds)
    dataset_example = None
    prompt = args.prompt
    if dataset_adapter is not None:
        if dataset_index is None:
            raise ValueError("dataset benchmark requires an index")
        dataset_example = dataset_adapter.examples[dataset_index]
        prompt = dataset_adapter.format_prompt(dataset_example)
    prompt_ids = tokenizer.encode(prompt)
    if args.prompt_tokens is not None:
        prompt_ids = prompt_ids[: args.prompt_tokens]
    if not prompt_ids:
        raise ValueError("prompt tokenization is empty")
    config = ASMCConfig() if args.algorithm == "asmc" else PowerSMCConfig()
    shape_table = (
        ShapeTable.from_file(args.shape_table) if args.shape_table else ShapeTable()
    )
    requested_horizon = args.horizon or (
        dataset_adapter.max_new_tokens if dataset_adapter is not None else 64
    )
    context_horizon = runner.model_config.context_len - len(prompt_ids)
    capacity_horizon = (
        kv_capacity_horizon(
            len(prompt_ids),
            args.particles,
            runner.max_total_num_tokens,
            page_size=args.page_size,
        )
        if args.cap_horizon_to_capacity
        else requested_horizon
    )
    horizon = effective_horizon(
        requested_horizon,
        len(prompt_ids),
        runner.model_config.context_len,
        particles=args.particles,
        allocated_kv_tokens=runner.max_total_num_tokens,
        cap_to_capacity=args.cap_horizon_to_capacity,
        page_size=args.page_size,
    )
    eos_token_ids = ()
    if (dataset_adapter is not None and not args.fixed_horizon) or args.natural_eos:
        eos = tokenizer.eos_token_id
        if eos is None:
            raise ValueError("natural EOS mode requires tokenizer.eos_token_id")
        eos_token_ids = tuple(eos if isinstance(eos, (list, tuple)) else [eos])
    answer_parser = (
        (
            lambda tokens: dataset_adapter.parse(
                tokenizer.decode(tokens, skip_special_tokens=True)
            )
        )
        if dataset_adapter is not None and not args.fixed_horizon
        else None
    )
    completion_predicate = (
        (
            lambda tokens: (
                dataset_adapter.completion_answer(
                    tokenizer.decode(tokens, skip_special_tokens=True)
                )
                is not None
            )
        )
        if dataset_adapter is not None and not args.fixed_horizon
        else None
    )
    completion_candidate_token_ids = (
        frozenset(
            token_id
            for token, token_id in tokenizer.get_vocab().items()
            if "}" in token
        )
        if dataset_adapter is not None
        else None
    )
    if completion_predicate is not None and not completion_candidate_token_ids:
        # Unknown tokenizer encodings retain correctness and only lose the gate.
        completion_candidate_token_ids = None
    expected_answer = dataset_example.answer if dataset_example is not None else None
    answer_scorer = dataset_adapter.score if dataset_adapter is not None else None

    representations = tuple(dict.fromkeys(args.representations))
    if not args.skip_prompt_warmup:
        for representation in representations:
            _clear_runner(runner)
            run_once(
                runner,
                prompt_ids,
                config,
                args.particles,
                min(horizon, 4),
                representation,
                seed=10_000,
                shape_table=shape_table,
                eos_token_ids=eos_token_ids,
                answer_parser=answer_parser,
                completion_predicate=completion_predicate,
                completion_candidate_token_ids=completion_candidate_token_ids,
                min_new_tokens=(
                    dataset_adapter.min_new_tokens if dataset_adapter else 0
                ),
                expected_answer=expected_answer,
                answer_scorer=answer_scorer,
                ablation=args.ablation,
                max_group_multiplicity=args.max_group_multiplicity,
                per_step_trajectory_digest=args.per_step_trajectory_digest,
            )

    timings = {"explicit": [], "folded": []}
    records = {"explicit": [], "folded": []}
    prompt_digest = hashlib.sha256(
        json.dumps(prompt_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    for repeat, measurement_seed in enumerate(seeds):
        paired_order = (
            ("explicit", "folded") if repeat % 2 == 0 else ("folded", "explicit")
        )
        order = tuple(item for item in paired_order if item in representations)
        for representation in order:
            motivation_resume_key = None
            motivation_record_artifact = None
            motivation_artifact = None
            if args.motivation_observer_dir is not None:
                motivation_artifact = (
                    Path(args.motivation_observer_dir)
                    / f"index_{dataset_index:04d}__seed_{measurement_seed}.json.gz"
                )
                motivation_record_artifact = motivation_artifact.with_suffix(
                    ".record.json"
                )
                motivation_resume_key = {
                    "observer_schema": MOTIVATION_OBSERVER_SCHEMA,
                    "model": portable_path(args.model),
                    "algorithm": args.algorithm,
                    "dataset": dataset_adapter.name,
                    "dataset_index": dataset_index,
                    "example_id": dataset_example.example_id,
                    "particles": args.particles,
                    "seed": measurement_seed,
                    "representation": representation,
                    "requested_horizon": requested_horizon,
                    "effective_horizon": horizon,
                    "prompt_sha256": prompt_digest,
                    "algorithm_config": vars(config),
                }
                resumed = _load_motivation_seed_record(
                    motivation_record_artifact,
                    motivation_artifact,
                    motivation_resume_key,
                )
                if resumed is not None:
                    timings[representation].append(float(resumed["latency_ms"]))
                    records[representation].append(resumed)
                    print(
                        json.dumps(
                            {
                                "dataset_index": dataset_index,
                                "repeat": repeat,
                                "representation": representation,
                                "seed": measurement_seed,
                                "resumed": True,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    continue
            _clear_runner(runner)
            if (
                args.motivation_observer_dir is None
                and not args.skip_stabilization_run
            ):
                run_once(
                    runner,
                    prompt_ids,
                    config,
                    args.particles,
                    horizon,
                    representation,
                    seed=measurement_seed,
                    shape_table=shape_table,
                    eos_token_ids=eos_token_ids,
                    answer_parser=answer_parser,
                    completion_predicate=completion_predicate,
                    completion_candidate_token_ids=completion_candidate_token_ids,
                    min_new_tokens=(
                        dataset_adapter.min_new_tokens if dataset_adapter else 0
                    ),
                    expected_answer=expected_answer,
                    answer_scorer=answer_scorer,
                    ablation=args.ablation,
                    max_group_multiplicity=args.max_group_multiplicity,
                    per_step_trajectory_digest=args.per_step_trajectory_digest,
                )
            _clear_runner(runner)
            torch.cuda.synchronize()
            torch_allocated_baseline = torch.cuda.memory_allocated()
            torch_reserved_baseline = torch.cuda.memory_reserved()
            torch.cuda.reset_peak_memory_stats()
            nvml_monitor = (
                PeakMemoryMonitor(nvml_query, args.nvml_poll_ms)
                if nvml_query is not None
                else None
            )
            if nvml_monitor is not None:
                nvml_monitor.start()
            start = time.perf_counter()
            motivation_observer = None
            if args.motivation_observer_dir is not None:
                motivation_observer = MotivationObserver(
                    prompt_ids,
                    run_metadata={
                        "model": portable_path(args.model),
                        "algorithm": args.algorithm,
                        "dataset": dataset_adapter.name,
                        "dataset_index": dataset_index,
                        "example_id": dataset_example.example_id,
                        "particles": args.particles,
                        "seed": measurement_seed,
                        "representation": representation,
                        "requested_horizon": requested_horizon,
                        "effective_horizon": horizon,
                    },
                    capture_full_mapping=(
                        args.motivation_capture_full_mapping or dataset_index == 0
                    ),
                )
            try:
                record = run_once(
                    runner,
                    prompt_ids,
                    config,
                    args.particles,
                    horizon,
                    representation,
                    seed=measurement_seed,
                    shape_table=shape_table,
                    eos_token_ids=eos_token_ids,
                    answer_parser=answer_parser,
                    completion_predicate=completion_predicate,
                    completion_candidate_token_ids=completion_candidate_token_ids,
                    min_new_tokens=(
                        dataset_adapter.min_new_tokens if dataset_adapter else 0
                    ),
                    expected_answer=expected_answer,
                    answer_scorer=answer_scorer,
                    ablation=args.ablation,
                    max_group_multiplicity=args.max_group_multiplicity,
                    per_step_trajectory_digest=args.per_step_trajectory_digest,
                    motivation_observer=motivation_observer,
                )
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - start) * 1000
            finally:
                nvml_sample = nvml_monitor.stop() if nvml_monitor is not None else None
            torch_peak_allocated = torch.cuda.max_memory_allocated()
            torch_peak_reserved = torch.cuda.max_memory_reserved()
            record.update(
                {
                    "torch_allocated_baseline_bytes": torch_allocated_baseline,
                    "torch_peak_allocated_bytes": torch_peak_allocated,
                    "torch_peak_allocated_delta_bytes": max(
                        0, torch_peak_allocated - torch_allocated_baseline
                    ),
                    "torch_reserved_baseline_bytes": torch_reserved_baseline,
                    "torch_peak_reserved_bytes": torch_peak_reserved,
                    "torch_peak_reserved_delta_bytes": max(
                        0, torch_peak_reserved - torch_reserved_baseline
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
            timings[representation].append(elapsed_ms)
            record["latency_ms"] = elapsed_ms
            record["seed"] = measurement_seed
            if motivation_observer is not None and motivation_artifact is not None:
                motivation_summary = motivation_observer.write_json_gz(
                    motivation_artifact
                )
                record["motivation_observer_artifact"] = portable_path(
                    motivation_artifact
                )
                record["motivation_observer_summary"] = motivation_summary
                record["motivation_resume_key"] = motivation_resume_key
                _write_json_atomic(motivation_record_artifact, record)
            records[representation].append(record)
            print(
                json.dumps(
                    {
                        "dataset_index": dataset_index,
                        "repeat": repeat,
                        "representation": representation,
                        "latency_ms": elapsed_ms,
                        "peak_unique_rows": record["peak_unique_rows"],
                        "peak_kv_pages": record["peak_kv_pages"],
                        "resample_count": record["resample_count"],
                        "nvml_process_peak_bytes": record["nvml_process_peak_bytes"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    explicit_ms = (
        statistics.median(timings["explicit"]) if timings["explicit"] else None
    )
    folded_ms = statistics.median(timings["folded"]) if timings["folded"] else None
    trajectory_matches = _coupled_trajectory_matches(records)
    payload = {
        "created_unix": time.time(),
        "command": portable_command(os.sys.argv),
        "scope": "sglang_paged_kv_cached_multitoken_full_density_ess_resampling_final_reduce",
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "model": portable_path(args.model),
        "reproducibility": collect_reproducibility(args.model),
        "dtype": str(getattr(runner, "dtype", runner.model_config.dtype)),
        "algorithm": args.algorithm,
        "algorithm_config": vars(config),
        "shape_table_source": portable_path(args.shape_table),
        "ablation": args.ablation,
        "max_group_multiplicity": args.max_group_multiplicity,
        "shape_table": shape_table.to_dict(),
        "particles": args.particles,
        "horizon": requested_horizon,
        "effective_horizon": horizon,
        "context_horizon_cap": context_horizon,
        "capacity_horizon_cap": (
            capacity_horizon if args.cap_horizon_to_capacity else None
        ),
        "prompt_tokens": len(prompt_ids),
        "page_size": args.page_size,
        "max_total_tokens": args.max_total_tokens,
        "allocated_kv_tokens": runner.max_total_num_tokens,
        "max_running_requests": max_running_requests,
        "cuda_graph_max_bs": cuda_graph_max_bs,
        "cuda_graph": not args.disable_cuda_graph,
        "nvml_enabled": not args.disable_nvml,
        "nvml_poll_ms": args.nvml_poll_ms if not args.disable_nvml else None,
        "repeats": args.repeats,
        "seed": args.seed,
        "seeds": list(seeds),
        "representations": list(representations),
        "fixed_horizon": args.fixed_horizon,
        "per_step_trajectory_digest": args.per_step_trajectory_digest,
        "motivation_observer_dir": portable_path(args.motivation_observer_dir),
        "explicit_median_ms": explicit_ms,
        "folded_median_ms": folded_ms,
        "speedup": (
            explicit_ms / folded_ms
            if explicit_ms is not None and folded_ms is not None
            else None
        ),
        "coupled_trajectory_matches": trajectory_matches,
        "dataset": dataset_adapter.name if dataset_adapter is not None else None,
        "dataset_index": dataset_index if dataset_adapter is not None else None,
        "example_id": (
            dataset_example.example_id if dataset_example is not None else None
        ),
        "expected_answer": expected_answer,
        "evaluator_revision": (
            dataset_adapter.evaluator_revision if dataset_adapter is not None else None
        ),
        "explicit_accuracy": _optional_mean_correct(records["explicit"]),
        "folded_accuracy": _optional_mean_correct(records["folded"]),
        "explicit_parsed_rate": _optional_mean_parsed(records["explicit"]),
        "folded_parsed_rate": _optional_mean_parsed(records["folded"]),
        "runs": records,
    }
    return payload


def _load_motivation_seed_record(
    record_path: Path,
    raw_path: Path,
    expected_key: dict,
) -> dict | None:
    if not record_path.exists() or not raw_path.exists():
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if record.get("motivation_resume_key") != expected_key:
        return None
    if record.get("motivation_observer_artifact") != portable_path(raw_path):
        return None
    return record


def _write_json_atomic(path: Path | None, payload: dict) -> None:
    if path is None:
        raise ValueError("atomic JSON output path is required")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_multi_prompt_manifest(
    output: Path,
    args,
    dataset_indices: list[int | None],
    output_dir: Path,
    payloads: list[dict],
    failures: list[dict],
) -> None:
    completed_indices = [payload["dataset_index"] for payload in payloads]
    manifest = {
        "created_unix": time.time(),
        "command": portable_command(os.sys.argv),
        "scope": "sglang_persistent_multi_prompt_paired",
        "model": portable_path(args.model),
        "reproducibility": collect_reproducibility(args.model),
        "dataset": args.dataset,
        "algorithm": args.algorithm,
        "ablation": args.ablation,
        "max_group_multiplicity": args.max_group_multiplicity,
        "particles": args.particles,
        "seeds": list(resolve_seeds(args.seed, args.repeats, args.seeds)),
        "requested_indices": dataset_indices,
        "completed_indices": completed_indices,
        "failures": failures,
        "child_artifacts": [
            portable_path(output_dir / f"index_{index:04d}.json")
            for index in completed_indices
        ],
    }
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run_once(
    runner,
    prompt_ids: list[int],
    config,
    particles: int,
    horizon: int,
    representation: str,
    seed: int,
    *,
    shape_table: ShapeTable | None = None,
    eos_token_ids: tuple[int, ...] = (),
    answer_parser=None,
    completion_predicate=None,
    completion_candidate_token_ids: frozenset[int] | None = None,
    min_new_tokens: int = 0,
    expected_answer: str | None = None,
    answer_scorer=None,
    ablation: str = "full",
    max_group_multiplicity: int | None = None,
    per_step_trajectory_digest: bool = False,
    motivation_observer: MotivationObserver | None = None,
) -> dict:
    if motivation_observer is not None and representation != "explicit":
        raise ValueError("motivation observer only supports explicit representation")
    req = Req(
        rid=f"pf-{representation}-{seed}",
        origin_input_text="",
        origin_input_ids=array("q", prompt_ids),
        sampling_params=SamplingParams(
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            max_new_tokens=horizon,
        ),
    )
    req.full_untruncated_fill_ids = array("q", prompt_ids)
    req.logprob_start_len = -1
    req.set_extend_range(len(req.prefix_indices), len(req.origin_input_ids))
    tree_cache = TreeCacheNamespace(
        page_size=runner.server_args.page_size,
        device=runner.device,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
    )
    batch = ScheduleBatch.init_new(
        reqs=[req],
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
    state = FoldedParticleBatch(
        multiplicity=torch.tensor([particles], dtype=torch.int32, device=runner.device),
        log_weight=torch.zeros(1, dtype=torch.float32, device=runner.device),
        base_loglik=torch.zeros(1, dtype=torch.float32, device=runner.device),
        finished=torch.zeros(1, dtype=torch.bool, device=runner.device),
        algorithm_state=torch.zeros((1, 1), dtype=torch.float32, device=runner.device),
        member_offsets=torch.tensor(
            [0, particles], dtype=torch.int64, device=runner.device
        ),
        logical_slot_ids=torch.arange(
            particles, dtype=torch.int64, device=runner.device
        ),
        request_id=torch.tensor([1], dtype=torch.int64, device=runner.device),
        token_step=torch.tensor([0], dtype=torch.int64, device=runner.device),
        resample_epoch=torch.tensor([0], dtype=torch.int64, device=runner.device),
    )
    support = SupportDescriptor(
        vocab_size=runner.model_config.vocab_size,
        eos_token_ids=eos_token_ids,
        min_new_tokens=min_new_tokens,
    )
    shape_table = shape_table or ShapeTable()
    compiler = DensityPlanCompiler(shape_table)
    plan = (
        compiler.compile_asmc(
            config,
            support,
            0,
            1,
            particles,
            logical_particles=particles,
        )
        if isinstance(config, ASMCConfig)
        else compiler.compile_power_smc(
            config,
            support,
            0,
            1,
            particles,
            logical_particles=particles,
        )
    )
    persistent_folding, density_backend_override = _ablation_options(
        ablation, representation
    )
    batch.pluralgen_metadata = PluralGenForwardMetadata(
        batch=state,
        plan=plan,
        rng_context=RNGContext(seed, 1, 0, 0),
        logical_particles=particles,
        max_multiplicity=particles,
        algorithm_config=config,
        representation=representation,
        shape_table=shape_table,
        persistent_folding=persistent_folding,
        max_group_multiplicity=(
            max_group_multiplicity if representation == "folded" else None
        ),
        density_backend_override=density_backend_override,
        collect_density_timing=True,
    )
    batch.pluralgen_kv_manager = kv_manager
    batch.pluralgen_scheduler_state = PluralGenSchedulerState()

    trace = []
    density_timing_events = []
    density_backend_counts = Counter()
    density_physical_rows_by_backend = Counter()
    density_logical_rows_by_backend = Counter()
    lm_head_rows_by_backend = Counter()
    for step in range(horizon):
        step_start = time.perf_counter()
        if step:
            batch.prepare_for_decode()
        execution_stats = density_execution_stats(batch.pluralgen_metadata)
        density_backend_counts.update(execution_stats["backend_counts"])
        density_physical_rows_by_backend.update(
            execution_stats["physical_rows_by_backend"]
        )
        density_logical_rows_by_backend.update(
            execution_stats["logical_rows_by_backend"]
        )
        lm_head_rows_by_backend.update(execution_stats["lm_head_rows_by_backend"])
        if motivation_observer is not None and step > 0:
            token_steps = torch.unique(batch.pluralgen_metadata.batch.token_step)
            logical_step = (
                int(token_steps.item()) if token_steps.numel() == 1 else step
            )
            motivation_observer.record_execution(
                eval_epoch_id=step,
                logical_step=logical_step,
                reqs=batch.reqs,
                batch=batch.pluralgen_metadata.batch,
                lm_head_rows=execution_stats["lm_head_rows"],
            )
        forward_batch = ForwardBatch.init_new(
            batch, runner, return_hidden_states_before_norm=False
        )
        runner_output = runner.forward(forward_batch)
        result = runner_output.logits_output
        if result.pluralgen_output is None:
            raise RuntimeError(
                "SGLang logits processor did not return PluralGen output"
            )
        if result.pluralgen_density_start_event is not None:
            density_timing_events.append(
                (
                    result.pluralgen_density_start_event,
                    result.pluralgen_density_end_event,
                )
            )
        consume_pluralgen_result(
            batch,
            result.pluralgen_output,
            is_complete=completion_predicate,
            min_new_tokens=min_new_tokens,
            completion_candidate_token_ids=completion_candidate_token_ids,
            motivation_observer=motivation_observer,
        )
        scheduler_state = batch.pluralgen_scheduler_state
        active_logical = (
            batch.pluralgen_metadata.logical_particles
            if batch.pluralgen_metadata is not None
            else 0
        )
        active_max_multiplicity = (
            batch.pluralgen_metadata.max_multiplicity
            if batch.pluralgen_metadata is not None
            else 0
        )
        absorbed_logical = sum(g.multiplicity for g in scheduler_state.absorbed)
        trace_item = {
            "step": step,
            "unique_rows": len(batch.reqs),
            "active_logical_particles": active_logical,
            "max_group_multiplicity": active_max_multiplicity,
            "absorbed_logical_particles": absorbed_logical,
            "kv_pages": len(kv_manager.page_refcounts),
            "resample_count": scheduler_state.resample_count,
            "ess": scheduler_state.ess_history[-1],
            "cuda_graph_replay": runner_output.can_run_graph,
            "density_backends": execution_stats["backend_counts"],
            "density_physical_rows": execution_stats["physical_rows"],
            "density_logical_rows": execution_stats["logical_rows"],
            "lm_head_input_rows": execution_stats["lm_head_rows"],
            "step_latency_ms": (time.perf_counter() - step_start) * 1000.0,
        }
        if per_step_trajectory_digest:
            trace_item["trajectory_digest"] = _trajectory_digest(batch, scheduler_state)
        trace.append(trace_item)
        if not batch.reqs:
            break

    scheduler_state = batch.pluralgen_scheduler_state
    if motivation_observer is not None:
        motivation_observer.finish(
            steps=len(trace),
            termination=("all_particles_finished" if not batch.reqs else "horizon"),
        )
    trajectory_digest = _trajectory_digest(batch, scheduler_state)
    final_groups = _collect_final_groups(batch, scheduler_state)
    final_context = RNGContext(
        request_seed=seed,
        request_id=1,
        resample_epoch=scheduler_state.resample_count,
        token_step=len(trace),
    )
    if isinstance(config, ASMCConfig):
        # This fixed-horizon scaling benchmark has no dataset parser. The reducer
        # therefore exercises ASMC's specified highest-weight fallback; dataset
        # experiments provide the task parser for weighted answer aggregation.
        final_output = asmc_weighted_reduce(
            final_groups,
            answer_parser or (lambda _: None),
            target_alpha=config.target_alpha,
        )
        final_reducer = "asmc_weighted_answer"
        final_answer = final_output.answer
    else:
        final_output = power_smc_weighted_reduce(final_groups, final_context)
        final_reducer = "power_smc_weighted_trajectory"
        final_answer = (
            answer_parser(final_output.trajectory)
            if answer_parser is not None
            else None
        )
    correct = (
        answer_scorer(final_answer, expected_answer)
        if answer_scorer is not None and expected_answer is not None
        else None
    )
    if batch.req_pool_indices.numel():
        kv_manager.release(batch.req_pool_indices)
    if kv_manager.page_refcounts:
        raise RuntimeError(f"PluralGen KV leak: {kv_manager.page_refcounts}")
    return {
        "representation": representation,
        "ablation": ablation,
        "steps": len(trace),
        "prefill_latency_ms": trace[0]["step_latency_ms"] if trace else 0.0,
        "decode_latency_ms": sum(item["step_latency_ms"] for item in trace[1:]),
        "peak_unique_rows": max((item["unique_rows"] for item in trace), default=0),
        "peak_group_multiplicity": max(
            (item["max_group_multiplicity"] for item in trace), default=0
        ),
        "peak_kv_pages": max((item["kv_pages"] for item in trace), default=0),
        "physical_transformer_rows": scheduler_state.physical_transformer_rows,
        "physical_lm_head_rows": scheduler_state.physical_lm_head_rows,
        "density_backend_counts": dict(density_backend_counts),
        "density_physical_rows_by_backend": dict(
            density_physical_rows_by_backend
        ),
        "density_logical_rows_by_backend": dict(density_logical_rows_by_backend),
        "lm_head_rows_by_backend": dict(lm_head_rows_by_backend),
        "density_head_ms": _elapsed_event_ms(density_timing_events),
        "resample_count": scheduler_state.resample_count,
        "cuda_graph_replay_steps": sum(item["cuda_graph_replay"] for item in trace),
        "trajectory_digest": trajectory_digest,
        "final_reducer": final_reducer,
        "final_selected_group_mass": final_output.selected_group_mass,
        "final_answer": final_answer,
        "parsed": final_answer is not None,
        "correct": correct,
        "final_token_ids": list(final_output.trajectory),
        "final_trajectory_digest": hashlib.sha256(
            json.dumps(final_output.trajectory, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "trace": trace,
    }


def _ablation_options(
    ablation: str, representation: str
) -> tuple[bool, DensityBackend | None]:
    if representation == "explicit" or ablation in (
        "full",
        "no_pluralgen_cuda_graph",
    ):
        return True, None
    if ablation == "no_persistent_folding":
        return False, None
    if ablation == "no_count_density_head":
        return True, DensityBackend.LOGICAL_GEMM_DENSITY
    if ablation == "no_shape_specialization":
        return True, DensityBackend.GEMM_DENSITY
    raise ValueError(f"unsupported PluralGen ablation: {ablation}")


def _coupled_trajectory_matches(records: dict[str, list[dict]]) -> list[bool]:
    explicit = records["explicit"]
    folded = records["folded"]
    if not explicit or not folded:
        return []
    return [
        left["trajectory_digest"] == right["trajectory_digest"]
        for left, right in zip(explicit, folded, strict=True)
    ]


def _resolve_prefill_input(batch: ScheduleBatch) -> None:
    if batch.input_ids is None and batch.prefill_input_ids_cpu is not None:
        batch.input_ids = batch.prefill_input_ids_cpu.to(
            batch.device, non_blocking=True
        )
        batch.prefill_input_ids_cpu = None


def _clear_runner(runner) -> None:
    runner.req_to_token_pool.clear()
    runner.token_to_kv_pool_allocator.clear()


def _trajectory_digest(batch, scheduler_state: PluralGenSchedulerState) -> str:
    trajectories: dict[int, list[int]] = {}
    if batch.pluralgen_metadata is not None:
        folded = batch.pluralgen_metadata.batch
        for group_index, req in enumerate(batch.reqs):
            start = int(folded.member_offsets[group_index].item())
            end = int(folded.member_offsets[group_index + 1].item())
            tokens = [int(token) for token in req.output_ids]
            for slot in folded.logical_slot_ids[start:end].detach().cpu().tolist():
                trajectories[int(slot)] = tokens
    for group in scheduler_state.absorbed:
        tokens = [int(token) for token in group.request.output_ids]
        for slot in group.logical_slot_ids.tolist():
            trajectories[int(slot)] = tokens
    canonical = [trajectories[index] for index in sorted(trajectories)]
    return hashlib.sha256(
        json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _collect_final_groups(
    batch, scheduler_state: PluralGenSchedulerState
) -> list[FinalParticleGroup]:
    groups = []
    if batch.pluralgen_metadata is not None:
        folded = batch.pluralgen_metadata.batch
        for index, req in enumerate(batch.reqs):
            groups.append(
                FinalParticleGroup(
                    trajectory=tuple(int(token) for token in req.output_ids),
                    multiplicity=int(folded.multiplicity[index].item()),
                    log_weight=float(folded.log_weight[index].item()),
                    base_loglik=float(folded.base_loglik[index].item()),
                )
            )
    for group in scheduler_state.absorbed:
        groups.append(
            FinalParticleGroup(
                trajectory=tuple(int(token) for token in group.request.output_ids),
                multiplicity=group.multiplicity,
                log_weight=group.log_weight,
                base_loglik=group.base_loglik,
            )
        )
    if not groups:
        raise RuntimeError("PluralGen final reducer received an empty population")
    return groups


def _optional_mean_correct(records: list[dict]) -> float | None:
    values = [record["correct"] for record in records if record["correct"] is not None]
    return statistics.mean(values) if values else None


def _optional_mean_parsed(records: list[dict]) -> float | None:
    if not records or all(record["correct"] is None for record in records):
        return None
    return statistics.mean(record["parsed"] for record in records)


def _elapsed_event_ms(events: list[tuple]) -> float:
    if events:
        events[-1][1].synchronize()
    return sum(start.elapsed_time(end) for start, end in events)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=str(PROJECT_ROOT / "models/Qwen2.5-Math-1.5B-Instruct")
    )
    parser.add_argument("--algorithm", choices=("asmc", "power_smc"), default="asmc")
    parser.add_argument("--shape-table")
    parser.add_argument(
        "--ablation",
        choices=(
            "full",
            "no_persistent_folding",
            "no_count_density_head",
            "no_shape_specialization",
            "no_pluralgen_cuda_graph",
        ),
        default="full",
    )
    parser.add_argument("--particles", type=int, default=64)
    parser.add_argument(
        "--max-group-multiplicity",
        type=int,
        help="maximum logical particles represented by one folded physical row",
    )
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--prompt-tokens", type=int)
    parser.add_argument(
        "--prompt",
        default=(
            "Solve the following problem carefully and show your reasoning. "
            "If a sequence starts with 2 and each term is three times the previous "
            "term plus 1, what is the tenth term?"
        ),
    )
    parser.add_argument("--page-size", type=int, default=1)
    parser.add_argument("--mem-fraction-static", type=float, default=1.0)
    parser.add_argument("--max-total-tokens", type=int, default=8192)
    parser.add_argument("--cap-horizon-to-capacity", action="store_true")
    parser.add_argument("--max-running-requests", type=int)
    parser.add_argument("--cuda-graph-max-bs", type=int)
    parser.add_argument("--attention-backend", default="triton")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--dataset", choices=("gsm8k", "math500", "gpqa", "aime_2026"))
    parser.add_argument("--dataset-index", type=int, default=0)
    parser.add_argument("--dataset-indices", type=int, nargs="+")
    parser.add_argument("--output-dir")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--natural-eos", action="store_true")
    parser.add_argument("--fixed-horizon", action="store_true")
    parser.add_argument(
        "--representations",
        choices=("explicit", "folded"),
        nargs="+",
        default=("explicit", "folded"),
    )
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--disable-nvml", action="store_true")
    parser.add_argument("--per-step-trajectory-digest", action="store_true")
    parser.add_argument(
        "--motivation-observer-dir",
        help="write exact structural observer logs for measurement runs",
    )
    parser.add_argument("--motivation-capture-full-mapping", action="store_true")
    parser.add_argument(
        "--skip-stabilization-run",
        action="store_true",
        help="skip the extra untimed full-horizon pass (structural smoke only)",
    )
    parser.add_argument(
        "--skip-prompt-warmup",
        action="store_true",
        help="skip per-prompt four-step warmup in a persistent structural campaign",
    )
    parser.add_argument("--nvml-poll-ms", type=float, default=2.0)
    parser.add_argument(
        "--output",
        default="artifacts/pluralgen/e2e/qwen15b_asmc.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
