from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed.parallel_state_wrapper import ParallelState
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.pluralgen.evaluation.adapters import load_dataset_adapter
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils.hf_transformers_utils import get_tokenizer

from benchmark.pluralgen.motivation_experiment_matrix import (
    MODELS,
    PRIMARY_SEED,
    PROJECT_ROOT,
    all_groups,
    write_campaign_metadata,
)
from benchmark.pluralgen.run_sglang_cached_real import (
    _clear_runner,
    _write_multi_prompt_manifest,
    benchmark_prompt,
)


def main() -> None:
    cli = parse_args()
    gpu = _visible_device()
    spec = MODELS[cli.model_key]
    write_campaign_metadata()
    _assert_no_other_gpu_process(gpu)
    torch.set_grad_enabled(False)
    os.environ.setdefault("SGLANG_NATIVE_MOVE_KV_CACHE", "1")
    server_args = ServerArgs(
        model_path=str(spec["path"]),
        tokenizer_path=str(spec["path"]),
        tp_size=1,
        mem_fraction_static=0.9,
        disable_cuda_graph=False,
        disable_radix_cache=True,
        trust_remote_code=True,
        page_size=1,
        attention_backend="triton",
        max_total_tokens=int(spec["max_total_tokens"]),
        max_running_requests=512,
        return_hidden_states_mode="last",
        enable_pluralgen_cuda_graph=True,
        cuda_graph_max_bs_decode=256,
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
    groups = [group for group in all_groups() if group.model == cli.model_key]
    if cli.max_groups is not None:
        groups = groups[: cli.max_groups]
    for group in groups:
        run_group(group, runner, tokenizer, gpu)
    print(json.dumps({"model": cli.model_key, "groups": len(groups), "status": "finished"}))


def run_group(group, runner, tokenizer, gpu: str) -> None:
    output = Path(group.output)
    output_dir = Path(group.output_dir)
    raw_dir = Path(group.raw_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    adapter = load_dataset_adapter(group.dataset, PROJECT_ROOT)
    payloads = []
    failures = []
    args = _group_args(group)
    for dataset_index in range(len(adapter.examples)):
        if dataset_index >= _dataset_size(group.dataset):
            break
        child = output_dir / f"index_{dataset_index:04d}.json"
        if _child_complete(child, raw_dir, dataset_index, group.seeds):
            payloads.append(json.loads(child.read_text(encoding="utf-8")))
            continue
        try:
            _clear_runner(runner)
            payload = benchmark_prompt(
                args,
                runner,
                tokenizer,
                None,
                adapter,
                dataset_index,
                max_running_requests=512,
                cuda_graph_max_bs=256,
            )
            temporary = child.with_suffix(child.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(child)
            payloads.append(payload)
        except Exception as error:  # noqa: BLE001 - checkpoint and continue the matrix
            failures.append({"dataset_index": dataset_index, "error": repr(error)})
            _clear_runner(runner)
        _write_multi_prompt_manifest(
            output,
            args,
            list(range(_dataset_size(group.dataset))),
            output_dir,
            payloads,
            failures,
        )
        print(
            json.dumps(
                {
                    "group_id": group.group_id,
                    "gpu": gpu,
                    "completed": len(payloads),
                    "expected": _dataset_size(group.dataset),
                    "failures": len(failures),
                }
            ),
            flush=True,
        )
    _write_multi_prompt_manifest(
        output,
        args,
        list(range(_dataset_size(group.dataset))),
        output_dir,
        payloads,
        failures,
    )


def _group_args(group):
    _, cap = _token_budget_from_command(group.command)
    return SimpleNamespace(
        model=MODELS[group.model]["path"],
        algorithm=group.algorithm,
        dataset=group.dataset,
        particles=group.particles,
        repeats=len(group.seeds),
        seed=PRIMARY_SEED,
        seeds=list(group.seeds),
        prompt="",
        prompt_tokens=None,
        horizon=None,
        cap_horizon_to_capacity=cap,
        natural_eos=False,
        fixed_horizon=False,
        representations=("explicit",),
        shape_table=MODELS[group.model]["shape_table"],
        ablation="full",
        max_group_multiplicity=None,
        per_step_trajectory_digest=True,
        motivation_observer_dir=group.raw_dir,
        motivation_capture_full_mapping=False,
        skip_stabilization_run=True,
        skip_prompt_warmup=True,
        disable_cuda_graph=False,
        disable_nvml=True,
        nvml_poll_ms=2.0,
        mem_fraction_static=0.9,
        max_total_tokens=int(MODELS[group.model]["max_total_tokens"]),
        page_size=1,
        attention_backend="triton",
        cuda_graph_max_bs=256,
        max_running_requests=512,
    )


def _token_budget_from_command(command: tuple[str, ...]) -> tuple[int, bool]:
    index = command.index("--max-total-tokens")
    return int(command[index + 1]), "--cap-horizon-to-capacity" in command


def _dataset_size(dataset: str) -> int:
    return 30 if dataset == "aime_2026" else 100


def _child_complete(path: Path, raw_dir: Path, index: int, seeds: tuple[int, ...]) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    records = payload.get("runs", {}).get("explicit", [])
    if {int(record.get("seed", -1)) for record in records} != set(seeds):
        return False
    return all(
        (raw_dir / f"index_{index:04d}__seed_{seed}.json.gz").exists()
        for seed in seeds
    )


def _visible_device() -> str:
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not value or "," in value:
        raise RuntimeError("model campaign requires exactly one visible GPU")
    return value


def _assert_no_other_gpu_process(gpu: str) -> None:
    import subprocess

    result = subprocess.run(
        ["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode or result.stdout.strip():
        raise RuntimeError(f"GPU {gpu} is occupied: {result.stdout.strip()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", choices=tuple(MODELS), required=True)
    parser.add_argument("--max-groups", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
