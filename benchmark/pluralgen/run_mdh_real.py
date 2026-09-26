from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from functools import partial
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from sglang.srt.pluralgen.algorithms.config import ASMCConfig, PowerSMCConfig
from sglang.srt.pluralgen.density_head.folded_mass import FoldedMassHead
from sglang.srt.pluralgen.density_head.gemm_density import GemmDensityHead
from sglang.srt.pluralgen.density_head.logical_gemm_density import (
    LogicalGemmDensityHead,
)
from sglang.srt.pluralgen.density_head.rng import (
    RNGContext,
    mixture_categorical_tensor,
)
from sglang.srt.pluralgen.density_plan.compiler import DensityPlanCompiler
from sglang.srt.pluralgen.density_plan.shape_table import ShapeTable
from sglang.srt.pluralgen.density_plan.support import SupportDescriptor
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark.pluralgen.anonymity import portable_command, portable_path
from benchmark.pluralgen.reproducibility import collect_reproducibility

PROMPTS = (
    "Solve 17 times 23. Show the reasoning and put the answer in a box.",
    "Find the derivative of x cubed plus 2x at x equals 4.",
    "A train travels 120 km in 90 minutes. Find its speed in km/h.",
    "If a triangle has sides 5, 12, and 13, compute its area.",
    "Evaluate the sum of the first 25 positive integers.",
    "Solve the equation 3x plus 7 equals 40.",
    "How many subsets does a set with 9 elements have?",
    "Compute the remainder when 2 to the power 20 is divided by 17.",
)


def main() -> None:
    args = parse_args()
    visible_device = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_device is None or "," in visible_device or not visible_device.strip():
        raise RuntimeError("run_mdh_real.py requires exactly one visible GPU")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shapes = requested_shapes(args)
    resumed_results = _load_resumable_results(output_path, args, shapes)
    if len(resumed_results) == len(shapes):
        print(
            json.dumps({"output": str(output_path), "completed_shapes": len(shapes)}),
            flush=True,
        )
        return
    flash_sampling_src = (
        Path(__file__).resolve().parents[2] / "third_party/FlashSampling/src"
    )
    sys.path.insert(0, str(flash_sampling_src))
    from fused_mm_sampling.core import fused_mm_sample_triton

    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    hidden_bank = collect_real_hidden_states(model, tokenizer)
    weight = model.get_output_embeddings().weight
    vocab_size, hidden_size = weight.shape
    plan_compiler = DensityPlanCompiler()
    rng_context = RNGContext(42, 1, 2, 64)
    gemm_density_head = GemmDensityHead().cuda()
    folded_mass_head = FoldedMassHead().cuda()
    logical_gemm_density_head = LogicalGemmDensityHead().cuda()
    entropy_cache = {}

    results = list(resumed_results)
    completed_shapes = {_result_shape(result) for result in results}
    for particles, unique_rows, multiplicity_value in shapes:
        shape = (particles, unique_rows, multiplicity_value)
        if shape in completed_shapes:
            continue
        hidden = tile_rows(hidden_bank, unique_rows)
        multiplicity = torch.full(
            (unique_rows,), multiplicity_value, dtype=torch.int32, device="cuda"
        )
        slot_ids = torch.arange(particles, dtype=torch.long, device="cuda")
        base_loglik = torch.linspace(
            -20.0, -80.0, unique_rows, dtype=torch.float32, device="cuda"
        )
        plan = compile_plan(
            args.algorithm,
            plan_compiler,
            vocab_size,
            unique_rows,
            multiplicity_value,
        )
        explicit_baseline = not args.skip_logical_expansion_baseline and (
            args.max_explicit_logical_particles is None
            or particles <= args.max_explicit_logical_particles
        )
        explicit_call = None
        if explicit_baseline:
            explicit_hidden = torch.repeat_interleave(hidden, multiplicity, dim=0)
            explicit_call = partial(
                explicit_density_step,
                explicit_hidden,
                weight,
                slot_ids,
                plan,
                rng_context,
            )
        density_arguments = {
            "logical_particles": particles,
            "max_multiplicity": multiplicity_value,
        }
        gemm_density_call = partial(
            gemm_density_head,
            hidden,
            weight,
            multiplicity,
            slot_ids,
            base_loglik,
            plan,
            rng_context,
            **density_arguments,
        )
        folded_mass_call = partial(
            folded_mass_head,
            hidden,
            weight,
            multiplicity,
            slot_ids,
            base_loglik,
            plan,
            rng_context,
            **density_arguments,
        )
        logical_gemm_density_call = (
            partial(
                logical_gemm_density_head,
                hidden,
                weight,
                multiplicity,
                slot_ids,
                base_loglik,
                plan,
                rng_context,
                **density_arguments,
            )
            if args.logical_gemm_max_particles is not None
            and particles <= args.logical_gemm_max_particles
            else None
        )
        lm_head_call = partial(project_lm_head, hidden, weight)
        flash_sampling_call = None
        if args.algorithm == "power_smc" and multiplicity_value == 1:
            flash_sampling_call = partial(
                fused_mm_sample_triton,
                weights=weight,
                hidden_states=hidden,
                num_samples=1,
                temperature=torch.tensor(
                    1.0 / plan.components[0].beta,
                    dtype=torch.float32,
                    device="cuda",
                ),
                seed=42,
            )

        lm_head_ms, lm_head_peak = benchmark_call(
            lm_head_call, args.warmups, args.repeats
        )
        if not explicit_baseline:
            explicit_ms = None
            explicit_peak = None
        else:
            explicit_ms, explicit_peak = benchmark_call(
                explicit_call, args.warmups, args.repeats
            )
        gemm_density_ms, gemm_density_peak = benchmark_call(
            gemm_density_call, args.warmups, args.repeats
        )
        folded_mass_ms, folded_mass_peak = benchmark_call(
            folded_mass_call, args.warmups, args.repeats
        )
        logical_gemm_density_ms, logical_gemm_density_peak = (
            benchmark_call(logical_gemm_density_call, args.warmups, args.repeats)
            if logical_gemm_density_call is not None
            else (None, None)
        )
        flash_sampling_ms, flash_sampling_peak = (
            benchmark_call(flash_sampling_call, args.warmups, args.repeats)
            if flash_sampling_call is not None
            else (None, None)
        )
        gemm_output = gemm_density_call()
        folded_output = folded_mass_call()
        logical_output = (
            logical_gemm_density_call()
            if logical_gemm_density_call is not None
            else None
        )
        torch.cuda.synchronize()
        entropy_key = (unique_rows, tuple(plan.normalizer_betas))
        if entropy_key not in entropy_cache:
            entropy_cache[entropy_key] = proposal_entropy(hidden, weight, plan)
        entropy = entropy_cache[entropy_key]
        numerical = compare_offspring(gemm_output, folded_output, particles)
        logical_numerical = (
            compare_offspring(gemm_output, logical_output, particles)
            if logical_output is not None
            else {
                "coupled_token_match_rate": None,
                "log_p_max_abs_error_on_matched_slots": None,
                "log_q_max_abs_error_on_matched_slots": None,
            }
        )
        hit_blocks = int(torch.unique(folded_output.token_id // 128).numel())
        vocab_blocks = math.ceil(vocab_size / 128)
        result = {
            "particles": particles,
            "unique_rows": unique_rows,
            "multiplicity": multiplicity_value,
            "components": len(plan.components),
            "explicit_baseline_status": (
                "measured"
                if explicit_baseline
                else (
                    "disabled"
                    if args.skip_logical_expansion_baseline
                    else "skipped_particle_limit"
                )
            ),
            "u_over_n": unique_rows / particles,
            "offspring_rows": int(folded_output.count.numel()),
            "k_over_n": int(folded_output.count.numel()) / particles,
            "proposal_entropy_mean": float(entropy.mean().item()),
            "proposal_entropy_p50": float(entropy.median().item()),
            "proposal_entropy_p95": float(torch.quantile(entropy, 0.95).item()),
            "hit_vocab_blocks": hit_blocks,
            "vocab_blocks": vocab_blocks,
            "hit_block_coverage": hit_blocks / vocab_blocks,
            "explicit_ms": explicit_ms,
            "lm_head_ms": lm_head_ms,
            "gemm_density_ms": gemm_density_ms,
            "folded_mass_ms": folded_mass_ms,
            "logical_gemm_density_ms": logical_gemm_density_ms,
            "flash_sampling_ms": flash_sampling_ms,
            "specialized_ms": folded_mass_ms,
            "specialized_backend": "folded_mass",
            "explicit_logical_draws_per_second": _logical_draw_rate(
                particles, explicit_ms
            ),
            "gemm_density_logical_draws_per_second": _logical_draw_rate(
                particles, gemm_density_ms
            ),
            "folded_mass_logical_draws_per_second": _logical_draw_rate(
                particles, folded_mass_ms
            ),
            "logical_gemm_density_logical_draws_per_second": _logical_draw_rate(
                particles, logical_gemm_density_ms
            ),
            "flash_sampling_logical_draws_per_second": _logical_draw_rate(
                particles, flash_sampling_ms
            ),
            "gemm_density_speedup": (
                explicit_ms / gemm_density_ms if explicit_ms is not None else None
            ),
            "folded_mass_speedup": (
                explicit_ms / folded_mass_ms if explicit_ms is not None else None
            ),
            "logical_gemm_density_speedup": (
                explicit_ms / logical_gemm_density_ms
                if explicit_ms is not None and logical_gemm_density_ms is not None
                else None
            ),
            "flash_sampling_speedup": (
                explicit_ms / flash_sampling_ms
                if explicit_ms is not None and flash_sampling_ms is not None
                else None
            ),
            "explicit_peak_temp_mib": explicit_peak,
            "lm_head_peak_temp_mib": lm_head_peak,
            "gemm_density_peak_temp_mib": gemm_density_peak,
            "folded_mass_peak_temp_mib": folded_mass_peak,
            "logical_gemm_density_peak_temp_mib": logical_gemm_density_peak,
            "flash_sampling_peak_temp_mib": flash_sampling_peak,
            "gemm_density_memory_reduction": (
                explicit_peak / max(gemm_density_peak, 1e-9)
                if explicit_peak is not None
                else None
            ),
            "folded_mass_memory_reduction": (
                explicit_peak / max(folded_mass_peak, 1e-9)
                if explicit_peak is not None
                else None
            ),
            "logical_gemm_density_memory_reduction": (
                explicit_peak / max(logical_gemm_density_peak, 1e-9)
                if explicit_peak is not None and logical_gemm_density_peak is not None
                else None
            ),
            "logical_coupled_token_match_rate": logical_numerical[
                "coupled_token_match_rate"
            ],
            "logical_log_p_max_abs_error_on_matched_slots": logical_numerical[
                "log_p_max_abs_error_on_matched_slots"
            ],
            "logical_log_q_max_abs_error_on_matched_slots": logical_numerical[
                "log_q_max_abs_error_on_matched_slots"
            ],
            **numerical,
        }
        results.append(result)
        completed_shapes.add(shape)
        _checkpoint(
            output_path,
            _build_payload(
                args,
                results,
                shapes=shapes,
                vocab_size=vocab_size,
                hidden_size=hidden_size,
            ),
        )
        print(json.dumps(result, sort_keys=True), flush=True)

    _checkpoint(
        output_path,
        _build_payload(
            args,
            results,
            shapes=shapes,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
        ),
    )


def _build_payload(
    args, results: list[dict], *, shapes, vocab_size: int, hidden_size: int
) -> dict:
    shape_table = ShapeTable.from_measurements(
        results,
        tie_threshold=args.shape_tie_threshold,
        logical_gemm_max_particles=args.logical_gemm_max_particles,
    )
    return {
        "schema": "pluralgen_mdh_v2",
        "created_unix": time.time(),
        "command": portable_command(os.sys.argv),
        "working_directory": ".",
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "model": portable_path(args.model),
        "dtype": "bfloat16",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "algorithm": args.algorithm,
        "shape_tie_threshold": args.shape_tie_threshold,
        "logical_gemm_max_particles": args.logical_gemm_max_particles,
        "logical_expansion_baseline": not args.skip_logical_expansion_baseline,
        "max_explicit_logical_particles": args.max_explicit_logical_particles,
        "requested_shapes": [list(shape) for shape in shapes],
        "completed_shapes": len(results),
        "flash_sampling_source": "third_party/FlashSampling",
        "flash_sampling_semantic_scope": "components=1,multiplicity=1",
        "dram_bytes_measurement": {
            "status": "unavailable",
            "reason": (
                "NVIDIA performance counters require external permission; "
                "tensor-size estimates are intentionally not reported as DRAM bytes"
            ),
        },
        "reproducibility": collect_reproducibility(args.model),
        "shape_table": shape_table.to_dict(),
        "results": results,
    }


def _result_shape(result: dict) -> tuple[int, int, int]:
    return (
        int(result["particles"]),
        int(result["unique_rows"]),
        int(result["multiplicity"]),
    )


def _load_resumable_results(output: Path, args, shapes) -> list[dict]:
    if not output.exists() or args.no_resume:
        return []
    payload = json.loads(output.read_text(encoding="utf-8"))
    expected = {
        "model": portable_path(args.model),
        "algorithm": args.algorithm,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "shape_tie_threshold": args.shape_tie_threshold,
        "logical_expansion_baseline": not args.skip_logical_expansion_baseline,
        "requested_shapes": [list(shape) for shape in shapes],
    }
    mismatches = {
        key: {"expected": value, "actual": payload.get(key)}
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise ValueError(f"existing MDH artifact configuration mismatch: {mismatches}")
    results = payload.get("results")
    if not isinstance(results, list):
        raise TypeError("existing MDH artifact has no results list")
    previous_limit = payload.get("max_explicit_logical_particles")
    current_limit = args.max_explicit_logical_particles
    if previous_limit != current_limit:
        can_tighten_limit = current_limit is not None and (
            previous_limit is None or current_limit < previous_limit
        )
        statuses_match = can_tighten_limit and all(
            result.get("explicit_baseline_status")
            == (
                "measured"
                if int(result["particles"]) <= current_limit
                else "skipped_particle_limit"
            )
            for result in results
        )
        if not statuses_match:
            raise ValueError(
                "existing MDH artifact configuration mismatch: "
                f"max_explicit_logical_particles expected {current_limit}, "
                f"actual {previous_limit}"
            )
    requested = set(shapes)
    seen = set()
    logical_limit = getattr(args, "logical_gemm_max_particles", None)
    previous_logical_limit = payload.get("logical_gemm_max_particles")
    if previous_logical_limit not in (None, logical_limit):
        raise ValueError(
            "existing MDH artifact configuration mismatch: "
            f"logical_gemm_max_particles expected {logical_limit}, "
            f"actual {previous_logical_limit}"
        )
    resumable = []
    for result in results:
        shape = _result_shape(result)
        if shape not in requested or shape in seen:
            raise ValueError(f"invalid resumed MDH shape: {shape}")
        seen.add(shape)
        needs_logical_measurement = (
            logical_limit is not None
            and shape[0] <= logical_limit
            and result.get("logical_gemm_density_ms") is None
        )
        if not needs_logical_measurement:
            resumable.append(result)
    return resumable


def _checkpoint(output: Path, payload: dict) -> None:
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def explicit_density_step(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    slot_ids: torch.Tensor,
    plan,
    rng_context: RNGContext,
):
    logits = (hidden @ weight.T).float()
    log_z1 = torch.logsumexp(logits, dim=-1)
    normalizers = [
        torch.logsumexp(logits * component.beta, dim=-1)
        for component in plan.components
    ]
    first_weight = math.exp(plan.components[0].log_mixture_weight)
    component_ids, uniforms = mixture_categorical_tensor(
        rng_context, slot_ids, first_weight, len(plan.components)
    )
    component_ids = component_ids.long()
    betas = torch.tensor(
        [component.beta for component in plan.components],
        dtype=torch.float32,
        device=logits.device,
    )
    sampling_logits = logits * betas[component_ids, None]
    cdf = torch.softmax(sampling_logits, dim=-1).cumsum(-1)
    cdf[:, -1] = 1.0
    tokens = torch.searchsorted(cdf.contiguous(), uniforms[:, None]).squeeze(1)
    rows = torch.arange(logits.shape[0], device=logits.device)
    selected = logits[rows, tokens]
    log_p = selected - log_z1
    component_log_q = torch.stack(
        [
            selected * component.beta
            - normalizers[index]
            + component.log_mixture_weight
            for index, component in enumerate(plan.components)
        ]
    )
    log_q = torch.logsumexp(component_log_q, dim=0)
    delta = plan.target_alpha * log_p - log_q
    return tokens, log_p, log_q, delta


def proposal_entropy(hidden: torch.Tensor, weight: torch.Tensor, plan) -> torch.Tensor:
    logits = (hidden @ weight.T).float()
    component_log_probs = []
    for component in plan.components:
        component_log_probs.append(
            logits * component.beta
            - torch.logsumexp(logits * component.beta, dim=-1, keepdim=True)
            + component.log_mixture_weight
        )
    log_q = torch.logsumexp(torch.stack(component_log_probs), dim=0)
    return -(log_q.exp() * log_q).sum(dim=-1)


def compare_offspring(gemm_output, folded_output, particles: int) -> dict:
    def expand(table, values):
        result = torch.empty(particles, dtype=values.dtype, device=values.device)
        result[table.child_slot_ids] = torch.repeat_interleave(
            values, table.count.long()
        )
        return result

    gemm_tokens = expand(gemm_output, gemm_output.token_id)
    folded_tokens = expand(folded_output, folded_output.token_id)
    matched = gemm_tokens == folded_tokens
    matched_count = int(matched.sum().item())
    metrics = {
        "coupled_token_match_rate": matched_count / particles,
        "log_p_max_abs_error_on_matched_slots": None,
        "log_q_max_abs_error_on_matched_slots": None,
    }
    if matched_count:
        gemm_log_p = expand(gemm_output, gemm_output.log_p)
        folded_log_p = expand(folded_output, folded_output.log_p)
        gemm_log_q = expand(gemm_output, gemm_output.log_q)
        folded_log_q = expand(folded_output, folded_output.log_q)
        metrics["log_p_max_abs_error_on_matched_slots"] = float(
            (gemm_log_p[matched] - folded_log_p[matched]).abs().max().item()
        )
        metrics["log_q_max_abs_error_on_matched_slots"] = float(
            (gemm_log_q[matched] - folded_log_q[matched]).abs().max().item()
        )
    return metrics


def compile_plan(
    algorithm: str,
    compiler: DensityPlanCompiler,
    vocab_size: int,
    unique_rows: int,
    max_multiplicity: int,
):
    support = SupportDescriptor(vocab_size=vocab_size)
    if algorithm == "asmc":
        return compiler.compile_asmc(
            ASMCConfig(),
            support,
            token_step=64,
            unique_rows=unique_rows,
            max_multiplicity=max_multiplicity,
        )
    return compiler.compile_power_smc(
        PowerSMCConfig(),
        support,
        token_step=64,
        unique_rows=unique_rows,
        max_multiplicity=max_multiplicity,
    )


def collect_real_hidden_states(model, tokenizer) -> torch.Tensor:
    encoded = tokenizer(
        list(PROMPTS), padding=True, return_tensors="pt", add_special_tokens=True
    ).to("cuda")
    with torch.inference_mode():
        output = model.model(**encoded, use_cache=False, return_dict=True)
    lengths = encoded.attention_mask.sum(dim=1) - 1
    rows = torch.arange(len(PROMPTS), device="cuda")
    return output.last_hidden_state[rows, lengths].contiguous()


def tile_rows(rows: torch.Tensor, count: int) -> torch.Tensor:
    repeats = math.ceil(count / rows.shape[0])
    return rows.repeat(repeats, 1)[:count].contiguous()


def project_lm_head(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (hidden @ weight.T).float()


def _logical_draw_rate(particles: int, milliseconds: float | None) -> float | None:
    if milliseconds is None:
        return None
    return particles * 1000.0 / milliseconds


def benchmark_call(call, warmups: int, repeats: int) -> tuple[float, float]:
    for _ in range(warmups):
        call()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    timings = []
    for _ in range(repeats):
        start.record()
        call()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end))
    peak_mib = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    return float(torch.tensor(timings).median()), peak_mib


def requested_unique_rows(particles: int, ratios: list[int]) -> list[int]:
    return sorted({max(1, particles // ratio) for ratio in ratios}, reverse=True)


def requested_shapes(args) -> list[tuple[int, int, int]]:
    if args.max_logical_particles is not None and args.max_logical_particles <= 0:
        raise ValueError("max-logical-particles must be positive")
    if (args.unique_rows is None) != (args.multiplicities is None):
        raise ValueError("unique-rows and multiplicities must be provided together")
    if args.unique_rows is not None:
        if min(*args.unique_rows, *args.multiplicities) <= 0:
            raise ValueError("MDH shape dimensions must be positive")
        return [
            (unique_rows * multiplicity, unique_rows, multiplicity)
            for unique_rows in args.unique_rows
            for multiplicity in args.multiplicities
            if args.max_logical_particles is None
            or unique_rows * multiplicity <= args.max_logical_particles
        ]
    return [
        (particles, unique_rows, particles // unique_rows)
        for particles in args.particles
        for unique_rows in requested_unique_rows(particles, args.ratios)
        if particles % unique_rows == 0
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models/Qwen2.5-Math-1.5B-Instruct"),
    )
    parser.add_argument("--particles", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--ratios", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--unique-rows", type=int, nargs="+")
    parser.add_argument("--multiplicities", type=int, nargs="+")
    parser.add_argument("--max-logical-particles", type=int)
    parser.add_argument("--warmups", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--skip-logical-expansion-baseline", action="store_true")
    parser.add_argument("--max-explicit-logical-particles", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--algorithm", choices=("asmc", "power_smc"), default="asmc")
    parser.add_argument("--shape-tie-threshold", type=float, default=0.03)
    parser.add_argument(
        "--logical-gemm-max-particles",
        type=int,
        help=(
            "measure logical GEMM only through this particle count and allow it "
            "to win calibrated shape-table entries"
        ),
    )
    parser.add_argument(
        "--output", default="artifacts/pluralgen/mdh/qwen15b_asmc.json"
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
