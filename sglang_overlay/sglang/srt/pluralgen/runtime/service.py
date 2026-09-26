from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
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
from sglang.srt.pluralgen.runtime.forward import PluralGenForwardMetadata
from sglang.srt.pluralgen.runtime.scheduler import PluralGenSchedulerState
from sglang.srt.pluralgen.runtime.state import FoldedParticleBatch
from sglang.srt.sampling.sampling_params import TOP_K_ALL


@dataclass(frozen=True)
class ParticleModeConfig:
    algorithm: Literal["asmc", "power_smc"]
    particles: int
    seed: int = 0
    representation: Literal["folded", "explicit"] = "folded"
    answer_regex: str | None = None
    algorithm_config: ASMCConfig | PowerSMCConfig | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ParticleModeConfig:
        if not isinstance(payload, dict):
            raise ValueError("particle_mode must be a JSON object")
        allowed = {
            "algorithm",
            "particles",
            "seed",
            "representation",
            "algorithm_config",
            "answer_regex",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"unknown particle_mode fields: {unknown}")
        try:
            algorithm = payload["algorithm"]
            particles = payload["particles"]
        except KeyError as error:
            raise ValueError(
                f"particle_mode requires {error.args[0]!r}"
            ) from error
        if algorithm not in ("asmc", "power_smc"):
            raise ValueError("particle_mode.algorithm must be 'asmc' or 'power_smc'")
        if isinstance(particles, bool) or not isinstance(particles, int) or particles <= 0:
            raise ValueError("particle_mode.particles must be a positive integer")
        seed = payload.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("particle_mode.seed must be a nonnegative integer")
        representation = payload.get("representation", "folded")
        if representation not in ("folded", "explicit"):
            raise ValueError(
                "particle_mode.representation must be 'folded' or 'explicit'"
            )
        answer_regex = payload.get("answer_regex")
        if answer_regex is not None:
            if not isinstance(answer_regex, str) or not answer_regex:
                raise ValueError("particle_mode.answer_regex must be a nonempty string")
            try:
                re.compile(answer_regex)
            except re.error as error:
                raise ValueError(
                    f"invalid particle_mode.answer_regex: {error}"
                ) from error
        if algorithm == "asmc" and answer_regex is None:
            raise ValueError("ASMC particle_mode requires answer_regex")
        algorithm_kwargs = payload.get("algorithm_config")
        if algorithm_kwargs is None:
            algorithm_kwargs = {}
        if not isinstance(algorithm_kwargs, dict):
            raise ValueError("particle_mode.algorithm_config must be a JSON object")
        try:
            config = (
                ASMCConfig(**algorithm_kwargs)
                if algorithm == "asmc"
                else PowerSMCConfig(**algorithm_kwargs)
            )
        except TypeError as error:
            raise ValueError(f"invalid particle_mode.algorithm_config: {error}") from error
        return cls(
            algorithm=algorithm,
            particles=particles,
            seed=seed,
            representation=representation,
            answer_regex=answer_regex,
            algorithm_config=config,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "particles": self.particles,
            "seed": self.seed,
            "representation": self.representation,
            "answer_regex": self.answer_regex,
            "algorithm_config": asdict(self.algorithm_config),
        }


def validate_particle_sampling(sampling_params) -> None:
    required = {
        "temperature": 1.0,
        "top_k": TOP_K_ALL,
        "top_p": 1.0,
        "min_p": 0.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "n": 1,
    }
    mismatches = {
        key: {"required": expected, "actual": getattr(sampling_params, key)}
        for key, expected in required.items()
        if getattr(sampling_params, key) != expected
    }
    if sampling_params.logit_bias:
        mismatches["logit_bias"] = {"required": None, "actual": "set"}
    if any(
        getattr(sampling_params, key)
        for key in ("json_schema", "regex", "ebnf", "structural_tag")
    ):
        mismatches["grammar"] = {"required": None, "actual": "set"}
    if mismatches:
        raise ValueError(
            "particle_mode requires full-support sampling parameters: "
            f"{mismatches}"
        )


def pluralgen_batch_key(req) -> tuple | None:
    config = getattr(req, "pluralgen_config", None)
    if config is None:
        return None
    eos_token_ids = ()
    if not req.sampling_params.ignore_eos:
        eos_token_ids = tuple(sorted(req.eos_token_ids or ()))
    stop_token_ids = tuple(sorted(req.sampling_params.stop_token_ids or ()))
    return (
        config,
        int(req.sampling_params.min_new_tokens),
        tuple(sorted(set(eos_token_ids) | set(stop_token_ids))),
    )


def initialize_pluralgen_batch(
    schedule_batch,
    *,
    shape_table: ShapeTable,
    kv_manager,
    request_ids: list[int],
) -> None:
    reqs = schedule_batch.reqs
    if not reqs or len(reqs) != len(request_ids):
        raise ValueError("PluralGen admission request ids must align with rows")
    keys = {pluralgen_batch_key(req) for req in reqs}
    if None in keys or len(keys) != 1:
        raise ValueError("PluralGen admission requires one compatible request cohort")
    config = reqs[0].pluralgen_config
    device = schedule_batch.req_pool_indices.device
    request_count = len(reqs)
    particles = config.particles
    offsets = torch.arange(
        0,
        (request_count + 1) * particles,
        particles,
        dtype=torch.int64,
        device=device,
    )
    state = FoldedParticleBatch(
        multiplicity=torch.full(
            (request_count,), particles, dtype=torch.int32, device=device
        ),
        log_weight=torch.zeros(request_count, dtype=torch.float32, device=device),
        base_loglik=torch.zeros(request_count, dtype=torch.float32, device=device),
        finished=torch.zeros(request_count, dtype=torch.bool, device=device),
        algorithm_state=torch.zeros(
            (request_count, 1), dtype=torch.float32, device=device
        ),
        member_offsets=offsets,
        logical_slot_ids=torch.arange(
            particles, dtype=torch.int64, device=device
        ).repeat(request_count),
        request_id=torch.tensor(request_ids, dtype=torch.int64, device=device),
        token_step=torch.zeros(request_count, dtype=torch.int64, device=device),
        resample_epoch=torch.zeros(request_count, dtype=torch.int64, device=device),
    )
    _, min_new_tokens, eos_token_ids = next(iter(keys))
    support = SupportDescriptor(
        vocab_size=schedule_batch.model_config.vocab_size,
        eos_token_ids=eos_token_ids,
        min_new_tokens=min_new_tokens,
    )
    compiler = DensityPlanCompiler(shape_table)
    algorithm_config = config.algorithm_config
    plan = (
        compiler.compile_asmc(
            algorithm_config,
            support,
            0,
            request_count,
            particles,
            logical_particles=request_count * particles,
        )
        if isinstance(algorithm_config, ASMCConfig)
        else compiler.compile_power_smc(
            algorithm_config,
            support,
            0,
            request_count,
            particles,
            logical_particles=request_count * particles,
        )
    )
    schedule_batch.pluralgen_metadata = PluralGenForwardMetadata(
        batch=state,
        plan=plan,
        rng_context=RNGContext(config.seed, 0, 0, 0),
        logical_particles=request_count * particles,
        max_multiplicity=particles,
        algorithm_config=algorithm_config,
        representation=config.representation,
        shape_table=shape_table,
    )
    kv_manager.adopt(schedule_batch.req_pool_indices, schedule_batch.seq_lens)
    schedule_batch.pluralgen_kv_manager = kv_manager
    schedule_batch.pluralgen_scheduler_state = PluralGenSchedulerState(
        root_requests={
            request_id: req
            for request_id, req in zip(request_ids, reqs, strict=True)
        },
        particles_by_request={request_id: particles for request_id in request_ids},
        configs_by_request={request_id: config for request_id in request_ids},
    )


def finalize_pluralgen_requests(schedule_batch) -> list[Any]:
    state = schedule_batch.pluralgen_scheduler_state
    if state is None or not state.root_requests:
        return []
    active_ids = set()
    if schedule_batch.pluralgen_metadata is not None:
        active_ids = set(
            schedule_batch.pluralgen_metadata.batch.request_id.detach()
            .cpu()
            .tolist()
        )
    completed = []
    for request_id, root in list(state.root_requests.items()):
        if request_id in active_ids:
            continue
        absorbed = [
            group for group in state.absorbed if group.request_id == request_id
        ]
        particles = state.particles_by_request[request_id]
        if sum(group.multiplicity for group in absorbed) != particles:
            continue
        groups = [
            FinalParticleGroup(
                trajectory=tuple(int(token) for token in group.request.output_ids),
                multiplicity=group.multiplicity,
                log_weight=group.log_weight,
                base_loglik=group.base_loglik,
            )
            for group in absorbed
        ]
        config = state.configs_by_request[request_id]
        if isinstance(config.algorithm_config, ASMCConfig):
            pattern = re.compile(config.answer_regex)

            def parse_answer(tokens, *, request=root, answer_pattern=pattern):
                text = request.tokenizer.decode(tokens, skip_special_tokens=True)
                match = answer_pattern.search(text)
                if match is None:
                    return None
                return match.group(1) if match.lastindex else match.group(0)

            final = asmc_weighted_reduce(
                groups,
                parse_answer,
                target_alpha=config.algorithm_config.target_alpha,
            )
        else:
            final = power_smc_weighted_reduce(
                groups,
                RNGContext(
                    config.seed,
                    request_id,
                    state.resample_count_by_request.get(request_id, 0),
                    max(len(group.trajectory) for group in groups),
                ),
            )
        del root.output_ids[:]
        root.output_ids.extend(final.trajectory)
        root.req_pool_idx = None
        root.update_finish_state(max(1, len(final.trajectory)))
        if not root.finished():
            from sglang.srt.managers.schedule_batch import FINISH_LENGTH

            root.finished_reason = FINISH_LENGTH(length=len(final.trajectory))
            root.finished_len = len(final.trajectory)
        root.time_stats.set_completion_time()
        root.pluralgen_final_output = final
        completed.append(root)
        del state.root_requests[request_id]
        del state.particles_by_request[request_id]
        del state.configs_by_request[request_id]
    completed_ids = {req.pluralgen_request_id for req in completed}
    if completed_ids:
        state.absorbed = [
            group for group in state.absorbed if group.request_id not in completed_ids
        ]
    return completed
