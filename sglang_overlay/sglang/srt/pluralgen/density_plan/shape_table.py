from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sglang.srt.pluralgen.density_plan.ir import DensityBackend


@dataclass(frozen=True)
class ShapeKey:
    unique_rows: int
    multiplicity_bucket: int
    components: int


@dataclass
class ShapeTable:
    entries: dict[ShapeKey, DensityBackend] = field(default_factory=dict)
    memory_priority: bool = False
    logical_gemm_max_particles: int | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ShapeTable:
        if payload.get("schema") != "pluralgen_shape_table_v1":
            raise ValueError("unsupported PluralGen shape-table schema")
        entries = {}
        for record in payload.get("entries", []):
            key = ShapeKey(
                unique_rows=int(record["unique_rows"]),
                multiplicity_bucket=int(record["multiplicity_bucket"]),
                components=int(record["components"]),
            )
            _validate_key(key)
            if key in entries:
                raise ValueError(f"duplicate PluralGen shape-table key: {key}")
            entries[key] = DensityBackend(record["backend"])
        logical_gemm_max_particles = payload.get("logical_gemm_max_particles")
        if logical_gemm_max_particles is not None:
            logical_gemm_max_particles = int(logical_gemm_max_particles)
            if logical_gemm_max_particles <= 0:
                raise ValueError(
                    "logical-GEMM particle limit must be positive"
                )
        return cls(
            entries=entries,
            memory_priority=bool(payload.get("memory_priority", False)),
            logical_gemm_max_particles=logical_gemm_max_particles,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ShapeTable:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if "shape_table" in payload:
            payload = payload["shape_table"]
        return cls.from_dict(payload)

    @classmethod
    def from_measurements(
        cls,
        measurements: list[dict[str, Any]],
        *,
        tie_threshold: float = 0.03,
        logical_gemm_max_particles: int | None = None,
    ) -> ShapeTable:
        if not 0 <= tie_threshold < 1:
            raise ValueError("shape-table tie threshold must be in [0, 1)")
        if logical_gemm_max_particles is not None and logical_gemm_max_particles <= 0:
            raise ValueError("logical-GEMM particle limit must be positive")
        entries = {}
        for record in measurements:
            multiplicity = int(record["multiplicity"])
            key = ShapeKey(
                unique_rows=int(record["unique_rows"]),
                multiplicity_bucket=1 << (multiplicity - 1).bit_length(),
                components=int(record["components"]),
            )
            _validate_key(key)
            if key in entries:
                raise ValueError(f"duplicate PluralGen calibration key: {key}")
            gemm_ms = float(record["gemm_density_ms"])
            specialized_ms = float(record["specialized_ms"])
            if min(gemm_ms, specialized_ms) <= 0:
                raise ValueError("shape-table timings must be positive")
            relative_difference = abs(gemm_ms - specialized_ms) / min(
                gemm_ms, specialized_ms
            )
            specialized_backend = (
                DensityBackend.FUSED_ONE
                if multiplicity == 1
                else DensityBackend.FOLDED_M
            )
            selected_backend = (
                DensityBackend.GEMM_DENSITY
                if relative_difference <= tie_threshold or gemm_ms < specialized_ms
                else specialized_backend
            )
            selected_ms = (
                gemm_ms
                if selected_backend is DensityBackend.GEMM_DENSITY
                else specialized_ms
            )
            logical_ms = record.get("logical_gemm_density_ms")
            particles = int(
                record.get("particles", key.unique_rows * key.multiplicity_bucket)
            )
            if (
                logical_gemm_max_particles is not None
                and particles <= logical_gemm_max_particles
                and logical_ms is not None
            ):
                logical_ms = float(logical_ms)
                if logical_ms <= 0:
                    raise ValueError("shape-table timings must be positive")
                logical_advantage = (selected_ms - logical_ms) / logical_ms
                if logical_advantage > tie_threshold:
                    selected_backend = DensityBackend.LOGICAL_GEMM_DENSITY
            entries[key] = selected_backend
        return cls(
            entries=entries,
            logical_gemm_max_particles=logical_gemm_max_particles,
        )

    def overlaid_with(self, other: ShapeTable) -> ShapeTable:
        """Return a table where explicitly recalibrated entries replace old ones."""
        return ShapeTable(
            entries={**self.entries, **other.entries},
            memory_priority=self.memory_priority or other.memory_priority,
            logical_gemm_max_particles=(
                other.logical_gemm_max_particles
                if other.logical_gemm_max_particles is not None
                else self.logical_gemm_max_particles
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": "pluralgen_shape_table_v1",
            "memory_priority": self.memory_priority,
            "entries": [
                {
                    "unique_rows": key.unique_rows,
                    "multiplicity_bucket": key.multiplicity_bucket,
                    "components": key.components,
                    "backend": backend.value,
                }
                for key, backend in sorted(
                    self.entries.items(),
                    key=lambda item: (
                        item[0].components,
                        item[0].unique_rows,
                        item[0].multiplicity_bucket,
                    ),
                )
            ],
        }
        if self.logical_gemm_max_particles is not None:
            payload["logical_gemm_max_particles"] = (
                self.logical_gemm_max_particles
            )
        return payload

    def merged_with(self, other: ShapeTable) -> ShapeTable:
        limits = {
            limit
            for limit in (
                self.logical_gemm_max_particles,
                other.logical_gemm_max_particles,
            )
            if limit is not None
        }
        if len(limits) > 1:
            raise ValueError("conflicting logical-GEMM particle limits")
        entries = dict(self.entries)
        for key, backend in other.entries.items():
            if key in entries and entries[key] is not backend:
                raise ValueError(f"conflicting PluralGen shape-table key: {key}")
            entries[key] = backend
        return ShapeTable(
            entries=entries,
            memory_priority=self.memory_priority or other.memory_priority,
            logical_gemm_max_particles=next(iter(limits), None),
        )

    def select(
        self,
        unique_rows: int,
        max_multiplicity: int,
        components: int,
        *,
        logical_particles: int | None = None,
    ) -> DensityBackend:
        if unique_rows <= 0 or max_multiplicity <= 0:
            raise ValueError("shape dimensions must be positive")
        if logical_particles is not None and logical_particles <= 0:
            raise ValueError("logical particle count must be positive")
        if (
            self.logical_gemm_max_particles is not None
            and logical_particles is not None
            and logical_particles <= self.logical_gemm_max_particles
            and max_multiplicity > 1
            and components == 2
        ):
            return DensityBackend.LOGICAL_GEMM_DENSITY
        bucket = 1 << (max_multiplicity - 1).bit_length()
        key = ShapeKey(unique_rows, bucket, components)
        if key in self.entries:
            return self.entries[key]
        # Calibrations scan power-of-two U values. Use the next measured U as
        # the conservative bucket for intermediate runtime shapes while still
        # allowing an explicitly measured non-power-of-two shape to win above.
        unique_rows_bucket = 1 << (unique_rows - 1).bit_length()
        bucketed_key = ShapeKey(unique_rows_bucket, bucket, components)
        if bucketed_key in self.entries:
            return self.entries[bucketed_key]
        if max_multiplicity == 1 and unique_rows <= 8:
            return DensityBackend.FUSED_ONE
        if self.memory_priority and max_multiplicity > 1:
            return DensityBackend.FOLDED_M
        if max_multiplicity > 1 and unique_rows <= 8:
            return DensityBackend.FOLDED_M
        return DensityBackend.GEMM_DENSITY


def _validate_key(key: ShapeKey) -> None:
    if key.unique_rows <= 0 or key.multiplicity_bucket <= 0 or key.components <= 0:
        raise ValueError("shape-table dimensions must be positive")
    if key.multiplicity_bucket & (key.multiplicity_bucket - 1):
        raise ValueError("shape-table multiplicity bucket must be a power of two")
