from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class FoldedParticleBatch:
    multiplicity: torch.Tensor
    log_weight: torch.Tensor
    base_loglik: torch.Tensor
    finished: torch.Tensor
    algorithm_state: torch.Tensor
    member_offsets: torch.Tensor
    logical_slot_ids: torch.Tensor
    request_id: torch.Tensor
    token_step: torch.Tensor
    resample_epoch: torch.Tensor

    @property
    def request_offsets(self) -> torch.Tensor:
        """Return contiguous group boundaries for each request."""
        groups = self.request_id.numel()
        if groups == 0:
            return torch.zeros(1, dtype=torch.int64, device=self.request_id.device)
        boundaries = (
            torch.nonzero(
                self.request_id[1:] != self.request_id[:-1], as_tuple=False
            ).flatten()
            + 1
        )
        offsets = torch.cat(
            (
                torch.zeros(1, dtype=torch.int64, device=self.request_id.device),
                boundaries.to(torch.int64),
                torch.tensor(
                    [groups], dtype=torch.int64, device=self.request_id.device
                ),
            )
        )
        segment_ids = self.request_id[offsets[:-1]]
        if torch.unique(segment_ids).numel() != segment_ids.numel():
            raise ValueError("groups for one request must form one contiguous segment")
        return offsets

    def validate(self) -> None:
        groups = self.multiplicity.numel()
        for tensor in (
            self.log_weight,
            self.base_loglik,
            self.finished,
            self.request_id,
            self.token_step,
        ):
            if tensor.shape[0] != groups:
                raise ValueError("folded group columns have inconsistent lengths")
        if self.algorithm_state.shape[0] != groups:
            raise ValueError("algorithm_state has the wrong group dimension")
        if self.resample_epoch.numel() not in (1, groups):
            raise ValueError("resample_epoch must be scalar or group-aligned")
        if self.member_offsets.numel() != groups + 1:
            raise ValueError("member_offsets must have U+1 entries")
        if (self.multiplicity <= 0).any():
            raise ValueError("every materialized group needs positive multiplicity")
        population = int(self.multiplicity.sum().item())
        if self.logical_slot_ids.numel() != population:
            raise ValueError("logical slot metadata does not preserve population")
        if int(self.member_offsets[-1].item()) != population:
            raise ValueError("member_offsets does not end at population size")

    def group_resample_epochs(self) -> torch.Tensor:
        """Return resampling epochs aligned with physical groups."""
        groups = self.multiplicity.numel()
        if self.resample_epoch.numel() == groups:
            return self.resample_epoch
        if self.resample_epoch.numel() == 1:
            return self.resample_epoch.expand(groups)
        raise ValueError("resample_epoch must be scalar or group-aligned")

    def select_groups(self, indices: torch.Tensor) -> FoldedParticleBatch:
        """Select groups while rebuilding the ragged logical-slot representation."""
        indices = indices.to(device=self.multiplicity.device, dtype=torch.int64)
        counts = self.multiplicity[indices]
        offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.int64, device=counts.device),
                counts.to(torch.int64).cumsum(0),
            ]
        )
        selected_slots = []
        for index in indices.detach().cpu().tolist():
            start = int(self.member_offsets[index].item())
            end = int(self.member_offsets[index + 1].item())
            selected_slots.append(self.logical_slot_ids[start:end])
        slots = (
            torch.cat(selected_slots)
            if selected_slots
            else self.logical_slot_ids.new_empty((0,))
        )
        return FoldedParticleBatch(
            multiplicity=counts,
            log_weight=self.log_weight[indices],
            base_loglik=self.base_loglik[indices],
            finished=self.finished[indices],
            algorithm_state=self.algorithm_state[indices],
            member_offsets=offsets,
            logical_slot_ids=slots,
            request_id=self.request_id[indices],
            token_step=self.token_step[indices],
            resample_epoch=self.group_resample_epochs()[indices],
        )

    @classmethod
    def concatenate(
        cls, batches: tuple[FoldedParticleBatch, ...]
    ) -> FoldedParticleBatch:
        """Join disjoint request partitions while preserving request-local slots."""
        if not batches:
            raise ValueError("at least one folded batch is required")
        for batch in batches:
            batch.validate()
        request_segments = torch.cat(
            [batch.request_id[batch.request_offsets[:-1]] for batch in batches]
        )
        if torch.unique(request_segments).numel() != request_segments.numel():
            raise ValueError("concatenated batches must contain disjoint requests")
        multiplicity = torch.cat([batch.multiplicity for batch in batches])
        result = cls(
            multiplicity=multiplicity,
            log_weight=torch.cat([batch.log_weight for batch in batches]),
            base_loglik=torch.cat([batch.base_loglik for batch in batches]),
            finished=torch.cat([batch.finished for batch in batches]),
            algorithm_state=torch.cat(
                [batch.algorithm_state for batch in batches]
            ),
            member_offsets=torch.cat(
                (
                    torch.zeros(
                        1, dtype=torch.int64, device=multiplicity.device
                    ),
                    multiplicity.to(torch.int64).cumsum(0),
                )
            ),
            logical_slot_ids=torch.cat(
                [batch.logical_slot_ids for batch in batches]
            ),
            request_id=torch.cat([batch.request_id for batch in batches]),
            token_step=torch.cat([batch.token_step for batch in batches]),
            resample_epoch=torch.cat(
                [batch.group_resample_epochs() for batch in batches]
            ),
        )
        result.validate()
        return result
