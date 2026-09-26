from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class OffspringCountTable:
    parent_group: torch.Tensor
    token_id: torch.Tensor
    count: torch.Tensor
    log_p: torch.Tensor
    log_q: torch.Tensor
    delta_log_weight: torch.Tensor
    child_member_offsets: torch.Tensor
    child_slot_ids: torch.Tensor

    @classmethod
    def concatenate(
        cls,
        tables: tuple[OffspringCountTable, ...],
        *,
        parent_group_offsets: tuple[int, ...],
    ) -> OffspringCountTable:
        """Join cohort-local tables into one global group-indexed table."""
        if not tables or len(tables) != len(parent_group_offsets):
            raise ValueError("offspring tables and parent offsets must align")
        count = torch.cat([table.count for table in tables])
        offsets = torch.cat(
            (
                torch.zeros(1, dtype=torch.int64, device=count.device),
                count.to(torch.int64).cumsum(0),
            )
        )
        return cls(
            parent_group=torch.cat(
                [
                    table.parent_group + offset
                    for table, offset in zip(
                        tables, parent_group_offsets, strict=True
                    )
                ]
            ),
            token_id=torch.cat([table.token_id for table in tables]),
            count=count,
            log_p=torch.cat([table.log_p for table in tables]),
            log_q=torch.cat([table.log_q for table in tables]),
            delta_log_weight=torch.cat(
                [table.delta_log_weight for table in tables]
            ),
            child_member_offsets=offsets,
            child_slot_ids=torch.cat(
                [table.child_slot_ids for table in tables]
            ),
        )

    def validate(self, logical_particles: int) -> None:
        rows = self.parent_group.numel()
        for tensor in (
            self.token_id,
            self.count,
            self.log_p,
            self.log_q,
            self.delta_log_weight,
        ):
            if tensor.numel() != rows:
                raise ValueError("offspring table columns have inconsistent lengths")
        if self.child_member_offsets.numel() != rows + 1:
            raise ValueError("child_member_offsets has an invalid length")
        if int(self.count.sum().item()) != logical_particles:
            raise ValueError("offspring counts do not preserve population")
        if self.child_slot_ids.numel() != logical_particles:
            raise ValueError("child slot list does not preserve population")
