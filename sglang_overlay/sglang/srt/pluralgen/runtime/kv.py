from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class ForkedKVRows:
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor


class ParticleKVRowManager:
    """Own active PluralGen request rows and their shared KV pages."""

    def __init__(self, req_to_token_pool, token_to_kv_pool_allocator):
        self.req_pool = req_to_token_pool
        self.allocator = token_to_kv_pool_allocator
        self.page_size = int(token_to_kv_pool_allocator.page_size)
        self.kv_pool = token_to_kv_pool_allocator.get_kvcache()
        self._page_refs: dict[int, int] = {}
        self._rows: dict[int, int] = {}

    @property
    def page_refcounts(self) -> dict[int, int]:
        return dict(self._page_refs)

    def adopt(self, req_pool_indices: torch.Tensor, seq_lens: torch.Tensor) -> None:
        rows, lens = self._host_lists(req_pool_indices, seq_lens)
        if len(rows) != len(set(rows)):
            raise ValueError("each physical row may be adopted only once")
        for row, seq_len in zip(rows, lens, strict=True):
            if row in self._rows:
                raise ValueError(f"request row {row} is already owned")
            self._rows[row] = seq_len
            self._retain_pages(self._row_pages(row, seq_len))

    def fork(
        self,
        parent_req_pool_indices: torch.Tensor,
        parent_seq_lens: torch.Tensor,
        child_parent: torch.Tensor,
    ) -> ForkedKVRows:
        """Replace parent rows by child rows while sharing their complete prefix."""
        parent_rows, parent_lens = self._host_lists(
            parent_req_pool_indices, parent_seq_lens
        )
        child_parent_host = [int(x) for x in child_parent.detach().cpu().tolist()]
        if any(index < 0 or index >= len(parent_rows) for index in child_parent_host):
            raise ValueError("child parent index is outside the active group table")
        if any(
            self._rows.get(row) != seq_len
            for row, seq_len in zip(parent_rows, parent_lens, strict=True)
        ):
            raise ValueError("fork input does not match owned KV rows")

        first_child: dict[int, int] = {}
        extra_count = 0
        for child_index, parent_index in enumerate(child_parent_host):
            if parent_index in first_child:
                extra_count += 1
            else:
                first_child[parent_index] = child_index

        allocated = self.req_pool.alloc_indices(extra_count)
        if allocated is None:
            raise RuntimeError(
                f"PluralGen request-row OOM: need {extra_count}, "
                f"available {self.req_pool.available_size()}"
            )

        child_rows = [0] * len(child_parent_host)
        child_lens = [0] * len(child_parent_host)
        allocated_cursor = 0
        seen: set[int] = set()
        try:
            for child_index, parent_index in enumerate(child_parent_host):
                parent_row = parent_rows[parent_index]
                seq_len = parent_lens[parent_index]
                if parent_index not in seen:
                    child_row = parent_row
                    seen.add(parent_index)
                else:
                    child_row = allocated[allocated_cursor]
                    allocated_cursor += 1
                    if seq_len:
                        self.req_pool.req_to_token[child_row, :seq_len].copy_(
                            self.req_pool.req_to_token[parent_row, :seq_len]
                        )
                    self._retain_pages(self._row_pages(parent_row, seq_len))
                    self._rows[child_row] = seq_len
                child_rows[child_index] = child_row
                child_lens[child_index] = seq_len

            for parent_index, parent_row in enumerate(parent_rows):
                if parent_index not in seen:
                    self._release_row(parent_row)
        except Exception:
            for row in allocated[:allocated_cursor]:
                if row in self._rows:
                    self._release_row(row)
            self.req_pool.free_indices(allocated[allocated_cursor:])
            raise

        return ForkedKVRows(
            req_pool_indices=torch.tensor(
                child_rows,
                dtype=parent_req_pool_indices.dtype,
                device=parent_req_pool_indices.device,
            ),
            seq_lens=torch.tensor(
                child_lens,
                dtype=parent_seq_lens.dtype,
                device=parent_seq_lens.device,
            ),
        )

    def ensure_decode_write_isolated(
        self, req_pool_indices: torch.Tensor, seq_lens: torch.Tensor
    ) -> None:
        """Copy shared partial tail pages before the next decode writes into them."""
        if self.page_size == 1:
            return
        rows, lens = self._host_lists(req_pool_indices, seq_lens)
        candidates: dict[int, list[tuple[int, int, int, torch.Tensor]]] = {}
        for row, seq_len in zip(rows, lens, strict=True):
            if seq_len == 0 or seq_len % self.page_size == 0:
                continue
            tail_locs = self.req_pool.req_to_token[
                row, seq_len - seq_len % self.page_size : seq_len
            ].to(torch.int64)
            page_id = int((tail_locs[-1] // self.page_size).item())
            if self._page_refs.get(page_id, 0) > 1:
                candidates.setdefault(page_id, []).append(
                    (row, seq_len, page_id, tail_locs)
                )
        cow: list[tuple[int, int, int, torch.Tensor]] = []
        for page_id, page_candidates in candidates.items():
            # When every owner is about to write, one row can retain the old page.
            # Otherwise all writing rows must leave the read-only shared page.
            keep = 1 if self._page_refs[page_id] == len(page_candidates) else 0
            cow.extend(page_candidates[keep:])
        if not cow:
            return

        fresh = self.allocator.alloc(len(cow) * self.page_size)
        if fresh is None:
            raise RuntimeError(f"PluralGen tail-page CoW OOM: need {len(cow)} pages")
        fresh = fresh.reshape(len(cow), self.page_size)
        src_parts = []
        dst_parts = []
        updates = []
        for index, (row, seq_len, old_page, src) in enumerate(cow):
            used = int(src.numel())
            dst = fresh[index, :used].to(torch.int64)
            src_parts.append(src)
            dst_parts.append(dst)
            updates.append((row, seq_len, old_page, dst))
        try:
            self.kv_pool.move_kv_cache(torch.cat(dst_parts), torch.cat(src_parts))
        except Exception:
            self.allocator.free(fresh.reshape(-1))
            raise

        for row, seq_len, old_page, dst in updates:
            start = seq_len - int(dst.numel())
            self.req_pool.req_to_token[row, start:seq_len].copy_(dst.to(torch.int32))
            self._drop_page(old_page)
            new_page = int((dst[0] // self.page_size).item())
            self._page_refs[new_page] = 1

    def record_decode_allocations(
        self,
        req_pool_indices: torch.Tensor,
        old_seq_lens: torch.Tensor,
        out_cache_loc: torch.Tensor,
    ) -> None:
        rows, lens = self._host_lists(req_pool_indices, old_seq_lens)
        locations = [int(x) for x in out_cache_loc.detach().cpu().tolist()]
        if len(rows) != len(locations):
            raise ValueError("decode allocation must contain one location per row")
        for row, old_len, location in zip(rows, lens, locations, strict=True):
            if self._rows.get(row) != old_len:
                raise ValueError("decode allocation row length is stale")
            page = location // self.page_size
            if old_len % self.page_size == 0:
                self._page_refs[page] = self._page_refs.get(page, 0) + 1
            elif self._page_refs.get(page) != 1:
                raise RuntimeError("decode write targets a shared tail page")
            self._rows[row] = old_len + 1

    def release(self, req_pool_indices: torch.Tensor) -> None:
        rows = [int(x) for x in req_pool_indices.detach().cpu().tolist()]
        for row in rows:
            self._release_row(row)

    def _row_pages(self, row: int, seq_len: int) -> list[int]:
        if not seq_len:
            return []
        locs = self.req_pool.req_to_token[row, :seq_len].to(torch.int64)
        return [int(x) for x in torch.unique(locs // self.page_size).cpu().tolist()]

    def _retain_pages(self, pages: Sequence[int]) -> None:
        for page in pages:
            self._page_refs[page] = self._page_refs.get(page, 0) + 1

    def _drop_page(self, page: int) -> None:
        refs = self._page_refs.get(page)
        if refs is None:
            raise RuntimeError(f"KV page {page} is not owned")
        if refs == 1:
            del self._page_refs[page]
            loc = torch.tensor(
                [page * self.page_size], dtype=torch.int64, device=self.allocator.device
            )
            self.allocator.free(loc)
        else:
            self._page_refs[page] = refs - 1

    def _release_row(self, row: int) -> None:
        seq_len = self._rows.pop(row)
        for page in self._row_pages(row, seq_len):
            self._drop_page(page)
        self.req_pool.free_indices([row])

    @staticmethod
    def _host_lists(
        req_pool_indices: torch.Tensor, seq_lens: torch.Tensor
    ) -> tuple[list[int], list[int]]:
        if req_pool_indices.numel() != seq_lens.numel():
            raise ValueError("request rows and sequence lengths must align")
        return (
            [int(x) for x in req_pool_indices.detach().cpu().tolist()],
            [int(x) for x in seq_lens.detach().cpu().tolist()],
        )
