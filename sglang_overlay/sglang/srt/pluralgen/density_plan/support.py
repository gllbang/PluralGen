from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SupportDescriptor:
    """A deterministic support shared by target and all proposal densities."""

    vocab_size: int
    eos_token_ids: tuple[int, ...] = ()
    min_new_tokens: int = 0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.min_new_tokens < 0:
            raise ValueError("min_new_tokens must be non-negative")
        if len(set(self.eos_token_ids)) != len(self.eos_token_ids):
            raise ValueError("eos_token_ids must be unique")
        if any(token < 0 or token >= self.vocab_size for token in self.eos_token_ids):
            raise ValueError("EOS token outside vocabulary")

    def mask_logits(self, logits: torch.Tensor, generated_tokens: int) -> torch.Tensor:
        if logits.shape[-1] != self.vocab_size:
            raise ValueError(
                f"logits vocabulary {logits.shape[-1]} != {self.vocab_size}"
            )
        if generated_tokens >= self.min_new_tokens or not self.eos_token_ids:
            return logits
        masked = logits.clone()
        masked[..., list(self.eos_token_ids)] = -torch.inf
        if not torch.isfinite(masked).any(dim=-1).all():
            raise ValueError("support mask removed every token from a row")
        return masked
