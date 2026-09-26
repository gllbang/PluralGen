from __future__ import annotations


def kv_capacity_horizon(
    prompt_tokens: int,
    particles: int,
    allocated_kv_tokens: int,
    *,
    page_size: int = 1,
) -> int:
    """Return a safe decode horizon for one shared prompt and N particles."""

    if min(prompt_tokens, particles, allocated_kv_tokens, page_size) <= 0:
        raise ValueError(
            "prompt, particles, allocated KV tokens, and page size must be positive"
        )
    prompt_pages = (prompt_tokens + page_size - 1) // page_size
    shared_prompt_tokens = prompt_pages * page_size
    # PluralGen forks request rows while retaining common-prefix KV pages.
    # Reserve one complete page per particle for decode/COW destinations.
    remaining = allocated_kv_tokens - shared_prompt_tokens - particles * page_size
    return remaining // particles


def effective_horizon(
    requested_horizon: int,
    prompt_tokens: int,
    context_tokens: int,
    *,
    particles: int = 1,
    allocated_kv_tokens: int | None = None,
    cap_to_capacity: bool = False,
    page_size: int = 1,
) -> int:
    if min(requested_horizon, prompt_tokens, context_tokens, particles) <= 0:
        raise ValueError("horizon, prompt, context, and particles must be positive")
    limits = [requested_horizon, context_tokens - prompt_tokens]
    if cap_to_capacity:
        if allocated_kv_tokens is None or allocated_kv_tokens <= 0:
            raise ValueError("capacity capping requires allocated KV tokens")
        limits.append(
            kv_capacity_horizon(
                prompt_tokens,
                particles,
                allocated_kv_tokens,
                page_size=page_size,
            )
        )
    resolved = min(limits)
    if resolved <= 0:
        raise ValueError("prompt leaves no room for a generated token")
    return resolved
