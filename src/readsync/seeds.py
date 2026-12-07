"""Phase-aware deterministic seeding.

Seed ranges are strictly disjoint across scientific phases:
- ``dev``: 0 .. 9,999
- ``pilot``: 10,000 .. 19,999
- ``confirmatory``: >= 100,000

All random streams derive deterministically from ``(phase, condition_hash, replicate_seed, stream)``
via ``numpy.random.SeedSequence``, with PyTorch generators seeded from spawned child sequences.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

Phase = Literal["dev", "pilot", "confirmatory"]

# Inclusive (min_seed, max_seed) bounds; None means unbounded above.
PHASE_SEED_RANGES: dict[Phase, tuple[int, int | None]] = {
    "dev": (0, 9_999),
    "pilot": (10_000, 19_999),
    "confirmatory": (100_000, None),
}


def validate_seed_for_phase(phase: Phase, replicate_seed: int) -> None:
    """Validate that `replicate_seed` lies inside the disjoint range assigned to `phase`."""
    if phase not in PHASE_SEED_RANGES:
        raise ValueError(f"Unknown phase {phase!r}; expected one of {tuple(PHASE_SEED_RANGES)}")
    if isinstance(replicate_seed, bool) or not isinstance(replicate_seed, int):
        raise TypeError(f"replicate_seed must be an int, got {type(replicate_seed).__name__}")
    low, high = PHASE_SEED_RANGES[phase]
    if replicate_seed < low or (high is not None and replicate_seed > high):
        bound_str = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(
            f"Seed {replicate_seed} is out of range for phase {phase!r} (required: {bound_str})"
        )


def derive_seed_sequence(
    phase: Phase,
    condition_hash: str,
    replicate_seed: int,
    *,
    stream: str = "eval",
) -> np.random.SeedSequence:
    """Derive a deterministic `SeedSequence` for a phase, condition, replicate, and stream."""
    validate_seed_for_phase(phase, replicate_seed)
    if not condition_hash:
        raise ValueError("condition_hash must be a non-empty string")
    if not stream:
        raise ValueError("stream must be a non-empty string")

    digest = hashlib.sha256(f"{phase}:{condition_hash}:{stream}".encode()).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 32, 4)]
    entropy = [*words, replicate_seed]
    return np.random.SeedSequence(entropy)


@dataclass(frozen=True)
class RNGHandles:
    """Paired NumPy and PyTorch generators derived from a single `SeedSequence`."""

    seed_sequence: np.random.SeedSequence
    numpy_rng: np.random.Generator
    torch_generator: torch.Generator
    torch_seed: int


def make_rngs(
    phase: Phase,
    condition_hash: str,
    replicate_seed: int,
    *,
    stream: str = "eval",
    device: str | torch.device = "cpu",
) -> RNGHandles:
    """Create paired, deterministically seeded NumPy and PyTorch generators."""
    root = derive_seed_sequence(phase, condition_hash, replicate_seed, stream=stream)
    np_ss, torch_ss = root.spawn(2)
    numpy_rng = np.random.default_rng(np_ss)
    # PyTorch Generator.manual_seed accepts a signed 64-bit integer; take 63 bits for safety.
    torch_seed = int(torch_ss.generate_state(1, dtype=np.uint64)[0] & np.uint64((1 << 63) - 1))
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(torch_seed)
    return RNGHandles(
        seed_sequence=root,
        numpy_rng=numpy_rng,
        torch_generator=torch_gen,
        torch_seed=torch_seed,
    )
