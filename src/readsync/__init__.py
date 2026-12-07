"""Readable Synchrony (`readsync`): quantifying online single-trial spike synchrony detection."""

from readsync.seeds import (
    PHASE_SEED_RANGES,
    Phase,
    RNGHandles,
    derive_seed_sequence,
    make_rngs,
    validate_seed_for_phase,
)
from readsync.types import (
    Condition,
    EvaluationConfig,
    GenParams,
    GridConfig,
    Observer,
    ObserverOutput,
    SeedBlock,
    SpikeBatch,
    Truth,
    expand_grid_conditions,
    load_grid_config,
)

__version__ = "0.1.0"

__all__ = [
    "Condition",
    "EvaluationConfig",
    "GenParams",
    "GridConfig",
    "Observer",
    "ObserverOutput",
    "PHASE_SEED_RANGES",
    "Phase",
    "RNGHandles",
    "SeedBlock",
    "SpikeBatch",
    "Truth",
    "__version__",
    "derive_seed_sequence",
    "expand_grid_conditions",
    "load_grid_config",
    "make_rngs",
    "validate_seed_for_phase",
]
