"""TranscendgramReals — Domain-agnostic mathematical diagnostic utility (Phase 1)."""

from transcendgram.adapters import (
    ArtifactBundle,
    BitStreamAdapter,
    OperatorAdapter,
    ParameterSweepSpec,
    RealSequenceAdapter,
    SimpleBitStream,
    SimpleOperator,
    SimpleRealSequence,
    SimpleTrajectory,
    TrajectoryAdapter,
    coerce_to_bundle,
    digits_from_sequence,
)
from transcendgram.generators import (
    BUILTIN_GENERATORS,
    FEIGENBAUM_MU_INF,
    get_builtin,
    list_builtins,
)
from transcendgram.profiler import (
    LIBRARY_VERSION,
    format_report_table,
    profile,
    profile_builtin,
)
from transcendgram.schema import (
    CANONICAL_REGIMES,
    CANONICAL_REGIME_KEYS,
    MetricValue,
    RegimeResult,
    RigorTier,
    RunMetadata,
    TranscendgramReport,
)

__version__ = LIBRARY_VERSION

__all__ = [
    "__version__",
    "LIBRARY_VERSION",
    "CANONICAL_REGIMES",
    "CANONICAL_REGIME_KEYS",
    "FEIGENBAUM_MU_INF",
    "BUILTIN_GENERATORS",
    "RigorTier",
    "MetricValue",
    "RegimeResult",
    "RunMetadata",
    "TranscendgramReport",
    "BitStreamAdapter",
    "RealSequenceAdapter",
    "TrajectoryAdapter",
    "OperatorAdapter",
    "ParameterSweepSpec",
    "SimpleBitStream",
    "SimpleRealSequence",
    "SimpleTrajectory",
    "SimpleOperator",
    "ArtifactBundle",
    "coerce_to_bundle",
    "digits_from_sequence",
    "list_builtins",
    "get_builtin",
    "profile",
    "profile_builtin",
    "format_report_table",
]
