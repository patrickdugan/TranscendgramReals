"""Unified JSON-serializable schema for TranscendgramReals diagnostic reports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Any

import mpmath
import numpy as np

from transcendgram._precision import iv_to_full_dict, mpf_to_full_str


SCHEMA_VERSION = "1.1.0"

CANONICAL_REGIMES: tuple[tuple[str, str], ...] = (
    ("unitary", "{e, i, pi}"),
    ("landauer", "ln(2)"),
    ("automaticity", "tau"),
    ("diophantine", "sqrt(2), phi"),
    ("decoy", "C_2"),
    ("discretization", "gamma"),
    ("bifurcation", "delta"),
    ("incompressibility", "Omega"),
)

CANONICAL_REGIME_KEYS: tuple[str, ...] = tuple(k for k, _ in CANONICAL_REGIMES)

DEFAULT_GUARDRAILS: tuple[str, ...] = (
    "Open conjectures: Euler-Mascheroni (gamma) and Feigenbaum (delta) are NOT proven irrational or transcendental; they are used strictly as asymptotic/dynamical constants.",
    "Uncomputability boundary: Chaitin's Omega and Kolmogorov complexity K(x) are uncomputable; every Omega-axis metric is an EMPIRICAL_PROXY (prefix-free upper bound on K(x) or statistical test).",
    "Strict RigorTier contract: EXACT is reserved exclusively for zero-rounding-ambiguity int/Fraction invariants or end-to-end outward-rounded mpmath.iv bounds; IEEE-754 float64 linear algebra and scalar summaries carry NUMERICAL_FLOAT64.",
    "Finite-window scope: Exact invariants hold strictly on the supplied finite object/certified interval; infinite-horizon properties are tagged ASYMPTOTIC or EMPIRICAL_PROXY.",
)


class RigorTier(str, Enum):
    """Explicit 4-tier epistemological rigor classification for every emitted metric."""

    EXACT = "EXACT"
    NUMERICAL_FLOAT64 = "NUMERICAL_FLOAT64"
    ASYMPTOTIC = "ASYMPTOTIC"
    EMPIRICAL_PROXY = "EMPIRICAL_PROXY"


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numeric/symbolic objects to deterministic JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if np.isnan(obj):
            return None
        if np.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Fraction):
        return {
            "numerator": int(obj.numerator),
            "denominator": int(obj.denominator),
            "float": float(obj),
        }
    # Check interval ivmpf before mpf so endpoints preserve full precision
    if hasattr(obj, "_mpi_"):
        return iv_to_full_dict(obj)
    if isinstance(obj, mpmath.mpf) or hasattr(obj, "_mpf_"):
        return mpf_to_full_str(obj)
    if isinstance(obj, mpmath.mpc):
        return {
            "real": mpf_to_full_str(obj.real),
            "imag": mpf_to_full_str(obj.imag),
        }
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if np.isnan(val):
            return None
        if np.isinf(val):
            return "Infinity" if val > 0 else "-Infinity"
        return val
    if isinstance(obj, np.complexfloating):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return str(obj)


@dataclass(frozen=True)
class MetricValue:
    """A single diagnostic metric with its explicit mathematical rigor tier."""

    name: str
    value: Any
    rigor_tier: RigorTier
    unit: str = ""
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": _to_json_safe(self.value),
            "rigor_tier": self.rigor_tier.value,
            "unit": self.unit,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetricValue:
        return cls(
            name=str(data["name"]),
            value=data.get("value"),
            rigor_tier=RigorTier(data["rigor_tier"]),
            unit=str(data.get("unit", "")),
            description=str(data.get("description", "")),
        )


@dataclass
class RegimeResult:
    """Diagnostic output for one of the eight orthogonal Transcendgram regimes."""

    regime: str
    canonical_symbol: str
    score: float | None
    applicable: bool
    rigor_tier: RigorTier
    metrics: dict[str, MetricValue] = field(default_factory=dict)
    witnesses: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.score is not None:
            if not np.isfinite(self.score):
                raise ValueError(f"Non-finite score for regime {self.regime!r}: {self.score}")
            self.score = float(max(0.0, min(1.0, self.score)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "canonical_symbol": self.canonical_symbol,
            "score": None if self.score is None else float(self.score),
            "applicable": bool(self.applicable),
            "rigor_tier": self.rigor_tier.value,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "witnesses": _to_json_safe(self.witnesses),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RegimeResult:
        return cls(
            regime=str(data["regime"]),
            canonical_symbol=str(data["canonical_symbol"]),
            score=None if data.get("score") is None else float(data["score"]),
            applicable=bool(data["applicable"]),
            rigor_tier=RigorTier(data["rigor_tier"]),
            metrics={
                k: MetricValue.from_dict(v)
                for k, v in data.get("metrics", {}).items()
            },
            witnesses=dict(data.get("witnesses", {})),
            notes=[str(n) for n in data.get("notes", [])],
        )


@dataclass(frozen=True)
class RunMetadata:
    """Pinned execution parameters ensuring deterministic reproducibility."""

    library_version: str
    artifact_name: str
    artifact_kind: str
    seed: int | str | None
    dps: int
    base: int
    window_length: int
    max_dps: int = 4096
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "library_version": self.library_version,
            "artifact_name": self.artifact_name,
            "artifact_kind": self.artifact_kind,
            "seed": self.seed,
            "dps": int(self.dps),
            "max_dps": int(self.max_dps),
            "base": int(self.base),
            "window_length": int(self.window_length),
            "extra": _to_json_safe(self.extra),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunMetadata:
        return cls(
            library_version=str(data["library_version"]),
            artifact_name=str(data["artifact_name"]),
            artifact_kind=str(data["artifact_kind"]),
            seed=data.get("seed"),
            dps=int(data["dps"]),
            max_dps=int(data.get("max_dps", 4096)),
            base=int(data["base"]),
            window_length=int(data["window_length"]),
            extra=dict(data.get("extra", {})),
        )


@dataclass
class TranscendgramReport:
    """Unified 8-axis Transcendgram profile report."""

    metadata: RunMetadata
    regime_vector: dict[str, float | None]
    regimes: dict[str, RegimeResult]
    witnesses: dict[str, Any] = field(default_factory=dict)
    guardrails: list[str] = field(default_factory=lambda: list(DEFAULT_GUARDRAILS))
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        ordered_vector = {
            k: self.regime_vector.get(k) for k in CANONICAL_REGIME_KEYS
        }
        ordered_regimes = {
            k: self.regimes[k].to_dict()
            for k in CANONICAL_REGIME_KEYS
            if k in self.regimes
        }
        return {
            "schema_version": self.schema_version,
            "metadata": self.metadata.to_dict(),
            "regime_vector": _to_json_safe(ordered_vector),
            "regimes": ordered_regimes,
            "witnesses": _to_json_safe(self.witnesses),
            "guardrails": list(self.guardrails),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscendgramReport:
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            metadata=RunMetadata.from_dict(data["metadata"]),
            regime_vector={
                k: (None if v is None else float(v))
                for k, v in data["regime_vector"].items()
            },
            regimes={
                k: RegimeResult.from_dict(v)
                for k, v in data["regimes"].items()
            },
            witnesses=dict(data.get("witnesses", {})),
            guardrails=[str(g) for g in data.get("guardrails", DEFAULT_GUARDRAILS)],
        )

    @classmethod
    def from_json(cls, payload: str) -> TranscendgramReport:
        return cls.from_dict(json.loads(payload))
