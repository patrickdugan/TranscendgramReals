"""Domain-agnostic Phase-2 extension protocols and reference adapter wrappers.

Downstream applications implement any subset of the four runtime-checkable
protocols (BitStreamAdapter, RealSequenceAdapter, TrajectoryAdapter,
OperatorAdapter) and pass them directly to ``transcendgram.profile(...)``
without modifying the mathematical core.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import mpmath
import numpy as np


@runtime_checkable
class BitStreamAdapter(Protocol):
    """Protocol for discrete base-b symbol/digit streams."""

    @property
    def name(self) -> str: ...

    @property
    def base(self) -> int: ...

    def digits(self) -> tuple[int, ...]: ...

    def exact_real(self) -> Fraction | mpmath.mpf | None: ...

    def exact_interval(self, dps: int) -> Any | None: ...

    def metadata(self) -> dict[str, Any]: ...


@runtime_checkable
class RealSequenceAdapter(Protocol):
    """Protocol for real or complex numerical sequences and discretization pairs."""

    @property
    def name(self) -> str: ...

    def values(self) -> np.ndarray: ...

    def continuous_integral(self) -> float | None: ...

    def quantized_values(self) -> np.ndarray | None: ...

    def thresholds(self) -> tuple[float, ...] | None: ...

    def quantization_step(self) -> float | None: ...

    def exact_real(self) -> Fraction | mpmath.mpf | None: ...

    def exact_interval(self, dps: int) -> Any | None: ...

    def metadata(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ParameterSweepSpec:
    """Parameterized 1D or dD dynamical map specification for bifurcation sweeps."""

    map_fn: Callable[[np.ndarray, float], np.ndarray]
    jacobian_fn: Callable[[np.ndarray, float], np.ndarray]
    x0: np.ndarray
    mu_values: tuple[float, ...]
    parameter_name: str = "mu"
    burn_in: int = 800
    measure_steps: int = 256
    max_period: int = 64


@runtime_checkable
class TrajectoryAdapter(Protocol):
    """Protocol for discrete-time dynamical trajectories and local Jacobians."""

    @property
    def name(self) -> str: ...

    def states(self) -> np.ndarray: ...

    def jacobians(self) -> np.ndarray | None: ...

    def quantized_states(self) -> np.ndarray | None: ...

    def thresholds(self) -> tuple[float, ...] | None: ...

    def parameter_sweep(self) -> ParameterSweepSpec | None: ...

    def metadata(self) -> dict[str, Any]: ...


@runtime_checkable
class OperatorAdapter(Protocol):
    """Protocol for linear/local operators U_t in C^{d x d} or R^{d x d}."""

    @property
    def name(self) -> str: ...

    def matrices(self) -> tuple[np.ndarray, ...]: ...

    def initial_state(self) -> np.ndarray | None: ...

    def quantized_matrices(self) -> tuple[np.ndarray, ...] | None: ...

    def metadata(self) -> dict[str, Any]: ...


@dataclass
class SimpleBitStream:
    """Reference implementation of BitStreamAdapter."""

    _name: str
    _digits: tuple[int, ...]
    _base: int = 2
    _exact_real: Fraction | mpmath.mpf | None = None
    _interval_factory: Callable[[int], Any] | None = None
    _metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self._base < 2:
            raise ValueError(f"base must be >= 2, got {self._base}")
        self._digits = tuple(int(d) for d in self._digits)
        for d in self._digits:
            if d < 0 or d >= self._base:
                raise ValueError(f"Digit {d} out of range for base {self._base}")

    @property
    def name(self) -> str:
        return self._name

    @property
    def base(self) -> int:
        return self._base

    def digits(self) -> tuple[int, ...]:
        return self._digits

    def exact_real(self) -> Fraction | mpmath.mpf | None:
        return self._exact_real

    def exact_interval(self, dps: int) -> Any | None:
        if self._interval_factory is None:
            return None
        return self._interval_factory(dps)

    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)


@dataclass
class SimpleRealSequence:
    """Reference implementation of RealSequenceAdapter."""

    _name: str
    _values: np.ndarray
    _continuous_integral: float | None = None
    _quantized_values: np.ndarray | None = None
    _thresholds: tuple[float, ...] | None = None
    _quantization_step: float | None = None
    _exact_real: Fraction | mpmath.mpf | None = None
    _interval_factory: Callable[[int], Any] | None = None
    _metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._values = np.asarray(self._values)
        if self._values.ndim != 1:
            self._values = self._values.reshape(-1)
        if self._quantized_values is not None:
            self._quantized_values = np.asarray(self._quantized_values).reshape(-1)
        if self._thresholds is not None:
            self._thresholds = tuple(float(t) for t in self._thresholds)

    @property
    def name(self) -> str:
        return self._name

    def values(self) -> np.ndarray:
        return self._values

    def continuous_integral(self) -> float | None:
        return self._continuous_integral

    def quantized_values(self) -> np.ndarray | None:
        return self._quantized_values

    def thresholds(self) -> tuple[float, ...] | None:
        return self._thresholds

    def quantization_step(self) -> float | None:
        return self._quantization_step

    def exact_real(self) -> Fraction | mpmath.mpf | None:
        return self._exact_real

    def exact_interval(self, dps: int) -> Any | None:
        if self._interval_factory is None:
            return None
        return self._interval_factory(dps)

    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)


@dataclass
class SimpleTrajectory:
    """Reference implementation of TrajectoryAdapter."""

    _name: str
    _states: np.ndarray
    _jacobians: np.ndarray | None = None
    _quantized_states: np.ndarray | None = None
    _thresholds: tuple[float, ...] | None = None
    _parameter_sweep: ParameterSweepSpec | None = None
    _metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self._states)
        if arr.ndim == 1:
            arr = arr[:, None]
        self._states = arr
        if self._jacobians is not None:
            jac = np.asarray(self._jacobians)
            if jac.ndim == 1:
                jac = jac[:, None, None]
            elif jac.ndim == 2:
                jac = jac[None, :, :]
            self._jacobians = jac
        if self._quantized_states is not None:
            qarr = np.asarray(self._quantized_states)
            if qarr.ndim == 1:
                qarr = qarr[:, None]
            self._quantized_states = qarr
        if self._thresholds is not None:
            self._thresholds = tuple(float(t) for t in self._thresholds)

    @property
    def name(self) -> str:
        return self._name

    def states(self) -> np.ndarray:
        return self._states

    def jacobians(self) -> np.ndarray | None:
        return self._jacobians

    def quantized_states(self) -> np.ndarray | None:
        return self._quantized_states

    def thresholds(self) -> tuple[float, ...] | None:
        return self._thresholds

    def parameter_sweep(self) -> ParameterSweepSpec | None:
        return self._parameter_sweep

    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)


@dataclass
class SimpleOperator:
    """Reference implementation of OperatorAdapter."""

    _name: str
    _matrices: tuple[np.ndarray, ...]
    _initial_state: np.ndarray | None = None
    _quantized_matrices: tuple[np.ndarray, ...] | None = None
    _metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mats: list[np.ndarray] = []
        for m in self._matrices:
            arr = np.asarray(m)
            if arr.ndim == 0:
                arr = arr.reshape(1, 1)
            elif arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError(f"Operator matrix must be square 2D, got shape {arr.shape}")
            mats.append(arr)
        if not mats:
            raise ValueError("OperatorAdapter requires at least one matrix")
        self._matrices = tuple(mats)
        if self._initial_state is not None:
            self._initial_state = np.asarray(self._initial_state).reshape(-1)
        if self._quantized_matrices is not None:
            self._quantized_matrices = tuple(np.asarray(m) for m in self._quantized_matrices)

    @property
    def name(self) -> str:
        return self._name

    def matrices(self) -> tuple[np.ndarray, ...]:
        return self._matrices

    def initial_state(self) -> np.ndarray | None:
        return self._initial_state

    def quantized_matrices(self) -> tuple[np.ndarray, ...] | None:
        return self._quantized_matrices

    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)


@dataclass
class ArtifactBundle:
    """Composite container bundling one or more typed adapters for unified profiling."""

    name: str
    kind: str = "bundle"
    bit_stream: BitStreamAdapter | None = None
    real_sequence: RealSequenceAdapter | None = None
    trajectory: TrajectoryAdapter | None = None
    operator: OperatorAdapter | None = None
    seed: int | str | None = None
    dps: int = 120
    metadata: dict[str, Any] = field(default_factory=dict)


def coerce_to_bundle(
    artifact: ArtifactBundle
    | BitStreamAdapter
    | RealSequenceAdapter
    | TrajectoryAdapter
    | OperatorAdapter,
    *,
    dps: int = 120,
    seed: int | str | None = None,
) -> ArtifactBundle:
    """Wrap any single Phase-2 adapter protocol into an ArtifactBundle."""
    if isinstance(artifact, ArtifactBundle):
        return artifact
    if isinstance(artifact, BitStreamAdapter):
        return ArtifactBundle(
            name=artifact.name,
            kind="bit_stream",
            bit_stream=artifact,
            seed=seed,
            dps=dps,
            metadata=artifact.metadata(),
        )
    if isinstance(artifact, RealSequenceAdapter):
        return ArtifactBundle(
            name=artifact.name,
            kind="real_sequence",
            real_sequence=artifact,
            seed=seed,
            dps=dps,
            metadata=artifact.metadata(),
        )
    if isinstance(artifact, TrajectoryAdapter):
        return ArtifactBundle(
            name=artifact.name,
            kind="trajectory",
            trajectory=artifact,
            seed=seed,
            dps=dps,
            metadata=artifact.metadata(),
        )
    if isinstance(artifact, OperatorAdapter):
        return ArtifactBundle(
            name=artifact.name,
            kind="operator",
            operator=artifact,
            seed=seed,
            dps=dps,
            metadata=artifact.metadata(),
        )
    raise TypeError(
        f"Unsupported artifact type {type(artifact).__name__}; expected ArtifactBundle or one of "
        "BitStreamAdapter, RealSequenceAdapter, TrajectoryAdapter, OperatorAdapter."
    )


def digits_from_sequence(seq: Sequence[int], base: int = 2, name: str = "custom_stream") -> SimpleBitStream:
    """Convenience helper wrapping a Python integer digit sequence as a SimpleBitStream."""
    return SimpleBitStream(_name=name, _digits=tuple(int(d) for d in seq), _base=base)
