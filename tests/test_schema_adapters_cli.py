"""Schema, Phase-2 protocol extension, reproducibility, and CLI tests."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from transcendgram import (
    CANONICAL_REGIME_KEYS,
    BitStreamAdapter,
    OperatorAdapter,
    RealSequenceAdapter,
    RigorTier,
    TrajectoryAdapter,
    TranscendgramReport,
    profile,
    profile_builtin,
)
from transcendgram.cli import main as cli_main


class _CustomBitStream:
    """Minimal standalone Phase-2 BitStreamAdapter without subclassing SimpleBitStream."""

    @property
    def name(self) -> str:
        return "custom_protocol_bits"

    @property
    def base(self) -> int:
        return 2

    def digits(self) -> tuple[int, ...]:
        return tuple(i.bit_count() & 1 for i in range(1024))

    def exact_real(self) -> Fraction | None:
        return None

    def exact_interval(self, dps: int) -> Any | None:
        return None

    def metadata(self) -> dict[str, Any]:
        return {"source": "phase2_plugin_test"}


class _CustomOperator:
    """Minimal standalone Phase-2 OperatorAdapter (2D orthogonal reflection)."""

    @property
    def name(self) -> str:
        return "custom_reflection_op"

    def matrices(self) -> tuple[np.ndarray, ...]:
        return (np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64),)

    def initial_state(self) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float64)

    def quantized_matrices(self) -> None:
        return None

    def metadata(self) -> dict[str, Any]:
        return {"source": "phase2_operator_test"}


class _CustomRealSequence:
    """Minimal standalone Phase-2 RealSequenceAdapter."""

    @property
    def name(self) -> str:
        return "custom_seq"

    def values(self) -> np.ndarray:
        t = np.arange(128, dtype=np.float64)
        return np.exp(1j * 0.25 * np.pi * t)

    def continuous_integral(self) -> None:
        return None

    def quantized_values(self) -> None:
        return None

    def thresholds(self) -> None:
        return None

    def quantization_step(self) -> None:
        return None

    def exact_real(self) -> None:
        return None

    def exact_interval(self, dps: int) -> None:
        return None

    def metadata(self) -> dict[str, Any]:
        return {}


class _CustomTrajectory:
    """Minimal standalone Phase-2 TrajectoryAdapter."""

    @property
    def name(self) -> str:
        return "custom_traj"

    def states(self) -> np.ndarray:
        t = np.arange(128, dtype=np.float64)
        return np.stack([np.cos(0.3 * t), np.sin(0.3 * t)], axis=1)

    def jacobians(self) -> np.ndarray:
        c, s = float(np.cos(0.3)), float(np.sin(0.3))
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return np.repeat(rot[None, :, :], 127, axis=0)

    def quantized_states(self) -> None:
        return None

    def thresholds(self) -> None:
        return None

    def parameter_sweep(self) -> None:
        return None

    def metadata(self) -> dict[str, Any]:
        return {}


def test_phase2_protocols_plug_in_without_core_changes() -> None:
    bs = _CustomBitStream()
    op = _CustomOperator()
    rs = _CustomRealSequence()
    tr = _CustomTrajectory()

    assert isinstance(bs, BitStreamAdapter)
    assert isinstance(op, OperatorAdapter)
    assert isinstance(rs, RealSequenceAdapter)
    assert isinstance(tr, TrajectoryAdapter)

    rep_bs = profile(bs)
    assert rep_bs.regimes["automaticity"].metrics["dfao_state_count"].value == 2

    rep_op = profile(op)
    assert rep_op.regimes["unitary"].metrics["unitary_defect_frobenius_max"].value < 1e-12
    assert rep_op.regimes["landauer"].metrics["negative_singular_contraction_bits"].value < 1e-12

    rep_rs = profile(rs)
    assert rep_rs.regimes["unitary"].metrics["parseval_residual"].value < 1e-12

    rep_tr = profile(tr)
    assert rep_tr.regimes["unitary"].metrics["max_relative_norm_drift"].value < 1e-12


def test_schema_json_roundtrip_and_determinism() -> None:
    rep1 = profile_builtin("omega_proxy", n_digits=2048, seed=123, dps=120)
    rep2 = profile_builtin("omega_proxy", n_digits=2048, seed=123, dps=120)

    j1 = rep1.to_json()
    j2 = rep2.to_json()
    assert j1 == j2

    restored = TranscendgramReport.from_json(j1)
    assert list(restored.regime_vector.keys()) == list(CANONICAL_REGIME_KEYS)
    assert restored.metadata.seed == 123
    assert restored.metadata.dps == 120
    assert restored.metadata.window_length == 2048

    # Every metric in every regime has a valid RigorTier
    for key in CANONICAL_REGIME_KEYS:
        res = restored.regimes[key]
        assert isinstance(res.rigor_tier, RigorTier)
        for mv in res.metrics.values():
            assert isinstance(mv.rigor_tier, RigorTier)


def test_cli_list_profile_bits_and_csv(tmp_path: Path, capsys: Any) -> None:
    assert cli_main(["list"]) == 0
    out_list = capsys.readouterr().out
    assert "tau" in out_list
    assert "C_2" in out_list
    assert "logistic_sweep" in out_list

    json_path = tmp_path / "tau_report.json"
    assert cli_main(["profile", "tau", "--n-digits", "1024", "--json", str(json_path)]) == 0
    out_prof = capsys.readouterr().out
    assert "Transcendgram Profile :: tau" in out_prof
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["regimes"]["automaticity"]["metrics"]["dfao_state_count"]["value"] == 2

    # Raw --bits CLI input (periodic 0101...)
    assert cli_main(["profile", "--bits", "01" * 256]) == 0
    out_bits = capsys.readouterr().out
    assert "Transcendgram Profile :: cli_bits" in out_bits

    # CSV CLI input
    csv_path = tmp_path / "signal.csv"
    t = np.arange(128, dtype=np.float64)
    rows = ["val"] + [f"{float(np.sin(2 * np.pi * 4 * v / 128)):.12f}" for v in t]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert cli_main(["profile", "--csv", str(csv_path)]) == 0
    out_csv = capsys.readouterr().out
    assert "Transcendgram Profile :: signal" in out_csv
