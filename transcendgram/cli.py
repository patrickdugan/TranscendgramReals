"""Command-line interface for TranscendgramReals Phase 1."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from transcendgram.adapters import (
    ArtifactBundle,
    SimpleBitStream,
    SimpleRealSequence,
)
from transcendgram.generators import (
    generate_dissipative_contraction,
    generate_logistic,
    generate_unitary_rotation,
    get_builtin,
    list_builtins,
)
from transcendgram.profiler import format_report_table, profile
from transcendgram.schema import CANONICAL_REGIME_KEYS


def _load_csv_artifact(path: Path, column: int = 0) -> ArtifactBundle:
    """Load a numeric column from a CSV file as a RealSequenceAdapter (plus binary if 0/1)."""
    values: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or column >= len(row):
                continue
            cell = row[column].strip()
            if not cell:
                continue
            try:
                values.append(float(cell))
            except ValueError:
                continue
    if not values:
        raise ValueError(f"No numeric values found in {path} (column {column})")

    arr = np.asarray(values, dtype=np.float64)
    is_binary = bool(np.all((arr == 0.0) | (arr == 1.0)))
    bit_stream = (
        SimpleBitStream(
            _name=f"{path.stem}_bits",
            _digits=tuple(int(v) for v in arr),
            _base=2,
            _metadata={"source_csv": path.name, "column": column},
        )
        if is_binary
        else None
    )
    real_seq = SimpleRealSequence(
        _name=path.stem,
        _values=arr,
        _metadata={"source_csv": path.name, "column": column},
    )
    return ArtifactBundle(
        name=path.stem,
        kind="csv_sequence",
        bit_stream=bit_stream,
        real_sequence=real_seq,
        metadata={"source_csv": path.name, "column": column},
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcendgram",
        description="TranscendgramReals Phase 1 — domain-agnostic 8-regime mathematical profiler.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List built-in calibration constants and dynamical systems.")

    p_prof = sub.add_parser(
        "profile",
        help="Profile a built-in constant/system, bit string, CSV file, or logistic/rotation map.",
    )
    p_prof.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Built-in constant or system name (see 'transcendgram list').",
    )
    p_prof.add_argument("--bits", type=str, default=None, help="Raw digit string (e.g., 01101001...).")
    p_prof.add_argument("--base", type=int, default=2, help="Digit base (default: 2).")
    p_prof.add_argument("--csv", type=Path, default=None, help="Path to CSV file with numeric sequence.")
    p_prof.add_argument("--column", type=int, default=0, help="CSV column index (default: 0).")
    p_prof.add_argument("--logistic-mu", type=float, default=None, help="Profile logistic map at parameter mu.")
    p_prof.add_argument("--include-sweep", action="store_true", help="Include period-doubling sweep for logistic map.")
    p_prof.add_argument("--rotation-theta", type=float, default=None, help="Profile 2D rotation at angle theta (rad).")
    p_prof.add_argument("--contraction-scale", type=float, default=None, help="Contraction factor in (0, 1) for linear map.")
    p_prof.add_argument("--n-digits", type=int, default=4096, help="Number of digits/steps for built-in generators.")
    p_prof.add_argument("--dps", type=int, default=160, help="Initial decimal precision digits (default: 160).")
    p_prof.add_argument("--max-dps", type=int, default=4096, help="Maximum adaptive precision budget in decimal digits (default: 4096).")
    p_prof.add_argument("--seed", type=int, default=0, help="Pinned deterministic seed (default: 0).")
    p_prof.add_argument("--json", dest="json_out", type=Path, default=None, help="Optional JSON report export path.")

    p_cal = sub.add_parser(
        "calibrate",
        help="Run the canonical multi-regime calibration panel and print the 8-axis matrix.",
    )
    p_cal.add_argument("--n-digits", type=int, default=4096, help="Digit window for constant generators.")
    p_cal.add_argument("--dps", type=int, default=160, help="Initial decimal precision digits.")
    p_cal.add_argument("--max-dps", type=int, default=4096, help="Maximum adaptive precision budget in decimal digits.")
    p_cal.add_argument("--seed", type=int, default=0, help="Pinned deterministic seed.")
    p_cal.add_argument("--json", dest="json_out", type=Path, default=None, help="Optional JSON panel export path.")

    return parser


def _cmd_profile(args: argparse.Namespace) -> int:
    bundle: ArtifactBundle
    if args.bits is not None:
        raw = args.bits.strip().replace(" ", "").replace("_", "")
        digits = tuple(int(ch, args.base) for ch in raw)
        stream = SimpleBitStream(_name="cli_bits", _digits=digits, _base=args.base)
        bundle = ArtifactBundle(
            name="cli_bits",
            kind="bit_stream",
            bit_stream=stream,
            dps=args.dps,
            max_dps=args.max_dps,
            seed=args.seed,
        )
    elif args.csv is not None:
        bundle = _load_csv_artifact(args.csv, column=args.column)
        bundle.dps = args.dps
        bundle.max_dps = args.max_dps
        bundle.seed = args.seed
    elif args.logistic_mu is not None:
        bundle = generate_logistic(
            mu=args.logistic_mu,
            steps=min(args.n_digits, 4096),
            include_sweep=bool(args.include_sweep),
            dps=args.dps,
            max_dps=args.max_dps,
        )
    elif args.rotation_theta is not None or args.contraction_scale is not None:
        if args.contraction_scale is not None:
            bundle = generate_dissipative_contraction(
                scale=args.contraction_scale,
                theta=args.rotation_theta,
                steps=min(args.n_digits, 2048),
                dps=args.dps,
                max_dps=args.max_dps,
            )
        else:
            bundle = generate_unitary_rotation(
                theta=args.rotation_theta,
                steps=min(args.n_digits, 2048),
                dps=args.dps,
                max_dps=args.max_dps,
            )
    elif args.target is not None:
        name = args.target
        if name in ("unitary_rotation", "dissipative_contraction"):
            bundle = get_builtin(name, steps=min(args.n_digits, 2048), dps=args.dps, max_dps=args.max_dps)
        elif name.startswith("logistic"):
            bundle = get_builtin(name, steps=min(args.n_digits, 2048), dps=args.dps, max_dps=args.max_dps)
        elif name in ("tau",):
            bundle = get_builtin(name, n_digits=args.n_digits, dps=args.dps, max_dps=args.max_dps)
        elif name in ("omega_proxy", "omega"):
            bundle = get_builtin(
                name,
                base=args.base,
                n_digits=args.n_digits,
                seed=args.seed,
                dps=args.dps,
                max_dps=args.max_dps,
            )
        else:
            bundle = get_builtin(
                name,
                base=args.base,
                n_digits=args.n_digits,
                dps=args.dps,
                max_dps=args.max_dps,
            )
    else:
        print("Error: specify a built-in target or one of --bits, --csv, --logistic-mu, --rotation-theta.", file=sys.stderr)
        return 2

    report = profile(bundle, dps=args.dps, max_dps=args.max_dps, seed=args.seed)
    print(format_report_table(report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(report.to_json(indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {args.json_out}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    panel_specs: list[tuple[str, dict[str, object]]] = [
        ("rational", {"n_digits": args.n_digits, "dps": args.dps, "max_dps": args.max_dps}),
        ("e", {"n_digits": args.n_digits, "dps": args.dps, "max_dps": args.max_dps}),
        ("pi", {"n_digits": args.n_digits, "dps": args.dps, "max_dps": args.max_dps}),
        ("ln2", {"n_digits": args.n_digits, "dps": args.dps, "max_dps": args.max_dps}),
        ("sqrt2", {"n_digits": args.n_digits, "dps": args.dps, "max_dps": args.max_dps}),
        ("phi", {"n_digits": args.n_digits, "dps": args.dps, "max_dps": args.max_dps}),
        ("tau", {"n_digits": args.n_digits, "dps": args.dps, "max_dps": args.max_dps}),
        ("C_2", {"n_digits": max(args.n_digits, 8192), "dps": args.dps, "max_dps": args.max_dps}),
        ("gamma", {"n_digits": args.n_digits, "dps": args.dps, "max_dps": args.max_dps}),
        (
            "omega_proxy",
            {"n_digits": max(args.n_digits, 8192), "seed": args.seed, "dps": args.dps, "max_dps": args.max_dps},
        ),
        ("unitary_rotation", {"steps": 1024, "dps": args.dps, "max_dps": args.max_dps}),
        ("dissipative_contraction", {"scale": 0.75, "steps": 512, "dps": args.dps, "max_dps": args.max_dps}),
        ("logistic_periodic", {"steps": 1024, "dps": args.dps, "max_dps": args.max_dps}),
        ("logistic_feigenbaum", {"steps": 2048, "dps": args.dps, "max_dps": args.max_dps}),
        ("logistic_chaotic", {"steps": 2048, "dps": args.dps, "max_dps": args.max_dps}),
        ("logistic_sweep", {"steps": 2048, "dps": args.dps, "max_dps": args.max_dps}),
    ]

    reports = {}
    short_hdr = ["unit", "land", "auto", "diop", "decy", "disc", "bifu", "inco"]
    header = f"{'Artifact':<24} " + " ".join(f"{h:>6}" for h in short_hdr)
    print(header)
    print("-" * len(header))

    for name, kw in panel_specs:
        bundle = get_builtin(name, **kw)
        rep = profile(bundle, dps=args.dps, max_dps=args.max_dps, seed=args.seed)
        reports[name] = rep.to_dict()
        cells = [
            f"{rep.regime_vector[k]:6.3f}" if rep.regime_vector[k] is not None else "   n/a"
            for k in CANONICAL_REGIME_KEYS
        ]
        print(f"{name:<24} " + " ".join(cells))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote calibration panel JSON to {args.json_out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        for name in list_builtins():
            print(name)
        return 0
    if args.command == "profile":
        return _cmd_profile(args)
    if args.command == "calibrate":
        return _cmd_calibrate(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
