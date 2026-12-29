"""Astra TGR-OMEGA-11. Adaptive stopping versus balanced semantic replay."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from omega_adaptive import balanced, experiment, foundations
from omega_allocation import certify, solve
from omega_bounds import require
from omega_phase import encode
from omega_refresh_chart import chart
from omega_stop_path import transcript
from omega_stop_pool import ALLOWANCES, POOLED, joint_bound, joint_solve
from omega_stop_witness import EXAMPLES, example_witness
from omega_stopping import (LIMIT, MODES, UNEDITED, bound, check_lift, inputs,
                            policy_parameter, stop_game, transfer)

DIR = Path(__file__).resolve().parents[1]/"research/TGR-OMEGA-11"
PREVIOUS = "05f7ab7b6d69b55a572ba9fd20970514723cf52f79c6b167db6717d447347e62"
RHO = F(1, 32)
SIZES = ((4, 1), (3, 2), (4, 2), (4, 4), (6, 3), (8, 2), (8, 4), (11, 4), (16, 8))
RATES = (F(0), F(1, 16), F(1, 8), F(1, 4), F(1, 2), F(3, 4))


def previous():
    raw = (DIR.parent/"TGR-OMEGA-10/receipt.json").read_text(encoding="utf-8")
    require(sha256(raw.encode()).hexdigest() == PREVIOUS, "OMEGA-10 changed")
    foundations()


def baseline(name, n, k, bits, radius, pooled, stored):
    s = experiment(balanced(n, k), bits, pooled, radius, name)
    proof = solve(s)["proof"] if stored is None else stored["balanced_proof"]
    low, high = certify(s, proof)
    return dict(balanced=(low, high), balanced_proof=proof)


def fixed(name, n, k, bits, radius, stored=None):
    if stored is None:
        proof = stop_game(n, k, bits)["proof"]
    else:
        proof = stored["proof"]
    lo, hi = bound(n, k, bits, proof)
    low, high = transfer(name, radius, lo), transfer(name, radius, hi)
    old = baseline(name, n, k, bits, radius, False, stored)
    flow = None
    if "right" in proof and F(proof["right"]) < 1 and n <= 20:
        walk = transcript(n, k, F(proof["right"]))
        require(walk["bits"][1] <= bits and walk["expected_draws"] == k,
                "transcript outside declared budgets")
        require(lo <= walk["score"]/n <= hi, "wrong transcript payoff")
        flow = dict(draws=k, favorable=walk["score"], bits=walk["bits"])
    if 1 < k < n and radius and "right" in proof:
        # Near endpoints the gain can be below the certificate precision.
        require(high >= old["balanced"][0], "adaptive value below balanced")
    else:
        require(low <= old["balanced"][1] and high >= old["balanced"][0], "failed equality")
    return dict(name=name, n=n, k=k, bits=bits, tv=radius, lower=low, upper=high,
                proof=proof, transcript=flow, **old)


def pooled(name, bits, stored=None):
    if stored is None:
        proof, (lo, hi) = joint_solve(bits)
    else:
        proof = stored["proof"]
        lo, hi = joint_bound(bits, proof)
    base = MODES[name][0].base-2*POOLED
    old = baseline(name, 3, 2, bits, POOLED, True, stored)
    require(base+lo > old["balanced"][1], "no pooled improvement")
    return dict(name=name, n=3, k=2, bits=bits, tv=POOLED, lower=base+lo, upper=base+hi,
                proof=proof, **old)


def grid():
    for name in UNEDITED:
        for n, k in SIZES:
            for rate in RATES:
                yield name, n, k, k*rate, RHO


def run():
    return dict(study="TGR-OMEGA-11", previous_sha256=PREVIOUS,
                lift={n: check_lift(n) for n in UNEDITED},
                fixed=[fixed(*args) for args in grid()],
                pooled=[pooled(n, b) for n in UNEDITED for b in ALLOWANCES],
                reversals=[example_witness(args) for args in EXAMPLES])


def verify_report(report):
    previous()
    require(report["study"] == "TGR-OMEGA-11" and report["previous_sha256"] == PREVIOUS,
            "bad provenance")
    require(encode(report["lift"]) == encode({n: check_lift(n) for n in UNEDITED}), "wrong lift")
    for args, row in zip(grid(), report["fixed"], strict=True):
        result = fixed(*args, stored=row)
        require(encode(row) == encode(result), "wrong fixed certificate")
        if 1 < args[2] < args[1] and "right" in row["proof"]:
            require(result["lower"] > result["balanced"][1], "unresolved gain in grid")
    pairs = [(n, b) for n in UNEDITED for b in ALLOWANCES]
    for args, row in zip(pairs, report["pooled"], strict=True):
        require(encode(row) == encode(pooled(*args, stored=row)), "wrong pooled certificate")
    for args, row in zip(EXAMPLES, report["reversals"], strict=True):
        require(encode(row) == encode(example_witness(args, row["proof"])), "wrong reversal")


def display(row):
    print("Balanced mean", format(float(F(row["balanced"][0])), ".10f"))
    print("Adaptive mean", format(float(F(row["lower"])), ".10f"))
    print("Certified width", float(F(row["upper"])-F(row["lower"])))
    if "right" in row["proof"]:
        print("Stopping parameter", float(policy_parameter(row["proof"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for key in ("check", "write", "replay", "query"):
        actions.add_argument("--"+key, action="store_true")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--bits", type=F, default=F(1, 2), help="total forward leakage")
    parser.add_argument("--family", choices=UNEDITED, default="direct")
    parser.add_argument("--radius", type=F)
    parser.add_argument("--pooled", action="store_true", help="matched 3-round TV case")
    args = parser.parse_args()
    if args.query:
        name, n, k, b = args.family, args.rounds, args.draws, args.bits
        try:
            inputs(n, k, b)
            check_lift(name)
            if args.pooled:
                if (n, k) != (3, 2) or b not in ALLOWANCES or args.radius not in (None, POOLED):
                    parser.error("pooled cases use 3 rounds, 2 draws, TV 23/512 and 1/4, 1/2 or 3/4 bit")
                row = pooled(name, b)
            else:
                r = RHO if args.radius is None else args.radius
                if not 0 <= r <= LIMIT:
                    parser.error("fixed TV outside [0, 3/64]")
                row = fixed(name, n, k, b, r)
        except ValueError as exc:
            parser.error(str(exc))
        display(row)
        return
    path = DIR/"receipt.json"
    if not args.replay:
        text = encode(run())
        if args.write:
            DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        require(path.read_text(encoding="utf-8") == text, "receipt mismatch")
    report = json.loads(path.read_text(encoding="utf-8"))
    verify_report(report)
    figure = DIR/"stopping.svg"
    if args.write:
        figure.write_text(chart(report), encoding="utf-8", newline="\n")
    require(figure.read_text(encoding="utf-8") == chart(report), "figure mismatch")
    print("Verified", len(report["fixed"]), "fixed games,", len(report["pooled"]),
          "pooled games and", len(report["reversals"]), "strict sign reversals.")
    for row in report["fixed"]:
        if row["name"] == "direct" and F(row["bits"]) == F(row["k"], 4):
            print(row["n"], row["k"], *(format(float(F(v)), ".10f")
                  for v in (row["balanced"][0], row["lower"])))


if __name__ == "__main__":
    main()
