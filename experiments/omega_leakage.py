"""Astra TGR-OMEGA-09. Adversarial information leakage, CPU and standard library."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from omega_bounds import require
from omega_disclosure import select
from omega_leakage_chart import chart
from omega_leakage_proof import GAMES, LIMIT, MACRO, RING, actions, prove, spectra
from omega_phase import encode
from omega_rate import certify, distribution, log2_bounds, solve
from omega_reference import compile_prior
from omega_transfer import RADIUS

DIR = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-09"
PREVIOUS = "e9b2b487925b52fdf15e44b6136016cb77a435f649250bba369440c40131fdcb"
SPECIAL = "specialist_pm1"
BITS = (F(0), F(1, 32), F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(1), F(3, 2),
        F(2), F(9, 4), F(5, 2))
RADII = (F(0), RADIUS, F(1, 32), F(7, 200), F(3, 80), LIMIT)


def draw(layout, rng):
    """Draw using one fixed semantic prefix prior on either layout."""
    require(layout in ("individual", "ring"), "unknown layout")
    blocks = actions(layout)
    mix = [int(all(a.macros == 4 for a in row)) if layout == "individual"
           else int(row[0].ids == (0, 6, 8)) for row in blocks]
    return select(layout, mix, rng, MACRO)


def game(name, rho, bits):
    return dict(radius=rho, **solve(spectra(name, rho), bits))


def cutoff(name, bits):
    """Bracket the first tie, checking both signs with feasible certificates."""
    require(name in (SPECIAL, "direct_extend"), "no interior transition in this family")
    lo, hi = F(0), LIMIT
    if bits == 0 or bits >= log2_bounds(F(5))[1]:
        rho = LIMIT if not bits else (F(1, 52) if name == SPECIAL else F(3, 88))
        same = game(name, rho, bits)
        require(same["lower"] == same["upper"] == 0, "bad exact tie")
        return [same]
    for _ in range(36):
        mid = (lo+hi)/2
        r = game(name, mid, bits)
        if r["lower"] > 0:
            lo = mid
        elif r["upper"] < 0:
            hi = mid
        else:
            # Every posterior optimum declines at least one unit per unit
            # of TV, by the nonnegative clipping thresholds in the proof.
            lo, hi = max(lo, mid-F(1, 10**11)), min(hi, mid+F(1, 10**11))
            break
    return [game(name, lo, bits), game(name, hi, bits)]


def phase():
    """Isolate the nontrivial partition crossing at rho=1/64 with integer powers."""
    rows = spectra(SPECIAL, RADIUS)
    powers = ((182, 182, 182, 247, 247), (30, 570, 570, 635, 635))
    require(tuple(tuple(4160*x for x in row) for row in rows) == powers, "wrong polynomial")

    def polynomial(x):
        return 1-3*x**152-2*x**217+2*x**540+2*x**605

    lo, hi = F(0), F(1023, 1024)
    for _ in range(58):
        mid = (lo+hi)/2
        if polynomial(mid) > 0:
            lo = mid
        else:
            hi = mid
    require(polynomial(lo) > 0 > polynomial(hi), "root not isolated")
    intervals = []
    scale = 10**22
    for row in powers:
        lower = [F(int(scale*lo**n), scale) for n in row]
        upper = [F(int(scale*hi**n)+1, scale) for n in row]
        left = right = F(0)
        for a, b in zip(lower, upper):
            p, q = a/sum(upper), b/sum(lower)
            ends = (log2_bounds(5*p)[0], log2_bounds(5*q)[1])
            terms = [x*y for x in (p, q) for y in ends]
            left += min(terms)
            right += max(terms)
        require(0 < right-left < F(1, 10**12), "phase enclosure too wide")
        intervals.append((left, right))
    require(intervals[0][1] < intervals[1][0], "wrong transition order")
    return dict(root=(lo, hi), information=intervals)


def comparisons():
    """Use monotonicity to enclose a nonrational MI allowance exactly."""
    lo, hi = log2_bounds(F(5, 3))
    return [dict(radius=r, sample=F(3, 40)-2*r, at_low=game(SPECIAL, r, lo),
                 at_high=game(SPECIAL, r, hi)) for r in (RADIUS, F(7, 200))]


def old_cases():
    raw = (DIR.parent/"TGR-OMEGA-08/receipt.json").read_text(encoding="utf-8")
    require(sha256(raw.encode()).hexdigest() == PREVIOUS, "OMEGA-08 changed")
    return {(x["family"], x["layout"]): x for x in json.loads(raw)["cases"]}


def run():
    cases = []
    for name in GAMES:
        cases.append(dict(name=name, structure=prove(name),
                          samples=[game(name, rho, b) for rho in RADII for b in BITS],
                          boundaries=[cutoff(name, b) for b in BITS]
                          if name in (SPECIAL, "direct_extend") else []))
    return dict(study="TGR-OMEGA-09", previous_sha256=PREVIOUS, prior=compile_prior(MACRO),
                cases=cases, comparison=comparisons(), phase=phase())


def replay(name, row, rho, bits):
    require((F(row["radius"]), F(row["bits"])) == (rho, bits), "wrong parameters")
    bounds = certify(spectra(name, rho), bits, row["proof"])
    require(bounds == (F(row["lower"]), F(row["upper"])), "incorrect guarantee")
    return bounds


def verify_report(data):
    """Verify stored strategies without bisection on the Gibbs slope or TV radius."""
    previous = old_cases()
    require(data["study"] == "TGR-OMEGA-09" and data["previous_sha256"] == PREVIOUS,
            "wrong provenance")
    require(data["prior"] == json.loads(encode(compile_prior(MACRO))), "bad prior")
    for name, case in zip(GAMES, data["cases"], strict=True):
        require(case["name"] == name and case["structure"] == json.loads(encode(prove(name))),
                "invalid posterior or action certificate")
        expected = [(rho, b) for rho in RADII for b in BITS]
        for row, (rho, b) in zip(case["samples"], expected, strict=True):
            low, high = replay(name, row, rho, b)
            if rho == RADIUS and b in (BITS[0], BITS[-1]):
                j = 0 if not b else -1
                prev = previous[name, "individual"]["samples"][j]
                require(low == high == F(prev["value"]), "individual endpoint mismatch")
                prev = previous[name, "ring"]["samples"][j]
                require(RING[name]-2*rho == F(prev["value"]), "ring endpoint mismatch")
        grid = BITS if name in (SPECIAL, "direct_extend") else ()
        for points, b in zip(case["boundaries"], grid, strict=True):
            radii = [F(p["radius"]) for p in points]
            bounds = [replay(name, p, r, b) for p, r in zip(points, radii)]
            if len(bounds) == 1:
                require(bounds == [(0, 0)], "inexact tie")
            else:
                require(len(bounds) == 2 and 0 < radii[1]-radii[0] < F(1, 10**10)
                        and bounds[0][0] > 0 > bounds[1][1], "invalid sign bracket")
    require(data["phase"] == json.loads(encode(phase())), "bad phase")
    for comp, rho in zip(data["comparison"], (RADIUS, F(7, 200)), strict=True):
        lo, hi = log2_bounds(F(5, 3))
        low = replay(SPECIAL, comp["at_high"], rho, hi)[0]
        high = replay(SPECIAL, comp["at_low"], rho, lo)[1]
        require(F(comp["radius"]) == rho and F(comp["sample"]) == F(3, 40)-2*rho > high
                and 0 <= high-low < F(1, 10**12), "invalid comparison")
        if rho == F(7, 200):
            require(high < 0 < F(comp["sample"]), "no reversal")


def show(row):
    print("TV", row["radius"], "bits", row["bits"])
    print("Certified lower", row["lower"])
    print("Certified upper", row["upper"])
    print("Gap (rounded)", format(float(row["lower"]), ".12f"))
    for item in row["proof"]["channel"]:
        p = distribution(item["tickets"])
        print("Mode", item["mode"], "weight", float(item["weight"]),
              "posterior", [round(float(v), 9) for v in p])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    for key in ("write", "check", "replay", "query"):
        task.add_argument("--"+key, action="store_true")
    parser.add_argument("--family", choices=GAMES, default=SPECIAL)
    parser.add_argument("--layout", choices=("individual", "ring"), default="individual")
    parser.add_argument("--bits", type=F, default=F(1))
    parser.add_argument("--radius", type=F, default=RADIUS)
    parser.add_argument("--cutoff", action="store_true", help="also bracket the first tie")
    args = parser.parse_args()
    if args.query:
        if args.bits < 0 or not 0 <= args.radius <= LIMIT:
            parser.error("require nonnegative bits and TV between 0 and 3/64")
        prove(args.family)
        if args.layout == "ring":
            print("Choose (0, 6, 8). Exact gap", RING[args.family]-2*args.radius)
            if args.cutoff:
                print("Positive throughout [0, 3/64].")
            return
        print("Omit one macro uniformly.")
        show(game(args.family, args.radius, args.bits))
        if args.cutoff:
            if args.family in (SPECIAL, "direct_extend"):
                print("First tie", [str(r["radius"]) for r in cutoff(args.family, args.bits)])
            elif args.family == "direct_pm1":
                print("Already negative at TV zero.")
            else:
                print("Positive throughout [0, 3/64].")
        return
    path = DIR/"receipt.json"
    if not args.replay:
        text = encode(run())
        if args.write:
            DIR.mkdir(exist_ok=True, parents=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        require(text == path.read_text(encoding="utf-8"), "receipt mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    verify_report(data)
    figure = DIR/"first-tie.svg"
    if args.write:
        figure.write_text(chart(data), encoding="utf-8", newline="\n")
    require(figure.read_text(encoding="utf-8") == chart(data), "figure mismatch")
    print("Certified 330 games, 22 first ties, 5 ring curves and the information transition.")
    for case in data["cases"]:
        print(case["name"], "at 1/64",
              *(format(float(F(r["lower"])), ".8f") for r in case["samples"]
                if F(r["radius"]) == RADIUS))


if __name__ == "__main__":
    main()
