"""Astra TGR-OMEGA-12. One sampled private outcome, no deployment feedback."""

import argparse
from dataclasses import asdict
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from omega_bounds import require
from omega_noise_fit import propose
from omega_noise_game import Game, LIMIT, UNEDITED, achieved, verify_tasks
from omega_noise_phase import transition
from omega_noise_upper import cover
from omega_phase import encode
from omega_refresh import DIR as PRIOR_DIR, baseline
from omega_refresh import previous as earlier

DIR = PRIOR_DIR.parent/"TGR-OMEGA-12"
PRIOR = "6750101d4970a04c233b7c96aea972eae92aa1cb2b83bf4f1e4caa3dc2717d55"
R = F(1, 32)
NOISE = (F(0), F(1, 20), F(1, 10), F(1, 4), F(2, 5))
GRID = (F(0), F(1, 10), F(1, 4), F(1, 2))
SLACK = F(1, 10**10)


def phases():
    for name in UNEDITED:
        for radius in (R, LIMIT):
            for flip in NOISE:
                yield Game(name, 4, radius, flip)


def games():
    for name in UNEDITED:
        for e in GRID:
            for b in (F(1, 16), F(1, 8), F(3, 16), F(1, 2)):
                yield Game(name, 4, R, e), b
            yield Game(name, 3, R, e), F(1, 2)
            yield Game(name, 3, LIMIT, e, F(1, 8)), F(1, 2)
            yield Game(name, 4, LIMIT, e, F(1, 64)), F(1, 4)
        yield Game(name, 4, R, F(1, 20)), F(1, 8)
        yield Game(name, 4, R, F(1, 4)), F(1, 40)


def arcs(g):
    if g.n != 3 or not g.idle:
        return (None,)
    if g.flip == F(1, 2):
        # The two type-conditional duration laws coincide. Interpolate the channels.
        return ((F(0), F(0)), (F(1), F(1)))
    return tuple((F(i, 4), F(i+1, 4)) for i in range(4))


def certify(g, bits, stored=None):
    require(0 < bits < F(3, 2), "use the endpoint theorem outside the interior sweep")
    verify_tasks(g.name)
    old = baseline(g.name, g.n, 2, bits, g.mean, bool(g.idle), stored)
    if stored is None:
        proof = propose(g, bits)
        if (not proof["extra"] and not proof["base"]) or (
                g.floor+g.radius*achieved(g, bits, proof)/g.n <= old["balanced"][1]):
            proof = dict(base=F(0), extra=F(0))
    else:
        proof = stored["policy"]
    if "x" in proof:
        s = achieved(g, bits, proof)
        require(g.floor+g.radius*s/g.n > old["balanced"][1], "unverified strict gain")
    else:
        require(F(proof["base"]) == F(proof["extra"]) == 0, "wrong balanced policy")
        s = (old["balanced"][0]-g.floor)*g.n/g.radius
    lower, upper = (g.floor+g.radius*v/g.n for v in (s, s+SLACK))
    require(old["balanced"][0] <= upper and 0 < upper-lower < F(1, 10**11),
            "bounds do not close")
    require(s > 0, "use the saturation formula")
    grids = arcs(g)
    meshes = [None]*len(grids) if stored is None else stored["meshes"]
    if stored is not None:
        require(all(mesh is not None for mesh in meshes), "missing price proof")
    results = [cover(g, bits, s+SLACK, supplied=mesh, arc=arc)
               for arc, mesh in zip(grids, meshes, strict=True)]
    return dict(game=asdict(g), mean=g.mean, bits=bits, lower=lower, upper=upper,
                policy=proof, meshes=results, **old)


def run(stored=None):
    raw = (PRIOR_DIR/"receipt.json").read_text(encoding="utf-8")
    require(sha256(raw.encode()).hexdigest() == PRIOR, "changed OMEGA-11 receipt")
    earlier()
    chart, values = list(phases()), list(games())
    if stored is not None:
        require(len(stored["phases"]) == len(chart) and len(stored["games"]) == len(values),
                "incomplete grid")
    cuts = [dict(game=asdict(g), **transition(g, None if stored is None else stored["phases"][i]))
            for i, g in enumerate(chart)]
    cases = [certify(g, b, None if stored is None else stored["games"][i])
             for i, (g, b) in enumerate(values)]
    for (g, b), row in zip(values, cases, strict=True):
        if g.n == 4 and not g.idle and g in chart:
            l, h = cuts[chart.index(g)]["bits"]
            require((b < l and row["lower"] > row["balanced"][1]) or
                    (b > h and row["lower"] == row["balanced"][0]), "phase disagreement")
    result = dict(study="TGR-OMEGA-12", previous_sha256=PRIOR, phases=cuts, games=cases,
                  nominal={n: verify_tasks(n) for n in UNEDITED})
    if stored is not None:
        require(encode(stored) == encode(result), "changed certificate")
    return result


def display(row):
    print("Balanced", *(format(float(F(v)), ".12f") for v in row["balanced"]))
    print("Binary feedback", *(format(float(F(row[v])), ".12f") for v in ("lower", "upper")))
    print("Keep probability after any failure", float(F(row["policy"]["base"])))
    print("Keep probability after all passes",
          float(F(row["policy"]["base"])+F(row["policy"]["extra"])))


def main():
    from omega_noise_chart import chart
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for key in ("check", "replay", "write", "query", "threshold"):
        group.add_argument("--"+key, action="store_true")
    parser.add_argument("--family", choices=UNEDITED, default="direct")
    parser.add_argument("--rounds", type=int, choices=(3, 4), default=4)
    parser.add_argument("--bits", type=F, default=F(1, 8))
    parser.add_argument("--flip", type=F, default=F(0))
    parser.add_argument("--radius", type=F)
    parser.add_argument("--pooled", action="store_true")
    args = parser.parse_args()
    if args.threshold or args.query:
        try:
            n = args.rounds
            r = (LIMIT if args.pooled else R) if args.radius is None else args.radius
            idle = (F(1, 8) if n == 3 else F(1, 64)) if args.pooled else F(0)
            g = Game(args.family, n, r, args.flip, idle)
            verify_tasks(g.name)
            if args.threshold:
                print("Critical bits", *(float(x) for x in transition(g)["bits"]))
            else:
                display(certify(g, args.bits))
        except (ValueError, ArithmeticError) as exc:
            parser.error(f"no certificate for these parameters ({exc})")
        return
    path, svg = DIR/"receipt.json", DIR/"phase.svg"
    if not args.replay:
        report = run()
        if args.write:
            DIR.mkdir(exist_ok=True, parents=True)
            path.write_text(encode(report), encoding="utf-8", newline="\n")
            svg.write_text(chart(report), encoding="utf-8", newline="\n")
        require(path.read_text(encoding="utf-8") == encode(report), "regeneration mismatch")
    result = run(json.loads(path.read_text(encoding="utf-8")))
    require(svg.read_text(encoding="utf-8") == chart(result), "figure mismatch")
    print("Verified", len(result["phases"]), "boundaries and", len(result["games"]), "games.")
    display(result["games"][1])


if __name__ == "__main__":
    main()
