"""Astra TGR-OMEGA-10. Sequential selection under cumulative adaptive leakage."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from omega_adaptive_chart import chart
from omega_allocation import Block, Schedule, account, certify, solve
from omega_bounds import require
from omega_leakage import SPECIAL
from omega_leakage_proof import GAMES, LIMIT, MACRO, prove
from omega_joint_face import face, verify_face
from omega_phase import encode
from omega_reference import compile_prior
from omega_transcript import adaptive_witness, check_adaptive
from omega_transfer import RADIUS

DIR = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-10"
PREVIOUS = "1e716179b8698255edccea596b9d89ce5183452bebd307dcbb5b4cceed5fe4e3"
SHIFT = F(7, 200)
DRAWS = (1, 2, 4, 8)
BUDGETS = (0, 1, 4, 20)


def balanced(n, k):
    require(type(n) is type(k) is int and 1 <= k <= n, "require 1 <= draws <= rounds")
    d, extra = divmod(n, k)
    return (d,)*(k-extra)+(d+1,)*extra


def partitions(n, k, minimum=1):
    if k == 1:
        if n >= minimum:
            yield (n,)
        return
    for head in range(minimum, n//k+1):
        for tail in partitions(n-head, k-1, head):
            yield (head,)+tail


def experiment(lengths, bits, pooled, radius=SHIFT, name=SPECIAL, layout="individual"):
    return Schedule([Block(name, radius, n, layout) for n in lengths], bits, pooled)


def spec(s):
    return dict(blocks=[(b.family, b.radius, b.length, b.layout) for b in s.blocks],
                bits=s.bits, pooled=s.pooled)


def witness(s):
    return dict(schedule=spec(s), **solve(s))


def verify_game(s, row):
    require(encode(row["schedule"]) == encode(spec(s)), "wrong schedule")
    lower, upper = certify(s, row["proof"])
    require((F(row["lower"]), F(row["upper"])) == (lower, upper), "incorrect gap")
    return lower, upper


def evaluate(lengths, bits, pooled, name=SPECIAL):
    """Bracket the first tie as a function of the common shift radius or pooled mean."""
    require(name in (SPECIAL, "direct_extend"), "no interior cutoff in this family")

    def at(r):
        return witness(experiment(lengths, bits, pooled, r, name))

    lo, hi = F(0), LIMIT
    end = at(hi)
    if end["lower"] == end["upper"] == 0:
        return [end]
    for _ in range(32):
        mid = (lo+hi)/2
        row = at(mid)
        if row["lower"] > 0:
            lo = mid
        elif row["upper"] < 0:
            hi = mid
        else:
            if row["lower"] == row["upper"] == 0:
                return [row]
            lo = max(lo, mid-F(1, 5*10**10))
            hi = min(hi, mid+F(1, 5*10**10))
            break
    return [at(lo), at(hi)]


def check_cutoff(points, lengths, bits, pooled, name=SPECIAL):
    radii = [F(item["schedule"]["blocks"][0][1]) for item in points]
    results = [verify_game(experiment(lengths, bits, pooled, r, name), item)
               for item, r in zip(points, radii)]
    if len(points) == 1:
        require(results == [(0, 0)], "inexact tie")
    else:
        require(len(points) == 2 and 0 < radii[1]-radii[0] < F(1, 10**10)
                and results[0][0] > 0 > results[1][1], "invalid TV threshold")


def grid():
    for name in GAMES:
        for layout in ("individual", "ring"):
            for pooled in (False, True):
                for k in DRAWS:
                    for bits in BUDGETS:
                        yield experiment(balanced(8, k), bits, pooled, SHIFT, name, layout)


def cuts():
    for pooled in (False, True):
        for k in DRAWS:
            yield balanced(8, k), 1, pooled
        yield balanced(8, 8), 8, pooled


def mixed(pooled):
    return Schedule([Block("direct_extend", RADIUS), Block(SPECIAL, F(3, 80)),
                     Block("direct_pm1", F(1, 52), layout="ring")], 1, pooled)


def comparisons():
    for pooled in (False, True):
        yield experiment((1,)*8, 8, pooled, F(1, 32))
        yield mixed(pooled)


def run():
    return dict(study="TGR-OMEGA-10", previous_sha256=PREVIOUS, prior=compile_prior(MACRO),
                samples=[witness(s) for s in grid()],
                balance=[witness(experiment(d, 2, p)) for p in (False, True)
                         for d in partitions(11, 4)],
                comparisons=[witness(s) for s in comparisons()],
                cutoffs=[evaluate(*args) for args in cuts()], adaptive=adaptive_witness(), joint=face())


def foundations():
    raw = (DIR.parent/"TGR-OMEGA-09/receipt.json").read_text(encoding="utf-8")
    require(sha256(raw.encode()).hexdigest() == PREVIOUS, "OMEGA-09 changed")
    for name, case in zip(GAMES, json.loads(raw)["cases"], strict=True):
        require(case["name"] == name and case["structure"] == json.loads(encode(prove(name))),
                "single-block proof mismatch")


def verify_report(data):
    """No allocation search, Gibbs fit or threshold bisection required."""
    foundations()
    require(data["study"] == "TGR-OMEGA-10" and data["previous_sha256"] == PREVIOUS
            and data["prior"] == json.loads(encode(compile_prior(MACRO))), "invalid provenance")
    for s, row in zip(grid(), data["samples"], strict=True):
        verify_game(s, row)
    schedules = [experiment(d, 2, p) for p in (False, True) for d in partitions(11, 4)]
    values = {}
    for s, row in zip(schedules, data["balance"], strict=True):
        values[s.pooled, tuple(b.length for b in s.blocks)] = verify_game(s, row)
    for pooled in (False, True):
        best = values[pooled, balanced(11, 4)][0]
        require(best > 0 > values[pooled, (1, 2, 3, 5)][1], "missing schedule reversal")
        require(all(best >= high for (flag, d), (_, high) in values.items()
                    if flag == pooled and d != balanced(11, 4)), "unverified schedule optimum")
    results = [verify_game(s, row) for s, row in zip(comparisons(), data["comparisons"], strict=True)]
    require(results[0][0] > 0 > results[2][1], "missing TV reversal")
    for args, points in zip(cuts(), data["cutoffs"], strict=True):
        check_cutoff(points, *args)
    example = data["adaptive"]
    checked = check_adaptive(example["proof"], example["games"])
    for key, result in checked.items():
        require(json.loads(encode(result)) == example[key], "invalid adaptive witness")
    for key, result in verify_face(data["joint"]["tickets"]).items():
        require(json.loads(encode(result)) == data["joint"][key], "invalid joint phase")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_mutually_exclusive_group(required=True)
    for name in ("write", "check", "replay", "query"):
        tasks.add_argument("--"+name, action="store_true")
    parser.add_argument("--family", choices=GAMES, default=SPECIAL)
    parser.add_argument("--layout", choices=("individual", "ring"), default="individual")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--draws", type=int)
    parser.add_argument("--lengths", help="comma-separated public replay block lengths")
    parser.add_argument("--radius", type=F, default=SHIFT, help="per-signal TV cap or pooled mean")
    parser.add_argument("--bits", type=F, default=F(1), help="total information allowance")
    parser.add_argument("--pooled", action="store_true", help="pool expected TV across all uses")
    parser.add_argument("--cutoff", action="store_true", help="bracket the first tie")
    args = parser.parse_args()
    if args.query:
        if args.lengths is not None and (args.rounds is not None or args.draws is not None):
            parser.error("use either --lengths or --rounds and --draws")
        n = 8 if args.rounds is None else args.rounds
        try:
            lengths = (balanced(n, n if args.draws is None else args.draws)
                       if args.lengths is None else tuple(map(int, args.lengths.split(","))))
            s = experiment(lengths, args.bits, args.pooled, args.radius, args.family, args.layout)
        except ValueError as exc:
            parser.error(str(exc))
        prove(args.family)
        row = solve(s)
        print("Block lengths", lengths, "total bits", s.bits, "pooled TV" if s.pooled else "fixed TV")
        print("Certified mean gap, rounded", format(float(row["lower"]), ".11f"))
        print("Certificate width", float(row["upper"]-row["lower"]))
        print("Length | blocks | bits per block (upper) | mean TV | mean gap")
        for b, count, ledger in zip(s.groups, s.counts, account(s, row["proof"]["channel"])):
            print(b.length, count, *(format(float(x), ".9f") for x in ledger))
        if args.cutoff:
            if args.layout == "ring" or args.family in ("direct", "specialist"):
                print("Positive throughout [0, 3/64].")
            elif args.family == "direct_pm1":
                print("Already negative at zero TV.")
            else:
                points = evaluate(lengths, args.bits, args.pooled, args.family)
                print("First tie", [str(x["schedule"]["blocks"][0][1]) for x in points])
        return
    path = DIR/"receipt.json"
    if not args.replay:
        text = encode(run())
        if args.write:
            DIR.mkdir(exist_ok=True, parents=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        require(path.read_text(encoding="utf-8") == text, "receipt mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    verify_report(data)
    figure = DIR/"replay.svg"
    if args.write:
        figure.write_text(chart(data), encoding="utf-8", newline="\n")
    require(figure.read_text(encoding="utf-8") == chart(data), "figure mismatch")
    print("Verified", len(data["samples"]), "grid games,", len(data["balance"]),
          "replay schedules,", len(data["cutoffs"]), "TV thresholds and the adaptive channel.")
    for args, points in zip(cuts(), data["cutoffs"]):
        r = [F(x["schedule"]["blocks"][0][1]) for x in points]
        print("Pooled" if args[2] else "Fixed", "draws", len(args[0]), "bits", args[1],
              "first tie", format(float(sum(r)/len(r)), ".10f"))


if __name__ == "__main__":
    main()
