"""TGR-OMEGA-05. Equivalent implementations, code lengths and held-out transfer."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from omega_aliases import Aliases, exact_tv, trace, vector_count
from omega_bounds import require
from omega_edit_budget import constrained, signatures
from omega_grammar import Program, TESTS, WORDS, choices, verify
from omega_phase import deployment, encode, formula, optimum, signs, values
from omega_recode import programs, reachable, selected
from omega_transfer import FOLLOW, RADIUS, certificate, transport

DIR = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-05"
PREVIOUS = "099cbbaf5ca516b05d02ffff63a94df7a2fd2c19761f2ea31b6103991dba6f5d"
MODES = ("fixed", "coupled", "frozen")
MAIN = (("individual", 8), ("ring", 16))
COUNTS = ((2, 2), (2, 4), (1, 2), (1, 4))
EXTRA = (
    ("individual", 4, 1, 4, 0), ("ring", 4, 1, 4, 0),
    ("individual", 8, 1, 5, 0), ("individual", 8, 1, 6, 0),
    ("individual", 16, 1, 3, 1), ("individual", 32, 1, 4, 1),
    ("ring", 8, 1, 2, 1), ("ring", 8, 1, 3, 1),
)


def original_grammar():
    """Literal single insertion and plan deletions with no recoding whatsoever."""
    old = programs("scratch", 64)
    m = verify(old)
    options = choices("individual")
    primary = optimum(options, 0)

    def describe(source):
        weights = verify(source)
        winners = selected("individual", weights)
        row = dict(programs=len(source), kraft=sum(weights), optima=len(winners))
        for mode, law in (("fixed", m), ("coupled", weights)):
            p = deployment(law, FOLLOW)
            scores = values(options, p)
            a = min(winners, key=scores.get)
            b = max(primary, key=scores.get)
            gap = scores[a]-scores[b]
            sample = transport(p, signs(a, b), RADIUS)
            require(sample["shifted"] == gap-2*RADIUS, "inexact shift")
            row[mode] = dict(gap=gap, omega=a.ids, primitive=b.ids, at_radius=sample)
        return row

    def remove(counts):
        source = tuple(p for p in old if len(p.word) == 1 or
                       int(p.code[-6:], 2) < counts[p.word[0]-1])
        return dict(remaining=counts, **describe(source))

    # With <=63 deletions, four macros strictly outrank every primitive.
    # The minimum top-four count at total s is ceil(4s/5).
    best, total = min((F(9*((4*s+4)//5)-16*96, 16*(320+s)), s)
                      for s in range(257, 321))
    safe = remove([total//5 + int(i < total % 5) for i in range(5)])
    require(safe["coupled"]["gap"] == best > 2*RADIUS, "deletion frontier")
    failure = remove([64, 64, 64, 32, 32])
    new = Program("01010", WORDS[0], trace(WORDS[0], 1))
    addition = dict(code=new.code, swaps=new.swaps, **describe(old+(new,)))
    for row in (failure, addition):
        require(all(row[mode]["gap"] < 0 for mode in ("fixed", "coupled")), "no reversal")
    return dict(original=describe(old), add_one=addition, delete_up_to_63=safe,
                delete_64=failure)


def controls():
    # Replace a direct code by both of its children using distinct verified plans.
    base = programs("direct", 2)
    children = tuple(Program(p.code+str(i), p.word, trace(p.word, i))
                     for p in base for i in (0, 1))
    require(verify(children) == verify(base), "mass-preserving split")
    # Outside the equal-length assumption, the deleted plan can dominate its class.
    lang = Aliases(8, 1, 2, 0, 4)
    all_plans, _ = lang.build(((0, 4),)*15)
    survivors = tuple(p for p in all_plans if len(p.word) == 1 or len(p.code) == 9)
    weights = verify(survivors)
    ratio = weights[-1]/weights[0]
    require(ratio == F(8, 17), "heterogeneous deletion")
    winners = selected("individual", weights)
    require(set(winners) == set(optimum(choices("individual"), 0)), "unexpected winners")
    return dict(split_raw_mass=sum(verify(children)), split_classes=len(WORDS),
                spread_bits=4, heterogeneous_ratio=ratio, primitive_winners=len(winners))


def study(layout, lang):
    # Two implementations per class recover the actual direct code masses.
    _, initial = lang.build(((0, 0),)*len(WORDS))
    require(initial == lang.original, "original units")
    expected = verify(programs("direct", lang.ratio.bit_length()-2))
    require(tuple(F(x, lang.cap) for x in initial) == expected, "baseline changed")
    library = reachable(layout, lang)
    common = set(library).intersection(optimum(choices(layout), 0))
    comparisons = {}
    r = lang.ratio/lang.distortion
    for mode in MODES:
        c = certificate(layout, lang, mode)
        for record in (c, c["at_radius"]):
            record["edits"] = record.pop("shifts")
        if not common and mode != "frozen":
            tau = lang.ratio if mode == "fixed" else r
            expected = formula(layout, r, tau, FOLLOW)
            if expected >= 0:
                require(c["gap"] == expected, "phase mismatch")
        comparisons[mode] = c
    return dict(layout=layout, ratio=lang.ratio, low=lang.low, high=lang.high,
                shorten=lang.shorten, extend=lang.extend, distortion=lang.distortion,
                least_ratio=r, mass_vectors=vector_count(lang), tv=exact_tv(lang),
                reachable=len(library), shared=len(common), comparisons=comparisons)


def mean_control(layout, ratio, h):
    """Mean per implementation, rescaled by the original class count.

    Every class mean is inside the pure recoding box. Check a constructive
    endpoint with modified counts against the corresponding analytic bound.
    """
    lang = Aliases(ratio, 1, 4, h, h)
    edits = ((-h,)*4,)*10 + ((h,),)*5
    _, raw = lang.build(edits)
    means = tuple(F(2*x, len(ds)) for x, ds in zip(raw, edits))
    r = F(ratio, 2**(2*h))
    require(means[-1]/means[0] == r, "mean ratio")
    p = deployment(means, FOLLOW)
    options = choices(layout)
    scores = values(options, p)
    a = min(selected(layout, means), key=scores.get)
    b = max(optimum(options, 0), key=scores.get)
    gap = scores[a]-scores[b]
    require(gap == formula(layout, r, r, FOLLOW), "wrong paired endpoint")
    sample = transport(p, signs(a, b), RADIUS)
    require(sample["shifted"] == gap-2*RADIUS, "mean transport")
    return dict(layout=layout, ratio=ratio, bits=h, edits=edits, omega=a.ids,
                primitive=b.ids, gap=gap, first_nonpositive=gap/2, at_radius=sample)


def run():
    previous = (DIR.parent / "TGR-OMEGA-04/receipt.json").read_text(encoding="utf-8")
    require(sha256(previous.encode()).hexdigest() == PREVIOUS, "OMEGA-04 changed")
    prior = json.loads(previous)["cases"]
    rows, controls_mean = [], []
    for (layout, ratio), h in product(MAIN, (0, 1)):
        control = mean_control(layout, ratio, h)
        controls_mean.append(control)
        for low, high in COUNTS:
            row = study(layout, Aliases(ratio, low, high, h, h))
            if low == high == 2:
                match = next(c for c in prior if c["layout"] == layout and
                             c["ratio"] == str(ratio) and c["shorten"] == c["extend"] == h)
                for mode, c in row["comparisons"].items():
                    old = match["comparisons"][mode]
                    require(c["gap"] == F(old["gap"]) and
                            c["at_radius"]["shifted"] == F(old["at_radius"]["shifted"]),
                            "OMEGA-04 regression")
                require(row["comparisons"]["coupled"]["gap"] == control["gap"], "mean mismatch")
            rows.append(row)
    for layout, ratio, low, high, h in EXTRA:
        rows.append(study(layout, Aliases(ratio, low, high, h, h)))
    fronts = []
    for low, high, unique, limit in ((1, 4, False, 3), (1, 4, True, 3),
                                     (2, 4, False, 2), (1, 2, False, 2)):
        lang = Aliases(8, low, high, 1, 1)
        cases = [constrained(lang, e, unique) for e in range(limit+1)]
        first = next(x["budget"] for x in cases if x["gap"] <= 0)
        require(all(x["at_radius"]["shifted"] > 0 for x in cases[:first]), "earlier TV crossing")
        fronts.append(dict(low=low, high=high, unique=unique, first_failure=first, cases=cases))
    return dict(study="TGR-OMEGA-05", previous_sha256=PREVIOUS, follow=FOLLOW,
                radius=RADIUS, vocabulary=WORDS, tasks=TESTS, original=original_grammar(),
                controls=controls(), mean=controls_mean, cases=rows,
                edit_budget=dict(layout="individual", ratio=8, shorten=1, extend=1,
                                 signatures=len(signatures()), frontiers=fronts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = run()
    path = DIR / "receipt.json"
    if args.write:
        DIR.mkdir(exist_ok=True, parents=True)
        path.write_text(encode(report), encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == encode(report), "receipt mismatch")
    print("layout ratio low high bits r | fixed coupled frozen | coupled after TV 1/64 | max TV")
    for row in report["cases"]:
        comp = row["comparisons"]
        print(*(row[k] for k in ("layout", "ratio", "low", "high", "shorten", "least_ratio")),
              *(comp[m]["gap"] for m in MODES), comp["coupled"]["at_radius"]["shifted"],
              row["tv"]["maximum"])
    for front in report["edit_budget"]["frontiers"]:
        print("Counts", front["low"], front["high"], "unique", front["unique"],
              "first failure", front["first_failure"])


if __name__ == "__main__":
    main()
