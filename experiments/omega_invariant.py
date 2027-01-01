"""TGR-OMEGA-06. Multiplicity-invariant acquisition and exact transfer curves."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from omega_bounds import require, tv
from omega_grammar import TESTS, WORDS, choices
from omega_phase import deployment, encode, formula, mass_optimum, optimum, values
from omega_quotient import (TABLES, audit_subsets, groups, live_weights, pool, quotient,
                            semantic_code, semantic_weights, subset)
from omega_recode import Recoding, programs, selected
from omega_shift_curve import at, curve, shift_witness
from omega_transfer import FOLLOW, RADIUS

DIR = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-06"
PREVIOUS = "9c9100547ffdd0bab87bb15003e898f63c81ee6f797ec982de40d50c6c7a163b"
MODES = ("fixed", "coupled", "frozen")
INVENTORIES = {
    "baseline": ((0, 4), (0, 4)),
    "drop_short_macros": ((0, 4), (4,)),
    "add_short_primitives": ((-4, 0, 4), (0, 4)),
    "add_long_macros": ((0, 4), (0, 1, 2, 4)),
    "long_only": ((4,), (4,)),
    "full": ((-4, 0, 1, 2, 4), (0, 1, 2, 4)),
}


@lru_cache(None)
def workload(ratio):
    return values(choices("individual"), deployment((1,)*10+(ratio,)*5, FOLLOW))


def compare(weights, source):
    """All ties, with the source supplied independently from the selector."""
    require(len(set(source[:10])) == len(set(source[10:])) == 1, "nonuniform control")
    scores = workload(F(source[-1], source[0]))
    options = choices("individual")
    winners = mass_optimum(options, weights)
    a = min(winners, key=scores.get)
    b = max(optimum(options, 0), key=scores.get)
    return dict(optima=len(winners), omega=a.ids, primitive=b.ids, gap=scores[a]-scores[b])


def inventory_checks(live, book):
    trials = {}
    for name, (left, right) in INVENTORIES.items():
        entries = subset(live, left, right)
        weights = live_weights(groups(entries))
        q = quotient(entries, book)
        require(q == semantic_weights(book), "class prior drift")
        weights["quotient"] = q
        policies = {}
        for label, w in weights.items():
            policies[label] = dict(mass=sum(w), ratio=w[-1]/w[0], coupled=compare(w, w),
                                   fixed=compare(w, q))
        trials[name] = dict(primitive_offsets=left, macro_offsets=right, programs=len(entries),
                            policies=policies, quotient_on_raw=compare(q, weights["sum"]))
    return trials


def reference_controls(live, book):
    # One nibble per nonzero leaf, then zero to terminate. These are the
    # cycles decoded from the actual permutation tables.
    literal = []
    for table in TABLES:
        bits = ""
        i = table[0]
        while i:
            bits += f"{i:04b}"
            i = table[i]
        literal.append(bits+"0000")
    books = dict(direct=book, uniform=tuple(f"{i:04b}" for i in range(len(TABLES))),
                 cycle=tuple(literal))
    out = {}
    for name, code in books.items():
        w = quotient(live, code)
        out[name] = dict(code=code, mass=sum(w), ratio=w[-1]/w[0], coupled=compare(w, w),
                         fixed=compare(w, semantic_weights(book)))
    return out


def tv_extreme(lang):
    """Each event's optimal contrast is feasible since the entire box fits."""
    require(sum(lang.hi) <= lang.cap, "Kraft constraint active")
    best = None
    for p, m in product(range(11), range(6)):
        event = tuple(range(p))+tuple(range(10, 10+m))
        raw = tuple(x if i in event else y for i, (x, y) in enumerate(zip(lang.hi, lang.lo)))
        gain = sum((F(raw[i], sum(raw))-F(lang.lo[i], sum(lang.lo)) for i in event), F(0))
        if best is None or gain > best[0]:
            best = gain, event, raw
    gain, event, raw = best
    _, changes = lang.materialize(raw)
    require(tv(deployment(raw, FOLLOW), deployment(lang.lo, FOLLOW)) == gain, "TV mismatch")
    return dict(maximum=gain, shifts=changes, event=event)


def check_code(lang, shifts, live):
    raw = tuple(x << (lang.extend-d) for x, d in zip(lang.lo, shifts, strict=True))
    ref, changes = lang.materialize(raw)
    code = semantic_code(ref)
    require(changes == tuple(shifts), "length mismatch")
    require(quotient(live, code) == tuple(F(x, lang.cap) for x in raw), "compile mismatch")


def study(layout, h, a, b, live):
    lang = Recoding("direct", h, a, b)
    ratio = F(lang.lo[-1], lang.lo[0])
    low = ratio/2**(a+b)
    modes = {}
    checked = set()
    for mode in MODES:
        rows = curve(layout, lang, mode)
        for row in rows:
            if row["shifts"] not in checked:
                check_code(lang, row["shifts"], live)
                checked.add(row["shifts"])
        gap = at(rows, 0)
        if mode != "frozen" and (layout != "individual" or low > 1):
            expected = formula(layout, low, low if mode == "coupled" else ratio, FOLLOW)
            require(gap == expected, "closed margin mismatch")
        first = shift_witness(layout, lang, mode, rows, max(F(0), gap/2))
        require(first["shifted"] == min(gap, 0), "wrong first crossing")
        sample = shift_witness(layout, lang, mode, rows, RADIUS)
        modes[mode] = dict(gap=gap, first_nonpositive=first, at_radius=sample, frontier=rows)
    return dict(layout=layout, header=h, ratio=ratio, shorten=a, extend=b, least_ratio=low,
                length_vectors=(a+b+1)**len(WORDS), tv=tv_extreme(lang), comparisons=modes)


def boundary_tie(live):
    """The 4:1 individual case with ±1 bit can admit every curriculum."""
    lang = Recoding("direct", 1, 1, 1)
    equal = lang.hi[:10]+lang.lo[10:]
    tied = selected("individual", equal)
    require(len(tied) == len(choices("individual")), "expected complete tie")
    check_code(lang, lang.materialize(equal)[1], live)
    return dict(layout="individual", ratio=4, shorten=1, extend=1, tied=len(tied),
                shifts=lang.materialize(equal)[1])


def run():
    previous = (DIR.parent / "TGR-OMEGA-05/receipt.json").read_text(encoding="utf-8")
    require(sha256(previous.encode()).hexdigest() == PREVIOUS, "OMEGA-05 changed")
    live = pool()
    entries = tuple(live.values())
    book = semantic_code(programs("direct", 2))
    trials = inventory_checks(live, book)
    old_ratio = F(json.loads(previous)["controls"]["heterogeneous_ratio"])
    require(trials["drop_short_macros"]["policies"]["sum"]["ratio"] == old_ratio, "05 control")
    cases = [study(layout, h, a, b, entries) for layout, h, (a, b) in
             product(("individual", "ring"), (1, 2, 3), ((0, 0), (0, 1), (1, 1)))]
    inventory = [dict(word=w, offset=d, code=p.code, swaps=p.swaps) for (w, d), p in live.items()]
    return dict(study="TGR-OMEGA-06", previous_sha256=PREVIOUS, follow=FOLLOW, radius=RADIUS,
                vocabulary=WORDS, tables=TABLES, tasks=TESTS, live_pool=inventory,
                audit=audit_subsets(live, book), inventories=trials,
                references=reference_controls(entries, book), cases=cases, boundary=boundary_tie(entries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--write", action="store_true")
    parser.add_argument("--radius", type=F, default=RADIUS, help="exact query in [0,1] for all curves")
    args = parser.parse_args()
    require(0 <= args.radius <= 1, "invalid TV radius")
    result = run()
    path = DIR / "receipt.json"
    if args.write:
        DIR.mkdir(exist_ok=True, parents=True)
        path.write_text(encode(result), encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == encode(result), "receipt mismatch")
    print("Verified inventories", result["audit"]["inventories"])
    print("layout ratio shorten extend | worst gaps at TV", args.radius, *MODES)
    for case in result["cases"]:
        lang = Recoding("direct", case["header"], case["shorten"], case["extend"])
        samples = [shift_witness(case["layout"], lang, m,
                                 case["comparisons"][m]["frontier"], args.radius) for m in MODES]
        print(*(case[k] for k in ("layout", "ratio", "shorten", "extend")),
              *(x["shifted"] for x in samples))
    print("4:1 individual +/-1 boundary, tied winners", result["boundary"]["tied"])


if __name__ == "__main__":
    main()
