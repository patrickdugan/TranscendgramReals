"""TGR-OMEGA-04. Exact language sensitivity of compositional transfer, CPU only."""

import argparse
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

from omega_bounds import require, tv
from omega_grammar import TESTS, WORDS, choices, verify
from omega_phase import encode, formula, optimum
from omega_recode import Recoding, programs, reachable, selected
from omega_transfer import FOLLOW, RADIUS, certificate

DIR = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-04"
PREVIOUS = "61531b6c26928985b2a89b062d36e2a8bfbacd5f772a33d23964c1d195a79ebd"
CASES = (("individual", "scratch", 64), ("individual", "direct", 1),
         ("individual", "direct", 2), ("ring", "direct", 1),
         ("ring", "direct", 2), ("ring", "direct", 3))
MODES = ("fixed", "coupled", "frozen")


def length_count(lang):
    """Kraft-feasible program length assignments, ignoring codeword relabelings."""
    counts = {0: 1}
    for p in lang.original:
        base = lang.cap >> (len(p.code) + lang.extend)
        nxt = {}
        for used, count in counts.items():
            for shift in range(lang.shorten + lang.extend + 1):
                total = used + (base << shift)
                if total <= lang.cap:
                    nxt[total] = nxt.get(total, 0) + count
        counts = nxt
    return sum(counts.values())


def controls():
    small, large = (programs("scratch", k) for k in (1, 64))
    relabel = tuple(replace(p, code=p.code.translate(str.maketrans("01", "10"))) for p in large)
    pad = tuple(replace(p, code="01"+p.code) for p in large)
    old, new = verify(small), verify(large)
    require(verify(relabel) == new and verify(pad) == tuple(x/4 for x in new), "invariance")

    def shortest(source):
        return tuple(min(len(p.code) for p in source if p.word == w) for w in WORDS)

    require(shortest(small) == shortest(large), "shortest lengths changed")
    winners = [selected("individual", mass) for mass in (old, new)]
    require(set(winners[0]).isdisjoint(winners[1]), "alias control failed")
    p, q = (F(1, 3), F(2, 3)), (F(2, 3), F(1, 3))
    return dict(bit_complement=verify(relabel) == new, two_bit_pad=sum(verify(pad))/sum(new),
                shortest=shortest(small), macro_multiplier=new[-1]/old[-1],
                individual_winners=[len(xs) for xs in winners], tv_swapped_lengths_1_2=tv(p, q))


def study(layout, lang, modes):
    ratio = F(lang.lo[-1], lang.lo[0])
    low = ratio / 2**(lang.shorten+lang.extend)
    library = reachable(layout, lang)
    primary = set(optimum(choices(layout), 0))
    comparisons = {mode: certificate(layout, lang, mode) for mode in modes}
    if low > (1 if layout == "individual" else F(1, 2)):
        for mode, tau in (("fixed", ratio), ("coupled", low)):
            expected = formula(layout, low, tau, FOLLOW)
            if expected >= 0:
                require(comparisons[mode]["gap"] == expected, "closed form mismatch")
    return dict(layout=layout, family=lang.family, parameter=lang.parameter, ratio=ratio,
                shorten=lang.shorten, extend=lang.extend, least_ratio=low,
                programs=len(lang.original), length_vectors=length_count(lang),
                reachable=len(library), shared=len(primary.intersection(library)),
                comparisons=comparisons)


def collapse(layout, family, k, symmetric):
    """At the first failing allowance, construct an exact shared optimizer."""
    base = Recoding(family, k, 0, 0)
    ratio = F(base.lo[-1], base.lo[0])
    j = ratio.numerator.bit_length()-1
    require(ratio == 2**j, "power-of-two boundary required")
    d = j + int(layout == "ring")
    a = d//2 if symmetric else 0
    b = d-a
    lang = Recoding(family, k, b if symmetric else 0, b)
    units = tuple(x << (a+b) if i < 10 else x for i, x in enumerate(lang.lo))
    _, shifts = lang.materialize(units)
    omega = selected(layout, units)
    both = set(omega).intersection(optimum(choices(layout), 0))
    require(both, "no common optimizer")
    return dict(first_failure=b, shifts=shifts, kraft=F(sum(units), lang.cap),
                optima=len(omega), shared=len(both), witness=min(x.ids for x in both))


def run():
    previous = DIR.parent / "TGR-OMEGA-03/receipt.json"
    digest = sha256(previous.read_text(encoding="utf-8").encode()).hexdigest()
    require(digest == PREVIOUS, "OMEGA-03 receipt changed")
    rows, frontiers = [], []
    for layout, family, k in CASES:
        requested = {(0, 0): MODES, (0, 1): MODES, (1, 1): MODES}
        bounds = {}
        for name, symmetric in (("extension", False), ("symmetric", True)):
            case = collapse(layout, family, k, symmetric)
            h = case["first_failure"]-1
            key = (h if symmetric else 0, h)
            requested.setdefault(key, ("fixed", "coupled"))
            bounds[name] = dict(**case, last_safe=key)
        local = {}
        for key, modes in requested.items():
            row = study(layout, Recoding(family, k, *key), modes)
            local[key] = row
            rows.append(row)
        for case in bounds.values():
            safe = local[case["last_safe"]]
            require(not safe["shared"] and all(
                safe["comparisons"][mode]["at_radius"]["shifted"] > 0
                for mode in ("fixed", "coupled")), "unproven lower side of frontier")
        frontiers.append(dict(layout=layout, family=family, parameter=k, **bounds))
    rows.append(study("ring", Recoding("scratch", 48, 0, 1), MODES))
    return dict(study="TGR-OMEGA-04", previous_sha256=digest, follow=FOLLOW, radius=RADIUS,
                vocabulary=WORDS, tasks=TESTS, controls=controls(), cases=rows, frontiers=frontiers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--check", action="store_true")
    command.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = run()
    path = DIR / "receipt.json"
    if args.write:
        DIR.mkdir(exist_ok=True, parents=True)
        path.write_text(encode(report), encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == encode(report), "receipt mismatch")
    print("layout ratio shorten extend reachable shared | gap -> shifted at TV 1/64")
    for row in report["cases"]:
        print(*(row[key] for key in ("layout", "ratio", "shorten", "extend", "reachable", "shared")),
              *(f"{mode} {case['gap']} -> {case['at_radius']['shifted']}"
                for mode, case in row["comparisons"].items()))


if __name__ == "__main__":
    main()
