"""TGR-OMEGA-07. Reference minimax coverage and transfer. CPU, rational arithmetic."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from omega_bounds import require
from omega_decision import joint_prior, private_draw, report_game
from omega_grammar import TESTS, WORDS
from omega_phase import encode
from omega_reference import FAMILIES, center, compile_prior, lengths
from omega_transfer import FOLLOW, RADIUS

DIR = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-07"
PREVIOUS = "7df2a71fb0f84979cd9aff9bd072a1c8f1ec30191051d94f0bb3e54647121975"


def assess(family):
    c = center(family)
    shifted = center(family, RADIUS)
    require(shifted["error"] == c["error"]+RADIUS and shifted["prior"] == c["prior"],
            "coverage center changed at sample radius")
    q = joint_prior(family, c)
    priors = dict(center=c["prior"], joint=q["prior"])
    games = {layout: report_game(family, layout, priors) for layout in ("individual", "ring")}
    return dict(name=family.name, headers=family.headers, shorten=family.shorten,
                extend=family.extend, center={**c, **compile_prior(c["prior"])},
                shifted_center=shifted,
                joint=q, games=games)


def evaluate(policy, radius):
    require(type(radius) in (F, int) and 0 <= radius <= 1, "bad radius")
    line = next(r for r in policy["curve"] if F(r["end"]) >= radius)
    return F(line["slope"])*radius+F(line["intercept"])


def pooling_example(previous, reports):
    """OMEGA-06 frozen comparators give the exact unpooled single-language value."""
    from omega_ambiguity import active
    from omega_decision import game, witness

    family = next(f for f in FAMILIES if f.name == "specialist_pm1")
    report = next(x for x in reports if x["name"] == family.name)
    rho = F(1, 4)
    single = {}
    for case in previous["cases"]:
        if (case["layout"] == "individual" and case["header"] in family.headers and
                case["shorten"] == case["extend"] == 1):
            rows = case["comparisons"]["frozen"]["frontier"]
            single[case["header"]] = min(max(F(-1), F(r["gap"])-2*rho, -F(r["loss"])-rho)
                                         for r in rows)
    require(set(single) == set(family.headers), "missing single-language controls")
    _, _, policies = game(family, "individual", {"center": report["center"]["prior"]})
    rows = policies["center"]
    example = witness(family, "individual", rows, rho)
    require(active(rows, rho).value(rho) < min(single.values()), "mixture not strictly worse")
    return dict(family=family.name, radius=rho, unpooled=sorted(single.items()), pooled=example)


def run():
    raw = (DIR.parent / "TGR-OMEGA-06/receipt.json").read_text(encoding="utf-8")
    require(sha256(raw.encode()).hexdigest() == PREVIOUS, "OMEGA-06 changed")
    previous = json.loads(raw)
    require(previous["tasks"] == list(map(list, TESTS)) and F(previous["follow"]) == FOLLOW,
            "different task family")
    reports = [assess(f) for f in FAMILIES]
    special = next(f for f in FAMILIES if f.name == "specialist_pm1")
    return dict(study="TGR-OMEGA-07", previous_sha256=PREVIOUS, tasks=TESTS, vocabulary=WORDS,
                follow=FOLLOW, radius=RADIUS, lengths=[(h, lengths(h)) for h in range(-1, 4)],
                families=reports, pooling=pooling_example(previous, reports),
                private=private_draw(special))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    parser.add_argument("--radius", type=F, default=RADIUS, help="rational TV query in [0,1]")
    args = parser.parse_args()
    require(0 <= args.radius <= 1, "radius must be in [0,1]")
    report = run()
    path = DIR / "receipt.json"
    if args.write:
        DIR.mkdir(exist_ok=True, parents=True)
        path.write_text(encode(report), encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == encode(report), "receipt mismatch")
    print("family, center error, layout | center gap, deterministic minimax gap at TV", args.radius)
    for row in report["families"]:
        for layout, game in row["games"].items():
            v = [evaluate(game["policies"][key], args.radius) for key in ("center", "minimax")]
            require(v[1] == evaluate(game["policies"]["joint"], args.radius), "joint mismatch")
            print(row["name"], row["center"]["error"], layout, *v)
    print("Private draw first nonpositive TV", report["private"]["first_nonpositive"])


if __name__ == "__main__":
    main()
