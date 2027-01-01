"""TGR-OMEGA-08. Randomized semantic selectors under partial disclosure."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import comb
from pathlib import Path

from omega_bounds import rational, require
from omega_disclosure import frontier
from omega_phase import encode
from omega_recode import selected
from omega_reference import FAMILIES, compile_prior
from omega_signal_check import replay
from omega_signal_game import actions, disclosure, signals
from omega_transfer import FOLLOW, RADIUS

DIR = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-08"
PREVIOUS = "b1370b2f66055195ec3e64879afc1f32053d730cd95ef5b0301c1d77f57aa987"
SPECIAL = next(f for f in FAMILIES if f.name == "specialist_pm1")
LIMIT = F(3, 64)
KINK = F(3, 80)
MACRO = (2, 1, 1, 1, 1)*2+(3,)*5


def fixed_prior(family, layout):
    """One prior supports every certified policy in this layout and family."""
    if family.name == "broad" and layout == "individual":
        return (1,)*15
    if family.name.startswith("broad"):
        return (2,)*10+(1,)*5
    return MACRO


def sparse(mix):
    return [(i, x) for i, x in enumerate(mix) if x]


def specialist(weights, rho):
    """Exact specialist ±1 individual game for any independent sample size law."""
    w = tuple(map(rational, weights))
    rho = rational(rho)
    require(len(w) == 5 and min(w) >= 0 and sum(w) == 1 and 0 <= rho <= LIMIT,
            "bad sample-size law or radius beyond certified interval")
    gap = (1-w[4])*F(3, 40)+w[4]*F(1, 26)
    slope = w[0]*F(8, 5)+w[1]*F(7, 4)+2*sum(w[2:])
    cutoff = gap/slope
    if cutoff > KINK:
        cutoff = (gap-w[2]/80)/(slope-w[2]/3)
    return gap-slope*rho+w[2]*max(F(0), rho-KINK)/3, cutoff


class Ledger:
    """Deduplicate reusable responses for representative signals."""
    def __init__(self):
        self.ids = {}
        self.proofs = []

    def plan(self, plan):
        out = []
        for _, proof in plan:
            key = json.dumps(proof, default=str, sort_keys=True)
            if key not in self.ids:
                self.ids[key] = len(self.proofs)
                self.proofs.append(proof)
            out.append(self.ids[key])
        return out

    def result(self, solved):
        return dict(value=solved["value"], policy=sparse(solved["mix"]),
                    lower=self.plan(solved["proof"]),
                    upper=[(p, self.plan(row)) for p, row in solved["dual"]],
                    hidden=solved["hidden"], public=solved["public"])


def study(layout, family, ledger, previous):
    blocks = actions(layout)
    n = len(blocks[0][0].ids)
    rows = [disclosure(layout, k, family, RADIUS) for k in range(n+1)]
    old = previous["games"][layout]["policies"]["minimax"]
    require(rows[-1]["value"] == F(old["sample"]["shifted"]), "public regression")
    require(all(x["value"] >= y["value"] for x, y in zip(rows, rows[1:])), "information order")
    knots, pieces = frontier(layout, family, RADIUS)
    require(knots[0]["value"] == rows[0]["value"] and knots[1]["value"] == rows[-1]["value"],
            "erasure endpoint mismatch")
    prior = fixed_prior(family, layout)
    allowed = set(selected(layout, prior))
    for item in rows+list(knots.values()):
        require(all(a in allowed for i, _ in sparse(item["mix"]) for a in blocks[i]),
                "fixed prior cannot implement draw")
    return dict(layout=layout, family=family.name, prior=compile_prior(prior),
                samples=[ledger.result(row) for row in rows],
                knots=[dict(reveal=t, **ledger.result(knots[t])) for t in sorted(knots)],
                arcs=[dict(start=a, end=b, hidden=r["hidden"], public=r["public"],
                           policy=sparse(r["mix"])) for a, b, r in pieces])


def surface(ledger):
    """Certify the continuous radius range by endpoint upper plans and lower cuts."""
    pieces = []
    for k in range(5):
        w = tuple(F(j == k) for j in range(5))
        intervals = [(F(0), KINK), (KINK, LIMIT)] if k == 2 else [(F(0), LIMIT)]
        for lo, hi in intervals:
            result = disclosure("individual", k, SPECIAL, hi)
            active = sparse(result["mix"])
            require(len(active) == 1 and len(actions("individual")[active[0][0]]) == 5,
                    "unexpected specialist selector")
            require(len(result["dual"]) == 1, "expected single upper plan")
            plan = result["dual"][0][1]
            for rho in (lo, hi):
                cap = max(replay("individual", k, SPECIAL, rho, plan, truncate=True))
                require(cap == specialist(w, rho)[0], "endpoint upper mismatch")
            pieces.append(dict(k=k, start=lo, end=hi, upper=ledger.plan(plan),
                               lower=ledger.plan(result["proof"])))
    examples = []
    for name, w in (("two_records", (0, 0, 1, 0, 0)),
                    ("independent_half", tuple(F(comb(4, j), 16) for j in range(5))),
                    ("reveal_half", (F(1, 2), 0, 0, 0, F(1, 2)))):
        value, cutoff = specialist(w, RADIUS)
        examples.append(dict(name=name, weights=w, value=value, first_nonpositive=cutoff))
    return dict(pieces=pieces, comparisons=examples, limit=LIMIT, kink=KINK)


def run():
    raw = (DIR.parent/"TGR-OMEGA-07/receipt.json").read_text(encoding="utf-8")
    require(sha256(raw.encode()).hexdigest() == PREVIOUS, "OMEGA-07 changed")
    previous = json.loads(raw)
    require(F(previous["radius"]) == RADIUS and F(previous["follow"]) == FOLLOW, "task law changed")
    old = {f["name"]: f for f in previous["families"]}
    ledger = Ledger()
    cases = [study(layout, f, ledger, old[f.name]) for layout in ("individual", "ring")
             for f in FAMILIES]
    layouts = {}
    for name in ("individual", "ring"):
        orbit_rows = actions(name)
        n = len(orbit_rows[0][0].ids)
        layouts[name] = dict(actions=[[a.ids for a in block] for block in orbit_rows],
                             signals=[[s for s, _ in signals(name, k)] for k in range(n+1)])
    report = dict(study="TGR-OMEGA-08", previous_sha256=PREVIOUS, radius=RADIUS, follow=FOLLOW,
                  layouts=layouts, cases=cases, specialist=surface(ledger), responses=ledger.proofs)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    action.add_argument("--query", action="store_true", help="solve one fresh posterior game")
    parser.add_argument("--layout", choices=("individual", "ring"), default="individual")
    parser.add_argument("--family", choices=[f.name for f in FAMILIES], default=SPECIAL.name)
    parser.add_argument("--records", type=int, default=0)
    parser.add_argument("--radius", type=F, default=RADIUS)
    parser.add_argument("--reveal", type=F, default=F(0), help="probability of revealing all instead")
    args = parser.parse_args()
    if args.query:
        f = next(row for row in FAMILIES if row.name == args.family)
        r = disclosure(args.layout, args.records, f, args.radius, args.reveal)
        print("Sharp value", r["value"])
        for i, x in sparse(r["mix"]):
            print("Probability", x, "uniform over", [a.ids for a in actions(args.layout)[i]])
        return
    report = run()
    path = DIR/"receipt.json"
    if args.write:
        DIR.mkdir(exist_ok=True, parents=True)
        path.write_text(encode(report), encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == encode(report), "receipt mismatch")
    from omega_signal_check import verify_report
    verify_report(json.loads(path.read_text(encoding="utf-8")))
    print("layout family | values by number of visible records | erasure intervals")
    for c in report["cases"]:
        print(c["layout"], c["family"], *(v["value"] for v in c["samples"]), len(c["arcs"]))


if __name__ == "__main__":
    main()
