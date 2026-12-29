"""Shared-label randomization over the pinned OMEGA-18 curriculum menu. CPU only."""
import argparse
from fractions import Fraction as F

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import CAP, FLOOR, inputs
from tgr13_ingest import LEDGER, digest
from tgr15_game import matrix_game
from tgr17_calibration import MASK
from tgr18_bounds import minimum
from tgr19_bank import DIR, PARENT, PIN, load_bank
from tgr19_game import REFS, Oracle, column, solve


def menus(names):
    return dict(full=names, alternatives=[k for k in names if k not in REFS],
                band_required=[k for k in names if "b" in k])


def conflict(o):
    """Two singleton attacks with disjoint maximizing sets certify strict loss."""
    require(not o.limits, "active labels are constrained")
    sets = {}
    for block in o.active:
        for i,_ in block:
            target = max(o.actions[r][i] for r in REFS)
            if target == max(d[i] for d in o.actions.values()):
                sets[i] = {k for k,d in o.actions.items() if d[i] == target}
    for i in sets:
        for j in sets:
            if not sets[i] & sets[j]:
                return [dict(index=x, zeta=o.actions[REFS[0]][x], linear=o.actions[REFS[1]][x],
                             attaining=len(sets[x])) for x in (i,j)]
    raise ValueError("no two-item obstruction")


def benchmarks(o, table):
    floors = {}
    for k,d in o.actions.items():
        pair = [minimum(o.groups,o.records,d,o.actions[r]) for r in REFS]
        require(dict(zip(("zeta","linear"),pair)) == table[k]["worst"]
                and min(pair) == table[k]["margin"], "pure margin drift")
        floors[k] = pair
    z,l = REFS
    a,b = -floors[l][0], -floors[z][1]
    require(a > 0 and b > 0, "expected crossing baselines")
    control = dict(value=-F(a*b,a+b), mix={z:F(a,a+b),l:F(b,a+b)})
    require(min(o.separate(control["mix"],r)["value"] for r in REFS) == control["value"],
            "baseline bound")
    return floors, control


def optimize(o, table):
    floors, control = benchmarks(o, table)
    result = dict(roots=len(o.groups), active=len(o.active), residual_limits=len(o.limits),
                  conflict=conflict(o), controls=control)
    for tag,menu in menus(o.names).items():
        best = max(min(floors[k]) for k in menu)
        winners = [k for k in menu if min(floors[k]) == best]
        # Relax the common-label requirement for nature but keep its comparator fixed.
        scale = 4*len(o.groups)
        v,_,_ = matrix_game([[F(floors[k][j],scale) for k in menu] for j in (0,1)])
        game = solve(o,menu,{winners[0]:F(1)})
        require(best <= v*scale <= game["value"] <= 0, "timing bounds")
        if tag == "full":
            require(control["value"] <= game["value"], "control domination")
        game.update(size=len(menu), public=best, pure_winners=winners, separate_labels=v*scale,
                    draw_revealed=sum(p*min(floors[k]) for k,p in game["mix"].items()))
        result[tag] = game
    return result


def interval(o, mix, ref, rows):
    """Sharp paired endpoints for unknown joins, keeping recorded positives intact."""
    names = sorted(set(mix) | {ref})
    low = high = F(0)
    for block in o.active:
        fixed = tuple(max((o.actions[k][i] for i,_ in block if rows[i].credit), default=0)
                      for k in names)
        states = {fixed}
        for i,_ in block:
            if rows[i].credit is None:
                states |= {tuple(max(x,o.actions[k][i]) for k,x in zip(names,s)) for s in states}
        weights = [mix.get(k,0)-int(k == ref) for k in names]
        values = [sum(x*w for x,w in zip(s,weights)) for s in states]
        low += min(values)
        high += max(values)
    return [low,high]


def evaluate(o, result, table, rows):
    hits = {i for block in o.groups for i,_ in block if rows[i].credit}
    actual = {r:column(o.actions,o.groups,o.records,hits,r) for r in REFS}
    for tag in ["controls", *menus(o.names)]:
        game = result[tag]
        mix = game["mix"]
        game["held"] = {}
        for r in REFS:
            known = sum(p*actual[r][k] for k,p in mix.items())
            lo,hi = interval(o,mix,r,rows)
            require(lo <= known <= hi and known >= game["value"], "held-out inconsistency")
            prompt = sum(p*table[k]["prompt"] for k,p in mix.items())-table[r]["prompt"]
            game["held"][r] = dict(known=known, low=lo, high=hi, prompt_delta=prompt)


def study():
    data, bank = load_bank()
    pending = []
    for f,(actions,groups,records,parent) in enumerate(data):
        o = Oracle(actions,groups,records)
        result = optimize(o,parent["candidates"])
        print("Locked", f, result["full"]["mix"], flush=True)
        pending.append((o,result,parent["candidates"]))
    rows,src = inputs()
    for o,result,table in pending:
        evaluate(o,result,table,rows)
    folds = [x[1] for x in pending]
    pooled = {tag:{r:{k:sum(f[tag]["held"][r][k] for f in folds) for k in ("known","low","high")}
                   for r in REFS} for tag in ["controls", *menus(o.names)]}
    return dict(schema="TGR19.v1", parent=PARENT, pin=PIN, ledger=LEDGER, mask=MASK,
                support=src["support_sha256"], membership_sha256=bank, per_wave=CAP, floors=FLOOR,
                folds=folds, pooled=pooled, neural_outcomes=None, updates=[])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = encode(study())
    path = DIR/"receipt.json"
    if args.write:
        path.write_text(raw, encoding="utf-8", newline="\n")
    require(raw == path.read_text(encoding="utf-8"), "receipt drift")
    print("Verified", digest(raw.encode()))
