"""Replay signal-contingent upper witnesses and certify posterior lower bounds."""

from fractions import Fraction as F
from functools import lru_cache

from omega_bounds import require, tv
from omega_grammar import TESTS, choices
from omega_phase import deployment, optimum
from omega_posterior import conditional, payoff
from omega_signal_game import actions, posterior, signals
from omega_transfer import FOLLOW, rates


@lru_cache(None)
def law(family, header, shifts):
    return deployment(family.realize(header, shifts), FOLLOW)


@lru_cache(None)
def primary(layout):
    return {b.ids: b for b in optimum(choices(layout), 0)}


def reconstruct(layout, family, rho, proof, truncate=False):
    """Return an actual distribution. Truncation replays a prefix of TV moves."""
    p = [F(0)]*len(TESTS)
    sources = proof["sources"]
    require(1 <= len(sources) <= 2, "too many sources")
    for src in sources:
        weight = F(src["weight"])
        require(weight > 0, "invalid mixing weight")
        ref = law(family, src["header"], tuple(src["shifts"]))
        p = [v+weight*x for v, x in zip(p, ref)]
    q = p.copy()
    left = rho
    for i, j, v in proof["moves"]:
        require(0 <= i < len(p) and 0 <= j < len(p) and i != j and F(v) > 0, "invalid move")
        moved = min(F(v), left) if truncate else F(v)
        q[i] -= moved
        q[j] += moved
        left -= moved
    require(sum(q) == 1 and min(q) >= 0 and left >= 0 and tv(q, p) <= rho, "invalid TV witness")
    b = primary(layout)[tuple(proof["primitive"])]
    return q, b


def sign_test(family, costs, bound):
    """A lower bound is valid iff every base passes this linear inequality."""
    n, z = 32*bound.numerator, bound.denominator
    v = [z*x-n for x in costs]
    a = sum(x*family.factor if x < 0 else x for x in v[:10])
    b = sum(x*family.factor if x < 0 else x for x in v[10:])
    return all(a*p+b*m >= 0 for _, p, m in family.bases)


@lru_cache(8192)
def lower_check(layout, family, rho, prob, den, value, cutoff):
    """Prove no comparator, pooled language or allowed shift improves the witness.

    First try the ordinary range inequality. If needed certify a clipped
    payoff at the witness cutoff or another exposed payoff level.
    """
    expected = conditional(prob)
    target = value*den
    for b in primary(layout).values():
        cost = [x-den*y for x, y in zip(expected, rates(b, FOLLOW))]
        if sign_test(family, cost, target+2*den*rho):
            continue
        d = payoff(prob, den, b)
        floor = min(d)
        for t in (cutoff*den, *sorted(set(d), reverse=True)):
            t = F(t)
            if t < floor or t > max(d):
                continue
            clipped = [min(t.numerator, t.denominator*x) for x in d]
            bound = t.denominator*(target+(t-floor)*rho)
            if sign_test(family, conditional(clipped), bound):
                break
        else:
            raise ValueError(f"missing supporting cutoff for {b.ids}")
    return True


def replay(layout, k, family, rho, plans, mix=None, truncate=False):
    """Verify response for every possible action orbit, including off-path signals."""
    rows = [F(0)]*len(actions(layout))
    for (label, entries), (signal, proof) in zip(signals(layout, k), plans, strict=True):
        require(label == tuple(signal), "wrong signal")
        q, b = reconstruct(layout, family, rho, proof, truncate)
        if mix is not None and any(mix[e.row] for e in entries):
            prob, den = posterior(entries, mix)
            val = sum(w*x for w, x in zip(q, payoff(prob, den, b)))/den
            require(val == F(proof["value"]), "wrong posterior payoff")
            lower_check(layout, family, rho, prob, den, val, F(proof["cutoff"]))
        cost = sum(x for j, x in enumerate(q) if b.solved >> j & 1)
        for e in entries:
            score = sum(q[j]*n for j, n in e.hits)/e.count
            rows[e.row] += e.mass*(score-cost)
    return tuple(rows)


def expand(layout, sparse):
    full = [F(0)]*len(actions(layout))
    for i, value in sparse:
        require(0 <= i < len(full) and not full[i] and F(value) > 0, "invalid policy entry")
        full[i] = F(value)
    require(sum(full) == 1, "policy normalization")
    return tuple(full)


def plan(data, layout, k, ids):
    labels = signals(layout, k)
    pool = data["responses"]
    require(len(ids) == len(labels) and all(0 <= j < len(pool) for j in ids), "bad plan")
    return tuple((s, pool[j]) for (s, _), j in zip(labels, ids, strict=True))


def check_solution(data, row, layout, family, k, rho, public, allowed):
    from omega_bounds import dot
    mix = expand(layout, row["policy"])
    require(all(a in allowed for i, x in enumerate(mix) if x for a in actions(layout)[i]),
            "draw is not prior-optimal")
    alpha = F(row.get("reveal", 0))
    response = plan(data, layout, k, row["lower"])
    hidden = replay(layout, k, family, rho, response, mix)
    value = F(row["value"])
    require(dot(mix, hidden) == F(row["hidden"]) and dot(mix, public) == F(row["public"]),
            "wrong selector components")
    require((1-alpha)*dot(mix, hidden)+alpha*dot(mix, public) == value, "wrong lower value")
    upper = [alpha*x for x in public]
    total = alpha
    for raw, indices in row["upper"]:
        weight = F(raw)*(1-alpha)
        require(weight > 0, "bad adversary weight")
        scores = replay(layout, k, family, rho, plan(data, layout, k, indices))
        upper = [x+weight*y for x, y in zip(upper, scores)]
        total += weight
    require(total == 1 and max(upper) == value, "wrong upper value")


def check_surface(data, family):
    from omega_randomized import specialist, LIMIT, KINK
    layout = "individual"
    blocks = actions(layout)
    mix = tuple(F(all(a.macros == 4 for a in block)) for block in blocks)
    require(sum(mix) == 1, "wrong specialist draw")
    expected = {(k, F(0), LIMIT) for k in (0, 1, 3, 4)} | {(2, F(0), KINK), (2, KINK, LIMIT)}
    for r in data["specialist"]["pieces"]:
        k, lo, hi = r["k"], F(r["start"]), F(r["end"])
        require((k, lo, hi) in expected, "invalid interval")
        expected.remove((k, lo, hi))
        unit = tuple(F(i == k) for i in range(5))
        high_plan = plan(data, layout, k, r["upper"])
        # Each endpoint uses the same comparator per signal. Interpolating
        # complete laws is feasible at the interpolated TV budget.
        for rho in (lo, hi):
            cap = max(replay(layout, k, family, rho, high_plan, truncate=True))
            require(cap == specialist(unit, rho)[0], "incorrect upper line")
        # One signal orbit is reached by this policy. A single clipping
        # level supplies its lower line against ALL comparators at both ends.
        low_plan = plan(data, layout, k, r["lower"])
        reached = 0
        for (_, entries), (_, proof) in zip(signals(layout, k), low_plan, strict=True):
            if not any(mix[e.row] for e in entries):
                continue
            reached += 1
            prob, den = posterior(entries, mix)
            cut = F(proof["cutoff"])*den
            for b in primary(layout).values():
                d = payoff(prob, den, b)
                require(cut >= min(d), "bad clip")
                cost = conditional([min(cut.numerator, x*cut.denominator) for x in d])
                for rho in (lo, hi):
                    value = specialist(unit, rho)[0]
                    target = cut.denominator*(den*value+rho*(cut-min(d)))
                    require(sign_test(family, cost, target), "wrong lower line")
        require(reached == 1, "unexpected signal support")
    require(not expected, "missing interval")
    for example in data["specialist"]["comparisons"]:
        w = tuple(map(F, example["weights"]))
        val, cutoff = specialist(w, F(data["radius"]))
        require(val == F(example["value"]) and cutoff == F(example["first_nonpositive"]) and
                specialist(w, cutoff)[0] == 0, "wrong partial disclosure example")


def verify_report(data):
    """Replay a JSON receipt without running the matrix game or the posterior optimizer."""
    from omega_recode import selected
    from omega_reference import FAMILIES, compile_prior
    from omega_randomized import PREVIOUS
    from omega_transfer import RADIUS

    require(data["study"] == "TGR-OMEGA-08" and data["previous_sha256"] == PREVIOUS,
            "wrong study")
    require(F(data["radius"]) == RADIUS and F(data["follow"]) == FOLLOW, "wrong law")
    families = {f.name: f for f in FAMILIES}
    expected = {(layout, f) for layout in ("individual", "ring") for f in families}
    for layout in ("individual", "ring"):
        info = data["layouts"][layout]
        require(info["actions"] == [[list(a.ids) for a in block] for block in actions(layout)],
                "wrong record sets")
        budget = len(actions(layout)[0][0].ids)
        require(info["signals"] == [[list(s) for s, _ in signals(layout, k)]
                                    for k in range(budget+1)], "wrong signal order")
    for case in data["cases"]:
        layout, family = case["layout"], families[case["family"]]
        require((layout, family.name) in expected, "duplicate game")
        expected.remove((layout, family.name))
        n = len(actions(layout)[0][0].ids)
        prior = tuple(map(F, case["prior"]["prior"]))
        compiled = compile_prior(prior)
        require(compiled["prefixes"] == case["prior"]["prefixes"] and sum(prior) == 1 and
                compiled["kraft"] == F(case["prior"]["kraft"]), "bad prefix code")
        allowed = set(selected(layout, prior))
        samples = case["samples"]
        require(len(samples) == n+1, "missing disclosure sizes")
        public = replay(layout, n, family, RADIUS, plan(data, layout, n, samples[-1]["lower"]),
                        (F(1, len(actions(layout))),)*len(actions(layout)))
        for k, row in enumerate(samples):
            require("reveal" not in row, "unexpected full disclosure")
            check_solution(data, row, layout, family, k, RADIUS, public, allowed)
        nodes = {}
        policies = set()
        for row in case["knots"]:
            require(0 <= F(row["reveal"]) <= 1, "bad disclosure probability")
            check_solution(data, row, layout, family, 0, RADIUS, public, allowed)
            nodes[F(row["reveal"])] = F(row["value"])
            policies.add((expand(layout, row["policy"]), F(row["hidden"]), F(row["public"])))
        last = F(0)
        for arc in case["arcs"]:
            lo, hi = F(arc["start"]), F(arc["end"])
            h, p = F(arc["hidden"]), F(arc["public"])
            require((expand(layout, arc["policy"]), h, p) in policies, "missing supporting policy")
            require(0 <= lo == last < hi <= 1 and h >= p, "invalid arc")
            for t in (lo, hi):
                require((1-t)*h+t*p == nodes[t], "arc does not meet dual")
            last = hi
        require(last == 1, "incomplete erasure frontier")
    require(not expected, "missing games")
    check_surface(data, families["specialist_pm1"])
