"""Exact transfer at every TV radius for the tested semantic codes."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product

from omega_bounds import dot, rational, require
from omega_grammar import N, choices
from omega_phase import deployment, optimum, signs
from omega_recode import reachable, selected, supports
from omega_transfer import FOLLOW, conditional, transport

K = 2*N
SCALE = 2*(N-1)*FOLLOW.denominator


def primitive_boxes(levels, branch, left, threshold):
    """Constraints on the ten primitive weights for fixed macro weights."""
    if branch == "free":
        yield (levels,)*K
    elif branch == "pure":
        for hub in levels:
            up = tuple(x for x in levels if x+hub <= threshold)
            if up:
                yield (up,)*N + ((hub,),) + (levels,)*(N-1)
    else:
        require(branch == "mixed" and left in range(N), "mixed selection")
        for top, hub in product(levels, repeat=2):
            if top+hub >= threshold:
                up = tuple(x for x in levels if x <= top)
                yield tuple((top,) if j == left else up for j in range(N)) + (
                    (hub,),) + (levels,)*(N-1)


@lru_cache(None)
def primitive_states(levels, branch, left, threshold, loss):
    """At fixed primitive total, more loss dominates at every radius."""
    results = {}
    for box in primitive_boxes(levels, branch, left, threshold):
        states = {0: (0, ())}
        for options, c in zip(box, loss, strict=True):
            nxt = {}
            for mass, (value, path) in states.items():
                for x in options:
                    key = mass+x
                    candidate = value+c*x, path+(x,)
                    if key not in nxt or candidate > nxt[key]:
                        nxt[key] = candidate
            states = nxt
        for mass, outcome in states.items():
            if mass not in results or outcome > results[mass]:
                results[mass] = outcome
    return tuple((mass, value, path) for mass, (value, path) in results.items())


@lru_cache(None)
def macro_states(levels, missing, win, loss):
    out = {}
    for x in product(levels, repeat=N):
        smallest = min(x)
        if missing is not None and x[missing] != smallest:
            continue
        w = sum(v*c for v, c in zip(x, win))
        l = sum(v*c for v, c in zip(x, loss))
        out.setdefault((smallest, sum(x), w, l), x)
    return tuple((*key, path) for key, path in out.items())


@lru_cache(None)
def boundary_states(levels, chosen, win, loss, primitive):
    """At min macro = max primitive, selecting a primitive forces the cutoff.

    Selected primitives and omitted macros are pinned to that common mass.
    Keep all (win, loss, total) triples, including cases with no winning task.
    """
    states = {(0, 0, 0): ()}
    for selected_here, w, l in zip(chosen, win, loss, strict=True):
        fixed = (levels[-1],) if primitive else (levels[0],)
        values = fixed if primitive == selected_here else levels
        nxt = {}
        for (z, u, v), path in states.items():
            for x in values:
                nxt.setdefault((z+x, u+w*x, v+l*x), path+(x,))
        states = nxt
    return tuple((*k, v) for k, v in states.items())


def candidates(layout, lang, mode):
    """Compress the discrete selector/source problem without rounding any mass."""
    require(mode in ("coupled", "fixed", "frozen"), "mode")
    require(lang.family == "direct" and sum(lang.hi) <= lang.cap, "requires slack Kraft box")
    require((layout == "individual" and lang.lo[-1] >= lang.hi[0]) or
            (layout == "ring" and 2*lang.lo[-1] > lang.hi[0]), "unsupported phase")
    allowed = (dict.fromkeys(selected(layout, lang.lo)) if mode == "frozen"
               else reachable(layout, lang))
    primary = optimum(choices(layout), 0)
    seen = set()
    for a, witness in allowed.items():
        support = supports(layout)[a]
        pinned = layout == "individual" and a.primitives > 0
        chosen = tuple(i in support for i in range(3*N))
        missing, left, branch = None, None, "free"
        if mode == "coupled" and not pinned:
            absent = [i for i in range(N) if i+K not in support]
            require(len(absent) <= 1, "unexpected winner")
            missing = absent[0] if absent else None
            if layout == "ring":
                branch = "pure" if missing is None else "mixed"
                if branch == "mixed":
                    left = next(j for j in support if j < N)
        for b in primary:
            win = conditional(a.solved & ~b.solved, FOLLOW)
            loss = conditional(b.solved & ~a.solved, FOLLOW)
            if pinned:
                # At this boundary the homogeneous tie admits a negative
                # comparison already at zero shift. Nonnegative pairs cannot win.
                if not any(loss):
                    continue
                key = tuple(tuple(sorted(zip(chosen[s], win[s], loss[s])))
                            for s in (slice(K), slice(K, None)))
            else:
                require(not any(win[:K]) and any(win) and any(loss), "invalid sign support")
                key = win, loss, branch, left, missing
            if key in seen:
                continue
            seen.add(key)
            if mode == "fixed":
                w = sum(x*c for x, c in zip(lang.lo, win))
                l = sum(x*c for x, c in zip(lang.lo, loss))
                yield w-l, l, sum(lang.lo), a, b, witness
                continue
            if pinned:
                ps = boundary_states(lang.levels(0), chosen[:K], win[:K], loss[:K], True)
                ms = boundary_states(lang.levels(-1), chosen[K:], win[K:], loss[K:], False)
                for (pz, pw, pl, p), (mz, mw, ml, m) in product(ps, ms):
                    yield pw+mw-pl-ml, pl+ml, pz+mz, a, b, p+m
                continue
            for t, mz, w, ml, macro in macro_states(lang.levels(-1), missing, win[K:], loss[K:]):
                states = primitive_states(lang.levels(0), branch, left, t, loss[:K])
                for pz, pl, primitive in states:
                    yield w-ml-pl, ml+pl, mz+pz, a, b, primitive+macro


def pareto(layout, lang, mode):
    """Return the nondominated (minimum gap, maximum loss) points with witnesses."""
    by_loss = {}
    for gap, loss, z, a, b, raw in candidates(layout, lang, mode):
        key = z, loss
        if key not in by_loss or gap < by_loss[key][0]:
            by_loss[key] = gap, a, b, raw
    ordered = sorted(((F(g, SCALE*z), -F(l, SCALE*z), a, b, x)
                      for (z, l), (g, a, b, x) in by_loss.items()), key=lambda x: x[:2])
    out = []
    for g, neg, a, b, raw in ordered:
        if not out or -neg > out[-1][1]:
            out.append((g, -neg, a, b, raw))
    require(out, "empty curve")
    if layout == "individual" and lang.lo[-1] == lang.hi[0] and mode != "frozen":
        require(out[0][0] < 0, "cannot omit nonnegative pairs")
    return out


def curve(layout, lang, mode):
    points = pareto(layout, lang, mode)
    rows = []
    for i, (g, l, a, b, raw) in enumerate(points):
        start = g+points[i-1][1] if i else F(0)
        end = points[i+1][0]+l if i+1 < len(points) else F(1)
        kink = g+l
        require(start <= kink <= end and 0 <= l <= 1, "inconsistent frontier")
        _, shifts = lang.materialize(raw)
        require(a in selected(layout, lang.lo if mode == "frozen" else raw), "false winner")
        p = deployment(lang.lo if mode == "fixed" else raw, FOLLOW)
        d = signs(a, b)
        require(dot(p, d) == g and sum(v for v, y in zip(p, d) if y < 0) == l,
                "incorrect task probabilities")
        rows.append(dict(start=start, end=end, win=kink, loss=l, gap=g, omega=a.ids,
                         primitive=b.ids, shifts=shifts))
    return rows


def at(rows, rho):
    rho = rational(rho)
    require(0 <= rho <= 1, "invalid TV")
    r = next(k for k in rows if k["start"] <= rho <= k["end"])
    return max(F(-1), r["gap"]-2*rho, -r["loss"]-rho)


def shift_witness(layout, lang, mode, rows, rho):
    """A task-level transport for any rational query radius."""
    value = at(rows, rho)
    i = next(i for i, k in enumerate(rows) if k["start"] <= rho <= k["end"])
    r = rows[i]
    raw = tuple(x << (lang.extend-d) for x, d in zip(lang.lo, r["shifts"], strict=True))
    p = deployment(lang.lo if mode == "fixed" else raw, FOLLOW)
    ids = {a.ids: a for a in choices(layout)}
    a, b = (ids[tuple(r[k])] for k in ("omega", "primitive"))
    result = transport(p, signs(a, b), rho)
    require(result["shifted"] == value, "incorrect transport")
    return dict(segment=i, **result)
