"""Sharp nominal transfer over reachable optimal libraries and joint code/TV witnesses."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product

from omega_bounds import dot, rational, require, tv
from omega_grammar import N, PANELS, WORDS, choices
from omega_phase import deployment, optimum, signs
from omega_recode import INDEX, reachable, selected, supports

FOLLOW = F(3, 4)
RADIUS = F(1, 64)


@lru_cache(None)
def conditional(mask, follow):
    """Integer conditional success numerators, by the starting class of a task."""
    require(0 <= follow <= 1, "invalid continuation")
    n, d = follow.numerator, follow.denominator
    out = [0]*len(WORDS)
    j = 0
    for group, length, weight in zip(PANELS, (1, 2, 2), (2*d, 2*n, d-n)):
        for w in group:
            if mask >> j & 1:
                out[INDEX[w[:length]]] += weight
            j += 1
    return tuple(out)


def rates(x, follow):
    return conditional(x.solved, follow)


def individual_boxes(lang, indices):
    """Continuous outer description, exact at an attainable minimizing corner."""
    left = max(x for j, x in enumerate(lang.lo) if j not in indices)
    right = min(lang.hi[j] for j in indices)
    for t in sorted(set(lang.lo + lang.hi)):
        if left <= t <= right:
            yield (tuple(max(x, t) if j in indices else x for j, x in enumerate(lang.lo)),
                   tuple(x if j in indices else min(x, t) for j, x in enumerate(lang.hi)))


def ring_boxes(lang, indices):
    """For 2 min(macro) > max(primitive). Enumerate exact
    extrema of the left primitives, the hub weight and the missing macro."""
    require(2*lang.lo[-1] > lang.hi[0], "unsupported ring phase")
    left = [j for j in indices if j < N]
    missing = [j for j in range(2*N, 3*N) if j not in indices]
    require(len(left) == len(missing) <= 1, "unexpected ring optimum")
    for maximum, hub in product(lang.levels(0), lang.levels(N)):
        lo, hi = list(lang.lo), list(lang.hi)
        hi[:N] = [maximum]*N
        lo[N] = hi[N] = hub
        if not missing:
            # All five covered. It suffices that some upper bound on the
            # left maximum plus the hub is <= every macro.
            bound = max(lo[-1], maximum+hub)
            if bound <= hi[-1]:
                lo[2*N:] = [bound]*N
                yield tuple(lo), tuple(hi)
        else:
            lo[left[0]] = maximum
            # The omitted mass is continuous in this relaxation. On its
            # interval, the sign test is affine for any proposed ratio.
            bound = min(hi[-1], maximum+hub)
            if bound >= lo[-1]:
                for omitted in sorted({lo[-1], bound}):
                    lo[2*N:] = [omitted]*N
                    hi[missing[0]] = omitted
                    yield tuple(lo), tuple(hi)


def box_minimum(g, boxes):
    """Minimize g.x / sum x by exact sign tests on each positive box."""
    best = None
    for lo, hi in boxes:
        num, den = max(g), 1
        while True:
            x = tuple(b if c*den < num else a for c, a, b in zip(g, lo, hi, strict=True))
            n, z = sum(v*w for v, w in zip(g, x)), sum(x)
            if n*den == num*z:
                break
            require(n*den < num*z, "ratio did not descend")
            num, den = n, z
        if best is None or n*best[1] < best[0]*z or (n*best[1] == best[0]*z and z < best[1]):
            best = n, z, x
    require(best is not None, "empty optimizer region")
    return best


def joint_candidates(layout, lang, follow, frozen=False):
    """Minimize over a single language for both argmax and source.

    A continuous lower bound is used only with a matching, explicitly realized
    program-level witness. Group conditional scores by identical box bounds.
    """
    primitive = optimum(choices(layout), 0)
    witnesses = selected(layout, lang.lo) if frozen else reachable(layout, lang)
    cache = {}
    for a in witnesses:
        indices = supports(layout)[a]
        factory = individual_boxes if layout == "individual" else ring_boxes
        boxes = ((lang.lo, lang.hi),) if frozen else tuple(factory(lang, indices))
        # Only permute coordinates whose allowed endpoints match in every box.
        groups = {}
        for j in range(len(WORDS)):
            key = tuple((lo[j], hi[j]) for lo, hi in boxes)
            groups.setdefault(key, []).append(j)
        groups = sorted(groups.items())
        bounds = tuple((key, len(ids)) for key, ids in groups)
        perm = [j for _, ids in groups for j in ids]
        ordered = [(tuple(lo[j] for j in perm), tuple(hi[j] for j in perm)) for lo, hi in boxes]
        av = rates(a, follow)
        for b in primitive:
            g = tuple(x-y for x, y in zip(av, rates(b, follow)))
            order = [j for _, ids in groups for j in sorted(ids, key=g.__getitem__)]
            signature = tuple(g[j] for j in order)
            key = bounds, signature
            if key not in cache:
                cache[key] = box_minimum(signature, ordered)
            n, z, raw = cache[key]
            yield n, z, a, b, raw, order, boxes


def joint_minimum(layout, lang, follow=FOLLOW, frozen=False):
    best = None
    for n, z, a, b, raw, order, _ in joint_candidates(layout, lang, follow, frozen):
        if best is None or n*best[1] < best[0]*z or (n*best[1] == best[0]*z and z < best[1]):
            units = [0]*len(WORDS)
            for i, j in enumerate(order):
                units[j] = raw[i]
            best = n, z, a, b, tuple(units)
    n, z, a, b, units = best
    return F(n, z*2*(N-1)*follow.denominator), a, b, units


def fixed_minimum(layout, lang, follow=FOLLOW):
    """One deployment center, chosen before the optimizer's language changes."""
    p = lang.lo  # proportional to original mass
    library = reachable(layout, lang)

    def score(x):
        return sum(c*w for c, w in zip(rates(x, follow), p))

    a = min(library, key=score)
    b = max(optimum(choices(layout), 0), key=score)
    gap = F(score(a)-score(b), 2*(N-1)*follow.denominator*sum(p))
    return gap, a, b, library[a]


def transport(p, d, radius):
    radius = rational(radius)
    require(0 <= radius <= 1, "invalid TV radius")
    q, changes, left = list(p), [], radius
    j = d.index(min(d))
    for i in sorted(range(len(d)), key=d.__getitem__, reverse=True):
        if not left or d[i] == d[j]:
            break
        moved = min(left, q[i])
        if moved:
            q[i] -= moved
            q[j] += moved
            changes.append((i, j, moved))
            left -= moved
    require(sum(q) == 1 and min(q) >= 0 and tv(p, q) <= radius, "bad transport")
    dual = max(dot(p, [min(x, t) for x in d])-radius*(t-min(d)) for t in set(d))
    require(dot(q, d) == dual, "transport dual mismatch")
    return dict(radius=radius, moves=changes, shifted=dual)


def fixed_candidates(layout, lang, follow):
    library = reachable(layout, lang)
    primitive = optimum(choices(layout), 0)
    raw = lang.lo
    scores = {x: sum(c*w for c, w in zip(rates(x, follow), raw)) for x in choices(layout)}
    z = sum(raw)
    for a, b in product(library, primitive):
        yield scores[a]-scores[b], z, a, b, raw, range(len(raw)), [(raw, raw)]


def refine_sample(layout, lang, mode, follow, initial):
    """Handle saturation. Each clipped dual line has its own rigorous minimum.
    Only return a value when the lower bound and a common feasible witness meet.
    """
    denom = 2*(N-1)*follow.denominator
    best = initial
    floor = initial[0]
    prune = (initial[0] + 2*RADIUS)*denom
    candidates = (fixed_candidates(layout, lang, follow) if mode == "fixed" else
                  joint_candidates(layout, lang, follow, mode == "frozen"))
    for n, z, a, b, raw, order, boxes in candidates:
        if n*prune.denominator >= prune.numerator*z:
            continue
        loss = tuple(-x for x in conditional(b.solved & ~a.solved, follow))
        v, size, loss_raw = box_minimum(loss, boxes)
        lb = max(F(-1), F(n, z*denom)-2*RADIUS, F(v, size*denom)-RADIUS)
        floor = min(floor, lb)
        if lb >= best[0]:
            continue
        units = [0]*len(WORDS)
        for i, j in enumerate(order):
            units[j] = raw[i]
        for center in (tuple(units), loss_raw):
            code = reachable(layout, lang)[a] if mode == "fixed" else center
            price = transport(deployment(center, follow), signs(a, b), RADIUS)["shifted"]
            if price < best[0] and sum(code) <= lang.cap and all(
                    x in lang.levels(i) for i, x in enumerate(code)):
                best = price, a, b, code
    require(best[0] == floor, f"unclosed dual gap {best[0]} vs {floor}")
    return best


def certificate(layout, lang, mode, follow=FOLLOW):
    require(mode in ("fixed", "coupled", "frozen"), "unknown comparison")
    follow = rational(follow)
    require(0 <= follow <= 1, "invalid continuation")
    if mode == "fixed":
        gap, a, b, raw = fixed_minimum(layout, lang, follow)
    else:
        gap, a, b, raw = joint_minimum(layout, lang, follow, mode == "frozen")
    _, shifts = lang.materialize(raw)
    require(a in selected(layout, lang.lo if mode == "frozen" else raw), "nonoptimal witness")
    p = deployment(lang.lo if mode == "fixed" else raw, follow)
    d = signs(a, b)
    require(dot(p, d) == gap, "task payoff mismatch")
    cutoff = max(F(0), gap/2)
    first = transport(p, d, cutoff)
    # The universal range bound proves the lower side. The witness supplies
    # the matching upper side. For a nonpositive initial gap no shift is needed.
    require(first["shifted"] == min(F(0), gap), "unattained first tie")
    sample = transport(p, d, RADIUS)
    x, y, code = a, b, raw
    if sample["shifted"] != gap - 2*RADIUS:
        price, x, y, code = refine_sample(layout, lang, mode, follow,
                                         (sample["shifted"], a, b, raw))
        center = deployment(lang.lo if mode == "fixed" else code, follow)
        sample = transport(center, signs(x, y), RADIUS)
        require(sample["shifted"] == price, "sample mismatch")
    _, sample_shifts = lang.materialize(code)
    require(x in selected(layout, lang.lo if mode == "frozen" else code), "sample optimizer mismatch")
    return dict(gap=gap, omega=a.ids, primitive=b.ids, shifts=shifts, kraft=F(sum(raw), lang.cap),
                first_nonpositive=first, at_radius=dict(**sample, omega=x.ids, primitive=y.ids,
                                                       shifts=sample_shifts))
