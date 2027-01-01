"""Finite prefix languages and certified Omega/zeta comparisons. Standard library only."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import isqrt

from omega_bounds import require
from tgr13_ingest import canonical, digest

UNIT = 1 << 96
GRID = 1024
LANGUAGES = ("frame", "trailer", "tag", "tag_flip", "semantic", "semantic_flip",
             "semantic_h8", "semantic_h32", "family", "family_flip", "family_h32")


def fixed(i, n):
    require(n > 0 and 0 <= i < n, "code index")
    width = (n-1).bit_length()
    return format(i, f"0{width}b") if width else ""


def dictionary(rows, tagged=False, flip=False, family=False):
    """A fixed skill or family opcode and local class index, or a global tag."""
    meta = {}
    for r in rows:
        pair = (r.skill, r.family)
        require(meta.setdefault(r.cls, pair) == pair, "ambiguous semantics")
    groups = defaultdict(list)
    for k in sorted(meta, key=lambda k: (*meta[k], k)):
        groups[meta[k] if family else meta[k][0]].append(k)
    codes = {}
    for i, group in enumerate(groups.values()):
        for j, k in enumerate(group):
            if tagged:
                width = (len(meta)-1).bit_length()
                idx = (len(codes) << width)//len(meta)
                word = fixed(idx, 1 << width)
            else:
                word = fixed(i, len(groups))+fixed(j, len(group))
            codes[k] = word.translate(str.maketrans("01", "10")) if flip else word
    words = sorted(codes.values())
    require(words and not any(b.startswith(a) for a, b in zip(words, words[1:])),
            "prefix collision")
    return codes


def prepend(q, prefix):
    """Enclose the new factor in units of 2^-96 given floor(2^96 / (1+x))."""
    require(UNIT//2 <= q <= UNIT and set(prefix) <= set("01"), "invalid factor")
    n = 1 << len(prefix)
    a = int("1"+prefix, 2)-1
    lo = n*UNIT*q//(a*q+UNIT)
    u = q+1
    hi = -(-n*UNIT*u//(a*u+UNIT))
    return lo, min(UNIT, hi)


def frame_prefix(rows):
    """Find the common leading bits of all frames by inverting the ratio interval."""
    lo = F(UNIT, max(r.ratio for r in rows)+1)-1
    hi = F(UNIT, min(r.ratio for r in rows))-1
    word = ""
    while len(word) < min(96, min(r.bits for r in rows)):
        lo *= 2
        hi *= 2
        if int(lo) != int(hi):
            break
        word += str(int(lo))
        lo -= int(lo)
        hi -= int(hi)
    return word


def prior(rows, name):
    """Return class triples (Omega, zeta lower, zeta upper), header and factor range."""
    require(name in LANGUAGES, "unknown language")
    semantic = name.startswith(("semantic", "family"))
    code = (dictionary(rows, name.startswith("tag") or name == "trailer",
                       name.endswith("flip"), name.startswith("family"))
            if name != "frame" else {r.cls: "" for r in rows})
    head = "0"*{"h8": 8, "h32": 32}.get(name.split("_")[-1], 0)
    if semantic:
        words = {k: head+w for k, w in code.items()}
        data = {k: (F(1, 1 << len(w)), F(1, int("1"+w, 2)), F(1, int("1"+w, 2)))
                for k, w in words.items()}
        factors = [z/o for o, z, _ in data.values()]
        span = max(factors)/min(factors)
    else:
        words = code
        frames = defaultdict(dict)
        seen = {}
        for r in rows:
            val = (r.cls, r.bits, r.ratio)
            require(seen.setdefault(r.code, val) == val, "inconsistent packet")
            frames[r.cls][r.code] = r
        shift = max(r.bits for r in rows)
        data = {}
        minimum, maximum = UNIT, 0
        for k, group in frames.items():
            o = l = h = 0
            for r in group.values():
                x = 1 << (shift-r.bits)
                if name == "trailer":
                    # Appending a fixed-length suffix to a prefix code keeps it decodable.
                    # It decreases 1/(1+x) by less than 2^-bits.
                    require(r.bits >= 96, "insufficient suffix precision")
                    a, b = r.ratio-1, r.ratio+1
                else:
                    a, b = prepend(r.ratio, code[k])
                minimum, maximum = min(a, minimum), max(b, maximum)
                o += x
                l += x*a
                h += x*b
            # The tag has the same width everywhere, hence its dyadic factor cancels.
            data[k] = tuple(F(v, len(group)) for v in (o, l, h))
        span = F(maximum, minimum)
        if name in ("frame", "trailer"):
            head = frame_prefix(rows)
    totals = [sum(col) for col in zip(*data.values())]
    probs = {k: (o/totals[0], l/totals[2], h/totals[1]) for k, (o, l, h) in data.items()}
    require(span <= header_ratio(head), "header bound")
    return probs, dict(shared_prefix=head, codebook_sha256=digest(canonical(words)),
                       codebook_width_counts=dict(Counter(map(len, words.values()))),
                       factor_ratio_upper=span)


def header_ratio(bits):
    require(set(bits) <= set("01"), "bad prefix")
    m = int("1"+bits, 2)
    return F(m+1, m)


def tv_cap(ratio, peak=F(0)):
    """Upper rounding of worst TV, optionally using the largest base atom."""
    require(ratio >= 1 and 0 <= peak <= 1, "bad envelope")
    tail = 1-peak
    if ratio*tail**2 <= peak**2:
        return (ratio-1)*peak*tail/(peak+ratio*tail)
    unit = 10**32
    root = isqrt(ratio.numerator*unit**2//ratio.denominator)+1
    return F(root-unit, root+unit) if ratio > 1 else F(0)


def enclose(a, b=None, digits=24):
    s = 10**digits
    if b is None:
        b = a
    require(a <= b, "empty interval")
    return [F(a*s//1, s), F(-(-b*s//1), s)]


def dense(weights):
    levels = sorted(set(weights.values()))
    level = {v: F(i, max(1, len(levels)-1)) for i, v in enumerate(levels)}
    return {k: level[v] for k, v in weights.items()}


def mass_score(p, n):
    x = n*p
    return F((GRID*x/(1+x)+F(1, 2))//1, GRID)


def score_maps(probs):
    # Certify the entire zeta ordering and each quantized mass decision.
    order = sorted(probs, key=lambda k: probs[k][1])
    for i, j in zip(order, order[1:]):
        _, a, b = probs[i]
        _, c, d = probs[j]
        require(b < c or a == b == c == d, "uncertified rank")
    n = len(order)
    o = dense({k: row[0] for k, row in probs.items()})
    z = dense({k: row[1] for k, row in probs.items()})
    mo, mz = {}, {}
    for k, (p, a, b) in probs.items():
        mo[k], mz[k] = mass_score(p, n), mass_score(a, n)
        require(mz[k] == mass_score(b, n), "ambiguous rounding")
    return dict(rank_o=o, rank_z=z, rank_joint={k: min(o[k], z[k]) for k in o},
                mass_o=mo, mass_z=mz)


def describe(probs, meta, maps):
    peak = max(row[0] for row in probs.values())
    lower = sum(max(F(0), l-o, o-h) for o, l, h in probs.values())/2
    upper = sum(max(o-l, h-o) for o, l, h in probs.values())/2
    factor = meta["factor_ratio_upper"]
    cap = tv_cap(factor, peak)
    require(lower <= cap, "TV certificate failed")
    order = sorted(probs, key=lambda k: maps["rank_z"][k])
    # Convert the certified ranks to integer levels for pairwise counting.
    ranks = [int(maps["rank_o"][k]*len(order)) for k in order]
    zeta = [int(maps["rank_z"][k]*len(order)) for k in order]
    tied = inversions = 0
    for j, v in enumerate(ranks):
        for i, u in enumerate(ranks[:j]):
            if zeta[i] != zeta[j]:
                tied += u == v
                inversions += u > v
    return dict(**meta, peak=enclose(peak), tv=enclose(lower, min(upper, cap)),
                joint_scores_changed=sum(maps["rank_o"][k] != maps["rank_joint"][k]
                                         for k in probs),
                header_tv_upper=enclose(tv_cap(header_ratio(meta["shared_prefix"])))[1],
                concentration_tv_upper=enclose(cap)[1], broken_tie_pairs=tied,
                strict_reversals=inversions, ranks_changed=sum(maps["rank_o"][k] !=
                    maps["rank_z"][k] for k in probs),
                mass_scores_changed=sum(maps["mass_o"][k] != maps["mass_z"][k] for k in probs))
