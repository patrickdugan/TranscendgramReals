"""Finite recodings of OMEGA-03. Exact integer masses and constructive prefix codes."""

from dataclasses import dataclass, field, replace
from fractions import Fraction as F
from functools import lru_cache
from itertools import chain, product

from omega_bounds import require
from omega_grammar import WORDS, choices, grammar, verify

INDEX = {word: j for j, word in enumerate(WORDS)}


def canonical(lengths):
    """Construct a prefix code in (length, original index) order, or reject."""
    require(lengths and all(type(n) is int and n > 0 for n in lengths), "bad lengths")
    out = [""] * len(lengths)
    value = previous = 0
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        n = lengths[i]
        value <<= n - previous
        require(value < 1 << n, "Kraft capacity exceeded")
        out[i] = format(value, f"0{n}b")
        previous = n
        value += 1
    return tuple(out)


@lru_cache(None)
def programs(family, parameter):
    result = tuple(grammar(family, parameter))
    verify(result)
    return result


@dataclass(frozen=True)
class Recoding:
    family: str
    parameter: int
    shorten: int
    extend: int
    cap: int = field(init=False, repr=False)
    lo: tuple = field(init=False, repr=False)
    hi: tuple = field(init=False, repr=False)

    def __post_init__(self):
        require(all(type(x) is int and x >= 0 for x in (self.shorten, self.extend)),
                "overheads must be nonnegative integers")
        lengths = [len(p.code) for p in self.original]
        require(self.shorten < min(lengths), "empty code possible")
        depth = max(lengths)
        # One unit is the mass of a maximally extended longest program.
        lo = [0]*len(WORDS)
        for p, length in zip(self.original, lengths):
            lo[INDEX[p.word]] += 1 << (depth-length)
        object.__setattr__(self, "cap", 1 << (depth+self.extend))
        object.__setattr__(self, "lo", tuple(lo))
        object.__setattr__(self, "hi", tuple(x << (self.shorten+self.extend) for x in lo))

    @property
    def original(self):
        return programs(self.family, self.parameter)

    def levels(self, j):
        # Sufficient for witnesses. The outer bounds allow different edits
        # to every spelling, including spellings of the same class.
        return tuple(self.lo[j] << k for k in range(self.shorten+self.extend+1))

    def materialize(self, units):
        """A witness uses one length change per class, preserving every program."""
        require(len(units) == len(WORDS) and sum(units) <= self.cap, "Kraft capacity")
        shifts = []
        for i, x in enumerate(units):
            require(type(x) is int and x in self.levels(i), "non-dyadic witness")
            shifts.append(self.extend - self.levels(i).index(x))
        lengths = [len(p.code)+shifts[INDEX[p.word]] for p in self.original]
        codes = canonical(lengths)
        new = tuple(replace(p, code=c) for p, c in zip(self.original, codes))
        require(verify(new) == tuple(F(x, self.cap) for x in units), "incorrect witness")
        return new, tuple(shifts)


@lru_cache(None)
def supports(layout):
    return {x: tuple(sorted(INDEX[w] for w in x.classes)) for x in choices(layout)}


def objective(x, support, units):
    return sum(units[j] for j in support[x])


def selected(layout, units):
    support = supports(layout)
    scores = [objective(x, support, units) for x in choices(layout)]
    high = max(scores)
    return tuple(x for x, value in zip(choices(layout), scores) if value == high)


def maximal(layout, x, units):
    if layout == "individual":
        js = supports(layout)[x]
        return min(units[j] for j in js) >= max(v for j, v in enumerate(units) if j not in js)
    return x in selected(layout, units)


@lru_cache(None)
def reachable(layout, language):
    """Exact optimizer union whenever this returns. Fail closed on a gap.

    The optimistic corner is a necessary test even if over capacity. For each
    survivor we exhibit a feasible dyadic witness. Failure to find one would
    leave the candidate undecided, never silently remove it.
    """
    out = {}
    for x, js in supports(layout).items():
        corner = tuple(u if i in js else l
                       for i, (l, u) in enumerate(zip(language.lo, language.hi)))
        if not maximal(layout, x, corner):
            continue
        if sum(corner) <= language.cap:
            out[x] = corner
            continue
        # Compress the witness toward the lower bounds if the corner is too big.
        levels = [language.levels(j) for j in js]
        # Try equal relative edits and then equal target masses first.
        common = (tuple(next((v for v in lv if v >= t), lv[-1]) for lv in levels)
                  for t in sorted(set(language.lo)))
        for values in chain(zip(*levels), common, product(*levels)):
            raw = list(language.lo)
            for j, value in zip(js, values):
                raw[j] = value
            if sum(raw) <= language.cap and maximal(layout, x, raw):
                out[x] = tuple(raw)
                break
        require(x in out, "unresolved reachability under Kraft limit")
    return out
