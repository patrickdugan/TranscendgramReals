"""Finite equivalent-program edits for TGR-OMEGA-05."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import cached_property, lru_cache
from itertools import combinations_with_replacement

from omega_bounds import require, tv
from omega_grammar import LEAVES, N, Program, WORDS, compile_plan, verify
from omega_recode import canonical


def trace(word, index):
    """Direct plan, followed by distinct implementations using a scratch tile."""
    require(type(index) is int and 0 <= index < 10, "unavailable implementation")
    if not index:
        return tuple((0, leaf) for leaf in word)
    if len(word) == 2:
        return compile_plan(word, index-1)
    u, = word
    z = [leaf for leaf in LEAVES if leaf != u][index-1]
    return (0, z), (z, u), (0, z)


@lru_cache(None)
def spellings(k, shorten, extend):
    """All possible mass sums for k programs in longest-word units."""
    out = {}
    for ds in combinations_with_replacement(range(-shorten, extend+1), k):
        value = sum(1 << (extend-d) for d in ds)
        cost = sum(map(abs, ds))
        if value not in out or cost < sum(map(abs, out[value])):
            out[value] = ds
    return out


@dataclass(frozen=True)
class Aliases:
    """Each class starts with two implementations at the same reference length.

    A class can retain or add implementations within [low, high]. Recoding
    allowances apply independently to all final spellings, including new ones.
    """
    ratio: int
    low: int
    high: int
    shorten: int = 0
    extend: int = 0
    padding: int = 0

    def __post_init__(self):
        require(all(type(x) is int for x in (self.ratio, self.low, self.high,
                                             self.shorten, self.extend, self.padding)),
                "integer parameters required")
        require(self.ratio >= 2 and self.ratio & (self.ratio-1) == 0, "power of two required")
        require(1 <= self.low <= 2 <= self.high <= 10, "invalid multiplicity")
        require(0 <= self.padding and 0 <= self.shorten < 5+self.padding and self.extend >= 0,
                "invalid length budget")

    @cached_property
    def lengths(self):
        macro = 5+self.padding
        return (macro+self.ratio.bit_length()-1,)*(2*N) + (macro,)*N

    @cached_property
    def cap(self):
        return 1 << (max(self.lengths)+self.extend)

    @cached_property
    def base(self):
        return tuple(self.cap >> (n+self.extend) for n in self.lengths)

    @cached_property
    def original(self):
        return tuple(x << (1+self.extend) for x in self.base)

    @cached_property
    def lo(self):
        # A common lower count makes this proportional to the original source.
        return tuple(x*self.low for x in self.base)

    @cached_property
    def hi(self):
        return tuple((x*self.high) << (self.shorten+self.extend) for x in self.base)

    @property
    def distortion(self):
        return F(self.hi[0], self.lo[0])

    @cached_property
    def by_count(self):
        return {k: spellings(k, self.shorten, self.extend)
                for k in range(self.low, self.high+1)}

    @cached_property
    def profiles(self):
        # Resolve duplicate masses by fewest count edits, then least recoding.
        def key(edits):
            return abs(len(edits)-2), sum(map(abs, edits)), edits

        out = {}
        for k, bucket in self.by_count.items():
            for value, ds in bucket.items():
                if value not in out or key(ds) < key(out[value]):
                    out[value] = ds
        return out

    def levels(self, j):
        return tuple(x*self.base[j] for x in sorted(self.profiles))

    def build(self, edits):
        require(len(edits) == len(WORDS), "wrong number of classes")
        rows = []
        masses = []
        for word, length, ds in zip(WORDS, self.lengths, edits, strict=True):
            require(self.low <= len(ds) <= self.high, "count outside interval")
            require(all(type(d) is int and -self.shorten <= d <= self.extend for d in ds),
                    "length edit outside interval")
            masses.append(sum(self.cap >> (length+d) for d in ds))
            rows.extend((length+d, word, trace(word, i)) for i, d in enumerate(ds))
        codes = canonical([n for n, _, _ in rows])
        programs = tuple(Program(c, w, swaps)
                         for c, (_, w, swaps) in zip(codes, rows, strict=True))
        require(verify(programs) == tuple(F(x, self.cap) for x in masses), "invalid compiler")
        return programs, tuple(masses)

    def materialize(self, units):
        require(len(units) == len(WORDS) and all(type(x) is int for x in units), "bad masses")
        require(sum(units) <= self.cap, "prefix budget exceeded")
        edits = []
        for value, factor in zip(units, self.base):
            amount, remainder = divmod(value, factor)
            require(not remainder and amount in self.profiles, "unattainable class mass")
            edits.append(self.profiles[amount])
        programs, check = self.build(edits)
        require(check == tuple(units), "incorrect reconstruction")
        return programs, tuple(edits)


def vector_count(lang):
    """Count distinct attainable class mass vectors before and after Kraft."""
    counts = {0: 1}
    unrestricted = 1
    for i in range(len(WORDS)):
        nxt = {}
        levels = lang.levels(i)
        unrestricted *= len(levels)
        for used, n in counts.items():
            for v in levels:
                if used+v <= lang.cap:
                    nxt[used+v] = nxt.get(used+v, 0) + n
        counts = nxt
    return dict(unrestricted=unrestricted, feasible=sum(counts.values()))


def exact_tv(lang):
    """Maximize TV over every class event, respecting discrete masses and Kraft."""
    @lru_cache(None)
    def totals(p, m):
        if p == m == 0:
            return {0: ()}
        prev = totals(p-1, m) if p else totals(p, m-1)
        levels = lang.levels(0 if p else -1)
        sums = {}
        for weight, path in prev.items():
            for x in levels:
                if weight+x <= lang.cap:
                    sums.setdefault(weight+x, path+(x,))
        return sums

    best = None
    for p in range(2*N+1):
        for m in range(N+1):
            event = tuple(range(2*N, 2*N+m))+tuple(range(p))
            inside = sum(lang.lo[i] for i in event)
            outside = sum(lang.lo)-inside
            sums = totals(p, m)
            upper = max(x for x in sums if x+outside <= lang.cap)
            delta = F(upper, upper+outside)-F(inside, sum(lang.lo))
            if best is None or delta > best[0]:
                raw = list(lang.lo)
                for j, x in zip(event, sums[upper], strict=True):
                    raw[j] = x
                best = delta, event, tuple(raw)
    delta, event, raw = best
    _, edits = lang.materialize(raw)
    p = tuple(F(x, sum(lang.lo)) for x in lang.lo)
    q = tuple(F(x, sum(raw)) for x in raw)
    require(tv(p, q) == delta, "TV witness mismatch")
    # The uniform envelope with square roots, checked without floating point.
    require((1+delta)**2 <= lang.distortion*(1-delta)**2, "TV envelope")
    return dict(maximum=delta, event=event, edits=edits, kraft=F(sum(raw), lang.cap))
