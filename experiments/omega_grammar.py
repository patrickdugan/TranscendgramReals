"""TGR-OMEGA-03. Finite compilers and a table-only compositional evaluator."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations

from omega_bounds import require

# Each primitive swaps the hub (tile 0) with one distinct leaf.
N = 5
COLUMNS = range(N)
LEAVES = tuple(range(1, 2*N+1))
TILES = (0,) + LEAVES
SINGLES = tuple((u,) for u in LEAVES)
MACROS = tuple((i+1, i+1+N) for i in COLUMNS)
WORDS = SINGLES + MACROS


def execute(swaps):
    table = TILES
    for x, y in swaps:
        table = tuple(y if a == x else x if a == y else a for a in table)
    return table


def reference(word):
    """Independent truth table for distinct leaves: the cycle (0, *word)."""
    require(len(set(word)) == len(word) and set(word) <= set(LEAVES), "invalid cycle")
    table = list(TILES)
    for x, y in zip((0,) + word, word + (0,)):
        table[x] = y
    return tuple(table)


@dataclass(frozen=True)
class Program:
    code: str
    word: tuple
    swaps: tuple


def compile_plan(word, plan):
    """Conjugate each hub swap by a scratch swap. No inert suffix bits."""
    scratch = tuple(u for u in LEAVES if u not in word)
    first, second = divmod(plan, len(scratch))
    swaps = []
    for u, z in zip(word, (scratch[first], scratch[second])):
        swaps.extend(((0, z), (z, u), (0, z)))
    return tuple(swaps)


def grammar(family, parameter):
    require(type(parameter) is int, "integer parameter required")
    if family == "scratch":
        require(1 <= parameter <= 64, "plan count out of range")
        for k, word in enumerate(SINGLES):
            yield Program(f"0{k:04b}", word, ((0, word[0]),))
        for i, word in enumerate(MACROS):
            for plan in range(parameter):
                yield Program(f"1{i:03b}{plan:06b}", word, compile_plan(word, plan))
    elif family == "direct":
        require(1 <= parameter <= 8, "primitive header length out of range")
        for k, word in enumerate(SINGLES):
            yield Program("1"*parameter + f"0{k:04b}", word, ((0, word[0]),))
        for i, word in enumerate(MACROS):
            yield Program(f"0{i:03b}", word, tuple((0, u) for u in word))
    else:
        raise ValueError("unknown code family")


def verify(programs):
    programs = sorted(programs, key=lambda p: p.code)
    require(all(p.code and not set(p.code)-{"0", "1"} for p in programs), "nonbinary code")
    require(not any(q.code.startswith(p.code) for p, q in zip(programs, programs[1:])),
            "prefix or duplicate code")
    classes = {reference(w): j for j, w in enumerate(WORDS)}
    require(len(classes) == len(WORDS), "semantic alias in vocabulary")
    weights = [F(0)] * len(WORDS)
    traces = set()
    for p in programs:
        require(p.word in WORDS and p.swaps not in traces, "duplicate implementation or bad word")
        require(all(x in TILES and y in TILES and x != y for x, y in p.swaps), "invalid swap")
        table = execute(p.swaps)
        require(table == reference(p.word), "incorrect program")
        weights[classes[table]] += F(1, 2**len(p.code))
        traces.add(p.swaps)
    require(all(weights) and sum(weights) <= 1, "missing class or excessive mass")
    return tuple(weights)


def records(layout):
    if layout == "individual":
        return tuple((w,) for w in WORDS), 4
    if layout == "ring":
        # Every primitive record repeats the same right-side prerequisite.
        left = tuple((SINGLES[i], SINGLES[N]) for i in COLUMNS)
        edges = tuple((MACROS[i], MACROS[(i+1) % N]) for i in COLUMNS)
        return left + edges, 3
    raise ValueError("unknown layout")


def panels():
    """Same-row pairs, two macros, or one macro followed by an isolated leaf."""
    pairs = tuple((i+offset, j+offset) for i, j in permutations(COLUMNS, 2)
                  for offset in (1, N+1))
    joined = tuple(MACROS[i]+MACROS[j] for i, j in permutations(COLUMNS, 2))
    tails = tuple(MACROS[i]+(j+offset,) for i, j in permutations(COLUMNS, 2)
                  for offset in (1, N+1))
    return pairs, joined, tails


PANELS = panels()
TESTS = tuple(w for group in PANELS for w in group)


def predict(library, word):
    """Only exact-key lookup and concatenation. No swaps, inversion or oracle."""
    if not word:
        return TILES
    for length in (2, 1):
        if length > len(word):
            continue
        first = library.get(word[:length])
        if first is not None:
            suffix = predict(library, word[length:])
            if suffix is not None:
                return tuple(suffix[x] for x in first)
    return None


@dataclass(frozen=True)
class Choice:
    ids: tuple
    classes: frozenset
    primitives: int
    macros: int
    solved: int  # bit j iff the entire jth truth table was recovered


@lru_cache(None)
def choices(layout):
    rows, budget = records(layout)
    demos = {w: execute(tuple((0, u) for u in w)) for w in WORDS}
    targets = tuple(map(reference, TESTS))
    require(len(set(targets)) == len(TESTS) and set(targets).isdisjoint(demos.values()),
            "held-out behavior collision")
    out = []
    for ids in combinations(range(len(rows)), budget):
        known = frozenset(w for i in ids for w in rows[i])
        library = {w: demos[w] for w in known}
        p = sum(len(w) == 1 for w in known)
        mask = 0
        for j, (word, target) in enumerate(zip(TESTS, targets, strict=True)):
            answer = predict(library, word)
            require(answer is None or answer == target, "composition error")
            if answer == target:
                mask |= 1 << j
        out.append(Choice(ids, known, p, len(known)-p, mask))
    return tuple(out)


def panel_counts(mask):
    counts = []
    for group in PANELS:
        counts.append((mask & ((1 << len(group))-1)).bit_count())
        mask >>= len(group)
    return tuple(counts)


def structural_counts(known):
    """A second path: count composable words from available column indices."""
    left = {i for i in COLUMNS if SINGLES[i] in known}
    right = {i for i in COLUMNS if SINGLES[N+i] in known}
    ready = (left & right) | {i for i in COLUMNS if MACROS[i] in known}
    l, r, h = map(len, (left, right, ready))
    return (l*(l-1) + r*(r-1), h*(h-1),
            h*(l+r) - len(ready & left) - len(ready & right))
