"""TGR-OMEGA-01. Finite tile programs, exact mass and compositional probes."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, permutations, product
from random import Random

TILES = tuple(range(8))
WORDS = tuple(tuple((a + i) % 8 for i in range(n))
              for n in (1, 2, 3) for a in range(0, 8, 2 if n == 3 else 1))
CLASSES = range(len(WORDS))
# Four replay records, twelve fresh records. Each emits two full lookup tables.
BLOCKS = ((range(4), 2), (range(4, 16), 4))
COST = 2 * len(TILES)
BUDGET = (6 * COST, 2 * COST)
T = 4
TOTAL, OBSERVED = 1024, 1008
SEEDS = range(7100, 7112)


def primitives():
    rng = Random(810)
    return tuple(tuple(rng.sample(TILES, len(TILES))) for _ in TILES)


OPS = primitives()


def oracle(word):
    """Reference by reverse substitution, including behavior on every tile."""
    result = TILES
    for symbol in reversed(word):
        result = tuple(result[x] for x in OPS[symbol])
    return result


TABLES = tuple(map(oracle, WORDS))
LABELS = {table: i for i, table in enumerate(TABLES)}
if len(LABELS) != len(WORDS):
    raise ValueError("canonical words must have distinct denotations")


@dataclass(frozen=True)
class Program:
    bits: str
    word: tuple
    wait: int = 0
    faulty: bool = False

    def run(self, horizon):
        # One tick per wait or instruction, then one for final output/verification.
        remaining = horizon - self.wait
        table = TILES
        for op in self.word:
            if remaining <= 0:
                return "pending", None
            table = tuple(OPS[op][x] for x in table)
            remaining -= 1
        if remaining <= 0:
            return "pending", None
        if self.faulty:
            table = table[::-1]
        if table != oracle(self.word):
            return "rejected", None
        return "verified", LABELS[table]


def grammar():
    for i, w in enumerate(WORDS):
        header = ("0", "10", "110")[len(w) - 1]
        yield Program(header + "".join(f"{x:03b}" for x in w), w)
        yield Program(f"1110{i:08b}", w, wait=3)  # slower spelling, same function
    yield Program("1111", (0,), faulty=True)


def ledger(programs, horizon):
    if type(horizon) is not int or horizon < 0:
        raise ValueError("horizon must be a nonnegative integer")
    programs = sorted(programs, key=lambda p: p.bits)
    codes = [p.bits for p in programs]
    if (any(not c or set(c) - {"0", "1"} for c in codes)
            or any(b.startswith(a) for a, b in zip(codes, codes[1:]))):
        raise ValueError("expected distinct prefix-free binary codes")
    verified = [F(0) for _ in CLASSES]
    pending = rejected = F(0)
    for p in programs:
        weight = F(1, 1 << len(p.bits))
        status, label = p.run(horizon)
        if status == "pending":
            pending += weight
        elif status == "rejected":
            rejected += weight
        else:
            verified[label] += weight
    return tuple(verified), pending, rejected


def priors(mass):
    # Controls are fixed on the known canonical class universe at T=4.
    counts = Counter(map(len, WORDS))
    return {"prefix": mass,
            "uniform": (F(1, len(WORDS)),) * len(WORDS),
            "stratified": tuple(F(1, len(counts) * counts[len(w)]) for w in WORDS)}


def pack(seed):
    """Each class occurs in one or two distinct records, never twice in one."""
    rng = Random(seed)
    cards = list(CLASSES) + rng.sample(CLASSES, 12)
    while True:
        rng.shuffle(cards)
        rows = tuple(zip(cards[::2], cards[1::2]))
        if all(a != b for a, b in rows):
            return rows


def feasible():
    choices = [combinations(group, k) for group, k in BLOCKS]
    for replay, fresh in product(*choices):
        yield replay + fresh


def budget(ids):
    if len(set(ids)) != len(ids) or any(type(i) is not int or not 0 <= i < 16 for i in ids):
        raise ValueError("invalid training record")
    return COST * len(ids), COST * sum(i in BLOCKS[0][0] for i in ids)


def covered(rows, ids):
    return frozenset(c for i in ids for c in rows[i])


def score(weights, classes):
    return sum((weights[c] for c in classes), F(0))


def segmentations(word):
    """All minimal sets of learned lookup tables sufficient for this word."""
    if not word:
        return {frozenset()}
    paths = {rest | {i} for i, w in enumerate(WORDS) if word[:len(w)] == w
             for rest in segmentations(word[len(w):])}
    return {s for s in paths if not any(t < s for t in paths)}


def calibration():
    """Length-five probes and a context library. No evaluation split as input."""
    rng = Random(812)
    used = set(TABLES)
    while len(used) < len(TABLES) + TOTAL:
        w = [rng.randrange(8)]
        for _ in range(4):
            w.append((w[-1] + 1) % 8 if rng.randrange(2) else rng.randrange(8))
        word = tuple(w)
        table = oracle(word)
        if table not in used:
            used.add(table)
            yield word, frozenset(rng.sample(CLASSES, 10))


def gains(probes):
    """Count additional solves when class c is toggled on versus off."""
    hits = [0] * len(WORDS)
    for word, background in probes:
        paths = segmentations(word)
        for c in CLASSES:
            if (any(p <= background | {c} for p in paths)
                    and not any(p <= background - {c} for p in paths)):
                hits[c] += 1
    return tuple(hits)


def utility_bounds(observed, total):
    if not 0 < len(observed) <= total:
        raise ValueError("invalid panel size")
    hits = gains(observed)
    return (tuple(F(k, total) for k in hits),
            tuple(F(k + total - len(observed), total) for k in hits))


def joint_bounds(classes, mass, pending, lower, upper):
    # Unresolved accepted programs can have utility at most one.
    return (sum((mass[c] * lower[c] for c in classes), F(0)),
            sum((mass[c] * upper[c] for c in classes), pending))


def holdout(probes):
    """Four distinct symbols, disjoint by function from both earlier pools."""
    seen = set(TABLES) | {oracle(w) for w, _ in probes}
    for w in permutations(TILES, 4):
        table = oracle(w)
        if table not in seen:
            seen.add(table)
            yield w, table


def predict(library, word):
    """Compose memorized tables left to right, backtracking on a dead end."""
    if not word:
        return TILES
    for size in range(1, min(3, len(word)) + 1):
        first = library.get(word[:size])
        if first is not None:
            suffix = predict(library, word[size:])
            if suffix is not None:
                return tuple(suffix[y] for y in first)
    return None


def evaluate(classes, tests):
    library = {WORDS[c]: TABLES[c] for c in classes}
    return sum(predict(library, w) == target for w, target in tests)
