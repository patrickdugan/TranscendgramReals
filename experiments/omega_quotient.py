"""OMEGA-06. A semantic prefix code with complete conditional implementation codes."""

from collections import defaultdict
from dataclasses import replace
from fractions import Fraction as F
from math import prod

from omega_aliases import trace
from omega_bounds import require
from omega_grammar import Program, TILES, WORDS, execute, reference
from omega_recode import canonical

TABLES = tuple(map(reference, WORDS))
INDEX = {table: i for i, table in enumerate(TABLES)}


def prefix(codes):
    ordered = sorted(codes)
    require(ordered and all(c and not set(c)-{"0", "1"} for c in ordered), "binary codes required")
    require(all(not y.startswith(x) for x, y in zip(ordered, ordered[1:])), "prefix collision")


def groups(programs):
    """Verify against full behavior. Repeated traces under distinct codes are legal."""
    programs = tuple(programs)
    prefix(p.code for p in programs)
    buckets = defaultdict(list)
    for p in programs:
        require(all(a in TILES and b in TILES and a != b for a, b in p.swaps), "invalid swap")
        table = execute(p.swaps)
        require(table in INDEX and p.word == WORDS[INDEX[table]], "semantic mismatch")
        buckets[table].append(p)
    require(set(buckets) == set(TABLES), "missing semantic class")
    return tuple(tuple(sorted(buckets[t], key=lambda p: (len(p.code), p.code))) for t in TABLES)


def semantic_code(reference_programs):
    """Freeze the shortest code per table in an independent reference language."""
    return tuple(bucket[0].code for bucket in groups(reference_programs))


def semantic_weights(code):
    require(len(code) == len(TABLES), "incomplete codebook")
    prefix(code)
    return tuple(F(1, 1 << len(c)) for c in code)


def suffix(rank, size):
    # A complete binary tree. For size one the sole implementation has no suffix.
    require(0 <= rank < size, "invalid rank")
    return "1"*rank + ("0" if rank+1 < size else "")


def compile_quotient(programs, code):
    """One prefix per verified table. Allocate the full prefix to its live programs."""
    weights = semantic_weights(code)
    buckets = groups(programs)
    result = tuple(replace(p, code=c+suffix(j, len(bucket)))
                   for c, bucket in zip(code, buckets, strict=True)
                   for j, p in enumerate(bucket))
    require(live_weights(groups(result))["sum"] == weights, "incomplete conditional code")
    return result


def live_weights(buckets):
    masses = [tuple(F(1, 1 << len(p.code)) for p in bucket) for bucket in buckets]
    return dict(sum=tuple(map(sum, masses)), mean=tuple(sum(xs)/len(xs) for xs in masses),
                shortest=tuple(map(max, masses)))


def quotient(programs, code):
    """Raw class weights in TABLES order, measured on the compiled prefix language."""
    return live_weights(groups(compile_quotient(programs, code)))["sum"]


def omega(covered_tables, programs, code):
    """Covered raw prefix mass. Duplicate demonstrations count once per behavior."""
    weights = quotient(programs, code)
    covered = {tuple(t) for t in covered_tables}
    require(covered <= INDEX.keys(), "unknown behavior")
    return sum((weights[INDEX[t]] for t in covered), F(0))


def pool():
    """One literal prefix language for all live subset tests. Keys are length offsets."""
    rows = []
    for w in WORDS:
        lengths = (0, 1, 2, 4, -4) if len(w) == 1 else (0, 1, 2, 4)
        for i, offset in enumerate(lengths):
            rows.append(((8 if len(w) == 1 else 5)+offset, w, offset, trace(w, i)))
    codes = canonical([row[0] for row in rows])
    return {(w, off): Program(c, w, steps) for c, (_, w, off, steps) in zip(codes, rows)}


def subset(language, primitive, macro):
    return tuple(p for (w, off), p in language.items() if off in (primitive if len(w) == 1 else macro))


def audit_subsets(language, code):
    """Exhaust every nonempty local subset. Class independence covers their product."""
    all_programs = tuple(language.values())
    expected = semantic_weights(code)
    buckets = groups(all_programs)
    require(quotient(all_programs, code) == expected, "full pool mismatch")
    counts = []
    for i, bucket in enumerate(buckets):
        n = (1 << len(bucket))-1
        counts.append(n)
        for mask in range(1, n+1):
            live = tuple(p for j, p in enumerate(bucket) if mask >> j & 1)
            others = tuple(b[0] for j, b in enumerate(buckets) if j != i)
            require(quotient(others+live, code) == expected, "invariance failed")
    return dict(programs=len(all_programs), local_subsets=sum(counts),
                inventories=prod(counts), counts=counts,
                live_kraft=sum(live_weights(buckets)["sum"]), semantic_kraft=sum(expected))
