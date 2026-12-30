"""Exact Midpoint Trees (Taelin, 2026) and their exact isomorphism with finite Omega codes.

Midpoint Tree type:
    data T = O | I | N T T

In Taelin's [-1, 1] convention:
    val(O) = -1,  val(I) = +1,  val(N a b) = (val(a) + val(b)) / 2.

Key bridge to TGR finite Omega enumeration:
1. Prefix-free binary code tree == Midpoint Tree:
   Given any finite prefix-free codebook P and active subset S subseteq P, label leaf p
   with I if p in S and O otherwise (including unassigned prefix branches). Under the
   unit-interval affine shift u = (val + 1) / 2 (so O -> 0, I -> 1, N a b -> (a+b)/2):
       unit_val(tree(P, S)) == sum_{p in S} 2^{-|p|} == Omega_T(S)
   EXACTLY, with zero rational GCDs or arbitrary-precision multiplication.
2. Exact strict interval certification:
   For verified set V_T and pending set U_T, define lower tree L_T(S) = tree(P, V_T cap S)
   and upper tree U_T(S) = tree(P, (V_T cap S) cup U_T). Then:
       Omega_T(A) - Omega_T(B) > eps_T  <==>  cmp(norm(L_T(A)), norm(U_T(B))) == +1 (GT)
   stopping at the most-significant differing dyadic bit.
3. Exact Total Variation via leafwise product `bmul`:
   Packing a d = 2^n probability vector p into a depth-n tree of canonical numbers
   u_i = canonical(2 * p_i - 1) in [-1, 1]:
       val(norm(bmul(u_p, u_q))) = 1 - (1/d) * sum_i |u_{p,i} - u_{q,i}|
                                 = 1 - (4/d) * TV(p, q)
   so TV(p, q) = (d / 4) * (1 - val(norm(bmul(u_p, u_q)))), computed purely from
   leafwise XNOR (`bmul`) and thermometer normalization (`norm`).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from typing import Iterable

from hvm_runtime import Hvm4Run, run_hvm4


@dataclass(frozen=True)
class LeafO:
    pass


@dataclass(frozen=True)
class LeafI:
    pass


@dataclass(frozen=True)
class Node:
    left: "MidTree"
    right: "MidTree"


MidTree = LeafO | LeafI | Node
O: MidTree = LeafO()
I: MidTree = LeafI()


def join(a: MidTree, b: MidTree) -> MidTree:
    if a is O and b is O:
        return O
    if a is I and b is I:
        return I
    return Node(a, b)


def lft(t: MidTree) -> MidTree:
    return t.left if isinstance(t, Node) else t


def rgt(t: MidTree) -> MidTree:
    return t.right if isinstance(t, Node) else t


def neg(t: MidTree) -> MidTree:
    if t is O:
        return I
    if t is I:
        return O
    assert isinstance(t, Node)
    return Node(neg(t.left), neg(t.right))


def cneg(t: MidTree) -> MidTree:
    if t is O:
        return I
    if t is I:
        return O
    assert isinstance(t, Node)
    return Node(cneg(t.right), cneg(t.left))


def half(t: MidTree) -> MidTree:
    if t is O:
        return Node(O, Node(O, I))
    if t is I:
        return Node(Node(O, I), I)
    assert isinstance(t, Node)
    if t.left is O:
        return Node(O, join(t.right, I))
    if t.right is I:
        return Node(join(O, t.left), I)
    raise ValueError("half requires a canonical midpoint tree")


def dbl(t: MidTree) -> MidTree:
    if isinstance(t, Node):
        return join(rgt(t.left), lft(t.right))
    return t


def avg(a: MidTree, b: MidTree) -> MidTree:
    if a is O:
        return join(O, b)
    if a is I:
        return join(b, I)
    if b is O:
        return join(O, a)
    if b is I:
        return join(a, I)
    assert isinstance(a, Node) and isinstance(b, Node)
    if a.left is O and b.left is O:
        return join(O, avg(a.right, b.right))
    if a.right is I and b.right is I:
        return join(avg(a.left, b.left), I)
    if a.left is O and b.right is I:
        return half(avg(a.right, b.left))
    if a.right is I and b.left is O:
        return half(avg(a.left, b.right))
    raise ValueError("avg requires canonical inputs")


def add(a: MidTree, b: MidTree) -> MidTree:
    return dbl(avg(a, b))


def sub(a: MidTree, b: MidTree) -> MidTree:
    return add(a, cneg(b))


def norm(t: MidTree) -> MidTree:
    if isinstance(t, Node):
        return avg(norm(t.left), norm(t.right))
    return t


def cmp_canonical(a: MidTree, b: MidTree) -> int:
    """Compare two canonical midpoint trees, stopping at first differing bit."""
    if a is O and b is O:
        return 0
    if a is O:
        return -1
    if b is O:
        return 1
    if a is I and b is I:
        return 0
    if a is I:
        return 1
    if b is I:
        return -1
    assert isinstance(a, Node) and isinstance(b, Node)
    if a.left is O and b.left is O:
        return cmp_canonical(a.right, b.right)
    if a.right is I and b.right is I:
        return cmp_canonical(a.left, b.left)
    if a.left is O and b.right is I:
        return -1
    if a.right is I and b.left is O:
        return 1
    raise ValueError("cmp_canonical requires canonical inputs")


def bmul(a: MidTree, b: MidTree) -> MidTree:
    """Leafwise bipolar product: XNOR on leaves, L1 similarity on canonical numbers."""
    if a is O:
        return neg(b)
    if a is I:
        return b
    if b is O:
        return neg(a)
    if b is I:
        return a
    assert isinstance(a, Node) and isinstance(b, Node)
    return Node(bmul(a.left, b.left), bmul(a.right, b.right))


def is_canonical(t: MidTree) -> bool:
    if t is O or t is I:
        return True
    assert isinstance(t, Node)
    if t.left is O and t.right is not O:
        return is_canonical(t.right)
    if t.right is I and t.left is not I:
        return is_canonical(t.left)
    return False


def to_fraction(t: MidTree) -> F:
    """Exact value in [-1, 1]."""
    if t is O:
        return F(-1)
    if t is I:
        return F(1)
    assert isinstance(t, Node)
    return (to_fraction(t.left) + to_fraction(t.right)) / 2


def to_unit_fraction(t: MidTree) -> F:
    """Exact value in [0, 1] under O -> 0, I -> 1, N a b -> (a+b)/2."""
    return (to_fraction(t) + 1) / 2


def from_dyadic(x: F) -> MidTree:
    """Convert any dyadic rational x in [-1, 1] to its unique canonical Midpoint Tree."""
    if x < -1 or x > 1:
        raise ValueError(f"out of [-1, 1]: {x}")
    if x.denominator & (x.denominator - 1) != 0:
        raise ValueError(f"not dyadic: {x}")
    if x == -1:
        return O
    if x == 1:
        return I
    if x < 0:
        return Node(O, from_dyadic(2 * x + 1))
    if x > 0:
        return Node(from_dyadic(2 * x - 1), I)
    return Node(O, I)


def from_unit_dyadic(p: F) -> MidTree:
    """Convert a dyadic probability p in [0, 1] to canonical Midpoint Tree via 2*p - 1."""
    return from_dyadic(2 * p - 1)


def prefix_codes_to_midpoint(active_codes: Iterable[str]) -> MidTree:
    """Build the EXACT unnormalized Midpoint Tree of a prefix-free binary code set.

    Every active codeword p of length |p| becomes an I leaf at depth |p|; all
    remaining branches become O leaves. Its exact unit-interval value equals
    sum_{p in active_codes} 2^{-|p|}.
    """
    codes = sorted(active_codes)
    for a, b in zip(codes, codes[1:]):
        if b.startswith(a):
            raise ValueError(f"prefix collision: {a!r} vs {b!r}")

    def _build(subset: list[str], depth: int) -> MidTree:
        if not subset:
            return O
        if len(subset) == 1 and len(subset[0]) == depth:
            return I
        left = [c for c in subset if c[depth] == "0"]
        right = [c for c in subset if c[depth] == "1"]
        return join(_build(left, depth + 1), _build(right, depth + 1))

    return _build(codes, 0)


def pack_vector(elements: list[MidTree]) -> MidTree:
    """Pack a power-of-two list of Midpoint Trees into a single tree of depth log2(d)."""
    n = len(elements)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("vector length must be a power of 2")
    if n == 1:
        return elements[0]
    mid = n // 2
    return Node(pack_vector(elements[:mid]), pack_vector(elements[mid:]))


def tv_via_midpoint(p: list[F], q: list[F]) -> tuple[F, MidTree]:
    """Compute exact TV(p, q) for dyadic distributions via leafwise bmul + norm."""
    if len(p) != len(q):
        raise ValueError("length mismatch")
    d = 1
    while d < len(p):
        d <<= 1
    up = pack_vector([from_unit_dyadic(x) for x in p] + [O] * (d - len(p)))
    uq = pack_vector([from_unit_dyadic(x) for x in q] + [O] * (d - len(q)))
    sim_tree = norm(bmul(up, uq))
    tv_val = F(d, 4) * (1 - to_fraction(sim_tree))
    return tv_val, sim_tree


def tree_size(t: MidTree) -> int:
    if isinstance(t, Node):
        return 1 + tree_size(t.left) + tree_size(t.right)
    return 1


def tree_to_hvm4(t: MidTree) -> str:
    if t is O:
        return "#O{}"
    if t is I:
        return "#I{}"
    assert isinstance(t, Node)
    return f"#N{{{tree_to_hvm4(t.left)},{tree_to_hvm4(t.right)}}}"


def hvm4_to_tree(text: str) -> MidTree:
    """Parse an HVM4 normalized Midpoint Tree (#O{}, #I{}, #N{a,b})."""
    s = text.strip()
    pos = 0

    def _parse() -> MidTree:
        nonlocal pos
        while pos < len(s) and s[pos].isspace():
            pos += 1
        if s.startswith("#O", pos):
            pos += 2
            if pos < len(s) and s[pos : pos + 2] == "{}":
                pos += 2
            return O
        if s.startswith("#I", pos):
            pos += 2
            if pos < len(s) and s[pos : pos + 2] == "{}":
                pos += 2
            return I
        if s.startswith("#N{", pos):
            pos += 3
            a = _parse()
            while pos < len(s) and s[pos] in " ,;":
                pos += 1
            b = _parse()
            while pos < len(s) and s[pos].isspace():
                pos += 1
            if pos >= len(s) or s[pos] != "}":
                raise ValueError(f"expected '}}' at {pos} in {s!r}")
            pos += 1
            return Node(a, b)
        raise ValueError(f"unexpected token at {pos} in {s!r}")

    res = _parse()
    return res


HVM4_MIDPOINT_PRELUDE = """
// Midpoint Trees (data T = O | I | N T T) in HVM4
@join = λ{
  #O: λ{ #O: #O{}; #I: #N{#O{},#I{}}; #N: λa.λb.#N{#O{},#N{a,b}} }
  #I: λ{ #I: #I{}; #O: #N{#I{},#O{}}; #N: λa.λb.#N{#I{},#N{a,b}} }
  #N: λa.λb.λy.#N{#N{a,b},y}
}

@neg = λ{
  #O: #I{}
  #I: #O{}
  #N: λa.λb.#N{@neg(a),@neg(b)}
}

@half = λ{
  #O: #N{#O{},#N{#O{},#I{}}}
  #I: #N{#N{#O{},#I{}},#I{}}
  #N: λa.λb.@half_n(a, b)
}

@half_n = λ{
  #O: λb.#N{#O{},@join(b,#I{})}
  #I: λb.#N{@join(#O{},#I{}),#I{}}
  #N: λx.λy.λb.#N{@join(#O{},#N{x,y}),#I{}}
}

// Canonical avg(a, b): assumes a, b are canonical thermometers
@avg = λ{
  #O: λb.@join(#O{},b)
  #I: λb.@join(b,#I{})
  #N: λ&a.λ&b.λ{
    #O: @join(#O{},#N{a,b})
    #I: @join(#N{a,b},#I{})
    #N: λc.λd.@avg_nn(a, b, c, d)
  }
}

@avg_nn = λ{
  #O: λ&x.λ{
    #O: λy.@join(#O{},@avg(x,y))
    #I: λy.@half(@avg(x,#I{}))
    #N: λy1.λy2.λd.@half(@avg(x,#N{y1,y2}))
  }
  #I: λx.λ{
    #O: λy.@half(@avg(#I{},y))
    #I: λy.@join(@avg(#I{},#I{}),#I{})
    #N: λy1.λy2.λd.@join(@avg(#I{},#N{y1,y2}),#I{})
  }
  #N: λ&x1.λ&x2.λb_rgt.λ{
    #O: λy.@half(@avg(#N{x1,x2},y))
    #I: λy.@join(@avg(#N{x1,x2},#I{}),#I{})
    #N: λy1.λy2.λd.@join(@avg(#N{x1,x2},#N{y1,y2}),#I{})
  }
}

@norm = λ{
  #O: #O{}
  #I: #I{}
  #N: λa.λb.@avg(@norm(a),@norm(b))
}

@bmul = λ{
  #O: λb.@neg(b)
  #I: λb.b
  #N: λ&a.λ&b.λ{
    #O: @neg(#N{a,b})
    #I: #N{a,b}
    #N: λc.λd.#N{@bmul(a,c),@bmul(b,d)}
  }
}

// Compare canonical trees: returns 0 (LT), 1 (EQ), 2 (GT)
@cmp = λ{
  #O: λ{ #O: 1; #I: 0; #N: λa.λb.0 }
  #I: λ{ #O: 2; #I: 1; #N: λa.λb.2 }
  #N: λa.λb.λ{
    #O: 2
    #I: 0
    #N: λc.λd.@cmp_nn(a, b, c, d)
  }
}

@cmp_nn = λ{
  #O: λx.λ{
    #O: λy.@cmp(x,y)
    #I: λy.0
    #N: λy1.λy2.λd.0
  }
  #I: λx.λ{
    #O: λy.2
    #I: λy.@cmp(#I{},#I{})
    #N: λy1.λy2.λd.@cmp(#I{},#N{y1,y2})
  }
  #N: λ&x1.λ&x2.λb_rgt.λ{
    #O: λy.2
    #I: λy.@cmp(#N{x1,x2},#I{})
    #N: λy1.λy2.λd.@cmp(#N{x1,x2},#N{y1,y2})
  }
}
"""


def eval_midpoint_norm_hvm4(tree: MidTree, hvm4_bin) -> tuple[MidTree, Hvm4Run]:
    src = HVM4_MIDPOINT_PRELUDE + f"\n@main = @norm({tree_to_hvm4(tree)})\n"
    res = run_hvm4(src, hvm4_bin, collapse=False)
    return hvm4_to_tree(res.terms[0]), res


def eval_midpoint_tv_hvm4(p: list[F], q: list[F], hvm4_bin) -> tuple[F, MidTree, Hvm4Run]:
    d = 1
    while d < len(p):
        d <<= 1
    up = pack_vector([from_unit_dyadic(x) for x in p] + [O] * (d - len(p)))
    uq = pack_vector([from_unit_dyadic(x) for x in q] + [O] * (d - len(q)))
    src = (
        HVM4_MIDPOINT_PRELUDE
        + f"\n@main = @norm(@bmul({tree_to_hvm4(up)}, {tree_to_hvm4(uq)}))\n"
    )
    res = run_hvm4(src, hvm4_bin, collapse=False)
    sim_tree = hvm4_to_tree(res.terms[0])
    tv_val = F(d, 4) * (1 - to_fraction(sim_tree))
    return tv_val, sim_tree, res


def eval_midpoint_cmp_hvm4(a: MidTree, b: MidTree, hvm4_bin) -> tuple[int, Hvm4Run]:
    src = (
        HVM4_MIDPOINT_PRELUDE
        + f"\n@main = @cmp(@norm({tree_to_hvm4(a)}), @norm({tree_to_hvm4(b)}))\n"
    )
    res = run_hvm4(src, hvm4_bin, collapse=False)
    code = int(res.terms[0])
    return code - 1, res
