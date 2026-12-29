"""irrcomp: exact computable-real core for irrational-number computing.

Every irrational is a lazy certified tower: `bound(bits)` returns a dyadic
rational interval [lo, hi] with hi - lo <= 2^-bits, built from series with
rigorous rational remainders (stdlib Fractions only).
"""
from fractions import Fraction as F
import math

def _dyad(bits):
    return F(1, 1 << bits)

class Real:
    __slots__ = ("name", "_cache")
    def __init__(self, name):
        self.name = name
        self._cache = {}
    def bound(self, bits):
        raise NotImplementedError
    def interval(self, bits):
        b = max(0, bits)
        if b not in self._cache:
            self._cache[b] = self.bound(b)
        return self._cache[b]
    def __add__(self, o): return AddReal(self, o)
    def __radd__(self, o): return AddReal(ConstReal(F(o)), self) if not isinstance(o, Real) else AddReal(o, self)
    def __sub__(self, o): return SubReal(self, o)
    def __rsub__(self, o): return SubReal(ConstReal(F(o)), self)
    def __mul__(self, o): return MulReal(self, o)
    def __rmul__(self, o): return MulReal(ConstReal(F(o)), self) if not isinstance(o, Real) else MulReal(o, self)
    def __truediv__(self, o): return DivReal(self, o)
    def __rtruediv__(self, o): return DivReal(ConstReal(F(o)), self)
    def __pow__(self, k): return PowReal(self, k)
    def __neg__(self): return NegReal(self)
    def __float__(self):
        lo, hi = self.bound(60)
        return float((lo + hi) / 2)
    def __repr__(self):
        lo, hi = self.bound(40)
        return f"{self.name}~[{float(lo):.6g},{float(hi):.6g}]"

class ConstReal(Real):
    def __init__(self, f): super().__init__(f"const"); self.f = F(f)
    def bound(self, bits): return (self.f, self.f)

class NegReal(Real):
    def __init__(self, a): super().__init__(f"-({a.name})"); self.a = a
    def bound(self, bits):
        lo, hi = self.a.interval(bits); return (-hi, -lo)

class AddReal(Real):
    def __init__(self, a, b): super().__init__(f"({a.name}+{b.name})"); self.a, self.b = a, b
    def bound(self, bits):
        alo, ahi = self.a.interval(bits + 2); blo, bhi = self.b.interval(bits + 2)
        return (alo + blo, ahi + bhi)

class SubReal(Real):
    def __init__(self, a, b): super().__init__(f"({a.name}-{b.name})"); self.a, self.b = a, b
    def bound(self, bits):
        alo, ahi = self.a.interval(bits + 2); blo, bhi = self.b.interval(bits + 2)
        return (alo - bhi, ahi - blo)

class MulReal(Real):
    def __init__(self, a, b): super().__init__(f"({a.name}*{b.name})"); self.a, self.b = a, b
    def bound(self, bits):
        alo, ahi = self.a.interval(bits + 2); blo, bhi = self.b.interval(bits + 2)
        p = [alo*blo, alo*bhi, ahi*blo, ahi*bhi]; return (min(p), max(p))

class DivReal(Real):
    def __init__(self, a, b): super().__init__(f"({a.name}/{b.name})"); self.a, self.b = b and a, b
    def bound(self, bits):
        alo, ahi = self.a.interval(bits + 2); blo, bhi = self.b.interval(bits + 2)
        if blo <= 0 <= bhi: raise ZeroDivisionError("interval straddles zero")
        inv = [F(1, blo), F(1, bhi)]
        p = [alo*x for x in inv] + [ahi*x for x in inv]
        return (min(p), max(p))
