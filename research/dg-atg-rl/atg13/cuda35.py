"""ATG-35: Certified Adaptive Tensor Muon CUDA Qualification Kernel.

Implements the deterministic ATG-34 hybrid spectral cascade natively in CUDA with:
- Explicit, sound outward-rounded FP64 interval error accounting for every precision contract:
  * fp64           (FP64 throughout; diagnostic reference)
  * fp32_fp64red   (FP32 GEMMs/arrays, TF32 OFF, FP64 scalar reductions)
  * fp32_pure      (FP32 GEMMs/arrays AND FP32 reductions; worst-case sequential sum bound)
  * bf16_fp32accum (BF16 GEMM operands with FP32 accumulation/output + FP64 scalar reductions)
  * tf32_fp32accum (TF32 GEMMs with FP32 accumulation + FP64 scalar reductions; qualified separately)
  * mixed_deflated (FP32 GEMMs + FP64 skinny rank-k deflation + FP64 scalar reductions + FP64 Gram fallback)
- Phase D kernel overhead reductions:
  * Preallocated persistent GPU workspace (`ATG35Workspace`)
  * Batched single-sync reduction vector (1 host sync per stage instead of ~50 `.item()` stalls)
  * Gram, basis, and residual reuse across cascade attempts
  * Blocked Paterson-Stockmeyer polynomial evaluation (`Z_0..Z_4, Z_8`: 5 buffers, 4-5 GEMMs for d=8)
  * Multi-rank subspace head proposal (`k in {0, 1, 4, 8}`) with cheap deterministic routing
- Native CUDA comparators:
  * Checked CUDA Gram eigen (`fp32_fp64red`, `mixed_fp32prop_fp64check`, `fp64`)
  * Checked CUDA thin SVD (`fp32_fp64red`, `fp64`)
  * Native Prime v0.12 (BF16 & FP32) and Vanilla Muon (BF16 & FP32) computational references

No model training, no uncertified fallbacks counted as passes, no silent TF32.
"""
from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

U64 = 2.0 ** -53
U32 = 2.0 ** -24
U16 = 2.0 ** -8
UTF32 = 2.0 ** -11
TOL = 0.05  # 5% certified relative full-direction error gate


def to_f32_scalar(x: float) -> float:
    """Fast exact IEEE-754 round-to-nearest-even FP64 -> FP32 scalar conversion (no PyTorch tensor overhead)."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def prev_f32_scalar(x: float) -> float:
    """Largest representable IEEE-754 float32 strictly less than positive float32 x."""
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if bits == 0 or (bits & 0x80000000):
        return 0.0
    return struct.unpack("<f", struct.pack("<I", bits - 1))[0]

PRIME_COEFFS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
VANILLA_COEFFS = ((3.4445, -4.7750, 2.0315),) * 5


# ==================== SOUND OUTWARD-ROUNDED FP64 SCALAR HELPERS ====================

def up_next(x: float) -> float:
    if not math.isfinite(x):
        raise ValueError("nonfinite scalar in upper bound")
    return math.nextafter(x, math.inf)


def dn_next(x: float) -> float:
    if not math.isfinite(x):
        raise ValueError("nonfinite scalar in lower bound")
    return math.nextafter(x, -math.inf)


def u_add(a: float, b: float) -> float:
    return up_next(a + b)


def u_mul(a: float, b: float) -> float:
    return up_next(a * b)


def u_div(a: float, b: float) -> float:
    if b <= 0.0:
        raise ValueError("nonpositive denominator in u_div")
    return up_next(a / b)


def d_div(a: float, b: float) -> float:
    if b <= 0.0:
        raise ValueError("nonpositive denominator in d_div")
    return max(0.0, dn_next(a / b))


def su(x: float) -> float:
    if x < 0.0:
        raise ValueError(f"negative square {x}")
    if x == 0.0:
        return 0.0
    y = math.sqrt(x)
    while y * y < x:
        y = math.nextafter(y, math.inf)
    return y


def sd(x: float) -> float:
    if x < 0.0:
        raise ValueError(f"negative square {x}")
    if x == 0.0:
        return 0.0
    y = math.sqrt(x)
    while y * y > x:
        y = math.nextafter(y, 0.0)
    return y


def gamma_up(k: int, u: float) -> float:
    z = u_mul(float(k), u)
    if z >= 1.0:
        raise ValueError(f"arithmetic budget exceeded: k={k}, u={u}, k*u={z}")
    denom = dn_next(1.0 - z)
    if denom <= 0.0:
        raise ValueError("arithmetic budget denominator <= 0")
    return u_div(z, denom)


def invsqrt_interval(lo: float, hi: float, u_scalar: float) -> tuple[float, float]:
    """Return (midpoint_val, certified_abs_error) for x^(-1/2) on [lo, hi] > 0."""
    if lo <= 0.0 or hi < lo:
        raise ValueError(f"invalid invsqrt interval [{lo}, {hi}]")
    a = d_div(1.0, su(hi))
    b = u_div(1.0, sd(lo))
    v = 0.5 * (a + b)
    # Charge both interval half-width and rounding to working precision u_scalar
    err = u_add(max(abs(v - a), abs(b - v)), u_mul(u_scalar, abs(v)))
    return v, err


# ==================== EXPLICIT PRECISION CONTRACTS ====================

@dataclass(frozen=True)
class PrecisionSpec:
    name: str
    dtype: torch.dtype
    u_op: float          # elementwise add/sub/scale rounding in working storage
    u_mm_in: float       # extra input truncation before GEMM (0 for FP64/FP32, U16 for BF16, UTF32 for TF32)
    u_mm_acc: float      # GEMM inner-product accumulation unit roundoff
    red_dtype: torch.dtype
    u_red_prod: float    # product rounding in norm/dot reductions
    u_red_sum: float     # summation rounding in norm/dot/trace reductions
    use_bf16_mm: bool = False
    allow_tf32: bool = False
    use_fp64_skinny_deflation: bool = False

    def mm_factor(self, inner_dim: int) -> float:
        """Certified Frobenius error factor c_mm(d) such that ||fl(AB) - AB||_F <= c_mm(d) ||A||_F ||B||_F.
        Uses Higham (2002) Theorem 3.5 & §4.2: every element in any summation tree of length d incurs
        at most d roundings (1 mul + <= d-1 adds), giving gamma_d unconditionally across GPU tile orders.
        We use d + 1 for 1 extra rounding margin."""
        g_acc = gamma_up(inner_dim + 1, self.u_mm_acc)
        if self.u_mm_in == 0.0:
            return g_acc
        # Input truncation on both operands: ||(A+dA)(B+dB) - AB||_F <= (2u + u^2)||A||_F||B||_F
        # plus accumulation error on perturbed operands (1 + u)^2 * g_acc
        in_term = u_add(u_mul(2.0, self.u_mm_in), u_mul(self.u_mm_in, self.u_mm_in))
        amp = u_mul(u_add(1.0, self.u_mm_in), u_add(1.0, self.u_mm_in))
        return u_add(in_term, u_mul(amp, g_acc))

    def norm2_factor(self, numel: int) -> float:
        """Relative error bound on computed sum(a_i^2) relative to exact ||a||_F^2."""
        if self.red_dtype == torch.float64 and self.dtype == torch.float32:
            # Elementwise square in FP32 (u32), reduction sum in FP64 (gamma(N+1, u64))
            g_sum = gamma_up(numel + 1, self.u_red_sum)
            return u_add(self.u_red_prod, u_mul(u_add(1.0, self.u_red_prod), g_sum))
        return gamma_up(2 * numel + 2, self.u_red_sum)

    def frob_dot_factor(self, numel: int) -> float:
        """Relative error bound on computed sum(a_ij * b_ij) vs exact <A, B>_F."""
        return self.norm2_factor(numel)

    def trace_sum_factor(self, n: int) -> float:
        return gamma_up(n + 1, self.u_red_sum)

    def matmul(self, a: torch.Tensor, b: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_bf16_mm:
            # Native BF16 TensorCore GEMM with FP32 accumulation & FP32 output (verified on sm_86 PyTorch 2.10)
            res = torch.mm(a.to(torch.bfloat16), b.to(torch.bfloat16), out_dtype=torch.float32)
            if out is not None:
                out.copy_(res)
                return out
            return res
        if out is not None:
            return torch.mm(a, b, out=out)
        return torch.mm(a, b)


SPECS = {
    "fp64": PrecisionSpec(
        name="fp64", dtype=torch.float64, u_op=U64, u_mm_in=0.0, u_mm_acc=U64,
        red_dtype=torch.float64, u_red_prod=U64, u_red_sum=U64,
    ),
    "fp32_fp64red": PrecisionSpec(
        name="fp32_fp64red", dtype=torch.float32, u_op=U32, u_mm_in=0.0, u_mm_acc=U32,
        red_dtype=torch.float64, u_red_prod=U32, u_red_sum=U64,
    ),
    "fp32_pure": PrecisionSpec(
        name="fp32_pure", dtype=torch.float32, u_op=U32, u_mm_in=0.0, u_mm_acc=U32,
        red_dtype=torch.float32, u_red_prod=U32, u_red_sum=U32,
    ),
    "bf16_fp32accum": PrecisionSpec(
        name="bf16_fp32accum", dtype=torch.float32, u_op=U32, u_mm_in=U16, u_mm_acc=U32,
        red_dtype=torch.float64, u_red_prod=U32, u_red_sum=U64, use_bf16_mm=True,
    ),
    "tf32_fp32accum": PrecisionSpec(
        name="tf32_fp32accum", dtype=torch.float32, u_op=U32, u_mm_in=UTF32, u_mm_acc=U32,
        red_dtype=torch.float64, u_red_prod=U32, u_red_sum=U64, allow_tf32=True,
    ),
    "mixed_deflated": PrecisionSpec(
        name="mixed_deflated", dtype=torch.float32, u_op=U32, u_mm_in=0.0, u_mm_acc=U32,
        red_dtype=torch.float64, u_red_prod=U32, u_red_sum=U64, use_fp64_skinny_deflation=True,
    ),
}


# ==================== WITNESS METADATA (NO SYNC IN CONSTRUCTOR) ====================

@dataclass
class WitnessMeta:
    """Scalar error witness attached to a GPU matrix tensor."""
    n_frob: float  # certified upper bound on ||A_hat||_F
    err: float     # certified upper bound on ||A_hat - A_exact||_F
    op: float      # certified upper bound on ||A_exact||_op

    @staticmethod
    def from_raw_norm2(raw_norm2: float, numel: int, spec: PrecisionSpec, err: float = 0.0, op: Optional[float] = None) -> "WitnessMeta":
        if not math.isfinite(raw_norm2) or raw_norm2 < 0.0:
            raise ValueError(f"bad raw_norm2 {raw_norm2}")
        c_n = spec.norm2_factor(numel)
        denom = dn_next(1.0 - c_n)
        if denom <= 0.0:
            raise ValueError("norm2 reduction error budget >= 1")
        n_frob = su(u_div(raw_norm2, denom))
        e_up = up_next(err) if err > 0.0 else 0.0
        op_bound = u_add(n_frob, e_up)
        if op is not None:
            op_bound = min(op_bound, op)
        return WitnessMeta(n_frob=n_frob, err=e_up, op=op_bound)


def mm_err_bound(a: WitnessMeta, b: WitnessMeta, inner_dim: int, spec: PrecisionSpec) -> float:
    c_mm = spec.mm_factor(inner_dim)
    t1 = u_mul(c_mm, u_mul(a.n_frob, b.n_frob))
    t2 = u_mul(a.err, b.op)
    t3 = u_mul(u_add(a.op, a.err), b.err)
    return u_add(u_add(t1, t2), t3)


def sub_err_bound(a: WitnessMeta, b: WitnessMeta, spec: PrecisionSpec) -> float:
    return u_add(u_add(a.err, b.err), u_mul(spec.u_op, u_add(a.n_frob, b.n_frob)))


def scale_err_bound(a: WitnessMeta, s: float, s_err: float, spec: PrecisionSpec) -> float:
    # fl(s_hat * A_hat) - s_exact * A_exact
    if spec.dtype == torch.float32:
        s_rep = to_f32_scalar(s)
        rep_err = u_add(s_err, abs(s - s_rep))
        abs_s_hi = u_add(abs(s_rep), rep_err)
    else:
        s_rep = s
        rep_err = s_err
        abs_s_hi = u_add(abs(s), rep_err)
    return u_add(u_mul(abs_s_hi, a.err), u_mul(u_add(rep_err, u_mul(spec.u_op, abs(s_rep))), a.n_frob))


def scaled_norm_upper(n_frob: float, s: float, spec: PrecisionSpec) -> float:
    """Certified upper bound on ||fl(s_rep * A_hat)||_F without extra GPU reduction."""
    s_rep = to_f32_scalar(s) if spec.dtype == torch.float32 else s
    return u_mul(u_add(1.0, spec.u_op), u_mul(abs(s_rep), n_frob))


def inv_scalar_with_err(val: float) -> tuple[float, float]:
    """Return (1/val, certified abs error of float64 1/val vs exact 1/val)."""
    lo = d_div(1.0, val)
    hi = u_div(1.0, val)
    v = 1.0 / val
    return v, max(abs(v - lo), abs(hi - v))


def trace_bounds(raw_tr: float, raw_diag_norm2: float, n: int, meta: WitnessMeta, spec: PrecisionSpec) -> tuple[float, float]:
    c_n = spec.norm2_factor(n)
    d_norm = su(u_div(max(0.0, raw_diag_norm2), dn_next(1.0 - c_n)))
    e = u_add(u_mul(su(float(n)), meta.err), u_mul(spec.trace_sum_factor(n), u_mul(su(float(n)), d_norm)))
    return dn_next(raw_tr - e), up_next(raw_tr + e)


def frob_inner_bounds(raw_dot: float, a: WitnessMeta, b: WitnessMeta, n: int, r_dim: int, spec: PrecisionSpec) -> tuple[float, float]:
    # |tr(A_hat B_hat) - tr(A B)| <= ||A_hat - A||_F ||B||_F + ||A_hat||_F ||B_hat - B||_F + c_dot ||A_hat||_F ||B_hat||_F
    # Using ||B||_F <= sqrt(r_dim) since ||B||_op <= 1 and rank(B) <= r_dim
    e = u_add(
        u_add(u_mul(a.err, su(float(r_dim))), u_mul(a.n_frob, b.err)),
        u_mul(spec.frob_dot_factor(n * n), u_mul(a.n_frob, b.n_frob)),
    )
    lo = max(-float(r_dim), dn_next(raw_dot - e))
    hi = min(float(r_dim), up_next(raw_dot + e))
    return lo, hi


def head_bounds(lo: list[float], hi: list[float], lam: float) -> tuple[float, float]:
    s_lo = 0.0
    s_hi = 0.0
    for a, b in zip(lo, hi):
        s_lo = max(0.0, dn_next(s_lo + d_div(a, u_add(a, lam))))
        s_hi = u_add(s_hi, u_div(b, max(1e-300, dn_next(b + lam))))
    return s_lo, s_hi


# ==================== PREALLOCATED PERSISTENT GPU WORKSPACE ====================

class ATG35Workspace:
    """Preallocated bounded-memory GPU workspace eliminating per-call allocations."""

    def __init__(self, m: int, n: int, device: torch.device, spec: PrecisionSpec, max_k: int = 8):
        self.m = max(m, n)
        self.n = min(m, n)
        self.device = device
        self.spec = spec
        dt = spec.dtype
        self.eye = torch.eye(self.n, device=device, dtype=dt)
        self.G = torch.empty((self.n, self.n), device=device, dtype=dt)
        self.P = torch.empty((self.n, self.n), device=device, dtype=dt)
        self.B = torch.empty((self.n, self.n), device=device, dtype=dt)
        self.Z = torch.empty((self.n, self.n), device=device, dtype=dt)
        # Blocked Paterson-Stockmeyer buffers: ONLY 4 extra square buffers (Z2, Z3, Z4, Z8) + 2 poly work buffers!
        self.Z2 = torch.empty((self.n, self.n), device=device, dtype=dt)
        self.Z3 = torch.empty((self.n, self.n), device=device, dtype=dt)
        self.Z4 = torch.empty((self.n, self.n), device=device, dtype=dt)
        self.Z8 = torch.empty((self.n, self.n), device=device, dtype=dt)
        self.Q0 = torch.empty((self.n, self.n), device=device, dtype=dt)
        self.Q1 = torch.empty((self.n, self.n), device=device, dtype=dt)
        self.tmp_nn = torch.empty((self.n, self.n), device=device, dtype=dt)
        self.out_mn = torch.empty((self.m, self.n), device=device, dtype=dt)
        self.head_mn = torch.empty((self.m, self.n), device=device, dtype=dt)
        # Deterministic probe matrix for subspace iteration (reused across calls, zero RNG overhead!)
        gen = torch.Generator(device="cpu").manual_seed(35007)
        self.probe_init = torch.randn((self.n, max_k), generator=gen, dtype=torch.float64).to(device=device, dtype=dt)
        # Optional FP64 skinny deflation buffer
        self.X_tail_32 = torch.empty((self.m, self.n), device=device, dtype=torch.float32) if spec.use_fp64_skinny_deflation else None
        self.red_buf = torch.empty(32, device=device, dtype=spec.red_dtype)

    def bytes_allocated(self) -> int:
        tot = 0
        for v in self.__dict__.values():
            if isinstance(v, torch.Tensor):
                tot += v.numel() * v.element_size()
        return tot


def _sum_sq(x: torch.Tensor, spec: PrecisionSpec) -> torch.Tensor:
    return torch.sum(x * x, dtype=spec.red_dtype)


def _trace(x: torch.Tensor, spec: PrecisionSpec) -> torch.Tensor:
    return torch.sum(torch.diagonal(x), dtype=spec.red_dtype)


def _diag_sq(x: torch.Tensor, spec: PrecisionSpec) -> torch.Tensor:
    d = torch.diagonal(x)
    return torch.sum(d * d, dtype=spec.red_dtype)


def _frob_dot(a: torch.Tensor, b: torch.Tensor, spec: PrecisionSpec) -> torch.Tensor:
    return torch.sum(a * b, dtype=spec.red_dtype)


# ==================== CORE CERTIFIED CUDA CASCADE ====================

def _bracket_and_check(
    lo_d: list[float],
    hi_d: list[float],
    head_err2: float,
    tail_err2: float,
    r_dim: int,
    center: float,
    radius: float,
    low_spec: float,
    mom_bounds: list[tuple[float, float]],
    moment_even: float,
    n: int,
    tau: float,
    r_target: float,
) -> Optional[tuple[float, float, float, float]]:
    """Fast host-side root proposal (48-step bisection) + exact outward-rounded interval verification.
    Returns (a, b, damp_err, residual_err) or None."""
    k = len(lo_d)

    def gap(lam: float) -> float:
        g_val = 0.0
        if k > 0:
            dmin = min(lo_d)
            denom = dn_next(dmin + lam)
            g_val = u_add(g_val, u_div(head_err2, dn_next(denom * denom)))
        if r_dim > 0:
            denom = dn_next(low_spec + lam)
            g_val = u_add(g_val, u_div(tail_err2, dn_next(denom * denom)))
        return g_val

    def bounds(lam: float) -> tuple[float, float]:
        blo, bhi = head_bounds(lo_d, hi_d, lam) if k > 0 else (0.0, 0.0)
        if r_dim > 0:
            c_lo = dn_next(center + lam)
            c_hi = up_next(center + lam)
            q_hi = u_div(radius, c_lo)
            if q_hi >= 1.0:
                return 0.0, u_div(u_mul(float(n), tau), dn_next(tau + float(n) * lam))
            q_lo = d_div(radius, c_hi)
            # Outward interval sum of (-q)^j * m_j
            s_lo = 0.0
            s_hi = 0.0
            for j, (ml, mh) in enumerate(mom_bounds):
                if j == 0:
                    s_lo = dn_next(s_lo + ml)
                    s_hi = up_next(s_hi + mh)
                    continue
                # Compute outward [qj_lo, qj_hi] for q^j using iterative outward products
                qj_lo = 1.0
                qj_hi = 1.0
                for _ in range(j):
                    qj_lo = max(0.0, dn_next(qj_lo * q_lo))
                    qj_hi = u_mul(qj_hi, q_hi)
                sign = -1.0 if (j % 2 == 1) else 1.0
                cands = (
                    sign * qj_lo * ml,
                    sign * qj_lo * mh,
                    sign * qj_hi * ml,
                    sign * qj_hi * mh,
                )
                s_lo = dn_next(s_lo + dn_next(min(cands)))
                s_hi = up_next(s_hi + up_next(max(cands)))
            # Remainder bound: moment_even * q_hi^(len(mom)) / (1 - q_hi)
            q_pow_hi = 1.0
            for _ in range(len(mom_bounds)):
                q_pow_hi = u_mul(q_pow_hi, q_hi)
            rem = u_div(u_mul(moment_even, q_pow_hi), dn_next(1.0 - q_hi))
            ratio_hi = u_div(lam, c_lo)
            ratio_lo = d_div(lam, c_hi)
            t_upper = u_add(s_hi, rem)
            t_lower = dn_next(s_lo - rem)
            # sub_hi >= (lam / c) * t_upper
            if t_upper >= 0.0:
                sub_hi = u_mul(ratio_hi, t_upper)
            else:
                sub_hi = -max(0.0, dn_next(ratio_lo * (-t_upper)))
            # sub_lo <= (lam / c) * t_lower
            if t_lower >= 0.0:
                sub_lo = max(0.0, dn_next(ratio_lo * t_lower))
            else:
                sub_lo = -u_mul(ratio_hi, -t_lower)
            blo = dn_next(blo + dn_next(float(r_dim) - sub_hi))
            bhi = up_next(bhi + up_next(float(r_dim) - sub_lo))
        blo = max(0.0, dn_next(blo - gap(lam)))
        cap = u_div(u_mul(float(n), tau), dn_next(tau + float(n) * lam))
        bhi = min(bhi, cap)
        return blo, bhi

    # Heuristic floating-point bisection proposal
    p_mid = [0.5 * (a + b) for a, b in zip(lo_d, hi_d)]
    m_mid = [0.5 * (a + b) for a, b in mom_bounds] if r_dim > 0 else []
    a_prop, b_prop = 0.0, tau * (1.0 / r_target - 1.0 / float(n))
    for _ in range(48):
        z = 0.5 * (a_prop + b_prop)
        val = sum(pv / (pv + z) for pv in p_mid)
        if r_dim > 0:
            c_f = center + z
            q_f = radius / c_f
            if q_f >= 1.0:
                val = math.inf
            else:
                val += float(r_dim) - (z / c_f) * sum(((-q_f) ** j) * mv for j, mv in enumerate(m_mid))
        if val > r_target:
            a_prop = z
        else:
            b_prop = z

    # Step 1: Find any valid outer certified bracket [lo_lam, hi_lam] containing lambda_*
    outer = None
    for width in (5e-4, 2e-3, 1e-2, 4e-2, 8e-2):
        lo_cand = dn_next(b_prop * (1.0 - width))
        hi_cand = up_next(b_prop * (1.0 + width))
        if lo_cand > 0.0 and bounds(lo_cand)[0] >= r_target and bounds(hi_cand)[1] <= r_target:
            outer = (lo_cand, hi_cand)
            break
    if outer is None:
        return None

    # Step 2: Independently tighten lo_lam upward and hi_lam downward via certified bisection (< 0.05 ms CPU)
    lo_lam, hi_lam = outer
    # Tighten lo_lam upward while maintaining bounds(lo)[0] >= r_target
    l_in, l_out = lo_lam, hi_lam
    for _ in range(10):
        mid = 0.5 * (l_in + l_out)
        if mid <= l_in or mid >= l_out:
            break
        if bounds(mid)[0] >= r_target:
            l_in = mid
        else:
            l_out = mid
    lo_lam = l_in

    # Tighten hi_lam downward while maintaining bounds(hi)[1] <= r_target
    h_out, h_in = lo_lam, hi_lam
    for _ in range(10):
        mid = 0.5 * (h_out + h_in)
        if mid <= h_out or mid >= h_in:
            break
        if bounds(mid)[1] <= r_target:
            h_in = mid
        else:
            h_out = mid
    hi_lam = h_in

    if not (lo_lam > 0.0 and lo_lam <= hi_lam):
        return None
    damp = u_add(1.0, -sd(d_div(lo_lam, hi_lam)))
    resid = u_div(su(gap(hi_lam)), sd(r_target))
    return lo_lam, hi_lam, damp, resid


def _finalize_and_check_output(
    y: torch.Tensor,
    y_err: float,
    damp: float,
    residual: float,
    poly_err: float,
    r_target: float,
    spec: PrecisionSpec,
    input_quant_err: float = 0.0,
    precomputed_raw_n2: Optional[float] = None,
) -> tuple[Optional[torch.Tensor], dict]:
    """Check final output norm ceiling <= r_target (with safe downward shrink if needed)
    and check total certified relative error <= TOL (5%)."""
    raw_n2 = float(_sum_sq(y, spec).item()) if precomputed_raw_n2 is None else float(precomputed_raw_n2)
    y_meta = WitnessMeta.from_raw_norm2(raw_n2, y.numel(), spec, err=y_err)
    on = y_meta.n_frob
    adj = 0.0
    if on * on > r_target:
        c_n = spec.norm2_factor(y.numel())
        shrink_denom = u_mul(on, u_add(1.0, u_mul(4.0, c_n)))
        s_target = d_div(sd(r_target), shrink_denom)
        v = to_f32_scalar(s_target) if spec.dtype == torch.float32 else float(s_target)
        while v > s_target:
            v = prev_f32_scalar(v) if spec.dtype == torch.float32 else math.nextafter(v, 0.0)
        if v <= 0.0:
            return None, {"status": "numeric", "reason": "shrink_underflow"}
        y.mul_(v)
        adj = u_mul(u_add(1.0 - v, u_mul(spec.u_op, v)), on)
        raw_n2 = float(_sum_sq(y, spec).item())
        y_meta = WitnessMeta.from_raw_norm2(raw_n2, y.numel(), spec, err=u_add(y_err, adj))

    sd_r = sd(r_target)
    total = u_add(
        u_add(damp, residual),
        u_div(u_add(u_add(u_add(poly_err, y_err), adj), input_quant_err), sd_r),
    )
    norm_ok = (y_meta.n_frob * y_meta.n_frob) <= r_target
    status = "pass" if (total <= TOL and norm_ok) else "numeric"
    rec = {
        "status": status,
        "bound": total,
        "damp": damp,
        "residual": residual,
        "poly": u_div(poly_err, sd_r),
        "numeric": u_div(y_err, sd_r),
        "input_quant": u_div(input_quant_err, sd_r),
        "adjust": u_div(adj, sd_r),
        "cert_norm2_hi": y_meta.n_frob * y_meta.n_frob,
        "raw_norm2": raw_n2,
    }
    return (y if status == "pass" else None), rec


def _certify_basis_cuda(
    v: torch.Tensor,
    spec: PrecisionSpec,
    single_sync: bool = True,
    red_buf: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, WitnessMeta]:
    """Certify orthogonality defect delta = ||V^T V - I||_F < 1/2 on CUDA."""
    n, k = v.shape
    vtv = spec.matmul(v.T, v)
    eye_k = torch.eye(k, device=v.device, dtype=spec.dtype)
    diff = vtv - eye_k
    if single_sync:
        rb = red_buf if (red_buf is not None and red_buf.dtype == spec.red_dtype) else torch.empty(3, device=v.device, dtype=spec.red_dtype)
        rb[0] = _sum_sq(v, spec)
        rb[1] = _sum_sq(vtv, spec)
        rb[2] = _sum_sq(diff, spec)
        v_n2, vtv_n2, diff_n2 = rb[:3].cpu().tolist()
    else:
        v_n2 = float(_sum_sq(v, spec).item())
        vtv_n2 = float(_sum_sq(vtv, spec).item())
        diff_n2 = float(_sum_sq(diff, spec).item())
    v_meta = WitnessMeta.from_raw_norm2(v_n2, v.numel(), spec)
    vtv_err = mm_err_bound(v_meta, v_meta, n, spec)
    eye_meta = WitnessMeta(n_frob=su(float(k)), err=0.0, op=1.0)
    vtv_meta = WitnessMeta.from_raw_norm2(vtv_n2, vtv.numel(), spec, err=vtv_err)
    diff_err = sub_err_bound(vtv_meta, eye_meta, spec)
    diff_meta = WitnessMeta.from_raw_norm2(diff_n2, diff.numel(), spec, err=diff_err)
    defect = u_add(diff_meta.n_frob, diff_meta.err)
    if defect >= 0.5:
        raise ValueError(f"basis defect {defect:.4e} >= 0.5")
    return v, WitnessMeta(n_frob=v_meta.n_frob, err=defect, op=1.0)


def run_checked_gram_cuda(
    x_in: torch.Tensor,
    r_target: float,
    spec: PrecisionSpec,
    eigh_proposal_fp32: bool = False,
    input_ref_diff_frob: float = 0.0,
) -> tuple[Optional[torch.Tensor], dict]:
    """Checked full Gram eigendecomposition comparator on CUDA (`k = n, d = 0`).
    If `eigh_proposal_fp32=True` with `spec=SPECS['fp64']`, proposes eigenvectors in fast
    FP32 `torch.linalg.eigh` (~21 ms) and certifies basis + Rayleigh residual in FP64!
    """
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = spec.allow_tf32
    gemms = 0
    try:
        trans = x_in.shape[0] < x_in.shape[1]
        x = (x_in.T.contiguous() if trans else x_in).to(dtype=spec.dtype)
        m, n = x.shape
        r_f = float(r_target)
        t_raw = float(_sum_sq(x, spec).item())
        if not math.isfinite(t_raw) or t_raw <= 0.0:
            return None, {"status": "reject", "reason": "zero_or_nonfinite"}
        c_t = spec.norm2_factor(x.numel())
        tau = u_div(1.0, dn_next(1.0 - c_t))
        x_meta = WitnessMeta.from_raw_norm2(t_raw, x.numel(), spec)
        # G = X^T X / t
        g_raw = spec.matmul(x.T, x)
        gemms += 1
        g_mm_err = mm_err_bound(x_meta, x_meta, m, spec)
        g_mm_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(g_raw, spec).item()), n * n, spec, err=g_mm_err)
        inv_t, inv_t_e = inv_scalar_with_err(t_raw)
        g_raw.mul_(inv_t)
        g_err = scale_err_bound(g_mm_meta, inv_t, inv_t_e, spec)
        g_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(g_raw, spec).item()), n * n, spec, err=g_err, op=tau)

        # Symmetrize proposal only
        g_sym = 0.5 * (g_raw + g_raw.T)
        if eigh_proposal_fp32 and spec.dtype == torch.float64:
            _, v32 = torch.linalg.eigh(g_sym.float())
            v = v32.double()
        else:
            _, v = torch.linalg.eigh(g_sym)

        q, q_meta = _certify_basis_cuda(v, spec)
        gemms += 1
        gq = spec.matmul(g_raw, q)
        gemms += 1
        gq_err = mm_err_bound(g_meta, q_meta, n, spec)
        gq_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(gq, spec).item()), n * n, spec, err=gq_err, op=tau)

        # Certified diagonal Rayleigh intervals (1 sync)
        z_diag = torch.sum(q * gq, dim=0, dtype=spec.red_dtype).cpu().tolist()
        ray_e = u_add(
            u_add(u_mul(q_meta.err, gq_meta.op), u_mul(u_add(q_meta.op, q_meta.err), gq_meta.err)),
            u_mul(spec.frob_dot_factor(n), u_mul(q_meta.n_frob, gq_meta.n_frob)),
        )
        lo_d = [max(0.0, dn_next(zv - ray_e)) for zv in z_diag]
        hi_d = [up_next(zv + ray_e) for zv in z_diag]
        mid_d = [0.5 * (a + b) for a, b in zip(lo_d, hi_d)]
        d_err = su(sum(max(abs(mv - a), abs(b - mv)) ** 2 for mv, a, b in zip(mid_d, lo_d, hi_d)))
        d_t = torch.tensor(mid_d, device=x.device, dtype=spec.dtype)
        # Residual: GQ - Q * diag(mid_d)
        q_scaled = q * d_t.unsqueeze(0)
        q_sc_err = u_add(
            u_add(u_mul(spec.u_op, u_mul(q_meta.n_frob, max(abs(mv) for mv in mid_d))), u_mul(q_meta.err, max(hi_d))),
            u_mul(u_add(q_meta.op, q_meta.err), d_err),
        )
        q_sc_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(q_scaled, spec).item()), n * n, spec, err=q_sc_err)
        res_m = gq - q_scaled
        res_err = sub_err_bound(gq_meta, q_sc_meta, spec)
        res_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(res_m, spec).item()), n * n, spec, err=res_err)
        head_err2 = u_mul(u_add(res_meta.n_frob, res_meta.err), u_add(res_meta.n_frob, res_meta.err))

        ab = _bracket_and_check(lo_d, hi_d, head_err2, 0.0, 0, 0.0, 0.0, 0.0, [], 0.0, n, tau, r_f)
        if ab is None:
            return None, {"status": "bracket", "gemms": gemms}
        a_lam, b_lam, damp, residual = ab
        if u_add(damp, residual) > TOL:
            return None, {"status": "model", "bound": u_add(damp, residual), "gemms": gemms}

        # Emit output: (1/sqrt(t)) * (X @ Q) * invsqrt(d + b) @ Q^T
        pairs = [invsqrt_interval(a + b_lam, b + b_lam, spec.u_op) for a, b in zip(lo_d, hi_d)]
        diag_vals = [pv for pv, _ in pairs]
        diag_e = su(sum(pe * pe for _, pe in pairs))
        diag_op = u_div(1.0, sd(min(lo_d) + b_lam))
        dv_t = torch.tensor(diag_vals, device=x.device, dtype=spec.dtype)

        xq = spec.matmul(x, q)
        gemms += 1
        xq_err = mm_err_bound(x_meta, q_meta, n, spec)
        xq_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(xq, spec).item()), m * n, spec, err=xq_err, op=x_meta.op)

        xqd = xq * dv_t.unsqueeze(0)
        xqd_err = u_add(
            u_add(u_mul(spec.u_op, u_mul(xq_meta.n_frob, max(abs(v0) for v0 in diag_vals))), u_mul(xq_meta.err, diag_op)),
            u_mul(u_add(xq_meta.op, xq_meta.err), diag_e),
        )
        xqd_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(xqd, spec).item()), m * n, spec, err=xqd_err, op=u_mul(xq_meta.op, diag_op))

        head_out = spec.matmul(xqd, q.T)
        gemms += 1
        ho_err = mm_err_bound(xqd_meta, q_meta, n, spec)
        ho_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(head_out, spec).item()), m * n, spec, err=ho_err)

        inv_st, inv_st_e = invsqrt_interval(t_raw, t_raw, spec.u_op)
        head_out.mul_(inv_st)
        out_err = scale_err_bound(ho_meta, inv_st, inv_st_e, spec)

        # Input quantization Lipschitz charge (if input was cast from higher precision)
        iq_err = u_div(input_ref_diff_frob, sd(dn_next(t_raw * b_lam))) if input_ref_diff_frob > 0.0 else 0.0
        y_ok, rec = _finalize_and_check_output(head_out, out_err, damp, residual, 0.0, r_f, spec, input_quant_err=iq_err)
        rec["gemms"] = gemms
        if y_ok is not None and trans:
            y_ok = y_ok.T.contiguous()
        return y_ok, rec
    except (ValueError, RuntimeError) as exc:
        return None, {"status": "reject", "reason": str(exc), "gemms": gemms}
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def run_checked_svd_cuda(
    x_in: torch.Tensor,
    r_target: float,
    spec: PrecisionSpec,
    input_ref_diff_frob: float = 0.0,
) -> tuple[Optional[torch.Tensor], dict]:
    """Checked thin SVD comparator on CUDA (direct port of probe34.checked_svd with explicit CUDA spec)."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = spec.allow_tf32
    try:
        trans = x_in.shape[0] < x_in.shape[1]
        x = (x_in.T.contiguous() if trans else x_in).to(dtype=spec.dtype)
        m, n = x.shape
        r_f = float(r_target)
        t_raw = float(_sum_sq(x, spec).item())
        if not math.isfinite(t_raw) or t_raw <= 0.0:
            return None, {"status": "reject", "reason": "zero_or_nonfinite"}
        x_meta = WitnessMeta.from_raw_norm2(t_raw, x.numel(), spec)
        u_raw, s_raw, vt_raw = torch.linalg.svd(x, full_matrices=False)
        u, u_meta = _certify_basis_cuda(u_raw, spec)
        v, v_meta = _certify_basis_cuda(vt_raw.T.contiguous(), spec)
        s_list = s_raw.double().cpu().tolist()
        # Reconstruct U * s @ V^T and measure residual
        us = u * s_raw.unsqueeze(0)
        s_max = max(s_list)
        us_err = u_add(u_mul(spec.u_op, u_mul(u_meta.n_frob, s_max)), u_mul(u_meta.err, s_max))
        us_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(us, spec).item()), m * n, spec, err=us_err, op=s_max)
        recon = spec.matmul(us, v.T)
        rec_err = mm_err_bound(us_meta, v_meta, n, spec)
        rec_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(recon, spec).item()), m * n, spec, err=rec_err)
        diff = x - recon
        d_err = sub_err_bound(x_meta, rec_meta, spec)
        d_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(diff, spec).item()), m * n, spec, err=d_err)
        sv_err = u_add(d_meta.n_frob, d_meta.err)

        c_t = spec.norm2_factor(x.numel())
        t_lo = dn_next(t_raw * dn_next(1.0 - c_t))
        t_hi = up_next(t_raw * up_next(1.0 + c_t))
        lo_d = [d_div(max(0.0, dn_next(sv - sv_err)) ** 2, t_hi) for sv in s_list]
        hi_d = [u_div(up_next(sv + sv_err) ** 2, t_lo) for sv in s_list]
        p = [sv * sv / t_raw for sv in s_list]
        l_p, b_p = 0.0, 1.0 / r_f
        for _ in range(48):
            mid = 0.5 * (l_p + b_p)
            if sum(pv / (pv + mid) for pv in p) > r_f:
                l_p = mid
            else:
                b_p = mid
        bracket = None
        for width in (1e-3, 5e-3, 2e-2, 4e-2):
            l1, b1 = dn_next(b_p * (1.0 - width)), up_next(b_p * (1.0 + width))
            if l1 > 0.0 and head_bounds(lo_d, hi_d, l1)[0] >= r_f and head_bounds(lo_d, hi_d, b1)[1] <= r_f:
                bracket = (l1, b1)
                break
        if bracket is None:
            return None, {"status": "bracket"}
        l1, b1 = bracket
        pairs = [invsqrt_interval(dn_next(sv * sv + t_lo * b1), up_next(sv * sv + t_hi * b1), spec.u_op) for sv in s_list]
        c_vals = [sv * v0 for sv, (v0, _) in zip(s_list, pairs)]
        c_err = su(sum((u_add(u_mul(sv, e0), u_mul(spec.u_op, abs(c0)))) ** 2 for sv, c0, (_, e0) in zip(s_list, c_vals, pairs)))
        c_t_vec = torch.tensor(c_vals, device=x.device, dtype=spec.dtype)
        uc = u * c_t_vec.unsqueeze(0)
        uc_err = u_add(u_add(u_mul(spec.u_op, u_mul(u_meta.n_frob, max(abs(cv) for cv in c_vals))), u_mul(u_meta.err, 1.0)), u_mul(u_add(1.0, u_meta.err), c_err))
        uc_meta = WitnessMeta.from_raw_norm2(float(_sum_sq(uc, spec).item()), m * n, spec, err=uc_err, op=1.0)
        y = spec.matmul(uc, v.T)
        y_err = mm_err_bound(uc_meta, v_meta, n, spec)
        damp = u_add(1.0, -sd(d_div(l1, b1)))
        lip_err = u_div(u_add(sv_err, input_ref_diff_frob), sd(dn_next(t_lo * b1)))
        y_ok, rec = _finalize_and_check_output(y, y_err, damp, 0.0, 0.0, r_f, spec, input_quant_err=lip_err)
        if y_ok is not None and trans:
            y_ok = y_ok.T.contiguous()
        return y_ok, rec
    except (ValueError, RuntimeError) as exc:
        return None, {"status": "reject", "reason": str(exc)}
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ==================== OPTIMIZED & ABLATED CUDA CASCADE ====================

class ATG35CascadeCUDA:
    """Native CUDA Certified Adaptive Tensor Muon Cascade with Phase D optimization controls:
      - `use_workspace`: preallocated persistent GPU buffers (eliminates malloc churn)
      - `single_sync`: packed scalar reductions (1 host sync per stage instead of ~50)
      - `blocked_ps`: Paterson-Stockmeyer blocked polynomial evaluation (5 buffers, 4-5 GEMMs for d=8)
      - `reuse_state`: reuse Gram, basis Q, GQ, B, Z across cascade attempts (k, d)
      - `multi_rank_router`: supports k in {0, 1, 4, 8} from one skinny subspace pass
      - `fallback_gram_mode`: 'same_spec' | 'fp32prop_fp64check' | 'fp64' | 'none'
    """

    def __init__(
        self,
        spec: PrecisionSpec,
        m: int,
        n: int,
        device: torch.device,
        use_workspace: bool = True,
        single_sync: bool = True,
        blocked_ps: bool = True,
        reuse_state: bool = True,
        multi_rank_router: bool = True,
        fallback_gram_mode: str = "same_spec",
    ):
        self.spec = spec
        self.device = device
        self.use_workspace = use_workspace
        self.single_sync = single_sync
        self.blocked_ps = blocked_ps
        self.reuse_state = reuse_state
        self.multi_rank_router = multi_rank_router
        self.fallback_gram_mode = fallback_gram_mode
        self.ws = ATG35Workspace(m, n, device, spec, max_k=8) if use_workspace else None

    def _run_stage(
        self,
        x: torch.Tensor,
        x_orig_fp64: Optional[torch.Tensor],
        x_meta: WitnessMeta,
        t_raw: float,
        tau: float,
        g: torch.Tensor,
        g_meta: WitnessMeta,
        k: int,
        d: int,
        r_target: float,
        cache: dict,
        gemm_counter: list[int],
        sync_counter: list[int],
        input_ref_diff_frob: float = 0.0,
    ) -> tuple[Optional[torch.Tensor], dict]:
        spec = self.spec
        m, n = x.shape
        r_dim = n - k
        ws = self.ws

        # 1. Head subspace Q and deflated tail B = W G W (reused if same k!)
        cache_key = ("head", k)
        if self.reuse_state and cache_key in cache:
            q, q_meta, gq, gq_meta, lo_d, hi_d, head_err2, p_mat, p_meta, b_mat, b_meta, used_fp64_defl, stage_tau, stage_t, x_tail_mat, x_tail_meta = cache[cache_key]
        else:
            used_fp64_defl = False
            stage_tau = tau
            stage_t = t_raw
            x_tail_mat = x
            x_tail_meta = x_meta
            if k == 0:
                q = q_meta = gq = gq_meta = None
                lo_d, hi_d, head_err2 = [], [], 0.0
                p_mat = ws.eye if ws is not None else torch.eye(n, device=x.device, dtype=spec.dtype)
                p_meta = WitnessMeta(n_frob=su(float(n)), err=0.0, op=1.0)
                b_mat, b_meta = g, g_meta
            else:
                # Propose rank-k basis via 4 subspace power iterations (reuse proposal across k if available!)
                if "subspace_v" in cache and cache["subspace_v"].shape[1] >= k:
                    v = cache["subspace_v"][:, :k].contiguous()
                else:
                    k_prop = max(k, 8) if self.multi_rank_router else k
                    if ws is not None and k_prop <= ws.probe_init.shape[1]:
                        v_p = ws.probe_init[:, :k_prop].clone()
                    else:
                        gen = torch.Generator(device="cpu").manual_seed(35007)
                        v_p = torch.randn((n, k_prop), generator=gen, dtype=torch.float64).to(device=x.device, dtype=spec.dtype)
                    for _ in range(4):
                        v_p = torch.linalg.qr(spec.matmul(g, v_p), mode="reduced")[0]
                        gemm_counter[0] += 1
                    gv_p = spec.matmul(g, v_p)
                    gemm_counter[0] += 1
                    s_small = spec.matmul(v_p.T, gv_p)
                    gemm_counter[0] += 1
                    s_small = 0.5 * (s_small + s_small.T)
                    evals_p, evecs_p = torch.linalg.eigh(s_small)
                    # Sort descending so leading columns capture top spikes!
                    v_sorted = spec.matmul(v_p, evecs_p.flip(-1))
                    gemm_counter[0] += 1
                    if self.reuse_state:
                        cache["subspace_v"] = v_sorted
                        cache["subspace_evals"] = evals_p.flip(-1).double().cpu().tolist()
                        sync_counter[0] += 1
                    v = v_sorted[:, :k].contiguous()

                # Option: FP64 skinny deflation on concentrated spectra (avoids squaring condition number!)
                # Works BOTH when caller supplies FP64 x_orig_fp64 AND lazily from pure FP32 x via x.double()!
                use_defl = (
                    spec.use_fp64_skinny_deflation
                    and k > 0
                    and (g_meta.n_frob * g_meta.n_frob * n) > 25.0
                )
                if use_defl:
                    used_fp64_defl = True
                    x64_src = x_orig_fp64 if x_orig_fp64 is not None else x.double()
                    # Orthonormalize tiny n x k matrix in FP64 (~0.02 ms), compute skinny Y = X64 @ Q64,
                    # X_tail = X64 - Y @ Q64^T in FP64 (O(m*n*k) only, NO O(m*n^2) FP64 GEMM!),
                    # then form tail Gram B = fl_32(X_tail_32^T @ X_tail_32) / t64 in FP32 (~0.29 ms)!
                    s64 = SPECS["fp64"]
                    v64, _ = torch.linalg.qr(v.double(), mode="reduced")
                    q64, q64_meta = _certify_basis_cuda(v64, s64, single_sync=self.single_sync)
                    gemm_counter[0] += 1
                    sync_counter[0] += 1 if self.single_sync else 3
                    t64 = float(torch.sum(x64_src * x64_src, dtype=torch.float64).item()) if x_orig_fp64 is not None else t_raw
                    if x_orig_fp64 is not None:
                        sync_counter[0] += 1
                    c_t64 = s64.norm2_factor(m * n)
                    tau64 = u_div(1.0, dn_next(1.0 - c_t64))
                    stage_tau = tau64
                    stage_t = t64
                    x64_meta = WitnessMeta.from_raw_norm2(t64, m * n, s64)
                    y64 = torch.mm(x64_src, q64)  # m x k (tiny!)
                    xty64 = torch.mm(x64_src.T, y64)  # n x k (tiny!)
                    inv_t64, inv_t64_e = inv_scalar_with_err(t64)
                    gq64 = xty64 * inv_t64
                    yq64 = torch.mm(y64, q64.T)  # m x n skinny rank-k outer product!
                    x_tail64 = x64_src - yq64
                    xt32 = ws.X_tail_32 if ws is not None and ws.X_tail_32 is not None else torch.empty((m, n), device=x.device, dtype=torch.float32)
                    xt32.copy_(x_tail64)
                    b_raw = spec.matmul(xt32.T, xt32, out=ws.B if ws is not None else None)
                    b_raw_n2_t = _sum_sq(b_raw, spec)
                    b_raw.mul_(inv_t64)
                    gemm_counter[0] += 4

                    # Pack ALL scalar reductions + Rayleigh diag into ONE sync when single_sync=True!
                    z_diag_t = torch.sum(q64 * gq64, dim=0, dtype=torch.float64)
                    if self.single_sync:
                        rb = torch.empty(7 + k, device=x.device, dtype=torch.float64)
                        rb[0] = torch.sum(y64 * y64, dtype=torch.float64)
                        rb[1] = torch.sum(xty64 * xty64, dtype=torch.float64)
                        rb[2] = torch.sum(gq64 * gq64, dtype=torch.float64)
                        rb[3] = torch.sum(yq64 * yq64, dtype=torch.float64)
                        rb[4] = torch.sum(x_tail64 * x_tail64, dtype=torch.float64)
                        rb[5] = _sum_sq(xt32, spec).double()
                        rb[6] = b_raw_n2_t.double()
                        rb[7:7 + k] = z_diag_t
                        vals_d = rb.cpu().tolist()
                        sync_counter[0] += 1
                    else:
                        vals_d = [
                            float(torch.sum(y64 * y64, dtype=torch.float64).item()),
                            float(torch.sum(xty64 * xty64, dtype=torch.float64).item()),
                            float(torch.sum(gq64 * gq64, dtype=torch.float64).item()),
                            float(torch.sum(yq64 * yq64, dtype=torch.float64).item()),
                            float(torch.sum(x_tail64 * x_tail64, dtype=torch.float64).item()),
                            float(_sum_sq(xt32, spec).item()),
                            float(b_raw_n2_t.item()),
                        ] + z_diag_t.cpu().tolist()
                        sync_counter[0] += 8

                    y64_err = mm_err_bound(x64_meta, q64_meta, n, s64)
                    y64_meta = WitnessMeta.from_raw_norm2(vals_d[0], m * k, s64, err=y64_err, op=x64_meta.op)
                    xty64_err = mm_err_bound(x64_meta, y64_meta, m, s64)
                    xty64_meta = WitnessMeta.from_raw_norm2(vals_d[1], n * k, s64, err=xty64_err)
                    gq64_err = scale_err_bound(xty64_meta, inv_t64, inv_t64_e, s64)
                    gq64_meta = WitnessMeta.from_raw_norm2(vals_d[2], n * k, s64, err=gq64_err, op=tau64)
                    z_diag = vals_d[7:7 + k]

                    ray_e = u_add(
                        u_add(u_mul(q64_meta.err, gq64_meta.op), u_mul(u_add(q64_meta.op, q64_meta.err), gq64_meta.err)),
                        u_mul(s64.frob_dot_factor(n), u_mul(q64_meta.n_frob, gq64_meta.n_frob)),
                    )
                    lo_d = [max(0.0, dn_next(zv - ray_e)) for zv in z_diag]
                    hi_d = [up_next(zv + ray_e) for zv in z_diag]
                    mid_d = [0.5 * (a + b) for a, b in zip(lo_d, hi_d)]
                    d_err = su(sum(max(abs(mv - a), abs(b - mv)) ** 2 for mv, a, b in zip(mid_d, lo_d, hi_d)))
                    d64_t = torch.tensor(mid_d, device=x.device, dtype=torch.float64)
                    q_sc = q64 * d64_t.unsqueeze(0)
                    res_m = gq64 - q_sc

                    # Cast Q to FP32 for P = I - Q Q^T (charging cast defect!)
                    q32 = q64.float()
                    q_cast_e = u_add(q64_meta.err, u_mul(U32, q64_meta.n_frob))
                    q_meta = WitnessMeta(n_frob=u_mul(u_add(1.0, U32), q64_meta.n_frob), err=q_cast_e, op=1.0)
                    q = q32
                    gq, gq_meta = gq64.float(), gq64_meta
                    qqt = spec.matmul(q, q.T, out=ws.tmp_nn if ws is not None else None)
                    gemm_counter[0] += 1
                    eye = ws.eye if ws is not None else torch.eye(n, device=x.device, dtype=spec.dtype)
                    p_mat = torch.sub(eye, qqt, out=ws.P if ws is not None else None)

                    if self.single_sync:
                        rb2 = torch.empty(5, device=x.device, dtype=torch.float64)
                        rb2[0] = torch.sum(q_sc * q_sc, dtype=torch.float64)
                        rb2[1] = torch.sum(res_m * res_m, dtype=torch.float64)
                        rb2[2] = _sum_sq(qqt, spec).double()
                        rb2[3] = _sum_sq(p_mat, spec).double()
                        rb2[4] = _sum_sq(b_raw, spec).double()
                        v2 = rb2.cpu().tolist()
                        sync_counter[0] += 1
                    else:
                        v2 = [
                            float(torch.sum(q_sc * q_sc, dtype=torch.float64).item()),
                            float(torch.sum(res_m * res_m, dtype=torch.float64).item()),
                            float(_sum_sq(qqt, spec).item()),
                            float(_sum_sq(p_mat, spec).item()),
                            float(_sum_sq(b_raw, spec).item()),
                        ]
                        sync_counter[0] += 5

                    q_sc_err = u_add(
                        u_add(u_mul(U64, u_mul(q64_meta.n_frob, max(abs(mv) for mv in mid_d))), u_mul(q64_meta.err, max(hi_d))),
                        u_mul(u_add(q64_meta.op, q64_meta.err), d_err),
                    )
                    q_sc_meta = WitnessMeta.from_raw_norm2(v2[0], n * k, s64, err=q_sc_err)
                    res_err = sub_err_bound(gq64_meta, q_sc_meta, s64)
                    res_meta = WitnessMeta.from_raw_norm2(v2[1], n * k, s64, err=res_err)
                    head_err2 = u_mul(u_add(res_meta.n_frob, res_meta.err), u_add(res_meta.n_frob, res_meta.err))

                    yq64_err = mm_err_bound(y64_meta, q64_meta, k, s64)
                    yq64_meta = WitnessMeta.from_raw_norm2(vals_d[3], m * n, s64, err=yq64_err)
                    xt64_err = sub_err_bound(x64_meta, yq64_meta, s64)
                    xt64_meta = WitnessMeta.from_raw_norm2(vals_d[4], m * n, s64, err=xt64_err)

                    cast_err = u_mul(U32, xt64_meta.n_frob)
                    xt32_err = u_add(xt64_meta.err, cast_err)
                    xt32_meta = WitnessMeta.from_raw_norm2(vals_d[5], m * n, spec, err=xt32_err)
                    x_tail_mat = xt32
                    x_tail_meta = xt32_meta

                    b_mm_err = mm_err_bound(xt32_meta, xt32_meta, m, spec)
                    b_mm_meta = WitnessMeta.from_raw_norm2(vals_d[6], n * n, spec, err=b_mm_err)
                    b_err = scale_err_bound(b_mm_meta, inv_t64, inv_t64_e, spec)
                    b_meta = WitnessMeta.from_raw_norm2(v2[4], n * n, spec, err=b_err, op=tau64)
                    b_mat = b_raw

                    qqt_err = mm_err_bound(q_meta, q_meta, k, spec)
                    qqt_meta = WitnessMeta.from_raw_norm2(v2[2], n * n, spec, err=qqt_err, op=1.0)
                    eye_meta = WitnessMeta(n_frob=su(float(n)), err=0.0, op=1.0)
                    p_err = sub_err_bound(eye_meta, qqt_meta, spec)
                    p_meta = WitnessMeta.from_raw_norm2(v2[3], n * n, spec, err=p_err, op=1.0)
                    # Save FP64 head tensors for exact FP64 head emission!
                    cache[("head64", k)] = (q64, q64_meta, y64, y64_meta, t64)
                else:
                    # Standard working-precision certification (no FP64 matrices!)
                    q, q_meta = _certify_basis_cuda(v, spec, single_sync=self.single_sync, red_buf=ws.red_buf if ws is not None else None)
                    gemm_counter[0] += 1
                    sync_counter[0] += 1 if self.single_sync else 3
                    gq = spec.matmul(g, q)
                    qqt = spec.matmul(q, q.T, out=ws.tmp_nn if ws is not None else None)
                    eye = ws.eye if ws is not None else torch.eye(n, device=x.device, dtype=spec.dtype)
                    p_mat = torch.sub(eye, qqt, out=ws.P if ws is not None else None)
                    q_gqt = spec.matmul(q, gq.T)
                    b1 = g - q_gqt
                    qt_gq = spec.matmul(q.T, gq)
                    q_qtgq = spec.matmul(q, qt_gq)
                    rem_k = gq - q_qtgq
                    t2_m = spec.matmul(rem_k, q.T)
                    b_mat = torch.sub(b1, t2_m, out=ws.B if ws is not None else None)
                    gemm_counter[0] += 6

                    z_diag_t = torch.sum(q * gq, dim=0, dtype=spec.red_dtype)
                    if self.single_sync:
                        rb = ws.red_buf if ws is not None else torch.empty(16 + k, device=x.device, dtype=spec.red_dtype)
                        rb[0] = _sum_sq(gq, spec); rb[1] = _sum_sq(qqt, spec); rb[2] = _sum_sq(p_mat, spec)
                        rb[3] = _sum_sq(q_gqt, spec); rb[4] = _sum_sq(b1, spec); rb[5] = _sum_sq(qt_gq, spec)
                        rb[6] = _sum_sq(q_qtgq, spec); rb[7] = _sum_sq(rem_k, spec); rb[8] = _sum_sq(t2_m, spec)
                        rb[9] = _sum_sq(b_mat, spec)
                        rb[10:10 + k] = z_diag_t
                        vs = rb[:10 + k].cpu().tolist()
                        sync_counter[0] += 1
                    else:
                        vs = [
                            float(_sum_sq(gq, spec).item()), float(_sum_sq(qqt, spec).item()), float(_sum_sq(p_mat, spec).item()),
                            float(_sum_sq(q_gqt, spec).item()), float(_sum_sq(b1, spec).item()), float(_sum_sq(qt_gq, spec).item()),
                            float(_sum_sq(q_qtgq, spec).item()), float(_sum_sq(rem_k, spec).item()), float(_sum_sq(t2_m, spec).item()),
                            float(_sum_sq(b_mat, spec).item()),
                        ] + z_diag_t.cpu().tolist()
                        sync_counter[0] += 11

                    gq_err = mm_err_bound(g_meta, q_meta, n, spec)
                    gq_meta = WitnessMeta.from_raw_norm2(vs[0], n * k, spec, err=gq_err, op=tau)
                    z_diag = vs[10:10 + k]
                    ray_e = u_add(
                        u_add(u_mul(q_meta.err, gq_meta.op), u_mul(u_add(q_meta.op, q_meta.err), gq_meta.err)),
                        u_mul(spec.frob_dot_factor(n), u_mul(q_meta.n_frob, gq_meta.n_frob)),
                    )
                    lo_d = [max(0.0, dn_next(zv - ray_e)) for zv in z_diag]
                    hi_d = [up_next(zv + ray_e) for zv in z_diag]
                    mid_d = [0.5 * (a + b) for a, b in zip(lo_d, hi_d)]
                    d_err = su(sum(max(abs(mv - a), abs(b - mv)) ** 2 for mv, a, b in zip(mid_d, lo_d, hi_d)))
                    d_t = torch.tensor(mid_d, device=x.device, dtype=spec.dtype)
                    q_sc = q * d_t.unsqueeze(0)
                    res_m = gq - q_sc
                    if self.single_sync:
                        rb = ws.red_buf if ws is not None else torch.empty(4, device=x.device, dtype=spec.red_dtype)
                        rb[0] = _sum_sq(q_sc, spec); rb[1] = _sum_sq(res_m, spec)
                        qsc_n2, res_n2 = rb[:2].cpu().tolist()
                        sync_counter[0] += 1
                    else:
                        qsc_n2 = float(_sum_sq(q_sc, spec).item())
                        res_n2 = float(_sum_sq(res_m, spec).item())
                        sync_counter[0] += 2

                    q_sc_err = u_add(
                        u_add(u_mul(spec.u_op, u_mul(q_meta.n_frob, max(abs(mv) for mv in mid_d))), u_mul(q_meta.err, max(hi_d))),
                        u_mul(u_add(q_meta.op, q_meta.err), d_err),
                    )
                    q_sc_meta = WitnessMeta.from_raw_norm2(qsc_n2, n * k, spec, err=q_sc_err)
                    res_err = sub_err_bound(gq_meta, q_sc_meta, spec)
                    res_meta = WitnessMeta.from_raw_norm2(res_n2, n * k, spec, err=res_err)
                    head_err2 = u_mul(u_add(res_meta.n_frob, res_meta.err), u_add(res_meta.n_frob, res_meta.err))

                    qqt_err = mm_err_bound(q_meta, q_meta, k, spec)
                    qqt_meta = WitnessMeta.from_raw_norm2(vs[1], n * n, spec, err=qqt_err, op=1.0)
                    eye_meta = WitnessMeta(n_frob=su(float(n)), err=0.0, op=1.0)
                    p_err = sub_err_bound(eye_meta, qqt_meta, spec)
                    p_meta = WitnessMeta.from_raw_norm2(vs[2], n * n, spec, err=p_err, op=1.0)

                    q_gqt_err = mm_err_bound(q_meta, gq_meta, k, spec)
                    q_gqt_meta = WitnessMeta.from_raw_norm2(vs[3], n * n, spec, err=q_gqt_err)
                    b1_err = sub_err_bound(g_meta, q_gqt_meta, spec)
                    b1_meta = WitnessMeta.from_raw_norm2(vs[4], n * n, spec, err=b1_err)

                    qt_gq_err = mm_err_bound(q_meta, gq_meta, n, spec)
                    qt_gq_meta = WitnessMeta.from_raw_norm2(vs[5], k * k, spec, err=qt_gq_err, op=tau)
                    q_qtgq_err = mm_err_bound(q_meta, qt_gq_meta, k, spec)
                    q_qtgq_meta = WitnessMeta.from_raw_norm2(vs[6], n * k, spec, err=q_qtgq_err)
                    rem_k_err = sub_err_bound(gq_meta, q_qtgq_meta, spec)
                    rem_k_meta = WitnessMeta.from_raw_norm2(vs[7], n * k, spec, err=rem_k_err)
                    t2_err = mm_err_bound(rem_k_meta, q_meta, k, spec)
                    t2_meta = WitnessMeta.from_raw_norm2(vs[8], n * n, spec, err=t2_err)
                    b_err = sub_err_bound(b1_meta, t2_meta, spec)
                    b_meta = WitnessMeta.from_raw_norm2(vs[9], n * n, spec, err=b_err, op=tau)

            if self.reuse_state:
                cache[cache_key] = (q, q_meta, gq, gq_meta, lo_d, hi_d, head_err2, p_mat, p_meta, b_mat, b_meta, used_fp64_defl, stage_tau, stage_t, x_tail_mat, x_tail_meta)

        # 2. Certified tail spectral interval [low, high] and recentered Z = (B - c0 P) / rho
        z_key = ("z", k, d > 0)
        if self.reuse_state and z_key in cache:
            z_mat, z_meta, center, radius, low_spec, high_spec = cache[z_key]
        else:
            if k == 0 and "g_trace" in cache:
                b_tr, b_dsq = cache["g_trace"]
            elif self.single_sync:
                rb = ws.red_buf if ws is not None else torch.empty(4, device=x.device, dtype=spec.red_dtype)
                rb[0] = _trace(b_mat, spec)
                rb[1] = _diag_sq(b_mat, spec)
                b_tr, b_dsq = rb[:2].cpu().tolist()
                sync_counter[0] += 1
            else:
                b_tr = float(_trace(b_mat, spec).item())
                b_dsq = float(_diag_sq(b_mat, spec).item())
                sync_counter[0] += 2

            bl, bh = trace_bounds(b_tr, b_dsq, n, b_meta, spec)
            mean_val = max(0.0, 0.5 * (bl + bh) / float(r_dim))
            # center_mat = B - mean_val * P
            p_sc_err = scale_err_bound(p_meta, mean_val, 0.0, spec)
            p_sc_meta = WitnessMeta(n_frob=scaled_norm_upper(p_meta.n_frob, mean_val, spec), err=p_sc_err, op=mean_val)
            c_mat = torch.add(b_mat, p_mat, alpha=-mean_val, out=ws.tmp_nn if ws is not None else None)
            c_err = sub_err_bound(b_meta, p_sc_meta, spec)

            if d > 0:
                c2_mat = spec.matmul(c_mat, c_mat, out=ws.Z2 if ws is not None else None)
                gemm_counter[0] += 1
                if self.single_sync:
                    rb = ws.red_buf if ws is not None else torch.empty(4, device=x.device, dtype=spec.red_dtype)
                    rb[0] = _sum_sq(c_mat, spec)
                    rb[1] = _sum_sq(c2_mat, spec)
                    c_n2, c2_n2 = rb[:2].cpu().tolist()
                    sync_counter[0] += 1
                else:
                    c_n2 = float(_sum_sq(c_mat, spec).item())
                    c2_n2 = float(_sum_sq(c2_mat, spec).item())
                    sync_counter[0] += 2
                c_meta = WitnessMeta.from_raw_norm2(c_n2, n * n, spec, err=c_err)
                rho = u_add(c_meta.n_frob, c_meta.err)
                c2_err = mm_err_bound(c_meta, c_meta, n, spec)
                c2_meta = WitnessMeta.from_raw_norm2(c2_n2, n * n, spec, err=c2_err)
                rho = min(rho, su(u_add(c2_meta.n_frob, c2_meta.err)))
            else:
                c_n2 = float(_sum_sq(c_mat, spec).item())
                sync_counter[0] += 1
                c_meta = WitnessMeta.from_raw_norm2(c_n2, n * n, spec, err=c_err)
                rho = u_add(c_meta.n_frob, c_meta.err)

            low_spec = max(0.0, dn_next(mean_val - rho))
            high_spec = min(stage_tau, up_next(mean_val + rho))
            if high_spec < low_spec:
                return None, {"status": "reject", "reason": "bad_spectral_interval"}
            center = 0.5 * (low_spec + high_spec)
            radius = max(0.5 * (high_spec - low_spec), 2.0 ** -50)

            # Z = (B - center * P) / radius
            pc_err = scale_err_bound(p_meta, center, 0.0, spec)
            pc_meta = WitnessMeta(n_frob=scaled_norm_upper(p_meta.n_frob, center, spec), err=pc_err, op=center)
            z_raw = torch.add(b_mat, p_mat, alpha=-center, out=ws.Z if ws is not None else None)
            z_sub_err = sub_err_bound(b_meta, pc_meta, spec)
            inv_rad, inv_rad_e = inv_scalar_with_err(radius)
            z_mat = z_raw
            if self.single_sync and (d == 0 or (self.blocked_ps and d in (4, 8))):
                # Defer sync of z_sub_n2 & z_n2 into Step 3 so Z + Z2..Z4 share ONE single sync!
                z_sub_n2_t = _sum_sq(z_raw, spec)
                z_raw.mul_(inv_rad)
                z_n2_t = _sum_sq(z_raw, spec)
                z_deferred = (z_sub_n2_t, z_n2_t, z_sub_err, inv_rad, inv_rad_e)
                z_meta = None
            else:
                if self.single_sync:
                    rb = ws.red_buf if ws is not None else torch.empty(4, device=x.device, dtype=spec.red_dtype)
                    rb[0] = _sum_sq(z_raw, spec)
                    z_raw.mul_(inv_rad)
                    rb[1] = _sum_sq(z_raw, spec)
                    z_sub_n2, z_n2 = rb[:2].cpu().tolist()
                    sync_counter[0] += 1
                else:
                    z_sub_n2 = float(_sum_sq(z_raw, spec).item())
                    z_raw.mul_(inv_rad)
                    z_n2 = float(_sum_sq(z_raw, spec).item())
                    sync_counter[0] += 2
                z_sub_meta = WitnessMeta.from_raw_norm2(z_sub_n2, n * n, spec, err=z_sub_err)
                z_err = scale_err_bound(z_sub_meta, inv_rad, inv_rad_e, spec)
                z_meta = WitnessMeta.from_raw_norm2(z_n2, n * n, spec, err=z_err, op=1.0)
                z_deferred = None
                if self.reuse_state:
                    cache[z_key] = (z_mat, z_meta, center, radius, low_spec, high_spec)
        if "z_deferred" not in locals():
            z_deferred = None

        # 3. Polynomial powers & doubled trace moments (Paterson-Stockmeyer blocked OR sequential!)
        if d == 0:
            if self.single_sync:
                rb = ws.red_buf if ws is not None else torch.empty(4, device=x.device, dtype=spec.red_dtype)
                if z_deferred is not None:
                    rb[0] = z_deferred[0]
                    rb[1] = z_deferred[1]
                    rb[2] = _trace(z_mat, spec)
                    rb[3] = _diag_sq(z_mat, spec)
                    z_sub_n2, z_n2, z_tr, z_dsq = rb[:4].cpu().tolist()
                    z_sub_meta = WitnessMeta.from_raw_norm2(z_sub_n2, n * n, spec, err=z_deferred[2])
                    z_err = scale_err_bound(z_sub_meta, z_deferred[3], z_deferred[4], spec)
                    z_meta = WitnessMeta.from_raw_norm2(z_n2, n * n, spec, err=z_err, op=1.0)
                    if self.reuse_state:
                        cache[z_key] = (z_mat, z_meta, center, radius, low_spec, high_spec)
                else:
                    rb[0] = _trace(z_mat, spec)
                    rb[1] = _diag_sq(z_mat, spec)
                    z_tr, z_dsq = rb[:2].cpu().tolist()
                sync_counter[0] += 1
            else:
                z_tr = float(_trace(z_mat, spec).item())
                z_dsq = float(_diag_sq(z_mat, spec).item())
                sync_counter[0] += 2
            m1 = trace_bounds(z_tr, z_dsq, n, z_meta, spec)
            m2_hi = min(float(r_dim), u_mul(u_add(z_meta.n_frob, z_meta.err), u_add(z_meta.n_frob, z_meta.err)))
            mom_bounds = [(float(r_dim), float(r_dim)), m1, (0.0, m2_hi)]
            moment_even = m2_hi
            powers_bundle = None
        elif self.blocked_ps and d in (4, 8):
            # BLOCKED PATERSON-STOCKMEYER BABY-STEP / GIANT-STEP (5 matrices max, 3 GEMMs for d=4, 4 GEMMs for d=8!)
            ps_key = ("ps4", k)
            if self.reuse_state and ps_key in cache:
                z2, z2_m, z3, z3_m, z4, z4_m, mom_0_8 = cache[ps_key]
            else:
                z2 = spec.matmul(z_mat, z_mat, out=ws.Z2 if ws is not None else None)
                z3 = spec.matmul(z2, z_mat, out=ws.Z3 if ws is not None else None)
                z4 = spec.matmul(z2, z2, out=ws.Z4 if ws is not None else None)
                gemm_counter[0] += 3
                # Pack ALL scalar reductions for Z..Z4 & doubled moments m5..m8 into ONE single GPU->CPU sync!
                if self.single_sync:
                    rb = ws.red_buf if ws is not None else torch.empty(18, device=x.device, dtype=spec.red_dtype)
                    rb[0] = _sum_sq(z2, spec); rb[1] = _sum_sq(z3, spec); rb[2] = _sum_sq(z4, spec)
                    rb[3] = _trace(z_mat, spec); rb[4] = _diag_sq(z_mat, spec)
                    rb[5] = _trace(z2, spec); rb[6] = _diag_sq(z2, spec)
                    rb[7] = _trace(z3, spec); rb[8] = _diag_sq(z3, spec)
                    rb[9] = _trace(z4, spec); rb[10] = _diag_sq(z4, spec)
                    rb[11] = _frob_dot(z4, z_mat, spec)
                    rb[12] = _frob_dot(z4, z2, spec)
                    rb[13] = _frob_dot(z4, z3, spec)
                    if z_deferred is not None:
                        rb[14] = z_deferred[0]
                        rb[15] = z_deferred[1]
                        vals = rb[:16].cpu().tolist()
                        z_sub_meta = WitnessMeta.from_raw_norm2(vals[14], n * n, spec, err=z_deferred[2])
                        z_err = scale_err_bound(z_sub_meta, z_deferred[3], z_deferred[4], spec)
                        z_meta = WitnessMeta.from_raw_norm2(vals[15], n * n, spec, err=z_err, op=1.0)
                        if self.reuse_state:
                            cache[z_key] = (z_mat, z_meta, center, radius, low_spec, high_spec)
                    else:
                        vals = rb[:14].cpu().tolist()
                    sync_counter[0] += 1
                else:
                    vals = [
                        float(_sum_sq(z2, spec).item()), float(_sum_sq(z3, spec).item()), float(_sum_sq(z4, spec).item()),
                        float(_trace(z_mat, spec).item()), float(_diag_sq(z_mat, spec).item()),
                        float(_trace(z2, spec).item()), float(_diag_sq(z2, spec).item()),
                        float(_trace(z3, spec).item()), float(_diag_sq(z3, spec).item()),
                        float(_trace(z4, spec).item()), float(_diag_sq(z4, spec).item()),
                        float(_frob_dot(z4, z_mat, spec).item()), float(_frob_dot(z4, z2, spec).item()),
                        float(_frob_dot(z4, z3, spec).item()),
                    ]
                    sync_counter[0] += 14

                z2_err = mm_err_bound(z_meta, z_meta, n, spec)
                z2_m = WitnessMeta.from_raw_norm2(vals[0], n * n, spec, err=z2_err, op=1.0)
                z3_err = mm_err_bound(z2_m, z_meta, n, spec)
                z3_m = WitnessMeta.from_raw_norm2(vals[1], n * n, spec, err=z3_err, op=1.0)
                z4_err = mm_err_bound(z2_m, z2_m, n, spec)
                z4_m = WitnessMeta.from_raw_norm2(vals[2], n * n, spec, err=z4_err, op=1.0)

                mom_0_8 = [
                    (float(r_dim), float(r_dim)),
                    trace_bounds(vals[3], vals[4], n, z_meta, spec),
                    trace_bounds(vals[5], vals[6], n, z2_m, spec),
                    trace_bounds(vals[7], vals[8], n, z3_m, spec),
                    trace_bounds(vals[9], vals[10], n, z4_m, spec),
                    frob_inner_bounds(vals[11], z4_m, z_meta, n, r_dim, spec),
                    frob_inner_bounds(vals[12], z4_m, z2_m, n, r_dim, spec),
                    frob_inner_bounds(vals[13], z4_m, z3_m, n, r_dim, spec),
                    frob_inner_bounds(vals[2], z4_m, z4_m, n, r_dim, spec),  # m_8 = ||Z4||_F^2 !
                ]
                if self.reuse_state:
                    cache[ps_key] = (z2, z2_m, z3, z3_m, z4, z4_m, mom_0_8)

            if d == 4:
                mom_bounds = mom_0_8
                moment_even = max(0.0, mom_bounds[-1][1])
                powers_bundle = ("ps4", (p_mat, p_meta, z_mat, z_meta, z2, z2_m, z3, z3_m, z4, z4_m))
            else:
                # Upgrade to d=8 with ONLY ONE giant-step GEMM: Z8 = Z4 @ Z4!
                z8 = spec.matmul(z4, z4, out=ws.Z8 if ws is not None else None)
                gemm_counter[0] += 1
                if self.single_sync:
                    rb = ws.red_buf if ws is not None else torch.empty(8, device=x.device, dtype=spec.red_dtype)
                    rb[0] = _sum_sq(z8, spec)
                    rb[1] = _frob_dot(z8, z_mat, spec)
                    rb[2] = _frob_dot(z8, z2, spec)
                    rb[3] = _frob_dot(z8, z3, spec)
                    rb[4] = _frob_dot(z8, z4, spec)
                    v8 = rb[:5].cpu().tolist()
                    sync_counter[0] += 1
                else:
                    v8 = [
                        float(_sum_sq(z8, spec).item()),
                        float(_frob_dot(z8, z_mat, spec).item()),
                        float(_frob_dot(z8, z2, spec).item()),
                        float(_frob_dot(z8, z3, spec).item()),
                        float(_frob_dot(z8, z4, spec).item()),
                    ]
                    sync_counter[0] += 5
                z8_err = mm_err_bound(z4_m, z4_m, n, spec)
                z8_m = WitnessMeta.from_raw_norm2(v8[0], n * n, spec, err=z8_err, op=1.0)
                mom_bounds = mom_0_8 + [
                    frob_inner_bounds(v8[1], z8_m, z_meta, n, r_dim, spec),   # m_9
                    frob_inner_bounds(v8[2], z8_m, z2_m, n, r_dim, spec),     # m_10
                    frob_inner_bounds(v8[3], z8_m, z3_m, n, r_dim, spec),     # m_11
                    frob_inner_bounds(v8[4], z8_m, z4_m, n, r_dim, spec),     # m_12
                ]
                m16_bounds = frob_inner_bounds(v8[0], z8_m, z8_m, n, r_dim, spec)
                # For remainder beyond m_12, use m_12; for d=8 direction weighted tail error, use exact m_16!
                moment_even = max(0.0, mom_bounds[-1][1])
                m16_hi = max(0.0, m16_bounds[1])
                powers_bundle = ("ps8", (p_mat, p_meta, z_mat, z_meta, z2, z2_m, z3, z3_m, z4, z4_m, z8, z8_m, m16_hi))
        else:
            # Sequential ATG-34 power basis Z^0..Z^d (unblocked baseline for Phase D ablation!)
            pows = [(p_mat, p_meta), (z_mat, z_meta)]
            for j in range(2, d + 1):
                nxt = spec.matmul(z_mat, pows[-1][0])
                gemm_counter[0] += 1
                nxt_err = mm_err_bound(z_meta, pows[-1][1], n, spec)
                nxt_n2 = float(_sum_sq(nxt, spec).item())
                sync_counter[0] += 1
                pows.append((nxt, WitnessMeta.from_raw_norm2(nxt_n2, n * n, spec, err=nxt_err, op=1.0)))
            mom_bounds = [(float(r_dim), float(r_dim))]
            for j in range(1, d + 1):
                tr_j = float(_trace(pows[j][0], spec).item())
                dsq_j = float(_diag_sq(pows[j][0], spec).item())
                sync_counter[0] += 2
                mom_bounds.append(trace_bounds(tr_j, dsq_j, n, pows[j][1], spec))
            ad, ad_m = pows[d]
            for j in range(1, d + 1):
                dot_j = float(_frob_dot(ad, pows[j][0], spec).item())
                sync_counter[0] += 1
                mom_bounds.append(frob_inner_bounds(dot_j, ad_m, pows[j][1], n, r_dim, spec))
            moment_even = max(0.0, mom_bounds[-1][1])
            powers_bundle = ("seq", pows)

        # 4. Bracket root lambda_* for R(lambda) = r_target
        ab = _bracket_and_check(
            lo_d, hi_d, head_err2, head_err2 if k > 0 else 0.0,
            r_dim, center, radius, low_spec, mom_bounds, moment_even, n, stage_tau, r_target,
        )
        if ab is None:
            return None, {"status": "bracket"}
        a_lam, b_lam, damp, residual = ab
        if u_add(damp, residual) > TOL:
            return None, {"status": "model", "bound": u_add(damp, residual)}

        # 5. Emit full direction D = (1/sqrt(t)) * (Head + Tail)
        c_lo_t = dn_next(center + b_lam)
        c_hi_t = up_next(center + b_lam)
        q_lo_t = d_div(radius, c_hi_t)
        q_hi_t = u_div(radius, c_lo_t)
        if q_hi_t >= 1.0:
            return None, {"status": "reject", "reason": "series_domain"}

        # Certified outward intervals for Taylor coefficients c_j = (-q)^j * binom(2j,j)/4^j
        coefs = [1.0]
        coef_errs = [0.0]
        mag_lo, mag_hi = 1.0, 1.0
        for j in range(1, d + 1):
            fac_lo = d_div(float(2 * j - 1), float(2 * j))
            fac_hi = u_div(float(2 * j - 1), float(2 * j))
            mag_lo = max(0.0, dn_next(dn_next(mag_lo * q_lo_t) * fac_lo))
            mag_hi = u_mul(u_mul(mag_hi, q_hi_t), fac_hi)
            sign = -1.0 if (j % 2 == 1) else 1.0
            c_mid = sign * 0.5 * (mag_lo + mag_hi)
            c_err = max(abs(abs(c_mid) - mag_lo), abs(mag_hi - abs(c_mid)))
            coefs.append(c_mid)
            coef_errs.append(c_err)

        # Build polynomial P_d(Z) and track exact Frobenius error
        if d == 0:
            poly_mat = p_mat
            poly_meta = p_meta
            m_dir_even = moment_even
        elif powers_bundle[0] == "ps4":
            p0, p0m, z1, z1m, z2, z2m, z3, z3m, z4, z4m = powers_bundle[1]
            # Fused accumulation in workspace Q0
            poly_mat = ws.Q0 if ws is not None else torch.empty_like(p0)
            poly_mat.copy_(p0)
            acc_meta = p0m
            for idx, (zm, zmm) in enumerate(((z1, z1m), (z2, z2m), (z3, z3m), (z4, z4m)), start=1):
                cj, ce = coefs[idx], coef_errs[idx]
                poly_mat.add_(zm, alpha=cj)
                sc_e = scale_err_bound(zmm, cj, ce, spec)
                sc_n = scaled_norm_upper(zmm.n_frob, cj, spec)
                acc_err = u_add(u_add(acc_meta.err, sc_e), u_mul(spec.u_op, u_add(acc_meta.n_frob, sc_n)))
                acc_meta = WitnessMeta(
                    n_frob=u_mul(u_add(1.0, spec.u_op), u_add(acc_meta.n_frob, sc_n)),
                    err=acc_err,
                    op=u_add(acc_meta.op, u_add(abs(cj), ce)),
                )
            pn2 = float(_sum_sq(poly_mat, spec).item())
            sync_counter[0] += 1
            poly_meta = WitnessMeta.from_raw_norm2(pn2, n * n, spec, err=acc_meta.err, op=acc_meta.op)
            m_dir_even = moment_even
        elif powers_bundle[0] == "ps8":
            p0, p0m, z1, z1m, z2, z2m, z3, z3m, z4, z4m, z8, z8m, m16_hi = powers_bundle[1]
            # Q0 = c0*P + c1*Z + c2*Z2 + c3*Z3
            q0 = ws.Q0 if ws is not None else torch.empty_like(p0)
            q0.copy_(p0)
            q0m = p0m
            for idx, (zm, zmm) in enumerate(((z1, z1m), (z2, z2m), (z3, z3m)), start=1):
                cj, ce = coefs[idx], coef_errs[idx]
                q0.add_(zm, alpha=cj)
                sc_e = scale_err_bound(zmm, cj, ce, spec)
                sc_n = scaled_norm_upper(zmm.n_frob, cj, spec)
                q0m = WitnessMeta(
                    n_frob=u_mul(u_add(1.0, spec.u_op), u_add(q0m.n_frob, sc_n)),
                    err=u_add(u_add(q0m.err, sc_e), u_mul(spec.u_op, u_add(q0m.n_frob, sc_n))),
                    op=u_add(q0m.op, u_add(abs(cj), ce)),
                )
            # Q1 = c4*P + c5*Z + c6*Z2 + c7*Z3
            q1 = ws.Q1 if ws is not None else torch.empty_like(p0)
            torch.mul(p0, coefs[4], out=q1)
            q1m = WitnessMeta(
                n_frob=scaled_norm_upper(p0m.n_frob, coefs[4], spec),
                err=scale_err_bound(p0m, coefs[4], coef_errs[4], spec),
                op=u_add(abs(coefs[4]), coef_errs[4]),
            )
            for idx, (zm, zmm) in enumerate(((z1, z1m), (z2, z2m), (z3, z3m)), start=5):
                cj, ce = coefs[idx], coef_errs[idx]
                q1.add_(zm, alpha=cj)
                sc_e = scale_err_bound(zmm, cj, ce, spec)
                sc_n = scaled_norm_upper(zmm.n_frob, cj, spec)
                q1m = WitnessMeta(
                    n_frob=u_mul(u_add(1.0, spec.u_op), u_add(q1m.n_frob, sc_n)),
                    err=u_add(u_add(q1m.err, sc_e), u_mul(spec.u_op, u_add(q1m.n_frob, sc_n))),
                    op=u_add(q1m.op, u_add(abs(cj), ce)),
                )
            # P_8 = Q0 + Z4 @ Q1 + c8 * Z8 (1 single square GEMM!)
            z4q1 = spec.matmul(z4, q1, out=ws.tmp_nn if ws is not None else None)
            gemm_counter[0] += 1
            if self.single_sync:
                rb = ws.red_buf if ws is not None else torch.empty(4, device=x.device, dtype=spec.red_dtype)
                rb[0] = _sum_sq(q0, spec); rb[1] = _sum_sq(q1, spec); rb[2] = _sum_sq(z4q1, spec)
                q0_n2, q1_n2, z4q1_n2 = rb[:3].cpu().tolist()
                sync_counter[0] += 1
            else:
                q0_n2 = float(_sum_sq(q0, spec).item())
                q1_n2 = float(_sum_sq(q1, spec).item())
                z4q1_n2 = float(_sum_sq(z4q1, spec).item())
                sync_counter[0] += 3
            q0m = WitnessMeta.from_raw_norm2(q0_n2, n * n, spec, err=q0m.err, op=q0m.op)
            q1m = WitnessMeta.from_raw_norm2(q1_n2, n * n, spec, err=q1m.err, op=q1m.op)
            z4q1_err = mm_err_bound(z4m, q1m, n, spec)
            z4q1m = WitnessMeta.from_raw_norm2(z4q1_n2, n * n, spec, err=z4q1_err, op=q1m.op)

            q0.add_(z4q1)
            q01_err = sub_err_bound(q0m, z4q1m, spec)
            q01_n = u_mul(u_add(1.0, spec.u_op), u_add(q0m.n_frob, z4q1m.n_frob))
            q0.add_(z8, alpha=coefs[8])
            c8_e = scale_err_bound(z8m, coefs[8], coef_errs[8], spec)
            c8_n = scaled_norm_upper(z8m.n_frob, coefs[8], spec)
            poly_err_tot = u_add(u_add(q01_err, c8_e), u_mul(spec.u_op, u_add(q01_n, c8_n)))
            pn2 = float(_sum_sq(q0, spec).item())
            sync_counter[0] += 1
            poly_mat = q0
            poly_meta = WitnessMeta.from_raw_norm2(
                pn2, n * n, spec, err=poly_err_tot,
                op=u_add(u_add(q0m.op, z4q1m.op), u_add(abs(coefs[8]), coef_errs[8])),
            )
            m_dir_even = m16_hi
        else:
            pows = powers_bundle[1]
            poly_mat = pows[0][0].clone()
            acc_meta = pows[0][1]
            for j in range(1, d + 1):
                cj, ce = coefs[j], coef_errs[j]
                zm, zmm = pows[j]
                poly_mat.add_(zm, alpha=cj)
                sc_e = scale_err_bound(zmm, cj, ce, spec)
                sc_n = scaled_norm_upper(zmm.n_frob, cj, spec)
                acc_meta = WitnessMeta(
                    n_frob=u_mul(u_add(1.0, spec.u_op), u_add(acc_meta.n_frob, sc_n)),
                    err=u_add(u_add(acc_meta.err, sc_e), u_mul(spec.u_op, u_add(acc_meta.n_frob, sc_n))),
                    op=u_add(acc_meta.op, u_add(abs(cj), ce)),
                )
            pn2 = float(_sum_sq(poly_mat, spec).item())
            sync_counter[0] += 1
            poly_meta = WitnessMeta.from_raw_norm2(pn2, n * n, spec, err=acc_meta.err, op=acc_meta.op)
            m_dir_even = moment_even

        # Weighted L2 Taylor tail error: sqrt((u/c) * m_2d) * binom(2(d+1), d+1)/4^(d+1) * q^(d+1)/(1-q)
        b_next = u_div(float(math.comb(2 * (d + 1), d + 1)), float(4 ** (d + 1)))
        q_pow_d1 = 1.0
        for _ in range(d + 1):
            q_pow_d1 = u_mul(q_pow_d1, q_hi_t)
        poly_analytic_err = u_mul(
            su(u_mul(u_div(high_spec, c_lo_t), m_dir_even)),
            u_div(u_mul(b_next, q_pow_d1), dn_next(1.0 - q_hi_t)),
        )

        # Scale P_d by c^(-1/2) and apply to X (or deflated X_tail when used_fp64_defl=True!)
        vc, vc_e = invsqrt_interval(c_lo_t, c_hi_t, spec.u_op)
        if d == 0:
            poly_scaled = poly_mat * vc
        else:
            poly_mat.mul_(vc)
            poly_scaled = poly_mat
        ps_err = scale_err_bound(poly_meta, vc, vc_e, spec)
        ps_meta = WitnessMeta(
            n_frob=scaled_norm_upper(poly_meta.n_frob, vc, spec),
            err=ps_err,
            op=u_mul(u_add(abs(vc), vc_e), poly_meta.op),
        )

        # Tighten exact operator-norm bound on X_tail (or X) using the ALREADY-CERTIFIED spectral cap high_spec!
        # Since B = (1/stage_t) X_tail^T X_tail satisfies ||B||_op <= high_spec:
        #   * k == 0 or used_fp64_defl: ||X_tail||_op <= sqrt(stage_t * high_spec)
        #   * k > 0 (undeflated):       ||G||_op <= max(max(hi_d), high_spec) + sqrt(head_err2)
        if k == 0 or used_fp64_defl:
            x_op_tight = su(u_mul(stage_t, high_spec))
        else:
            g_op_cap = u_add(max(max(hi_d), high_spec), su(head_err2))
            x_op_tight = su(u_mul(stage_t, g_op_cap))
        x_tail_meta_tight = WitnessMeta(
            n_frob=x_tail_meta.n_frob,
            err=x_tail_meta.err,
            op=min(x_tail_meta.op, x_op_tight),
        )

        tail_out = spec.matmul(x_tail_mat, poly_scaled, out=ws.out_mn if ws is not None else None)
        gemm_counter[0] += 1
        tail_err = mm_err_bound(x_tail_meta_tight, ps_meta, n, spec)
        inv_st, inv_st_e = invsqrt_interval(stage_t, stage_t, spec.u_op)
        precomp_final_n2: Optional[float] = None

        # Combine with rank-k head direction if k > 0
        if k > 0:
            tail_n2_t = _sum_sq(tail_out, spec)
            pairs = [invsqrt_interval(a + b_lam, b + b_lam, U64 if used_fp64_defl else spec.u_op) for a, b in zip(lo_d, hi_d)]
            d_vals = [pv for pv, _ in pairs]
            d_e = su(sum(pe * pe for _, pe in pairs))
            d_op = u_div(1.0, sd(min(lo_d) + b_lam))
            if used_fp64_defl and ("head64", k) in cache:
                s64 = SPECS["fp64"]
                q64, q64_m, y64, y64_m, t64 = cache[("head64", k)]
                dv64 = torch.tensor(d_vals, device=x.device, dtype=torch.float64)
                y64d = y64 * dv64.unsqueeze(0)
                h64 = torch.mm(y64d, q64.T)
                gemm_counter[0] += 1
                head_out = ws.head_mn if ws is not None else torch.empty((m, n), device=x.device, dtype=spec.dtype)
                head_out.copy_(h64)
                tail_out.add_(head_out)
                comb_n2_t = _sum_sq(tail_out, spec)
                tail_out.mul_(inv_st)
                final_n2_t = _sum_sq(tail_out, spec)
                if self.single_sync:
                    rb = torch.empty(5, device=x.device, dtype=torch.float64)
                    rb[0] = tail_n2_t.double()
                    rb[1] = torch.sum(y64d * y64d, dtype=torch.float64)
                    rb[2] = torch.sum(h64 * h64, dtype=torch.float64)
                    rb[3] = comb_n2_t.double()
                    rb[4] = final_n2_t.double()
                    tail_n2, y64d_n2, h64_n2, comb_n2, precomp_final_n2 = rb.cpu().tolist()
                    sync_counter[0] += 1
                else:
                    tail_n2 = float(tail_n2_t.item())
                    y64d_n2 = float(torch.sum(y64d * y64d, dtype=torch.float64).item())
                    h64_n2 = float(torch.sum(h64 * h64, dtype=torch.float64).item())
                    comb_n2 = float(comb_n2_t.item())
                    precomp_final_n2 = float(final_n2_t.item())
                    sync_counter[0] += 5
                tail_meta = WitnessMeta.from_raw_norm2(tail_n2, m * n, spec, err=tail_err)
                y64d_e = u_add(u_add(u_mul(U64, u_mul(y64_m.n_frob, max(abs(v0) for v0 in d_vals))), u_mul(y64_m.err, d_op)), u_mul(u_add(y64_m.op, y64_m.err), d_e))
                y64d_m = WitnessMeta.from_raw_norm2(y64d_n2, m * k, s64, err=y64d_e, op=u_mul(y64_m.op, d_op))
                h64_e = mm_err_bound(y64d_m, q64_m, k, s64)
                h64_m = WitnessMeta.from_raw_norm2(h64_n2, m * n, s64, err=h64_e)
                head_e_cast = u_add(h64_m.err, u_mul(U32, h64_m.n_frob))
                head_meta = WitnessMeta(n_frob=u_mul(u_add(1.0, U32), h64_m.n_frob), err=head_e_cast, op=h64_m.op)
            else:
                xq = spec.matmul(x, q)
                dv_t = torch.tensor(d_vals, device=x.device, dtype=spec.dtype)
                xqd = xq * dv_t.unsqueeze(0)
                head_out = spec.matmul(xqd, q.T, out=ws.head_mn if ws is not None else None)
                gemm_counter[0] += 2
                tail_out.add_(head_out)
                comb_n2_t = _sum_sq(tail_out, spec)
                tail_out.mul_(inv_st)
                final_n2_t = _sum_sq(tail_out, spec)
                if self.single_sync:
                    rb = ws.red_buf if ws is not None else torch.empty(6, device=x.device, dtype=spec.red_dtype)
                    rb[0] = tail_n2_t; rb[1] = _sum_sq(xq, spec); rb[2] = _sum_sq(xqd, spec)
                    rb[3] = _sum_sq(head_out, spec); rb[4] = comb_n2_t; rb[5] = final_n2_t
                    tail_n2, xq_n2, xqd_n2, ho_n2, comb_n2, precomp_final_n2 = rb[:6].cpu().tolist()
                    sync_counter[0] += 1
                else:
                    tail_n2 = float(tail_n2_t.item())
                    xq_n2 = float(_sum_sq(xq, spec).item())
                    xqd_n2 = float(_sum_sq(xqd, spec).item())
                    ho_n2 = float(_sum_sq(head_out, spec).item())
                    comb_n2 = float(comb_n2_t.item())
                    precomp_final_n2 = float(final_n2_t.item())
                    sync_counter[0] += 6
                tail_meta = WitnessMeta.from_raw_norm2(tail_n2, m * n, spec, err=tail_err)
                xq_err = mm_err_bound(x_meta, q_meta, n, spec)
                xq_meta = WitnessMeta.from_raw_norm2(xq_n2, m * k, spec, err=xq_err, op=x_meta.op)
                xqd_err = u_add(u_add(u_mul(spec.u_op, u_mul(xq_meta.n_frob, max(abs(v0) for v0 in d_vals))), u_mul(xq_meta.err, d_op)), u_mul(u_add(xq_meta.op, xq_meta.err), d_e))
                xqd_meta = WitnessMeta.from_raw_norm2(xqd_n2, m * k, spec, err=xqd_err, op=u_mul(xq_meta.op, d_op))
                ho_err = mm_err_bound(xqd_meta, q_meta, k, spec)
                head_meta = WitnessMeta.from_raw_norm2(ho_n2, m * n, spec, err=ho_err)

            comb_err = sub_err_bound(tail_meta, head_meta, spec)
            comb_meta = WitnessMeta.from_raw_norm2(comb_n2, m * n, spec, err=comb_err)
        else:
            if self.single_sync:
                rb = ws.red_buf if ws is not None else torch.empty(4, device=x.device, dtype=spec.red_dtype)
                rb[0] = _sum_sq(tail_out, spec)
                tail_out.mul_(inv_st)
                rb[1] = _sum_sq(tail_out, spec)
                tail_n2, precomp_final_n2 = rb[:2].cpu().tolist()
                sync_counter[0] += 1
            else:
                tail_n2 = float(_sum_sq(tail_out, spec).item())
                tail_out.mul_(inv_st)
                precomp_final_n2 = float(_sum_sq(tail_out, spec).item())
                sync_counter[0] += 2
            comb_meta = WitnessMeta.from_raw_norm2(tail_n2, m * n, spec, err=tail_err)

        final_err = scale_err_bound(comb_meta, inv_st, inv_st_e, spec)

        # Charge input quantization whenever the computation did NOT start from an external exact FP64 reference!
        eff_iq = 0.0 if (used_fp64_defl and x_orig_fp64 is not None) else input_ref_diff_frob
        iq_err = u_div(eff_iq, sd(dn_next(stage_t * b_lam))) if eff_iq > 0.0 else 0.0
        y_ok, rec = _finalize_and_check_output(
            tail_out, final_err, damp, residual, poly_analytic_err, r_target, spec,
            input_quant_err=iq_err, precomputed_raw_n2=precomp_final_n2,
        )
        rec["used_fp64_deflation"] = used_fp64_defl
        return y_ok, rec

    def route(
        self,
        x_in: torch.Tensor,
        r_target: Optional[float] = None,
        x_orig_fp64: Optional[torch.Tensor] = None,
        input_ref_diff_frob: float = 0.0,
    ) -> tuple[Optional[torch.Tensor], dict]:
        """Execute full certified cascade with cheap deterministic purity routing and optional checked Gram fallback."""
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.spec.allow_tf32
        gemms = [0]
        syncs = [0]
        spec = self.spec
        ws = self.ws
        try:
            trans = x_in.shape[0] < x_in.shape[1]
            x_work = (x_in.T.contiguous() if trans else x_in).to(dtype=spec.dtype)
            x64_work = (x_orig_fp64.T.contiguous() if (x_orig_fp64 is not None and trans) else x_orig_fp64)
            m, n = x_work.shape
            r_f = float(n // 4) if r_target is None else float(r_target)
            if not (0.0 < r_f < float(n)):
                return None, {"status": "reject", "reason": "invalid_target"}

            # Shared Gram G = X^T X / t
            t_raw = float(_sum_sq(x_work, spec).item())
            syncs[0] += 1
            if not math.isfinite(t_raw) or t_raw <= 0.0:
                return None, {"status": "reject", "reason": "zero_or_nonfinite"}
            c_t = spec.norm2_factor(x_work.numel())
            tau = u_div(1.0, dn_next(1.0 - c_t))
            x_meta = WitnessMeta.from_raw_norm2(t_raw, m * n, spec)

            g_mat = spec.matmul(x_work.T, x_work, out=ws.G if ws is not None else None)
            gemms[0] += 1
            g_mm_err = mm_err_bound(x_meta, x_meta, m, spec)
            inv_t, inv_t_e = inv_scalar_with_err(t_raw)
            cache: dict = {}
            if self.single_sync:
                rb = ws.red_buf if ws is not None else torch.empty(4, device=x_work.device, dtype=spec.red_dtype)
                rb[0] = _sum_sq(g_mat, spec)
                g_mat.mul_(inv_t)
                rb[1] = _sum_sq(g_mat, spec)
                rb[2] = _trace(g_mat, spec)
                rb[3] = _diag_sq(g_mat, spec)
                g_mm_n2, g_n2, g_tr, g_dsq = rb[:4].cpu().tolist()
                cache["g_trace"] = (g_tr, g_dsq)
                syncs[0] += 1
            else:
                g_mm_n2 = float(_sum_sq(g_mat, spec).item())
                g_mat.mul_(inv_t)
                g_n2 = float(_sum_sq(g_mat, spec).item())
                syncs[0] += 2
            g_mm_meta = WitnessMeta.from_raw_norm2(g_mm_n2, n * n, spec, err=g_mm_err)
            g_err = scale_err_bound(g_mm_meta, inv_t, inv_t_e, spec)
            g_meta = WitnessMeta.from_raw_norm2(g_n2, n * n, spec, err=g_err, op=tau)

            # Cheap deterministic purity router (shared Gram, zero extra decompositions!)
            purity = g_meta.n_frob * g_meta.n_frob * float(n)
            if purity < 1.01:
                paths = [(0, 0), (0, 4)]
            elif purity > 2.5:
                if self.multi_rank_router:
                    # Peek at 8-dim subspace Ritz spectrum once to distinguish 1-spike vs multi-spike!
                    k_prop = 8
                    if ws is not None and k_prop <= ws.probe_init.shape[1]:
                        v_p = ws.probe_init[:, :k_prop].clone()
                    else:
                        gen = torch.Generator(device="cpu").manual_seed(35007)
                        v_p = torch.randn((n, k_prop), generator=gen, dtype=torch.float64).to(device=x_work.device, dtype=spec.dtype)
                    for _ in range(4):
                        v_p = torch.linalg.qr(spec.matmul(g_mat, v_p), mode="reduced")[0]
                        gemms[0] += 1
                    gv_p = spec.matmul(g_mat, v_p)
                    s_small = spec.matmul(v_p.T, gv_p)
                    gemms[0] += 2
                    s_small = 0.5 * (s_small + s_small.T)
                    evals_p, evecs_p = torch.linalg.eigh(s_small)
                    v_sorted = spec.matmul(v_p, evecs_p.flip(-1))
                    gemms[0] += 1
                    ev_list = evals_p.flip(-1).double().cpu().tolist()
                    syncs[0] += 1
                    cache["subspace_v"] = v_sorted
                    cache["subspace_evals"] = ev_list
                    # Count dominant spikes exceeding 4x the 8th Ritz value
                    thresh = max(4.0 * max(ev_list[-1], 1e-12), 1e-3)
                    n_spikes = sum(1 for ev in ev_list[:6] if ev > thresh)
                    if n_spikes <= 1:
                        paths = [(1, 0), (1, 4), (1, 8)]
                    elif n_spikes <= 4:
                        paths = [(4, 0), (4, 4), (4, 8)]
                    else:
                        paths = [(8, 0), (8, 4), (8, 8)]
                else:
                    paths = [(1, 0), (1, 4), (1, 8)]
            else:
                paths = [(0, 4), (0, 8)]

            hist = []
            for k, d in paths:
                y, rec = self._run_stage(
                    x_work, x64_work, x_meta, t_raw, tau, g_mat, g_meta,
                    k, d, r_f, cache, gemms, syncs, input_ref_diff_frob=input_ref_diff_frob,
                )
                hist.append({"k": k, "d": d, **rec})
                if y is not None:
                    out_y = y.T.contiguous() if trans else y.clone()
                    rec.update({"k": k, "d": d, "purity": purity, "gemms": gemms[0], "syncs": syncs[0], "used_fallback": False, "history": hist})
                    return out_y, rec

            # Checked Gram eigen fallback (NEVER uncertified!)
            if self.fallback_gram_mode != "none":
                if self.fallback_gram_mode == "fp32prop_fp64check":
                    x64_fb = x_orig_fp64 if x_orig_fp64 is not None else x_in.double()
                    iq_fb = 0.0 if x_orig_fp64 is not None else input_ref_diff_frob
                    y_fb, rec_fb = run_checked_gram_cuda(x64_fb, r_f, SPECS["fp64"], eigh_proposal_fp32=True, input_ref_diff_frob=iq_fb)
                elif self.fallback_gram_mode == "fp64":
                    x64_fb = x_orig_fp64 if x_orig_fp64 is not None else x_in.double()
                    iq_fb = 0.0 if x_orig_fp64 is not None else input_ref_diff_frob
                    y_fb, rec_fb = run_checked_gram_cuda(x64_fb, r_f, SPECS["fp64"], eigh_proposal_fp32=False, input_ref_diff_frob=iq_fb)
                else:
                    y_fb, rec_fb = run_checked_gram_cuda(x_in, r_f, spec, eigh_proposal_fp32=False, input_ref_diff_frob=input_ref_diff_frob)
                hist.append({"k": n, "d": 0, "fallback_mode": self.fallback_gram_mode, **rec_fb})
                gemms[0] += rec_fb.get("gemms", 0)
                if y_fb is not None:
                    rec_fb.update({"k": n, "d": 0, "purity": purity, "gemms": gemms[0], "syncs": syncs[0], "used_fallback": True, "history": hist})
                    return y_fb, rec_fb

            return None, {"status": "reject", "purity": purity, "gemms": gemms[0], "syncs": syncs[0], "used_fallback": self.fallback_gram_mode != "none", "history": hist}
        except (ValueError, RuntimeError) as exc:
            return None, {"status": "reject", "reason": str(exc), "gemms": gemms[0], "syncs": syncs[0]}
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ==================== NATIVE CUDA MUON COMPUTATIONAL REFERENCES ====================

def prime_v012_cuda(x: torch.Tensor, bf16: bool = True) -> torch.Tensor:
    """Native CUDA Prime-RL v0.12.0 Newton-Schulz reference (different direction family)."""
    trans = x.shape[0] < x.shape[1]
    y = x.T.contiguous() if trans else x
    y = y.to(torch.bfloat16) if bf16 else y.float()
    y = y / (y.reshape(-1).norm() + 1e-8)
    for a, b, c in PRIME_COEFFS:
        gram = torch.mm(y.T, y)
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        y = torch.addmm(y, y, poly, beta=a)
    return y.T.contiguous() if trans else y


def vanilla_muon_cuda(x: torch.Tensor, bf16: bool = True) -> torch.Tensor:
    """Native CUDA Vanilla Muon Newton-Schulz reference (different direction family)."""
    trans = x.shape[0] < x.shape[1]
    y = x.T.contiguous() if trans else x
    y = y.to(torch.bfloat16) if bf16 else y.float()
    y = y / y.norm().clamp(min=1e-7)
    for a, b, c in VANILLA_COEFFS:
        gram = torch.mm(y.T, y)
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        y = torch.addmm(y, y, poly, beta=a)
    return y.T.contiguous() if trans else y
