"""Exact pure-integer global optimality certificate (OPT = 3663) for TGR-OMEGA-22.

Decomposes strengthen(model(instance())) into 13 skill-independent integer programs
coupled only by 3 wave-capacity equalities and 4 min-reference score rows.
  - 10 boxes are closed by pure Lagrangian duality (rational multipliers + per-skill
    exact branch-and-cut dual certificates checked with integer arithmetic only).
  - 2 boxes (0110, 01111) are closed at M=(60,21,104,59)/244, L=(464,61,0)/24583 via
    exact per-skill w12=w1+w2 interval lower bounds on the Lagrangian gap plus an
    exact integer knapsack DP over w12_1 + ... + w12_13 == 614400.

Verification (--check) uses Python integers and the standard library only (no HiGHS,
no floating point).
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
from math import gcd
from pathlib import Path
from time import perf_counter

from omega_bounds import require
from tgr20 import CAP, FLOOR
from tgr22_cut import mir
from tgr22_lp import instance, model, strengthen

OUT_DIR = Path(__file__).resolve().parent.parent / "research" / "TGR-OMEGA-22"
CERT_FILE = OUT_DIR / "proof_3663.json.gz"

SCALE = 10**9
M_EX = (60, 21, 104, 59)      # sum = 244
L_EX = (464, 61, 0)           # / 24583 -> (1/61 + 1/403, 1/403, 0)
DM_EX = 244
DL_EX = 24583
DEN_EX = DM_EX * DL_EX        # 5,998,252
FLAT_SLOPE = DM_EX * 61       # 14,884 per token of w2 slack (= 1/403 * DEN_EX)
TARGET = 3663
WAVE_SUM = 2 * CAP[0]         # 614,400


def decompose(m, n_base_cons):
    """Partition variables and local constraints into 13 skills + 10 global rows."""
    nC = len(m.constraints)
    skills = sorted(m.skills.keys())
    g_start = n_base_cons - 10
    g_rows = set(range(g_start, n_base_cons))

    def init_owner(i):
        nm = m.names[i]
        if i == 0:
            return "__val__"
        if isinstance(nm, tuple) and nm[0] == "layer":
            return None
        return nm[1]

    vowner = [init_owner(i) for i in range(len(m.bounds))]
    changed = True
    while changed:
        changed = False
        for idx in range(nC):
            if idx in g_rows:
                continue
            a, _ = m.constraints[idx]
            owners = {vowner[i] for i in a if vowner[i] is not None}
            if len(owners) == 1:
                o = next(iter(owners))
                for i in a:
                    if vowner[i] is None:
                        vowner[i] = o
                        changed = True
            elif len(owners) > 1:
                raise ValueError(f"Cross-skill constraint {idx}: {owners}")
    require(all(o is not None for o in vowner), "unowned variable")

    cap_rows = [m.constraints[g_start + 2 * t][0] for t in range(3)]
    for t in range(3):
        require(m.constraints[g_start + 2 * t][1] == CAP[0], "bad cap+")
        require(m.constraints[g_start + 2 * t + 1][1] == -CAP[0], "bad cap-")
    score_rows = [m.constraints[g_start + 6 + a][0] for a in range(4)]
    offsets = [m.constraints[g_start + 6 + a][1] for a in range(4)]
    for a in range(4):
        require(score_rows[a][0] == 1, "bad score row")

    blocks = {}
    for s in skills:
        vlist = [i for i, o in enumerate(vowner) if o == s]
        vmap = {i: k for k, i in enumerate(vlist)}
        bounds = [m.bounds[i] for i in vlist]
        cons = []
        for idx in range(nC):
            if idx in g_rows:
                continue
            a, rhs = m.constraints[idx]
            if a and vowner[next(iter(a))] == s:
                cons.append(({vmap[i]: c for i, c in a.items()}, rhs))
        svec = [[0] * len(vlist) for _ in range(4)]
        for a in range(4):
            for i, c in score_rows[a].items():
                if i in vmap:
                    svec[a][vmap[i]] = -c
        wvec = [[0] * len(vlist) for _ in range(3)]
        for t in range(3):
            for i, c in cap_rows[t].items():
                if i in vmap:
                    wvec[t][vmap[i]] = c
        names = [m.names[i] for i in vlist]
        blocks[s] = dict(
            vlist=vlist, vmap=vmap, bounds=bounds, cons=cons,
            svec=svec, wvec=wvec, names=names,
        )
    return skills, vowner, offsets, blocks


def named_var(m, nm):
    hits = [i for i, x in enumerate(m.names) if x == nm]
    require(len(hits) == 1, f"missing/ambiguous var {nm}")
    return hits[0]


def partition_spec(m):
    """Exact 12-leaf binary tree over 7 integer threshold variables."""
    v_lmcb = named_var(m, ("threshold", "lmcb_rule_switching", 3, "c5d335bccbfe7fe2", 2))
    v_lmcb2 = named_var(m, ("threshold", "lmcb_rule_switching", 2, "c5d335bccbfe7fe2", 2))
    v_unc = named_var(m, ("threshold", "uncertainty_bench", 3, "62fb93e8ce4a9127", 1))
    v_unc2 = named_var(m, ("threshold", "uncertainty_bench", 3, "835e39bdf7e52a46", 1))
    v_tool = named_var(m, ("threshold", "tool_error_recovery", 3, "42e215c519044072", 0))
    v_tb3 = named_var(m, ("threshold", "terminal_bash", 3, "aa8b48b8ebfde85c", 0))
    v_tb2 = named_var(m, ("threshold", "terminal_bash", 2, "aa8b48b8ebfde85c", 0))
    # Nested binary tree: [var, split_t, left(<=t), right(>=t+1)] or [leaf_name]
    tree = [
        v_lmcb, 0,
        [
            v_unc, 0,
            ["00"],
            [
                v_tool, 0,
                ["010"],
                [
                    v_tb3, 0,
                    ["0110"],
                    [v_tb2, 0, ["01110"], ["01111"]],
                ],
            ],
        ],
        [
            v_lmcb2, 0,
            ["10"],
            [
                v_unc2, 0,
                [v_tool, 0, ["1100"], ["1101"]],
                [
                    v_unc, 0,
                    [
                        v_tool, 0,
                        ["11100"],
                        [v_tb3, 0, ["111010"], ["111011"]],
                    ],
                    ["1111"],
                ],
            ],
        ],
    ]
    return tree


def collect_boxes(tree, base_bounds):
    out = {}
    def walk(node, fb):
        if len(node) == 1:
            out[node[0]] = dict(fb)
            return
        vi, t, left, right = node
        lo, hi = fb.get(vi, base_bounds[vi])
        require(type(t) is int and lo <= t < hi, f"invalid tree split {vi}:{t}")
        walk(left, {**fb, vi: (lo, t)})
        walk(right, {**fb, vi: (t + 1, hi)})
    walk(tree, {})
    return out


def lag_obj(blk, M, L, dm, dl):
    n = len(blk["bounds"])
    out = [0] * n
    for j in range(n):
        v = 0
        for a in range(4):
            if M[a] and blk["svec"][a][j]:
                v += dl * M[a] * blk["svec"][a][j]
        for t in range(3):
            if L[t] and blk["wvec"][t][j]:
                v -= dm * L[t] * blk["wvec"][t][j]
        out[j] = v
    return out


def no_w2_obj(blk):
    """Exact integer numerator of M/244 . sc - (1/61) * w1 with denominator DEN_EX."""
    n = len(blk["bounds"])
    out = [0] * n
    for j in range(n):
        v = 0
        for a in range(4):
            if M_EX[a] and blk["svec"][a][j]:
                v += DL_EX * M_EX[a] * blk["svec"][a][j]
        if blk["wvec"][0][j]:
            v -= DM_EX * 403 * blk["wvec"][0][j]
        out[j] = v
    return out


def w12_dict(blk):
    return {j: blk["wvec"][0][j] + blk["wvec"][1][j]
            for j in range(len(blk["bounds"]))
            if blk["wvec"][0][j] + blk["wvec"][1][j]}


def w12_bounds(blk):
    """Trivial valid box bounds [lo, hi] on w12 = w1 + w2 from column boxes."""
    lo = hi = 0
    for j, c in w12_dict(blk).items():
        bl, bh = blk["bounds"][j]
        lo += c * (bl if c > 0 else bh)
        hi += c * (bh if c > 0 else bl)
    return lo, hi


def skill_constraints(blk, fb, extra=()):
    bounds = list(blk["bounds"])
    for gi, b in fb.items():
        if gi in blk["vmap"]:
            k = blk["vmap"][gi]
            lo0, hi0 = bounds[k]
            bounds[k] = (max(lo0, b[0]), min(hi0, b[1]))
    rows = list(blk["cons"])
    for terms, rhs in extra:
        rows.append((dict(terms), rhs))
    return rows, bounds


def dual_upper_gen(rows, bounds, obj_int, dual, scale):
    """Exact weak-duality integer upper bound on scale * (obj_int . x)."""
    n = len(bounds)
    residual = [scale * c for c in obj_int]
    value = 0
    for i, w in dual:
        if not 0 <= i < len(rows) or type(w) is not int or w < 0:
            raise ValueError("invalid multiplier")
        a, rhs = rows[i]
        value += w * rhs
        for j, c in a.items():
            residual[j] -= w * c
    for r, (lo, hi) in zip(residual, bounds):
        if r > 0:
            value += r * hi
        elif r < 0:
            value += r * lo
    return value


def verify_skill_proof(blk, fb, extra, obj_int, proof):
    """Verify a branch-and-cut certificate in pure Python integers.

    Returns an exact integer upper bound U such that obj_int . x <= U for every
    integer feasible x (or None if the box is certified infeasible).
    """
    rows, bounds = skill_constraints(blk, fb, extra)
    if "sub" in proof:
        vi, t, left_pr, right_pr = proof["sub"]
        require(type(vi) is int and 0 <= vi < len(bounds), "bad sub var")
        lo, hi = bounds[vi]
        require(type(t) is int and lo <= t < hi, f"bad sub split {vi}:{t}")
        gi = blk["vlist"][vi]
        a = verify_skill_proof(blk, {**fb, gi: (lo, t)}, extra, obj_int, left_pr)
        b = verify_skill_proof(blk, {**fb, gi: (t + 1, hi)}, extra, obj_int, right_pr)
        return b if a is None else (a if b is None else max(a, b))
    if "w1split" in proof:
        t, left_pr, right_pr = proof["w1split"]
        require(type(t) is int, f"bad w1split {t}")
        w1d = {j: blk["wvec"][0][j] for j in range(len(bounds)) if blk["wvec"][0][j]}
        a = verify_skill_proof(blk, fb, tuple(extra) + ((w1d, t),), obj_int, left_pr)
        b = verify_skill_proof(blk, fb, tuple(extra) + (({j: -c for j, c in w1d.items()}, -(t + 1)),), obj_int, right_pr)
        return b if a is None else (a if b is None else max(a, b))
    if "lemmas" in proof:
        cur_ex = list(extra)
        for ai, kv, lem_pr in proof["lemmas"]:
            require(type(ai) is int and 0 <= ai < 4 and type(kv) is int, f"bad lemma {ai}:{kv}")
            ub_l = verify_skill_proof(blk, fb, cur_ex, blk["svec"][ai], lem_pr)
            require(ub_l is not None and ub_l <= kv, f"lemma sc[{ai}]<={kv} failed: {ub_l}")
            cur_ex.append(({j: blk["svec"][ai][j] for j in range(len(bounds)) if blk["svec"][ai][j]}, kv))
        return verify_skill_proof(blk, fb, cur_ex, obj_int, proof["main"])
    scale = proof["scale"]
    require(type(scale) is int and scale > 0, "bad scale")
    for weights, D, flip in proof["cuts"]:
        require(type(D) is int and D > 1, "bad D")
        wdict = {}
        for i, w in weights:
            require(type(i) is int and 0 <= i < len(rows) and type(w) is int, "bad cut entry")
            wdict[i] = wdict.get(i, 0) + w
        cut = mir(rows, bounds, wdict, D, set(flip))
        require(cut is not None, "empty mir cut")
        rows.append(cut)

    cur_bounds = list(bounds)
    w12 = w12_dict(blk)
    def walk(node):
        if len(node) == 1:
            # Standard weak duality on LP maximizing obj_int . x
            return dual_upper_gen(rows, cur_bounds, obj_int, node[0], scale)
        if len(node) == 2 and node[0] == "INF":
            # Infeasibility Farkas certificate: sum w_i a_i . x <= sum w_i rhs_i < min box!
            dual = node[1]
            res = [0] * len(cur_bounds)
            rhs_sum = 0
            for i, w in dual:
                require(0 <= i < len(rows) and type(w) is int and w >= 0, "bad farkas")
                a, rhs = rows[i]
                rhs_sum += w * rhs
                for j, c in a.items():
                    res[j] -= w * c
            # Need sum(w_i a_i . x) > rhs_sum for all x in box, i.e., -res . x > rhs_sum
            # i.e. lhs_min = sum( (-r) * (lo if -r > 0 else hi) ) > rhs_sum
            # <=> rhs_sum + sum( r * (hi if r > 0 else lo) ) < 0!
            gap = rhs_sum + sum(r * (hi if r > 0 else lo) for r, (lo, hi) in zip(res, cur_bounds))
            require(gap < 0, f"bad infeasibility proof gap={gap}")
            return None
        if len(node) == 4 and node[0] == "W12":
            # Valid integer dichotomy: w12 . x <= t OR w12 . x >= t + 1
            _, t, left, right = node
            require(type(t) is int, f"bad W12 split {t}")
            rows.append((w12, t))
            a = walk(left)
            rows.pop()
            rows.append(({j: -c for j, c in w12.items()}, -(t + 1)))
            b = walk(right)
            rows.pop()
            return b if a is None else (a if b is None else max(a, b))
        if len(node) == 5 and node[0] == "SC":
            # Valid integer dichotomy: sc_a . x <= k OR sc_a . x >= k + 1
            _, ai, k, left, right = node
            require(type(ai) is int and 0 <= ai < 4 and type(k) is int, f"bad SC split {ai}:{k}")
            sc_pos = {j: blk["svec"][ai][j] for j in range(len(cur_bounds)) if blk["svec"][ai][j]}
            rows.append((sc_pos, k))
            a = walk(left)
            rows.pop()
            rows.append(({j: -c for j, c in sc_pos.items()}, -(k + 1)))
            b = walk(right)
            rows.pop()
            return b if a is None else (a if b is None else max(a, b))
        vi, t, left, right = node
        lo, hi = cur_bounds[vi]
        require(type(t) is int and lo <= t < hi, f"bad split {vi}:{t}")
        cur_bounds[vi] = (lo, t)
        a = walk(left)
        cur_bounds[vi] = (t + 1, hi)
        b = walk(right)
        cur_bounds[vi] = (lo, hi)
        if a is None:
            return b
        if b is None:
            return a
        return max(a, b)

    raw_ub = walk(proof["tree"])
    if raw_ub is None:
        return None
    return raw_ub // scale


# ---------------------------------------------------------------------------
# Proof generator (uses HiGHS only as an untrusted oracle; verifier checks all)
# ---------------------------------------------------------------------------

def _separate_cuts(h, bounds, rows, sol, max_cuts=400, cur_cuts=0, max_count=1200, max_len=400, max_abs=10000):
    basic = h.getBasicVariables()[1]
    flip = {j for j, x in enumerate(sol) if x * 2 > bounds[j][0] + bounds[j][1]}
    out = []
    for r, j in enumerate(basic):
        if cur_cuts + len(out) >= max_cuts:
            break
        if j < 0 or abs(sol[j] - round(sol[j])) < 1e-5:
            continue
        _, vec, count, idx = h.getBasisInverseRowSparse(r)
        if count > max_count:
            continue
        sel = {int(i): float(vec[i]) for i in idx[:count] if abs(vec[i]) > 1e-9}
        opts = Counter(Fraction(abs(x)).limit_denominator(1000).denominator for x in sel.values())
        if not opts:
            continue
        ds = [d for d, _ in opts.most_common(3) if d > 1]
        if len(sel) < 120:
            ds += [2, 3, 4, 5, 10, 100]
        best = 1e-5
        cur = None
        for D in set(ds):
            weights = {i: round(D * x) % D for i, x in sel.items() if round(D * x) % D}
            if not weights:
                continue
            cut = mir(rows, bounds, weights, D, flip)
            if not cut:
                continue
            a, b = cut
            if len(a) > max_len or max(map(abs, a.values())) > max_abs:
                continue
            gap = sum(x * sol[i] for i, x in a.items()) - b
            norm = sum(x * x for x in a.values()) ** 0.5
            if norm and gap / norm > best:
                best = gap / norm
                used = {i for r0 in weights for i in rows[r0][0]}
                cur = (a, b, [list(weights.items()), D, sorted(flip & used)])
        if cur:
            out.append(cur)
    return out


def _farkas_dual(h, n_rows, rows, bounds):
    """Extract an integer Farkas ray certifying LP infeasibility (if available)."""
    import numpy as np
    _, has_ray, ray = h.getDualRay()
    if not has_ray:
        return None
    # HiGHS dual ray for row <= rhs has ray[i] >= 0 or <= 0
    best = None
    for sgn in (1.0, -1.0):
        raw = [sgn * float(ray[i]) for i in range(n_rows)]
        mx = max(abs(x) for x in raw) if raw else 0.0
        if mx == 0.0:
            continue
        for sc in (10**6, 10**9, 10**12, 10**15):
            dual = [(i, round(sc * x / mx)) for i, x in enumerate(raw) if x > 0 and round(sc * x / mx) > 0]
            res = [0] * len(bounds)
            rhs_sum = 0
            for i, w in dual:
                a, rhs = rows[i]
                rhs_sum += w * rhs
                for j, c in a.items():
                    res[j] -= w * c
            gap = rhs_sum + sum(r * (hi if r > 0 else lo) for r, (lo, hi) in zip(res, bounds))
            if gap < 0:
                return ["INF", dual]
    return best


def _solve_lp_leaf(rows, bounds, obj_int, target_ub, scale=SCALE):
    """Solve one pure LP (zero cuts, zero branching) and return exact dual/Farkas leaf."""
    import numpy as np
    import highspy as hp
    n = len(bounds)
    d_obj = float(max((abs(c) for c in obj_int), default=1))
    h = hp.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 2)
    h.setOptionValue("dual_feasibility_tolerance", 1e-9)
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.addVars(n, np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.array([c / d_obj for c in obj_int], float))
    h.setMaximize()
    nnz = 0
    start, index, coeff, rhs = [], [], [], []
    for a, b in rows:
        start.append(nnz)
        nnz += len(a)
        index.extend(a.keys())
        coeff.extend(a.values())
        rhs.append(float(b))
    h.addRows(len(rhs), np.full(len(rhs), -hp.kHighsInf), np.array(rhs, float),
              nnz, np.array(start, np.int32), np.array(index, np.int32), np.array(coeff, float))
    h.run()
    st = h.getModelStatus()
    if st == hp.HighsModelStatus.kInfeasible:
        fc = _farkas_dual(h, len(rows), rows, bounds)
        require(fc is not None, "failed Farkas on staircase leaf")
        return fc, None
    require(st == hp.HighsModelStatus.kOptimal, f"staircase LP status {st}")
    p = h.getSolution()
    dvec = p.row_dual
    for sgn in (1.0, -1.0):
        dual = [(i, round(scale * d_obj * sgn * float(dvec[i])))
                for i in range(len(rows))
                if sgn * float(dvec[i]) > 0 and round(scale * d_obj * sgn * float(dvec[i])) > 0]
        if not dual:
            continue
        val = dual_upper_gen(rows, bounds, obj_int, dual, scale)
        if target_ub is None or val < (target_ub + 1) * scale:
            return [dual], val // scale
    raise ValueError(f"staircase LP dual failed target={target_ub} lp={h.getInfo().objective_function_value * d_obj}")


def prove_agonist_staircase(blk, fb, extra, obj_int, target_ub, mode="full", scale=SCALE):
    """Exact zero-cut, zero-branching proof for agonist_budget via integer (W12, SC) splits.

    Exploits the zero-gap LP staircase min w12 s.t. sc_a >= -30 (50364 for a=0,1,2; 50373 for a=3)
    and sc_a >= -29 (50994 for a=0,1,2; 51003 for a=3).
    """
    rows, bounds = skill_constraints(blk, fb, extra)
    w12 = w12_dict(blk)
    w12_pos = (w12, 0)
    w12_neg = {j: -c for j, c in w12.items()}
    sc_pos = [{j: blk["svec"][a][j] for j in range(len(bounds)) if blk["svec"][a][j]} for a in range(4)]
    sc_neg = [{j: -c for j, c in d.items()} for d in sc_pos]

    def leaf(cur_rows, t_ub):
        node, ub = _solve_lp_leaf(cur_rows, bounds, obj_int, t_ub, scale=scale)
        return node, ub

    def guard_sc(cur_rows, checks, t_ub):
        """Split sequentially on (a_idx, k_val) where sc_a >= k_val+1 is LP-infeasible."""
        if not checks:
            return leaf(cur_rows, t_ub)
        ai, kv = checks[0]
        # Right branch: sc_a >= kv + 1 -> must be pure-LP infeasible!
        r_node, r_ub = leaf(cur_rows + [(sc_neg[ai], -(kv + 1))], None)
        require(r_ub is None, f"expected INF for sc[{ai}]>={kv+1}, got {r_ub}")
        l_node, l_ub = guard_sc(cur_rows + [(sc_pos[ai], kv)], checks[1:], t_ub)
        return ["SC", ai, kv, l_node, r_node], l_ub

    if mode == "full_unrestr":
        # W12 <= 50372 vs >= 50373
        r_hi, ub_hi = leaf(rows + [(w12_neg, -50373)], target_ub)
        # W12 <= 50372: guard sc_3 <= -31
        rows_lo = rows + [(w12, 50372)]
        r_sc3_hi, r_ub = leaf(rows_lo + [(sc_neg[3], 30)], None)
        require(r_ub is None, f"expected INF for w12<=50372, sc3>=-30")
        rows_sc3 = rows_lo + [(sc_pos[3], -31)]
        # Split W12 <= 50363 vs >= 50364
        r_mid, ub_mid = leaf(rows_sc3 + [(w12_neg, -50364)], target_ub)
        r_low, ub_low = guard_sc(rows_sc3 + [(w12, 50363)], [(0, -31), (1, -31), (2, -31)], target_ub)
        left_sc3 = ["W12", 50363, r_low, r_mid]
        left_all = ["SC", 3, -31, left_sc3, r_sc3_hi]
        tree = ["W12", 50372, left_all, r_hi]
    elif mode == "nw_50000_50363":
        tree, _ = guard_sc(rows, [(0, -31), (1, -31), (2, -31), (3, -31)], target_ub)
    elif mode == "nw_50364_50372":
        tree, _ = guard_sc(rows, [(3, -31), (0, -30), (1, -30), (2, -30)], target_ub)
    elif mode == "nw_50373_50993":
        tree, _ = guard_sc(rows, [(0, -30), (1, -30), (2, -30), (3, -30)], target_ub)
    elif mode == "pure_lp":
        tree, _ = leaf(rows, target_ub)
    else:
        raise ValueError(f"unknown staircase mode {mode}")

    proof = dict(scale=scale, cuts=[], tree=tree)
    chk = verify_skill_proof(blk, fb, extra, obj_int, proof)
    if target_ub is None:
        require(chk is None, "expected INF staircase")
    else:
        require(chk is not None and chk <= target_ub, f"staircase UB {chk} > {target_ub}")
    return proof, chk, 0, 1


def prove_skill(blk, fb, extra, obj_int, target_ub, scale=SCALE, max_nodes=2500, max_cuts=120, cut_rounds=3, force_vars=(), wide=False):
    """Generate a certified branch-and-cut proof that obj_int . x <= target_ub.

    If target_ub is None, certifies infeasibility.
    """
    import numpy as np
    import highspy as hp

    rows, bounds = skill_constraints(blk, fb, extra)
    n = len(bounds)
    used_scale = [10**12]
    d_obj = float(max((abs(c) for c in obj_int), default=1))
    # Build LP once with O(1)-conditioned float costs (exact integer check uses obj_int!)
    h = hp.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 2)
    h.setOptionValue("dual_feasibility_tolerance", 1e-9)
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.addVars(n, np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.array([c / d_obj for c in obj_int], float))
    h.setMaximize()
    nnz = 0
    start, index, coeff, rhs = [], [], [], []
    for a, b in rows:
        start.append(nnz)
        nnz += len(a)
        index.extend(a.keys())
        coeff.extend(a.values())
        rhs.append(float(b))
    h.addRows(len(rhs), np.full(len(rhs), -hp.kHighsInf), np.array(rhs, float),
              nnz, np.array(start, np.int32), np.array(index, np.int32), np.array(coeff, float))

    cuts = []
    cur_bounds = list(bounds)
    nodes = [0]
    # Note: scale obj_int so floating dual tolerance doesn't miss by 1 integer unit
    # We need raw_ub < (target_ub + 1) * scale (i.e. raw_ub // scale <= target_ub).
    limit_raw = None if target_ub is None else (target_ub + 1) * scale - 1

    def get_dual_cert(p, cb):
        # Try several scales in case tiny rounding residual tips raw_ub over limit_raw
        dvec = p.row_dual
        for sc_try in (scale, scale * 1000):
            # In HiGHS max with <= rhs, active row_dual can be <= 0
            for sgn in (-1.0, 1.0):
                dual = [(i, round(sc_try * sgn * float(dvec[i])))
                        for i in range(len(rows))
                        if sgn * float(dvec[i]) > 0 and round(sc_try * sgn * float(dvec[i])) > 0]
                if not dual:
                    continue
                val = dual_upper_gen(rows, cb, obj_int, dual, sc_try)
                if val < (target_ub + 1) * sc_try:
                    return sc_try, dual
        return None, None

    used_scale = [scale]

    def try_leaf(p, cb):
        dvec = p.row_dual
        sc = used_scale[0]
        for sgn in (1.0, -1.0):
            dual = [(i, round(sc * d_obj * sgn * float(dvec[i])))
                    for i in range(len(rows))
                    if sgn * float(dvec[i]) > 0 and round(sc * d_obj * sgn * float(dvec[i])) > 0]
            if not dual:
                continue
            val = dual_upper_gen(rows, cb, obj_int, dual, sc)
            if val < (target_ub + 1) * sc:
                return [dual]
        # Fallback: compute exact rational dual from active basis? No, debug print!
        return None

    def branch(depth):
        nodes[0] += 1
        require(nodes[0] <= max_nodes, f"exceeded max_nodes={max_nodes}")
        h.run()
        st = h.getModelStatus()
        if st == hp.HighsModelStatus.kUnknown:
            h.clearSolver()
            h.run()
            st = h.getModelStatus()
        if st == hp.HighsModelStatus.kInfeasible:
            fc = _farkas_dual(h, len(rows), rows, cur_bounds)
            require(fc is not None, "failed to extract Farkas ray")
            return fc
        require(st == hp.HighsModelStatus.kOptimal, f"LP status {st}")
        p = h.getSolution()
        sol = p.col_value
        obj_lp = h.getInfo().objective_function_value * d_obj

        # Try closing immediately (integer obj_int . x <= target_ub <=> raw_ub < (target_ub + 1) * sc)
        if target_ub is not None and obj_lp < target_ub + 1.0 - 1e-3:
            leaf = try_leaf(p, cur_bounds)
            if leaf is not None:
                return leaf
            # Also try exact cut-free LP re-solve? No, if no fractional vars we can fall back to small tolerances!

        # Branch on forced structural threshold vars first (before root cuts) when unfixed.
        # For terminal_bash: split tb3 (right=1 first), and inside tb3=1 split tb2 (right=1 first).
        for f_idx, fvi in enumerate(force_vars):
            if f_idx == 1 and cur_bounds[force_vars[0]][0] == 0:
                continue
            flo, fhi = cur_bounds[fvi]
            if flo < fhi:
                cur_bounds[fvi] = (flo + 1, fhi)
                h.changeColBounds(fvi, float(flo + 1), float(fhi))
                right = branch(depth + 1)
                cur_bounds[fvi] = (flo, flo)
                h.changeColBounds(fvi, float(flo), float(flo))
                left = branch(depth + 1)
                cur_bounds[fvi] = (flo, fhi)
                h.changeColBounds(fvi, float(flo), float(fhi))
                return [fvi, flo, left, right]

        # Cut rounds
        for r_id in range(cut_rounds if depth <= 6 else (1 if depth <= 12 else 0)):
            if len(cuts) >= max_cuts:
                break
            found = _separate_cuts(h, bounds, rows, sol, max_cuts=max_cuts, cur_cuts=len(cuts),
                                   max_count=2500 if wide else 1200,
                                   max_len=3000 if wide else 400,
                                   max_abs=50000 if wide else 10000)
            if not found:
                break
            for a, b, item in found:
                cuts.append(item)
                rows.append((a, b))
                h.addRow(-hp.kHighsInf, float(b), len(a),
                         np.array(list(a.keys()), np.int32), np.array(list(a.values()), float))
            h.run()
            st = h.getModelStatus()
            if st == hp.HighsModelStatus.kUnknown:
                h.clearSolver()
                h.run()
                st = h.getModelStatus()
            if st == hp.HighsModelStatus.kInfeasible:
                fc = _farkas_dual(h, len(rows), rows, cur_bounds)
                require(fc is not None, "failed Farkas after cuts")
                return fc
            require(st == hp.HighsModelStatus.kOptimal, f"LP status after cuts {st}")
            p = h.getSolution()
            sol = p.col_value
            obj_lp = h.getInfo().objective_function_value * d_obj
            if target_ub is not None and obj_lp < target_ub + 1.0 - 1e-3:
                leaf = try_leaf(p, cur_bounds)
                if leaf is not None:
                    return leaf

        # Need to branch on a fractional variable (prioritize threshold, then item/wave3, then others)
        cands = []
        for i, x in enumerate(sol):
            lo, hi = cur_bounds[i]
            if lo >= hi:
                continue
            dist = min(x - int(x), int(x) + 1 - x) if lo <= x <= hi else 0.0
            if dist <= 1e-5:
                continue
            nm = blk["names"][i]
            kind = nm[0] if isinstance(nm, tuple) else ""
            prio = 100.0 if kind == "threshold" else (10.0 if kind in ("item", "wave3", "padding", "price") else 1.0)
            cands.append((prio * dist, i, int(x)))
        if not cands:
            dvec = p.row_dual
            sc = used_scale[0]
            dual_p = [(i, round(sc * d_obj * float(dvec[i]))) for i in range(len(rows)) if float(dvec[i]) > 0 and round(sc * d_obj * float(dvec[i])) > 0]
            u_p = dual_upper_gen(rows, cur_bounds, obj_int, dual_p, sc) if dual_p else None
            raise ValueError(f"no frac var: LP={obj_lp} target={target_ub} cuts={len(cuts)} u/sc={None if u_p is None else u_p/sc}")
        _, vi, t0 = max(cands)
        lo, hi = cur_bounds[vi]
        t0 = max(lo, min(hi - 1, t0))
        cur_bounds[vi] = (lo, t0)
        h.changeColBounds(vi, float(lo), float(t0))
        left = branch(depth + 1)
        cur_bounds[vi] = (t0 + 1, hi)
        h.changeColBounds(vi, float(t0 + 1), float(hi))
        right = branch(depth + 1)
        cur_bounds[vi] = (lo, hi)
        h.changeColBounds(vi, float(lo), float(hi))
        return [vi, t0, left, right]

    tree = branch(0)
    proof = dict(scale=used_scale[0], cuts=cuts, tree=tree)
    # Self-verify immediately using pure integers!
    chk = verify_skill_proof(blk, fb, extra, obj_int, proof)
    if target_ub is None:
        require(chk is None, "expected infeasible proof")
    else:
        require(chk is not None and chk <= target_ub, f"proof UB {chk} > {target_ub}")
    return proof, chk, len(cuts), nodes[0]


def make_rat_mult(mu, lam, dm=250, dl=50000):
    """Round float (mu, lam) to small fixed-denominator exact integers (M, L, dm, dl)."""
    M = [max(0, round(dm * float(x))) for x in mu]
    dm_actual = sum(M)
    L = [max(0, round(dl * float(x))) for x in lam]
    return M, L, dm_actual, dl


def solve_skill_mip_oracle(blk, fb, extra, obj_int, tl=60.0):
    """Untrusted HiGHS oracle to pick target_ub before certifying."""
    import numpy as np
    import highspy as hp
    rows, bounds = skill_constraints(blk, fb, extra)
    n = len(bounds)
    d_obj = float(max((abs(c) for c in obj_int), default=1))
    h = hp.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 2)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 1e-9)
    h.setOptionValue("time_limit", tl)
    h.addVars(n, np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float))
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.ones(n, dtype=np.uint8))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.array([c / d_obj for c in obj_int], float))
    h.setMaximize()
    nnz = 0
    start, index, coeff, rhs = [], [], [], []
    for a, b in rows:
        start.append(nnz)
        nnz += len(a)
        index.extend(a.keys())
        coeff.extend(a.values())
        rhs.append(float(b))
    h.addRows(len(rhs), np.full(len(rhs), -hp.kHighsInf), np.array(rhs, float),
              nnz, np.array(start, np.int32), np.array(index, np.int32), np.array(coeff, float))
    h.run()
    st = h.getModelStatus()
    if st == hp.HighsModelStatus.kInfeasible:
        return None, None, True
    opt = (st == hp.HighsModelStatus.kOptimal)
    x = [int(round(v)) for v in h.getSolution().col_value]
    val = sum(obj_int[j] * x[j] for j in range(n))
    return val, x, opt


def generate():
    t0 = perf_counter()
    data = instance()
    m = model(data)
    nb = len(m.constraints)
    strengthen(m, data)
    skills, vowner, offsets, blocks = decompose(m, nb)
    tree = partition_spec(m)
    boxes = collect_boxes(tree, m.bounds)

    # Certified float multipliers found by DW/LP dual exploration on the 10 Lagrangian boxes
    # (converted to exact small rationals and re-verified strictly below 3664!).
    lag_mults = {
        "00":     ((0, 171, 362, 467), (1830, 234, 0), 1000, 100000),
        "010":    (M_EX, L_EX, DM_EX, DL_EX),
        "01110":  (M_EX, L_EX, DM_EX, DL_EX),
        "10":     (M_EX, L_EX, DM_EX, DL_EX),
        "1100":   (M_EX, L_EX, DM_EX, DL_EX),
        "1101":   (M_EX, L_EX, DM_EX, DL_EX),
        "11100":  ((0, 0, 1, 0), None, None, None),   # filled from LP below
        "111010": (None, None, None, None),
        "111011": (None, None, None, None),
        "1111":   (None, None, None, None),
    }

    # Pull crisp LP-dual multipliers directly for boxes where we didn't pin one
    for bname in ("00", "11100", "111010", "111011", "1111"):
        fb = boxes[bname]
        save = {i: m.bounds[i] for i in fb}
        for i, b in fb.items():
            m.bounds[i] = b
        hlp = m.solve()
        for i, b in save.items():
            m.bounds[i] = b
        p = hlp.getSolution()
        rd = [p.row_dual[nb - 10 + k] for k in range(10)]
        sgn = 1.0 if sum(rd[6:]) > 0 else -1.0
        mu = [max(0.0, sgn * rd[6 + a]) for a in range(4)]
        mu = [x / sum(mu) for x in mu]
        lam = [max(0.0, sgn * (rd[2 * t] - rd[2 * t + 1])) for t in range(3)]
        lam[2] = 0.0
        M, L, dm, dl = make_rat_mult(mu, lam)
        lag_mults[bname] = (tuple(M), tuple(L), dm, dl)

    # Proof cache keyed by (skill, rel_bounds, M, L, dm, dl) so shared skills prove ONCE!
    skill_proofs = {}
    proof_id_map = {}

    def solve_lp_ub(blk, fb, obj_int):
        import numpy as np
        import highspy as hp
        rows, bounds = skill_constraints(blk, fb, ())
        n = len(bounds)
        d_obj = float(max((abs(c) for c in obj_int), default=1))
        h = hp.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 2)
        h.addVars(n, np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float))
        h.changeColsCost(n, np.arange(n, dtype=np.int32), np.array([c / d_obj for c in obj_int], float))
        h.setMaximize()
        nnz = 0
        start, index, coeff, rhs = [], [], [], []
        for a, b in rows:
            start.append(nnz)
            nnz += len(a)
            index.extend(a.keys())
            coeff.extend(a.values())
            rhs.append(float(b))
        h.addRows(len(rhs), np.full(len(rhs), -hp.kHighsInf), np.array(rhs, float),
                  nnz, np.array(start, np.int32), np.array(index, np.int32), np.array(coeff, float))
        h.run()
        return int(h.getInfo().objective_function_value * d_obj) + 1

    def get_or_prove_lag(s, fb, M, L, dm, dl, slack_allow=0, force_exact=False, mip_hint=None):
        blk = blocks[s]
        rel = tuple(sorted((gi, fb[gi]) for gi in fb if gi in blk["vmap"]))
        ekey = ("lag", s, rel, M, L, dm, dl, True)
        if ekey in proof_id_map:
            return proof_id_map[ekey]
        key = ("lag", s, rel, M, L, dm, dl, False)
        if not force_exact and key in proof_id_map:
            pid0, chk0 = proof_id_map[key]
            mv0 = mip_hint
            if mv0 is None:
                mv0, _, opt0 = solve_skill_mip_oracle(blk, fb, (), lag_obj(blk, M, L, dm, dl), tl=45.0)
                require(opt0, f"oracle timeout {s} {rel}")
            if chk0 - mv0 <= slack_allow:
                return pid0, chk0
        obj_int = lag_obj(blk, M, L, dm, dl)
        # Fast path: if pure root LP closes with room to spare (no cuts, no branching!), use it!
        # Always use the exact zero-cut staircase for agonist_budget at M_EX, L_EX so all 7 boxes share it.
        if not force_exact and slack_allow > 0 and not (s == "agonist_budget" and (M, L, dm, dl) == (M_EX, L_EX, DM_EX, DL_EX)):
            lp_ub = solve_lp_ub(blk, fb, obj_int)
            mip_val = mip_hint
            if mip_val is None:
                mip_val, _, opt = solve_skill_mip_oracle(blk, fb, (), obj_int, tl=45.0)
                require(opt, f"oracle timeout {s} {rel}")
            if lp_ub - mip_val <= slack_allow:
                proof, chk, nc, nn = prove_skill(blk, fb, (), obj_int, lp_ub, cut_rounds=0, max_nodes=1)
                pid = str(len(skill_proofs))
                skill_proofs[pid] = dict(kind="lag", skill=s, rel=rel, M=list(M), L=list(L), dm=dm, dl=dl, proof=proof)
                if key not in proof_id_map or chk < proof_id_map[key][1]:
                    proof_id_map[key] = (pid, chk)
                print(f"  PROVED lag[{pid}] {s:24s} rel={len(rel)} LP-FAST ub={chk} t={perf_counter()-t0:.1f}s", flush=True)
                return pid, chk
        # Exact proof path
        mip_val = mip_hint
        if mip_val is None:
            mip_val, _, opt = solve_skill_mip_oracle(blk, fb, (), obj_int, tl=60.0)
            require(opt, f"oracle timeout {s} {rel}")
        t_ub = mip_val
        if s == "agonist_budget":
            proof, chk, nc, nn = prove_agonist_staircase(blk, fb, (), obj_int, t_ub, mode="full_unrestr")
        elif s == "terminal_bash":
            tb3_hits = [k for k, nm in enumerate(blk["names"]) if nm == ("threshold", "terminal_bash", 3, "aa8b48b8ebfde85c", 0)]
            tb2_hits = [k for k, nm in enumerate(blk["names"]) if nm == ("threshold", "terminal_bash", 2, "aa8b48b8ebfde85c", 0)]
            def prove_tb(cur_fb):
                _, cb = skill_constraints(blk, cur_fb, ())
                if tb3_hits and cb[tb3_hits[0]][0] < cb[tb3_hits[0]][1]:
                    vi = tb3_hits[0]
                    gi = blk["vlist"][vi]
                    lp, _, lc, ln = prove_tb({**cur_fb, gi: (0, 0)})
                    rp, _, rc, rn = prove_tb({**cur_fb, gi: (1, 1)})
                    pr = dict(sub=[vi, 0, lp, rp])
                    c = verify_skill_proof(blk, cur_fb, (), obj_int, pr)
                    require(c is not None and c <= t_ub, f"tb sub UB {c} > {t_ub}")
                    return pr, c, lc + rc, ln + rn
                if tb2_hits and cb[tb2_hits[0]][0] < cb[tb2_hits[0]][1] and cb[tb3_hits[0]][0] == 1:
                    vi = tb2_hits[0]
                    gi = blk["vlist"][vi]
                    lp, _, lc, ln = prove_tb({**cur_fb, gi: (0, 0)})
                    rp, _, rc, rn = prove_tb({**cur_fb, gi: (1, 1)})
                    pr = dict(sub=[vi, 0, lp, rp])
                    c = verify_skill_proof(blk, cur_fb, (), obj_int, pr)
                    require(c is not None and c <= t_ub, f"tb sub UB {c} > {t_ub}")
                    return pr, c, lc + rc, ln + rn
                return prove_skill(blk, cur_fb, (), obj_int, t_ub)
            proof, chk, nc, nn = prove_tb(fb)
        else:
            proof, chk, nc, nn = prove_skill(blk, fb, (), obj_int, t_ub)
        pid = str(len(skill_proofs))
        skill_proofs[pid] = dict(kind="lag", skill=s, rel=rel, M=list(M), L=list(L), dm=dm, dl=dl, proof=proof)
        proof_id_map[ekey] = (pid, chk)
        print(f"  PROVED lag[{pid}] {s:24s} rel={len(rel)} cuts={nc:3d} nodes={nn:4d} ub={chk} t={perf_counter()-t0:.1f}s", flush=True)
        return proof_id_map[ekey]

    lag_boxes = {}
    for bname, (M, L, dm, dl) in lag_mults.items():
        fb = boxes[bname]
        print(f"\n=== BOX {bname} (M={M}/{dm}, L={L}/{dl}) ===", flush=True)
        pids = {}
        const = dm * sum(L[t] * CAP[0] for t in range(3)) + dl * sum(M[a] * offsets[a] for a in range(4))
        limit = (TARGET + 1) * dm * dl
        mip_tot = const
        mip_map = {}
        for s in skills:
            obj_int = lag_obj(blocks[s], M, L, dm, dl)
            mv, _, opt = solve_skill_mip_oracle(blocks[s], fb, (), obj_int, tl=60.0)
            require(opt, f"box {bname} oracle timeout {s}")
            mip_map[s] = mv
            mip_tot += mv
        margin = limit - 1 - mip_tot
        print(f"  BOX {bname} oracle margin below {TARGET+1} = {margin / (dm*dl):.6f}", flush=True)
        require(margin >= 0, f"box {bname} rounded multipliers >= {TARGET+1}: {mip_tot/(dm*dl):.6f}")
        tot = const
        rem = margin
        # Prioritize agonist_budget for LP-FAST (when not M_EX/L_EX) so tiny skills absorb exact MIR proofs!
        order = ["agonist_budget"] + [s for s in skills if s != "agonist_budget"]
        for s in order:
            sa = rem
            pid, chk = get_or_prove_lag(s, fb, M, L, dm, dl, slack_allow=sa, force_exact=False, mip_hint=mip_map[s])
            pids[s] = pid
            tot += chk
            rem -= (chk - mip_map[s])
        print(f"  BOX {bname} TOTAL = {tot} / {dm*dl} = {tot/(dm*dl):.6f}  (< {TARGET+1}? {tot < limit})", flush=True)
        require(tot < limit, f"box {bname} failed to close: {tot/(dm*dl):.6f}")
        lag_boxes[bname] = dict(M=list(M), L=list(L), dm=dm, dl=dl, skills=pids)

    # Now certify the 2 knapsack boxes: 0110 and 01111 using exact (M_EX, L_EX, DM_EX, DL_EX)!
    knap_boxes = {}
    for bname in ("0110", "01111"):
        print(f"\n=== KNAPSACK BOX {bname} ===", flush=True)
        fb = boxes[bname]
        base_pids = {}
        phi_ub = {}
        for s in skills:
            pid, chk = get_or_prove_lag(s, fb, M_EX, L_EX, DM_EX, DL_EX, force_exact=True)
            base_pids[s] = pid
            phi_ub[s] = chk
        tot_num = DM_EX * sum(L_EX[t] * CAP[0] for t in range(3)) + DL_EX * sum(M_EX[a] * offsets[a] for a in range(4)) + sum(phi_ub.values())
        S = tot_num - (TARGET + 1) * DEN_EX
        print(f"  [{bname}] tot={tot_num}/{DEN_EX}={tot_num/DEN_EX:.6f} slack S={S} ({S/DEN_EX:.6f})", flush=True)
        require(S >= 0, "already closed by pure lag")

        # Build exact partition proof covering [wlo_triv, whi_triv] for every skill!
        sk_certs = {}
        for s in skills:
            blk = blocks[s]
            wlo_triv, whi_triv = w12_bounds(blk)
            w12 = w12_dict(blk)
            w12_pos = [(j, c) for j, c in w12.items()]
            w12_neg = [(j, -c) for j, c in w12.items()]
            obj_int = lag_obj(blk, M_EX, L_EX, DM_EX, DL_EX)
            obj_nw = no_w2_obj(blk)
            rel = tuple(sorted((gi, fb[gi]) for gi in fb if gi in blk["vmap"]))
            segs = []

            def prove_flex(lo_p, hi_p, mode, target_val):
                """Certify [lo_p, hi_p] directly, else wide MIR, else universal w1split + sc-lemma."""
                ex = [(w12_neg, -lo_p), (w12_pos, hi_p)]
                vec = obj_int if mode == "full" else obj_nw
                try:
                    pr, chk, _, _ = prove_skill(blk, fb, ex, vec, target_val, max_nodes=350)
                    return mode, chk, pr
                except ValueError:
                    if target_val is None:
                        raise
                try:
                    pr, chk, _, _ = prove_skill(blk, fb, ex, vec, target_val, max_nodes=200, wide=True)
                    return mode, chk, pr
                except ValueError:
                    pass
                from functools import reduce
                unit = reduce(gcd, (c for c in blk["wvec"][0] if c > 0))
                fl = (FLOOR[s] + unit - 1) // unit * unit
                w1_cap = fl + (S * 61) // DEN_EX
                w1d = {j: blk["wvec"][0][j] for j in range(len(blk["bounds"])) if blk["wvec"][0][j]}
                w1_neg = {j: -c for j, c in w1d.items()}
                tgt_f = phi_ub[s] - (S + 1)
                ex_l = ex + [(w1d, w1_cap)]
                lemmas = []
                cur_l = list(ex_l)
                ok_l = True
                for ai in range(4):
                    va, _, oa = solve_skill_mip_oracle(blk, fb, cur_l, blk["svec"][ai], tl=10.0)
                    if va is None:
                        ok_l = False
                        break
                    try:
                        lpr, _, _, _ = prove_skill(blk, fb, cur_l, blk["svec"][ai], va, max_nodes=250)
                    except ValueError:
                        ok_l = False
                        break
                    lemmas.append([ai, va, lpr])
                    cur_l.append(({j: blk["svec"][ai][j] for j in range(len(blk["bounds"])) if blk["svec"][ai][j]}, va))
                if ok_l:
                    try:
                        mpr, chk_l, _, _ = prove_skill(blk, fb, cur_l, vec, target_val, max_nodes=250)
                        ex_r = ex + [(w1_neg, -(w1_cap + 1))]
                        rv, _, _ = solve_skill_mip_oracle(blk, fb, ex_r, obj_int, tl=10.0)
                        try:
                            rpr, chk_r, _, _ = prove_skill(blk, fb, ex_r, obj_int, None if rv is None else tgt_f, max_nodes=400)
                        except ValueError:
                            rpr, chk_r, _, _ = prove_skill(blk, fb, ex_r, obj_int, None if rv is None else tgt_f, max_cuts=200, cut_rounds=4, max_nodes=800, wide=True)
                        require(chk_r is None or phi_ub[s] - chk_r > S, "flex right > tgt_f")
                        left_pr = dict(lemmas=lemmas, main=mpr)
                        pr = dict(w1split=[w1_cap, left_pr, rpr])
                        if mode == "nw":
                            return "w1mix", chk_l, pr
                        chk_v = verify_skill_proof(blk, fb, ex, obj_int, pr)
                        require(chk_v is not None and chk_v <= target_val, "flex full verify fail")
                        return "full", chk_v, pr
                    except ValueError:
                        pass
                # Safe fallback: if direct prove_skill with larger node budget succeeds, use it;
                # otherwise for gap>S intervals, certify the looser phi_ub bound (gap=0) and let DP decide.
                try:
                    pr, chk, _, _ = prove_skill(blk, fb, ex, vec, target_val, max_cuts=200, cut_rounds=4, max_nodes=600)
                    return mode, chk, pr
                except ValueError:
                    if mode == "full" and target_val == tgt_f:
                        pr, chk, _, _ = prove_skill(blk, fb, ex, obj_int, phi_ub[s], max_nodes=400)
                        return "full", chk, pr
                    raise

            def add_seg(a, b, mode):
                """Certify interval [a, b] under mode='full' or mode='nw'."""
                if a > b:
                    return
                ex = [(w12_neg, -a), (w12_pos, b)]
                vec = obj_int if mode == "full" else obj_nw
                val, _, opt = solve_skill_mip_oracle(blk, fb, ex, vec, tl=45.0)
                if val is None:
                    # Infeasible interval
                    pr, chk, nc, nn = prove_skill(blk, fb, ex, vec, None)
                    require(chk is None, "expected INF")
                    segs.append(dict(lo=a, hi=b, mode="inf", proof=pr))
                    return
                require(opt, f"oracle timeout {bname} {s} [{a},{b}] {mode}")
                md_out, chk, pr = prove_flex(a, b, mode, val)
                segs.append(dict(lo=a, hi=b, mode=md_out, ub=chk, proof=pr))

            def rec_cover(a0, b0):
                """Iteratively cover [a0, b0] using gap>S pruning and chunked flat-slope (nw) tails."""
                stack = [(a0, b0)]
                while stack:
                    a, b = stack.pop()
                    if a > b:
                        continue
                    ex = [(w12_neg, -a), (w12_pos, b)]
                    val, x, opt = solve_skill_mip_oracle(blk, fb, ex, obj_int, tl=30.0)
                    if val is None:
                        add_seg(a, b, "full")
                        continue
                    require(opt, f"oracle timeout {bname} {s} [{a},{b}]")
                    g = phi_ub[s] - val
                    if g > S:
                        md_out, chk, pr = prove_flex(a, b, "full", phi_ub[s] - (S + 1))
                        # If gap>S fell back to phi_ub on a wide interval (e.g. tool_error_recovery tail),
                        # bisect so the DP never sees spurious zero-gap states.
                        if md_out == "full" and chk > phi_ub[s] - (S + 1) and b - a >= 200:
                            mid = (a + b) // 2
                            stack.append((mid + 1, b))
                            stack.append((a, mid))
                            continue
                        segs.append(dict(lo=a, hi=b, mode=md_out, ub=chk, proof=pr))
                        continue
                    w_star = sum(c * x[j] for j, c in w12.items())
                    nw_star = sum(obj_nw[j] * x[j] for j in range(len(x)))
                    # Find the widest constant-sc nw interval starting at w_star: try full [w_star, b], then [w_star, w_star + span].
                    placed = False
                    tried_hi = set()
                    for hi_try in (b, min(b, w_star + 400), min(b, w_star + 100), min(b, w_star + 25)):
                        if hi_try <= w_star or hi_try in tried_hi:
                            continue
                        tried_hi.add(hi_try)
                        val_nw, _, opt_nw = solve_skill_mip_oracle(blk, fb, [(w12_neg, -w_star), (w12_pos, hi_try)], obj_nw, tl=20.0)
                        if opt_nw and val_nw is not None and val_nw <= nw_star:
                            try:
                                add_seg(w_star, hi_try, "nw")
                            except ValueError:
                                continue
                            stack.append((hi_try + 1, b))
                            stack.append((a, w_star - 1))
                            placed = True
                            break
                    if not placed:
                        add_seg(w_star, w_star, "full")
                        stack.append((w_star + 1, b))
                        stack.append((a, w_star - 1))

            if s == "agonist_budget":
                # Exact zero-cut, zero-branching 5-piece staircase covering [wlo_triv, whi_triv]:
                #   [wlo_triv, 49999]  : infeasible (w1 >= 25000, w2 >= 25000)
                #   [50000, 50363]     : nw, all sc_a <= -31 -> ub = -31 - 25000/61
                #   [50364, 50372]     : nw, sc_3 <= -31, sc_0..2 <= -30 -> ub = -30 - 59/244 - 25000/61
                #   [50373, 50993]     : nw, all sc_a <= -30 -> ub = -30 - 25000/61
                #   [50994, whi_triv]  : full pure LP (gap >= 0.555 > S for both 0110 and 01111)
                for lo_p, hi_p, md, smode, exact_t in [
                    (wlo_triv, 49999, "inf", "pure_lp", None),
                    (50000, 50363, "nw", "nw_50000_50363", -31 * DEN_EX - 25000 * 403 * DM_EX),
                    (50364, 50372, "nw", "nw_50364_50372", (-30 * DM_EX - M_EX[3]) * DL_EX - 25000 * 403 * DM_EX),
                    (50373, 50993, "nw", "nw_50373_50993", -30 * DEN_EX - 25000 * 403 * DM_EX),
                    (50994, whi_triv, "full", "pure_lp", phi_ub[s] - (S + 1)),
                ]:
                    ex_p = [(w12_neg, -lo_p), (w12_pos, hi_p)]
                    if md == "inf":
                        pr, chk, _, _ = prove_agonist_staircase(blk, fb, ex_p, obj_int, None, mode=smode)
                        require(chk is None, "expected INF")
                        segs.append(dict(lo=lo_p, hi=hi_p, mode="inf", proof=pr))
                    else:
                        vec_p = obj_int if md == "full" else obj_nw
                        pr, chk, _, _ = prove_agonist_staircase(blk, fb, ex_p, vec_p, exact_t, mode=smode)
                        segs.append(dict(lo=lo_p, hi=hi_p, mode=md, ub=chk, proof=pr))
            elif s == "terminal_bash":
                w1d = {j: blk["wvec"][0][j] for j in range(len(blk["bounds"])) if blk["wvec"][0][j]}
                w1_neg = {j: -c for j, c in w1d.items()}
                def prove_tb_seg(lo_p, hi_p, w1_cap, sc_ids):
                    ex_p = [(w12_neg, -lo_p), (w12_pos, hi_p)]
                    ex_l = ex_p + [(w1d, w1_cap)]
                    lemmas = []
                    cur_l = list(ex_l)
                    for ai in sc_ids:
                        lpr, _, _, _ = prove_skill(blk, fb, cur_l, blk["svec"][ai], 636)
                        lemmas.append([ai, 636, lpr])
                        cur_l.append(({j: blk["svec"][ai][j] for j in range(len(blk["bounds"])) if blk["svec"][ai][j]}, 636))
                    tgt_p = phi_ub[s] - (S + 1)
                    mpr, _, _, _ = prove_skill(blk, fb, cur_l, obj_int, tgt_p)
                    left_pr = dict(lemmas=lemmas, main=mpr)
                    ex_r = ex_p + [(w1_neg, -(w1_cap + 1))]
                    rv, _, ro = solve_skill_mip_oracle(blk, fb, ex_r, obj_int, tl=15.0)
                    right_pr, _, _, _ = prove_skill(blk, fb, ex_r, obj_int, None if rv is None else tgt_p)
                    pr = dict(w1split=[w1_cap, left_pr, right_pr])
                    chk = verify_skill_proof(blk, fb, ex_p, obj_int, pr)
                    require(chk is not None and chk <= tgt_p, f"tb seg UB {chk} > {tgt_p}")
                    segs.append(dict(lo=lo_p, hi=hi_p, mode="full", ub=chk, proof=pr))
                def prove_tb_w1mix(lo_p, hi_p, w1_cap, scc):
                    ex_p = [(w12_neg, -lo_p), (w12_pos, hi_p)]
                    tgt_nw = scc * DEN_EX - 32000 * 403 * DM_EX
                    tgt_f = phi_ub[s] - (S + 1)
                    ex_l = ex_p + [(w1d, w1_cap)]
                    lemmas = []
                    cur_l = list(ex_l)
                    for ai in range(4):
                        lpr, _, _, _ = prove_skill(blk, fb, cur_l, blk["svec"][ai], scc)
                        lemmas.append([ai, scc, lpr])
                        cur_l.append(({j: blk["svec"][ai][j] for j in range(len(blk["bounds"])) if blk["svec"][ai][j]}, scc))
                    mpr, chk_l, _, _ = prove_skill(blk, fb, cur_l, obj_nw, tgt_nw)
                    left_pr = dict(lemmas=lemmas, main=mpr)
                    ex_r = ex_p + [(w1_neg, -(w1_cap + 1))]
                    right_pr, chk_r, _, _ = prove_skill(blk, fb, ex_r, obj_int, tgt_f, max_cuts=200, cut_rounds=4)
                    require(chk_r is None or phi_ub[s] - chk_r > S, f"tb w1mix right > {tgt_f}")
                    pr = dict(w1split=[w1_cap, left_pr, right_pr])
                    chk_v = verify_skill_proof(blk, fb, ex_l, obj_nw, left_pr)
                    require(chk_v == chk_l and chk_v <= tgt_nw, f"tb w1mix left verify failed")
                    segs.append(dict(lo=lo_p, hi=hi_p, mode="w1mix", ub=chk_l, proof=pr))
                def prove_tb_gap(lo_p, hi_p, cut_rounds=3):
                    ex_p = [(w12_neg, -lo_p), (w12_pos, hi_p)]
                    tgt_f = phi_ub[s] - (S + 1)
                    pr, chk, _, _ = prove_skill(blk, fb, ex_p, obj_int, tgt_f, cut_rounds=cut_rounds)
                    segs.append(dict(lo=lo_p, hi=hi_p, mode="full", ub=chk, proof=pr))
                def prove_tb_nw(lo_p, hi_p, scc):
                    ex_p = [(w12_neg, -lo_p), (w12_pos, hi_p)]
                    tgt_nw = scc * DEN_EX - 32000 * 403 * DM_EX
                    pr, chk, _, _ = prove_skill(blk, fb, ex_p, obj_nw, tgt_nw)
                    segs.append(dict(lo=lo_p, hi=hi_p, mode="nw", ub=chk, proof=pr))
                add_seg(wlo_triv, 63999, "full")
                if bname == "0110":
                    prove_tb_seg(64000, 64176, 32176, (0, 1, 2, 3))
                    prove_tb_seg(64177, 64311, 32176, (3,))
                    prove_tb_nw(64312, 64420, 637)
                    prove_tb_gap(64421, 64751)
                    prove_tb_nw(64752, 64850, 638)
                    prove_tb_gap(64851, 65002)
                    prove_tb_gap(65003, whi_triv)
                else:
                    prove_tb_seg(64000, 64179, 32179, (2, 3))
                    for lo_p, hi_p, scc in [
                        (64180, 64586, 637),
                        (64587, 64993, 638),
                        (64994, 65200, 639),
                        (65201, 65405, 639),
                        (65406, 65819, 640),
                        (65820, 66237, 641),
                        (66238, 66657, 642),
                        (66658, 67078, 643),
                        (67079, 67502, 644),
                        (67503, 67927, 645),
                        (67928, 68353, 646),
                        (68354, 68380, 647),
                    ]:
                        prove_tb_w1mix(lo_p, hi_p, 32026, scc)
                    prove_tb_gap(68381, 69149)
                    prove_tb_gap(69150, whi_triv, cut_rounds=0)
            elif bname == "01111" and s == "tool_error_recovery":
                w1d = {j: blk["wvec"][0][j] for j in range(len(blk["bounds"])) if blk["wvec"][0][j]}
                w1_neg = {j: -c for j, c in w1d.items()}
                fl = 10525
                w1_cap = 10525
                tgt_f = phi_ub[s] - (S + 1)
                def ter_w1(lo_p, hi_p, md_out, scc, target_val, right_wide=False):
                    ex_p = [(w12_neg, -lo_p), (w12_pos, hi_p)]
                    ex_l = ex_p + [(w1d, w1_cap)]
                    if md_out == "w1mix":
                        # Nested split at 10524: w1<=10524 has sc<=scc-1, w1==10525 has sc<=scc.
                        ex_ll = ex_l + [(w1d, 10524)]
                        try:
                            ll_pr, _, _, _ = prove_skill(blk, fb, ex_ll, obj_nw, None, max_nodes=100)
                        except ValueError:
                            cur_ll = list(ex_ll)
                            ll_lems = []
                            for ai in range(4):
                                lpr, _, _, _ = prove_skill(blk, fb, cur_ll, blk["svec"][ai], scc - 1, max_nodes=300)
                                ll_lems.append([ai, scc - 1, lpr])
                                cur_ll.append(({j: blk["svec"][ai][j] for j in range(len(blk["bounds"])) if blk["svec"][ai][j]}, scc - 1))
                            mpr_ll, _, _, _ = prove_skill(blk, fb, cur_ll, obj_nw, target_val, max_nodes=200)
                            ll_pr = dict(lemmas=ll_lems, main=mpr_ll)
                        ex_lr = ex_l + [(w1_neg, -10525)]
                        cur_lr = list(ex_lr)
                        lr_lems = []
                        for ai in range(4):
                            lpr, _, _, _ = prove_skill(blk, fb, cur_lr, blk["svec"][ai], scc, max_nodes=300)
                            lr_lems.append([ai, scc, lpr])
                            cur_lr.append(({j: blk["svec"][ai][j] for j in range(len(blk["bounds"])) if blk["svec"][ai][j]}, scc))
                        mpr_lr, _, _, _ = prove_skill(blk, fb, cur_lr, obj_nw, target_val, max_nodes=100)
                        lr_pr = dict(lemmas=lr_lems, main=mpr_lr)
                        left_pr = dict(w1split=[10524, ll_pr, lr_pr])
                        vec_l = obj_nw
                        chk_l = verify_skill_proof(blk, fb, ex_l, vec_l, left_pr)
                    else:
                        lemmas = []
                        cur_l = list(ex_l)
                        for ai in range(4):
                            lpr, _, _, _ = prove_skill(blk, fb, cur_l, blk["svec"][ai], scc, max_nodes=300)
                            lemmas.append([ai, scc, lpr])
                            cur_l.append(({j: blk["svec"][ai][j] for j in range(len(blk["bounds"])) if blk["svec"][ai][j]}, scc))
                        vec_l = obj_int
                        mpr, chk_l, _, _ = prove_skill(blk, fb, cur_l, vec_l, target_val, max_nodes=300)
                        left_pr = dict(lemmas=lemmas, main=mpr)
                    ex_r = ex_p + [(w1_neg, -(w1_cap + 1))]
                    rpr, chk_r, _, _ = prove_skill(blk, fb, ex_r, obj_int, tgt_f,
                                                   max_cuts=200 if right_wide else 120,
                                                   cut_rounds=4 if right_wide else 3,
                                                   max_nodes=800 if right_wide else 400,
                                                   wide=right_wide)
                    require(chk_r is None or phi_ub[s] - chk_r > S, f"ter right fail {lo_p}..{hi_p}")
                    pr = dict(w1split=[w1_cap, left_pr, rpr])
                    chk_v = verify_skill_proof(blk, fb, ex_l, vec_l, left_pr)
                    require(chk_v == chk_l and chk_v <= target_val, f"ter left verify fail {lo_p}..{hi_p}")
                    ub_out = chk_v if md_out == "w1mix" else verify_skill_proof(blk, fb, ex_p, obj_int, pr)
                    segs.append(dict(lo=lo_p, hi=hi_p, mode=md_out, ub=ub_out, proof=pr))
                ter_w1(wlo_triv, 26762, "full", 411, tgt_f)
                ter_w1(26763, 27060, "w1mix", 412, 412 * DEN_EX - fl * 403 * DM_EX, right_wide=True)
                add_seg(27061, 27061, "full")
                ter_w1(27062, 27173, "full", 412, tgt_f)
                ter_w1(27174, 27471, "w1mix", 413, 413 * DEN_EX - fl * 403 * DM_EX)
                add_seg(27472, 27472, "full")
                ter_w1(27473, 27584, "full", 413, tgt_f)
                ter_w1(27585, 27882, "w1mix", 414, 414 * DEN_EX - fl * 403 * DM_EX)
                add_seg(27883, 27883, "full")
                ter_w1(27884, 27995, "full", 414, tgt_f)
                ter_w1(27996, 28293, "w1mix", 415, 415 * DEN_EX - fl * 403 * DM_EX)
                add_seg(28294, 28294, "full")
                ter_w1(28295, 28500, "full", 415, tgt_f)
                for lo_p, hi_p in [(28501, 29000), (29001, whi_triv)]:
                    pr, chk, _, _ = prove_skill(blk, fb, [(w12_neg, -lo_p), (w12_pos, hi_p)], obj_int, tgt_f, max_nodes=300)
                    segs.append(dict(lo=lo_p, hi=hi_p, mode="full", ub=chk, proof=pr))
            elif bname == "01111" and s == "uncertainty_bench":
                tgt_f = phi_ub[s] - (S + 1)
                pr, chk, _, _ = prove_skill(blk, fb, [(w12_neg, -wlo_triv), (w12_pos, 136083)], obj_int, tgt_f, max_nodes=300)
                segs.append(dict(lo=wlo_triv, hi=136083, mode="full", ub=chk, proof=pr))
                for lo_p, hi_p, ub_nw in [
                    (136084, 136121, 43444749244),
                    (136122, 136124, 43445757147),
                    (136125, 136131, 43446125892),
                    (136132, 136180, 43446715884),
                ]:
                    pr, chk, _, _ = prove_skill(blk, fb, [(w12_neg, -lo_p), (w12_pos, hi_p)], obj_nw, ub_nw, max_nodes=300, wide=True)
                    segs.append(dict(lo=lo_p, hi=hi_p, mode="nw", ub=chk, proof=pr))
                add_seg(136181, whi_triv, "nw")
            else:
                rec_cover(wlo_triv, whi_triv)

            segs.sort(key=lambda z: z["lo"])
            sk_certs[s] = dict(wlo=wlo_triv, whi=whi_triv, segs=segs)
            print(f"  [{bname}] {s:24s}: {len(segs):3d} certified intervals t={perf_counter()-t0:.1f}s", flush=True)

        knap_boxes[bname] = dict(skills=base_pids, intervals=sk_certs)

    cert = dict(
        schema="TGR22.OPT.v1",
        target=TARGET,
        M_ex=list(M_EX),
        L_ex=list(L_EX),
        dm_ex=DM_EX,
        dl_ex=DL_EX,
        tree=tree,
        skill_proofs=skill_proofs,
        lag_boxes=lag_boxes,
        knap_boxes=knap_boxes,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(CERT_FILE, "wt", encoding="utf-8") as f:
        json.dump(cert, f, separators=(",", ":"))
    print(f"\nWROTE {CERT_FILE} ({CERT_FILE.stat().st_size} B) in {perf_counter()-t0:.1f}s", flush=True)
    verify(cert, m, nb)


def verify(cert=None, m=None, nb=None):
    """Zero-trust pure-integer verifier. Uses NO HiGHS and NO floating point."""
    t0 = perf_counter()
    if cert is None:
        cert = json.loads(gzip.decompress(CERT_FILE.read_bytes()))
    if m is None:
        data = instance()
        m = model(data)
        nb = len(m.constraints)
        strengthen(m, data)
    require(cert["schema"] == "TGR22.OPT.v1", "bad cert schema")
    require(cert["target"] == TARGET, "bad target")
    require(tuple(cert["M_ex"]) == M_EX and tuple(cert["L_ex"]) == L_EX, "bad multipliers")
    require(cert["dm_ex"] == DM_EX and cert["dl_ex"] == DL_EX, "bad denoms")

    skills, vowner, offsets, blocks = decompose(m, nb)
    boxes = collect_boxes(cert["tree"], m.bounds)
    require(set(boxes) == set(cert["lag_boxes"]) | set(cert["knap_boxes"]), "incomplete box cover")
    require(not (set(cert["lag_boxes"]) & set(cert["knap_boxes"])), "overlapping box classes")

    # 1. Verify every shared single-skill proof
    verified_ub = {}
    for pid, entry in cert["skill_proofs"].items():
        s = entry["skill"]
        blk = blocks[s]
        fb = {gi: tuple(b) for gi, b in entry["rel"]}
        M, L, dm, dl = entry["M"], entry["L"], entry["dm"], entry["dl"]
        require(all(type(x) is int and x >= 0 for x in M + L) and sum(M) == dm and dm > 0 and dl > 0, "bad M/L")
        obj_int = lag_obj(blk, M, L, dm, dl)
        ub = verify_skill_proof(blk, fb, (), obj_int, entry["proof"])
        require(ub is not None, f"unexpected INF in lag proof {pid}")
        verified_ub[pid] = (s, tuple(M), tuple(L), dm, dl, tuple(sorted((gi, tuple(b)) for gi, b in entry["rel"])), ub)

    # 2. Verify all 10 pure-Lagrangian boxes strictly < 3664
    for bname, box in cert["lag_boxes"].items():
        fb = boxes[bname]
        M, L, dm, dl = tuple(box["M"]), tuple(box["L"]), box["dm"], box["dl"]
        tot = dm * sum(L[t] * CAP[0] for t in range(3)) + dl * sum(M[a] * offsets[a] for a in range(4))
        require(set(box["skills"]) == set(skills), f"missing skills in {bname}")
        for s in skills:
            pid = box["skills"][s]
            ps, pM, pL, pdm, pdl, prel, ub = verified_ub[pid]
            expected_rel = tuple(sorted((gi, fb[gi]) for gi in fb if gi in blocks[s]["vmap"]))
            require((ps, pM, pL, pdm, pdl, prel) == (s, M, L, dm, dl, expected_rel), f"proof mismatch in {bname}/{s}")
            tot += ub
        require(tot < (TARGET + 1) * dm * dl, f"box {bname} not below {TARGET+1}: {tot}/{dm*dl}")

    # 3. Verify the 2 exact w12-interval knapsack boxes
    for bname, box in cert["knap_boxes"].items():
        fb = boxes[bname]
        tot_num = DM_EX * sum(L_EX[t] * CAP[0] for t in range(3)) + DL_EX * sum(M_EX[a] * offsets[a] for a in range(4))
        phi_ub = {}
        for s in skills:
            pid = box["skills"][s]
            ps, pM, pL, pdm, pdl, prel, ub = verified_ub[pid]
            expected_rel = tuple(sorted((gi, fb[gi]) for gi in fb if gi in blocks[s]["vmap"]))
            require((ps, pM, pL, pdm, pdl, prel) == (s, M_EX, L_EX, DM_EX, DL_EX, expected_rel), f"knap proof mismatch {bname}/{s}")
            phi_ub[s] = ub
            tot_num += ub
        S = tot_num - (TARGET + 1) * DEN_EX
        require(S >= 0, f"unexpected negative S in {bname}")

        dp = {0: 0}
        for s in skills:
            blk = blocks[s]
            wlo_triv, whi_triv = w12_bounds(blk)
            w12 = w12_dict(blk)
            w12_pos = [(j, c) for j, c in w12.items()]
            w12_neg = [(j, -c) for j, c in w12.items()]
            obj_int = lag_obj(blk, M_EX, L_EX, DM_EX, DL_EX)
            obj_nw = no_w2_obj(blk)
            sc = box["intervals"][s]
            require(sc["wlo"] == wlo_triv and sc["whi"] == whi_triv, f"bad triv bounds {bname}/{s}")
            segs = sc["segs"]
            cursor = wlo_triv
            pts = {}
            for seg in segs:
                lo, hi, md = seg["lo"], seg["hi"], seg["mode"]
                require(type(lo) is int and type(hi) is int and lo == cursor and lo <= hi, f"hole/overlap {bname}/{s} at {cursor}")
                cursor = hi + 1
                ex = [(w12_neg, -lo), (w12_pos, hi)]
                if md == "inf":
                    chk = verify_skill_proof(blk, fb, ex, obj_int, seg["proof"])
                    require(chk is None, f"inf check failed {bname}/{s} [{lo},{hi}]")
                elif md == "full":
                    chk = verify_skill_proof(blk, fb, ex, obj_int, seg["proof"])
                    require(chk is not None and chk == seg["ub"], f"full check failed {bname}/{s} [{lo},{hi}]")
                    g = phi_ub[s] - chk
                    require(g >= 0, f"negative gap {bname}/{s} [{lo},{hi}]")
                    if g <= S:
                        for wv in range(lo, hi + 1):
                            if wv not in pts or g < pts[wv]:
                                pts[wv] = g
                elif md == "nw":
                    chk = verify_skill_proof(blk, fb, ex, obj_nw, seg["proof"])
                    require(chk is not None and chk == seg["ub"], f"nw check failed {bname}/{s} [{lo},{hi}]")
                    # For every w12 in [lo, hi], obj_int <= chk - FLAT_SLOPE * w12
                    # => gap >= phi_ub[s] - chk + FLAT_SLOPE * w12!
                    g0 = phi_ub[s] - chk + FLAT_SLOPE * lo
                    if g0 <= S:
                        dmax = (S - g0) // FLAT_SLOPE
                        for d in range(min(hi - lo, dmax) + 1):
                            wv = lo + d
                            g = g0 + FLAT_SLOPE * d
                            if g >= 0 and (wv not in pts or g < pts[wv]):
                                pts[wv] = g
                elif md == "w1mix":
                    # Dichotomy on w1 <= t (certified by obj_nw <= ub) vs w1 >= t + 1 (certified gap > S).
                    t_w1, left_pr, right_pr = seg["proof"]["w1split"]
                    require(type(t_w1) is int, f"bad w1mix split {bname}/{s} [{lo},{hi}]")
                    w1d = {j: blk["wvec"][0][j] for j in range(len(blk["bounds"])) if blk["wvec"][0][j]}
                    w1_neg = {j: -c for j, c in w1d.items()}
                    chk_l = verify_skill_proof(blk, fb, ex + [(w1d, t_w1)], obj_nw, left_pr)
                    require(chk_l is not None and chk_l == seg["ub"], f"w1mix left failed {bname}/{s} [{lo},{hi}]")
                    chk_r = verify_skill_proof(blk, fb, ex + [(w1_neg, -(t_w1 + 1))], obj_int, right_pr)
                    require(chk_r is None or phi_ub[s] - chk_r > S, f"w1mix right failed {bname}/{s} [{lo},{hi}]")
                    g0 = phi_ub[s] - chk_l + FLAT_SLOPE * lo
                    if g0 <= S:
                        dmax = (S - g0) // FLAT_SLOPE
                        for d in range(min(hi - lo, dmax) + 1):
                            wv = lo + d
                            g = g0 + FLAT_SLOPE * d
                            if g >= 0 and (wv not in pts or g < pts[wv]):
                                pts[wv] = g
                else:
                    raise ValueError(f"unknown mode {md}")
            require(cursor == whi_triv + 1, f"incomplete cover {bname}/{s}: {cursor} != {whi_triv+1}")
            # Transition DP
            ndp = {}
            plist = list(pts.items())
            for cw, cg in dp.items():
                for wv, gv in plist:
                    ng = cg + gv
                    if ng <= S:
                        nw = cw + wv
                        if nw not in ndp or ng < ndp[nw]:
                            ndp[nw] = ng
            dp = ndp
        require(WAVE_SUM not in dp, f"knapsack box {bname} NOT closed: dp[{WAVE_SUM}]={dp.get(WAVE_SUM)} <= {S}")

    print(f"VERIFIED EXACT OPT <= {TARGET} (pure integer, zero HiGHS, {len(cert['skill_proofs'])} shared skill proofs, {len(cert['lag_boxes'])} lag boxes, {len(cert['knap_boxes'])} knap boxes) in {perf_counter()-t0:.2f}s")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.generate:
        generate()
    else:
        verify()
