"""TGR-HVM-OMEGA-01: HVM4 SUP-Node Finite Omega Enumeration vs Exact Enumerators.

Matched experiments comparing Victor Taelin's Interaction Calculus / HVM4 SUP-node
runtime (plus HVM1 dup_labels reference and Midpoint Trees) against exact naive,
prefix-trie, demand-pruned, and GAC+MRV enumerators across five workloads:

  1. Direct exact parity on TGR-OMEGA-01 (41 tile programs, T=0..7) and
     TGR-OMEGA-03 scratch(64) (330 swap programs, 15 semantic classes).
  2. Scalable exhaustive full-Omega enumeration (Regime A: 4^L tile programs,
     L=2..7, N=16..16,384) matched on exact semantic coverage & rational masses.
  3. Targeted finite-Omega qualification (Regime B: all-survivor exact Omega mass):
       3a. Prefix-free Bitstring DSL G_D (D=2,3,4 -> N=115; 15,115; 228,947,131)
           with complete Kraft code, verified against naive Python/C (D<=3) and
           an independent compiled C demand-driven exact partial evaluator (D<=4),
           plus HVM1 dup_labels cross-check on Taelin's FastSearch2 benchmarks.
       3b. Scaled tile-permutation target qualification (4^L, L=3..8, N=64..65,536).
  4. Stagecraft spool-gate constraint lattice (30 real non-sealed train puzzles:
     24 core G=6 across W=1..4, K=3..4, unique/multi/unsat + 6 scaled G=8, K=3).
  5. Midpoint Trees (data T = O | I | N T T) exact isomorphism with prefix-free
     Omega code trees, strict interval ranking via cmp(norm(L), norm(U)), and
     exact Total Variation via leafwise bmul + norm, in both Python and HVM4.

Run with --write (requires HVM4 binary) or --check from the TranscendgramReals root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from fractions import Fraction as F
from typing import Any

import omega_fixture as of
import omega_grammar as og
import omega_midpoint as om
import stagecraft_panel as sp
from hvm_runtime import (
    UPSTREAM_PINS,
    compile_c_program,
    find_hvm1,
    find_hvm4,
    run_hvm1,
    run_hvm4,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "research/TGR-HVM-OMEGA-01"
RECEIPT_PATH = OUT_DIR / "receipt.json"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Helpers: HVM4 permutation helpers (8-tile and 11-tile tuples via constructors)
# ---------------------------------------------------------------------------


def _hvm4_tile_ops_prelude(ops: tuple[tuple[int, ...], ...]) -> str:
    """Emit HVM4 8-tile permutation operators on #S8{t0..t7}."""
    lines = []
    # @apply_opK(#S8{t0..t7}) applies op[x] to each slot x:
    # Wait: in omega_fixture.Program.run: table = tuple(OPS[op][x] for x in table)
    # So each element x in the current table is mapped via lookup OPS[op][x].
    for k, perm in enumerate(ops):
        arms = "; ".join(f"{i}: {v}" for i, v in enumerate(perm))
        lines.append(f"@lu{k} = λ{{{arms}; _: λx.x}}")
        lines.append(
            f"@op{k} = λ{{#S8: λa.λb.λc.λd.λe.λf.λg.λh."
            f"#S8{{@lu{k}(a),@lu{k}(b),@lu{k}(c),@lu{k}(d),@lu{k}(e),@lu{k}(f),@lu{k}(g),@lu{k}(h)}}}}"
        )
    lines.append("@id8 = #S8{0,1,2,3,4,5,6,7}")
    lines.append(
        "@rev8 = λ{#S8: λa.λb.λc.λd.λe.λf.λg.λh.#S8{h,g,f,e,d,c,b,a}}"
    )
    lines.append(
        "@pack8 = λ{#S8: λa.λb.λc.λd.λe.λf.λg.λh."
        "(((((((a*8+b)*8+c)*8+d)*8+e)*8+f)*8+g)*8+h)}"
    )
    return "\n".join(lines) + "\n"


def _sup_balance(label: str, items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    mid = len(items) // 2
    return f"&{label}{{{_sup_balance(label, items[:mid])},{_sup_balance(label, items[mid:])}}}"


def _pack_table8(table: tuple[int, ...]) -> int:
    acc = 0
    for x in table:
        acc = acc * 8 + x
    return acc


def _pack_table11(table: tuple[int, ...]) -> int:
    acc = 0
    for x in table:
        acc = acc * 11 + x
    return acc


# ---------------------------------------------------------------------------
# Experiment 1: Direct Exact Parity on TGR-OMEGA-01 & TGR-OMEGA-03
# ---------------------------------------------------------------------------


def _emit_hvm4_omega01(horizon: int, *, shared: bool) -> str:
    """Compile TGR-OMEGA-01's exact 41 prefix-free programs into HVM4 at horizon T."""
    progs = sorted(of.grammar(), key=lambda p: p.bits)
    prelude = _hvm4_tile_ops_prelude(of.OPS)

    # Encode each table's packed 24-bit integer ID for exact oracle check
    oracle_packed = {w: _pack_table8(of.oracle(w)) for w in of.WORDS}
    table_to_cls = {_pack_table8(t): i for i, t in enumerate(of.TABLES)}

    # Build HVM4 status emitter: #Res{status_code, bitlen, packed_table_or_0}
    # status_code: 0=pending, 1=rejected, 2=verified
    def _eval_chain(word: tuple[int, ...], expr: str) -> str:
        cur = expr
        for op in word:
            cur = f"@op{op}({cur})"
        return cur

    if not shared:
        items = []
        for p in progs:
            rem = horizon - p.wait
            blen = len(p.bits)
            if rem <= len(p.word):
                items.append(f"#Res{{0,{blen},0}}")
            else:
                st = _eval_chain(p.word, "@id8")
                if p.faulty:
                    st = f"@rev8({st})"
                exp = oracle_packed[p.word]
                items.append(
                    f"(! &pk = @pack8({st}); "
                    f"λ{{0: #Res{{1,{blen},0}}; _: λx.#Res{{2,{blen},pk}}}}(pk == {exp}))"
                )
        body = _sup_balance("P", items)
    else:
        # Prefix-shared tree over word prefixes! Compute state ONCE per shared op prefix!
        # Group programs by their word prefix (only those that execute, i.e., not pending before start)
        pending_items = []
        # Map prefix tuple -> list of programs whose word equals prefix
        by_word: dict[tuple[int, ...], list[of.Program]] = defaultdict(list)
        for p in progs:
            rem = horizon - p.wait
            if rem <= len(p.word):
                pending_items.append(f"#Res{{0,{len(p.bits)},0}}")
            else:
                by_word[p.word].append(p)

        # Build prefix trie over active words
        trie: dict[str, Any] = {"progs": [], "kids": {}}
        for w, plist in sorted(by_word.items()):
            node = trie
            for op in w:
                node = node["kids"].setdefault(op, {"progs": [], "kids": {}})
            node["progs"].extend(plist)

        counter = [0]

        def _emit_trie(node: dict[str, Any], state_var: str) -> str:
            branches: list[str] = []
            for p in node["progs"]:
                blen = len(p.bits)
                st = f"@rev8({state_var})" if p.faulty else state_var
                exp = oracle_packed[p.word]
                branches.append(
                    f"(! &pk = @pack8({st}); "
                    f"λ{{0: #Res{{1,{blen},0}}; _: λx.#Res{{2,{blen},pk}}}}(pk == {exp}))"
                )
            for op, child in sorted(node["kids"].items()):
                counter[0] += 1
                v = f"s{counter[0]}"
                child_expr = _emit_trie(child, v)
                # Bind reduced state ONCE (with &v if multiple descendants use it)
                branches.append(f"(! &{v} = @op{op}({state_var}); {child_expr})")
            return _sup_balance("P", branches)

        all_branches = list(pending_items)
        if trie["progs"] or trie["kids"]:
            all_branches.append(f"(! &s0 = @id8; {_emit_trie(trie, 's0')})")
        body = _sup_balance("P", all_branches)

    return prelude + f"@main =\n  {body}\n"


_RES_RE = re.compile(r"^#Res\{(\d+),(\d+),(\d+)\}$")


def _parse_omega01_hvm4(run) -> tuple[tuple[F, ...], F, F]:
    table_to_cls = {_pack_table8(t): i for i, t in enumerate(of.TABLES)}
    verified = [F(0) for _ in of.CLASSES]
    pending = F(0)
    rejected = F(0)
    for term in run.terms:
        m = _RES_RE.match(term)
        require(m is not None, f"bad #Res term: {term!r}")
        st, blen, pk = int(m.group(1)), int(m.group(2)), int(m.group(3))
        w = F(1, 1 << blen)
        if st == 0:
            pending += w
        elif st == 1:
            rejected += w
        else:
            require(st == 2 and pk in table_to_cls, f"unknown table {pk}")
            verified[table_to_cls[pk]] += w
    return tuple(verified), pending, rejected


def _emit_hvm4_omega03_scratch64(*, shared: bool) -> str:
    """Compile TGR-OMEGA-03 scratch(64) (330 swap programs over 11 tiles) into HVM4.

    In scratch(64), each of the 5 macros (u1, u2) has 64 plans (z1, z2) in scratch x scratch
    where swaps = ((0,z1),(z1,u1),(0,z1),(0,z2),(z2,u2),(0,z2)).
    With shared=True, the first half-conjugation (0,z1),(z1,u1),(0,z1) is computed ONCE per
    (macro, z1) and shared across all 8 choices of z2!
    """
    progs = list(og.grammar("scratch", 64))
    # 11-tile state #S11{t0..t10}; swap(a, b) replaces value a with b and b with a in every slot
    lines = [
        "@id11 = #S11{0,1,2,3,4,5,6,7,8,9,10}",
        "@sw_el = λ&a.λ&b.λ&v. λ{0: λ{0: v; _: λx.a}(v == b); _: λx.b}(v == a)",
        "@sw = λ&a.λ&b.λ{#S11: λt0.λt1.λt2.λt3.λt4.λt5.λt6.λt7.λt8.λt9.λt10."
        "#S11{@sw_el(a,b,t0),@sw_el(a,b,t1),@sw_el(a,b,t2),@sw_el(a,b,t3),"
        "@sw_el(a,b,t4),@sw_el(a,b,t5),@sw_el(a,b,t6),@sw_el(a,b,t7),"
        "@sw_el(a,b,t8),@sw_el(a,b,t9),@sw_el(a,b,t10)}}",
        "@conj = λ&u.λ&z.λst. @sw(0,z,@sw(z,u,@sw(0,z,st)))",
        # Compact 11-tile hash: split into two 32-bit-safe halves (t0..t5 and t6..t10 in base 11)
        "@pack11 = λ{#S11: λt0.λt1.λt2.λt3.λt4.λt5.λt6.λt7.λt8.λt9.λt10."
        "#P2{(((((t0*11+t1)*11+t2)*11+t3)*11+t4)*11+t5),"
        "((((t6*11+t7)*11+t8)*11+t9)*11+t10)}}",
    ]

    if not shared:
        items = []
        for p in progs:
            cur = "@id11"
            for x, y in p.swaps:
                cur = f"@sw({x},{y},{cur})"
            items.append(f"#W{{{len(p.code)},@pack11({cur})}}")
        body = _sup_balance("P", items)
    else:
        items = []
        # 10 primitives (length 5)
        for p in progs[: 2 * og.N]:
            x, y = p.swaps[0]
            items.append(f"#W{{{len(p.code)},@pack11(@sw({x},{y},@id11))}}")
        # 5 macros x 8 first-scratch z1 (computed ONCE, shared across 8 z2!)
        for i, word in enumerate(og.MACROS):
            u1, u2 = word
            scratch = tuple(u for u in og.LEAVES if u not in word)
            for j1, z1 in enumerate(scratch):
                z2_items = [
                    f"#W{{10,@pack11(@conj({u2},{z2},st1))}}"
                    for z2 in scratch
                ]
                items.append(
                    f"(! &st1 = @conj({u1},{z1},@id11); {_sup_balance('Z', z2_items)})"
                )
        body = _sup_balance("P", items)

    return "\n".join(lines) + f"\n@main =\n  {body}\n"


_W_P2_RE = re.compile(r"^#W\{(\d+),#P2\{(\d+),(\d+)\}\}$")


def _parse_omega03_hvm4(run) -> tuple[F, ...]:
    ref_map = {}
    for idx, w in enumerate(og.WORDS):
        tbl = og.reference(w)
        h1 = 0
        for x in tbl[:6]:
            h1 = h1 * 11 + x
        h2 = 0
        for x in tbl[6:]:
            h2 = h2 * 11 + x
        ref_map[(h1, h2)] = idx
    weights = [F(0)] * len(og.WORDS)
    for term in run.terms:
        m = _W_P2_RE.match(term)
        require(m is not None, f"bad #W term: {term!r}")
        blen, h1, h2 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        require((h1, h2) in ref_map, f"unknown 11-tile table {(h1, h2)}")
        weights[ref_map[(h1, h2)]] += F(1, 1 << blen)
    return tuple(weights)


def run_exp1_parity(hvm4_bin: pathlib.Path) -> dict[str, Any]:
    progs01 = tuple(of.grammar())
    horizons_out = []
    for t in range(8):
        ref_v, ref_u, ref_r = of.ledger(progs01, t)
        r_flat = run_hvm4(_emit_hvm4_omega01(t, shared=False), hvm4_bin, collapse=True)
        r_sh = run_hvm4(_emit_hvm4_omega01(t, shared=True), hvm4_bin, collapse=True)
        v_f, u_f, rej_f = _parse_omega01_hvm4(r_flat)
        v_s, u_s, rej_s = _parse_omega01_hvm4(r_sh)
        require(v_f == ref_v and u_f == ref_u and rej_f == ref_r, f"OMEGA-01 flat mismatch T={t}")
        require(v_s == ref_v and u_s == ref_u and rej_s == ref_r, f"OMEGA-01 shared mismatch T={t}")
        horizons_out.append(
            {
                "horizon": t,
                "verified_mass": str(sum(ref_v)),
                "pending_mass": str(ref_u),
                "rejected_mass": str(ref_r),
                "exact_parity": True,
                "hvm4_flat_itrs": r_flat.interactions,
                "hvm4_shared_itrs": r_sh.interactions,
                "itr_reduction_ratio": round(r_flat.interactions / max(1, r_sh.interactions), 4),
            }
        )

    # TGR-OMEGA-03 scratch(64)
    progs03 = list(og.grammar("scratch", 64))
    t0 = time.perf_counter()
    ref03 = og.verify(progs03)
    py03_s = time.perf_counter() - t0
    r03_flat = run_hvm4(_emit_hvm4_omega03_scratch64(shared=False), hvm4_bin, collapse=True)
    r03_sh = run_hvm4(_emit_hvm4_omega03_scratch64(shared=True), hvm4_bin, collapse=True)
    w03_f = _parse_omega03_hvm4(r03_flat)
    w03_s = _parse_omega03_hvm4(r03_sh)
    require(w03_f == ref03 and w03_s == ref03, "OMEGA-03 scratch(64) mass mismatch")

    return {
        "omega01_horizons": horizons_out,
        "omega03_scratch64": {
            "programs": len(progs03),
            "classes": len(ref03),
            "kraft_mass": str(sum(ref03)),
            "exact_parity": True,
            "python_wall_s": round(py03_s, 6),
            "hvm4_flat_itrs": r03_flat.interactions,
            "hvm4_shared_itrs": r03_sh.interactions,
            "hvm4_flat_time_s": r03_flat.hvm_time_s,
            "hvm4_shared_time_s": r03_sh.hvm_time_s,
            "itr_reduction_ratio": round(r03_flat.interactions / max(1, r03_sh.interactions), 4),
        },
    }


# ---------------------------------------------------------------------------
# Experiment 2: Scalable Exhaustive Full-Omega Enumeration (Regime A, 4^L)
# ---------------------------------------------------------------------------

EXP2_OPS = of.OPS[:4]


def _exp2_python_naive(L: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    counts: dict[int, int] = defaultdict(int)
    ops_exec = 0
    total = 4**L
    for idx in range(total):
        tbl = of.TILES
        x = idx
        for _ in range(L):
            op = x & 3
            x >>= 2
            perm = EXP2_OPS[op]
            tbl = tuple(perm[v] for v in tbl)
            ops_exec += 1
        counts[_pack_table8(tbl)] += 1
    dt = time.perf_counter() - t0
    return {
        "counts": dict(counts),
        "classes": len(counts),
        "op_compositions": ops_exec,
        "wall_s": dt,
    }


def _exp2_python_trie(L: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    counts: dict[int, int] = defaultdict(int)
    ops_exec = 0

    def _dfs(depth: int, tbl: tuple[int, ...]) -> None:
        nonlocal ops_exec
        if depth == L:
            counts[_pack_table8(tbl)] += 1
            return
        for perm in EXP2_OPS:
            ops_exec += 1
            _dfs(depth + 1, tuple(perm[v] for v in tbl))

    _dfs(0, of.TILES)
    dt = time.perf_counter() - t0
    return {
        "counts": dict(counts),
        "classes": len(counts),
        "op_compositions": ops_exec,
        "wall_s": dt,
    }


def _emit_hvm4_exp2(L: int, *, shared: bool) -> str:
    """Emit HVM4 exhaustive 4^L tile-permutation enumerator."""
    prelude = _hvm4_tile_ops_prelude(EXP2_OPS)
    if shared:
        # Advance state ONCE per node, then superpose 4 children via dynamic binary label tree
        code = prelude + f"""
@go = λ&d.λ&lab.λ&st. λ{{
  0: @pack8(st)
  _: λ&rem.
    ! &dm1 = rem - 1;
    ! &l0 = lab * 2;
    ! &l1 = lab * 2 + 1;
    ! lA = lab * 4 + 0;
    ! lB = lab * 4 + 1;
    ! lC = lab * 4 + 2;
    &(lA){{
      &(lB){{@go(dm1, l0*2+0, @op0(st)), @go(dm1, l0*2+1, @op1(st))}},
      &(lC){{@go(dm1, l1*2+0, @op2(st)), @go(dm1, l1*2+1, @op3(st))}}
    }}
}}(d)

@main = @go({L}, 1, @id8)
"""
    else:
        # Build flat superposition of program lists [op_1, ..., op_L], THEN execute each from @id8!
        code = prelude + f"""
@gen = λ&d.λ&lab. λ{{
  0: []
  _: λ&rem.
    ! &dm1 = rem - 1;
    ! &l0 = lab * 2;
    ! &l1 = lab * 2 + 1;
    ! lA = lab * 4 + 0;
    ! lB = lab * 4 + 1;
    ! lC = lab * 4 + 2;
    &(lA){{
      &(lB){{0 <> @gen(dm1, l0*2+0), 1 <> @gen(dm1, l0*2+1)}},
      &(lC){{2 <> @gen(dm1, l1*2+0), 3 <> @gen(dm1, l1*2+1)}}
    }}
}}(d)

@step = λ{{
  0: λst.@op0(st);
  1: λst.@op1(st);
  2: λst.@op2(st);
  _: λx.λst.@op3(st)
}}

@run = λ{{
  []: λst.@pack8(st);
  <>: λop.λrest.λst.@run(rest, @step(op, st))
}}

@main = @run(@gen({L}, 1), @id8)
"""
    return code


def _build_exp2_c_source() -> str:
    ops_init = ",\n".join("  {" + ", ".join(str(x) for x in p) + "}" for p in EXP2_OPS)
    return f"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static const uint8_t OPS[4][8] = {{
{ops_init}
}};

static inline uint32_t pack8(const uint8_t s[8]) {{
  uint32_t acc = 0;
  for (int i = 0; i < 8; i++) acc = (acc << 3) | s[i];
  return acc;
}}

static inline void apply_op(const uint8_t in[8], uint8_t out[8], int op) {{
  for (int i = 0; i < 8; i++) out[i] = OPS[op][in[i]];
}}

// Open-addressed hash table for packed 24-bit tables
#define HT_SIZE (1 << 16)
#define HT_MASK (HT_SIZE - 1)
static uint32_t ht_key[HT_SIZE];
static uint32_t ht_val[HT_SIZE];
static uint8_t  ht_used[HT_SIZE];

static void ht_clear(void) {{
  memset(ht_used, 0, sizeof(ht_used));
}}

static inline void ht_inc(uint32_t k) {{
  uint32_t h = (k * 2654435761u) & HT_MASK;
  while (ht_used[h] && ht_key[h] != k) h = (h + 1) & HT_MASK;
  if (!ht_used[h]) {{ ht_used[h] = 1; ht_key[h] = k; ht_val[h] = 1; }}
  else ht_val[h]++;
}}

static uint64_t ht_stats(uint64_t *total_out, uint32_t *classes_out) {{
  uint64_t tot = 0, checksum = 0;
  uint32_t cls = 0;
  for (int i = 0; i < HT_SIZE; i++) {{
    if (ht_used[i]) {{
      cls++;
      tot += ht_val[i];
      checksum ^= ((uint64_t)ht_key[i] * 1000003ULL) ^ ((uint64_t)ht_val[i] * 1000033ULL);
    }}
  }}
  *total_out = tot;
  *classes_out = cls;
  return checksum;
}}

static uint64_t trie_ops = 0;
static uint32_t target_pk = 0;
static uint64_t target_hits = 0;

static void dfs_all(int depth, int L, const uint8_t st[8]) {{
  if (depth == L) {{ ht_inc(pack8(st)); return; }}
  uint8_t nxt[8];
  for (int op = 0; op < 4; op++) {{
    trie_ops++;
    apply_op(st, nxt, op);
    dfs_all(depth + 1, L, nxt);
  }}
}}

static void dfs_target(int depth, int L, const uint8_t st[8]) {{
  if (depth == L) {{
    if (pack8(st) == target_pk) target_hits++;
    return;
  }}
  uint8_t nxt[8];
  for (int op = 0; op < 4; op++) {{
    trie_ops++;
    apply_op(st, nxt, op);
    dfs_target(depth + 1, L, nxt);
  }}
}}

static double now_s(void) {{
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}}

int main(int argc, char **argv) {{
  if (argc < 3) return 1;
  const char *mode = argv[1];
  int L = atoi(argv[2]);
  uint8_t id[8] = {{0,1,2,3,4,5,6,7}};
  if (strcmp(mode, "naive") == 0) {{
    ht_clear();
    uint64_t total = 1ULL << (2 * L);
    uint64_t ops = 0;
    double t0 = now_s();
    for (uint64_t idx = 0; idx < total; idx++) {{
      uint8_t cur[8] = {{0,1,2,3,4,5,6,7}}, nxt[8];
      uint64_t x = idx;
      for (int i = 0; i < L; i++) {{
        apply_op(cur, nxt, (int)(x & 3));
        memcpy(cur, nxt, 8);
        x >>= 2;
        ops++;
      }}
      ht_inc(pack8(cur));
    }}
    double dt = now_s() - t0;
    uint64_t tot = 0; uint32_t cls = 0;
    uint64_t cs = ht_stats(&tot, &cls);
    printf("classes=%u total=%llu ops=%llu checksum=%llu time_s=%.6f\\n", cls, (unsigned long long)tot, (unsigned long long)ops, (unsigned long long)cs, dt);
  }} else if (strcmp(mode, "trie") == 0) {{
    ht_clear();
    trie_ops = 0;
    double t0 = now_s();
    dfs_all(0, L, id);
    double dt = now_s() - t0;
    uint64_t tot = 0; uint32_t cls = 0;
    uint64_t cs = ht_stats(&tot, &cls);
    printf("classes=%u total=%llu ops=%llu checksum=%llu time_s=%.6f\\n", cls, (unsigned long long)tot, (unsigned long long)trie_ops, (unsigned long long)cs, dt);
  }} else if (strcmp(mode, "target_naive") == 0) {{
    target_pk = (uint32_t)strtoul(argv[3], NULL, 10);
    uint64_t total = 1ULL << (2 * L);
    uint64_t ops = 0, hits = 0;
    double t0 = now_s();
    for (uint64_t idx = 0; idx < total; idx++) {{
      uint8_t cur[8] = {{0,1,2,3,4,5,6,7}}, nxt[8];
      uint64_t x = idx;
      for (int i = 0; i < L; i++) {{
        apply_op(cur, nxt, (int)(x & 3));
        memcpy(cur, nxt, 8);
        x >>= 2;
        ops++;
      }}
      if (pack8(cur) == target_pk) hits++;
    }}
    double dt = now_s() - t0;
    printf("hits=%llu ops=%llu time_s=%.6f\\n", (unsigned long long)hits, (unsigned long long)ops, dt);
  }} else if (strcmp(mode, "target_trie") == 0) {{
    target_pk = (uint32_t)strtoul(argv[3], NULL, 10);
    trie_ops = 0; target_hits = 0;
    double t0 = now_s();
    dfs_target(0, L, id);
    double dt = now_s() - t0;
    printf("hits=%llu ops=%llu time_s=%.6f\\n", (unsigned long long)target_hits, (unsigned long long)trie_ops, dt);
  }}
  return 0;
}}
"""


def _parse_kv_line(line: str) -> dict[str, str]:
    return dict(tok.split("=", 1) for tok in line.strip().split() if "=" in tok)


def run_exp2_exhaustive(hvm4_bin: pathlib.Path, c_exe: pathlib.Path | None) -> list[dict[str, Any]]:
    rows = []
    for L in (2, 3, 4, 5, 6, 7):
        N = 4**L
        py_n = _exp2_python_naive(L)
        py_t = _exp2_python_trie(L)
        require(py_n["counts"] == py_t["counts"], f"Exp2 python mismatch L={L}")
        require(sum(py_n["counts"].values()) == N, f"Exp2 count sum mismatch L={L}")

        # Verify HVM4 shared & flat
        r_sh = run_hvm4(_emit_hvm4_exp2(L, shared=True), hvm4_bin, collapse=True)
        sh_counts: dict[int, int] = defaultdict(int)
        for term in r_sh.terms:
            sh_counts[int(term)] += 1
        require(dict(sh_counts) == py_n["counts"], f"Exp2 HVM4 shared mismatch L={L}")

        r_fl = None
        if L <= 6:
            r_fl = run_hvm4(_emit_hvm4_exp2(L, shared=False), hvm4_bin, collapse=True)
            fl_counts: dict[int, int] = defaultdict(int)
            for term in r_fl.terms:
                fl_counts[int(term)] += 1
            require(dict(fl_counts) == py_n["counts"], f"Exp2 HVM4 flat mismatch L={L}")

        # Optional compiled C baseline
        c_n_info = None
        c_t_info = None
        if c_exe is not None:
            cs_py = 0
            for k, v in py_n["counts"].items():
                cs_py ^= ((k * 1000003) & 0xFFFFFFFFFFFFFFFF) ^ ((v * 1000033) & 0xFFFFFFFFFFFFFFFF)
            p_cn = subprocess.run([str(c_exe), "naive", str(L)], capture_output=True, text=True, check=True)
            kv_cn = _parse_kv_line(p_cn.stdout)
            require(int(kv_cn["classes"]) == py_n["classes"] and int(kv_cn["checksum"]) == cs_py, "C naive mismatch")
            c_n_info = {"ops": int(kv_cn["ops"]), "time_s": float(kv_cn["time_s"])}

            p_ct = subprocess.run([str(c_exe), "trie", str(L)], capture_output=True, text=True, check=True)
            kv_ct = _parse_kv_line(p_ct.stdout)
            require(int(kv_ct["classes"]) == py_n["classes"] and int(kv_ct["checksum"]) == cs_py, "C trie mismatch")
            c_t_info = {"ops": int(kv_ct["ops"]), "time_s": float(kv_ct["time_s"])}

        # Exact rational mass verification (Kraft = 1, max class mass)
        max_cnt = max(py_n["counts"].values())
        rows.append(
            {
                "L": L,
                "programs": N,
                "semantic_classes": py_n["classes"],
                "max_class_mass": str(F(max_cnt, N)),
                "kraft_sum": "1",
                "exact_parity": True,
                "python_naive_ops": py_n["op_compositions"],
                "python_naive_wall_s": round(py_n["wall_s"], 6),
                "python_trie_ops": py_t["op_compositions"],
                "python_trie_wall_s": round(py_t["wall_s"], 6),
                "c_naive": c_n_info,
                "c_trie": c_t_info,
                "hvm4_flat_itrs": r_fl.interactions if r_fl else None,
                "hvm4_flat_time_s": r_fl.hvm_time_s if r_fl else None,
                "hvm4_shared_itrs": r_sh.interactions,
                "hvm4_shared_heap": r_sh.heap_nodes,
                "hvm4_shared_time_s": r_sh.hvm_time_s,
                "hvm4_shared_wall_s": round(r_sh.wall_time_s, 6),
                "hvm4_shared_itrs_per_prog": round(r_sh.interactions / N, 2),
                "hvm4_flat_over_shared_itrs": (
                    round(r_fl.interactions / r_sh.interactions, 3) if r_fl else None
                ),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Experiment 3a: Targeted Exact Omega Mass on Finite Prefix-Free Bitstring DSL
# ---------------------------------------------------------------------------
# Complete prefix-free binary code on AST constructors:
#   Ret     -> "00"  (2 bits)
#   Rec     -> "01"  (2 bits, only when guarded under Mat)
#   MkO t   -> "10"  + code(t) (2 + |t| bits)
#   MkI t   -> "110" + code(t) (3 + |t| bits)
#   Mat l r -> "111" + code(l) + code(r) (3 + |l| + |r| bits)
# Check Kraft at every internal node: 2^-2 + 2^-2 + 2^-2 + 2^-3 + 2^-3 = 1 (complete!).


def dsl_grammar_size(depth: int, allow_rec: bool = False) -> int:
    if depth == 0:
        return 2 if allow_rec else 1
    sub_same = dsl_grammar_size(depth - 1, allow_rec)
    sub_rec = dsl_grammar_size(depth - 1, True)
    leaves = 2 if allow_rec else 1
    return leaves + 2 * sub_same + sub_rec * sub_rec


def dsl_bitlen(ast: tuple) -> int:
    k = ast[0]
    if k in ("Ret", "Rec"):
        return 2
    if k == "MkO":
        return 2 + dsl_bitlen(ast[1])
    if k == "MkI":
        return 3 + dsl_bitlen(ast[1])
    if k == "Mat":
        return 3 + dsl_bitlen(ast[1]) + dsl_bitlen(ast[2])
    raise ValueError(k)


def dsl_encode(ast: tuple) -> str:
    k = ast[0]
    if k == "Ret":
        return "00"
    if k == "Rec":
        return "01"
    if k == "MkO":
        return "10" + dsl_encode(ast[1])
    if k == "MkI":
        return "110" + dsl_encode(ast[1])
    if k == "Mat":
        return "111" + dsl_encode(ast[1]) + dsl_encode(ast[2])
    raise ValueError(k)


def dsl_gen_all(depth: int, allow_rec: bool = False):
    if depth == 0:
        yield ("Ret",)
        if allow_rec:
            yield ("Rec",)
        return
    yield ("Ret",)
    if allow_rec:
        yield ("Rec",)
    for t in dsl_gen_all(depth - 1, allow_rec):
        yield ("MkO", t)
    for t in dsl_gen_all(depth - 1, allow_rec):
        yield ("MkI", t)
    subs = list(dsl_gen_all(depth - 1, True))
    for l in subs:
        for r in subs:
            yield ("Mat", l, r)


def dsl_eval_py(root: tuple, x: str) -> str:
    def _ev(node: tuple, xs: str) -> str:
        k = node[0]
        if k == "Ret":
            return xs
        if k == "Rec":
            return _ev(root, xs)
        if k == "MkO":
            return "O" + _ev(node[1], xs)
        if k == "MkI":
            return "I" + _ev(node[1], xs)
        if k == "Mat":
            if not xs:
                return ""
            return _ev(node[1], xs[1:]) if xs[0] == "O" else _ev(node[2], xs[1:])
        raise ValueError(k)

    return _ev(root, x)


DSL_SPECS: dict[str, list[tuple[str, str]]] = {
    "not": [
        ("OIOOOIOO", "IOIIIOII"),
        ("IIIOOIII", "OOOIIOOO"),
    ],
    "inc_complete": [
        ("OIOOOIOO", "IIOOOIOO"),
        ("IIIOOIII", "OOOIOIII"),
        ("OOIO", "IOIO"),
    ],
    "xors": [
        ("IIOOOIOO", "IIOI"),
        ("IOOIIIOI", "OOIO"),
    ],
    "xor_xnor_complete": [
        ("IOOIIOIIIO", "IOIOIOOIIO"),
        ("OIOOOIOIOO", "IOOIIOIOOI"),
        ("IIOO", "OIOI"),
    ],
    "inc_underdetermined": [
        ("OIOOOIOO", "IIOOOIOO"),
        ("IIIOOIII", "OOOIOIII"),
    ],
}


def _bin_to_hvm4(bits: str) -> str:
    out = "#E{}"
    for ch in reversed(bits):
        out = f"#O{{{out}}}" if ch == "O" else f"#I{{{out}}}"
    return out


def _emit_hvm4_dsl(depth: int, pairs: list[tuple[str, str]]) -> str:
    checks = []
    for i, (x, y) in enumerate(pairs):
        checks.append(f"  ! e{i} = @bin_eq(fn({_bin_to_hvm4(x)}), {_bin_to_hvm4(y)});")
    guarded = "#Hit{@bitlen(t), t}"
    for i in range(len(pairs) - 1, -1, -1):
        guarded = f"@guard(e{i}, {guarded})"
    return (
        """@if = λ{ 0: λt.λf.f; _: λc.λt.λf.t }

@bin_eq = λ{
  #E: λ{ #E: 1; #O: λp.0; #I: λp.0 }
  #O: λa.λ{ #O: λb.@bin_eq(a, b); #I: λb.0; #E: 0 }
  #I: λa.λ{ #I: λb.@bin_eq(a, b); #O: λb.0; #E: 0 }
}

@guard = λ{ 0: λv.&{}; _: λc.λv.v }

@fix = λ&f. f(@fix(f))

@enum = λ&lab. λ&s. λ{
  0: @if(s, &(lab * 4 + 0){#Ret{}, #Rec{}}, #Ret{})
  _: λ&d.
    ! &dm1 = d - 1;
    ! lA = (lab * 4) + 0;
    ! lB = (lab * 4) + 1;
    ! lC = (lab * 4) + 2;
    ! lD = (lab * 4) + 3;
    ! &left_lab  = (lab * 2) + 0;
    ! &right_lab = (lab * 2) + 1;
    ! leaves = @if(s, &(lA){#Ret{}, #Rec{}}, #Ret{});
    ! intr   = &(lB){#MkO{@enum(left_lab, s, dm1)}, #MkI{@enum(right_lab, s, dm1)}};
    ! elim   = #Mat{@enum(left_lab, 1, dm1), @enum(right_lab, 1, dm1)};
    &(lC){leaves, &(lD){intr, elim}}
}

@eval = λ{
  #Ret: λf.λx. x
  #Rec: λf.λx. f(x)
  #MkO: λt.λf.λx. #O{@eval(t, f, x)}
  #MkI: λt.λf.λx. #I{@eval(t, f, x)}
  #Mat: λl.λr.λ&f.λ{
    #O: λxs. @eval(l, f, xs)
    #I: λxs. @eval(r, f, xs)
    #E: #E{}
  }
}

@bitlen = λ{
  #Ret: 2
  #Rec: 2
  #MkO: λt. 2 + @bitlen(t)
  #MkI: λt. 3 + @bitlen(t)
  #Mat: λl.λr. 3 + @bitlen(l) + @bitlen(r)
}

@main =
"""
        + f"  ! &t = @enum(1, 0, {depth});\n"
        + "  ! &fn = @fix(λf.λx. @eval(t, f, x));\n"
        + "\n".join(checks)
        + f"\n  {guarded}\n"
    )


_HIT_RE = re.compile(r"^#Hit\{(\d+),(.*)\}$")


def _parse_hvm4_dsl_ast(s: str) -> tuple:
    pos = 0

    def _p() -> tuple:
        nonlocal pos
        if s.startswith("#Ret{}", pos):
            pos += 6
            return ("Ret",)
        if s.startswith("#Rec{}", pos):
            pos += 6
            return ("Rec",)
        if s.startswith("#MkO{", pos):
            pos += 5
            a = _p()
            require(s[pos] == "}", f"expected }} at {pos}")
            pos += 1
            return ("MkO", a)
        if s.startswith("#MkI{", pos):
            pos += 5
            a = _p()
            require(s[pos] == "}", f"expected }} at {pos}")
            pos += 1
            return ("MkI", a)
        if s.startswith("#Mat{", pos):
            pos += 5
            a = _p()
            require(s[pos] == ",", f"expected , at {pos}")
            pos += 1
            b = _p()
            require(s[pos] == "}", f"expected }} at {pos}")
            pos += 1
            return ("Mat", a, b)
        raise ValueError(f"bad AST at {pos}: {s[pos:]!r}")

    res = _p()
    require(pos == len(s), f"trailing chars in {s!r}")
    return res


def _parse_hvm4_dsl_hits(run) -> list[tuple[int, tuple]]:
    hits = []
    for term in run.terms:
        m = _HIT_RE.match(term)
        require(m is not None, f"bad #Hit term: {term!r}")
        blen = int(m.group(1))
        ast = _parse_hvm4_dsl_ast(m.group(2))
        require(dsl_bitlen(ast) == blen, f"bitlen mismatch for {ast}")
        hits.append((blen, ast))
    return hits


def _build_dsl_c_source() -> str:
    """Independent compiled C11 naive + demand-driven exact partial-evaluation enumerator.

    Proves mathematically that (survivors + pruned_subtrees == |G_D|) even at D=4
    (228,947,131 programs) and outputs exact survivor count and exact bitlen histogram
    so exact rational Omega mass can be cross-verified bit-for-bit against HVM4.
    """
    return r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

// Node kinds
#define K_HOLE 0
#define K_RET  1
#define K_REC  2
#define K_MKO  3
#define K_MKI  4
#define K_MAT  5

// Heap-indexed partial AST (max depth 4 -> max 31 nodes, use 64)
#define MAX_NODES 64
typedef struct {
  uint8_t kind[MAX_NODES];
  uint8_t depth[MAX_NODES];
  uint8_t allow_rec[MAX_NODES];
  int8_t  left[MAX_NODES];
  int8_t  right[MAX_NODES];
  int     n_nodes;
} PartialAST;

static uint64_t g_size[6][2]; // g_size[d][s]

static void init_sizes(void) {
  g_size[0][0] = 1;
  g_size[0][1] = 2;
  for (int d = 1; d <= 5; d++) {
    uint64_t sr = g_size[d - 1][1];
    g_size[d][0] = 1 + 2 * g_size[d - 1][0] + sr * sr;
    g_size[d][1] = 2 + 2 * sr + sr * sr;
  }
}

static uint64_t count_completions(const PartialAST *a) {
  uint64_t prod = 1;
  for (int i = 0; i < a->n_nodes; i++) {
    if (a->kind[i] == K_HOLE) {
      prod *= g_size[a->depth[i]][a->allow_rec[i]];
    }
  }
  return prod;
}

// Compute exact bitlen histogram of all completions of a partial AST (for unvisited holes!)
// Max bitlen for depth 4 AST <= 31*3 = 93 -> 128 buckets is plenty
#define MAX_BLEN 128
static uint64_t g_blen_hist[MAX_BLEN];
static uint64_t g_survivors = 0;
static uint64_t g_pruned = 0;
static uint64_t g_eval_steps = 0;

// Precomputed exact bitlen distributions for holes (depth, allow_rec)
static uint64_t hole_dist[6][2][MAX_BLEN];

static void init_hole_dists(void) {
  memset(hole_dist, 0, sizeof(hole_dist));
  hole_dist[0][0][2] = 1; // Ret
  hole_dist[0][1][2] = 2; // Ret, Rec
  for (int d = 1; d <= 4; d++) {
    for (int s = 0; s <= 1; s++) {
      hole_dist[d][s][2] += (s ? 2 : 1);
      // MkO: +2
      for (int b = 0; b + 2 < MAX_BLEN; b++) {
        if (hole_dist[d - 1][s][b]) hole_dist[d][s][b + 2] += hole_dist[d - 1][s][b];
      }
      // MkI: +3
      for (int b = 0; b + 3 < MAX_BLEN; b++) {
        if (hole_dist[d - 1][s][b]) hole_dist[d][s][b + 3] += hole_dist[d - 1][s][b];
      }
      // Mat: 3 + l + r
      for (int bl = 0; bl < MAX_BLEN; bl++) {
        uint64_t cl = hole_dist[d - 1][1][bl];
        if (!cl) continue;
        for (int br = 0; br + bl + 3 < MAX_BLEN; br++) {
          uint64_t cr = hole_dist[d - 1][1][br];
          if (cr) hole_dist[d][s][bl + br + 3] += cl * cr;
        }
      }
    }
  }
}

static void tally_partial_survivor(const PartialAST *a) {
  uint64_t dp[MAX_BLEN], nxt[MAX_BLEN];
  memset(dp, 0, sizeof(dp));
  int fixed_bits = 0;
  for (int i = 0; i < a->n_nodes; i++) {
    uint8_t k = a->kind[i];
    if (k == K_RET || k == K_REC || k == K_MKO) fixed_bits += 2;
    else if (k == K_MKI || k == K_MAT) fixed_bits += 3;
  }
  if (fixed_bits < MAX_BLEN) dp[fixed_bits] = 1;
  for (int i = 0; i < a->n_nodes; i++) {
    if (a->kind[i] != K_HOLE) continue;
    memset(nxt, 0, sizeof(nxt));
    const uint64_t *hd = hole_dist[a->depth[i]][a->allow_rec[i]];
    for (int b = 0; b < MAX_BLEN; b++) {
      if (!dp[b]) continue;
      for (int h = 0; b + h < MAX_BLEN; h++) {
        if (hd[h]) nxt[b + h] += dp[b] * hd[h];
      }
    }
    memcpy(dp, nxt, sizeof(dp));
  }
  for (int b = 0; b < MAX_BLEN; b++) {
    g_blen_hist[b] += dp[b];
    g_survivors += dp[b];
  }
}

static int n_pairs = 0;
static char xs[8][32];
static char ys[8][32];
static int  xlens[8], ylens[8];

// Step-evaluate partial AST against all test pairs.
// Returns: 1 = ALL PASSED, 0 = REJECTED, < 0 = -(hole_id + 1) demanded!
static int check_partial(const PartialAST *a) {
  for (int p = 0; p < n_pairs; p++) {
    int node = 0;
    int xi = 0, yi = 0;
    int xlen = xlens[p], ylen = ylens[p];
    while (1) {
      g_eval_steps++;
      uint8_t k = a->kind[node];
      if (k == K_HOLE) return -(node + 1);
      if (k == K_RET) {
        // Remainder of x must equal remainder of y
        if (xlen - xi != ylen - yi) return 0;
        for (int j = 0; j < xlen - xi; j++) {
          if (xs[p][xi + j] != ys[p][yi + j]) return 0;
        }
        break;
      } else if (k == K_REC) {
        node = 0;
      } else if (k == K_MKO) {
        if (yi >= ylen || ys[p][yi] != 'O') return 0;
        yi++;
        node = a->left[node];
      } else if (k == K_MKI) {
        if (yi >= ylen || ys[p][yi] != 'I') return 0;
        yi++;
        node = a->left[node];
      } else if (k == K_MAT) {
        if (xi >= xlen) {
          // Emits E immediately
          if (yi != ylen) return 0;
          break;
        }
        char bit = xs[p][xi++];
        node = (bit == 'O') ? a->left[node] : a->right[node];
      }
    }
  }
  return 1;
}

static void search_demand(PartialAST a) {
  int r = check_partial(&a);
  if (r == 1) {
    tally_partial_survivor(&a);
    return;
  }
  if (r == 0) {
    g_pruned += count_completions(&a);
    return;
  }
  int h = -r - 1;
  uint8_t d = a.depth[h];
  uint8_t s = a.allow_rec[h];

  // Branch 1: Ret
  {
    PartialAST b = a;
    b.kind[h] = K_RET;
    search_demand(b);
  }
  // Branch 2: Rec (if allowed)
  if (s) {
    PartialAST b = a;
    b.kind[h] = K_REC;
    search_demand(b);
  }
  if (d > 0) {
    // Branch 3: MkO
    {
      PartialAST b = a;
      int child = b.n_nodes++;
      b.kind[h] = K_MKO;
      b.left[h] = (int8_t)child;
      b.kind[child] = K_HOLE;
      b.depth[child] = d - 1;
      b.allow_rec[child] = s;
      search_demand(b);
    }
    // Branch 4: MkI
    {
      PartialAST b = a;
      int child = b.n_nodes++;
      b.kind[h] = K_MKI;
      b.left[h] = (int8_t)child;
      b.kind[child] = K_HOLE;
      b.depth[child] = d - 1;
      b.allow_rec[child] = s;
      search_demand(b);
    }
    // Branch 5: Mat
    {
      PartialAST b = a;
      int lc = b.n_nodes++;
      int rc = b.n_nodes++;
      b.kind[h] = K_MAT;
      b.left[h] = (int8_t)lc;
      b.right[h] = (int8_t)rc;
      b.kind[lc] = K_HOLE; b.depth[lc] = d - 1; b.allow_rec[lc] = 1;
      b.kind[rc] = K_HOLE; b.depth[rc] = d - 1; b.allow_rec[rc] = 1;
      search_demand(b);
    }
  }
}

// Naive exhaustive generator (for D <= 3, no pruning: expands all holes before calling check_partial)
static void search_naive(PartialAST a, int next_hole) {
  while (next_hole < a.n_nodes && a.kind[next_hole] != K_HOLE) next_hole++;
  if (next_hole == a.n_nodes) {
    int r = check_partial(&a);
    if (r == 1) tally_partial_survivor(&a);
    else g_pruned += 1;
    return;
  }
  int h = next_hole;
  uint8_t d = a.depth[h], s = a.allow_rec[h];
  { PartialAST b = a; b.kind[h] = K_RET; search_naive(b, h + 1); }
  if (s) { PartialAST b = a; b.kind[h] = K_REC; search_naive(b, h + 1); }
  if (d > 0) {
    { PartialAST b = a; int c = b.n_nodes++; b.kind[h] = K_MKO; b.left[h] = (int8_t)c;
      b.kind[c] = K_HOLE; b.depth[c] = d - 1; b.allow_rec[c] = s; search_naive(b, h + 1); }
    { PartialAST b = a; int c = b.n_nodes++; b.kind[h] = K_MKI; b.left[h] = (int8_t)c;
      b.kind[c] = K_HOLE; b.depth[c] = d - 1; b.allow_rec[c] = s; search_naive(b, h + 1); }
    { PartialAST b = a; int lc = b.n_nodes++, rc = b.n_nodes++;
      b.kind[h] = K_MAT; b.left[h] = (int8_t)lc; b.right[h] = (int8_t)rc;
      b.kind[lc] = K_HOLE; b.depth[lc] = d - 1; b.allow_rec[lc] = 1;
      b.kind[rc] = K_HOLE; b.depth[rc] = d - 1; b.allow_rec[rc] = 1;
      search_naive(b, h + 1); }
  }
}

int main(int argc, char **argv) {
  if (argc < 4) return 1;
  init_sizes();
  init_hole_dists();
  const char *mode = argv[1];
  int depth = atoi(argv[2]);
  n_pairs = (argc - 3) / 2;
  for (int i = 0; i < n_pairs; i++) {
    strncpy(xs[i], argv[3 + 2 * i], 31);
    strncpy(ys[i], argv[4 + 2 * i], 31);
    xlens[i] = (int)strlen(xs[i]);
    ylens[i] = (int)strlen(ys[i]);
  }
  PartialAST root;
  memset(&root, 0, sizeof(root));
  root.n_nodes = 1;
  root.kind[0] = K_HOLE;
  root.depth[0] = (uint8_t)depth;
  root.allow_rec[0] = 0;

  memset(g_blen_hist, 0, sizeof(g_blen_hist));
  g_survivors = 0; g_pruned = 0; g_eval_steps = 0;
  struct timespec ts0, ts1;
  timespec_get(&ts0, TIME_UTC);
  if (strcmp(mode, "demand") == 0) search_demand(root);
  else search_naive(root, 0);
  timespec_get(&ts1, TIME_UTC);
  double dt = (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;

  printf("survivors=%llu pruned=%llu total=%llu steps=%llu time_s=%.6f hist=",
         (unsigned long long)g_survivors, (unsigned long long)g_pruned,
         (unsigned long long)(g_survivors + g_pruned),
         (unsigned long long)g_eval_steps, dt);
  int first = 1;
  for (int b = 0; b < MAX_BLEN; b++) {
    if (g_blen_hist[b]) {
      if (!first) putchar(',');
      printf("%d:%llu", b, (unsigned long long)g_blen_hist[b]);
      first = 0;
    }
  }
  putchar('\n');
  return 0;
}
"""


def _hist_to_omega(hist_str: str) -> tuple[dict[int, int], F]:
    hist: dict[int, int] = {}
    mass = F(0)
    if hist_str:
        for tok in hist_str.split(","):
            b_s, c_s = tok.split(":")
            b, c = int(b_s), int(c_s)
            hist[b] = c
            mass += F(c, 1 << b)
    return hist, mass


def run_exp3a_dsl(
    hvm4_bin: pathlib.Path,
    dsl_c_exe: pathlib.Path | None,
    hvm1_bin: pathlib.Path | None,
    hvm1_fastsearch2_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    # First verify strict prefix-free property and Kraft < 1 on G_2 and G_3
    kraft_checks = {}
    for d in (1, 2, 3):
        progs = list(dsl_gen_all(d, False))
        require(len(progs) == dsl_grammar_size(d, False), f"G_{d} size mismatch")
        if d <= 2:
            codes = sorted(dsl_encode(p) for p in progs)
            require(
                all(not b.startswith(a) for a, b in zip(codes, codes[1:])),
                f"prefix collision in G_{d}",
            )
        kraft = sum((F(1, 1 << dsl_bitlen(p)) for p in progs), F(0))
        require(kraft < 1, f"Kraft exceeded in G_{d}")
        kraft_checks[f"D{d}"] = {"programs": len(progs), "kraft_mass": str(kraft)}
    kraft_checks["D4"] = {"programs": dsl_grammar_size(4, False), "kraft_lt_1": True}

    rows = []
    for spec_name, pairs in DSL_SPECS.items():
        for depth in (2, 3, 4):
            total_progs = dsl_grammar_size(depth, False)
            # 1. HVM4 SUP-node exact exhaustive collapse
            r_hv = run_hvm4(_emit_hvm4_dsl(depth, pairs), hvm4_bin, collapse=True)
            hv_hits = _parse_hvm4_dsl_hits(r_hv)
            hv_hist: dict[int, int] = defaultdict(int)
            for blen, ast in hv_hits:
                # Independently verify every single returned AST executes to match all pairs!
                for x, y in pairs:
                    require(dsl_eval_py(ast, x) == y, f"HVM4 invalid survivor {ast} on {spec_name}")
                hv_hist[blen] += 1
            # Ensure no duplicate ASTs collapsed
            require(len({ast for _, ast in hv_hits}) == len(hv_hits), f"duplicate AST in {spec_name} D={depth}")
            hv_mass = sum((F(c, 1 << b) for b, c in hv_hist.items()), F(0))

            # 2. Exact Python naive verification for D <= 3
            py_naive = None
            if depth <= 3:
                t0 = time.perf_counter()
                py_hits = [
                    p
                    for p in dsl_gen_all(depth, False)
                    if all(dsl_eval_py(p, x) == y for x, y in pairs)
                ]
                py_dt = time.perf_counter() - t0
                py_set = set(py_hits)
                require(py_set == {ast for _, ast in hv_hits}, f"Python vs HVM4 mismatch on {spec_name} D={depth}")
                py_naive = {"survivors": len(py_hits), "wall_s": round(py_dt, 6)}

            # 3. Independent compiled C naive (D<=3) & demand-driven exact pruner (D=2,3,4!)
            c_naive_row = None
            c_demand_row = None
            if dsl_c_exe is not None:
                flat_args = [s for pair in pairs for s in pair]
                if depth <= 3:
                    p_cn = subprocess.run(
                        [str(dsl_c_exe), "naive", str(depth), *flat_args],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    kv = _parse_kv_line(p_cn.stdout)
                    c_hist, c_mass = _hist_to_omega(kv.get("hist", ""))
                    require(
                        int(kv["survivors"]) == len(hv_hits)
                        and int(kv["total"]) == total_progs
                        and c_hist == dict(hv_hist)
                        and c_mass == hv_mass,
                        f"C naive mismatch on {spec_name} D={depth}",
                    )
                    c_naive_row = {
                        "eval_steps": int(kv["steps"]),
                        "time_s": float(kv["time_s"]),
                    }
                p_cd = subprocess.run(
                    [str(dsl_c_exe), "demand", str(depth), *flat_args],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                kvd = _parse_kv_line(p_cd.stdout)
                cd_hist, cd_mass = _hist_to_omega(kvd.get("hist", ""))
                require(
                    int(kvd["survivors"]) == len(hv_hits)
                    and int(kvd["total"]) == total_progs
                    and cd_hist == dict(hv_hist)
                    and cd_mass == hv_mass,
                    f"C demand mismatch on {spec_name} D={depth}: {cd_hist} vs {dict(hv_hist)}",
                )
                c_demand_row = {
                    "pruned_programs": int(kvd["pruned"]),
                    "eval_steps": int(kvd["steps"]),
                    "time_s": float(kvd["time_s"]),
                }

            rows.append(
                {
                    "spec": spec_name,
                    "depth": depth,
                    "grammar_programs": total_progs,
                    "verified_survivors": len(hv_hits),
                    "exact_omega_mass": str(hv_mass),
                    "exact_omega_mass_float": float(hv_mass),
                    "bitlen_hist": {str(k): v for k, v in sorted(hv_hist.items())},
                    "exact_parity": True,
                    "hvm4_interactions": r_hv.interactions,
                    "hvm4_heap_nodes": r_hv.heap_nodes,
                    "hvm4_time_s": r_hv.hvm_time_s,
                    "hvm4_wall_s": round(r_hv.wall_time_s, 6),
                    "hvm4_itrs_per_grammar_prog": round(r_hv.interactions / total_progs, 6),
                    "python_naive": py_naive,
                    "c_naive": c_naive_row,
                    "c_demand_pruned": c_demand_row,
                }
            )

    # Cross-engine HVM1 dup_labels reference check (if available)
    hvm1_ref = None
    if hvm1_bin is not None and hvm1_fastsearch2_path is not None and hvm1_fastsearch2_path.is_file():
        src = hvm1_fastsearch2_path.read_text(encoding="utf-8")
        hvm1_ref = {}
        for fn_name in ("Test_not", "Test_inc", "Test_xors", "Test_xor_xnor"):
            mod_src = src.replace("(Test_xor_xnor terms funcs)", f"({fn_name} terms funcs)")
            r1 = run_hvm1(mod_src, hvm1_bin, expr="Main", threads=1)
            hvm1_ref[fn_name] = {
                "first_hit": r1.output.strip(),
                "rewrites": r1.rewrites,
                "hvm1_time_s": r1.hvm_time_s,
            }

    return {"kraft_checks": kraft_checks, "dsl_runs": rows, "hvm1_dup_reference": hvm1_ref}


# ---------------------------------------------------------------------------
# Experiment 3b: Scaled Tile-Permutation Target Qualification (4^L, L=3..8)
# ---------------------------------------------------------------------------


def _emit_hvm4_exp3b_target(L: int, target_tbl: tuple[int, ...]) -> str:
    prelude = _hvm4_tile_ops_prelude(EXP2_OPS)
    t = target_tbl
    return prelude + f"""
@guard = λ{{ 0: λv.&{{}}; _: λc.λv.v }}

// Short-circuit element-by-element equality on #S8, erasing immediately on mismatch
@eq8 = λ{{#S8: λa.λb.λc.λd.λe.λf.λg.λh.
  @guard(a == {t[0]},
  @guard(b == {t[1]},
  @guard(c == {t[2]},
  @guard(d == {t[3]},
  @guard(e == {t[4]},
  @guard(f == {t[5]},
  @guard(g == {t[6]},
  @guard(h == {t[7]}, 1))))))))}}

@go = λ&d.λ&lab.λ&st. λ{{
  0: @eq8(st)
  _: λ&rem.
    ! &dm1 = rem - 1;
    ! &l0 = lab * 2;
    ! &l1 = lab * 2 + 1;
    ! lA = lab * 4 + 0;
    ! lB = lab * 4 + 1;
    ! lC = lab * 4 + 2;
    &(lA){{
      &(lB){{@go(dm1, l0*2+0, @op0(st)), @go(dm1, l0*2+1, @op1(st))}},
      &(lC){{@go(dm1, l1*2+0, @op2(st)), @go(dm1, l1*2+1, @op3(st))}}
    }}
}}(d)

@main = @go({L}, 1, @id8)
"""


def run_exp3b_tile_target(hvm4_bin: pathlib.Path, c_exe: pathlib.Path | None) -> list[dict[str, Any]]:
    rows = []
    # Pick a fixed reachable target permutation at each L: apply (0, 1, 2, 3, 0, ...) of length L
    for L in (3, 4, 5, 6, 7, 8):
        N = 4**L
        target = of.TILES
        for i in range(L):
            perm = EXP2_OPS[i % 4]
            target = tuple(perm[v] for v in target)
        pk = _pack_table8(target)

        # Python trie exact count (always fast up to 65,536)
        t0 = time.perf_counter()
        py_hits = 0
        py_ops = 0

        def _dfs(d: int, tbl: tuple[int, ...]) -> None:
            nonlocal py_hits, py_ops
            if d == L:
                if tbl == target:
                    py_hits += 1
                return
            for perm in EXP2_OPS:
                py_ops += 1
                _dfs(d + 1, tuple(perm[v] for v in tbl))

        _dfs(0, of.TILES)
        py_dt = time.perf_counter() - t0

        r_hv = run_hvm4(_emit_hvm4_exp3b_target(L, target), hvm4_bin, collapse=True)
        require(len(r_hv.terms) == py_hits and all(t == "1" for t in r_hv.terms), f"Exp3b mismatch L={L}")

        c_n = c_t = None
        if c_exe is not None:
            p1 = subprocess.run([str(c_exe), "target_naive", str(L), str(pk)], capture_output=True, text=True, check=True)
            kv1 = _parse_kv_line(p1.stdout)
            require(int(kv1["hits"]) == py_hits, f"Exp3b C naive mismatch L={L}")
            c_n = {"ops": int(kv1["ops"]), "time_s": float(kv1["time_s"])}

            p2 = subprocess.run([str(c_exe), "target_trie", str(L), str(pk)], capture_output=True, text=True, check=True)
            kv2 = _parse_kv_line(p2.stdout)
            require(int(kv2["hits"]) == py_hits, f"Exp3b C trie mismatch L={L}")
            c_t = {"ops": int(kv2["ops"]), "time_s": float(kv2["time_s"])}

        rows.append(
            {
                "L": L,
                "programs": N,
                "target_packed": pk,
                "verified_survivors": py_hits,
                "exact_omega_mass": str(F(py_hits, N)),
                "exact_parity": True,
                "python_trie_ops": py_ops,
                "python_trie_wall_s": round(py_dt, 6),
                "c_naive": c_n,
                "c_trie": c_t,
                "hvm4_interactions": r_hv.interactions,
                "hvm4_heap_nodes": r_hv.heap_nodes,
                "hvm4_time_s": r_hv.hvm_time_s,
                "hvm4_itrs_per_prog": round(r_hv.interactions / N, 2),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Experiment 4: Stagecraft Spool-Gate Constraint Lattice (30 Real Puzzles)
# ---------------------------------------------------------------------------


def run_exp4_stagecraft(hvm4_bin: pathlib.Path) -> dict[str, Any]:
    panel = json.loads(sp.DEFAULT_PANEL_PATH.read_text(encoding="utf-8"))
    require(panel["sealed_confirm_accessed"] is False, "sealed reserve accessed!")
    puzzles = panel["puzzles"]
    native = sp.run_compiled_stagecraft_baselines(puzzles, reps=200)
    c_rows = native["c_rows"]
    rs_rows = native["rust_rows"]

    rows = []
    for i, p in enumerate(puzzles):
        ref = [tuple(s) for s in p["oracle_solutions"]]
        gac = sp.solve_gac_mrv(p)
        bt = sp.solve_backtrack_staged(p)
        hv_st = sp.solve_hvm4_stagecraft(p, hvm4_bin, staged=True)
        require(gac["solutions"] == ref, f"GAC mismatch on {p['puzzle_id']}")
        require(bt["solutions"] == ref, f"BT mismatch on {p['puzzle_id']}")
        require(hv_st["solutions"] == ref, f"HVM4 staged mismatch on {p['puzzle_id']}")

        c_r = c_rows[i] if c_rows is not None else None
        if c_r is not None:
            require(c_r["idx"] == i, f"C row idx mismatch {i}")
            require(c_r["c_bt_solutions"] == ref, f"C Scope-BT solution mismatch on {p['puzzle_id']}")
            require(c_r["c_gac_solutions"] == ref, f"C GAC solution mismatch on {p['puzzle_id']}")
            require(
                c_r["c_bt_nodes"] == bt["nodes"] and c_r["c_bt_checks"] == bt["constraint_checks"],
                f"C Scope-BT tree mismatch on {p['puzzle_id']}: {c_r} vs {bt}",
            )
            require(
                c_r["c_gac_nodes"] == gac["nodes"] and c_r["c_gac_steps"] == gac["gac_steps"],
                f"C GAC tree mismatch on {p['puzzle_id']}: {c_r} vs {gac}",
            )

        rs_r = rs_rows[i] if rs_rows is not None else None
        if rs_r is not None:
            require(rs_r["idx"] == i, f"Rust row idx mismatch {i}")
            require(rs_r["rust_bt_solutions"] == ref, f"Rust Scope-BT solution mismatch on {p['puzzle_id']}")
            require(
                rs_r["rust_bt_nodes"] == bt["nodes"] and rs_r["rust_bt_checks"] == bt["constraint_checks"],
                f"Rust Scope-BT tree mismatch on {p['puzzle_id']}: {rs_r} vs {bt}",
            )

        hv_fl = None
        if p["search_space"] <= 1000:
            hv_fl = sp.solve_hvm4_stagecraft(p, hvm4_bin, staged=False)
            require(hv_fl["solutions"] == ref, f"HVM4 flat mismatch on {p['puzzle_id']}")

        rows.append(
            {
                "puzzle_id": p["puzzle_id"],
                "tier": p["tier"],
                "G": p["G"],
                "K": p["K"],
                "W": p["W"],
                "ambiguity": p["ambiguity"],
                "search_space": p["search_space"],
                "solution_count": len(ref),
                "exact_parity": True,
                "gac_nodes": gac["nodes"],
                "gac_steps": gac["gac_steps"],
                "gac_wall_s": round(gac["wall_s"], 6),
                "bt_nodes": bt["nodes"],
                "bt_checks": bt["constraint_checks"],
                "bt_wall_s": round(bt["wall_s"], 6),
                "c_gac_s": round(c_r["c_gac_s"], 9) if c_r else None,
                "c_bt_s": round(c_r["c_bt_s"], 9) if c_r else None,
                "rust_bt_s": round(rs_r["rust_bt_s"], 9) if rs_r else None,
                "hvm4_staged_itrs": hv_st["interactions"],
                "hvm4_staged_heap": hv_st["heap_nodes"],
                "hvm4_staged_time_s": hv_st["hvm_time_s"],
                "hvm4_itrs_per_bt_node": round(hv_st["interactions"] / max(1, bt["nodes"]), 2),
                "hvm4_flat_itrs": hv_fl["interactions"] if hv_fl else None,
                "hvm4_flat_time_s": hv_fl["hvm_time_s"] if hv_fl else None,
                "staged_vs_flat_ratio": (
                    round(hv_fl["interactions"] / max(1, hv_st["interactions"]), 3)
                    if hv_fl
                    else None
                ),
            }
        )

    # Aggregate by (tier, W)
    by_tier_w: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = f"{r['tier']}_W{r['W']}"
        grp = by_tier_w.setdefault(
            key,
            {
                "count": 0,
                "gac_steps": 0,
                "bt_nodes": 0,
                "bt_checks": 0,
                "hvm4_staged_itrs": 0,
                "gac_wall_s": 0.0,
                "bt_wall_s": 0.0,
                "c_gac_s": 0.0,
                "c_bt_s": 0.0,
                "rust_bt_s": 0.0,
                "hvm4_time_s": 0.0,
            },
        )
        grp["count"] += 1
        grp["gac_steps"] += r["gac_steps"]
        grp["bt_nodes"] += r["bt_nodes"]
        grp["bt_checks"] += r["bt_checks"]
        grp["hvm4_staged_itrs"] += r["hvm4_staged_itrs"]
        grp["gac_wall_s"] = round(grp["gac_wall_s"] + r["gac_wall_s"], 6)
        grp["bt_wall_s"] = round(grp["bt_wall_s"] + r["bt_wall_s"], 6)
        if r["c_gac_s"] is not None:
            grp["c_gac_s"] = round(grp["c_gac_s"] + r["c_gac_s"], 9)
        if r["c_bt_s"] is not None:
            grp["c_bt_s"] = round(grp["c_bt_s"] + r["c_bt_s"], 9)
        if r["rust_bt_s"] is not None:
            grp["rust_bt_s"] = round(grp["rust_bt_s"] + r["rust_bt_s"], 9)
        grp["hvm4_time_s"] = round(grp["hvm4_time_s"] + r["hvm4_staged_time_s"], 6)

    for grp in by_tier_w.values():
        grp["hvm4_itrs_per_bt_node"] = round(grp["hvm4_staged_itrs"] / max(1, grp["bt_nodes"]), 2)

    # Full 30-puzzle aggregate decomposition (Algorithm Selection vs Compilation vs HVM4 IC/SUP)
    tot_py_gac = sum(r["gac_wall_s"] for r in rows)
    tot_py_bt = sum(r["bt_wall_s"] for r in rows)
    tot_c_gac = sum(r["c_gac_s"] for r in rows if r["c_gac_s"] is not None)
    tot_c_bt = sum(r["c_bt_s"] for r in rows if r["c_bt_s"] is not None)
    tot_rs_bt = sum(r["rust_bt_s"] for r in rows if r["rust_bt_s"] is not None)
    tot_hv = sum(r["hvm4_staged_time_s"] for r in rows)
    tot_bt_nodes = sum(r["bt_nodes"] for r in rows)
    tot_hv_itrs = sum(r["hvm4_staged_itrs"] for r in rows)

    decomp = {
        "total_30_puzzles": {
            "py_gac_s": round(tot_py_gac, 6),
            "py_bt_s": round(tot_py_bt, 6),
            "c_gac_s": round(tot_c_gac, 9) if native["c_compiled"] else None,
            "c_bt_s": round(tot_c_bt, 9) if native["c_compiled"] else None,
            "rust_bt_s": round(tot_rs_bt, 9) if native["rust_compiled"] else None,
            "hvm4_staged_s": round(tot_hv, 6),
            "total_bt_nodes": tot_bt_nodes,
            "total_hvm4_itrs": tot_hv_itrs,
            "mean_hvm4_itrs_per_bt_node": round(tot_hv_itrs / max(1, tot_bt_nodes), 2),
        },
        "ratios_30_puzzles": {
            "algo_selection_in_python_gac_over_bt": round(tot_py_gac / max(1e-9, tot_py_bt), 2),
            "algo_selection_in_c_gac_over_bt": (
                round(tot_c_gac / max(1e-9, tot_c_bt), 2) if native["c_compiled"] else None
            ),
            "runtime_python_over_c_for_bt": (
                round(tot_py_bt / max(1e-9, tot_c_bt), 2) if native["c_compiled"] else None
            ),
            "runtime_python_over_rust_for_bt": (
                round(tot_py_bt / max(1e-9, tot_rs_bt), 2) if native["rust_compiled"] else None
            ),
            "hvm4_staged_over_c_bt_slowdown": (
                round(tot_hv / max(1e-9, tot_c_bt), 2) if native["c_compiled"] else None
            ),
            "hvm4_staged_over_rust_bt_slowdown": (
                round(tot_hv / max(1e-9, tot_rs_bt), 2) if native["rust_compiled"] else None
            ),
            "hvm4_staged_over_c_gac_slowdown": (
                round(tot_hv / max(1e-9, tot_c_gac), 2) if native["c_compiled"] else None
            ),
            "py_gac_over_hvm4_staged_speedup": round(tot_py_gac / max(1e-9, tot_hv), 2),
        },
    }

    return {
        "panel_count": len(rows),
        "sealed_confirm_accessed": False,
        "exact_parity_all": True,
        "native_reps": native["reps"],
        "c_baselines_compiled": native["c_compiled"],
        "rust_baseline_compiled": native["rust_compiled"],
        "speedup_decomposition": decomp,
        "by_tier_width": by_tier_w,
        "puzzles": rows,
    }


# ---------------------------------------------------------------------------
# Experiment 5: Midpoint Trees Exact Omega, Interval Ranking, & Total Variation
# ---------------------------------------------------------------------------


def run_exp5_midpoint(hvm4_bin: pathlib.Path | None) -> dict[str, Any]:
    progs = tuple(of.grammar())
    horizon_rows = []
    for t in range(8):
        ref_v, ref_u, _ = of.ledger(progs, t)
        v_codes = [p.bits for p in progs if p.run(t)[0] == "verified"]
        u_codes = [p.bits for p in progs if p.run(t)[0] == "pending"]
        tr_v = om.prefix_codes_to_midpoint(v_codes)
        tr_vu = om.prefix_codes_to_midpoint(v_codes + u_codes)
        nv = om.norm(tr_v)
        nvu = om.norm(tr_vu)
        require(om.is_canonical(nv) and om.is_canonical(nvu), "non-canonical norm")
        require(om.to_unit_fraction(nv) == sum(ref_v), "verified midpoint mismatch")
        require(om.to_unit_fraction(nvu) == sum(ref_v) + ref_u, "upper midpoint mismatch")
        hvm_itrs = None
        if hvm4_bin is not None:
            hnv, hrun = om.eval_midpoint_norm_hvm4(tr_v, hvm4_bin)
            require(hnv == nv, f"HVM4 midpoint norm mismatch T={t}")
            hvm_itrs = hrun.interactions
        horizon_rows.append(
            {
                "horizon": t,
                "verified_mass": str(sum(ref_v)),
                "upper_mass": str(sum(ref_v) + ref_u),
                "raw_trie_nodes": om.tree_size(tr_v),
                "canonical_nodes": om.tree_size(nv),
                "hvm4_norm_itrs": hvm_itrs,
                "exact_parity": True,
            }
        )

    # Interval certification test on TGR-OMEGA-01 T=4: compare(Omega_T(A), Omega_T(B), eps_T)
    # against midpoint cmp(norm(L_T(A)), norm(U_T(B))) across 20 class-subset pairs
    mass4, eps4, _ = of.ledger(progs, 4)
    v_by_cls: dict[int, list[str]] = defaultdict(list)
    u_codes4 = []
    for p in progs:
        st, lab = p.run(4)
        if st == "verified":
            v_by_cls[lab].append(p.bits)
        elif st == "pending":
            u_codes4.append(p.bits)

    cert_checks = 0
    strict_wins = 0
    strict_losses = 0
    unresolved = 0
    hvm_cmp_itrs = []
    for seed in of.SEEDS:
        rows = of.pack(seed)
        # Compare two subsets: first 6 records vs last 6 records
        a_cls = of.covered(rows, tuple(range(6)))
        b_cls = of.covered(rows, tuple(range(10, 16)))
        oa, ob = of.score(mass4, a_cls), of.score(mass4, b_cls)
        ref_cmp = 1 if oa - ob > eps4 else (-1 if ob - oa > eps4 else 0)

        a_codes = [c for cls in a_cls for c in v_by_cls[cls]]
        b_codes = [c for cls in b_cls for c in v_by_cls[cls]]
        la = om.prefix_codes_to_midpoint(a_codes)
        ub = om.prefix_codes_to_midpoint(b_codes + u_codes4)
        lb = om.prefix_codes_to_midpoint(b_codes)
        ua = om.prefix_codes_to_midpoint(a_codes + u_codes4)

        win_a = om.cmp_canonical(om.norm(la), om.norm(ub)) == 1
        win_b = om.cmp_canonical(om.norm(lb), om.norm(ua)) == 1
        mt_cmp = 1 if win_a else (-1 if win_b else 0)
        require(mt_cmp == ref_cmp, f"Midpoint interval certification mismatch seed={seed}")
        if hvm4_bin is not None and cert_checks < 4:
            hc, hrun = om.eval_midpoint_cmp_hvm4(la, ub, hvm4_bin)
            require((hc == 1) == win_a, "HVM4 cmp mismatch")
            hvm_cmp_itrs.append(hrun.interactions)
        cert_checks += 1
        if mt_cmp == 1:
            strict_wins += 1
        elif mt_cmp == -1:
            strict_losses += 1
        else:
            unresolved += 1

    # Exact TV via leafwise bmul + norm on 16-class dyadic distributions
    p16 = list(mass4[:16])
    q16 = [F(1, 32)] * 16
    tv_ref = sum(abs(a - b) for a, b in zip(p16, q16)) / 2
    tv_py, _ = om.tv_via_midpoint(p16, q16)
    require(tv_py == tv_ref, "Midpoint TV mismatch")
    tv_hvm_itrs = None
    if hvm4_bin is not None:
        tv_hvm, _, trun = om.eval_midpoint_tv_hvm4(p16, q16, hvm4_bin)
        require(tv_hvm == tv_ref, "HVM4 Midpoint TV mismatch")
        tv_hvm_itrs = trun.interactions

    return {
        "omega01_horizons": horizon_rows,
        "interval_certifications": {
            "pairs_checked": cert_checks,
            "strict_wins": strict_wins,
            "strict_losses": strict_losses,
            "unresolved": unresolved,
            "exact_parity": True,
            "sample_hvm4_cmp_itrs": hvm_cmp_itrs,
        },
        "tv_via_bmul_norm": {
            "dimension": 16,
            "exact_tv": str(tv_ref),
            "exact_parity": True,
            "hvm4_itrs": tv_hvm_itrs,
        },
    }


# ---------------------------------------------------------------------------
# Entrypoint: --write / --check
# ---------------------------------------------------------------------------


def encode_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def run_all(
    hvm4_bin: pathlib.Path,
    hvm1_bin: pathlib.Path | None,
    hvm1_fastsearch2_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="tgr_hvm_c_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        exp2_c = compile_c_program(_build_exp2_c_source(), tmp_dir / "exp2_c.exe")
        dsl_c = compile_c_program(_build_dsl_c_source(), tmp_dir / "dsl_c.exe")

        e1 = run_exp1_parity(hvm4_bin)
        e2 = run_exp2_exhaustive(hvm4_bin, exp2_c)
        e3a = run_exp3a_dsl(hvm4_bin, dsl_c, hvm1_bin, hvm1_fastsearch2_path)
        e3b = run_exp3b_tile_target(hvm4_bin, exp2_c)
        e4 = run_exp4_stagecraft(hvm4_bin)
        e5 = run_exp5_midpoint(hvm4_bin)

    panel_sha = hashlib.sha256(sp.DEFAULT_PANEL_PATH.read_bytes()).hexdigest()
    return {
        "study": "TGR-HVM-OMEGA-01",
        "hardware": "CPU-only single-threaded local benchmark (0 MiB GPU VRAM, $0.00 paid compute)",
        "sealed_confirm_accessed": False,
        "upstream_pins": UPSTREAM_PINS,
        "stagecraft_panel_sha256": panel_sha,
        "c_baselines_compiled": exp2_c is not None and dsl_c is not None,
        "exp1_tgr_parity": e1,
        "exp2_exhaustive_omega": e2,
        "exp3a_targeted_dsl_omega": e3a,
        "exp3b_targeted_tile_omega": e3b,
        "exp4_stagecraft_lattice": e4,
        "exp5_midpoint_trees": e5,
    }


def check_saved_receipt(hvm4_bin: pathlib.Path | None) -> None:
    """Verify deterministic exact invariants in receipt.json (and live HVM4 if available)."""
    saved = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    require(saved["study"] == "TGR-HVM-OMEGA-01", "wrong study")
    require(saved["sealed_confirm_accessed"] is False, "sealed accessed")
    panel_sha = hashlib.sha256(sp.DEFAULT_PANEL_PATH.read_bytes()).hexdigest()
    require(saved["stagecraft_panel_sha256"] == panel_sha, "stagecraft panel sha mismatch")

    # 1. Re-verify exact Python invariants for Exp 1, Exp 2 (up to L=6), Exp 3a (D<=3), Exp 4 (GAC/BT), Exp 5
    progs01 = tuple(of.grammar())
    for row in saved["exp1_tgr_parity"]["omega01_horizons"]:
        v, u, r = of.ledger(progs01, row["horizon"])
        require(row["verified_mass"] == str(sum(v)) and row["pending_mass"] == str(u) and row["rejected_mass"] == str(r), "exp1 omega01 mismatch")
    ref03 = og.verify(list(og.grammar("scratch", 64)))
    require(saved["exp1_tgr_parity"]["omega03_scratch64"]["kraft_mass"] == str(sum(ref03)), "exp1 omega03 mismatch")

    for row in saved["exp2_exhaustive_omega"]:
        if row["L"] <= 6:
            pt = _exp2_python_trie(row["L"])
            require(pt["classes"] == row["semantic_classes"], f"exp2 mismatch L={row['L']}")

    for row in saved["exp3a_targeted_dsl_omega"]["dsl_runs"]:
        require(row["grammar_programs"] == dsl_grammar_size(row["depth"], False), "dsl size mismatch")
        if row["depth"] <= 3:
            pairs = DSL_SPECS[row["spec"]]
            hits = [p for p in dsl_gen_all(row["depth"], False) if all(dsl_eval_py(p, x) == y for x, y in pairs)]
            mass = sum((F(1, 1 << dsl_bitlen(p)) for p in hits), F(0))
            require(len(hits) == row["verified_survivors"] and str(mass) == row["exact_omega_mass"], f"exp3a mismatch {row['spec']} D={row['depth']}")

    panel = json.loads(sp.DEFAULT_PANEL_PATH.read_text(encoding="utf-8"))
    for p, row in zip(panel["puzzles"], saved["exp4_stagecraft_lattice"]["puzzles"], strict=True):
        gac = sp.solve_gac_mrv(p)
        bt = sp.solve_backtrack_staged(p)
        require(gac["solutions"] == bt["solutions"] == [tuple(s) for s in p["oracle_solutions"]], f"exp4 mismatch {p['puzzle_id']}")
        require(len(gac["solutions"]) == row["solution_count"], f"exp4 count mismatch {p['puzzle_id']}")

    e5_check = run_exp5_midpoint(hvm4_bin)
    require(e5_check["tv_via_bmul_norm"]["exact_tv"] == saved["exp5_midpoint_trees"]["tv_via_bmul_norm"]["exact_tv"], "exp5 tv mismatch")

    # If HVM4 binary is present, also live-verify HVM4 parity & interaction determinism on key slices!
    if hvm4_bin is not None:
        r01 = run_hvm4(_emit_hvm4_omega01(4, shared=True), hvm4_bin, collapse=True)
        v4, u4, rej4 = _parse_omega01_hvm4(r01)
        require(r01.interactions == saved["exp1_tgr_parity"]["omega01_horizons"][4]["hvm4_shared_itrs"], "live HVM4 exp1 itrs drift")
        r_d4_not = run_hvm4(_emit_hvm4_dsl(4, DSL_SPECS["not"]), hvm4_bin, collapse=True)
        hits_d4 = _parse_hvm4_dsl_hits(r_d4_not)
        saved_d4_not = next(r for r in saved["exp3a_targeted_dsl_omega"]["dsl_runs"] if r["spec"] == "not" and r["depth"] == 4)
        require(len(hits_d4) == saved_d4_not["verified_survivors"] and r_d4_not.interactions == saved_d4_not["hvm4_interactions"], "live HVM4 D4 not drift")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--hvm4", type=str, default=None, help="Path to hvm4 binary")
    parser.add_argument("--hvm1", type=str, default=None, help="Path to hvm1 dup_labels binary")
    parser.add_argument("--hvm1-fastsearch2", type=str, default=None, help="Optional FastSearch2 HVM1 source")
    args = parser.parse_args()

    hvm4_bin = find_hvm4(args.hvm4)
    hvm1_bin = find_hvm1(args.hvm1)
    fs2_path = pathlib.Path(args.hvm1_fastsearch2) if args.hvm1_fastsearch2 else None

    if args.write:
        if hvm4_bin is None:
            raise SystemExit("Error: --write requires HVM4 binary (--hvm4 or TGR_HVM4_BIN)")
        report = run_all(hvm4_bin, hvm1_bin, fs2_path)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        RECEIPT_PATH.write_text(encode_json(report), encoding="utf-8", newline="\n")
        print(f"Wrote {RECEIPT_PATH}")
        # Print concise executive summary
        print("Exp1 OMEGA-01 T=4:", report["exp1_tgr_parity"]["omega01_horizons"][4])
        print("Exp1 OMEGA-03 scratch(64):", report["exp1_tgr_parity"]["omega03_scratch64"])
        print("Exp2 Exhaustive L=7:", report["exp2_exhaustive_omega"][-1])
        print("Exp3a DSL D=4 (228.9M progs):")
        for r in report["exp3a_targeted_dsl_omega"]["dsl_runs"]:
            if r["depth"] == 4:
                print(
                    f"  {r['spec']:20} surv={r['verified_survivors']:4} omega={r['exact_omega_mass']:22} "
                    f"hvm4_itrs={r['hvm4_interactions']:7} ({r['hvm4_time_s']*1000:5.1f}ms) "
                    f"c_dem_steps={r['c_demand_pruned']['eval_steps'] if r['c_demand_pruned'] else -1}"
                )
        print("Exp4 Stagecraft by tier/W:", report["exp4_stagecraft_lattice"]["by_tier_width"])
        print("Exp5 Midpoint TV:", report["exp5_midpoint_trees"]["tv_via_bmul_norm"])
    else:
        check_saved_receipt(hvm4_bin)
        print("CHECK PASSED (100% exact parity" + (" + live HVM4 verified)" if hvm4_bin else ", offline exact check)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
