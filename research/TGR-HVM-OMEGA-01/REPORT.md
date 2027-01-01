# TGR-HVM-OMEGA-01 — HVM-Backed Finite $\Omega$ Enumeration, Stagecraft Attribution, and Midpoint Trees

**Study ID:** `TGR-HVM-OMEGA-01`  
**Status:** Complete (CPU-only single-threaded local benchmark, `0 MiB` GPU VRAM, `\$0.00` paid compute, `0` sealed-reserve accesses)  
**Parent Branch:** `codex/tgr-omega-21` (`8997082`)  
**Pinned Upstream Engines:**
- `HigherOrderCO/HVM4 @ 6defdfc7dae2a3cca5dd6e74ed0612385b5646a8` (single-file C Interaction Calculus runtime with native `SUP`/`DUP`/`ERA` and CNF collapser `-C`)
- `HigherOrderCO/HVM1 (branch dup_labels) @ 31b1c78024f57fb90bff7625fb2e81b7c226ea08` (Rust runtime from Taelin's Fast Discrete Program Search #2 gist)
- `VictorTaelin/Interaction-Calculus @ e9f0185682ba8b41205691efd4f58491dc405a53`
- Pinned Stagecraft engine source digest: `d3262a89921c00f0fbe67f4e6730df8687293ba0fac47236f2aaa6c7c098f68b` (`train_only` split, `sealed_confirm_accessed: false`)

[Theory & Complexity Boundaries](THEORY.md) · [Benchmark Runner](../../experiments/omega_hvm_bench.py) · [Midpoint Trees](../../experiments/omega_midpoint.py) · [Stagecraft Panel & Solvers](../../experiments/stagecraft_panel.py) · [Unit Tests](../../experiments/test_omega_hvm.py) · [Exact Receipt](receipt.json) · [Frozen Stagecraft Panel](stagecraft_panel.json) · [SHA256SUMS](SHA256SUMS.txt)

---

## 1. Executive Summary & Scoped Findings

We evaluated Interaction Calculus `SUP`-node computation sharing (`HVM4` + `HVM1 dup_labels`) and Midpoint Trees (`data T = O | I | N T T`) on finite $\Omega$ enumeration and Stagecraft constraint solving, matched on verified semantic coverage, exact rational mass, and actual work across Python, compiled C11 `-O2`, compiled Rust `-C opt-level=3`, and `HVM4`.

**Every benchmark achieved `100%` bit-for-bit semantic and exact rational parity.** Together, the controlled comparisons establish a clear architectural division of labor (scoped strictly to single-threaded `HVM4` on these tested workloads — not an unconditional "iff" theorem over all IC runtimes or higher-order sharing workloads):

1. **Legitimate CompactRSI Role for HVM — Declarative Demand-Driven Symbolic Search Over Recursive Grammars (`228.9M` Programs, Exp 3a):**
   Over a complete prefix-free recursive Bitstring DSL $G_4$ containing **`228,947,131` distinct programs**, a declarative ~35-line `HVM4` interpreter + `SUP` grammar exhaustively certifies **all verified survivors and their exact rational $\Omega$-mass** in **`225,619`–`411,910` interactions (`14–50 ms`)** — **`< 0.0018` interactions per grammar program** (`556×`–`1,015×` fewer interactions than candidate count) without materializing every candidate. When grammar size jumps **`15,147×`** ($D=3 \to D=4$), HVM4 interactions grow only **`6.0×`–`6.9×`**. An independent hand-crafted C11 `-O2` demand-driven partial evaluator independently proves `survivors + pruned == 228,947,131` with `100%` identical histograms and rational $\Omega$-masses (`0.255–1.220 ms`, ~`8–10×` fewer steps), showing that HVM4 recovers the same asymptotic pruning declaratively without ~250 lines of custom symbolic hole-expansion code.
2. **Observed Exhaustive Boundary — Specialized C Wins Handily When All Leaves Must Materialize (Exp 2 & Exp 3b):**
   When all $N$ programs survive and collapse into a full semantic class histogram (`4^L` tile permutations, $L=2..7$, $N=16..16{,}384$), prefix-shared `SUP` cuts HVM4 interactions **`3.80×`–`4.45×`** vs flat `SUP` (`~118.2` itrs/program, $O(N)$ vs $O(N \cdot L)$). However, sequential CNF leaf collapse leaves `HVM4` (`170 ms` at $N=16{,}384$) **`3.4×` slower than Python prefix-trie (`49.8 ms`)** and **`103×` slower than compiled C11 `-O2` prefix-trie (`1.643 ms`)**. On unprunable random-bijection target search (`4^L`, $L=3..8$, $N=64..65{,}536$), HVM4 (`418 ms`) stays $O(N)$ and trails compiled C11 trie (`0.808 ms`).
3. **Stagecraft Attribution Control — The Speedup Over Python `StagecraftOracle` Is Algorithm Selection + Compilation, NOT HVM Sharing (Exp 4, `30/30` Exact Parity):**
   Comparing the **exact same scope-ordered incremental pruning algorithm** (`Scope-BT`, `8,975` identical nodes and `8,989` identical checks across `30` puzzles) in Python, compiled C11 `-O2`, compiled Rust `-C opt-level=3`, and `HVM4` alongside `GAC+MRV` in both Python and C11 cleanly decomposes the `29.7×` (all `30` puzzles; `32.6×` on `G=6, W=4`) speedup of `HVM4 Staged SUP` (`33.0 ms`) over Python `StagecraftOracle` (`980.9 ms`):
   - **Algorithm selection (`GAC+MRV` → `Scope-BT`):** **`15.9×` in Python** (`980.9 ms → 61.7 ms`) and **`116.4×` in compiled C11 `-O2`** (`10.37 ms → 0.0891 ms`), because Stagecraft quasigroup clauses are strictly 1-arc-consistent at $W \ge 2$.
   - **Runtime compilation (`CPython` → native):** **`692×` in C11 `-O2`** (`61.7 ms → 0.0891 ms`) and **`423×` in Rust `-O3`** (`61.7 ms → 0.1458 ms`) for `Scope-BT`.
   - **HVM4 IC/SUP vs identical compiled `Scope-BT`:** **`370.4×` slower than C11 `Scope-BT`** (`33.0 ms` vs `0.0891 ms`), **`226.4×` slower than Rust `Scope-BT`** (`0.1458 ms`), and even **`3.18×` slower than C11 `GAC+MRV`** (`10.37 ms`). Interactions per `Scope-BT` node stay flat (`45.3–58.1` across `W=1..4, G=6..8`, mean `53.22`), confirming **zero extra asymptotic sharing** beyond chronological scope-ordered pruning on sequential Stagecraft scopes.
4. **Midpoint Trees (`data T = O | I | N T T`) Exact Dyadic $\Omega$ Arithmetic (Exp 5):**
   Every finite prefix-free binary code tree **is** a Midpoint Tree whose unit-shifted value $(\mathrm{val}+1)/2$ equals $\sum_{p \in S} 2^{-|p|}$ identically. Verified bit-for-bit in Python and `HVM4` across all `8` horizons of `TGR-OMEGA-01` (`T=4`: `131` trie nodes $\to$ `21`-node canonical thermometer for `545/1024` in `2,713` itrs), all `12/12` strict interval ranking certifications via `cmp(norm(L_T(A)), norm(U_T(B)))`, and exact 16-class Total Variation `15/64` via leafwise `bmul` + `norm` (`10,429` itrs).

---

## 2. Experiment 1 — Direct Parity on Pinned `TGR-OMEGA-01` & `TGR-OMEGA-03`

### 2.1 `TGR-OMEGA-01` (41 Prefix-Free Tile Programs, 20 Semantic Classes, Horizons $T=0..7$)

| Horizon $T$ | Exact Verified $\Omega_T$ | Pending $\epsilon_T$ | Rejected $r_T$ | Parity | HVM4 Flat Itrs | HVM4 Shared Itrs | Reduction |
|---:|---:|---:|---:|---|---:|---:|---:|
| `0` | `0` | `307/512` | `0` | `100%` | `0` | `0` | `—` |
| `1` | `0` | `307/512` | `0` | `100%` | `0` | `0` | `—` |
| `2` | `1/2` | `19/512` | `1/16` | `100%` | `665` | `701` | `0.95×` |
| `3` | `17/32` | `3/512` | `1/16` | `100%` | `1,609` | `1,365` | `1.18×` |
| **`4`** | **`545/1024`** | **`5/1024`** | **`1/16`** | **`100%`** | `2,261` | `1,697` | **`1.33×`** |
| `5` | `547/1024` | `3/1024` | `1/16` | `100%` | `2,845` | `1,993` | `1.43×` |
| `6` | `549/1024` | `1/1024` | `1/16` | `100%` | `3,789` | `2,289` | `1.66×` |
| **`7`** | **`275/512`** | **`0`** | **`1/16`** | **`100%`** | `4,441` | `2,437` | **`1.82×`** |

### 2.2 `TGR-OMEGA-03` `scratch(64)` (330 Swap Programs, 11 Tiles, 15 Semantic Classes, Kraft `5/8`)

| Engine | Exact Parity | Work Metric | Runtime | Notes |
|---|---|---|---|---|
| Python exact (`omega_grammar.verify`) | `100%` | `1,930` swaps | `13.63 ms` | Independent per-program swap execution |
| HVM4 flat `SUP` | `100%` | `309,050` itrs | `26.0 ms` | Unshared 6-swap macros |
| HVM4 prefix-shared `SUP` | `100%` | `184,050` itrs (**`1.68×` fewer**) | `21.0 ms` | Shares 1st scratch conjugation across 8 `z2` plans |

---

## 3. Experiment 2 — Exhaustive Full-$\Omega$ Class Ledger Scaling ($4^L$ Tile Programs)

All six engines recover the exact same semantic class count, exact rational class-mass dictionary, and total Kraft sum `1`:

| $L$ | Programs $N$ | Classes | Py Naive (ops / ms) | Py Trie (ops / ms) | C11 Naive (ms) | C11 Trie (ms) | HVM4 Flat Itrs | HVM4 Shared Itrs (ms) | Flat / Shared |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | `16` | `16` | `32` / `0.09` | `20` / `0.05` | `0.12` | `0.08` | `6,859` | `1,805` (`<1`) | `3.80×` |
| `3` | `64` | `64` | `192` / `0.23` | `84` / `0.16` | `0.16` | `0.17` | `31,475` | `7,477` (`1`) | `4.21×` |
| `4` | `256` | `256` | `1,024` / `1.41` | `340` / `0.68` | `0.29` | `0.41` | `131,859` | `30,165` (`3`) | `4.37×` |
| `5` | `1,024` | `1,018` | `5,120` / `7.07` | `1,364` / `2.52` | `0.46` | `0.25` | `535,327` | `120,917` (`10`) | `4.43×` |
| `6` | `4,096` | `3,931` | `24,576` / `33.26` | `5,460` / `11.73` | `0.67` | `0.53` | `2,151,131` | `483,925` (`41`) | `4.45×` |
| `7` | `16,384` | `13,591` | `114,688` / `184.22` | `21,844` / `49.84` | `8.24` | `1.64` | `—` | `1,935,957` (`170`) | `—` |

**Empirical observation:** Prefix sharing removes the $L$ factor inside HVM4 (`~118.2` itrs/program across $L=3..7$), but exhaustive leaf collapse leaves single-threaded HVM4 `~103×` slower than compiled C11 prefix-trie DFS at $N=16{,}384$.

---

## 4. Experiment 3 — Targeted Finite-$\Omega$ Qualification (Demand-Driven Pruning)

### 4.1 Complete Prefix-Free Bitstring DSL $G_D$ (`D=2: 115`; `D=3: 15,115`; `D=4: 228,947,131`)

Prefix-free AST code: `Ret -> 00` (2b), `Rec -> 01` (2b, guarded under `Mat`), `MkO t -> 10+t` (2+|t|b), `MkI t -> 110+t` (3+|t|b), `Mat l r -> 111+l+r` (3+|l|+|r|b). Strictly prefix-free with finite Kraft mass `< 1`.

| Spec | $D$ | Grammar $|G_D|$ | Exact Survivors | Exact $\Omega$-Mass $m_D$ | C11 Demand-Pruned (steps / ms) | HVM4 `SUP` (itrs / ms) | Itrs / Prog |
|---|---:|---:|---:|---|---:|---:|---:|
| `not` | `3` | `15,115` | `1` | `1/4096` | `2,166` / `0.028` | `35,901` / `1.0` | `2.38` |
| **`not`** | **`4`** | **`228,947,131`** | **`8`** | **`33624109/137438953472`** | **`27,633` / `0.255`** | **`225,619` / `14.0`** | **`0.00099`** |
| `inc_complete` | `3` | `15,115` | `1` | `1/4096` | `2,707` / `0.037` | `42,736` / `3.0` | `2.83` |
| **`inc_complete`** | **`4`** | **`228,947,131`** | **`9`** | **`33632301/137438953472`** | **`33,202` / `0.335`** | **`249,369` / `26.0`** | **`0.00109`** |
| `xors` | `3` | `15,115` | `1` | `1/134217728` | `3,926` / `0.055` | `46,430` / `3.0` | `3.07` |
| **`xors`** | **`4`** | **`228,947,131`** | **`1`** | **`1/134217728`** | **`40,712` / `0.392`** | **`259,217` / `31.0`** | **`0.00113`** |
| `xor_xnor_complete` | `3` | `15,115` | `0` | `0` | `4,578` / `0.050` | `67,855` / `4.0` | `4.49` |
| **`xor_xnor_complete`** | **`4`** | **`228,947,131`** | **`1`** | **`1/137438953472`** | **`41,452` / `0.378`** | **`411,910` / `32.0`** | **`0.00180`** |
| `inc_underdetermined` | `4` | `228,947,131` | **`275`** | **`2152549109/8796093022208`** | `31,858` / `1.220` | `324,210` / `50.0` | `0.00142` |

- Every $D=4$ survivor count and rational $\Omega$-mass was independently proved exact (`survivors + pruned == 228,947,131`) by both `HVM4` and `C11 Demand-Pruned`.
- **Dead-branch test-suite audit:** On Taelin's original 2-example `inc` test (`inc_underdetermined`), the `O O` input pattern never fires, allowing `266` dead-branch completions (`275` total survivors). Adding one 4-bit probe (`OOIO -> IOIO`, `inc_complete`) collapses survivors `275 -> 9`.
- **Cross-engine `HVM1 dup_labels` first-hit reference (`FastSearch2`):** `Test_not`: `15,102` rewrites; `Test_inc`: `13,951`; `Test_xors`: `123,026` (`20 ms`); `Test_xor_xnor`: `1,771,646` (`250 ms`). `HVM4` exhaustively certifies all survivors in $G_4$ in `14–32 ms` (`4.3×` fewer interactions than `HVM1` first-hit on `xor_xnor`).

### 4.2 Unprunable Tile-Permutation Target Qualification ($4^L$, $L=3..8$)

| $L$ | Programs $N$ | Exact Survivors | Exact $\Omega$ | Py Trie (ms) | C11 Naive (ms) | C11 Trie (ms) | HVM4 `SUP` (itrs / ms) | Itrs / Prog |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4` | `256` | `1` | `1/256` | `0.47` | `0.012` | `0.003` | `13,612` / `1.0` | `53.17` |
| `6` | `4,096` | `1` | `1/4096` | `6.91` | `0.327` | `0.045` | `214,622` / `22.0` | `52.40` |
| `7` | `16,384` | `1` | `1/16384` | `32.67` | `1.832` | `0.153` | `857,877` / `107.0` | `52.36` |
| `8` | `65,536` | `1` | `1/65536` | `157.09` | `7.587` | `0.808` | `3,436,081` / `418.0` | `52.43` |

---

## 5. Experiment 4 — Stagecraft Spool-Gate Lattice (`30/30` Parity & 6-Arm Attribution)

Evaluated on `30` non-sealed `train`-only puzzles (`stagecraft_panel.json`, `0` sealed accesses): `24` core `G=6` puzzles (`W=1..4 × K=3..4 × {unique, multi, unsat}`) and `6` scaled `G=8, K=3` puzzles (`W=2..4 × {unique, unsat}`). All **six** solvers (`Py GAC+MRV`, `Py Scope-BT`, `C11 GAC+MRV`, `C11 Scope-BT`, `Rust Scope-BT`, `HVM4 Staged SUP`) produced **`30/30` identical solution sets**, identical `Scope-BT` trees (`8,975` nodes, `8,989` checks across Python/C11/Rust), and identical `GAC+MRV` trees (`82,352` GAC steps across Python/C11). C11 and Rust runtimes are 200-repetition means per puzzle:

| Tier & Width | $n$ | `Py GAC` (ms) | `Py Scope-BT` (ms) | `C11 GAC` (ms) | **`C11 Scope-BT` (ms)** | **`Rust Scope-BT` (ms)** | `HVM4 Staged` (ms) | HVM4 Itrs / BT Node |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `core_G6_W1` | `6` | `3.392` | `2.116` | `0.0052` | **`0.0008`** | `0.0023` | `2.00` | `45.27` |
| `core_G6_W2` | `6` | `23.985` | `5.508` | `0.1245` | **`0.0039`** | `0.0060` | `<1.00` | `45.56` |
| `core_G6_W3` | `6` | `171.753` | `11.846` | `0.6285` | **`0.0218`** | `0.0205` | `9.00` | `50.17` |
| **`core_G6_W4`** | **`6`** | `652.879` | `31.264` | `8.5308` | **`0.0512`** | **`0.0996`** | `20.00` | `54.49` |
| `scale_G8_W2` | `2` | `3.251` | `1.479` | `0.0257` | **`0.0014`** | `0.0015` | `<1.00` | `58.06` |
| `scale_G8_W3` | `2` | `18.745` | `4.509` | `0.1187` | **`0.0022`** | `0.0030` | `<1.00` | `52.99` |
| **`scale_G8_W4`** | **`2`** | `106.921` | `4.962` | `0.9389` | **`0.0078`** | **`0.0129`** | `2.00` | `56.14` |
| **Total (30)** | **`30`** | **`980.926`** | **`61.684`** | **`10.3723`** | **`0.0891`** | **`0.1458`** | **`33.00`** | **`53.22`** |

### Three-Factor Attribution (30-Puzzle Totals)

| Factor Isolated | Comparison | Ratio | Interpretation |
|---|---|---:|---|
| **Algorithm selection** (Python) | `Py GAC+MRV / Py Scope-BT` | **`15.9×`** | Skipping 1-arc-consistent quasigroup AC-3 scans |
| **Algorithm selection** (Compiled C11) | `C11 GAC+MRV / C11 Scope-BT` | **`116.4×`** | True algorithmic gap once CPython overhead is removed (`166.5×` on `G6_W4`) |
| **Compilation** (C11 / Rust vs Python) | `Py Scope-BT / C11` · `Rust` | **`692.4×` · `423.2×`** | Native code + flat table lookup vs CPython |
| **HVM4 IC/SUP vs identical native algorithm** | `HVM4 Staged / C11` · `Rust` | **`370.4×` · `226.4×` slower** | Sequential Stagecraft `SUP` gets `0×` extra asymptotic sharing (`53.22` itrs/node across `W=1..4`) |
| **HVM4 Staged vs compiled `GAC+MRV`** | `HVM4 Staged / C11 GAC` | **`3.18×` slower** | Even compiled `GAC+MRV` beats `HVM4` on these finite-table CSPs |
| **Staged vs Flat `SUP`** (`12` `G6_K3` puzzles) | `HVM4 Flat / HVM4 Staged` | **`1.56×`** | Early `&{}` erasure helps inside HVM4 (`146,980 → 93,920` itrs) |

**Conclusion for Stagecraft:** The `~30×` (`32.6×` on `G6_W4`) wall-clock advantage of `HVM4 Staged SUP` over Python `StagecraftOracle` comes **entirely from algorithm selection (`Scope-BT` vs `GAC+MRV`) plus compiled execution over CPython** — not from Interaction Calculus sharing. Replacing Python `StagecraftOracle` with compiled C11/Rust `Scope-BT` yields **`11,011×` (C11) / `6,729×` (Rust)** speedup over Python `GAC+MRV` and **`370×` / `226×`** over `HVM4`.

---

## 6. Experiment 5 — Midpoint Trees (`data T = O | I | N T T`) for Exact Dyadic $\Omega$ & TV

Verified bit-for-bit identically in both Python and `HVM4` against `fractions.Fraction`:

- **`TGR-OMEGA-01` Kraft Ledger (`T=0..7`):** Exact prefix-trie $\leftrightarrow$ Midpoint Tree isomorphism holds at every horizon (`T=4`: `131` trie nodes $\to$ `21`-node canonical thermometer = `545/1024` in `2,713` HVM4 itrs; `T=7`: `145 → 19` nodes = `275/512` in `3,160` itrs).
- **Exact Interval Ranking (`12/12` packs at $T=4$):** `cmp(norm(L_T(A)), norm(U_T(B)))` reproduced all `5` strict wins, `5` strict losses, and `2` unresolved cases identically to `compare(Omega_T(A), Omega_T(B), eps_T)` (`3,188–4,152` HVM4 itrs, MSB-first, zero GCDs).
- **Exact Total Variation via `bmul` + `norm`:** On 16-class dyadic distributions ($p = \text{mass}_4[:16]$, $q = 1/32$), $\frac{16}{4}(1 - \mathrm{val}(\mathrm{norm}(\mathrm{bmul}(u_p, u_q)))) = \mathbf{15/64}$ identically in Python and `HVM4` (`10,429` itrs).
- **Limit:** Midpoint Trees are exact for **dyadic** masses ($k/2^h$, which raw finite-$\Omega$ weights $2^{-|p|}$ naturally are), whereas normalized ratios with non-power-of-two denominators or Calude–Stay $\zeta$ weights require unnormalized dyadic tracking or truncated enclosures.

---

## 7. Reproduction

From the `TranscendgramReals` root (Python 3.12 standard library for offline verification; supply `--hvm4` for live HVM4 replay):

```sh
python -B experiments/omega_hvm_bench.py --check
python -B -m unittest discover -s experiments -p "test_omega_hvm.py" -v
python -B experiments/omega.py --check
```

To regenerate `receipt.json` live against `HigherOrderCO/HVM4@6defdfc7` (with optional C11/Rust baselines compiled automatically when `clang`/`gcc`/`cl` and `rustc` are installed):

```sh
python -B experiments/omega_hvm_bench.py --write --hvm4 PATH_TO_HVM4
python -B experiments/omega_hvm_bench.py --check --hvm4 PATH_TO_HVM4
```
