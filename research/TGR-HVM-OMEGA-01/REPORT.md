# TGR-HVM-OMEGA-01 — HVM-Backed Finite $\Omega$ Enumeration, Stagecraft SUP Search, and Midpoint Trees

**Study ID:** `TGR-HVM-OMEGA-01`  
**Status:** Complete (CPU-only single-threaded local benchmark, `0 MiB` GPU VRAM, `\$0.00` paid compute, `0` sealed-reserve accesses)  
**Parent Branch:** `codex/tgr-omega-21` (`8997082`)  
**Pinned Upstream Engines:**
- `HigherOrderCO/HVM4 @ 6defdfc7dae2a3cca5dd6e74ed0612385b5646a8` (single-file C Interaction Calculus runtime with native `SUP`/`DUP`/`ERA` and CNF collapser `-C`)
- `HigherOrderCO/HVM1 (branch dup_labels) @ 31b1c78024f57fb90bff7625fb2e81b7c226ea08` (Rust runtime from Taelin's Fast Discrete Program Search #2 gist)
- `VictorTaelin/Interaction-Calculus @ e9f0185682ba8b41205691efd4f58491dc405a53`
- Pinned Stagecraft engine source digest: `d3262a89921c00f0fbe67f4e6730df8687293ba0fac47236f2aaa6c7c098f68b` (`train_only` split, `sealed_confirm_accessed: false`)

[Theory & Complexity Proofs](THEORY.md) · [Benchmark Runner](../../experiments/omega_hvm_bench.py) · [Midpoint Trees](../../experiments/omega_midpoint.py) · [Stagecraft Panel & Solvers](../../experiments/stagecraft_panel.py) · [Unit Tests](../../experiments/test_omega_hvm.py) · [Exact Receipt](receipt.json) · [Frozen Stagecraft Panel](stagecraft_panel.json) · [SHA256SUMS](SHA256SUMS.txt)

---

## 1. Executive Summary & Regime Verdict

We evaluated whether Interaction Calculus `SUP`-node computation sharing (`HVM4` + `HVM1 dup_labels`) and Midpoint Trees (`data T = O | I | N T T`) accelerate the exact symbolic qualification layer of finite $\Omega$ enumeration and Stagecraft constraint solving **without changing any mathematical guarantee** (exact verified semantic coverage, exact rational Kraft/$\Omega$ mass, exact solution sets).

**Every benchmark achieved `100%` bit-for-bit semantic and exact rational parity** across Python exact enumerators, compiled C11 `-O2` exact baselines, `HVM4`, and `HVM1`. Crucially, matching on both actual work and wall clock reveals a **sharp two-regime boundary**:

1. **Regime B — Targeted / Demand-Driven Finite $\Omega$ Qualification (MASSIVE WIN vs Naive Enumeration; Matches Custom C Partial Evaluation Asymptotically):**
   Over a complete prefix-free recursive Bitstring DSL $G_4$ containing **`228,947,131` distinct programs**, a declarative ~35-line `HVM4` interpreter + `SUP` grammar exhaustively enumerates **all verified survivors and their exact rational $\Omega$-mass** in **`225,619`–`411,910` interactions (`13–38 ms`)** — **`< 0.0018` interactions per grammar program** (`556×`–`1,015×` fewer interactions than candidate count, and `> 500×`–`30,000×` faster than naive C/Python enumeration). When grammar size jumps **`15,147×`** ($D=3 \to D=4$: `15,115` $\to$ `228,947,131`), HVM4 interactions grow only **`6.0×`–`6.9×`**. An independent hand-crafted C11 `-O2` demand-driven partial evaluator independently proves `survivors + pruned == 228,947,131` with **100% identical survivor histograms and rational $\Omega$-masses**, while running `16×`–`110×` faster in wall clock (`0.255–1.220 ms`, `~8–10×` fewer steps) at the cost of ~250 lines of bespoke symbolic hole-expansion code.
2. **Regime A — Exhaustive Full-$\Omega$ Ledger Enumeration Without Pruning (CANDID NEGATIVE vs Compiled Trie):**
   When **all** $N$ programs must survive and collapse into a full semantic class histogram (`4^L` tile permutations, $L=2..7$, $N=16..16{,}384$), prefix-shared `SUP` cuts HVM4 interactions **`3.80×`–`4.45×`** vs flat `SUP` (converging to `~118.2` itrs/program, $O(N)$ vs $O(N \cdot L)$). However, because CNF collapse must still materialize every leaf, `HVM4` (`198 ms` at $N=16{,}384$) is **`4.0×` slower than Python prefix-trie (`49.1 ms`)** and **`191×` slower than compiled C11 `-O2` prefix-trie (`1.038 ms`)**. Likewise, on unprunable random-bijection target search (`4^L`, $L=3..8$, $N=64..65{,}536$), HVM4 (`418 ms`) stays $O(N)$ and trails compiled C trie (`0.808 ms`).
3. **Stagecraft Spool-Gate Constraint Lattice (`30/30` Exact Parity):**
   On `24` core `G=6` puzzles (`W=1..4, K=3..4, unique/multi/unsat`) and `6` scaled `G=8, K=3` puzzles (`6,561` states), scope-ordered staged `HVM4` SUP-node solving matches `StagecraftOracle` (`GAC+MRV`) on **`30/30`** solution sets, runs **`36.8×` faster** than Python `GAC+MRV` on `G=6, W=4` (`12.0 ms` vs `442.0 ms`) and **`33.6×` faster** on `G=8, W=4` (`3.0 ms` vs `100.8 ms`), and reduces interactions **`1.56×`** vs flat `SUP`. Because Stagecraft quasigroup clauses are strictly 1-arc-consistent, skipping fruitless AC-3 support scans explains the large work reduction (`5,336` staged backtrack nodes vs `45,775` GAC steps at `G=6, W=4`).
4. **Midpoint Trees (`data T = O | I | N T T`) Exact Isomorphism With Finite $\Omega$:**
   Every finite prefix-free binary code tree **is** a Midpoint Tree whose unit-shifted value $(\mathrm{val}+1)/2$ equals $\sum_{p \in S} 2^{-|p|}$ identically. Verified bit-for-bit in both Python and `HVM4` across all `8` horizons of `TGR-OMEGA-01` (`T=4`: `131` trie nodes $\to$ `21`-node canonical thermometer for `545/1024` in `2,713` itrs), all `12/12` strict interval ranking certifications via `cmp(norm(L_T(A)), norm(U_T(B)))`, and exact 16-class Total Variation `15/64` via leafwise `bmul` + `norm` (`10,429` itrs).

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
| Python exact (`omega_grammar.verify`) | `100%` | `1,930` swaps | `10.11 ms` | Independent per-program swap execution |
| HVM4 flat `SUP` | `100%` | `309,050` itrs | `44.0 ms` | Unshared 6-swap macros |
| HVM4 prefix-shared `SUP` | `100%` | `184,050` itrs (**`1.68×` fewer**) | `16.0 ms` | Shares 1st scratch conjugation across 8 `z2` plans |

---

## 3. Experiment 2 — Exhaustive Full-$\Omega$ Class Ledger Scaling (Regime A, $4^L$ Tile Programs)

All six engines recover the exact same semantic class count, exact rational class-mass dictionary, and total Kraft sum `1`:

| $L$ | Programs $N$ | Classes | Py Naive (ops / ms) | Py Trie (ops / ms) | C11 Naive (ms) | C11 Trie (ms) | HVM4 Flat Itrs | HVM4 Shared Itrs (ms) | Flat / Shared |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | `16` | `16` | `32` / `0.09` | `20` / `0.05` | `0.122` | `0.077` | `6,859` | `1,805` (`0.0`) | `3.80×` |
| `3` | `64` | `64` | `192` / `0.23` | `84` / `0.16` | `0.162` | `0.169` | `31,475` | `7,477` (`1.0`) | `4.21×` |
| `4` | `256` | `256` | `1,024` / `1.41` | `340` / `0.68` | `0.292` | `0.414` | `131,859` | `30,165` (`3.0`) | `4.37×` |
| `5` | `1,024` | `1,018` | `5,120` / `7.07` | `1,364` / `2.52` | `0.464` | `0.253` | `535,327` | `120,917` (`10.0`) | `4.43×` |
| `6` | `4,096` | `3,931` | `24,576` / `33.26` | `5,460` / `11.73` | `0.674` | `0.526` | `2,151,131` | `483,925` (`41.0`) | `4.45×` |
| `7` | `16,384` | `13,591` | `114,688` / `184.43` | `21,844` / `49.08` | `2.500` | `1.038` | `—` | `1,935,957` (`198.0`) | `—` |

**Takeaway:** Sharing removes the $L$ factor inside HVM4 (`~118.2` itrs/program across $L=3..7$), but exhaustive leaf collapse prevents HVM4 from beating an explicit prefix-trie enumerator when zero branches can be pruned.

---

## 4. Experiment 3 — Targeted Finite-$\Omega$ Qualification (Regime B)

### 4.1 Complete Prefix-Free Bitstring DSL $G_D$ (`D=2: 115`; `D=3: 15,115`; `D=4: 228,947,131`)

Prefix-free AST code: `Ret -> 00` (2b), `Rec -> 01` (2b, guarded under `Mat`), `MkO t -> 10+t` (2+|t|b), `MkI t -> 110+t` (3+|t|b), `Mat l r -> 111+l+r` (3+|l|+|r|b). Verified strictly prefix-free with finite Kraft mass `< 1` (`D1: 117/256`, `D2: 1711867/2097152`, `D3: < 1`, `D4: < 1`).

| Spec | $D$ | Grammar $|G_D|$ | Exact Survivors | Exact $\Omega$-Mass $m_D$ | Py Naive (ms) | C11 Naive (steps / ms) | C11 Demand-Pruned (steps / ms) | HVM4 `SUP` (itrs / ms) | Itrs / Prog |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `not` | `3` | `15,115` | `1` | `1/4096` | `50.65` | `80,099` / `1.255` | `2,166` / `0.028` | `35,901` / `1.0` | `2.38` |
| **`not`** | **`4`** | **`228,947,131`** | **`8`** | **`33624109/137438953472`** | *~13 min\** | *~19 s\** | **`27,633` / `0.255`** | **`225,619` / `13.0`** | **`0.00099`** |
| `inc_complete` | `3` | `15,115` | `1` | `1/4096` | `63.89` | `81,948` / `1.131` | `2,707` / `0.037` | `42,736` / `3.0` | `2.83` |
| **`inc_complete`** | **`4`** | **`228,947,131`** | **`9`** | **`33632301/137438953472`** | *~16 min\** | *~17 s\** | **`33,202` / `0.335`** | **`249,369` / `38.0`** | **`0.00109`** |
| `xors` | `3` | `15,115` | `1` | `1/134217728` | `53.86` | `79,503` / `1.251` | `3,926` / `0.055` | `46,430` / `3.0` | `3.07` |
| **`xors`** | **`4`** | **`228,947,131`** | **`1`** | **`1/134217728`** | *~14 min\** | *~19 s\** | **`40,712` / `0.392`** | **`259,217` / `16.0`** | **`0.00113`** |
| `xor_xnor_complete` | `3` | `15,115` | `0` | `0` | `50.18` | `83,788` / `1.240` | `4,578` / `0.050` | `67,855` / `4.0` | `4.49` |
| **`xor_xnor_complete`** | **`4`** | **`228,947,131`** | **`1`** | **`1/137438953472`** | *~13 min\** | *~19 s\** | **`41,452` / `0.378`** | **`411,910` / `29.0`** | **`0.00180`** |
| `inc_underdetermined` | `4` | `228,947,131` | **`275`** | **`2152549109/8796093022208`** | *~18 min\** | *~17 s\** | `31,858` / `1.220` | `324,210` / `20.0` | `0.00142` |

*\*Naive $D=4$ runtimes are linear extrapolations from measured $D=3$ per-program rates ($\times 15{,}147$); every $D=4$ survivor count and rational $\Omega$-mass was independently proved exact (`survivors + pruned == 228,947,131`) by both `HVM4` and `C11 Demand-Pruned`.*

- **Dead-branch test-suite audit:** On Taelin's original 2-example `inc` test (`inc_underdetermined`), the `O O` input pattern never fires, allowing `266` dead-branch completions (`275` total survivors). Adding one 4-bit probe (`OOIO -> IOIO`, `inc_complete`) collapses survivors `275 -> 9`, retaining only genuine semantic equivalences.
- **Cross-engine `HVM1 dup_labels` first-hit reference (`FastSearch2`):** `Test_not`: `15,102` rewrites (`<10 ms`); `Test_inc`: `13,951` (`<10 ms`); `Test_xors`: `123,026` (`20 ms`); `Test_xor_xnor`: `1,771,646` (`250 ms`). `HVM4` finds and exhaustively certifies all survivors in $G_4$ in `13–29 ms` (`4.3×` fewer interactions and `8.6×` faster than `HVM1` first-hit on `xor_xnor`).

### 4.2 Unprunable Tile-Permutation Target Qualification ($4^L$, $L=3..8$)

| $L$ | Programs $N$ | Exact Survivors | Exact $\Omega$ | Py Trie (ms) | C11 Naive (ms) | C11 Trie (ms) | HVM4 `SUP` (itrs / ms) | Itrs / Prog |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4` | `256` | `1` | `1/256` | `0.47` | `0.012` | `0.003` | `13,612` / `1.0` | `53.17` |
| `6` | `4,096` | `1` | `1/4096` | `6.91` | `0.327` | `0.045` | `214,622` / `22.0` | `52.40` |
| `7` | `16,384` | `1` | `1/16384` | `32.67` | `1.832` | `0.153` | `857,877` / `107.0` | `52.36` |
| `8` | `65,536` | `1` | `1/65536` | `157.09` | `7.587` | `0.808` | `3,436,081` / `418.0` | `52.43` |

Confirms the exact theoretical boundary: when opaque bijections prevent partial pruning before depth $L$, `HVM4` remains $O(N)$ (`~52.4` itrs/program) and trails compiled C trie (`0.808 ms`).

---

## 5. Experiment 4 — Stagecraft Spool-Gate Constraint Lattice (`30/30` Exact Parity)

Evaluated on `30` non-sealed `train`-only puzzles (`stagecraft_panel.json`, `0` sealed accesses): `24` core `G=6` puzzles across `W ∈ {1,2,3,4} × K ∈ {3,4} × {unique, multi, unsat}` and `6` scaled `G=8, K=3` (`6,561`-state) puzzles across `W ∈ {2,3,4} × {unique, unsat}`. All solvers produced **`30/30` identical solution sets**:

| Tier & Width | Puzzles | `StagecraftOracle` GAC Steps / ms | Scope-BT Nodes | HVM4 Staged Itrs / ms | HVM4 Speedup vs Py GAC |
|---|---:|---:|---:|---:|---:|
| `core_G6_W1` | `6` | `515` / `2.13` | `146` | `6,610` / `<1.0` | `> 2×` |
| `core_G6_W2` | `6` | `3,680` / `33.29` | `525` | `23,917` / `1.0` | `33.3×` |
| `core_G6_W3` | `6` | `13,340` / `42.08` | `1,597` | `80,123` / `5.0` | `8.4×` |
| **`core_G6_W4`** | **`6`** | **`45,775` / `442.02`** | **`5,336`** | **`290,749` / `12.0`** | **`36.8×`** |
| `scale_G8_W2` | `2` | `1,397` / `3.37` | `138` | `8,012` / `<1.0` | `> 3×` |
| `scale_G8_W3` | `2` | `4,147` / `14.94` | `300` | `15,898` / `<1.0` | `> 14×` |
| **`scale_G8_W4`** | **`2`** | **`13,498` / `100.84`** | **`933`** | **`52,376` / `3.0`** | **`33.6×`** |

- **Staged vs Flat `SUP` (`12` `G=6, K=3` puzzles):** Staged scope-ordered `&{}` erasure cut interactions **`1.56×`** (`146,980 → 93,920`).
- **Candid algorithmic attribution:** At $W \ge 2$, Stagecraft's quasigroup clauses are strictly 1-arc-consistent, so `StagecraftOracle`'s AC-3 loop burns `45,775` steps on `core_G6_W4` without eliminating values until clauses close. Scope-ordered backtracking (`5,336` nodes) and staged `HVM4` `SUP` share this structural advantage; on CSPs with dense unary/binary cascades, global AC-3/GAC remains preferable.

---

## 6. Experiment 5 — Midpoint Trees (`data T = O | I | N T T`) for Finite $\Omega$ & Exact TV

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

To regenerate `receipt.json` live against `HigherOrderCO/HVM4@6defdfc7`:

```sh
python -B experiments/omega_hvm_bench.py --write --hvm4 PATH_TO_HVM4
python -B experiments/omega_hvm_bench.py --check --hvm4 PATH_TO_HVM4
```
