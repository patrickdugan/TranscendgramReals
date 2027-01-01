# TGR-HVM-OMEGA-01 — Mathematical Guarantees and Complexity Boundaries

This note states the exact mathematical invariants preserved when backing finite $\Omega$ enumeration and Stagecraft constraint solving with Interaction Calculus superpositions (`SUP` / `DUP` / `ERA`) and Midpoint Trees (`data T = O | I | N T T`).

---

## 1. Exact Preservation of Finite $\Omega$ Guarantees Under SUP-Node Enumeration

Fix a finite prefix-free binary codebook $P$, a deterministic bounded interpreter, a final verifier returning $(\text{verified}, c(p)) \mid \text{pending} \mid \text{rejected}$, and prefix weights $w_p = 2^{-|p|}$. From `TGR-OMEGA-01`, for any fixed witnessed-class set $C(S)$:

$$
\Omega_T(S) = \sum_{p \in V_T} w_p\,\mathbf{1}\{c(p) \in C(S)\},
\qquad
\epsilon_T = \sum_{p \in U_T} w_p,
\qquad
\Omega_T(S) \le \Omega_\infty(S) \le \Omega_T(S) + \epsilon_T \le 1.
$$

**Theorem 1 (Label-Disjoint SUP Completeness and Soundness).**
Suppose a finite AST grammar $G_D$ is encoded as an Interaction Calculus superposition using a binary-heap label assignment $\ell \mapsto (2\ell, 2\ell + 1)$ across multi-field constructors and four pairwise-disjoint local choice labels $4\ell + \{0, 1, 2, 3\}$ at each structural position $\ell \ge 1$. Then:

1. **No cross-universe contamination:** Every structural choice position in an AST receives a globally unique label. When a superposed program $t$ is duplicated across recursive invocations (`Fix`) and test evaluations $(e_0, \dots, e_{m-1})$ plus its witness payload `#Hit{bitlen(t), t}`, all copies of the same structural choice share the identical label $\ell$, so same-label `DUP-SUP` annihilation pairs branch $0$ with branch $0$ and branch $1$ with branch $1$ across every call site.
2. **Exact erasure soundness:** Guarding each predicate via `@guard(0, v) = &{}` (`ERA`) propagates erasure upward strictly within the failing universe without modifying any passing universe.
3. **Exact $\Omega$-mass recovery:** Exhaustive Collapsed Normal Form (`CNF`) readback (`hvm4 -C`) produces a bijection onto $\{p \in G_D : \text{verify}(p) = \text{pass}\}$ with zero duplicates and zero missed spellings; summing $2^{-|p|}$ over collapsed survivors yields the exact rational $\Omega$ mass $m_D(c)$ identically to explicit enumeration.

---

## 2. Empirical Two-Regime Performance Boundary (Scoped — Not an Unconditional `iff`)

Let $N = |G|$ be the number of programs in the finite prefix-free grammar and $L$ the program execution length. The performance separation measured in this study is an **empirical boundary for single-threaded `HVM4` on the tested finite grammars** — not an unconditional "if and only if" theorem across all Interaction Calculus runtimes, parallel/GPU backends, or higher-order sharing workloads.

- **Observed Exhaustive Regime (Full-$\Omega$ Class Ledger Without Pruning — Exp 2, Exp 3b):**
  When every program $p \in G$ survives and must contribute $2^{-|p|}$ to its semantic class bucket $m_T(c(p))$:
  - Naive per-program evaluation takes $\Theta(N \cdot L)$ state transitions.
  - Prefix-shared `SUP` evaluation computes each shared prefix once, reducing evaluation work to $\Theta(N)$ (matching explicit prefix-trie DFS asymptotically), **but** sequential CNF collapse still must materialize all $N$ surviving leaves. On our single-threaded `HVM4` runtime, per-node graph allocation and collapser overhead leave `HVM4` over two orders of magnitude slower than an explicit compiled C11 `-O2` prefix-trie enumerator (`103×` slower wall clock in Exp 2 at $N = 16{,}384$: `170 ms` vs `1.64 ms`).
  - Similarly, on the unprunable random-bijection target search (Exp 3b), opaque state transitions prevent pruning prior to depth $L$, so work remains $\Theta(N)$.
  - *Scope caveat:* This empirical penalty reflects mandatory full-leaf collapse plus sequential IC constant factors on first-order grammars; it does not rule out faster parallel/compiled IC runtimes or higher-order/lambda-calculus exhaustive workloads where optimal beta-sharing beats naive traversal.

- **Observed Demand-Driven Pruning Regime (Targeted Finite-$\Omega$ Qualification — Exp 3a):**
  When the verifier inspects candidate outputs incrementally (e.g., head-bit equality `@bin_eq` on recursive `Bin -> Bin` ASTs in Exp 3a), emitting head constructors eagerly causes a mismatch at depth $k$ to produce `&{}` (`ERA`), annihilating the entire unexpanded superposition of all $|G_{D-k}|^r$ completions in $O(1)$.
  - Naive enumeration scales as $\Theta(|G_D|)$ (e.g., $|G_4| = 228{,}947{,}131$).
  - Demand-driven `SUP` enumeration scales with the size of the *demanded partial-AST frontier* $W_{\text{demand}} \ll |G_D|$ (`225,619`–`411,910` interactions at $D=4$, i.e. $< 0.002$ interactions per grammar program), matching the asymptotic pruning of a bespoke hand-coded C partial evaluator while requiring only a ~35-line declarative AST interpreter.

**Corollary (Dead-Branch $\Omega$-Mass Inflation Under Partial Test Suites).**
If a finite test suite $(x_i, y_i)$ never executes some reachable branch of an AST (e.g., the `O O` sub-branch of `Mat(Mat(DEAD, ...), ...)` in `inc_underdetermined`), every completion of `DEAD` passes verification and inflates both survivor count (`275` vs `9`) and exact empirical $\Omega$-mass (`2152549109/8796093022208` vs `33632301/137438953472`). Exhaustive survivor collapse immediately exposes such test-suite under-determination, whereas first-hit program search hides it.

---

## 3. Stagecraft Quasigroup Arc-Consistency Boundary & Speedup Attribution

Each Stagecraft $a$-ary quasigroup constraint satisfies $\sum_{j=1}^a \pi_j(x_{g_j}) \equiv r \pmod K$ where every $\pi_j$ is a bijection on $\{0,\dots,K-1\}$. For any unassigned variable $g_j$ and any candidate value $v \in \{0,\dots,K-1\}$, as long as at least one other variable in scope has full domain $\{0,\dots,K-1\}$, there exists a supporting tuple.

Therefore, at high primal treewidth $W \ge 2$, individual clauses are **strictly 1-arc-consistent**: running full AC-3 / Generalized Arc Consistency (GAC) after every single variable assignment checks all incident clause supports yet eliminates zero values until $a-1$ variables in a clause are fixed. Ordering variable introduction to close constraint scopes as early as possible and rejecting violations immediately (whether via compiled C/Rust backtracking or HVM4 `&{}` erasure) avoids fruitless GAC propagation loops while preserving 100% exact solution-set completeness (including certified `UNSAT` and exact `multi` counts).

Crucially, sequential scope-ordered `SUP` nesting (`! &g0 = ...; ! &g1 = ...;`) explores the **same pruned search tree** as chronological scope-ordered backtracking rather than introducing extra cross-branch sharing across independent subproblems. Comparing the identical algorithm in Python, compiled C11 `-O2`, compiled Rust `-C opt-level=3`, and `HVM4` cleanly separates **algorithm selection** (`GAC+MRV` vs `Scope-BT`), **runtime compilation** (`CPython` vs native code), and **HVM4 IC/SUP overhead** (see `REPORT.md §5`). Conversely, on non-quasigroup CSPs with tight unary/binary constraints that cascade globally, `GAC+MRV` can prune earlier than fixed-order scope pruning.

---

## 4. Prefix-Free $\Omega$ $\leftrightarrow$ Midpoint Tree Isomorphism & Exact Total Variation

Let `data T = O | I | N T T` denote Taelin's Midpoint Tree with $[-1, 1]$ denotation $\mathrm{val}(\texttt{O}) = -1$, $\mathrm{val}(\texttt{I}) = +1$, $\mathrm{val}(\texttt{N}\,a\,b) = \frac{1}{2}(\mathrm{val}(a) + \mathrm{val}(b))$, and unit-interval shift $u(t) = \frac{1}{2}(\mathrm{val}(t) + 1) \in [0, 1]$ (so $u(\texttt{O}) = 0$, $u(\texttt{I}) = 1$, $u(\texttt{N}\,a\,b) = \frac{1}{2}(u(a) + u(b))$).

**Theorem 2 (Prefix-Free Code Tree = Midpoint Tree).**
For any finite prefix-free binary codebook $P$ and subset $S \subseteq P$, construct the binary trie $T(P, S)$ placing leaf `I` at every codeword $p \in S$ (depth $|p|$) and `O` at every other leaf or unoccupied branch. Then:

$$
u\bigl(T(P, S)\bigr) = \sum_{p \in S} 2^{-|p|}.
$$

*Proof.* By structural induction on trie height. A leaf `I` at depth $0$ has $u(\texttt{I}) = 1 = 2^0$; `O` has $u(\texttt{O}) = 0$. At an internal node `N a b`, every leaf in `a` or `b` increases its depth by $1$, multiplying its Kraft weight by $\tfrac{1}{2}$, which matches $u(\texttt{N}\,a\,b) = \tfrac{1}{2}u(a) + \tfrac{1}{2}u(b)$. $\square$

**Theorem 3 (Exact Interval Certification Without Rationals).**
Define $L_T(S) = T(P, V_T \cap S)$ and $U_T(S) = T(P, (V_T \cap S) \cup U_T)$. Since $V_T \cap U_T = \emptyset$, $u(L_T(S)) = \Omega_T(S)$ and $u(U_T(S)) = \Omega_T(S) + \epsilon_T$. Because `norm` preserves $\mathrm{val}$ while producing the unique canonical thermometer and `cmp` compares canonical thermometers strictly MSB-first:

$$
\Omega_T(A) - \Omega_T(B) > \epsilon_T
\;\iff\;
\mathrm{cmp}\!\bigl(\mathrm{norm}(L_T(A)),\,\mathrm{norm}(U_T(B))\bigr) = \texttt{GT}.
$$

**Theorem 4 (Exact Total Variation via Leafwise `bmul`).**
For any two dyadic vectors $p, q \in [0, 1]^d$ with $d = 2^n$, pack canonical coordinates $u_{p,i} = \mathrm{canonical}(2 p_i - 1)$ and $u_{q,i} = \mathrm{canonical}(2 q_i - 1)$ into depth-$n$ Midpoint Trees $U_p, U_q$. Since canonical thermometers for $x, y \in [-1, 1]$ differ on a fraction $\frac{1}{2}|x - y|$ of aligned leaves, $\mathrm{val}(\mathrm{bmul}(u_{p,i}, u_{q,i})) = 1 - |u_{p,i} - u_{q,i}| = 1 - 2|p_i - q_i|$. Averaging over the $d$ coordinates via `norm` yields:

$$
\mathrm{val}\!\bigl(\mathrm{norm}(\mathrm{bmul}(U_p, U_q))\bigr)
= 1 - \frac{2}{d}\sum_{i=1}^d |p_i - q_i|
= 1 - \frac{4}{d}\operatorname{TV}(p, q)
\;\implies\;
\operatorname{TV}(p, q) = \frac{d}{4}\!\Bigl(1 - \mathrm{val}\!\bigl(\mathrm{norm}(\mathrm{bmul}(U_p, U_q))\bigr)\Bigr).
$$

**Scope limit:** Finite Midpoint Trees represent exact **dyadic** rationals $k/2^h$. Unnormalized finite-$\Omega$ masses $\sum 2^{-|p|}$ are inherently dyadic; normalized ratios $m(c)/\sum_j m(j)$ with non-power-of-two denominators or Calude–Stay $\zeta$ weights are non-dyadic and require either staying in unnormalized dyadic mass coordinates or using finite-precision dyadic enclosures.
