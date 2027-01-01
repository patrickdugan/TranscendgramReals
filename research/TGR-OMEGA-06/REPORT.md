# Astra TGR-OMEGA-06 · A multiplicity-invariant Ω prior

**Give each verified behavior one prefix and let all its implementations share that prefix.** The resulting raw mass is invariant to arbitrary additions, removals and length changes of equivalent programs while the behavior remains represented. This includes deletion of its unique shortest program.

On the unequal-length deletion from [OMEGA-05](../TGR-OMEGA-05/REPORT.md), the 8:1 semantic prior retains its **26 percentage point** advantage on the original workload. If deployment follows the changed raw program frequencies, the same selected curriculum can lose by **11/70**. A stable prior cannot by itself stabilize an external workload.

[Construction and proofs](THEORY.md) · [Exact receipt](receipt.json) · [Prior implementation](../../experiments/omega_quotient.py) · [Curve solver](../../experiments/omega_shift_curve.py) · [CPU runner](../../experiments/omega_invariant.py) · [Tests](../../experiments/test_omega_invariant.py)

## Construction

Choose a prefix code on the verified permutation tables before changing their implementations. The main experiment uses the shortest description of each table in OMEGA-04's independent direct grammar. Let $K_D(c)$ denote that length for behavior $c$. Score a dataset $S$ by the raw mass of the distinct behaviors it directly demonstrates,

$$
\Omega_D^{\mathrm{sem}}(S)=\sum_{c\in C(S)}2^{-K_D(c)} .
$$

The codebook is independent of the currently available programs. For three implementations of a behavior with prefix `101`, the compiler assigns `1010`, `10110` and `10111`. The three masses sum to $1/8$. With one implementation it receives `101` itself. The same construction works for any positive count using a complete binary subtree. The compiler verifies each program on every input and rejects missing classes.

A prior based only on the remaining program lengths cannot satisfy this invariance and still distinguish description lengths. Starting with a short and a long equivalent program, deleting either one would have to leave the same weight. The [identification argument](THEORY.md#1-why-a-separate-semantic-code-is-needed) explains why the reference matters.

## Unequal-length stress test

One prefix-free pool contains 70 programs for ten primitive and five macro behaviors. Primitive implementations have lengths 4, 8, 9, 10 and 12. Macro implementations have lengths 5, 6, 7 and 9. The baseline keeps lengths 8 and 12 for primitives and 5 and 9 for macros. Delete the length-5 macro programs without changing any other bit string.

| Prior | Macro-to-primitive weight after deletion | Gap on original workload | Gap on each prior's own workload |
|---|---:|---:|---:|
| Sum of live program masses | 8/17 | −2/25 | −17/105 |
| Mean live mass | 16/17 | −2/25 | −17/125 |
| Shortest live description | 1/2 | −2/25 | −4/25 |
| Semantic prefix, 8:1 reference | 8 | 13/50 | 13/50 |

All four rules start at 8:1. A negative gap means that some primitive optimum beats some Ω optimum. The own-workload column changes deployment together with the scoring rule. The original-workload column holds deployment fixed for a direct comparison.

The audit exhausts all 385 nonempty local subsets, $10(2^5-1)+5(2^4-1)$. Because each class's prefix is fixed and the entire pool fits, those checks certify all $31^{10}15^5$ joint inventories by independence of the subtrees. The semantic prefix mass remains $25/64$. The receipt includes shorter additions, longer additions, full-pool and singleton tests.

## Deployment and recoding

The experiment reuses the [OMEGA-03](../TGR-OMEGA-03/REPORT.md) table-composition evaluator. Each primitive exchanges the hub with a leaf on 11 tiles. Macro $C_i$ composes $L_i$ and $R_i$. Individual curricula choose four singletons out of 15. On the ring, three of ten records each supply either $L_i,R_0$ or adjacent macros. Both selectors face the same 44 or 66 supervised table entries within their layout. Primitive selection maximizes the number of directly witnessed primitives. All ties on both sides are adversarial.

Transfer measures exact success on 100 unseen compositions. The first class is drawn by normalized mass. It continues in a uniformly sampled different column. A primitive continues on the same row. A macro continues with another macro with probability $3/4$, otherwise a uniform choice of side. The extra TV radius allows reweighting of all complete tasks.

* **Fixed workload** reselects with the new semantic code while preserving the original deployment law.
* **Coupled** uses the same new semantic code for selection and deployment.
* **Frozen curriculum** retains the original Ω selections while the new semantic code changes deployment.

Changing only live programs costs zero prior distortion. If **semantic descriptions** can shorten by $a$ bits and lengthen by $b$, the sharp relative distortion is $\kappa=2^{a+b}$. The sharp uniform TV bound on the normalized prior is $(\sqrt{\kappa}-1)/(\sqrt{\kappa}+1)$. There is no multiplicity factor.

### Coupled results under ±1-bit semantic recoding

The gaps are exact differences of success probabilities. The first nonpositive TV is the smallest further shift that defeats a strictly positive guarantee.

| Layout | Reference ratio | Worst gap before shift | First nonpositive TV | Worst gap at TV 1/64 |
|---|---:|---:|---:|---:|
| Individual | 4:1 | −41/180 | 0 | −373/1440 |
| Individual | 8:1 | 3/40 | 3/80 | 7/160 |
| Individual | 16:1 | 1/5 | 1/10 | 27/160 |
| Ring | 4:1 | 7/120 | 7/240 | 13/480 |
| Ring | 8:1 | 13/80 | 13/160 | 21/160 |
| Ring | 16:1 | 53/120 | 53/240 | 197/480 |

For individual 8:1 the strict cutoff is $13/100$ under fixed workload, $3/80$ when coupled and $1/52$ with a frozen curriculum. At individual 4:1 one legal recoding makes all 1,365 selections tie. The arrangement of records matters even with identical prefix weights.

## Beyond the first tie

The solver computes 54 full transfer curves over $0\le\rho\le1$. For each code and optimal pair let $w$ and $\ell$ be the probabilities of an Ω-only success and a primitive-only success. With a losing task, its sharp lower gap is

$$
\max\{-1,\ w-\ell-2\rho,\ -\ell-\rho\}.
$$

The minimum over candidates can change as winning probability runs out. The [envelope proof](THEORY.md#4-sharp-transfer-for-every-radius) gives every switch exactly.

In the coupled 8:1 individual experiment with ±1 bit, 18 code and pair witnesses appear on the envelope. The first has $w=9/40$ and $\ell=3/20$. A tie is attainable at $3/80$. The first change of witness is at $59/260$. At TV $1/4$ keeping that first witness gives $-2/5$, while the exact worst value is $-5/12$. Saturation at $-1$ starts at $25/31$.

## Reference dependence and limits

The reference encodes a preference. The direct code spends four bits per macro and seven per primitive in the 8:1 case. A uniform four-bit code makes all individual selections tie. A literal cycle code emits one four-bit symbol per visited leaf followed by zero, which gives eight bits per primitive and twelve per macro. On the same original 8:1 workload the three worst gaps are $13/50$, $-17/200$ and $-2/25$, respectively. All three priors are invariant to live multiplicity. Only the first has a positive worst gap here.

These guarantees concern fully verified finite behaviors, a declared codebook and a fixed support of available classes. They do not infer which reference best describes an external deployment population. There is no model training or estimate of universal Ω.

## Reproduction

Use Python 3.11+ and the standard library from the repository root.

```sh
python -B experiments/omega_invariant.py --check
python -B experiments/omega_invariant.py --check --radius 1/4
python -B -m unittest discover -s experiments -p "test_omega*.py"
```

The runner pins the LF-normalized OMEGA-05 receipt hash. Use `--write` to regenerate the exact receipt. Each of 18 scenarios has three comparisons. The receipt gives 411 intervals with the active code edits, both selected record lists, winning and losing masses and exact endpoints. Bit edits follow vocabulary order. Transport triples give zero-based donor and recipient task indices and the probability moved. For another rational radius the runner verifies the corresponding movements and prints the margins.

The tests independently enumerate every one of the 32,768 binary extension patterns on each layout at 4:1. They check all curve intervals, reconstruct all retained codes and reproduce the 45 matching OMEGA-04 comparisons. All computations run on CPU with integer or exact rational arithmetic.
