# Astra TGR-OMEGA-05 · Does Ω survive equivalent programs?

**One equivalent program can reverse the result.** In the unmodified 2:1 scratch grammar, adding one length-5 implementation of the first primitive changes the worst coupled lead of $3/40$ into a loss of $11/168$. All existing bit strings, semantic classes, budgets and test tasks stay unchanged. The reversal involves an optimizer tie. In a separate 8:1 grammar with ±1-bit recoding, **three count edits suffice to reverse transfer with a unique Ω winner**, and two cannot do so.

[Theorems and proofs](THEORY.md) · [Exact receipt](receipt.json) · [CPU runner](../../experiments/omega_multiplicity.py) · [Tests](../../experiments/test_omega_multiplicity.py)

## Direct test on the original programs

The [OMEGA-03](../TGR-OMEGA-03/REPORT.md) scratch compiler has ten length-5 primitive programs and 64 length-10 implementations for each of five macros. Every class must survive. One primitive spelling carries the mass of 32 macro spellings.

| Change to the original grammar | Fixed workload gap | Coupled gap | Coupled at TV 1/64 |
|---|---:|---:|---:|
| None | 3/40 | 3/40 | 7/160 |
| Add one implementation of $L_0$ | −1/32 | −11/168 | −65/672 |
| Worst over up to 63 deletions | 3/40 | 159/4616 | 59/18464 |
| Delete 32 plans each from $C_3,C_4$ | −1/32 | −5/144 | −19/288 |

The new word `01010` implements the swap of tiles 0 and 1 through tile 2. It makes $L_0$ as heavy as a macro, so one maximizing curriculum contains $L_0,C_0,C_1,C_2$. Four left primitives beat it. The deletion witness allows the same choice. Both demonstrate failure of the guarantee over **all** optimal selections. Other tied winners can still do better. The [deletion proof](THEORY.md#5-literal-deletions-in-the-original-scratch-grammar) establishes the first failing deletion count exactly.

## Combined stress test

To vary multiplicity in both directions we start with two distinct implementations per class, each one bit longer than the corresponding [OMEGA-04](../TGR-OMEGA-04/REPORT.md) direct code. Their summed weights reproduce its original masses exactly. The added implementations use distinct sequences of swaps with verified identical permutation tables.

A count interval $[l,u]$ applies independently to each class. Every final program, including an added one, may shorten by up to $a$ bits or lengthen by up to $b$ bits relative to that class's reference length. Kraft capacity is enforced. This experiment permits relabeling bit strings. The direct test above leaves all surviving bit strings untouched.

**Coupled evaluation** uses the same new program masses for Ω and for drawing the first class of each deployment task. The entries are minimum success probabilities of Ω minus primitive coverage over admissible languages and all optimizer ties. The shifted columns also minimize over all task distributions within total variation (TV) $1/64$ of that language's law.

| Programs per class | Length edits | Individual 8:1 | After TV | Ring 16:1 | After TV |
|---|---|---:|---:|---:|---:|
| 2 | None | 13/50 | 183/800 | 23/36 | 175/288 |
| 2–4, additions | None | 1/5 | 27/160 | 14/25 | 423/800 |
| 1–2, deletions | None | 1/5 | 27/160 | 14/25 | 423/800 |
| 1–4 | None | 3/40 | 7/160 | 53/120 | 197/480 |
| 2 | ±1 bit | 3/40 | 7/160 | 53/120 | 197/480 |
| 2–4, additions | ±1 bit | −41/170 | −741/2720 | 13/80 | 21/160 |
| 1–2, deletions | ±1 bit | −41/170 | −741/2720 | 13/80 | 21/160 |
| 1–4 | ±1 bit | −79/266 | −1453/4512 | 7/120 | 13/480 |

For 8:1, either perturbation alone preserves a 7.5-point lead. Together they allow a 29.70-point loss before further shift. The 16:1 ring retains a strict advantage under both perturbations for every TV radius **below 7/240**, with a tie at the endpoint. With individual records at 32:1 the corresponding cutoff is **3/80**.

The combined 8:1 case allows 398,113,480,235,009,077 distinct feasible class mass vectors. The solver counts them by integer dynamic programming, proves bounds on the entire family and materializes a matching prefix code at each reported minimum. It does not sample languages.

## How many edits are necessary?

Keep 8:1 individual records, one to four programs per class and independent ±1-bit recoding. Charge each added or removed program once across the whole grammar. The budgets below are cumulative caps. The unique column restricts the language family to codes with exactly one Ω optimum. Primitive ties remain adversarial throughout.

| Total count edits allowed | All Ω ties | After TV 1/64 | Unique Ω winner | After TV 1/64 |
|---:|---:|---:|---:|---:|
| 0 | 3/40 | 7/160 | 5/32 | 1/8 |
| 1 | 9/164 | 31/1312 | 3/38 | 29/608 |
| 2 | −1/12 | −11/96 | 3/52 | 11/416 |
| 3 | −17/106 | −325/1696 | −1/14 | −23/224 |

Two additions alone can attain $-1/12$. Two deletions alone can attain $-5/108$. For a **unique reversal**, add one spelling of $L_0$ and drop one each from $C_3,C_4$. Shorten the programs for the first four left primitives by one bit, and extend all other programs by one bit. The three retained double-spelling macros have mass 16 each in integer units, $L_0$ has 12 and every other class has at most 8. The unique top four lose by $1/14$ against four left primitives. The [edit-budget solver](../../experiments/omega_edit_budget.py) also proves the lower side of each threshold.

## Distortion, shift and deployment assumptions

Let $\lambda$ compare one original macro mass with one primitive mass. For common initial counts and equal reference lengths within each class, the worst relative distortion and the least macro-to-primitive ratio are

$$
\kappa=\frac{u}{l}2^{a+b},\qquad r=\lambda/\kappa .
$$

The TV distortion of the normalized law is at most $(\sqrt\kappa-1)/(\sqrt\kappa+1)$. Both main cases attain $3/5$ under joint edits. The receipt also gives the exact attainable TV for each discrete grammar. The language maximizing TV need not minimize transfer.

Under the [phase theorem's assumptions](THEORY.md#3-coupled-transfer-and-a-sharp-phase-boundary), strict coupled transfer at TV $1/64$ requires and suffices that $r>106/67$ individually or $r>58/71$ on the ring. For 8:1 individual records without recoding, counts 1–5 retain $1/480$ at this radius. Allowing a sixth spelling gives a nominal tie and a shifted gap of $-1/32$. For the 8:1 ring with ±1 bit and counts 1–3, the unshifted margin $1/160$ becomes $-1/40$ at the same radius.

The deployment convention also matters. In the **fixed** comparison Ω reselects while the original task law stays fixed. In the **frozen** comparison the original Ω choice stays fixed while the task law changes. Under joint edits with counts 1–4 and ±1 bit the unshifted results are

| Layout | Fixed workload | Coupled | Frozen curriculum |
|---|---:|---:|---:|
| Individual 8:1 | −17/200 | −79/266 | −3/11 |
| Individual 32:1 | 11/34 | 3/40 | −8/71 |
| Ring 16:1 | 73/180 | 7/120 | 7/48 |

## Which kinds of redundancy matter?

* Splitting each word into both binary children with distinct equivalent implementations preserves every class mass exactly. Merging a complete equivalent subtree does too.
* When original spellings differ by four bits, deleting the shorter of two from each macro reduces an 8:1 ratio to $8/17$. All 210 primitive optima now maximize Ω. Counts alone miss this concentration.
* **Mean mass per implementation** removes the count factor under equal reference lengths. Using it for both selection and the task law restores the ±1-bit worst gaps of $3/40$ individually at 8:1 and $53/120$ on the 16:1 ring. This control changes the prior. Use the fixed-workload comparison when the deployment distribution is externally specified.

## Scope and reproduction

The 15 classes are ten primitive swaps $L_i,R_i$ and five two-swap macros $C_i=L_iR_i$. Individual curricula choose four records from 15, giving 1,365 choices and 44 supervised table entries. Ring curricula choose three records from ten, giving 120 choices and 66 entries. Ring records pair $L_i$ with $R_0$ or adjacent macros cyclically. The budget stays fixed within each comparison. Ω scores directly witnessed classes once by their summed program mass. The comparator counts distinct primitives.

Transfer means exact table composition on 100 unseen rules. A primitive continues on its own row in a uniformly sampled different column. A macro continues in a different column with another macro with probability $3/4$, otherwise with an isolated primitive on a uniform side. Only the additional TV shift can change that continuation rule. No models are trained. These finite symbolic results do not estimate universal Ω or establish generalization by a learned model.

Run from the repository root with Python 3.11+ and the standard library.

```sh
python -B experiments/omega_language.py --check
python -B experiments/omega_multiplicity.py --check
python -B -m unittest discover -s experiments -p "test_omega*.py"
```

The runner checks the LF-normalized OMEGA-04 receipt digest. Use `--write` on the second command to regenerate the exact receipt. It records 24 per-class scenarios under three deployment conventions, 14 global-budget comparisons, literal program edits and controls. Each `edits` entry lists the length changes of all surviving or new programs for one class in vocabulary order. Record and task IDs start at zero. Each transport triple specifies the donor task, recipient task and exact probability moved. The tests rebuild the codes, execute every implementation, replay shifts and independently check the last safe edit budgets.
