# Astra TGR-OMEGA-14 · What survives a shared header?

**A long common header forces normalized ζ toward Ω. A different semantic language can avoid that collapse by measuring the class code separately. Even when probability mass collapses, ζ can still change the curriculum through tie-breaking.** On the family dictionary the existing OMEGA-13 joint controller changed assignments for 43,346 supervised tokens. Adding 32 common zero bits preserved those decisions exactly. On the original Distillfall serialization the joint controller made zero changes relative to Ω alone.

[Proofs and tightness](THEORY.md) · [Language definitions](../../experiments/tgr14_languages.py) · [Selector experiment](../../experiments/tgr14.py) · [Exact receipt](receipt.json) · [Tests](../../experiments/test_tgr14.py)

## Sharp limit

Let $m$ be the binary integer consisting of a leading 1 followed by the common header. Over all finite prefix-free suffix dictionaries, the sharp supremum of normalized TV distance is
$$
(\sqrt{m+1}-\sqrt m)^2.
$$
At header length $h$ this is at most $2^{-h}/4$. The proof also gives a tighter bound when Ω concentrates on one atom, a leading-order expansion, an exact count of which joint scores change, and sharp bounds for differences in exposure under missing credit labels. A protocol known to both sides can designate the remaining prefix-free suffix as the description. That choice changes the reference language and must be specified before evaluating the prior.

## Matched comparisons

Each cell in the last three columns counts **reassigned supervised tokens** relative to the matching Ω policy, summed over four waves. For each wave count the cost of the rows leaving its slate once. Incoming cost is identical. Moving an item between waves counts at its departure. Pure ordering changes within an identical slate do not contribute. The TV column is rounded from rational enclosures.

| Description | Ω–ζ TV | Joint rank | ζ-only rank | Rounded probability |
|---|---:|---:|---:|---:|
| Original frame | 1.273e−13 | 0 | 12,043 | 0 |
| Frame then tag | 1.273e−13 | 0 | 12,043 | 0 |
| Tag then frame | 0.000143628 | 0 | 12,055 | 0 |
| Complemented tag then frame | 0.0000896113 | 0 | 13,389 | 7,228 |
| Skill | 0.0852492 | 0 | 137,979 | 26,765 |
| Complemented skill | 0.0805467 | 0 | 105,114 | 28,478 |
| 8 zero bits then skill | 0.000472804 | 0 | 137,979 | 5,864 |
| 32 zero bits then skill | 2.823e−11 | 0 | 137,979 | 0 |
| Family | 0.0804496 | 43,346 | 224,754 | 20,292 |
| Complemented family | 0.0729115 | 100,715 | 168,436 | 27,169 |
| 32 zero bits then family | 2.604e−11 | 43,346 | 224,754 | 0 |

**Joint rank** is the inherited minimum of Ω and ζ dense ranks, compared with the Ω rank alone. **ζ-only rank** replaces the Ω rank. The **rounded probability** control replaces both ranks with the same bounded transform $543p/(1+543p)$ rounded to the nearest 1/1024. The grid is an explicit design choice. It exposes whether a change survives finite probability resolution. All other selector terms, tie rules, exposure floors, integer budget repairs and historical feedback are held fixed. Comparing across different dictionaries also changes Ω, so only differences within each row isolate ζ.

### Why the effects differ

- **Frames.** All 13,876 distinct frames have a verified common prefix of 24 bits, the codec bits 01 and 22 high length bits equal to zero. Their largest mean-mass Ω class holds 99.726%. Moving the same 10-bit tag from the end to the start preserves all code lengths and changes TV by nine orders of magnitude. The joint schedule still does not move. On the original frame ζ breaks 12 tied pairs and reverses one strict pair. Refining only Ω ties reproduces the entire ζ-only schedule, including the token repair steps.
- **Skill.** The 543 words occupy eight length groups. The longest group alone contains 324 words. Every ζ rank is at least the corresponding dense Ω rank. Taking their minimum therefore erases every ζ change. Pure ζ ranking remains sensitive to how ties are resolved even as the common header grows.
- **Family.** The six groups from longest to shortest contain 38, 49, 359, 67, 14 and 16 classes. Exactly 194 joint scores change, with or without the extra header. The schedule drops 224 row exposures and adds 213 at equal supervised cost. The four reassigned amounts are 2,161, 10,418, 17,191 and 13,576. Changing the bit convention alone changes the affected classes and raises the reassigned cost from 2.12% to 4.92%.

## Does the change help?

The comparison uses 11,915 task roots at four cumulative checkpoints. A root has recorded credit once a selected item carries a positive verified decision. Unjoined labels are unknown and shared between both schedules. The last column gives the exact range of changes in average credited exposure in units of **1/47,660**. It allows every completion of missing labels under the [paired metric](THEORY.md#4-sharp-paired-exposure-bounds). A positive lower endpoint means earlier exposure is robust to that missing information.

| Comparison with matched Ω | Credited roots after 1.024M, Ω → alternative | Extra prompt tokens | Paired change × 47,660 |
|---|---:|---:|---:|
| Original joint | 7,083 → 7,083 | 0 | [0, 0] |
| Original ζ-only | 7,083 → 7,086 | +3,983 | [0, 4] |
| Skill ζ-only | 7,054 → 6,915 | +58,375 | [−256, −196] |
| Family joint | 6,864 → 6,860 | +11,699 | [−11, 2] |
| Complemented family joint | 6,864 → 6,928 | −8,160 | [55, 86] |
| Family ζ-only | 6,864 → 7,023 | +213,328 | [159, 292] |
| Complemented family ζ-only | 6,864 → 7,097 | +76,352 | [292, 410] |

The family joint result includes zero. Its complemented version improves this proxy by 0.115 to 0.181 percentage points, rounded outward. Both still trail the original joint controller at the halfway checkpoint. Skill and family ζ-only results have opposite signs. All schedules reach all 9,044 credited roots by the end. The data support **sensitivity to the language**, with no general advantage for ζ. Choosing the best code convention after seeing these numbers would introduce selection bias.

**Decision.** Keep the OMEGA-13 proposal unchanged. For future semantic scoring, freeze the dictionary and the boundary between protocol and description before comparing priors. Report probability-scale and rank effects separately. An apparent rank effect can persist at vanishing probability distance. No new model outcome was observed, logged propensities for alternative decisions are absent and counterfactual neural outcomes remain unknown.

## Reproducible protocol

The parent is local commit `c53832c82af423c25d460181ba5d585c01676d54`. The [OMEGA-13 handoff](../TGR-OMEGA-13/HANDOFF.md) and [sources](../TGR-OMEGA-13/sources.json) identify the Distillfall revisions and authorized inputs. The full source audit verified the ordered 53,946-record ledger digest, all 12 Worker 1 exports, frame reconstruction, credit joins and development separation. The admitted union contains 14,606 of 19,405 items and all 543 classes. Conclusions are conditional on that union. The compact support SHA-256 is `4acec588000719311e2dca1aa8441118dbed38c60c015ec6ea291072e1e1e4e1`.

The sequential selector uses four waves of 512,000 supervised tokens each, including 204,800 replay, 15 skill floors, a common second-half rotation and 72 earlier development observations. It recomputes coverage and novelty after each wave. There is no simulated feedback in this replay. The unchanged default selector reproduces the [parent manifest](../TGR-OMEGA-13/curriculum.v1.json) exactly. The new optional class score argument isolates the prior intervention.

- The frame language averages distinct compressed implementations inside each semantic class. Tags are assigned by sorting (skill, family, class ID) and writing the zero-based index $i$ as $\lfloor 1024i/543\rfloor$ in ten bits.
- The skill dictionary uses a four-bit index among 15 sorted skills, then a fixed-width local index sorted by family and class ID. The family dictionary uses a seven-bit index among 109 sorted (skill, family) pairs and then a local class ID index. Local width is the least sufficient number of bits, zero for a singleton. Each canonical word denotes one class under a fixed shared lookup table. These are conditional semantic descriptions, with no charge for transmitting the dictionary. No per-item answer or measured utility determines the bit order.
- Complement controls flip every dictionary or tag bit while retaining the original payload. Header controls prepend the stated zero bits to the dictionary word. The checker enforces equality of the Ω distribution within each matched language family.

From the TGR root, using Python 3.12 and the standard library on CPU, run

```sh
python -B experiments/tgr14.py --check
python -B -m unittest discover -s experiments -p "test_tgr14.py"
```

Add `--resolve ../omega13-sources` to the first command to repeat the optional authorized full-source audit. The receipt stores interval endpoints, codebook digests, score-map identifiers, per-wave ordered index hashes, skill charges, prompt totals and paired comparisons. Its SHA-256 with LF endings is `eb3788b7ca115cf53971f3e77498d146be38d2b437fde0b6689842806c75478e`. There were no GPU calls, paid compute, model updates or changes to the active Aleph run.
