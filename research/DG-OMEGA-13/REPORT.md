# DG-OMEGA-13 · Deficit-aware curriculum for the next Aleph post-training tranche

**Status: staged, ready to run.** Offline CPU assembly only. No GPU training, no paid compute, no architecture change,
no selector tournament, and no claim of transfer improvement until a measured run exists.

## Lineage

| Object | Pin |
|---|---|
| Handoff | TranscendgramReals `c53832c5fd553580ff6a0a68bf268f4d58357a49` (`codex/tgr-omega-13`, parent Ω12 bank `a91e65f0f2e017a5196d2a068734159d4a43986e`) |
| Verified support | `research/TGR-OMEGA-13/support.jsonl.gz` sha256 `4acec588000719311e2dca1aa8441118dbed38c60c015ec6ea291072e1e1e4e1`, sources `f23dd77e3af81cf2620dd1eb86a4ef8b6185ac78a2d214750fdb63d4f83d255b` |
| Distillfall ledger (logical) | `e6963615df33f2f9b21c666fc434750e5173f5678b85f8a9938ff754d1425cc4` over 53,946 ordered record digests; verified subset `ef462671ae1830201ee5dac903f90f59968980c401f92d530aefebef2db75921` |
| DF-OMEGA-01 curricula | `AlephFunk/df-omega-01-curricula` @ `92fd4d843491e2cdb66e6e4765eacda900348bc3` (Worker 1 text + Worker 2 Aleph-tokenized packs) |
| Accounting source | ACCOUNT-INKY-01 export, Distillfall PR #14 @ `4b0d31a0a54115c92114a88b01d236a502aa4313`, rights `first-party-synthetic-apache-2.0-moralitylabai` |
| Aleph tokenizer | `AlephFunk/aleph-direct-a-10m-v2` `llama24/tokenizer.json` blob `f922b1797f0c88e71addc8393787831f2477a4bd`, sha256 `9ca9acdd…88e47c`, vocab 49152 |

The offline result is **not** re-established here: frozen deficit-aware ordering reached 7,098 credited roots at 1.024M
(sequential Ω–ζ 7,083, uniform 4,375) in the verified handoff. This tranche applies that policy; the policy's own
numbers above stay untouched.

## Tranche (curriculum.v2.json)

4 waves × 512,000 supervised tokens = **2,048,000 supervised tokens**, **819,200 replay (40%)**, task purse 307,200 per
wave. Policy `frozen_deficit_accounting`: frozen deficit-aware order over the verified pool plus the admitted
accounting stratum, 15 carried-forward skill floors plus a new accounting floor (10,000 per wave). Every wave closes
exactly 512,000 sup / 204,800 replay; all floors met per wave; within each two-wave half no item repeats; no item
repeats inside a wave.

Per-skill supervised tokens: replay_general_lang 642,353 · replay_formal_math_code 176,847 · uncertainty_bench 167,696 ·
terminal_bash 155,389 · agonist_budget 105,570 · terminal_tool_replay 97,770 · lmcb_rule_switching 80,054 ·
accounting 296,456 · distill_bench 57,152 · hs2_pairwise_swap 48,048 · west_abstention_cal 48,050 ·
thematic_graphwalks 64,471 · mrmb_superseded_scope 40,044 · tool_error_recovery 42,754 · west_custody 20,083 ·
west_evidence_cite 5,263. Floors (min per wave) unchanged from the handoff; accounting floor 10,000.

Accounting fill: the handoff recorded the accounting deficit 0/8 as unserved ("no dedicated accounting stratum … a new
approved training source is needed"). ACCOUNT-INKY-01 is that source. Admitted 1,231 verified traces of 1,395:
dropped 160 `_RW`/`_CF` unjoined rows and 4 fenced-output rows (strict-output formats); zero overlap with the 8 sealed
dev roots (`account_inky_dev_8`), the 500 sealed `ACC-SE-*` holdout roots, dev entities `DV-ENT`/`SL-ENT`, and
`evidence.exclusions`; the external holdout `Entendre/Crypto-Accounting-Bench` stays sealed and untouched. 1,139 of the
admitted docs are consumed (296,456 sup tokens, no repeats). Decision rows pair 1:1 with traces by root
(action route↔post, abstain↔abstain, 0 mismatches).

## Resolution against the verified ledger

Every selected Worker 1 row resolves: file/line locator, item key, root key, class id, `n_sup` charge (17,546 support
uses, 0 mismatches). All 9,942 credit rows re-join accepted RTR-II decisions with recorded sequential value 1, covering
9,044 distinct roots. Worker 2 resolution: all 14,606 items resolve to identical Aleph-tokenized docs across the 12
packs (`input_ids` hash, `n_sup`, `sum(loss_mask)` agree; 0 conflicts), charged `n_sup` == support cost for every
selected use. Tokenizer round-trip check on a 400-row sample: 310/400 exact re-encode equality (chat rows); tool and
multi-turn rows are consumed verbatim from the pinned Worker 2 packs instead of re-encoded.

## Packed dataset (deterministic)

1,440 packs × 8,192 (uint16 ids / uint8 mask), docs never straddle packs, curriculum order preserved wave by wave.
supervised tokens 2,048,000 raw = shifted; padding 659,429 (5.59%); repeated supervised tokens 281,903; unique doc sup
1,766,097. Artifacts (sha256): input_ids `2c032e4f…34b9e0`, loss_mask `c8830f82…44ff`, pack_bin_meta `b1141699…59e5`,
consumed ledger `314f69bd…5ef91`. contains_openfrontier=false, contains_pku=false, contains_think=false (ledger `think`
flags all false). Per-pack `lanes_sup` in pack_bin_meta.json sums to 2,048,000.

## Simulated coverage (offline simulation only — separate from any model performance)

Cumulative credited roots by wave end: 3,639 · 6,267 · 7,512 · **8,375** (task roots 4,995 · 8,982 · 11,188 · 12,324).
Reference policy without the accounting fill reached 3,709 · 7,098 · 9,038 · 9,044 on the same checkpoints; the
difference is the accounting rebalance inside the same 2,048,000-token budget (accounting rows carry no RTR-II credit
join). These are simulated exposure numbers, not measured model outcomes; no transfer improvement is claimed until a
run measures it.

## Resume command (prepared, not executed)

`run_dg_omega13.sh` (this directory) resumes the tranche with ordinary CE (`ce_sum_chunked` cross-entropy) and
`PrimeRLLoRAMuon` under a vramorama lease. It starts from the **next qualified Aleph checkpoint** of the active
30M-token run (ALEPH-SFT-SCALE-03, pack 30,000,354 supervised tokens, milestones 2m/5m/10m/20m/30m) — resolved at
launch from that run's milestone receipts, fail-closed on missing qualification — and resumes in place from
`latest_ckpt.pt` (step/cursor/sup) without restarting the active run or contending for its lease. Checkpoint feedback
from that run can feed later adaptive scheduling through the handoff updater contract (`experiments/tgr13.py --updates dev-events.json
--output <fresh filename>`, which rejects an existing output path and never changes past decisions; verified dev roots only,
allowlisted panels, disjoint keys); nothing adaptive is claimed or scheduled here.
