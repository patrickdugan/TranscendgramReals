# TGR-OMEGA-13 · Distillfall and HybridTRMLDT handoff

This is a local, offline proposal. Do not attach it to a live training queue. The plan contains training locators and hashed identifiers. Treat those and all source files as internal research data. No model weights, prompts, completion text or private credentials are included in the commit.

## Pins

| Object | Revision or digest |
|---|---|
| Original TGR base | `6cb1be8aea40753de4fce61f719badb4e25fd581` |
| OMEGA-01–12 cumulative patch, SHA-256 | `9ef752553a788885417d9ed945d060fe361da53ebad0e5ede5a405c7ef82593f` |
| Banked OMEGA-12 commit | `a91e65f0f2e017a5196d2a068734159d4a43986e` |
| Verified OMEGA-12 tree | `2e7cc3cddccff0e0f751a0d38095fc299963d91b` |
| Controller, proofs, inputs and outputs | `903b1175fd553580ff6a0a68bf268f4d58357a49` |
| [Curriculum v1](curriculum.v1.json) SHA-256, LF | `fb99a55cd7d9524c0b2e85251d83f69681232d274003966c3ce48c0908f6e1d1` |
| [Receipt](receipt.json) SHA-256, LF | `9eec591066f175474c54208c0b85a186ac167cfe4a27730e0dadac9198e45a91` |
| [Distillfall DF-OMEGA-01](https://github.com/patrickdugan/Distillfall/tree/fbea6c3717bbf3afa0a582999e0a10ddba6d87a3) | `fbea6c3717bbf3afa0a582999e0a10ddba6d87a3` |
| [DataGoblin RCO](https://github.com/MoralityLabAI/DataGoblin/blob/ff20dd46db94e8530cdae898fc81082781563e0e/src/datagoblin/datasets/rco_selector.py) | `ff20dd46db94e8530cdae898fc81082781563e0e` |
| [HybridTRMLDT development fixture](https://github.com/MoralityLabAI/HybridTRMLDT/tree/6a50a934857bab41257acaf5741c09b97fc5f4d2/research_gym/benchmarks/floodgates_gym) | [PR 49](https://github.com/MoralityLabAI/HybridTRMLDT/pull/49) head `6a50a934857bab41257acaf5741c09b97fc5f4d2` |

The bank was produced by applying the pinned cumulative patch to the original base in a separate Git index and comparing every tracked study file against the working files. The controller commit descends from that bank. The subsequent documentation commit preserves the controller and manifest. The Floodgates fixture is on the listed PR branch. The checked default tree `8446ca17adfd9f7e4a600c6f398c7cb40962933e` did not contain it.

## Reproduce without training

From the TGR repository root with Python 3.12, the replay, tests and selector need only the standard library.

```sh
python -B experiments/tgr13.py --replay
python -B experiments/tgr13.py --check
python -B -m unittest discover -s experiments -p "test_tgr13.py"
```

The first command replays stored horizon witnesses. The second also resolves the proposal search and compares the resulting documents. Both verify the prior receipt and compact inputs. The [tests](../../experiments/test_tgr13.py) check exposure floors, cost, private feedback timing, corruption, code ambiguity, exact synthetic trajectories and longer horizons.

## Distillfall data contract

The importer accepts an authorized local source directory. The existing workspace copy is the sibling directory `../omega13-sources`. To reconstruct it elsewhere, use the exact paths below. [sources.json](sources.json) records the Git blob IDs and export hashes. The loader validates the digests before using the pinned RCO modules.

- [RTR-II source](https://huggingface.co/datasets/AlephFunk/distillfall-rtr-ii-offline-ledger-v1/tree/0330239bff0e396c948a618296d04070c7a63368) supplies `rtr/south/south_contribution_audit_full.jsonl` and `rtr/south/south_trainable_verified.jsonl`. Only ordered record digests are taken from the full audit. The verified subset is joined by source, row number and canonical root. The logical ledger SHA-256 is `e6963615df33f2f9b21c666fc434750e5173f5678b85f8a9938ff754d1425cc4`.
- [DF training bundle](https://huggingface.co/datasets/AlephFunk/df-omega-01-curricula/tree/92fd4d843491e2cdb66e6e4765eacda900348bc3) supplies the 12 `df/worker1/*.jsonl` files. From the pinned Distillfall repository use `df_omega/{selector,omega_cert}.py`, `runs/df-omega-01/hf_manifest.json` at the source root and the two 500k manifests from `runs/df-omega-01/manifests/`. Name `500k_mean_mass_impl_rco.manifest.json` as `slate0.json` and `500k_primitive_only_rco.manifest.json` as `slate1.json`.
- Place the [Aleph summary](https://github.com/patrickdugan/compactRSISequencer/blob/d4b5a8941a748c6693bf82475e828a498eff6369/receipts/aleph_omega_01/aleph_omega_01_paired_summary.json) and [Goose Muon development receipt](https://github.com/patrickdugan/compactRSISequencer/blob/b2db860d58ade9f8926faca985ef3377a976bb8c/receipts/dg_goose_sft_v1_muon/goose_v1_muon_bf16.json) at the source root under their original names.

```sh
python -B experiments/tgr13.py --check --resolve ../omega13-sources
python -B experiments/tgr13_ingest.py --source ../omega13-sources --output ../omega13-rebuilt
```

The second command is the optional full CPU rebuild. It uses NumPy 2.3.5 for the original RCO optimizer. Compare the decoded support SHA-256 and native index hashes before accepting a rebuild. The committed metadata avoids dependencies on platform-specific optimizer rounding. The rebuilt directory can stay separate from the study.

**Row format.** Read each line of `support.jsonl.gz` as a JSON array. Its fields in order are file number, one-based line, item key, root key, class ID, rewrite key, compressed-frame key, stratum, family, supervised tokens, prompt tokens, framed bit length, lower 96-bit fixed-point ζ/Ω factor, nullable verified credit and native-selection bit mask (uniform 1, primitive 2, mean-mass 4). File numbers index `sources.json.files` from zero. Key digests are the first 24 lowercase hex characters of SHA-256 on the source string in UTF-8 or framed data bytes. The original class IDs retain the Distillfall representation. Exact item and root keys are checked in the optional resolver. The compressed-frame key uses the compressed payload, which determines its frame. All empirical frames use codec tag 01, big-endian 32-bit length and zlib level 9. The importer round-trips these bytes and recomputes every original length. It verifies primitive-signature hashes from the exported tuples, without independently grading the underlying answers.

The manifest's four ordered arrays are zero-based support indices. For Worker 2 resolve item IDs against the matching pinned pack and check its tokenizer, loss mask and charged supervised count before any separate future consumption. Worker 1 exposes the `n_sup` charges used here. Repack or tokenizer changes require a fresh budget check. Both existing 500k Worker 2 pack hashes were linked to their original receipts. No new Worker 2 training pack was produced.

## Selector and feedback

The controller scores each eligible candidate once per wave. The score is
$$
(1+2d+v/2+(a+b)/4+r/4)(1+4/(1+n)).
$$
Here $d$ is the Laplace-smoothed failure rate (neutral 1/2 if absent), $v$ indicates a joined positive decision, $a,b$ indicate a new root and new rewrite, $r$ is the lower of the two empirical class ranks, and $n$ counts previous selections plus higher-priority candidates of the same class in the wave. An initial novelty ordering favors new roots, new rewrites, positive credits and lower cost, with deterministic identifier ties. Marginal novelty is computed along that provisional order. Skill floors are filled first, with capacity reserved for the second wave in each half. An integer subset-sum closes each budget exactly. A stable digest order interleaves each wave. These are practical policy choices, with no claim of solving the full minimax game on the ledger.

The proposal is deterministic given its inputs. Conditional inclusion propensity is 1 for the chosen rows and 0 otherwise, so there is no off-policy support for unchosen rows. Historical logging propensities are unavailable. The initial deficits come from one frozen diagnostic checkpoint. No real observation is generated by executing this planner.

For a new genuine development receipt, supply a JSON array with one record per verified outcome. The keys are `after_wave` (1–3), `prefix_sha256` from the prior manifest for the consumed prefix, `parent_sha256`, `adapter_sha256`, `root_key`, `panel`, `passed` (Boolean), `split` equal to `dev`, and `verified` equal to true. Practice rows also need `family`. Use the canonical source root before hashing and check all aliases upstream. Only allowlisted development panels and disjoint keys may enter. Each new checkpoint must name the last evidenced parent, starting at `sources.json.evidence.adapter`. A distinct experimental lineage needs a new pinned diagnostic baseline. Supply the cumulative event list. Unverified source claims or invented receipt IDs cannot establish a measured outcome. The importer checks identifier consistency and assumes the upstream verifier supplies authentic records.

```sh
python -B experiments/tgr13.py --updates dev-events.json --output curriculum.v2.json
```

The updater rejects an existing output path and never changes past decisions. Newly observed successes reduce a skill's deficit, failures raise it. A verified accounting source would require admission and a new floor before it can receive tokens.

## HybridTRMLDT boundary

The pinned benchmark concerns self-speculative decoding on a synthetic task. Use the manifest and receipt as an **external curriculum-side comparison**. Keep its target, draft adapter, CAL, dev, shift and trace roots isolated. A draft acceptance or throughput change is not a skill success label. Retain the frozen target hash, calibration rule and independent trace checks if a future evaluation links the studies. This handoff makes no benchmark changes and provides no evidence for a decoding speedup. No PR, model run, upload or external message was issued.
