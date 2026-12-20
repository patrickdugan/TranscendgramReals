# ATG-36 | Certified matrix updates, recurrent phases and readout

20 December 2026 · [TranscendgramReals base 6cb1be8](https://github.com/patrickdugan/TranscendgramReals/tree/6cb1be8aea40753de4fce61f719badb4e25fd581)

The strongest result on existing trained fixtures is a common additive preactivation tolerance of **3/8** for each of the eight archived phase networks. The scalar optimizer shortcut reduces work on nearly flat spectra. A cheap readout refinement depends heavily on query geometry. The [source and assumption map](DEPENDENCIES.md) separates consequences of the four December manuscripts from the finite arguments developed here.

| Interface | Decision | Reproducible evidence |
|---|---|---|
| ATG-34 damped polar direction | Keep the scalar route experimental. It passed on 3 of 18 original cases and 45 of 72 near-flat diagnostics, with zero accepted-output violations observed. | [Moment proof](MOMENTS.md), [implementation](moments.py), [CPU samples](timing.json) |
| Quantized recurrent core | Use the phase widths when the stated box, attention and disturbance assumptions hold. Each of the eight exact lower bounds improved. | [Box inequalities and duality](PHASES.md), [verifier](phases.py) |
| Fourier loops and latent factors | Recover cycle multiplicities from traces on verified permutation factors. The finite window has a known alias correction. | [Cycle calculation](PHASES.md), [receipt](receipt.json) |
| Classical flag packing | All 72 centered weight rows fail a necessary all-scale moment condition in this encoding. | [Integer test](packing.py), [witnesses](packing.json) |
| Certified token readout | A slab tightens the original ball test. Isotropic and repeated controls lost metadata traffic. The seven-book sign analysis leaves the earlier speed claim unresolved. | [Derivation and experiments](READOUT.md), [code](readout.py) |

## Research decisions

- **Moving-reference policies.** The scalar theorem controls one update at a fixed input and target. It commutes with a positive rescaling of the input. A drifting sequence needs a stability bound for the state recursion. If two updates are within $\eta_j$ on the relevant tube and the next exact step is $L_j$-Lipschitz there, propagate $d_{j+1}\le L_j d_j+\eta_j$. Validity ends at the first unverified tube. A fixed 5% local budget alone does not establish training quality.
- **Earlier exponential synthesis.** Finiteness of an arithmetic group gives no equality oracle for arbitrary computable reals. Keep the existing conditional status of prime-log comparisons. All new discrete comparisons use finite data.
- **Hybrid metric and thin products.** The scalar shortcut assumes the Euclidean polar target. A weighted target needs a bounded change of metric and its cost in both directions. For [thin projection work](https://github.com/patrickdugan/TranscendgramReals/tree/b3ca9a05eefc35eaec4b44ad1812e7a32327f7e3/research/THIN-MATMUL-01), a reduction in counted products has no fixed runtime interpretation. Charge Gram construction, memory traffic and rejected candidates on the actual panel.
- **Latent factors, context transitions and quantum powers.** For a deterministic cycle factor of order $d$, reduce the requested time modulo $d$ after its entry time. A context change requires a fresh transition guarantee. On a relation use the common reversible factor and check every reachable step. A small observable can pass even when a full exchange would be too expensive. The companion Hybrid Notebook study gives that channel cut.
- **JEPA and learned shortcuts.** A spectral feature that predicts a label need not be causal. The [earlier failed causal screen](https://github.com/patrickdugan/TranscendgramReals/tree/f21b212571507880c1e0314ce85454175548b932) remains in force. A certified clipped phase map says nothing about arbitrary trained attention heads.
- **Token readout.** Keep the original decoder baseline. The archive contains timing records but lacks the actual evaluation vectors needed to rerun the new support test on those heads. The new comparison uses synthetic integers and a separate reanalysis of the existing records.
- **GPU and QPU work.** All new work here used the CPU. This study leaves the original optimizer and model code unchanged. The outputs provide no measured hardware speed ratio outside the documented CPU samples.

## Replay

Run inside `research/ATG-36` on the repository branch. The original `../dg-atg-rl/atg13/hybrid34.py` is a required pinned dependency for the optimizer. The executable verifies its Git blob before use. Python 3.12.10, NumPy 2.5.4, SymPy 1.14.0 and SciPy 1.18.1 were used. A clean replay can verify saved phase duals without solving a new linear program. Use `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before starting Python.

```sh
python bundle.py
python -m unittest -v
python replay.py verify
python bundle.py --zip atg36-moments.zip
```

`python replay.py write` regenerates the main receipt, including a new active-set search and the small-model vertex enumeration. `python packing.py` prints the skewness diagnostics. `python replay.py bench` replaces local timing samples, which are machine dependent. Run generators in a scratch copy to preserve the manifest. Equivalent LP bases and floating diagnostics can vary across platforms.

The audit ZIP contains this folder, the pinned ATG-34 dependency and its license. Open the extracted `research/ATG-36` directory to run the commands. [inputs.json](inputs.json) holds the commit and blob pins for all data. For a source-to-projection audit, save the pinned originals as `hyb.py`, `crd.json`, `heads.json` and `stream.json` in one directory, then run `python bundle.py --upstream DIRECTORY`. The original readout files come from [PR 7 at the sampled commit](https://github.com/patrickdugan/TranscendgramReals/tree/1a443a486d66c51860a2b54bb5d62d6d5cf27eba/research/certified_token_readout). The manifest uses LF-normalized bytes and omits itself.

The mathematical text gives proofs and explicit trust assumptions. No formal kernel verification, training run, private data or external compute is required to check these finite results.
