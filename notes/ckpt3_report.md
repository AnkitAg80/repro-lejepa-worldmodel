# LeJEPA checkpoint 3 report: Table 1

> **Corrected after independent verification (2026-12-08).** Three checkers from three model families audited this report: Grok, Codex and Antigravity. Their reports are in `paper_debate/verify/lejepa_{grok,codex,agy}.md`, and the moderator checked the paper passages against the PDF. **This section replaces any conflicting statement below.** The original sections are kept as an audit trail.
>
> **Verified claims**
> 1. **Table 1 reproduces essentially exactly** under the settings the published numbers imply: weight decay 0.01 (the released `AdamW` default) and an evaluation set of 8N points for N>1250 (App. H.10). Correcting our 10,000-point probe for p/n turns the paper values into these predictions:
>    - SIGReg N=2048: 0.999130 predicted, 0.999131 ours.
>    - VICReg N=2048: 0.999177 predicted, 0.999177 ours.
>    - InfoNCE N=2048: 0.75203 predicted, 0.75206 ours.
>    - Rescue N=4096: 0.999628 predicted, 0.999627 ours.
> 2. **The paper's own documentation is inconsistent.** The App. H.4 table says weight decay 0 and 10,000 fixed eval points, and H.5 says 10,000 eval points. H.10 says 8N for N>1250, and the numbers match wd=0.01. Following the H.4 table does not give Table 1.
> 3. **The released code lacks the Table 1 high-N configuration.** `configs/scaling.yaml` stops at N=1024 and has no 8N evaluation rule.
> 4. **The tested wider kernel does not restore InfoNCE (C3, for the tested setup).** App. H.10 says per-dimension kernel tuning "would presumably restore performance". At σ=√N, N=2048, batch 256, wd=0, InfoNCE trains (loss 2.65 → 0.09), but in-sample R² falls to 0.54 and held-out R² falls from 0.537 to 0.315. Codex's lower-LR and fixed-scale controls do not change the direction. Untested: other widths, longer low-LR training, normalized embeddings. This is evidence against the conjecture at one width, not a refutation of tuning in general.
> 5. **Under our protocol (wd=0, 10k eval points), the σ=1 InfoNCE runs are frozen at init.** The loss is 0 and the gradient is 0 in both FP32 and FP64, and the untrained probe gives R² 0.707305 vs the audit's 0.707298. The paper already states this mechanism (App. H.10 and the Table 8 caption: the loss saturates, "killing the gradient"), so this is a confirmation, not a new finding.
>
> **Withdrawn or restricted**
> - ~~The paper's InfoNCE mechanism is wrong (C7).~~ Withdrawn. The paper states it.
> - ~~Failure-cell gaps come from init RNG and library versions (C6).~~ Withdrawn. The gaps come from the eval-set size and weight decay.
> - C4 and C5 (probe inflation; held-out InfoNCE 0.376 > SIGReg 0.326 > VICReg 0.275; SIGReg ending below its init on all 5 seeds) hold **only for our 10k-point protocol**. They say nothing about the paper's 8N numbers unless we re-run at 8N. Also, the in-sample minus held-out gap at the failure cells is about p/n, not (1−R²)·p/n.

## Run

Kaggle 2×T4, kernel `<kaggle-account>/lejepa-audit-n2048`. Grid: SIGReg (lejepa), VICReg (whiten) and InfoNCE × weight decay {0.01, 0} × seeds 0–4. Each run is 20,000 steps at batch 256. All 30 runs finished with `ok: true` in 2.77 h wall. Raw outputs are in `notes/kaggle_n2048/`.

## Table 1 comparison

Per the review conditions, the paper comparison uses the `wd=0` group (paper App. H.4) and in-sample `r2_hz`. Held-out R² is shown beside it. `wd=0.01` is the released-code control.

| Method | Ours, wd=0, in-sample | Paper | Ours, wd=0, held-out | Ours, wd=0.01, in-sample |
|---|---|---|---|---|
| SIGReg | 0.999116 ± 2.0e-7 | 0.999043 ± 7.9e-7 | 0.998602 | 0.999131 |
| VICReg | 0.999162 ± 2.0e-7 | 0.999094 ± 7.5e-7 | 0.998675 | 0.999177 |
| InfoNCE (σ=1) | 0.707298 ± 1.2e-4 | 0.727140 ± 1.0e-4 | 0.537071 | 0.752061 |

- **SIGReg and VICReg reproduce the qualitative claim (R² > 0.999).** Both are about 7e-5 above the paper's values, which is several of the paper's standard deviations. They agree to 4 decimals but are not identical.
- **InfoNCE is 0.020 below the paper.** The diagnostic below explains why this number has no training behind it.

## Finding: InfoNCE at N=2048, σ=1 never trains

`experiments/diag_infonce.py` rebuilds the run with `run.py`'s seeding and inspects the encoder at init. Output: `notes/diag/infonce_init_N2048_s0.json`.

| Seed 0, N=2048 | Value |
|---|---|
| R²(h→z), untrained encoder | 0.707265 |
| R²(h→z) after 20k steps (Kaggle) | 0.707295 |
| InfoNCE loss at init | 0.0 |
| Gradient norm at init | 0.0 |
| Mean scaled distance, negative minus positive pair | 6,097 nats |

- **Why the gradient is zero:** the logit gap is about 6,100 nats, so the softmax is exactly one-hot in fp32.
- **Seed check:** the Kaggle log shows the same R² and orthogonality error at every logged step from 0 to 20,000.
- **What the paper's number measures:** the InfoNCE N=2048 value is the linear-probe R² of a random encoder. It changes with weight decay (0.707 → 0.752) only because decay shrinks the weights even with zero gradient.
- **Consistency with the paper:** the paper reports InfoNCE at 0.727140 for N=2048 and 0.727111 for N=4096. Near-identical values across sizes fit a frozen encoder.
- **Probe inflation:** the held-out R² is 0.537. Of the in-sample 0.707, about 0.17 is the affine probe overfitting (p/n ≈ 0.2).

## Fix ablation: wider kernel, seed 0, 2,000 steps, wd=0

Outputs: `notes/diag/infonce_sigma*_N2048_s0_2k.json`.

| σ | Gradient norm at init | Loss, step 0 → 2000 | R²(h→z), step 0 → 2000 |
|---|---|---|---|
| 1 (paper) | 0 | 0 → 0 | 0.7073 → 0.7073 |
| 11.31 (√(N/16)) | 6e-17 | 0 → 0 | 0.7073 → 0.7073 |
| 45.25 (√N) | 0.218 | 2.65 → 0.095 | 0.7049 → **0.5546** |

At σ=√N, InfoNCE trains: the loss falls 28×. But linear recovery gets **worse**, and the orthogonality error rises from 225 to 637. In this short run, a trainable InfoNCE solves instance discrimination without recovering the latent linearly. The ranking SIGReg ≈ VICReg ≫ InfoNCE holds. The paper's mechanism, "degrades at scale under fixed kernel width", is better described as "does not train at all at σ=1". The 2k-step result is an early trend. A full 20k-step run at σ=√N would confirm it.

### Full-length check: σ=√N, 20,000 steps, wd=0

Logs: `notes/diag/infonce_sigma45_s*_20k.log`. Seed 0 output: `notes/diag/infonce_sigma45.2548_N2048_s0_20k.json`. The laptop ran out of memory and stopped the batch, so seed 1 ended at 18,000 of 20,000 steps and seed 2 never started.

| Seed | Steps | Loss | R²(h→z) | Orthogonality error |
|---|---|---|---|---|
| 0 | 20,000 | 0.092 | 0.5414 | 635.1 |
| 1 | 18,000 (of 20,000) | 0.093 | 0.5416 | 634.4 |

The 2k-step trend holds at full length. With the kernel wide enough to train, InfoNCE's R² falls to about 0.54, below the 0.707 of the frozen random encoder. The two seeds agree within 2e-4.

## Table 1, N=4096 (wd=0)

Kaggle 2×T4, kernel `<kaggle-account>/lejepa-audit-n4096`, 7.06 h wall, all runs `ok`. Raw outputs are in `notes/kaggle_n4096/`. Batch 256 unless marked.

| Method | Seeds | Ours, in-sample | Paper | Ours, held-out |
|---|---|---|---|---|
| SIGReg | 5 | 0.766004 ± 1.9e-3 | ≈0.663 | 0.326439 |
| VICReg | 5 | 0.747807 ± 3.1e-3 | ≈0.652 | 0.275256 |
| InfoNCE (σ=1) | 3 | 0.782634 ± 7.7e-5 | 0.727111 ± 2e-5 | 0.376107 |
| SIGReg, batch 1024 (rescue †) | 3 | 0.999627 ± 1.8e-7 | 0.999449 | 0.998931 |

- **Qualitative claim reproduces.** At batch 256 all three methods fail, and batch 1024 restores SIGReg to above 0.999.
- **Failure values don't match the paper.** Ours are about 0.10 higher for SIGReg and VICReg, and 0.056 higher for InfoNCE. The InfoNCE values for N=2048 and N=4096 are nearly equal in the paper (0.7271) but differ in ours (0.707 vs 0.783). Because these values come from a random or frozen encoder, they depend on the init RNG and the probe, not on training.
- **InfoNCE is frozen again.** The loss is 0 and R² and orthogonality error are identical at every logged step.
- **SIGReg ends below its own init.** For seed 0, R² is 0.7824 at step 0 and 0.7667 at 20k, with a dip to 0.718. Training at batch 256 makes linear recovery slightly worse than the random encoder.
- **The failure numbers are mostly probe inflation.** At N=4096, p/n ≈ 0.41. Held-out R² is 0.28 to 0.38, so roughly half of the paper's "≈0.65" is the affine probe fitting noise. On held-out R², the frozen InfoNCE encoder (0.376) beats trained SIGReg (0.326) and VICReg (0.275).
- **The rescue is real.** The held-out R² is 0.9989, so batch 1024 truly fixes SIGReg.

## Status

- Done: N=2048 grid, InfoNCE saturation diagnosis, short σ ablation.
- Done: 20k-step σ=√N run, seed 0 complete, seed 1 at 18k steps.
- Done: N=4096 wd=0 cells and the batch-1024 rescue cell.
- Not run: the N=4096 wd=0.01 control and InfoNCE seeds 3–4 at N=4096. Both were cut for budget.
