**Verdict: verified, for the N=2048 rows of Table 1 and the N=4096 batch-1024 rescue cell.**

This is the public form of the corrected verdict box at the top of `notes/ckpt3_report.md` (lane repo). That box records the audit trail. Three independent checkers from three model families verified it, and their reports are in `paper_debate/verify/lejepa_{grok,codex,agy}.md`.

1. **The N=2048 rows and the rescue cell match an inferred comparison.** Our N=2048 rows use weight decay 0.01, the released `AdamW` default. The rescue cell was run at wd=0. All our runs used a fixed 10,000-point evaluation set. App. H.10 says the paper used 8N points for N>1250. We moved each paper value to 10,000 points with the p/n correction, and our means match these predictions essentially exactly (tables above, column "Ours − predicted").
   - This is an inferred comparison. We did not run the exact wd=0.01 / 8N setting.
   - The N=4096 batch-256 cells were run at wd=0 only, and the wd=0.01 control was not run. Those cells are therefore not part of the verified claim.
2. **The paper's documentation is inconsistent.** App. H.4 states weight decay 0 and 10,000 eval points, and H.5 also says 10,000. H.10 says 8N for N>1250, and the published numbers match wd=0.01. Following the H.4 table does not give Table 1. Our wd=0 columns show this.
3. **The released code lacks the high-N configuration.** `configs/scaling.yaml` stops at N=1024 and has no 8N evaluation rule.
4. **The tested wider kernel does not restore InfoNCE (one width only).** App. H.10 says per-dimension kernel tuning "would presumably restore performance". At σ=√N, N=2048, batch 256 and wd=0, InfoNCE trains (its loss falls), but linear recovery gets worse. Two horizons support this:
   - **20,000 steps** (our runs, InfoNCE σ ablation tab): in-sample R²(h→z) falls below the untrained encoder's value. Seed 1 ended early; see the table.
   - **500 updates** (a separate rerun by an independent checker, `paper_debate/verify/lejepa_codex.md`): held-out R² falls. Lower-learning-rate and fixed-scale controls show the same direction.

   Untested: other widths, longer low-LR training, normalized embeddings. This is evidence against the conjecture at one width, not a refutation of kernel tuning in general.
5. **Under our protocol, σ=1 InfoNCE at N=2048 has a zero objective gradient.** On the tested batches the loss and its gradient are exactly 0, in both FP32 and FP64. With wd=0, the parameters therefore stay at initialization, and the untrained probe recovers the trained run's score. With wd=0.01, decoupled weight decay still changes the weights, so the wd=0.01 score differs even though the loss is zero. The paper already describes this saturation (App. H.10 and the Table 8 caption), so this is a confirmation, not a new finding.

**Restricted.** Two observations hold only under our 10k-point protocol and say nothing about the paper's 8N numbers:
- At N=4096 batch 256, in-sample R² exceeds held-out R² by about p/n.
- At N=4096 batch 256, the held-out ranking is InfoNCE above SIGReg above VICReg.
