---
title: LeJEPA Table 1 reproduction
emoji: 📐
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# LeJEPA (arXiv 2605.26379), Table 1: reproduction

**Verdict: verified, for the N=2048 rows of Table 1 and the N=4096 batch-1024 rescue cell.** These are the linear identifiability R²(h→z) values for SIGReg, VICReg and InfoNCE. They match under the settings the published numbers imply: weight decay 0.01 (the released `AdamW` default) and an 8N-point evaluation set (App. H.10). The comparison is **inferred**: we did not run the exact wd=0.01 / 8N setting. Instead, we moved the paper values to our eval-set size with the p/n correction. The N=4096 batch-256 cells are not part of the claim, because they were run at wd=0 only and the wd=0.01 control was not run.

**Reason.** We ran the authors' code on Kaggle 2×T4 with a 10,000-point eval set. We moved each paper value to n=10,000 with the p/n correction 1 − R²ᵢₙ ≈ (1 − p/n)(1 − R²*). Our means then match these predictions essentially exactly. That holds for the wd=0.01 means of SIGReg, VICReg and InfoNCE at N=2048, and for the batch-1024 rescue at N=4096, which was run at wd=0. The app's "Ours − predicted" column shows each difference. The app's first two tabs show the paper value, the prediction and ours side by side, all loaded from `notes/`.

**Documented gaps.**
1. The paper's own settings disagree. App. H.4 says weight decay 0 and 10,000 eval points, while App. H.10 says 8N points. Following the H.4 table does not give Table 1. The wd=0 columns show this.
2. The released `configs/scaling.yaml` stops at N=1024 and has no 8N rule.
3. With σ=√N at N=2048, InfoNCE trains but R² falls: in-sample over our 20,000-step runs, and held-out in a separate 500-update rerun by an independent checker. This counts against the App. H.10 conjecture that kernel tuning "would presumably restore" InfoNCE, but only for that one width.

The *Verdict* tab gives the public verdict (`notes/verdict_public.md`), derived from the corrected verdict that three independent checkers verified. It lists the scope, the two evidence horizons for item 3, and what holds only under our 10k-point protocol.

## Contents
- `app.py`: results page (Table 1 N=2048; N=4096 and rescue; σ ablation; verdict; logs browser). It reads `notes/` only and is designed for a free CPU Space.
- `run_table1.py`: **the one script** that runs a cell end to end. Its default is a CPU smoke run; flags give the full settings. See `RERUN.md` for commands, measured T4 hours and declared scale-downs.
- `repro/`: the code that produced the numbers. That is the authors' `lejepa_id` and `run.py` plus our audit additions: the weight-decay flag, the held-out probe, the grid driver and the Kaggle entry.
- `notes/`: every result JSON, summary and log, including the interrupted run. The paper values with citations are in `notes/paper_table1.json`.
- `requirements.txt`: pinned environment (Python 3.11).

Vendored copies come from the lane repo via `python vendor.py`, and `python vendor.py --check` verifies them.

## Agent trace
Agent trace dataset: [https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/lejepa-agent-trace](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/lejepa-agent-trace)

## Takeaways (written by the human participant)
_To be written by the human participant._
