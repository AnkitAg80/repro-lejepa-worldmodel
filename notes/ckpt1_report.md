# Checkpoint 1 report — LeJEPA (arXiv 2605.26379), Table 1 audit

## Status: code ready, smoke tests pass, Kaggle driver ready (not uploaded)

## What works (all run locally)
- Original code path runs on the venv (torch 2.11+cu128, RTX 3050). With no new flags the outputs are **bit-identical**
  to the pre-edit run (N=64, 200 steps: r2_hz 0.7301622, loss 0.1381380).
- `--weight_decay` (default 0.01 = released code; 0 = paper App. H.4). Printed at start and stored in the JSON.
- Held-out probe `r2_hz_heldout` / `r2_zh_heldout` next to the unchanged in-sample `r2_hz` / `r2_zh`.
  Fit on fresh sample A (10k), score on independent fresh sample B (10k). Self-check: on pure noise, in-sample R² = p/n exactly (0.500), held-out ≤ 0.
- `configs/table1.yaml`: N=2048 and N=4096 (bs 256) × {SIGReg=lejepa, VICReg=whiten, InfoNCE} × wd {0.01, 0} × 5 seeds,
  plus the dagger cell N=4096 bs 1024 SIGReg × 3 seeds.
- `kaggle/run_audit.py`: per-run resume (skips finished JSON), per-run logs, `progress.jsonl`, `summary.json` (mean/std over seeds).

## Smoke numbers (seed 0, short runs, NOT comparable to the paper)
| run | wd | R²(h→z) in-sample | R²(h→z) held-out | wall |
|---|---|---|---|---|
| N=64 lejepa, 200 steps | 0.01 | 0.730162 | 0.725794 | 17 s |
| N=64 lejepa | 0 | 0.729879 | 0.725506 | 17 s |
| N=64 whiten | 0.01 | 0.700949 | 0.695836 | 13 s |
| N=64 whiten | 0 | 0.700491 | 0.695369 | 13 s |
| N=64 infonce | 0.01 | 0.639574 | 0.634681 | 17 s |
| N=64 infonce | 0 | 0.639020 | 0.634117 | 20 s |
| N=2048 lejepa, 20 steps (driver) | 0.01 | 0.70861 | **0.53845** | 25 s |
| N=2048 lejepa, 20 steps (driver) | 0 | 0.70856 | **0.53838** | 23 s |

The in-sample vs held-out gap is already 0.17 at N=2048 for a weak encoder (p/n = 2049/10000 ≈ 0.2). At N=4096, p/n ≈ 0.41,
so the paper's "failure" values (~0.65–0.73) may include a large in-sample inflation. Near R²≈0.999 the inflation is about (1−R²)·p/n ≈ 2e-4,
which is larger than the reported seed SD (~8e-7). So even the "success" digits may move.

## Throughput (RTX 3050 Laptop, measured by `kaggle/bench_throughput.py`)
| N | mode | sec/step | sec/eval (10k pts) | peak VRAM |
|---|---|---|---|---|
| 1024 | all | 0.039–0.044 | ~1.0 | 0.58 GB (infonce 1.09) |
| 2048 | lejepa / whiten | 0.038 / 0.042 | 3.9 / 3.7 | 1.19 GB |
| 2048 | infonce | 0.070 | 3.2* | 2.19 GB |
| 4096 | lejepa / whiten | 0.096 / 0.112 | 32*  | 2.54 GB* |
(*num_eval=2000 probe, over the local 1.5 GB budget — see log step 8.) Step time is launch-bound up to N=2048.

Each run = 20001 steps + 49 in-loop evals (every 100 steps below 1000, then every 500) + final + held-out eval.

## Estimated T4 hours (assume T4 ≈ 3050 laptop speed; ±50%)
- **N=2048 grid (30 runs)**: lejepa/whiten ≈ 800 s train + 190 s eval ≈ 17 min; infonce ≈ 1400 + 160 s ≈ 26 min.
  Per (seed, wd) ≈ 60 min → **≈ 10 T4-h** (≈ 13 with margin). On Kaggle 2×T4, split seeds across GPUs → ≈ 5–6.5 h wall.
- **N=4096 bs 256 (30 runs)**: ≈ 2000 s train + 49×~35 s eval ≈ 65 min (lejepa/whiten), infonce ~100 min (guess, not measured)
  → **≈ 35–40 T4-h**. **N=4096 bs 1024 rescue (6 runs)**: ~4× step cost → **≈ 10–12 T4-h** (not measured, OOM locally).
  So N=4096 does not fit the plan's budget on T4. Use an A100/L4 (D2 plan), or cut it to wd=0 + 3 seeds.

## Deviations from paper / code
- Default stays wd=0.01 (code). The paper says 0. Both are in the grid.
- LR schedule not changed: constant for the first 50% of steps, then cosine (the "warmup" label is wrong in code docstring and paper table). Documented only.
- Held-out metric is new. The in-sample metric is unchanged and still reported.
- New JSON keys only. File names change only when `tag_hparams`/`--weight_decay`/`--batch_size` are used.
- K: for N>32, run.py uses K=1 (released behaviour). Table 1 high-N cells therefore have no best-of-K selection.

## Open risks
- T4 speed is assumed, not measured. Step time is launch-bound; Linux/T4 may be faster than Windows WDDM. Eval at N=4096 is costly (lstsq 10k×4097 + SVD).
- Cutting the in-loop eval (larger `--log_every`) would save ~30% at N=4096. It also changes RNG consumption (eval calls `ou_augment`),
  so training is no longer bit-identical to the released path. Only do it if needed, and record it.
- Seed SD in Table 1 (~1e-6) is below likely cross-hardware float noise. Do not expect to match it digit-for-digit.
- Resume works per run, not mid-run: a run killed at the Kaggle 12 h limit restarts from step 0 (each run is well under 1 h at N=2048).
- InfoNCE at N=4096 memory (B×B×N distance tensor + backward) is not measured. Should fit 16 GB.

## Checkpoint 2 should launch
1. Kaggle (2×T4): `python kaggle/run_audit.py --cell n2048 --seeds 0 1 2` with `CUDA_VISIBLE_DEVICES=0`, and `--seeds 3 4` on GPU 1,
   same `--out /kaggle/working/lejepa_audit/n2048`. Re-launch the same command after a timeout to resume.
2. Gate: compare `summary.json` ranking (lejepa ≈ whiten > infonce) under in-sample vs held-out and wd 0.01 vs 0.
3. N=4096 + rescue on A100/L4 (`--cell n4096`, `--cell n4096_rescue`), or the reduced wd=0/3-seed version on T4.

## Review fixes (grok review M1–M3, `paper_debate/reviews/lejepa_review.md`)
- **M1** `kaggle/run_audit.py`: a run is skipped only if its JSON parses and matches the expected `N`, `batch_size`, `weight_decay`, `seed`, `mode` and `steps`. Anything else is reported `stale` and re-run. Verified: a 20-step JSON is reported stale when the full 20000-step grid is planned.
- **M2** `experiments/run.py` `save_result` and the driver's `summary.json` both write to `<file>.tmp` and then `os.replace`. `summarize` lists unreadable files under `_unreadable` and keeps going. Verified with a truncated result (re-run) and a junk `.json` (flagged, no crash).
- **M3** the driver exits 1 if any child failed in this launch, and prints `n_seeds` and `steps` per group. Verified: a bogus mode gives rc=1 and exit=1.
- Deleted `notes/driver_smoke/` (20-step results with real N=2048 file names). Driver tests now write only under `C:/tmp/lejepa_drv`.
- Default path re-checked after the fixes: no key differs from the pre-edit JSON, and the in-loop `log` is identical.
- Not fixed (out of scope; noted in the review as Low): L1 `K: 3` has no effect at N>32. L2 the rescue cell is 6 runs (wd axis), and the paper's number is the `wd=0` half. L5 an empty `--modes/--wds/--seeds` list runs nothing.

## Conditions for the verdict (copied from grok's review)
- Quote the `wd=0` group for the paper. Keep `wd=0.01` as the released-code control. Do not pool them.
- Quote in-sample `r2_hz` for Table 1. Report held-out beside it. A held-out drop is not a miss of the table.
- Require `n_seeds` of 5 (3 for the dagger) in the `wd=0` groups, and `steps` of 20000 inside those JSON files. Ignore driver exit status.
- Use a fresh `--out`. Do not resume from `notes/driver_smoke`.
- Do not describe the run as best-of-3, and do not describe the learning-rate schedule as a warmup.
- N=4096 batch 256 is 30 runs and the builder's own estimate is about 35–40 T4-hours (`notes/ckpt1_report.md`). That estimate was not remeasured here. The N=64 smoke peak was 82 MB. Throughput, the 1.5 GB probes, and the T4-hour figures in the checkpoint-1 report stay builder-reported.
