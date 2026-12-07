# Checkpoint 1 changes — LeJEPA Table 1 audit

All changes are opt-in. With no new flags/configs, `run.py` behaves exactly like upstream
`de7503f` (same optimizer, same metrics, same file names). Only new output keys are added to the JSON
(`weight_decay`, `heldout_eval`, `num_eval`, `wall_seconds`, `peak_mem_mb`).

| # | WHAT | WHERE | HOW it helps |
|---|------|-------|--------------|
| 1 | `weight_decay` argument (default 0.01 = torch AdamW default = released code) | `experiments/lejepa_id/engine.py` (`train_and_evaluate`), `experiments/run.py` (`--weight_decay`, spec key, JSON key, printed at start) | Lets us run the paper's stated wd=0 (App. H.4) next to the code's 0.01 and see whether the gap matters. |
| 2 | Held-out probe R² (`r2_hz_heldout`, `r2_zh_heldout`) | `experiments/lejepa_id/metrics.py` (`heldout_r2`), `experiments/run.py` (`--heldout` / config `heldout_eval`) | The original `r2_*` fits and scores lstsq on the same 10k points (in-sample; inflation grows like p/n, ~0.2 at N=2048, ~0.4 at N=4096). New metric fits on one fresh 10k sample, scores on an independent one. Computed after training and after the original metrics, so original numbers are untouched. |
| 3 | Generic CLI overrides `--batch_size --steps --log_every --num_eval --out` | `experiments/run.py` | Smoke tests and the N=4096 batch-1024 rescue without editing configs. Default `None` = config value. |
| 4 | File-name tags `_bs=<B>_wd=<wd>` | `experiments/run.py` (only when config `tag_hparams: true` or `--weight_decay/--batch_size` given) | wd/batch variants never overwrite each other; original names unchanged otherwise. |
| 5 | Table 1 config with N=2048, 4096 (+ batch-1024 SIGReg rescue) and wd ∈ {0.01, 0} | `experiments/configs/table1.yaml` | One source of truth for the audit grid; copies all App. H.4 hyperparameters from `scaling.yaml`. |
| 6 | Grid driver with resume | `kaggle/run_audit.py` | Runs one cell (`n2048`, `n4096`, `n4096_rescue`) as subprocesses. Skips a run only if its JSON parses and matches N/bs/wd/seed/mode/steps (review M1). Writes `summary.json` atomically and flags unreadable files (M2). Exits 1 if any child failed and prints `n_seeds` per group (M3). Writes logs and `progress.jsonl` to `/kaggle/working`. |
| 6b | Atomic result JSON | `experiments/run.py` `save_result` (tmp + `os.replace`) | A kill during the dump never leaves a partial file that looks finished (review M2). Content is unchanged. |
| 7 | Throughput benchmark | `kaggle/bench_throughput.py` | Measures train sec/step, eval cost, peak memory per method → T4-hour estimates. |
| 7b | Held-out probe self-check | `experiments/test_heldout_r2.py` | Shows in-sample R² on pure noise = p/n, held-out ≤ 0. Fails if `heldout_r2` breaks. |
| 8 | Notes | `notes/ckpt1_log.md`, `notes/ckpt1_report.md`, `notes/smoke_results/` | Agent trace + report for checkpoint 1. |
| 9 | `.venv/` ignored | `.gitignore` | Local venv not committed. |

Not changed (documented only): the LR schedule (constant for first 50% of steps, cosine after, despite
the "warmup" label) — it is the released behaviour and the paper's Table 1 numbers came from it.
