# LeJEPA checkpoint 4 report: builds

Both are built locally only. Nothing was published or pushed.

## Claims used
Only the verified verdict from the corrected box in `notes/ckpt3_report.md`, as listed in `lanes/CKPT4_LEJEPA.md`:
- Table 1 reproduces under wd=0.01 and an 8N eval set.
- Gaps (i)–(iii).
- C4 and C5 appear only in the verdict box itself, which the Space loads verbatim, and only with the "under our 10k-point protocol" label.
- C6 and C7 appear nowhere except as struck-through withdrawals inside that verbatim box.

## (A) Reproduction Space: `space/`
- **`app.py`** is a `gr.Blocks` page with six tabs:
  - Table 1 N=2048: paper value, p/n-corrected prediction, ours at wd=0.01 and wd=0, and held-out R².
  - N=4096 and the rescue cell.
  - The InfoNCE σ ablation, with a table and the 20k-step curve.
  - The verdict, loaded verbatim from `notes/ckpt3_report.md`.
  - A logs browser over all 109 log/JSON files, including the interrupted σ=√N seed-1 run.
  - Re-run instructions.
- **Data layer `results.py`.** Every number is loaded from `space/notes/`, a vendored copy of `notes/`. Paper values come from the new `notes/paper_table1.json`, which carries citations.
- **`run_table1.py`** is the one script. It wraps `repro/kaggle/run_audit.py`.
  - Default: CPU smoke run (N=2048, 10 steps, 3,000 eval points, 3 methods).
  - `--full` gives the full grid, and `--paper_settings` gives wd 0.01 with n=8N (not run by us).
  - It prints paper / predicted / ours at the end.
  - `RERUN.md` gives the measured T4 hours with source files.
- **README** has the HF front matter (Gradio 6.33.0), verdict and reason, gaps, contents, a trace-link placeholder, and the Takeaways placeholder.
- **`requirements.txt`** is pinned: gradio 6.33.0, torch 2.11.0, numpy 2.4.6, pyyaml 6.0.4, pandas 3.1.2.
- **`vendor.py`** copies repo code and notes into `space/` and `build/`. `vendor.py --check` verifies the copies byte for byte.

## (B) Build entry, best workflow app: `build/`
- **`gr.Workflow` (beta in 6.33.0).** I read the real API in the installed source before writing anything: `gradio/workflow.py` and `workflow_api.py`, plus the frontend's v1→v2 migration for `fn` operator fields.
  - The graph is schema v2, generated from the node signatures by `make_graph.py`, so it cannot drift from the code.
  - Server-side endpoints only exist for v2. That is why I did not use the v1 file that `bind=` auto-generates.
- **Seven nodes:** `make_world` → `train_sigreg` / `train_vicreg` / `train_infonce` (same init, same data stream, via `engine.train_and_evaluate`) → `probe_auditor`, `kernel_width` and `report`.
- **Five free inputs:** N, seed, steps, n_eval, sigma_mult. There are three markdown outputs, which form one API endpoint, `/three_objectives`.
- All math comes from `lejepa_id`, vendored in `build/lejepa_id/`. The nodes cache trained encoders by input hash.

## Verification
| Check | Result |
|---|---|
| `space/test_space.py` | Predicted vs ours from the loaded data: SIGReg +6.6e-7, VICReg +7.3e-7, InfoNCE +3.7e-5, rescue −9.0e-7, all within tolerance. Verdict box present, no failed runs. App launched and served the page, then stopped. |
| `space/run_table1.py` (default smoke) | **Correction:** the first run (34 + 24 + 22 s) actually used the laptop GPU, because `run.py` auto-selects CUDA. CPU-only rerun after review (`CUDA_VISIBLE_DEVICES=-1`, 2 threads): 3 runs, rc=0, 142.1 + 140.7 + 160.8 s, log shows `Device: cpu`. Exit 0. |
| `build/test_workflow.py` | Launches the `gr.Workflow` app and runs the whole graph through the auto-generated API with defaults (N=16, 150 steps). All three outputs pass their asserts in **26.4 s** with 2 threads on the laptop. At 200 steps it took 35.5 s. |
| `space/vendor.py --check` | All vendored files identical to their repo sources. |

## Not verified
- **Canvas UI.** The canvas was not opened in a browser. The server accepted the graph (it registered the v2 endpoint) and the API run works, but I have not seen the canvas render it.
- **Free Space speed.** The 2-vCPU timing is unmeasured. The workflow timings are from a laptop restricted to 2 threads.
- **Torch pin.** torch 2.11.0 is pinned as a PyPI wheel (locally we used the cu128 build). The Space will install the default Linux wheel.

## Review fixes (Codex review `paper_debate/verify/lejepa_ckpt4_codex.md`)
1. **Typed numbers removed.** `build/pipeline.py` no longer embeds the N=2048 gap figure or the paper's run settings in its output prose. The Space captions load run counts, seeds, steps, batch and eval size from the run JSONs (`results.run_meta`). The σ ablation takes its steps from the summary. The plot title takes σ from the data. The seed-1 σ=√N row is parsed from its log (it stopped at 18,000 steps).
2. **Public verdict.** New `notes/verdict_public.md`, derived from the corrected box:
   - The headline is narrowed to the N=2048 rows plus the N=4096 batch-1024 rescue, labelled as an inferred p/n comparison. It states that the wd=0.01/8N run was not done, that the rescue used wd=0, and that the batch-256 wd=0.01 control is absent.
   - C6/C7 are omitted.
   - The two horizons are labelled: in-sample over 20k steps, and held-out in the checker's 500-update rerun.
   - A zero objective gradient freezes parameters only with wd=0.
   - The Space shows this file. `ckpt3_report.md` is no longer vendored, so the audit trail stays in the lane repo only. The README headline and the app intro are narrowed the same way.
3. **Workflow wording.** It now says "zero objective gradient; parameters frozen only with wd=0", noting that the workflow itself trains with wd=0.01.
4. **Workflow input envelope.**
   - The nodes enforce: N even, 4–32; steps 20–200; n_eval from N+2 to 2048; sigma_mult 0.25–4.
   - `test_workflow.py` runs both default and slowest-allowed inputs cold on 2 threads and asserts each is under 60 s. Default (16, 0, 150, 64, 1.0) took **30.7 s**; slowest (32, 0, 200, 2048, 4.0) took **32.8 s**.
   - It also asserts that N=5 is rejected with an error.
5. **RERUN.md.** Smoke time is stated as machine-dependent:
   - about 7.4 min CPU on our laptop (2 threads);
   - 782 s on the checker's CPU;
   - about 80 s with the GPU visible.

   The CPU-only switch is documented as `CUDA_VISIBLE_DEVICES=-1`, because an empty value is dropped on Windows.

## Delta fixes (Codex delta check of 253cea8)
1. **Timing literals.** Every timing now carries its source file and machine.
   - `space/RERUN.md`:
     - CPU smoke: 443.6 s, the sum of `notes/timing/smoke_cpu_laptop_progress.jsonl` on the i7-12700H laptop, 2 threads. The per-run logs in `notes/timing/smoke_cpu_laptop_runs/` show `Device: cpu`.
     - Checker: 782.5 s on Codex's machine (its review §5).
     - Kaggle: `wall_hours` values from `entry_status.json`.
     - The "~80 s with GPU" line is dropped, because its log does not record the device.
   - `build/README.md` now points to `build/test_workflow_laptop.log` (also in `notes/timing/`) instead of quoting times. That rerun: default 34.5 s, slowest allowed 37.2 s, both under the 60 s budget. Odd N was rejected.
   - `notes/timing/` is vendored into the Space.
2. **wd attribution.** `space/app.py` and `notes/verdict_public.md` now assign wd=0.01 to the N=2048 rows only and state that the rescue was run at wd=0.
