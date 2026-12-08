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
| `space/run_table1.py` (default smoke, CPU) | 3 runs, rc=0, 34 + 24 + 22 s, comparison table printed. Exit 0. |
| `build/test_workflow.py` | Launches the `gr.Workflow` app and runs the whole graph through the auto-generated API with defaults (N=16, 150 steps). All three outputs pass their asserts in **26.4 s** with 2 threads on the laptop. At 200 steps it took 35.5 s. |
| `space/vendor.py --check` | All vendored files identical to their repo sources. |

## Not verified
- **Canvas UI.** The canvas was not opened in a browser. The server accepted the graph (it registered the v2 endpoint) and the API run works, but I have not seen the canvas render it.
- **Free Space speed.** The 2-vCPU timing is unmeasured. The 26 s figure is from a laptop restricted to 2 threads.
- **Torch pin.** torch 2.11.0 is pinned as a PyPI wheel (locally we used the cu128 build). The Space will install the default Linux wheel.
