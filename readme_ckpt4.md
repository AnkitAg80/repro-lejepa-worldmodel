# Checkpoint 4: reproduction Space and workflow build

## What changed
1. **`space/`: reproduction Space** (Gradio 6.33.0, CPU, reads committed results only).
   - `app.py` is the results page:
     - Table 1 N=2048 with the paper value, the p/n prediction, ours at wd=0.01 and wd=0, and held-out R²;
     - N=4096 and the rescue cell;
     - the σ ablation;
     - the verdict (loaded verbatim);
     - a logs browser;
     - re-run instructions.
   - `results.py` loads every number from `space/notes/` (JSON) and computes the p/n prediction.
   - `run_table1.py` is the one script that runs a cell end to end. Its default is a CPU smoke run; `--full` and `--paper_settings` give the full settings.
   - `README.md`, `RERUN.md` (T4 hours, scale-downs) and `requirements.txt` (pinned).
   - `test_space.py` is the check.
   - `vendor.py` (`--check`) copies the repo code into `repro/`, the notes into `notes/`, and `lejepa_id` into `build/`.
2. **`build/`: `gr.Workflow` build entry** (best workflow app).
   - `pipeline.py` holds seven node functions on top of `lejepa_id`.
   - `make_graph.py` generates the schema-v2 `workflow.json`.
   - `app.py` is `gr.Workflow(graph=..., bind=NODES)`.
   - `test_workflow.py` is the end-to-end API check.
   - `README.md`, `requirements.txt`.
3. **`notes/paper_table1.json`** holds the paper's Table 1 and Table 9 values with source citations. They are the only hand-entered numbers, and the apps load them from here.
4. **`notes/ckpt4_report.md`** is the checkpoint report.

## Where
`space/`, `build/`, `notes/paper_table1.json`, `notes/ckpt4_report.md`. No changes to the experiment code (`experiments/`, `kaggle/`).

## How it helps
- **Judges can re-run.** One script, a pinned environment, and an honest list of scale-downs and costs. The smoke run finishes in minutes on CPU.
- **Numbers trace to files.** Every number on the page traces to a committed JSON, so no number was retyped. `test_space.py` asserts the verified matches straight from that data.
- **The workflow audits the measurement.** It shows the mechanisms behind the verdict: the three objectives side by side, probe inflation versus eval-set size (why 8N vs 10k matters), and InfoNCE kernel saturation. It runs in about 26 s through its API at the default settings.
