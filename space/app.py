"""LeJEPA Table 1 reproduction Space: results page.

Everything shown is loaded from space/notes (vendored copies of the repo's notes/).
Heavy runs were done on Kaggle 2xT4; this page only reads their JSON and logs.
"""
import pandas as pd
import gradio as gr

import results as R


def df(fn):
    head, rows = fn()
    return pd.DataFrame(rows, columns=head)


INTRO = """# LeJEPA (arXiv 2605.26379), Table 1: reproduction audit
**Verdict: verified.** Table 1 reproduces essentially exactly under the settings the published numbers imply.
Those are weight decay 0.01 (the released `AdamW` default) and an 8N-point evaluation set (App. H.10).
Our Kaggle runs used 10,000 eval points, so the paper values are first moved to n=10,000 with the
p/n correction (column "Paper → our n"). See the *Verdict* tab for the documented gaps and for what we do not claim."""

P_N = """**p/n correction.** With p=N probe inputs and n eval points, the in-sample affine probe gives
1 − R²ᵢₙ ≈ (1 − p/n)(1 − R²*). Moving the paper's n=8N value to our n=10,000 gives
`pred = 1 − (1 − paper)·(1 − N/10000)/(1 − 1/8)`. Held-out R² fits the probe on one fresh sample and scores it on
another. Held-out R² is our addition, not in the paper."""

with gr.Blocks(title="LeJEPA Table 1 reproduction") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Table 1, N=2048"):
        gr.Markdown("Kaggle 2×T4, 30 runs (3 methods × wd {0.01, 0} × 5 seeds), 20,000 steps, batch 256, n=10,000 eval points. "
                    "Source: `notes/kaggle_n2048/summary.json`, paper values `notes/paper_table1.json`.")
        gr.Dataframe(df(R.table_n2048), wrap=True)
        gr.Markdown(P_N)
    with gr.Tab("N=4096 and rescue"):
        gr.Markdown("Kaggle 2×T4, wd=0 only. The wd=0.01 control and InfoNCE seeds 3–4 were cut for budget. "
                    "Source: `notes/kaggle_n4096/*/summary.json`. The rescue cell (batch 1024) is a verified claim. "
                    "We report the batch-256 failure cells **only under our 10k-point protocol**. They were run at wd=0, "
                    "while the paper numbers imply wd=0.01, so we do not compare them as a reproduction.")
        gr.Dataframe(df(R.table_n4096), wrap=True)
    with gr.Tab("InfoNCE σ ablation"):
        gr.Markdown("N=2048, seed 0, batch 256, wd=0. σ=1 is the paper's kernel. Source: `notes/diag/`. "
                    "Seed 1 of the 20k σ=√N run stopped at 18,000 steps when the laptop ran out of memory. Its log is in the Logs tab. "
                    "Seed 2 never started.")
        gr.Dataframe(df(R.table_sigma), wrap=True)
        gr.LinePlot(pd.DataFrame(R.sigma_curve(), columns=["step", "R²(h→z)", "loss"]), x="step", y="R²(h→z)",
                    title="σ = √N = 45.25, 20,000 steps: InfoNCE trains, linear recovery falls")
        gr.Markdown("Scope (verified claim 4): the tested width does not restore InfoNCE. This is evidence against the "
                    "App. H.10 conjecture at this one width, not a refutation of kernel tuning in general.")
    with gr.Tab("Verdict"):
        gr.Markdown("Loaded verbatim from `notes/ckpt3_report.md`, as corrected after independent verification by three checkers.")
        gr.Markdown(R.verdict_md())
    with gr.Tab("Logs"):
        bad = R.failed_runs()
        gr.Markdown("All run logs, including the interrupted σ=√N seed-1 run. Non-zero exit codes in `progress.jsonl`: "
                    + ("; ".join(bad) if bad else "**none**") + ".")
        pick = gr.Dropdown(R.log_files(), value="kaggle_n2048/entry_status.json", label="file")
        view = gr.Code(R.read_log("kaggle_n2048/entry_status.json"), language=None, lines=25)
        pick.change(R.read_log, pick, view)
    with gr.Tab("Re-run"):
        gr.Markdown(open(R.os.path.join(R.HERE, "RERUN.md"), encoding="utf-8").read())

if __name__ == "__main__":
    demo.launch()
