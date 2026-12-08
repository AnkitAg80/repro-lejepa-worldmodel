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


def ls(xs):
    return ", ".join(map(str, xs))


M2, M4, MR = R.run_meta("n2048"), R.run_meta("n4096"), R.run_meta("n4096_rescue")
SIG, CURVE = R.sigma_curve()

INTRO = """# LeJEPA (arXiv 2605.26379), Table 1: reproduction audit
**Verdict: verified, for the N=2048 rows of Table 1 and the N=4096 batch-1024 rescue cell.**
Our N=2048 rows used the released weight decay 0.01. The rescue cell was run at wd=0. All our runs used a fixed 10,000-point eval set, while the paper used 8N eval points (App. H.10).
We move each paper value to our eval-set size with the p/n correction (column "Paper → our n") and compare.
That makes this an **inferred comparison**: the exact wd=0.01 / 8N run was not performed.
The *Verdict* tab lists the scope, the documented gaps, and what we do not claim."""

P_N = """**p/n correction.** With p=N probe inputs and n eval points, the in-sample affine probe gives
1 − R²ᵢₙ ≈ (1 − p/n)(1 − R²*). Moving the paper's n=8N value to our n gives
`pred = 1 − (1 − paper)·(1 − N/n)/(1 − N/(8N))`. Held-out R² fits the probe on one fresh sample and scores it on
another. Held-out R² is our addition, not in the paper."""

with gr.Blocks(title="LeJEPA Table 1 reproduction") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Table 1, N=2048"):
        gr.Markdown(f"Kaggle 2×T4, {M2['runs']} runs: methods {ls(M2['modes'])} × wd {ls(M2['wds'])} × seeds "
                    f"{ls(M2['seeds'][M2['modes'][0]])}. {ls(M2['steps'])} steps, batch {ls(M2['batch'])}, "
                    f"n = {ls(M2['num_eval'])} eval points. Source: `notes/kaggle_n2048/`, paper values "
                    "`notes/paper_table1.json`.")
        gr.Dataframe(df(R.table_n2048), wrap=True)
        gr.Markdown(P_N)
    with gr.Tab("N=4096 and rescue"):
        gr.Markdown(f"Kaggle 2×T4, wd {ls(M4['wds'] + MR['wds'])} only. Seeds per method at batch 256: "
                    + "; ".join(f"{m} {ls(v)}" for m, v in M4["seeds"].items())
                    + f". Rescue (batch {ls(MR['batch'])}): seeds {ls(MR['seeds']['lejepa'])}. "
                    "Source: `notes/kaggle_n4096/`. The rescue row belongs to the verified claim, as an inferred "
                    "comparison run at wd=0. We report the batch-256 rows **only under our fixed-eval-set protocol**. "
                    "They were run at wd=0, while the paper numbers imply wd=0.01, and the wd=0.01 control was not run, "
                    "so they are not a reproduction.")
        gr.Dataframe(df(R.table_n4096), wrap=True)
    with gr.Tab("InfoNCE σ ablation"):
        gr.Markdown("N=2048, wd=0. σ=1 is the paper's kernel. Source: `notes/diag/`. All R² values here are "
                    "**in-sample** at the run lengths shown. The held-out drop cited in the Verdict tab comes from a "
                    "separate, shorter rerun by an independent checker.")
        gr.Dataframe(df(R.table_sigma), wrap=True)
        gr.LinePlot(pd.DataFrame(CURVE, columns=["step", "R²(h→z)", "loss"]), x="step", y="R²(h→z)",
                    title=f"σ = {SIG:g}, seed 0: InfoNCE trains, in-sample linear recovery falls")
        gr.Markdown("Scope (verified claim 4): the tested width does not restore InfoNCE. This is evidence against the "
                    "App. H.10 conjecture at this one width, not a refutation of kernel tuning in general.")
    with gr.Tab("Verdict"):
        gr.Markdown(R.verdict_md())
    with gr.Tab("Logs"):
        bad = R.failed_runs()
        gr.Markdown("All run logs, including the σ=√N seed-1 run that stopped early. Non-zero exit codes in "
                    "`progress.jsonl`: " + ("; ".join(bad) if bad else "**none**") + ".")
        pick = gr.Dropdown(R.log_files(), value="kaggle_n2048/entry_status.json", label="file")
        view = gr.Code(R.read_log("kaggle_n2048/entry_status.json"), language=None, lines=25)
        pick.change(R.read_log, pick, view)
    with gr.Tab("Re-run"):
        gr.Markdown(open(R.os.path.join(R.HERE, "RERUN.md"), encoding="utf-8").read())

if __name__ == "__main__":
    demo.launch()
