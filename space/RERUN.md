## Re-running the experiment

One script runs a Table 1 cell end to end: `run_table1.py`. It calls `repro/kaggle/run_audit.py`, which runs `repro/experiments/run.py` once per (seed, weight decay, method).

| Command | What it runs | Where |
|---|---|---|
| `python run_table1.py` | **Smoke (default).** N=2048, 3 methods, seed 0, wd 0.01, 10 steps, 3,000 eval points. This checks the pipeline only. Its numbers are not comparable to Table 1. | CPU; wall time is machine-dependent (see below) |
| `python run_table1.py --full --cell n2048` | Our audit grid: 3 methods × wd {0.01, 0} × 5 seeds, 20,000 steps, batch 256, 10,000 eval points | GPU |
| `python run_table1.py --full --cell n2048 --paper_settings` | What the paper's numbers imply: wd 0.01, 8N = 16,384 eval points (App. H.10). **We did not run this.** Our verdict uses the p/n correction instead. | GPU |
| `python run_table1.py --full --cell n4096` | N=4096 batch 256 (failure cells) | GPU |
| `python run_table1.py --full --cell n4096_rescue` | N=4096 batch 1024, SIGReg (Table 1 †) | GPU |

**CPU-only runs.** `run.py` uses CUDA whenever a GPU is visible. To force the CPU on a GPU machine, hide the GPU:
`CUDA_VISIBLE_DEVICES=-1 python run_table1.py`. Use `-1` rather than an empty value: Windows drops empty environment variables, so `''` leaves the GPU visible. Each N=2048 run still builds 2048-wide models and probes 3,000 points, so smoke wall time depends heavily on the machine. Measured times for the default smoke:
- about 7.4 min CPU-only on our laptop, two threads (`notes/ckpt4_report.md`);
- 782 s on an independent checker's CPU, two threads (`paper_debate/verify/lejepa_ckpt4_codex.md`, section 5);
- about 80 s when the laptop's RTX 3050 GPU was visible.

**Measured cost of our runs** (Kaggle 2×T4, two drivers in parallel, `wall_hours` in the status files):
- N=2048 grid, 30 runs: 2.77 h wall, about 5.5 T4-hours (`notes/kaggle_n2048/entry_status.json`).
- N=4096 batch 256 (wd=0) plus rescue: 7.06 h wall, about 14 T4-hours (`notes/kaggle_n4096/entry_status.json`).

The Kaggle entry script we used is `repro/kaggle/entry.py`.

**Scale-downs and omissions (declared):**
- Eval set: 10,000 points instead of the paper's 8N for N>1250. The paper values are moved to n=10,000 with the p/n correction before comparing.
- N=4096: wd=0 only. The wd=0.01 control and InfoNCE seeds 3–4 were not run.
- σ ablation: one seed at full length. Seed 1 stopped at 18,000/20,000 steps (out of memory) and seed 2 never ran.
- Hardware: T4 (fp32), PyTorch 2.11. The paper used other hardware, so the last digits can differ.
