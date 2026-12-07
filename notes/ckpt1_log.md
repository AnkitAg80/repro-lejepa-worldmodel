# Checkpoint 1 — command log (LeJEPA lane, builder: claude)

Date 2026-12-07. Repo at upstream `de7503f`. All commands from repo root unless noted (Git Bash, Windows 11, RTX 3050 Laptop 4 GB).

1. Read `lanes/COMMON.md`, `lanes/LEJEPA.md`, claim card `2605.26379` in `claims.jsonl`, `FINAL_PICKS.md`.
   Read `engine.py`, `run.py`, `metrics.py`, `losses.py`, `models.py`, `data.py`, `mixing.py`, `configs/scaling.yaml`.
   Confirmed all 4 known gaps in code: `AdamW(lr=lr)` (wd 0.01), same-set lstsq R², constant-then-cosine LR, dims stop at 1024.
2. `uv venv .venv --python 3.11`; `uv pip install --python .venv torch --index-url .../cu128` → torch 2.11.0+cu128;
   `uv pip install numpy scipy scikit-learn matplotlib pandas pyyaml`. `torch.cuda.is_available()` → True, RTX 3050 Laptop GPU.
   Added `.venv/` to `.gitignore`.
3. **Original code path, before any edits**: copied `scaling.yaml` to a temp yaml with `steps: 200`, `log_every: 100`, out `C:/tmp/lejepa_smoke/orig`;
   `python run.py --config <tmp> --N 64 --seed 0` → R²(h->z)=0.7302, orth=6.4418, loss=0.138138. 82 s wall (first CUDA run on this machine;
   later identical-size runs take 13–20 s, so most of it was one-time CUDA/cuSOLVER init).
   Note: Git Bash `/tmp` ≠ Windows `C:\tmp`; Python resolved the yaml path `/tmp/...` to `C:\tmp\...`.
4. Edits: `engine.py` (weight_decay arg), `metrics.py` (`heldout_r2`), `run.py` (CLI overrides, held-out eval, hparam tags, timing keys),
   `configs/table1.yaml`, `kaggle/bench_throughput.py`, `kaggle/run_audit.py`.
5. **Smoke grid** (`cd experiments`): for mode in lejepa whiten infonce, wd in 0.01 0:
   `run.py --config configs/table1.yaml --N 64 --seed 0 --mode $m --weight_decay $wd --steps 200 --log_every 100 --out ../notes/smoke_results`
   → all 6 rc=0, each JSON has `weight_decay`, `r2_hz`, `r2_hz_heldout`, `r2_zh`, `r2_zh_heldout`. Numbers in report.
6. **Regression check, default path after edits**: same temp yaml, out `C:/tmp/lejepa_smoke/new` →
   r2_hz 0.7301622033119202, r2_zh 0.7921496629714966, orth 6.441751956939697, loss 0.13813799619674683, **bit-identical** to step 3.
   Only new JSON keys: heldout_eval, num_eval, peak_mem_mb, wall_seconds, weight_decay.
7. **Throughput** `python kaggle/bench_throughput.py --N {64,256,512,1024} --steps 30` (all 3 modes), then N=2048 lejepa/whiten.
   ~0.035–0.045 s/step flat from N=64 to N=2048 (launch-bound). One N=512 run read 0.075–0.08 s/step and a re-run gave 0.034, so it was noise/contention.
   Peak VRAM: N=1024 ≤1.09 GB; N=2048 lejepa/whiten 1.19 GB.
8. **Limit breach (honest note)**: probes `--N 4096 --num_eval 2000` (lejepa, whiten) peaked at **2.54 GB** and `--N 2048 --modes infonce`
   at **2.19 GB**, over the 1.5 GB lane budget, each for <1 min. Probe `--N 4096 --batch_size 1024` printed no result (most likely OOM; not retried).
   No further runs above N=2048 lejepa/whiten locally.
9. `cd experiments && python test_heldout_r2.py` → `ok: noise in-sample R2=0.500 (p/n=0.5), held-out R2=-1.003`.
10. Driver: `python kaggle/run_audit.py --cell n2048 --modes lejepa --seeds 0 --steps 20 --log_every 10 --out notes/driver_smoke`.
    **Bug found**: relative `--out` was resolved inside the subprocess cwd (`experiments/`), so results went to `experiments/notes/...`
    and the re-run did not skip them. Fixed with `os.path.abspath`, deleted the stray dir, re-ran: 2 runs rc=0 (~35 s each),
    second launch printed `skip ... (done)` for both → resume works. `summary.json` written.
11. Wrote `readme_ckpt1.md`, `notes/ckpt1_report.md`; local commit on `main`.
