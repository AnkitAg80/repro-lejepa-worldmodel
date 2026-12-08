"""Run one Table 1 cell end to end, then compare with the paper.

Wraps repro/kaggle/run_audit.py, which calls repro/experiments/run.py once per
(seed, weight decay, method) and writes results/*.json, logs/*.log and summary.json.

    python run_table1.py                          # SMOKE (default): CPU, N=2048, 10 steps,
                                                  #   3,000 eval points, seed 0, wd 0.01, 3 methods (~5 min)
    python run_table1.py --full --cell n2048      # full grid as in our audit: 30 runs, 20k steps, n=10,000 (GPU)
    python run_table1.py --full --cell n2048 --paper_settings   # what the paper numbers imply: wd 0.01, n = 8N
    python run_table1.py --full --cell n4096_rescue             # batch-1024 rescue cell

Measured cost of our full runs (Kaggle 2xT4, two drivers in parallel): see
notes/kaggle_n2048/entry_status.json and notes/kaggle_n4096/entry_status.json (wall_hours).
The smoke run only checks that the pipeline works. Its numbers are not comparable to Table 1.
"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import results as R

DRIVER = os.path.join(HERE, "repro", "kaggle", "run_audit.py")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell", default="n2048", choices=list(R.CELLS))
    p.add_argument("--full", action="store_true", help="full settings (20k steps, 5 seeds, both wd); needs a GPU")
    p.add_argument("--paper_settings", action="store_true", help="wd 0.01 and n = 8N eval points (App. H.10)")
    p.add_argument("--seeds", nargs="*", type=int)
    p.add_argument("--wds", nargs="*", type=float)
    p.add_argument("--modes", nargs="*")
    p.add_argument("--num_eval", type=int)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    N = R.CELLS[a.cell][1]
    args = ["--cell", a.cell]
    if not a.full:  # smoke defaults; explicit flags still win
        args += ["--steps", "10", "--log_every", "10"]
        a.seeds = a.seeds if a.seeds is not None else [0]
        a.wds = a.wds if a.wds is not None else [0.01]
        a.num_eval = a.num_eval or 3000
    if a.paper_settings:
        a.wds, a.num_eval = [0.01], 8 * N
    for flag, v in (("--seeds", a.seeds), ("--wds", a.wds), ("--modes", a.modes)):
        if v:
            args += [flag, *map(str, v)]
    if a.num_eval:
        args += ["--num_eval", str(a.num_eval)]
    out = os.path.abspath(a.out or os.path.join(HERE, "outputs", a.cell + ("" if a.full else "_smoke")))
    args += ["--out", out]
    print("mode:", "FULL" if a.full else "SMOKE (pipeline check only, not comparable to Table 1)")
    print("$ python", os.path.relpath(DRIVER, HERE), " ".join(args), flush=True)
    rc = subprocess.call([sys.executable, DRIVER, *args])

    summ_path = os.path.join(out, "summary.json")
    if os.path.exists(summ_path):
        summ, paper = json.load(open(summ_path)), R.paper()[a.cell]
        n = a.num_eval or 10000
        print(f"\nComparison (paper n=8N moved to our n={n} by the p/n correction):")
        print(f"{'group':22s} {'paper':>10s} {'predicted':>10s} {'ours':>10s} {'held-out':>10s} seeds steps")
        for g, v in sorted(summ.items()):
            if g.startswith("_"):
                continue
            m = g.split("_wd=")[0]
            pp = paper.get(m, {}).get("mean")
            pred = R.predict(pp, N, n, 8 * N) if pp is not None else float("nan")
            print(f"{g:22s} {pp if pp is not None else float('nan'):10.6f} {pred:10.6f} "
                  f"{v['r2_hz']['mean']:10.6f} {v.get('r2_hz_heldout', {}).get('mean', float('nan')):10.6f} "
                  f"{v['n_seeds']:5d} {v['steps']}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
