"""Table 1 audit grid driver (reproduction addition). Local file only — not uploaded.

Runs every (seed, weight_decay, mode) of one cell in configs/table1.yaml through
experiments/run.py, one subprocess per run. Resume = a run whose JSON already
exists is skipped, so re-launching after a Kaggle timeout continues the grid.
Seeds are the outer loop, so a partial grid still covers every (mode, wd).

    python kaggle/run_audit.py --cell n2048                       # full N=2048 grid
    python kaggle/run_audit.py --cell n2048 --steps 200 --dry_run # print commands only

Outputs under --out (default /kaggle/working/lejepa_audit/<cell>):
    results/*.json  per-run output of run.py (in-sample + held-out R², wd, timing)
    logs/*.log      per-run stdout/stderr
    progress.jsonl  one line per finished/failed run
    summary.json    mean/std over seeds per (mode, wd)
"""
import argparse, json, os, statistics, subprocess, sys, time
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")
CFG = os.path.join(EXP, "configs", "table1.yaml")
KEYS = ["r2_hz", "r2_hz_heldout", "r2_zh", "r2_zh_heldout", "orth_err",
        "procrustes_mse", "final_loss", "wall_seconds", "peak_mem_mb"]


def run_name(N, mode, bs, wd, seed):  # must match run.py naming with tag_hparams
    return f"N={N}_{mode}_bs={bs}_wd={wd:g}_seed={seed}"


def summarize(res_dir, out_path):
    groups = {}
    for f in sorted(os.listdir(res_dir)):
        if f.endswith(".json"):
            r = json.load(open(os.path.join(res_dir, f)))
            groups.setdefault(f"{r['mode']}_wd={r['weight_decay']:g}", []).append(r)
    summary = {}
    for g, rs in groups.items():
        summary[g] = {"n_seeds": len(rs), "seeds": [r["seed"] for r in rs]}
        for k in KEYS:
            v = [r[k] for r in rs if r.get(k) is not None]
            if v:
                summary[g][k] = {"mean": statistics.mean(v),
                                 "std": statistics.stdev(v) if len(v) > 1 else 0.0}
    json.dump(summary, open(out_path, "w"), indent=2)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cell", default="n2048")
    p.add_argument("--out", default=None)
    p.add_argument("--steps", type=int, default=None, help="Override (smoke only)")
    p.add_argument("--log_every", type=int, default=None)
    p.add_argument("--modes", nargs="*", default=None)
    p.add_argument("--wds", nargs="*", type=float, default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()

    grid = yaml.safe_load(open(CFG))["grid"]
    cell = grid["cells"][a.cell]
    N, bs = cell["N"], cell["batch_size"]
    modes = a.modes or cell.get("modes", grid["modes"])
    wds = a.wds if a.wds is not None else cell.get("weight_decays", grid["weight_decays"])
    seeds = a.seeds if a.seeds is not None else cell.get("seeds", grid["seeds"])

    out = os.path.abspath(a.out or f"/kaggle/working/lejepa_audit/{a.cell}")  # subprocess cwd differs
    res_dir, log_dir = os.path.join(out, "results"), os.path.join(out, "logs")
    os.makedirs(res_dir, exist_ok=True); os.makedirs(log_dir, exist_ok=True)
    progress = os.path.join(out, "progress.jsonl")

    jobs = [(s, wd, m) for s in seeds for wd in wds for m in modes]
    print(f"cell={a.cell} N={N} bs={bs} jobs={len(jobs)} out={out}", flush=True)
    for i, (seed, wd, mode) in enumerate(jobs):
        name = run_name(N, mode, bs, wd, seed)
        if os.path.exists(os.path.join(res_dir, name + ".json")):
            print(f"[{i+1}/{len(jobs)}] skip {name} (done)", flush=True)
            continue
        cmd = [sys.executable, "run.py", "--config", CFG, "--N", str(N), "--seed", str(seed),
               "--mode", mode, "--weight_decay", str(wd), "--batch_size", str(bs),
               "--out", res_dir]
        if a.steps is not None:
            cmd += ["--steps", str(a.steps)]
        if a.log_every is not None:
            cmd += ["--log_every", str(a.log_every)]
        print(f"[{i+1}/{len(jobs)}] run {name}", flush=True)
        if a.dry_run:
            print("   ", " ".join(cmd)); continue
        t = time.time()
        with open(os.path.join(log_dir, name + ".log"), "w") as lf:
            rc = subprocess.call(cmd, cwd=EXP, stdout=lf, stderr=subprocess.STDOUT)
        rec = {"name": name, "rc": rc, "seconds": round(time.time() - t, 1)}
        with open(progress, "a") as pf:
            pf.write(json.dumps(rec) + "\n")
        print(f"    rc={rc} {rec['seconds']}s", flush=True)

    if not a.dry_run:
        print(json.dumps(summarize(res_dir, os.path.join(out, "summary.json")), indent=1))


if __name__ == "__main__":
    main()
