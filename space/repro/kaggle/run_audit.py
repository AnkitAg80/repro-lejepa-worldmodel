"""Table 1 audit grid driver (reproduction addition). Local file only — not uploaded.

Runs every (seed, weight_decay, mode) of one cell in configs/table1.yaml through
experiments/run.py, one subprocess per run. Resume = a run is skipped only if its
JSON parses and matches the expected N, batch, wd, seed, mode and steps; anything
else (missing, partial, smoke-length) is re-run. Exit status is 1 if any child
failed in this launch. Re-launching after a Kaggle timeout continues the grid.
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


def load_json(path):
    """Parsed dict, or None if missing/partial/unreadable."""
    try:
        with open(path) as f:
            r = json.load(f)
        return r if isinstance(r, dict) else None
    except (OSError, ValueError):
        return None


def atomic_json(obj, path):
    tmp = f"{path}.{os.getpid()}.tmp"  # unique: two drivers may share one --out
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def is_done(r, **want):
    return r is not None and all(r.get(k) == v for k, v in want.items())


def summarize(res_dir, out_path):
    groups, bad = {}, []
    for f in sorted(os.listdir(res_dir)):
        if f.endswith(".json"):
            r = load_json(os.path.join(res_dir, f))
            if r is None or "mode" not in r or "weight_decay" not in r:
                bad.append(f); continue
            groups.setdefault(f"{r['mode']}_wd={r['weight_decay']:g}", []).append(r)
    summary = {"_unreadable": bad} if bad else {}
    for g, rs in groups.items():
        summary[g] = {"n_seeds": len(rs), "seeds": [r["seed"] for r in rs],
                      "steps": sorted({r.get("steps") for r in rs}, key=str)}
        for k in KEYS:
            v = [r[k] for r in rs if r.get(k) is not None]
            if v:
                summary[g][k] = {"mean": statistics.mean(v),
                                 "std": statistics.stdev(v) if len(v) > 1 else 0.0}
    atomic_json(summary, out_path)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cell", default="n2048")
    p.add_argument("--out", default=None)
    p.add_argument("--steps", type=int, default=None, help="Override (smoke only)")
    p.add_argument("--log_every", type=int, default=None)
    p.add_argument("--num_eval", type=int, default=None, help="Override (smoke only)")
    p.add_argument("--modes", nargs="*", default=None)
    p.add_argument("--wds", nargs="*", type=float, default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()

    cfg = yaml.safe_load(open(CFG))
    grid = cfg["grid"]
    steps = a.steps if a.steps is not None else cfg["steps"]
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
    failed = []
    for i, (seed, wd, mode) in enumerate(jobs):
        name = run_name(N, mode, bs, wd, seed)
        path = os.path.join(res_dir, name + ".json")
        r = load_json(path)
        if is_done(r, N=N, batch_size=bs, weight_decay=wd, seed=seed, mode=mode, steps=steps):
            print(f"[{i+1}/{len(jobs)}] skip {name} (done, steps={steps})", flush=True)
            continue
        if os.path.exists(path):
            why = "unreadable" if r is None else f"steps={r.get('steps')} != {steps} or id mismatch"
            print(f"[{i+1}/{len(jobs)}] stale {name} ({why}); re-running", flush=True)
        cmd = [sys.executable, "run.py", "--config", CFG, "--N", str(N), "--seed", str(seed),
               "--mode", mode, "--weight_decay", str(wd), "--batch_size", str(bs),
               "--out", res_dir]
        if a.steps is not None:
            cmd += ["--steps", str(a.steps)]
        if a.log_every is not None:
            cmd += ["--log_every", str(a.log_every)]
        if a.num_eval is not None:
            cmd += ["--num_eval", str(a.num_eval)]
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
        if rc != 0:
            failed.append(name)

    if not a.dry_run:
        summary = summarize(res_dir, os.path.join(out, "summary.json"))
        print(json.dumps(summary, indent=1))
        for g, v in summary.items():
            if g != "_unreadable":
                print(f"group {g}: n_seeds={v['n_seeds']} steps={v['steps']}")
        if summary.get("_unreadable"):
            print(f"UNREADABLE result files: {summary['_unreadable']}")
    if failed:
        print(f"FAILED {len(failed)} run(s): {failed}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
