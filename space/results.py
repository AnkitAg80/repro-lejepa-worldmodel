"""Load the committed results (space/notes, vendored from the repo's notes/) and build
the tables shown by app.py. Nothing here is typed by hand: every number comes from a
JSON file, and the p/n prediction is computed from the paper values in
notes/paper_table1.json.

    python results.py   # print all tables (self-check)
"""
import ast, glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
NOTES = os.path.join(HERE, "notes")
CELLS = {  # cell -> (summary.json dir, N)
    "n2048": ("kaggle_n2048", 2048),
    "n4096": ("kaggle_n4096/n4096", 4096),
    "n4096_rescue": ("kaggle_n4096/n4096_rescue", 4096),
}
NAMES = {"lejepa": "SIGReg (LeJEPA)", "whiten": "VICReg", "infonce": "InfoNCE (σ=1)"}
# Cells in the published verdict (notes/verdict_public.md): (cell, method) -> (our setting
# compared, bound on |ours - p/n-corrected paper| that test_space.py enforces).
VERIFIED = {("n2048", "lejepa"): ("wd=0.01", 2e-6), ("n2048", "whiten"): ("wd=0.01", 2e-6),
            ("n2048", "infonce"): ("wd=0.01", 1e-4), ("n4096_rescue", "lejepa"): ("wd=0", 2e-6)}


def _json(rel):
    with open(os.path.join(NOTES, rel), encoding="utf-8") as f:
        return json.load(f)


def paper():
    return _json("paper_table1.json")


def summary(cell):
    return _json(f"{CELLS[cell][0]}/summary.json")


def num_eval(cell):
    """Eval-set size actually used, read from the run JSONs (all runs of a cell agree)."""
    vals = {_json(os.path.relpath(p, NOTES))["num_eval"]
            for p in glob.glob(os.path.join(NOTES, CELLS[cell][0], "results", "*.json"))}
    assert len(vals) == 1, vals
    return vals.pop()


def predict(paper_r2, N, n_ours, n_paper):
    """Paper value moved from its eval-set size to ours, assuming 1 - R²_in ≈ (1 - p/n)(1 - R²*)
    with p = N (paper_debate/verify/lejepa_agy.md)."""
    return 1 - (1 - paper_r2) * (1 - N / n_ours) / (1 - N / n_paper)


def _ms(g, key):
    return g[key]["mean"], g[key]["std"]


def table_n2048():
    p, s, N = paper()["n2048"], summary("n2048"), 2048
    n = num_eval("n2048")
    head = ["Method", "Paper (n=8N)", f"Paper → our n={n}", "Ours wd=0.01", "Ours − predicted",
            "Ours wd=0", "Held-out wd=0.01", "Held-out wd=0", "Seeds"]
    rows = []
    for m in ("lejepa", "whiten", "infonce"):
        pr = predict(p[m]["mean"], N, n, 8 * N)
        a, b = s[f"{m}_wd=0.01"], s[f"{m}_wd=0"]
        rows.append([NAMES[m], f"{p[m]['mean']:.6f} ± {p[m]['std']:.1e}", f"{pr:.6f}",
                     "%.6f ± %.1e" % _ms(a, "r2_hz"), f"{a['r2_hz']['mean'] - pr:+.1e}",
                     "%.6f ± %.1e" % _ms(b, "r2_hz"), f"{a['r2_hz_heldout']['mean']:.6f}",
                     f"{b['r2_hz_heldout']['mean']:.6f}", f"{a['n_seeds']} / {b['n_seeds']}"])
    return head, rows


def table_n4096():
    p = paper()
    head = ["Cell", "Method", "Paper (n=8N)", "Paper → our n", "Ours wd=0", "Held-out wd=0", "Seeds", "Note"]
    rows = []
    for cell, label in (("n4096", "batch 256"), ("n4096_rescue", "batch 1024 (rescue †)")):
        s, n, N = summary(cell), num_eval(cell), 4096
        for m in ("lejepa", "whiten", "infonce"):
            g = s.get(f"{m}_wd=0")
            if g is None:
                continue
            pp = p[cell][m]
            note = ("verified (inferred comparison via p/n; run at wd=0)" if cell == "n4096_rescue" else
                    "failure cell; numbers only valid under our 10k-point protocol, wd=0 (wd=0.01 not run)")
            rows.append([label, NAMES[m], f"{pp['mean']} ± {pp['std']:.0e}",
                         f"{predict(pp['mean'], N, n, 8 * N):.6f}", "%.6f ± %.1e" % _ms(g, "r2_hz"),
                         f"{g['r2_hz_heldout']['mean']:.6f}", g["n_seeds"], note])
    return head, rows


def run_meta(cell):
    """Run settings read from a cell's per-run JSONs (for page captions)."""
    rs = [_json(os.path.relpath(p, NOTES))
          for p in sorted(glob.glob(os.path.join(NOTES, CELLS[cell][0], "results", "*.json")))]
    seeds = {}
    for r in rs:
        seeds.setdefault(r["mode"], set()).add(r["seed"])
    return {"runs": len(rs), "N": rs[0]["N"], "modes": sorted({r["mode"] for r in rs}),
            "wds": sorted({r["weight_decay"] for r in rs}, reverse=True),
            "steps": sorted({r["steps"] for r in rs}), "batch": sorted({r["batch_size"] for r in rs}),
            "num_eval": sorted({r["num_eval"] for r in rs}),
            "seeds": {m: sorted(v) for m, v in seeds.items()}}


def _diag_log(rel):
    """notes/diag/*.log: a JSON header (init stats) followed by one dict per logged step."""
    text = open(os.path.join(NOTES, rel), encoding="utf-8").read()
    head, end = json.JSONDecoder().raw_decode(text)
    curve = [ast.literal_eval(l) for l in text[end:].splitlines() if l.strip()]
    return head, curve


def sigma_runs():
    """InfoNCE kernel-width ablation at N=2048, wd=0 (notes/diag)."""
    out = []
    init, s = _json("diag/infonce_init_N2048_s0.json"), summary("n2048")["infonce_wd=0"]
    out.append({"sigma": init["sigma"], "seed": "start: 0; end: " + ",".join(map(str, s["seeds"])),
                "steps": s["steps"][0], "grad0": init["init_batch"]["grad_norm"],
                "gap0": init["init_batch"]["logit_gap"], "loss": (init["init_batch"]["loss"], s["final_loss"]["mean"]),
                "r2": (init["init_r2_hz"], s["r2_hz"]["mean"]), "curve": None,
                "source": "start: diag/infonce_init_N2048_s0.json; end: kaggle_n2048 summary infonce_wd=0 (seed mean)"})
    runs = [(_json("diag/" + f), f) for f in ("infonce_sigma11.3137_N2048_s0_2k.json",
            "infonce_sigma45.2548_N2048_s0_2k.json", "infonce_sigma45.2548_N2048_s0_20k.json")]
    head, curve = _diag_log("diag/infonce_sigma45_s1_20k.log")
    runs.append(({**head, "curve": curve}, "diag/infonce_sigma45_s1_20k.log (run stopped early: out of memory)"))
    for d, src in runs:
        c = d["curve"]
        out.append({"sigma": d["sigma"], "seed": str(d["seed"]), "steps": c[-1]["step"],
                    "grad0": d["init_batch"]["grad_norm"], "gap0": d["init_batch"]["logit_gap"],
                    "loss": (c[0]["loss"], c[-1]["loss"]), "r2": (c[0]["r2_hz"], c[-1]["r2_hz"]), "curve": c,
                    "source": src if src.startswith("diag/") else "diag/" + src})
    return out


def table_sigma():
    head = ["σ", "Seed", "Steps", "Grad norm at init", "Logit gap at init (nats)", "Loss start → end",
            "R²(h→z) in-sample, start → end", "Source"]
    rows = [[f"{r['sigma']:g}", r["seed"], r["steps"], f"{r['grad0']:.2e}", f"{r['gap0']:.1f}",
             f"{abs(r['loss'][0]):.3g} → {abs(r['loss'][1]):.3g}", f"{r['r2'][0]:.4f} → {r['r2'][1]:.4f}",
             r["source"]] for r in sigma_runs()]
    return head, rows


def sigma_curve():
    """The longest wide-kernel seed-0 run: (sigma, rows of (step, R², loss)) for the plot."""
    r = max((r for r in sigma_runs() if r["curve"] and r["seed"] == "0"), key=lambda r: r["steps"])
    return r["sigma"], [(p["step"], p["r2_hz"], p["loss"]) for p in r["curve"]]


def verdict_md():
    """Public verdict (notes/verdict_public.md), derived from the corrected box in ckpt3_report.md."""
    with open(os.path.join(NOTES, "verdict_public.md"), encoding="utf-8") as f:
        return f.read()


def log_files():
    out = []
    for d, _, files in os.walk(NOTES):
        for f in files:
            if f.endswith((".log", ".jsonl", ".json")) and f != "paper_table1.json":
                out.append(os.path.relpath(os.path.join(d, f), NOTES).replace(os.sep, "/"))
    return sorted(out)


def read_log(rel):
    if rel not in log_files():
        return "unknown file"
    with open(os.path.join(NOTES, rel), encoding="utf-8", errors="replace") as f:
        return f.read()


def failed_runs():
    """Every progress.jsonl record with rc != 0 (none expected) plus the known interrupted run."""
    bad = []
    for p in glob.glob(os.path.join(NOTES, "**", "progress.jsonl"), recursive=True):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("rc") != 0:
                bad.append(f"{os.path.relpath(p, NOTES)}: {r}")
    return bad


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for fn in (table_n2048, table_n4096, table_sigma):
        h, rows = fn()
        print(" | ".join(h))
        for r in rows:
            print(" | ".join(map(str, r)))
        print()
    print("failed runs in progress logs:", failed_runs() or "none")
    print(len(log_files()), "log files")
