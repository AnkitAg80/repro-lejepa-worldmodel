"""Kaggle kernel entry for the Table 1 audit, cell n2048 (reproduction addition).

1. Prints nvidia-smi and the torch version.
2. Finds the code dataset under /kaggle/input (by its marker file, any depth),
   copies it to /kaggle/working/src and unpacks any top-level archives.
3. pip-installs only modules the image lacks (code needs torch, numpy, yaml).
4. Runs kaggle/run_audit.py --cell n2048 as two concurrent processes:
   GPU 0 seeds 0 1 2, GPU 1 seeds 3 4, both into /kaggle/working/lejepa_audit/n2048.
   Their output is streamed with a [dI/gpuN] prefix and teed to driverI.log.
5. Wall-clock guard: at LEJEPA_DEADLINE_H hours (default 11) the drivers are
   killed so Kaggle still saves the outputs before its 12 h limit.
6. Writes summary.json and entry_status.json; exits 1 on any failure or timeout.

Env overrides (local testing only): LEJEPA_INPUT, LEJEPA_WORKING, LEJEPA_GPUS
("0,1"; "-1,-1" = CPU), LEJEPA_DEADLINE_H, LEJEPA_EXTRA_ARGS (appended to
run_audit.py, e.g. "--steps 10 --modes lejepa --wds 0").
"""
import importlib.util, json, os, shutil, signal, subprocess, sys, tarfile, threading, time, zipfile

T0 = time.time()
INPUT = os.environ.get("LEJEPA_INPUT", "/kaggle/input")
WORK = os.environ.get("LEJEPA_WORKING", "/kaggle/working")
DEADLINE_S = float(os.environ.get("LEJEPA_DEADLINE_H", "11")) * 3600
GPUS = os.environ.get("LEJEPA_GPUS", "0,1").split(",")
EXTRA = os.environ.get("LEJEPA_EXTRA_ARGS", "").split()
SEED_SPLIT = [["0", "1", "2"], ["3", "4"]]
CELL = "n2048"
MARKER = "LEJEPA_CODE_ROOT.txt"
SRC = os.path.join(WORK, "src")
OUT = os.path.join(WORK, "lejepa_audit", CELL)


def log(msg):
    print(f"[entry {(time.time() - T0) / 3600:5.2f}h] {msg}", flush=True)


def find_code_root():
    for d, dirs, files in os.walk(INPUT):
        if MARKER in files:
            return d
        if d[len(INPUT):].count(os.sep) >= 5:
            dirs[:] = []
    for d, dirs, files in os.walk(INPUT):  # show what is mounted, then fail
        if d[len(INPUT):].count(os.sep) <= 3:
            print(d, files[:10])
    sys.exit(f"code dataset not found: no {MARKER} under {INPUT}")


def unpack_archives(root):
    """Kaggle may keep uploaded subdirectories as zip/tar files; unpack them in place."""
    for f in sorted(os.listdir(root)):
        p = os.path.join(root, f)
        stem = f.split(".")[0]
        dest = os.path.join(root, stem)
        if not os.path.isfile(p) or os.path.isdir(dest):
            continue
        if zipfile.is_zipfile(p):
            zipfile.ZipFile(p).extractall(dest)
        elif f.endswith((".tar", ".tar.gz", ".tgz")):
            with tarfile.open(p) as t:
                t.extractall(dest)
        else:
            continue
        inner = os.path.join(dest, stem)
        if os.listdir(dest) == [stem] and os.path.isdir(inner):  # archive had its own top dir
            tmp = dest + ".flatten"
            os.rename(inner, tmp); os.rmdir(dest); os.rename(tmp, dest)
        log(f"unpacked {f} -> {stem}/")


def ensure_deps():
    missing = [pkg for mod, pkg in [("torch", "torch"), ("numpy", "numpy"), ("yaml", "pyyaml")]
               if importlib.util.find_spec(mod) is None]
    if missing:
        log(f"pip install {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    else:
        log("all deps present in image; no pip install")


def stream(p, tag, path):
    with open(path, "a") as f:
        for line in p.stdout:
            print(f"[{tag}] {line}", end="", flush=True)
            f.write(line); f.flush()


def kill_tree(p):
    if p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.call(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=subprocess.DEVNULL)
        return
    os.killpg(p.pid, signal.SIGTERM)  # driver + its run.py child share a session
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)


def tail_failed_runs():
    prog = os.path.join(OUT, "progress.jsonl")
    if not os.path.exists(prog):
        return
    for line in open(prog):
        rec = json.loads(line)
        if rec["rc"] != 0:
            lp = os.path.join(OUT, "logs", rec["name"] + ".log")
            print(f"----- tail of failed run {rec['name']} (rc={rec['rc']}) -----")
            if os.path.exists(lp):
                print("".join(open(lp).readlines()[-30:]))


def main():
    subprocess.call(["nvidia-smi"])
    root = find_code_root()
    log(f"code dataset at {root}")
    shutil.copytree(root, SRC, dirs_exist_ok=True)
    unpack_archives(SRC)
    driver = os.path.join(SRC, "kaggle", "run_audit.py")
    for need in (driver, os.path.join(SRC, "experiments", "run.py")):
        if not os.path.isfile(need):
            sys.exit(f"missing {need}; src has {sorted(os.listdir(SRC))}")
    log(open(os.path.join(SRC, MARKER)).read().strip())
    ensure_deps()
    import torch
    log(f"torch {torch.__version__} cuda={torch.version.cuda} gpus={torch.cuda.device_count()}")

    os.makedirs(OUT, exist_ok=True)
    procs, threads = [], []
    for i, (gpu, seeds) in enumerate(zip(GPUS, SEED_SPLIT)):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
        cmd = [sys.executable, "-u", driver, "--cell", CELL, "--out", OUT, "--seeds", *seeds, *EXTRA]
        log(f"driver{i} gpu{gpu}: {' '.join(cmd)}")
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, start_new_session=(os.name != "nt"))
        t = threading.Thread(target=stream, args=(p, f"d{i}/gpu{gpu}", os.path.join(OUT, f"driver{i}.log")))
        t.start()
        procs.append(p); threads.append(t)

    timed_out = False
    while any(p.poll() is None for p in procs):
        if time.time() - T0 > DEADLINE_S:
            timed_out = True
            log(f"WALL-CLOCK GUARD hit ({DEADLINE_S / 3600:g} h): killing drivers")
            for p in procs:
                kill_tree(p)
            break
        time.sleep(5)
    for p in procs:
        p.wait()
    for t in threads:
        t.join()

    rcs = [p.returncode for p in procs]
    summary = {}
    if os.path.isdir(os.path.join(OUT, "results")):
        sys.path.insert(0, os.path.join(SRC, "kaggle"))
        import run_audit
        summary = run_audit.summarize(os.path.join(OUT, "results"), os.path.join(OUT, "summary.json"))
        print(json.dumps(summary, indent=1))
    tail_failed_runs()
    ok = not timed_out and all(rc == 0 for rc in rcs) and not summary.get("_unreadable")
    status = {"ok": ok, "timed_out": timed_out, "driver_rcs": rcs, "gpus": GPUS, "seed_split": SEED_SPLIT, "wall_hours": round((time.time() - T0) / 3600, 3),
              "groups": {g: v["n_seeds"] for g, v in summary.items() if g != "_unreadable"}}
    with open(os.path.join(OUT, "entry_status.json"), "w") as f:
        json.dump(status, f, indent=2)
    log(f"status {json.dumps(status)}")
    if not ok:
        log("FAILED or INCOMPLETE. Results so far are in /kaggle/working; re-running with them "
            "restored to the same --out resumes (finished runs are skipped).")
        sys.exit(1)


if __name__ == "__main__":
    main()
