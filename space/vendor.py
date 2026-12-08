"""Copy the repo code and committed results that space/ and build/ need, so each
folder runs on its own as a Hugging Face Space.

    python space/vendor.py          # copy
    python space/vendor.py --check  # exit 1 if any vendored file differs from the repo

Sources are the repo files themselves; never edit the vendored copies by hand.
"""
import filecmp, os, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEJEPA_ID = [f for f in os.listdir(os.path.join(ROOT, "experiments", "lejepa_id"))
             if f.endswith(".py") and f != "reacher.py"]  # reacher needs dm_control; unused

FILES = (
    [(f"experiments/lejepa_id/{f}", f"space/repro/experiments/lejepa_id/{f}") for f in LEJEPA_ID]
    + [(f"experiments/lejepa_id/{f}", f"build/lejepa_id/{f}") for f in LEJEPA_ID]
    + [("experiments/run.py", "space/repro/experiments/run.py"),
       ("experiments/diag_infonce.py", "space/repro/experiments/diag_infonce.py"),
       ("experiments/configs/table1.yaml", "space/repro/experiments/configs/table1.yaml"),
       ("kaggle/run_audit.py", "space/repro/kaggle/run_audit.py"),
       ("kaggle/entry.py", "space/repro/kaggle/entry.py"),
       ("notes/verdict_public.md", "space/notes/verdict_public.md"),
       ("notes/paper_table1.json", "space/notes/paper_table1.json")]
)
DIRS = [(f"notes/{d}", f"space/notes/{d}") for d in ("kaggle_n2048", "kaggle_n4096", "diag", "timing")]


def pairs():
    out = list(FILES)
    for src, dst in DIRS:
        for d, _, files in os.walk(os.path.join(ROOT, src)):
            rel = os.path.relpath(d, os.path.join(ROOT, src))
            out += [(os.path.normpath(os.path.join(src, rel, f)), os.path.normpath(os.path.join(dst, rel, f)))
                    for f in files]
    return out


def main():
    check = "--check" in sys.argv
    bad = []
    for src, dst in pairs():
        s, d = os.path.join(ROOT, src), os.path.join(ROOT, dst)
        if check:
            if not (os.path.exists(d) and filecmp.cmp(s, d, shallow=False)):
                bad.append(dst)
        else:
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copyfile(s, d)
    if check:
        print(f"{len(pairs())} vendored files checked, {len(bad)} differ")
        for b in bad:
            print("  DIFFERS:", b)
        sys.exit(1 if bad else 0)
    print(f"copied {len(pairs())} files")


if __name__ == "__main__":
    main()
