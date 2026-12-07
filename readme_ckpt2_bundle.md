# Checkpoint 2: Kaggle bundle for the N=2048 grid

## What changed
1. **New `kaggle/entry.py`**: the Kaggle kernel script.
   - Prints `nvidia-smi` and the torch version.
   - Finds the code dataset by its marker file `LEJEPA_CODE_ROOT.txt`, searching any depth under `/kaggle/input`. This covers both `/kaggle/input/lejepa-code` and `/kaggle/input/datasets/...`.
   - Copies the dataset to `/kaggle/working/src` and unpacks any top-level zip/tar files (for when the subdirectories were uploaded with `--dir-mode zip`).
   - pip-installs only the modules the image lacks. The code needs just torch, numpy and yaml.
   - Runs two `run_audit.py --cell n2048` drivers at the same time: GPU 0 on seeds 0 1 2, GPU 1 on seeds 3 4, both writing to `/kaggle/working/lejepa_audit/n2048`.
   - Streams both logs with a `[dI/gpuN]` prefix.
   - Wall-clock guard: kills both drivers at 11 h (`LEJEPA_DEADLINE_H`).
   - Writes `summary.json` and `entry_status.json`, prints the tail of each failed run's log, and exits 1 on any failure or timeout.
2. **`kaggle/run_audit.py`**:
   - `atomic_json` now uses a per-PID temp file. Before this, two concurrent drivers sharing one `--out` could race on `summary.json.tmp`.
   - New optional `--num_eval` passthrough, for smoke tests only. Nothing is appended unless it is given.
3. **Bundle** at `neurips/kaggle_bundles/lejepa/`:
   - `code/` is a `git archive` of the tracked runtime files: `experiments/{run.py, lejepa_id, configs, test_heldout_r2.py}`, `kaggle/`, `requirements.txt` and `LICENSE`. It also has the marker file (holding the commit hash) and `dataset-metadata.json`.
   - `kernel/` holds `entry.py` and `kernel-metadata.json`.

## How it helps
- One push runs the whole N=2048 grid (30 runs) on 2×T4 at about 6 h wall. That is GPU 0's share: 6 × (seed, wd) at ~1 h each, with ±50% uncertainty since T4 speed is unmeasured.
- The default training path is unchanged. `run.py` was not touched.
- If the guard fires, or a run fails, the results so far stay in `/kaggle/working`. Re-running with them restored to the same `--out` resumes and skips finished runs.

## Uploading (moderator)
- The dataset has subdirectories, so upload it with `kaggle datasets create -p code --dir-mode zip` (the default `skip` drops subdirectories). `entry.py` handles both zipped and extracted layouts.
- Then run `kaggle kernels push -p kernel`.
