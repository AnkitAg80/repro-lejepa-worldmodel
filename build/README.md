---
title: LeJEPA identifiability audit workflow
emoji: 🧭
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# LeJEPA identifiability audit, as a `gr.Workflow`

This is a seven-node pipeline that rebuilds, at toy scale, the experiment behind LeJEPA's Table 1. It also audits how that experiment is measured. The pipeline is sized for a free 2-vCPU Space, but has not yet been timed on one. With the default inputs the whole graph runs in about 26 s through its API on a laptop limited to 2 threads (`test_workflow.py`). All training, losses, mixing, encoders and probes come from the repo's `lejepa_id` package (vendored in `lejepa_id/`); the nodes only wire and report.

```
N, seed, steps ─► make_world ─┬─► train_sigreg ──┐
                              ├─► train_vicreg ──┼─► report ─────────► Three objectives
                              └─► train_infonce ─┼─► probe_auditor ◄── n_eval ─► Probe auditor
                                                 └─► kernel_width ◄── sigma_mult ─► Kernel width
```

| Node | What it does |
|---|---|
| `make_world` | One synthetic world: Gaussian latents z ∈ R^N and RealNVP coupling mixing x = g(z), as in Table 1. It reports how nonlinear the mixing is as linear R²(x→z). |
| `train_sigreg`, `train_vicreg`, `train_infonce` | The paper's method next to the two earlier objectives. All three start from the same encoder init and see the same data stream, using `engine.train_and_evaluate` with the paper's λ values and σ=1. |
| `probe_auditor` | Scores each encoder with the in-sample probe (Table 1's metric) and a held-out probe. It also sweeps the eval-set size n, adding a pure-noise control, to show in-sample R² inflating by about p/n. This is why the eval-set size (8N in App. H.10 vs 10,000 in our audit) matters for comparing numbers. |
| `kernel_width` | InfoNCE at σ=1 versus a σ that scales with √N. It shows the logit gap and gradient at init across N, then trains the wide kernel at this N. |
| `report` | Side-by-side training summary. |

Free inputs: `N` (4–64), `seed`, `steps`, the probe eval-set size `n_eval`, and `sigma_mult` (wide σ = mult·√N). Visitors get the auto-generated app; the canvas view shows the graph.

**Scale.** N=16, batch 128 and 150 steps on CPU, against the paper's N up to 4096, batch 256 and 20,000 steps. This illustrates the mechanisms. It does not reproduce Table 1, which is in the companion reproduction Space.

## Files
- `app.py`: `gr.Workflow(graph="workflow.json", bind=NODES)`.
- `pipeline.py`: the node functions.
- `make_graph.py`: generates `workflow.json` (schema v2) from the node signatures.
- `test_workflow.py`: launches the app and runs the whole graph through its API, checking outputs and wall time.
- `requirements.txt`: pinned (Python 3.11).

## Agent trace
Agent trace dataset: _(link added by the moderator)_

## Takeaways (written by the human participant)
_To be written by the human participant._
