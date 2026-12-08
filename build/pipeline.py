"""Node functions for the LeJEPA identifiability workflow (gr.Workflow build entry).

Every node takes and returns plain values (numbers or JSON/markdown strings), so the
canvas can wire them and the server-side executor can run the graph. All training,
losses, mixing, encoders and probes come from the repo's `lejepa_id` package
(vendored copy in ./lejepa_id); nothing here reimplements them.

Toy scale on purpose (default N=16, batch 128, 150 steps, 2 CPU threads) so the whole graph
runs in under a minute on a free CPU Space. It illustrates the mechanisms behind
Table 1; it does not reproduce Table 1 (see the reproduction Space for that).
"""
import hashlib, json, os, tempfile, time

import numpy as np
import torch

from lejepa_id.data import ou_augment, sample_latents
from lejepa_id.engine import train_and_evaluate
from lejepa_id.losses import infonce_loss
from lejepa_id.metrics import bidirectional_r2, heldout_r2
from lejepa_id.mixing import make_coupling_mixing
from lejepa_id.models import make_matched_encoder

torch.set_num_threads(int(os.environ.get("LEJEPA_THREADS", "2")))
CACHE = os.path.join(tempfile.gettempdir(), "lejepa_workflow_cache")
os.makedirs(CACHE, exist_ok=True)
DEV = "cpu"
RHO, LR, WD, BATCH, N_EVAL_TRAIN, N_TEST = 0.95, 3e-3, 0.01, 128, 2000, 4000
# CPU envelope: the slowest allowed combination (N_MAX, STEPS_MAX, N_EVAL_MAX) is timed by
# test_workflow.py and must finish the whole graph in under 60 s on 2 threads.
N_MIN, N_MAX, STEPS_MIN, STEPS_MAX, N_EVAL_MAX, MULT_MIN, MULT_MAX = 4, 32, 20, 200, 2048, 0.25, 4.0
MODES = {"sigreg": ("lejepa", 1e-6), "vicreg": ("whiten", 0.5), "infonce": ("infonce", None)}


def _seed_world(spec):
    """Same seeding order as run.run_single: mixing seed = seed, encoder seed = seed + 77777."""
    N, seed = spec["N"], spec["seed"]
    torch.manual_seed(seed); np.random.seed(seed)
    mix = make_coupling_mixing(N, n_layers=4, seed=seed, device=DEV)
    enc = make_matched_encoder(N, n_layers=4, seed=seed + 77777, device=DEV)
    return mix, enc


def _encode(enc, mix, z):
    enc.eval()
    with torch.no_grad():
        return enc(mix(z))


def _load(spec, res):
    mix, enc = _seed_world(spec)
    enc.load_state_dict(torch.load(res["path"]))
    return mix, enc


def _batch_stats(enc, mix, N, sigma, bs=BATCH):
    """InfoNCE loss, gradient norm and positive/negative logit gap on one batch (as diag_infonce.py)."""
    enc.train()
    z = sample_latents(bs, N, device=DEV)
    h = enc(mix(ou_augment(z, RHO)).flatten(0, 1)).reshape(2, bs, N)
    loss = infonce_loss(h, sigma)
    enc.zero_grad(); loss.backward()
    g = float(torch.sqrt(sum(p.grad.square().sum() for p in enc.parameters() if p.grad is not None)))
    with torch.no_grad():
        d = ((h[0].unsqueeze(1) - h[1].unsqueeze(0)) ** 2).sum(-1) / (2 * sigma ** 2)
        gap = (d.sum() - d.diag().sum()).item() / (bs * bs - bs) - d.diag().mean().item()
    enc.zero_grad()
    return loss.item(), g, gap


def _train(world: str, name: str, sigma: float = 1.0) -> str:
    spec = json.loads(world)
    mode, lamb = MODES[name]
    key = hashlib.sha1(json.dumps([spec, name, sigma], sort_keys=True).encode()).hexdigest()[:16]
    out = os.path.join(CACHE, key + ".json")
    if os.path.exists(out):
        return open(out).read()
    mix, enc = _seed_world(spec)
    z_eval = sample_latents(N_EVAL_TRAIN, spec["N"], device=DEV)
    t = time.time()
    enc, log = train_and_evaluate(enc, mix, N=spec["N"], rho=RHO, lamb=lamb, sigma=sigma, mode=mode,
                                  steps=spec["steps"], batch_size=BATCH, lr=LR, weight_decay=WD,
                                  z_eval=z_eval, log_every=spec["steps"], device=DEV)
    torch.save(enc.state_dict(), os.path.join(CACHE, key + ".pt"))
    res = {"name": name, "sigma": sigma, "path": os.path.join(CACHE, key + ".pt"),
           "seconds": round(time.time() - t, 1),
           "curve": {k: log[k] for k in ("step", "total", "r2_hz", "orth_err")}}
    with open(out, "w") as f:
        json.dump(res, f)
    return json.dumps(res)


# ---------------------------------------------------------------- workflow nodes

def make_world(N: int, seed: int, steps: int) -> str:
    """Synthetic world: Gaussian latents z in R^N, RealNVP coupling mixing x = g(z), OU views."""
    N, seed, steps = int(N), int(seed), int(steps)
    if not (N_MIN <= N <= N_MAX and N % 2 == 0):  # coupling layers split z in half
        raise ValueError(f"N must be even, {N_MIN}-{N_MAX}.")
    if not STEPS_MIN <= steps <= STEPS_MAX:
        raise ValueError(f"steps must be {STEPS_MIN}-{STEPS_MAX} (CPU budget).")
    spec = {"N": N, "seed": seed, "steps": steps}
    mix, _ = _seed_world(spec)
    z = sample_latents(N_EVAL_TRAIN, N, device=DEV)
    with torch.no_grad():
        spec["r2_xz_mixing"] = bidirectional_r2(mix(z), z)[0]  # linear R²(x->z): how nonlinear g is
    return json.dumps(spec)


def train_sigreg(world: str) -> str:
    """LeJEPA: alignment + SIGReg (paper's method), lambda = 1e-6 as in configs/scaling.yaml."""
    return _train(world, "sigreg")


def train_vicreg(world: str) -> str:
    """VICReg-style whitening baseline, lambda = 0.5 as in configs/scaling.yaml."""
    return _train(world, "vicreg")


def train_infonce(world: str) -> str:
    """Gaussian-kernel InfoNCE baseline at the paper's sigma = 1."""
    return _train(world, "infonce", 1.0)


def probe_auditor(world: str, sigreg: str, vicreg: str, infonce: str, n_eval: int) -> str:
    """In-sample vs held-out affine-probe R²(h->z) for each encoder, and how the
    in-sample number inflates as the probe's eval set shrinks (p/n grows)."""
    spec, N = json.loads(world), json.loads(world)["N"]
    n_eval = int(n_eval)
    if not N + 2 <= n_eval <= N_EVAL_MAX:
        raise ValueError(f"n_eval must be {N + 2}-{N_EVAL_MAX} (probe needs n > N+1; CPU budget).")
    torch.manual_seed(spec["seed"] + 1)
    sizes = sorted({n_eval, 2 * N, 4 * N, 8 * N, 32 * N, 128 * N})
    z_test = sample_latents(N_TEST, N, device=DEV)
    rows, sweep = [], {}
    for res in map(json.loads, (sigreg, vicreg, infonce)):
        mix, enc = _load(spec, res)
        h_test = _encode(enc, mix, z_test)
        for n in sizes:
            z = sample_latents(n, N, device=DEV); h = _encode(enc, mix, z)
            ins = bidirectional_r2(z, h)[1]
            held = heldout_r2((z, h), (z_test, h_test))["r2_hz_heldout"]
            sweep.setdefault(n, {})[res["name"]] = (ins, held)
            if n == n_eval:
                rows.append(f"| {res['name']} | {ins:.4f} | {held:.4f} | {ins - held:+.4f} |")
    z = sample_latents(n_eval, N, device=DEV)
    noise = bidirectional_r2(torch.randn(n_eval, N), z)[0]  # probe on pure noise: in-sample R² ≈ N/(n-1)
    md = [f"### Probe auditor (N={N}, eval set n={n_eval}, p/n={N / n_eval:.3f})",
          "| encoder | in-sample R²(h→z) | held-out R²(h→z) | gap |", "|---|---|---|---|", *rows,
          f"\nPure-noise features, same n: in-sample R² = **{noise:.4f}** (null expectation N/(n−1) = {N / (n_eval - 1):.4f}).",
          "\n**Eval-set size sweep** (in-sample / held-out; Table 1 uses n = 8N per App. H.10, our Kaggle audit used n = 10,000):",
          "| n | p/n | " + " | ".join(MODES) + " |", "|---|---|" + "---|" * len(MODES)]
    for n in sizes:
        cells = " | ".join(f"{sweep[n][m][0]:.3f} / {sweep[n][m][1]:.3f}" for m in MODES)
        md.append(f"| {n}{' (8N)' if n == 8 * N else ''} | {N / n:.3f} | {cells} |")
    return "\n".join(md)


def kernel_width(world: str, infonce: str, sigma_mult: float) -> str:
    """InfoNCE kernel width: logit gap and gradient at init grow/vanish with N at sigma=1;
    a width scaled with sqrt(N) keeps a gradient. Then trains the wide kernel at this N."""
    spec = json.loads(world); N = spec["N"]
    mult = float(sigma_mult)
    if not MULT_MIN <= mult <= MULT_MAX:
        raise ValueError(f"sigma_mult must be {MULT_MIN}-{MULT_MAX}.")
    lines = [f"### Kernel width (InfoNCE), wide σ = {mult:g}·√N",
             "Init only, one batch of 128 (untrained encoder, same construction as Table 1):",
             "| N | σ | loss | grad norm | logit gap (nats) |", "|---|---|---|---|---|"]
    for n_scan in (8, 32, 128, 512):
        for sigma in (1.0, mult * n_scan ** 0.5):
            mix, enc = _seed_world({"N": n_scan, "seed": spec["seed"]})
            loss, g, gap = _batch_stats(enc, mix, n_scan, sigma)
            lines.append(f"| {n_scan} | {sigma:.2f} | {abs(loss):.3g} | {g:.2e} | {gap:.1f} |")
    narrow, wide = json.loads(infonce), json.loads(_train(world, "infonce", mult * N ** 0.5))
    lines += ["", f"Training at N={N}, {spec['steps']} steps:",
              "| σ | loss start → end | R²(h→z) start → end |", "|---|---|---|"]
    for r in (narrow, wide):
        c = r["curve"]
        lines.append(f"| {r['sigma']:.2f} | {c['total'][0]:.3g} → {c['total'][-1]:.3g} | "
                     f"{c['r2_hz'][0]:.4f} → {c['r2_hz'][-1]:.4f} |")
    lines.append("\nAt σ=1 the positive/negative logit gap grows with N. Once it is large, the fp32 softmax "
                 "is one-hot and the loss and its gradient are exactly 0. This is the saturation the paper "
                 "describes in App. H.10. A zero objective gradient freezes the parameters only with wd=0. "
                 f"This workflow trains with AdamW wd={WD}, whose decoupled decay still shrinks the weights. "
                 "The wider kernel trains here, but that does not mean it recovers z better. Compare its R² with the σ=1 row.")
    return "\n".join(lines)


def report(world: str, sigreg: str, vicreg: str, infonce: str) -> str:
    """Side-by-side training summary of the three objectives."""
    spec = json.loads(world)
    md = [f"### Three objectives, same world (N={spec['N']}, seed {spec['seed']}, {spec['steps']} steps, batch {BATCH}, wd {WD})",
          f"Mixing difficulty: linear R²(x→z) = {spec['r2_xz_mixing']:.4f}.",
          "| objective | R²(h→z) start → end | loss start → end | orth. error end | train s |", "|---|---|---|---|---|"]
    for r in map(json.loads, (sigreg, vicreg, infonce)):
        c = r["curve"]
        md.append(f"| {r['name']} | {c['r2_hz'][0]:.4f} → {c['r2_hz'][-1]:.4f} | {c['total'][0]:.3g} → "
                  f"{c['total'][-1]:.3g} | {c['orth_err'][-1]:.3f} | {r['seconds']} |")
    md.append("\nToy scale: illustrates the mechanisms, not the Table 1 numbers.")
    return "\n".join(md)


NODES = [make_world, train_sigreg, train_vicreg, train_infonce, probe_auditor, kernel_width, report]
