"""Measure train-step and eval cost of the Table 1 setup (reproduction addition).

Usage (from repo root):
    python kaggle/bench_throughput.py --N 512 --batch_size 256 --modes lejepa whiten infonce
Prints one JSON line per mode: sec/step (train only), sec per full eval, peak MB.
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from lejepa_id.losses import SIGReg, whitening_loss, alignment_loss, infonce_loss
from lejepa_id.data import sample_latents, ou_augment
from lejepa_id.metrics import compute_all_metrics
from lejepa_id.mixing import make_coupling_mixing
from lejepa_id.models import make_matched_encoder


def bench(N, B, mode, steps, num_eval, dev):
    torch.cuda.reset_peak_memory_stats()
    mix = make_coupling_mixing(N, seed=0, device=dev)
    enc = make_matched_encoder(N, seed=1, device=dev)
    sig = SIGReg().to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=3e-3, weight_decay=0.0)

    def step():  # same ops as engine.train_and_evaluate (all three losses computed)
        z = sample_latents(B, N, device=dev)
        h = enc(mix(ou_augment(z, 0.95)).flatten(0, 1)).reshape(2, B, N)
        a, s, w = alignment_loss(h), sig(h), whitening_loss(h)
        loss = {"lejepa": 1e-6 * s + (1 - 1e-6) * a,
                "whiten": 0.5 * w + 0.5 * a,
                "infonce": infonce_loss(h, 1.0)}[mode]
        opt.zero_grad(); loss.backward(); opt.step()

    for _ in range(5):
        step()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(steps):
        step()
    torch.cuda.synchronize(); sps = (time.time() - t) / steps

    z = sample_latents(num_eval, N, device=dev)
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        x = mix(z); h = enc(x)
        hp = enc(mix(ou_augment(z, 0.95, n_views=1).squeeze(0)))
    compute_all_metrics(z, x, h, hp, 0.95, N)
    torch.cuda.synchronize(); se = time.time() - t
    return {"N": N, "batch_size": B, "mode": mode, "sec_per_step": sps,
            "sec_per_eval": se, "peak_mb": torch.cuda.max_memory_allocated() / 2**20,
            "gpu": torch.cuda.get_device_name(0)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--modes", nargs="+", default=["lejepa", "whiten", "infonce"])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--num_eval", type=int, default=10000)
    a = p.parse_args()
    for m in a.modes:
        print(json.dumps(bench(a.N, a.batch_size, m, a.steps, a.num_eval, "cuda")), flush=True)
