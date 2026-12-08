"""InfoNCE saturation diagnostic (reproduction addition).

Rebuilds the exact Table 1 run setup (same seeds as run.py) and reports, at init:
probe R2(h->z) of the untrained encoder, InfoNCE loss, gradient norm, and the
positive-vs-negative logit gap. Then optionally trains a few steps.

python diag_infonce.py --N 2048 --seed 0 [--sigma 1.0] [--steps 0]
"""
import argparse, json
import torch, numpy as np

from run import build_mixing, build_encoder
from lejepa_id.data import sample_latents, ou_augment
from lejepa_id.losses import infonce_loss
from lejepa_id.metrics import compute_all_metrics


def probe(encoder, mix_fn, z_eval, rho, N):
    encoder.eval()
    with torch.no_grad():
        x = mix_fn(z_eval); h = encoder(x)
        hp = encoder(mix_fn(ou_augment(z_eval, rho, n_views=1).squeeze(0)))
    m = compute_all_metrics(z_eval, x, h, hp, rho, N)
    encoder.train()
    return m["r2_hz"], m["orth_err"]


def batch_stats(encoder, mix_fn, N, rho, sigma, bs=256):
    z = sample_latents(bs, N, device="cuda")
    h = encoder(mix_fn(ou_augment(z, rho)).flatten(0, 1)).reshape(2, bs, N)
    loss = infonce_loss(h, sigma)
    encoder.zero_grad(); loss.backward()
    g = torch.sqrt(sum(p.grad.square().sum() for p in encoder.parameters() if p.grad is not None))
    with torch.no_grad():
        d = ((h[0].unsqueeze(1) - h[1].unsqueeze(0)) ** 2).sum(-1) / (2 * sigma ** 2)
        pos = d.diag().mean().item()
        neg = (d.sum() - d.diag().sum()).item() / (bs * bs - bs)
    encoder.zero_grad()
    return {"loss": loss.item(), "grad_norm": g.item(), "pos_dist_scaled": pos,
            "neg_dist_scaled": neg, "logit_gap": neg - pos}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--num_eval", type=int, default=10000)
    p.add_argument("--out", type=str, default=None)
    a = p.parse_args()
    rho, N = 0.95, a.N

    # Same seeding order as run.run_single
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    mix_fn = build_mixing("coupling", N, n_layers=4, seed=a.seed, device="cuda")
    enc = build_encoder("matched", N, n_layers=4, seed=a.seed + 77777, device="cuda")
    z_eval = sample_latents(a.num_eval, N, device="cuda")

    r2, orth = probe(enc, mix_fn, z_eval, rho, N)
    out = {"N": N, "seed": a.seed, "sigma": a.sigma, "init_r2_hz": r2, "init_orth": orth,
           "init_batch": batch_stats(enc, mix_fn, N, rho, a.sigma)}
    print(json.dumps(out, indent=1), flush=True)

    if a.steps:
        from lejepa_id.engine import warmup_cosine_lr
        opt = torch.optim.AdamW(enc.parameters(), lr=a.lr, weight_decay=0.0)
        curve = []
        for s in range(a.steps + 1):
            for pg in opt.param_groups: pg["lr"] = warmup_cosine_lr(s, a.steps, a.lr)
            z = sample_latents(256, N, device="cuda")
            h = enc(mix_fn(ou_augment(z, rho)).flatten(0, 1)).reshape(2, 256, N)
            loss = infonce_loss(h, a.sigma)
            opt.zero_grad(); loss.backward(); opt.step()
            if s % max(1, a.steps // 10) == 0:
                r2, orth = probe(enc, mix_fn, z_eval, rho, N)
                curve.append({"step": s, "loss": loss.item(), "r2_hz": r2, "orth": orth})
                print(curve[-1], flush=True)
        out["curve"] = curve
    if a.out:
        with open(a.out, "w") as f: json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
