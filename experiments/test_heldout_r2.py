"""Self-check for metrics.heldout_r2 (reproduction addition). python test_heldout_r2.py"""
import torch
from lejepa_id.metrics import bidirectional_r2, heldout_r2

torch.manual_seed(0)
n, p = 2000, 1000                                  # p/n = 0.5, like N=4096 on 10k points scaled down
A = torch.linalg.qr(torch.randn(p, p))[0]
z_f, z_t = torch.randn(n, p), torch.randn(n, p)
# exact linear map -> both metrics ~1
r = heldout_r2((z_f, z_f @ A), (z_t, z_t @ A))
assert r["r2_hz_heldout"] > 0.9999 and r["r2_zh_heldout"] > 0.9999, r
# pure noise -> in-sample inflated to ~p/n, held-out <= 0
h_f, h_t = torch.randn(n, p), torch.randn(n, p)
ins = bidirectional_r2(z_f, h_f)[1]
out = heldout_r2((z_f, h_f), (z_t, h_t))["r2_hz_heldout"]
assert 0.45 < ins < 0.55 and out < 0.0, (ins, out)
print(f"ok: noise in-sample R2={ins:.3f} (p/n=0.5), held-out R2={out:.3f}")
