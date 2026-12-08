"""Check the Space: the verified Table 1 matches hold in the loaded data, and the app launches.

    python test_space.py
"""
import os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import results as R

# Verified claim 1: our means match the p/n-corrected paper values.
p, s2, s4 = R.paper(), R.summary("n2048"), R.summary("n4096_rescue")
checks = [("n2048", m, s2[f"{m}_wd=0.01"], 2048, tol) for m, tol in (("lejepa", 2e-6), ("whiten", 2e-6), ("infonce", 1e-4))]
checks.append(("n4096_rescue", "lejepa", s4["lejepa_wd=0"], 4096, 2e-6))
for cell, m, g, N, tol in checks:
    pred = R.predict(p[cell][m]["mean"], N, R.num_eval(cell), 8 * N)
    diff = g["r2_hz"]["mean"] - pred
    print(f"{cell:13s} {m:8s} predicted {pred:.6f} ours {g['r2_hz']['mean']:.6f} diff {diff:+.1e}")
    assert abs(diff) < tol, (cell, m, diff)
v = R.verdict_md()
assert "Verdict: verified, for the N=2048 rows" in v and "inferred comparison" in v
assert "~~" not in v and "C6" not in v and "C7" not in v, "withdrawn claims must not appear publicly"
assert not os.path.exists(os.path.join(R.NOTES, "ckpt3_report.md")), "audit-trail report stays in the lane repo"
for line in R.table_sigma()[1]:
    print("sigma row:", line[:3], line[6])
assert not R.failed_runs(), R.failed_runs()

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
from app import demo
_, url, _ = demo.launch(prevent_thread_lock=True, quiet=True)
try:
    html = urllib.request.urlopen(url, timeout=30).read().decode()
    assert "LeJEPA Table 1 reproduction" in html
    print("OK: app launched and served", url)
finally:
    demo.close()
