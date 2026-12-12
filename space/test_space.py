"""Check the Space: the verified Table 1 matches hold in the loaded data, and the app launches.

    python test_space.py
"""
import os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import results as R

# Verified claim 1: our means match the p/n-corrected paper values.
p = R.paper()
for (cell, m), (setting, tol) in R.VERIFIED.items():
    g, N = R.summary(cell)[f"{m}_{setting}"], R.CELLS[cell][1]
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
import render_results
assert not render_results.stale(), "README.md table or results.json stale: run python render_results.py"

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
from app import demo
_, url, _ = demo.launch(prevent_thread_lock=True, quiet=True)
try:
    html = urllib.request.urlopen(url, timeout=30).read().decode()
    assert "LeJEPA Table 1 reproduction" in html
    print("OK: app launched and served", url)
finally:
    demo.close()
