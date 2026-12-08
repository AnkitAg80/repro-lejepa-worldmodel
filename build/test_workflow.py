"""End-to-end check: launch the gr.Workflow app and run the whole graph through its
auto-generated API endpoint, with a cold cache and 2 CPU threads.

- default inputs, and the slowest inputs the nodes accept (N_MAX, STEPS_MAX, N_EVAL_MAX):
  each must finish in under BUDGET_S;
- an invalid input (odd N) must be rejected with an error, not crash a node.

    python test_workflow.py
"""
import os, shutil, sys, time

os.environ["GRADIO_WORKFLOW_INBROWSER"] = "false"
os.environ.setdefault("LEJEPA_THREADS", "2")
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

from gradio_client import Client
from app import demo

BUDGET_S = 60.0


def run(client, name, args):
    shutil.rmtree(P.CACHE, ignore_errors=True); os.makedirs(P.CACHE)  # cold: no cached encoders
    t = time.time()
    out = client.predict(*args, api_name=name)
    return out, time.time() - t


_, url, _ = demo.launch(prevent_thread_lock=True, quiet=True)
try:
    client = Client(url, verbose=False)
    api = client.view_api(return_format="dict", print_info=False)["named_endpoints"]
    name = next(k for k in api if len(api[k]["parameters"]) == 5)
    print("endpoint", name, [p["label"] for p in api[name]["parameters"]])

    cases = {"default": (16, 0, 150, 64, 1.0),
             "slowest allowed": (P.N_MAX, 0, P.STEPS_MAX, P.N_EVAL_MAX, P.MULT_MAX)}
    for label, args in cases.items():
        (report, audit, kernel), wall = run(client, name, args)
        if label == "default":
            print(report, audit, kernel, sep="\n\n")
        assert "Three objectives" in report and "sigreg" in report
        assert "Probe auditor" in audit and "Pure-noise" in audit
        assert "Kernel width" in kernel and "0.00e+00" in kernel  # sigma=1 gradient vanishes at large N
        print(f"\n{label} {args}: full graph via API in {wall:.1f} s (budget {BUDGET_S:.0f} s)")
        assert wall < BUDGET_S, f"{label} took {wall:.1f} s > {BUDGET_S} s"

    try:
        client.predict(5, 0, 150, 64, 1.0, api_name=name)
        raise AssertionError("odd N was accepted")
    except AssertionError:
        raise
    except Exception as e:
        print("odd N rejected:", type(e).__name__)
    print("\nOK")
finally:
    demo.close()
