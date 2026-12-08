"""End-to-end check: launch the gr.Workflow app, run the whole graph through its
auto-generated API endpoint, check the three outputs and the wall time.

    python test_workflow.py            # cold cache (times the full pipeline)
"""
import os, shutil, sys, time

os.environ["GRADIO_WORKFLOW_INBROWSER"] = "false"
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline
shutil.rmtree(pipeline.CACHE, ignore_errors=True); os.makedirs(pipeline.CACHE)

from gradio_client import Client
from app import demo

_, url, _ = demo.launch(prevent_thread_lock=True, quiet=True)
try:
    client = Client(url, verbose=False)
    api = client.view_api(return_format="dict", print_info=False)["named_endpoints"]
    print("endpoints:", list(api))
    name = next(k for k in api if len(api[k]["parameters"]) == 5)
    print("calling", name, [p["label"] for p in api[name]["parameters"]])
    t = time.time()
    out = client.predict(16, 0, 150, 64, 1.0, api_name=name)
    wall = time.time() - t
    report, audit, kernel = out
    print(report, audit, kernel, sep="\n\n")
    assert "Three objectives" in report and "sigreg" in report
    assert "Probe auditor" in audit and "Pure-noise" in audit
    assert "Kernel width" in kernel and "0.00e+00" in kernel  # sigma=1 gradient vanishes at large N
    print(f"\nOK: full graph via API in {wall:.1f} s (budget 60 s on a 2-vCPU Space)")
finally:
    demo.close()
