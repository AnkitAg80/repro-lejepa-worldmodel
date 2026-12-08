"""Generate workflow.json (gr.Workflow schema version 2) from pipeline.py.

Operator ports come from the node functions' signatures, so the graph cannot drift
from the code. Node fields follow the canvas's own v1->v2 migration for `fn`
operators (gradio 6.33.0): role "operator", kind "fn", source = fn = function name.

    python make_graph.py   # rewrites workflow.json
"""
import inspect, json, os

import pipeline as P

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = [  # free inputs: (id, label, default)
    ("N", f"N (latent dim, even, {P.N_MIN}-{P.N_MAX})", 16),
    ("seed", "seed", 0),
    ("steps", f"training steps ({P.STEPS_MIN}-{P.STEPS_MAX})", 150),
    ("n_eval", f"probe eval-set size n (N+2 to {P.N_EVAL_MAX})", 64),
    ("sigma_mult", f"wide kernel: sigma = mult x sqrt(N) ({P.MULT_MIN}-{P.MULT_MAX})", 1.0),
]
MARKDOWN_OUT = {"probe_auditor", "kernel_width", "report"}
OUTPUTS = [("report", "Three objectives"), ("probe_auditor", "Probe auditor"), ("kernel_width", "Kernel width")]
# column (x) per node, so the canvas opens with a left-to-right layout
COL = {"make_world": 1, "train_sigreg": 2, "train_vicreg": 2, "train_infonce": 2,
       "probe_auditor": 3, "kernel_width": 3, "report": 3}


def port_type(ann):
    return "number" if ann in (int, float) else "text"


def main():
    refs = [{"id": f"ref_{i}", "role": "reference", "label": label, "asset_type": "number",
             "inputs": [{"id": "in", "label": label, "type": "number"}],
             "outputs": [{"id": "out", "label": label, "type": "number"}],
             "data": {"out": default}, "x": 40, "y": 40 + 130 * k, "width": 220, "height": 100}
            for k, (i, label, default) in enumerate(INPUTS)]
    ops, edges, rows = [], [], {}
    for fn in P.NODES:
        name = fn.__name__
        params = inspect.signature(fn).parameters
        col = COL[name]; row = rows.get(col, 0); rows[col] = row + 1
        ops.append({"id": f"op_{name}", "role": "operator", "kind": "fn", "source": name, "fn": name,
                    "runtime": "client", "label": name,
                    "inputs": [{"id": f"in_{p}", "label": p, "type": port_type(a.annotation), "required": True}
                               for p, a in params.items()],
                    "outputs": [{"id": "out_0", "label": "output",
                                 "type": "markdown" if name in MARKDOWN_OUT else "text"}],
                    "data": {}, "x": 40 + 300 * col, "y": 40 + 200 * row, "width": 240, "height": 120})
        for p, a in params.items():  # wire each input to the node or free input of the same name
            src = f"ref_{p}" if p in dict((i, 0) for i, _, _ in INPUTS) else \
                  f"op_{'make_world' if p == 'world' else 'train_' + p}"
            edges.append({"id": f"e_{src}_{name}_{p}", "from_node_id": src,
                          "from_port_id": "out" if src.startswith("ref_") else "out_0",
                          "to_node_id": f"op_{name}", "to_port_id": f"in_{p}",
                          "type": port_type(a.annotation)})
    subs = []
    for k, (name, label) in enumerate(OUTPUTS):
        subs.append({"id": f"sub_{name}", "role": "subject", "label": label, "asset_type": "markdown",
                     "inputs": [{"id": "in", "label": label, "type": "markdown"}],
                     "outputs": [{"id": "out", "label": label, "type": "markdown"}],
                     "data": {}, "x": 1300, "y": 40 + 260 * k, "width": 420, "height": 220})
        edges.append({"id": f"e_{name}_out", "from_node_id": f"op_{name}", "from_port_id": "out_0",
                      "to_node_id": f"sub_{name}", "to_port_id": "in", "type": "markdown"})
    graph = {"schema_version": "2", "name": "LeJEPA identifiability audit", "runtime": {"default": "client"},
             "references": refs, "operators": ops, "subjects": subs, "edges": edges,
             "view": {"default": "canvas"}}
    with open(os.path.join(HERE, "workflow.json"), "w", encoding="utf-8") as f:
        json.dump(graph, f, indent=1)
    print(f"workflow.json: {len(refs)} inputs, {len(ops)} operators, {len(subs)} outputs, {len(edges)} edges")


if __name__ == "__main__":
    main()
