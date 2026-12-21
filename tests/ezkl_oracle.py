"""ezkl as a reference: prints the fixed-point output integers and scales that
ezkl (gen_witness) produces for a model.

    python3 ezkl_oracle.py model.onnx input.json input_scale param_scale rebase_multiplier
"""
import sys, json, ezkl, asyncio, inspect, os, tempfile
onnx_path, inp, s_in, s_p, mult = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
d = tempfile.mkdtemp()
ra = ezkl.PyRunArgs(); ra.input_scale = s_in; ra.param_scale = s_p; ra.scale_rebase_multiplier = mult
ra.input_visibility = "private"; ra.output_visibility = "public"; ra.param_visibility = "fixed"
try:
    ezkl.gen_settings(onnx_path, f"{d}/s.json", py_run_args=ra)
    ezkl.compile_circuit(onnx_path, f"{d}/c.ezkl", f"{d}/s.json")
    r = ezkl.gen_witness(inp, f"{d}/c.ezkl", f"{d}/w.json")
    if inspect.isawaitable(r): asyncio.run(r)
except Exception as e:
    print(json.dumps({"error": str(e)[:300]})); sys.exit(0)
P = 0x30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001
def toint(h):
    v = int(h, 16); return v - P if v > P // 2 else v
w = json.load(open(f"{d}/w.json")); s = json.load(open(f"{d}/s.json"))
print(json.dumps({"outputs": [{"scale": sc, "values": [toint(h) for h in o]} for o, sc in zip(w["pretty_elements"]["outputs"], s["model_output_scales"])]}))
