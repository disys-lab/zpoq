"""End-to-end checks for zpoq. Run from the repository root:

    python3 tests/test_e2e.py [path/to/real/proof_dir]

The settings/model/weights checks use RISC0_DEV_MODE proofs (fast, fake
STARKs), because they test the statement checks, not the STARK. The
cryptographic checks need a real proof: pass a directory containing
network.onnx, settings.json, input.json, vk.json and proof.json made without
dev mode.
"""

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import zpoq  # noqa: E402

passed = 0


def check(name, cond):
    global passed
    if not cond:
        raise SystemExit(f"FAIL: {name}")
    passed += 1
    print(f"ok   {name}")


def rejects(name, fn):
    try:
        fn()
    except zpoq.ZpoqError as e:
        check(f"{name} (rejected: {str(e).splitlines()[-1][:80]})", True)
        return
    check(name + " -- was accepted", False)


def make_model(seed, hidden=8):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(4, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 3))


x = torch.tensor([[0.5, -1.0, 0.25, 2.0]])
work = Path(tempfile.mkdtemp(prefix="zpoq-test-"))
os.chdir(work)


def quiet_export(model, onnx, inp, sample=x):
    # torch.onnx prints progress to stdout; keep the test output readable.
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        zpoq.export(model, sample, onnx, inp)


# --- statement checks, with dev-mode proofs ---------------------------------
os.environ["RISC0_DEV_MODE"] = "1"

a = make_model(0)
quiet_export(a, "a.onnx", "input.json")
quiet_export(make_model(1), "b.onnx", "_.json")          # same architecture, other weights
quiet_export(make_model(0, hidden=16), "c.onnx", "_.json")  # other architecture

expected = a(x).detach().reshape(-1).tolist()


def ezkl_outputs(onnx, inp, input_scale=7, param_scale=7):
    """ezkl's fixed-point outputs (integers) for the same model, or None if
    the ezkl package is not installed."""
    try:
        import asyncio
        import inspect
        import ezkl
    except ImportError:
        return None
    d = Path(tempfile.mkdtemp())
    ra = ezkl.PyRunArgs()
    ra.input_scale, ra.param_scale = input_scale, param_scale
    ezkl.gen_settings(str(onnx), str(d / "s.json"), py_run_args=ra)
    ezkl.compile_circuit(str(onnx), str(d / "c.ezkl"), str(d / "s.json"))
    r = ezkl.gen_witness(str(inp), str(d / "c.ezkl"), str(d / "w.json"))
    if inspect.isawaitable(r):
        asyncio.run(r)
    P = 0x30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001
    w = json.loads((d / "w.json").read_text())
    return [[(int(h, 16) - P if int(h, 16) > P // 2 else int(h, 16)) for h in o] for o in w["pretty_elements"]["outputs"]]


# --- fixed point (ezkl scales) ---------------------------------------------
for scale in (7, 10):
    s = zpoq.gen_settings(f"s_fx{scale}.json", input_visibility="public", output_visibility="public",
                          param_visibility="private", input_scale=scale, param_scale=scale)
    zpoq.setup("a.onnx", s, f"vk_fx{scale}.json")
    zpoq.prove("a.onnx", s, "input.json", f"p_fx{scale}.json")
    v = zpoq.verify(f"p_fx{scale}.json", f"vk_fx{scale}.json", allow_dev=True)
    out = v["outputs"][0]
    check(f"scale {scale}: inputs committed as round(x * 2^{scale})",
          v["inputs"][0]["values"] == [int(round(f * 2**scale)) if f >= 0 else -int(round(-f * 2**scale))
                                       for f in [0.5, -1.0, 0.25, 2.0]])
    check(f"scale {scale}: output within quantisation error of PyTorch (max {max(abs(p - q) for p, q in zip(out['data'], expected)):.4f})",
          out["scale"] == scale and max(abs(p - q) for p, q in zip(out["data"], expected)) < 8 / 2**scale)
    ez = ezkl_outputs("a.onnx", "input.json", scale, scale)
    if ez is not None:
        check(f"scale {scale}: output integers identical to ezkl's {ez[0]}", out["values"] == ez[0])
    check(f"scale {scale}: scales are public and in the vk", v["quant"]["input_scale"] == scale)
rejects("proof checked against a vk with other scales",
        lambda: zpoq.verify("p_fx7.json", "vk_fx10.json", allow_dev=True))

# --- compiled circuits (compile_circuit) ---------------------------------------
sc = zpoq.gen_settings("s_c.json", input_visibility="private", output_visibility="public", param_visibility="fixed")
info = zpoq.compile_circuit("a.onnx", "a.zpoq", sc)
check(f"compile_circuit: {info['steps']} steps, {info['constants']} constants, {info['bytes']} bytes", info["bytes"] > 0)
zpoq.setup("a.onnx", sc, "vk_c_onnx.json")
zpoq.setup("a.zpoq", sc, "vk_c_circuit.json")
vk1, vk2 = (json.loads(Path(f).read_text()) for f in ("vk_c_onnx.json", "vk_c_circuit.json"))
check("vk from the ONNX file == vk from the compiled circuit", vk1 == vk2)
check("compile_circuit's arch hash is the vk's", info["arch_hash"] == vk1["arch_hash"])
zpoq.prove("a.zpoq", sc, "input.json", "p_c_circuit.json")
zpoq.prove("a.onnx", sc, "input.json", "p_c_onnx.json")
v1 = zpoq.verify("p_c_circuit.json", "vk_c_onnx.json", allow_dev=True)
v2 = zpoq.verify("p_c_onnx.json", "vk_c_circuit.json", allow_dev=True)
check("proof from the circuit verifies against the ONNX vk, and vice versa; same outputs",
      v1["outputs"] == v2["outputs"] and v1["params"] == v2["params"])
cyc_onnx = zpoq.execute("a.onnx", sc, "input.json")["cycles"]
cyc_circ = zpoq.execute("a.zpoq", sc, "input.json")["cycles"]
check(f"compiled circuit runs in fewer zkVM cycles ({cyc_circ:,} vs {cyc_onnx:,} from ONNX)", cyc_circ * 5 < cyc_onnx)
# A circuit compiled from other weights (same architecture) breaks "fixed".
zpoq.compile_circuit("b.onnx", "b.zpoq", sc)
zpoq.prove("b.zpoq", sc, "input.json", "p_c_b.json")
rejects("fixed: circuit with other weights", lambda: zpoq.verify("p_c_b.json", "vk_c_onnx.json", allow_dev=True))
# A circuit compiled at other scales is refused with these settings.
s10 = zpoq.gen_settings("s_c10.json", param_visibility="fixed", input_scale=10, param_scale=10)
zpoq.compile_circuit("a.onnx", "a10.zpoq", s10)
rejects("circuit compiled at other scales than the settings'", lambda: zpoq.prove("a10.zpoq", sc, "input.json", "x.json"))
# Tampering with one byte of the circuit file changes what the proof commits to.
raw = bytearray(Path("a.zpoq").read_bytes())
raw[-40] ^= 1
Path("t.zpoq").write_bytes(bytes(raw))
try:
    zpoq.prove("t.zpoq", sc, "input.json", "p_t.json")
    rejects("tampered circuit", lambda: zpoq.verify("p_t.json", "vk_c_onnx.json", allow_dev=True))
except zpoq.ZpoqError as e:
    check(f"tampered circuit refused at load ({str(e).splitlines()[-1][:60]})", True)

# --- witnesses (gen_witness / check_witness) ------------------------------------
sw = zpoq.gen_settings("s_w.json", input_visibility="hashed", output_visibility="hashed", param_visibility="hashed")
zpoq.compile_circuit("a.onnx", "a_w.zpoq", sw)
salt = "ab" * 16
w = zpoq.gen_witness("input.json", "a_w.zpoq", "witness.json", settings=sw, salt=salt)
check("witness lists the private inputs as quantized integers",
      w["inputs"] == [[64, -128, 32, 256]] and w["input_scales"] == [7])
check("witness pretty_elements rescale them", w["pretty_elements"]["rescaled_inputs"] == [["0.5", "-1", "0.25", "2"]])
check("witness outputs are the fixed-point outputs (3 values at scale 7)", len(w["outputs"][0]) == 3 and w["output_scales"] == [7])
m = zpoq.mock("a_w.zpoq", sw, "input.json", salt=salt)
check("witness processed hashes == what a proof commits (mock)",
      m["inputs"]["sha256"] == w["processed_inputs"]["sha256"]
      and m["outputs"]["sha256"] == w["processed_outputs"]["sha256"]
      and m["params"]["sha256"] == w["processed_params"]["sha256"])
zpoq.prove("a_w.zpoq", sw, proof_path="p_w.json", witness="witness.json")
check("prove(witness=) commits exactly the witness's public part",
      json.loads(Path("p_w.json").read_text())["public"] == w["public"])
rep = zpoq.check_witness("p_w.json", "witness.json", allow_dev=True)
check(f"check_witness: proof matches witness ({len(rep['checks'])} checks)", rep["consistent"])
# Edit one input value in the witness: its own hash no longer matches.
w2 = json.loads(Path("witness.json").read_text())
w2["inputs"][0][0] += 1
Path("witness_edited.json").write_text(json.dumps(w2))
rejects("check_witness: edited witness value", lambda: zpoq.check_witness("p_w.json", "witness_edited.json", allow_dev=True))
# A proof of different inputs does not match the witness.
Path("input2.json").write_text(json.dumps({"input_data": [[0.5, -1.0, 0.25, 2.5]]}))
zpoq.prove("a_w.zpoq", sw, "input2.json", "p_w2.json", salt=salt)
rejects("check_witness: proof of other inputs", lambda: zpoq.check_witness("p_w2.json", "witness.json", allow_dev=True))
rejects("prove(witness=) with a different model file", lambda: zpoq.prove("b.onnx", sw, proof_path="x.json", witness="witness.json"))
# With private inputs, the witness still shows them; the proof does not.
sp = zpoq.gen_settings("s_wp.json", input_visibility="private", output_visibility="public", param_visibility="fixed")
wp = zpoq.gen_witness("input.json", "a.onnx", "witness_p.json", settings=sp)
zpoq.prove("a.onnx", sp, proof_path="p_wp.json", witness="witness_p.json")
rp = zpoq.check_witness("p_wp.json", "witness_p.json", allow_dev=True)
check("private inputs: in the witness, not in the proof, report says so",
      wp["inputs"] == [[64, -128, 32, 256]] and json.loads(Path("p_wp.json").read_text())["public"]["inputs"] == "hidden"
      and rp["consistent"] and any("private" in c["detail"] for c in rp["checks"] if c["item"] == "inputs"))

# --- per-tensor input hashes (input_hash_mode) ----------------------------------
def tensor_hash(tensors, salt_hex=""):
    """The documented SHA-256 of a list of fixed-point tensors, computed here
    independently of zpoq. Each tensor is (dims, scale, integers)."""
    s = bytes.fromhex(salt_hex)
    buf = b"zpoq/tensors/v1" + struct.pack("<I", len(s)) + s + struct.pack("<I", len(tensors))
    for dims, scale, values in tensors:
        buf += struct.pack(f"<BiI{len(dims)}Q{len(values)}q", 2, scale, len(dims), *dims, *values)
    return hashlib.sha256(buf).hexdigest()


class Aggregator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(3, 3)

    def forward(self, left, right, nonce):
        return self.lin(left - right) + nonce.sum()


# Two leaf proofs, one output each, feeding a three-input aggregator.
hashed = dict(input_visibility="hashed", output_visibility="hashed", param_visibility="fixed")
s_comb = zpoq.gen_settings("s_comb.json", **hashed)
s_each = zpoq.gen_settings("s_each.json", input_hash_mode="per_tensor", **hashed)
leaves = []
for i, (onnx, inp) in enumerate([("a.onnx", "input.json"), ("b.onnx", "input2.json")]):
    zpoq.setup(onnx, s_comb, f"vk_leaf{i}.json")
    lw = zpoq.gen_witness(inp, onnx, f"w_leaf{i}.json", settings=s_comb, salt=salt)
    zpoq.prove(onnx, s_comb, proof_path=f"p_leaf{i}.json", witness=f"w_leaf{i}.json")
    leaves.append((lw, zpoq.verify(f"p_leaf{i}.json", f"vk_leaf{i}.json", allow_dev=True)["outputs"]["sha256"]))

torch.manual_seed(2)
quiet_export(Aggregator(), "agg.onnx", "_.json", (torch.zeros(1, 3), torch.ones(1, 3), torch.ones(1, 2)))
nonce = [0.125, -3.0]
agg_data = [[float(v) for v in lw["pretty_elements"]["rescaled_outputs"][0]] for lw, _ in leaves] + [nonce]
Path("agg.json").write_text(json.dumps({"input_data": agg_data}))
zpoq.compile_circuit("agg.onnx", "agg.zpoq", s_each)
for name, s in (("each", s_each), ("comb", s_comb)):
    zpoq.setup("agg.zpoq", s, f"vk_agg_{name}.json")
    zpoq.gen_witness("agg.json", "agg.zpoq", f"w_agg_{name}.json", settings=s, salt=salt)
    zpoq.prove("agg.zpoq", s, proof_path=f"p_agg_{name}.json", witness=f"w_agg_{name}.json")
v_each, v_comb = (zpoq.verify(f"p_agg_{n}.json", f"vk_agg_{n}.json", allow_dev=True) for n in ("each", "comb"))
agg_tensors = [([1, len(d)], 7, [round(f * 128) for f in d]) for d in agg_data]
each = v_each["inputs"]["sha256"]
check("per_tensor: three input hashes, each the hash of that input alone, in order",
      each == [tensor_hash([t], salt) for t in agg_tensors])
check("per_tensor: each leaf's output hash == the aggregator's matching input hash", each[:2] == [h for _, h in leaves])
check("per_tensor: same hashes from a native run",
      zpoq.mock("agg.zpoq", s_each, "agg.json", salt=salt, native=True)["inputs"]["sha256"] == each)
check("per_tensor: the mode is public and in the vk; journal version 4",
      v_each["settings"]["input_hash_mode"] == "per_tensor" and v_each["version"] == 4
      and json.loads(Path("vk_agg_each.json").read_text())["settings"] == v_each["settings"])
check("combined (default): one hash over all inputs, no mode in the settings, journal version 3",
      v_comb["inputs"] == {"sha256": tensor_hash(agg_tensors, salt)}
      and "input_hash_mode" not in v_comb["settings"] and v_comb["version"] == 3)
check("both modes: same output and architecture hashes",
      v_each["outputs"] == v_comb["outputs"] and v_each["arch_hash"] == v_comb["arch_hash"])
Path("agg_bad.json").write_text(json.dumps({"input_data": [agg_data[0], [agg_data[1][0] + 1 / 128, *agg_data[1][1:]], nonce]}))
zpoq.prove("agg.zpoq", s_each, "agg_bad.json", "p_agg_bad.json", salt=salt)
bad_hashes = zpoq.verify("p_agg_bad.json", "vk_agg_each.json", allow_dev=True)["inputs"]["sha256"]
check("per_tensor: changing one input by 1/128 breaks that link only",
      [p == q for p, q in zip(bad_hashes, each)] == [True, False, True])
rejects("per_tensor proof against a combined vk", lambda: zpoq.verify("p_agg_each.json", "vk_agg_comb.json", allow_dev=True))
rejects("combined proof against a per_tensor vk", lambda: zpoq.verify("p_agg_comb.json", "vk_agg_each.json", allow_dev=True))
check("check_witness: per_tensor proof and witness", zpoq.check_witness("p_agg_each.json", "w_agg_each.json", allow_dev=True)["consistent"])
try:
    zpoq.check_witness("p_agg_bad.json", "w_agg_each.json", allow_dev=True)
    check("check_witness: per_tensor proof of other inputs -- was accepted", False)
except zpoq.ZpoqError as e:
    check("check_witness: names the input that differs", "inputs: tensors [1]" in str(e))
w3 = json.loads(Path("w_agg_each.json").read_text())
w3["inputs"][2][0] += 1
Path("w_agg_edited.json").write_text(json.dumps(w3))
rejects("check_witness: edited per_tensor witness", lambda: zpoq.check_witness("p_agg_each.json", "w_agg_edited.json", allow_dev=True))
rejects("per_tensor without hashed inputs", lambda: zpoq.gen_settings("x.json", input_hash_mode="per_tensor"))
rejects("unknown input_hash_mode", lambda: zpoq.gen_settings("x.json", input_hash_mode="each", **hashed))
bad_s = json.loads(Path(s_each).read_text())
bad_s["run_args"]["input_hash_mode"] = "each"
Path("s_bad_mode.json").write_text(json.dumps(bad_s))
rejects("unknown input_hash_mode in settings.json", lambda: zpoq.setup("agg.zpoq", "s_bad_mode.json", "x.json"))
bad_s["run_args"]["input_hash_mode"] = "combined"
Path("s_explicit.json").write_text(json.dumps(bad_s))
zpoq.setup("agg.zpoq", "s_explicit.json", "vk_explicit.json")
check("explicit \"combined\" gives the same vk as leaving it out",
      Path("vk_explicit.json").read_text() == Path("vk_agg_comb.json").read_text())

# --- per-tensor output hashes (output_hash_mode) -------------------------------
class Splitter(torch.nn.Module):
    """One input, two outputs: a proof whose outputs feed two inputs of another."""
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(4, 3)
        self.b = torch.nn.Linear(4, 3)

    def forward(self, x):
        return self.a(x), self.b(x)


torch.manual_seed(3)
quiet_export(Splitter(), "split.onnx", "_.json", (torch.zeros(1, 4),))
s_out_each = zpoq.gen_settings("s_out_each.json", output_hash_mode="per_tensor", **hashed)
s_both_each = zpoq.gen_settings("s_both_each.json", input_hash_mode="per_tensor", output_hash_mode="per_tensor", **hashed)
zpoq.compile_circuit("split.onnx", "split.zpoq", s_out_each)
for name, s in (("each", s_out_each), ("comb", s_comb)):
    zpoq.setup("split.zpoq", s, f"vk_split_{name}.json")
    zpoq.gen_witness("input.json", "split.zpoq", f"w_split_{name}.json", settings=s, salt=salt)
    zpoq.prove("split.zpoq", s, proof_path=f"p_split_{name}.json", witness=f"w_split_{name}.json")
vs_each, vs_comb = (zpoq.verify(f"p_split_{n}.json", f"vk_split_{n}.json", allow_dev=True) for n in ("each", "comb"))
ws = json.loads(Path("w_split_each.json").read_text())
out_tensors = [(d, sc, v) for d, sc, v in zip(ws["output_dims"], ws["output_scales"], ws["outputs"])]
out_each = vs_each["outputs"]["sha256"]
check("output per_tensor: two output hashes, each the hash of that output alone, in order",
      out_each == [tensor_hash([t], salt) for t in out_tensors])
check("output per_tensor: the mode is public and in the vk; journal version 4",
      vs_each["settings"]["output_hash_mode"] == "per_tensor" and vs_each["version"] == 4
      and "input_hash_mode" not in vs_each["settings"]
      and json.loads(Path("vk_split_each.json").read_text())["settings"] == vs_each["settings"])
check("output combined (default): one hash over all outputs, journal version 3",
      vs_comb["outputs"] == {"sha256": tensor_hash(out_tensors, salt)}
      and "output_hash_mode" not in vs_comb["settings"] and vs_comb["version"] == 3)
check("output per_tensor: same input and architecture hashes as combined",
      vs_each["inputs"] == vs_comb["inputs"] and vs_each["arch_hash"] == vs_comb["arch_hash"])
check("output per_tensor: same hashes from a native run",
      zpoq.mock("split.zpoq", s_out_each, "input.json", salt=salt, native=True)["outputs"]["sha256"] == out_each)
# Chain: the splitter's two outputs are the aggregator's first two inputs.
chain_data = [[float(v) for v in o] for o in ws["pretty_elements"]["rescaled_outputs"]] + [nonce]
Path("chain.json").write_text(json.dumps({"input_data": chain_data}))
zpoq.setup("agg.zpoq", s_both_each, "vk_agg_both.json")
zpoq.gen_witness("chain.json", "agg.zpoq", "w_agg_both.json", settings=s_both_each, salt=salt)
zpoq.prove("agg.zpoq", s_both_each, proof_path="p_agg_both.json", witness="w_agg_both.json")
v_both = zpoq.verify("p_agg_both.json", "vk_agg_both.json", allow_dev=True)
check("output per_tensor: each output hash == the next proof's matching per-tensor input hash",
      v_both["inputs"]["sha256"][:2] == out_each)
check("inputs and outputs both per_tensor: one hash per tensor on each side, journal version 4",
      len(v_both["inputs"]["sha256"]) == 3 and len(v_both["outputs"]["sha256"]) == 1 and v_both["version"] == 4
      and v_both["settings"]["input_hash_mode"] == v_both["settings"]["output_hash_mode"] == "per_tensor")
check("a single output: per-tensor list == [combined hash] for the same run",
      zpoq.mock("agg.zpoq", s_both_each, "agg.json", salt=salt, native=True)["outputs"]["sha256"]
      == [zpoq.mock("agg.zpoq", s_each, "agg.json", salt=salt, native=True)["outputs"]["sha256"]])
rejects("output per_tensor proof against a combined vk", lambda: zpoq.verify("p_split_each.json", "vk_split_comb.json", allow_dev=True))
rejects("output combined proof against a per_tensor vk", lambda: zpoq.verify("p_split_comb.json", "vk_split_each.json", allow_dev=True))
check("check_witness: output per_tensor proof and witness",
      zpoq.check_witness("p_split_each.json", "w_split_each.json", allow_dev=True)["consistent"])
w4 = json.loads(Path("w_split_each.json").read_text())
w4["outputs"][1][0] += 1
Path("w_split_edited.json").write_text(json.dumps(w4))
rejects("check_witness: edited output in a per_tensor witness",
        lambda: zpoq.check_witness("p_split_each.json", "w_split_edited.json", allow_dev=True))
rejects("output per_tensor without hashed outputs", lambda: zpoq.gen_settings("x.json", output_hash_mode="per_tensor"))
rejects("unknown output_hash_mode", lambda: zpoq.gen_settings("x.json", output_hash_mode="each", **hashed))
bad_o = json.loads(Path(s_out_each).read_text())
bad_o["run_args"]["output_hash_mode"] = "each"
Path("s_bad_out_mode.json").write_text(json.dumps(bad_o))
rejects("unknown output_hash_mode in settings.json", lambda: zpoq.setup("split.zpoq", "s_bad_out_mode.json", "x.json"))
bad_o["run_args"]["output_hash_mode"] = "combined"
Path("s_out_explicit.json").write_text(json.dumps(bad_o))
zpoq.setup("split.zpoq", "s_out_explicit.json", "vk_out_explicit.json")
check("explicit output \"combined\" gives the same vk as leaving it out",
      Path("vk_out_explicit.json").read_text() == Path("vk_split_comb.json").read_text())

# examples/sample_proof was made before input_hash_mode existed.
sample = ROOT / "examples" / "sample_proof"
old = zpoq.verify(sample / "proof.json", sample / "vk.json")
swit = json.loads((sample / "witness.json").read_text())
now = zpoq.mock(sample / "network.zpoq", sample / "settings.json", sample / "input.json", salt=swit["salt"])
check("older proof (made before input_hash_mode) still verifies; same public values today", old == now)

# --- visibility modes (fixed point) and float mode -----------------------------
for mode in ["private", "public", "hashed"]:
    s = zpoq.gen_settings(f"s_{mode}.json", input_visibility=mode, output_visibility=mode, param_visibility=mode)
    zpoq.setup("a.onnx", s, f"vk_{mode}.json")
    pub = zpoq.prove("a.onnx", s, "input.json", f"p_{mode}.json")
    v = zpoq.verify(f"p_{mode}.json", f"vk_{mode}.json", allow_dev=True)
    if mode == "private":
        check("private: inputs, outputs and params are hidden",
              v["inputs"] == v["outputs"] == v["params"] == "hidden")
    if mode == "public":
        check("public: input revealed", v["inputs"][0]["data"] == [0.5, -1.0, 0.25, 2.0])
        n_vals = sum(len(bytes.fromhex(p["data_hex"])) // 8 for p in v["params"])
        check(f"public: quantized weights revealed ({len(v['params'])} constants, {n_vals} values >= 67 weights)", n_vals >= 67)
    if mode == "hashed":
        m = zpoq.mock("a.onnx", s, "input.json")
        check("hashed: SHA-256 commitments, reproducible natively",
              all("sha256" in v[k] for k in ("inputs", "outputs", "params"))
              and v["inputs"] == m["inputs"] and v["params"] == m["params"])

sf = zpoq.gen_settings("s_float.json", input_visibility="public", output_visibility="public",
                       param_visibility="public", float_mode=True)
zpoq.setup("a.onnx", sf, "vk_float.json")
zpoq.prove("a.onnx", sf, "input.json", "p_float.json")
vf = zpoq.verify("p_float.json", "vk_float.json", allow_dev=True)
check("float mode: output equals PyTorch", max(abs(p - q) for p, q in zip(vf["outputs"][0]["data"], expected)) < 1e-5)
rejects("float-mode proof checked against a fixed-point vk",
        lambda: zpoq.verify("p_float.json", "vk_public.json", allow_dev=True))

rejects("dev-mode proof refused without --allow-dev", lambda: zpoq.verify("p_public.json", "vk_public.json"))
rejects("proof checked against a vk with other settings",
        lambda: zpoq.verify("p_public.json", "vk_hashed.json", allow_dev=True))

zpoq.setup("c.onnx", "s_public.json", "vk_c.json")
rejects("proof checked against a vk for another architecture",
        lambda: zpoq.verify("p_public.json", "vk_c.json", allow_dev=True))


def edited_vk(path, **changes):
    vk = json.loads(Path("vk_public.json").read_text())
    vk.update(changes)
    Path(path).write_text(json.dumps(vk))
    return path


rejects("vk with an unsupported version",
        lambda: zpoq.verify("p_public.json", edited_vk("vk_v2.json", zpoq_vk_version=2), allow_dev=True))
rejects("vk with another hash algorithm",
        lambda: zpoq.verify("p_public.json", edited_vk("vk_alg.json", hash_alg="poseidon"), allow_dev=True))
rejects("vk for another program (image ID)",
        lambda: zpoq.verify("p_public.json", edited_vk("vk_img.json", image_id="00" * 32), allow_dev=True))

# The proof file's image_id is only a label: relabelling the proof to match a
# vk for another program must still fail, on the receipt itself.
relabelled = json.loads(Path("p_public.json").read_text())
relabelled["image_id"] = "00" * 32
Path("p_relabelled.json").write_text(json.dumps(relabelled))
rejects("proof relabelled with the image ID of another program",
        lambda: zpoq.verify("p_relabelled.json", "vk_img.json", allow_dev=True))

fixed = zpoq.gen_settings("s_fixed.json", param_visibility="fixed")
zpoq.setup("a.onnx", fixed, "vk_fixed_a.json")
zpoq.prove("a.onnx", fixed, "input.json", "p_fixed_a.json")
check("fixed: proof with the pinned weights verifies",
      zpoq.verify("p_fixed_a.json", "vk_fixed_a.json", allow_dev=True)["params"] != "hidden")
zpoq.prove("b.onnx", fixed, "input.json", "p_fixed_b.json")
rejects("fixed: same architecture, different weights",
        lambda: zpoq.verify("p_fixed_b.json", "vk_fixed_a.json", allow_dev=True))

salted1 = zpoq.mock("a.onnx", "s_hashed.json", "input.json", salt="00" * 32)
salted2 = zpoq.mock("a.onnx", "s_hashed.json", "input.json", salt="01" * 32)
check("salt changes the input hash", salted1["inputs"] != salted2["inputs"])

for bad, why in [("polycommit", "KZG"), ("hashed/private/0", "proof splitting")]:
    rejects(f"settings: {bad} ({why}) refused", lambda bad=bad: zpoq.gen_settings("x.json", input_visibility=bad))

del os.environ["RISC0_DEV_MODE"]

# --- cryptographic checks, with a real proof ---------------------------------
if len(sys.argv) > 1:
    real = Path(sys.argv[1]).resolve()
    for f in ["network.onnx", "settings.json", "input.json", "vk.json", "proof.json"]:
        shutil.copy(real / f, work / f)
    v = zpoq.verify("proof.json", "vk.json")
    check(f"real proof verifies ({json.loads(Path('proof.json').read_text()).get('receipt_kind', 'succinct')} receipt)",
          v["arch_hash"] == json.loads(Path("vk.json").read_text())["arch_hash"])

    proof = json.loads(Path("proof.json").read_text())
    proof["public"]["outputs"] = [{"dims": [1, 3], "data": [9.0, 9.0, 9.0]}]
    Path("edited.json").write_text(json.dumps(proof))
    check("edited 'public' field is ignored: values come from the receipt",
          zpoq.verify("edited.json", "vk.json")["outputs"] == v["outputs"])

    # Change one byte of a committed value (the architecture hash) inside the
    # receipt's journal, and fix up nothing else.
    receipt = bytearray.fromhex(proof["receipt"])
    target = bytes.fromhex(v["arch_hash"])
    i = receipt.find(target)
    check("found the committed architecture hash inside the receipt", i >= 0)
    receipt[i] ^= 1
    proof["receipt"] = receipt.hex()
    Path("forged.json").write_text(json.dumps(proof))
    rejects("forged journal (one byte changed)", lambda: zpoq.verify("forged.json", "vk.json"))

    if isinstance(v["outputs"], dict) and "sha256" in v["outputs"]:
        native = zpoq.mock("network.onnx", "settings.json", "input.json")
        check("hashed output in the proof equals zpoq mock's hash", native["outputs"] == v["outputs"])

    # The guest receives the input as consecutive little-endian f32s. Single
    # "round" floats such as 0.5 (00 00 00 3f) are too common a byte pattern
    # to test one by one, so look for the whole encoded input, and for each
    # value whose encoding has no run of zero bytes.
    if v["inputs"] == "hidden":
        inp = json.loads(Path("input.json").read_text())["input_data"][0]
        raw = bytes.fromhex(json.loads((real / "proof.json").read_text())["receipt"])
        encoded = b"".join(struct.pack("<f", f) for f in inp)
        distinctive = [f for f in inp if b"\x00\x00" not in struct.pack("<f", f)]
        check(f"private input ({len(encoded)} bytes) does not appear in the proof", encoded not in raw)
        if distinctive:
            check(f"distinctive input values {distinctive} do not appear in the proof",
                  all(struct.pack("<f", f) not in raw for f in distinctive))

print(f"\n{passed} checks passed")
