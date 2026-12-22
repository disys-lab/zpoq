"""End-to-end example: PyTorch model -> ONNX -> compiled circuit -> post-quantum
proof -> verify.

Fixed point at ezkl's default scales; private input, public output, hashed
(SHA-256) weights.
Run from the repository root:  python3 examples/simple_mlp.py
"""

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import zpoq  # noqa: E402

out = Path("examples/out")
out.mkdir(parents=True, exist_ok=True)

torch.manual_seed(0)
model = torch.nn.Sequential(
    torch.nn.Linear(4, 8),
    torch.nn.ReLU(),
    torch.nn.Linear(8, 3),
)
x = torch.tensor([[0.5, -1.0, 0.25, 2.0]])
print("pytorch output:", model(x).detach().tolist())

onnx, inp = zpoq.export(model, x, out / "network.onnx", out / "input.json")
settings = zpoq.gen_settings(out / "settings.json", input_visibility="private",
                             output_visibility="public", param_visibility="hashed",
                             input_scale=7, param_scale=7)
circuit = out / "network.zpoq"
print("compiled:", zpoq.compile_circuit(onnx, circuit, settings)["steps"], "steps")
print("mock:", zpoq.mock(circuit, settings, inp)["outputs"])
vk = zpoq.setup(circuit, settings, out / "vk.json")
print("zkVM cycles:", zpoq.execute(circuit, settings, inp)["cycles"])

# A real proof of this compiled model takes seconds (README, "Performance").
# RISC0_DEV_MODE=1 makes a fake proof for a quick run-through.
dev = bool(os.environ.get("RISC0_DEV_MODE"))
zpoq.prove(circuit, settings, inp, out / "proof.json", segment_po2=18)
public = zpoq.verify(out / "proof.json", vk, allow_dev=dev)
print("verified" + (" (DEV MODE: fake proof)" if dev else "") + ". public values:")
print("  settings:", public["settings"])
print("  inputs:  ", public["inputs"])
print("  params:  ", public["params"])
print("  outputs: ", public["outputs"])
