"""zpoq ("zee-pock"): post-quantum zkML, ezkl-compatible.

Proofs of PyTorch/ONNX inference with ezkl's workflow, settings and fixed
point, on a hash-based (post-quantum) proof system with no trusted setup.
Independent project, not affiliated with Zkonduit (ezkl's authors).

The function names and files follow ezkl:

    zpoq.export(model, sample, "network.onnx", "input.json")
    zpoq.gen_settings("settings.json", input_visibility="private",
                      output_visibility="public", param_visibility="hashed/public")
    zpoq.compile_circuit("network.onnx", "network.zpoq", "settings.json")
    zpoq.gen_witness("input.json", "network.zpoq", "witness.json", settings="settings.json")
    zpoq.mock("network.zpoq", "settings.json", "input.json")
    zpoq.setup("network.zpoq", "settings.json", "vk.json")
    zpoq.prove("network.zpoq", "settings.json", proof_path="proof.json", witness="witness.json")
    zpoq.check_witness("proof.json", "witness.json")
    zpoq.verify("proof.json", "vk.json")

Proofs are RISC Zero STARKs (hash-based), and hashed values use SHA-256.
The work is done by the `zpoq` binary; set ZPOQ_BIN to point at it if it is
not on PATH.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

__all__ = ["export", "gen_settings", "compile_circuit", "gen_witness", "mock", "execute", "setup", "prove",
           "check_witness", "compress", "verify", "ZpoqError"]


class ZpoqError(RuntimeError):
    """The zpoq binary reported an error (e.g. an invalid proof)."""


def _binary() -> str:
    if os.environ.get("ZPOQ_BIN"):
        return os.environ["ZPOQ_BIN"]
    found = shutil.which("zpoq")
    if found:
        return found
    local = Path(__file__).resolve().parents[2] / "target" / "release" / "zpoq"
    if local.exists():
        return str(local)
    raise ZpoqError("zpoq binary not found: build it with `cargo build --release` or set ZPOQ_BIN")


def _run(*args: str) -> str:
    proc = subprocess.run([_binary(), *map(str, args)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise ZpoqError(proc.stderr.strip() or proc.stdout.strip())
    return proc.stdout


def export(model, sample_input, onnx_path="network.onnx", input_path="input.json"):
    """Export a PyTorch model to ONNX and write ezkl's input.json for `sample_input`.

    `sample_input` is a tensor or a tuple of tensors (one per model input).
    """
    import torch

    inputs = sample_input if isinstance(sample_input, tuple) else (sample_input,)
    model.eval()
    torch.onnx.export(model, inputs, onnx_path, external_data=False)
    data = [t.detach().reshape(-1).tolist() for t in inputs]
    Path(input_path).write_text(json.dumps({"input_data": data}))
    return onnx_path, input_path


def gen_settings(settings_path="settings.json", input_visibility="private",
                 output_visibility="public", param_visibility="private",
                 input_scale: int = 7, param_scale: int = 7, scale_rebase_multiplier: int = 1,
                 rebase_scale: int | None = None, float_mode: bool = False,
                 input_hash_mode: str = "combined", output_hash_mode: str = "combined") -> str:
    """Write an ezkl-format settings.json.

    Visibilities: "private", "public", "hashed" (or "hashed/public"), and
    "fixed" for params. Scales work as in ezkl: a value x is stored as the
    integer round(x * 2^scale), so scale 7 gives steps of 1/128 and scale 10
    steps of 1/1024. float_mode=True runs the model in f32 instead.

    input_hash_mode="per_tensor" (with hashed inputs) publishes one hash per
    input tensor instead of one over all of them: public["inputs"]["sha256"]
    is then a list, in the order of the ONNX graph's inputs. Each entry equals
    the output hash of a proof whose only output is that tensor, if both use
    the same salt, so proofs can be chained by comparing hashes.

    output_hash_mode="per_tensor" (with hashed outputs) does the same for the
    outputs: public["outputs"]["sha256"] is a list, one hash per output in the
    order of the ONNX graph's outputs, each equal to the per-tensor input hash
    of the same tensor (same shape, scale and salt) in another proof."""
    args = ["gen-settings", "--settings", settings_path,
            "--input-visibility", input_visibility,
            "--output-visibility", output_visibility,
            "--param-visibility", param_visibility,
            "--input-scale", str(input_scale), "--param-scale", str(param_scale),
            "--scale-rebase-multiplier", str(scale_rebase_multiplier)]
    if rebase_scale is not None:
        args += ["--rebase-scale", str(rebase_scale)]
    if input_hash_mode != "combined":
        args += ["--input-hash-mode", input_hash_mode]
    if output_hash_mode != "combined":
        args += ["--output-hash-mode", output_hash_mode]
    if float_mode:
        args.append("--float")
    _run(*args)
    return settings_path


def compile_circuit(model_path, compiled_path="network.zpoq", settings_path="settings.json",
                    input_path=None) -> dict:
    """Compile an ONNX model for the settings' scales, as ezkl's
    compile_circuit does. The compiled circuit can be passed wherever a model
    path is taken (mock, execute, setup, prove); the zkVM then skips parsing
    and simplifying the ONNX model. input_path only fixes symbolic dimensions
    (otherwise they are 1). Returns a summary (steps, constants, hashes)."""
    args = ["compile-circuit", "--model", model_path, "--settings", settings_path, "--compiled", compiled_path]
    if input_path is not None:
        args += ["--input", input_path]
    return json.loads(_run(*args))


def mock(model_path, settings_path, input_path, salt: str | None = None, optimize: bool = False,
         native: bool = False) -> dict:
    """Return what a proof would make public, by running the guest in the zkVM
    executor (no proof), so hashes match the proof's exactly. native=True runs
    natively instead: faster, but float outputs can differ in the last bits."""
    args = ["mock", "--model", model_path, "--settings", settings_path, "--input", input_path]
    if native:
        args.append("--native")
    if optimize:
        args.append("--optimize")
    if salt:
        args += ["--salt", salt]
    return json.loads(_run(*args))


def execute(model_path, settings_path, input_path, optimize: bool = False) -> dict:
    """Run the model in the zkVM without proving; returns the cycle count.
    Compare optimize=False/True to choose the cheaper option for `prove`."""
    args = ["execute", "--model", model_path, "--settings", settings_path, "--input", input_path]
    if optimize:
        args.append("--optimize")
    return json.loads(_run(*args))


def setup(model_path, settings_path, vk_path="vk.json", input_path=None) -> str:
    """Write the verifying key (program ID, settings, architecture hash, and
    the weights hash when params are "fixed"). model_path is an ONNX file or a
    compiled circuit; both give the same vk. There is no trusted setup."""
    args = ["setup", "--model", model_path, "--settings", settings_path, "--vk", vk_path]
    if input_path is not None:
        args += ["--input", input_path]
    _run(*args)
    return vk_path


def gen_witness(data, model, output="witness.json", settings="settings.json", salt: str | None = None) -> dict:
    """Compute the witness, as ezkl.gen_witness(data, model, output) does, and
    return it as a dict.

    The witness lists every value the model ran on and produced (quantized
    integers with their scales, and "rescaled" real values in
    pretty_elements), private ones included; the SHA-256 of inputs, params and
    outputs ("processed_*"); and exactly what a proof will make public. It is
    computed by running the zkVM program without proving, so it matches a
    proof bit for bit. It contains private data: keep it to yourself."""
    args = ["gen-witness", "--model", model, "--settings", settings, "--input", data, "--witness", output]
    if salt:
        args += ["--salt", salt]
    _run(*args)
    return json.loads(Path(output).read_text())


def check_witness(proof_path, witness_path, allow_dev: bool = False) -> dict:
    """Check that a proof commits to what a witness says: public values equal,
    committed hashes equal the hashes of the witness's values, same settings,
    scales and architecture. Returns the report; raises ZpoqError (with the
    report) if anything differs."""
    args = ["check-witness", "--proof", proof_path, "--witness", witness_path]
    if allow_dev:
        args.append("--allow-dev")
    proc = subprocess.run([_binary(), *map(str, args)], capture_output=True, text=True)
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise ZpoqError(proc.stderr.strip() or proc.stdout.strip())
    if proc.returncode != 0 or not report.get("consistent"):
        failed = [f"{c['item']}: {c['detail']}" for c in report.get("checks", []) if not c["ok"]]
        err = ZpoqError("proof and witness differ: " + "; ".join(failed))
        err.report = report
        raise err
    return report


def prove(model_path, settings_path, input_path=None, proof_path="proof.json", salt: str | None = None,
          segment_po2: int = 19, receipt: str = "succinct", optimize: bool = False, witness=None) -> dict:
    """Prove inference and write proof.json. Returns the proof's public values.

    `segment_po2` trades memory for speed: 18 fits in ~4 GB, 20 needs ~16 GB.
    `receipt="composite"` skips recursion (faster, larger, reveals the segment count).
    With `witness=` (from gen_witness), the input data and salt come from the
    witness and the proof must commit exactly what the witness says."""
    args = ["prove", "--model", model_path, "--settings", settings_path,
            "--proof", proof_path, "--segment-po2", str(segment_po2), "--receipt", receipt]
    if witness is not None:
        # As ezkl.prove(witness, ...): input data and salt come from the
        # witness, and the proof must commit exactly what it says.
        args += ["--witness", witness]
    elif input_path is not None:
        args += ["--input", input_path]
    else:
        raise ZpoqError("prove needs input_path or witness")
    if salt:
        args += ["--salt", salt]
    if optimize:
        args.append("--optimize")
    _run(*args)
    return json.loads(Path(proof_path).read_text())["public"]


def compress(proof_path, out_path) -> str:
    """Turn a composite proof into a succinct one (the recursion step of
    prove(receipt="succinct"), run separately)."""
    _run("compress", "--proof", proof_path, "--out", out_path)
    return out_path


def verify(proof_path, vk_path, allow_dev: bool = False) -> dict:
    """Verify a proof against a vk. Returns its public values; raises
    ZpoqError if the proof is invalid or does not match the vk."""
    args = ["verify", "--proof", proof_path, "--vk", vk_path]
    if allow_dev:
        args.append("--allow-dev")
    return json.loads(_run(*args))["public"]
