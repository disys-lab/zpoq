# zpoq — post-quantum zkML, ezkl-compatible

*zpoq is pronounced "zee-pock".*

> [!CAUTION]
> **Research prototype — not for production use. Code interfaces and behavior
> are subject to change and backward compatibility is not always guaranteed.**
> zpoq is an early port of ezkl's workflow to a post-quantum proof system. It
> has not been audited, fuzzed, or independently reviewed, and it has not seen
> real use. Treat every result as provisional. See
> [Security model](#security-model) for what is known to be missing.

> zpoq is an independent project. It is **not affiliated with or endorsed by
> Zkonduit**, the authors of ezkl. "ezkl" is used here only to describe
> compatibility with ezkl's settings, file formats and fixed-point arithmetic.
> zpoq contains no ezkl code.

zpoq proves that an ONNX model (for example one exported from PyTorch) produced a
given output, with ezkl's workflow and settings, but with a **post-quantum proof
system**: the model runs inside the [RISC Zero](https://risczero.com) zkVM using
[tract](https://github.com/sonos/tract), and the proof is a hash-based STARK. It
does not rely on BN254, pairings or KZG.

It is a prototype: it runs end to end, with a test suite and a differential
comparison against ezkl's outputs (see "Tests").

## What stays the same as ezkl

| | ezkl | zpoq |
|---|---|---|
| Model input | `network.onnx` | the same file |
| Input data | `input.json` (`input_data`) | the same file |
| Settings | `settings.json` (`run_args.*_visibility`, `input_scale`, `param_scale`, `scale_rebase_multiplier`, `rebase_scale`) | the same file and spelling |
| Arithmetic | fixed point at the given scales | the same fixed point, integer for integer (see "Fixed point") |
| Visibility modes | private, public, hashed, fixed, polycommit | private, public, hashed, fixed (polycommit is KZG, so not supported) |
| Commands | gen_settings, compile_circuit, gen_witness, mock, setup, prove, verify | the same names, plus check_witness |
| Witness | `witness.json` with `pretty_elements` and `processed_*` | the same layout (see "Witnesses") |
| Compiled circuit | `network.ezkl` | `network.zpoq` (see "Compiled circuits") |

What changes: the proof format, the verifying key, and the hash function
(SHA-256 instead of Poseidon over BN254), so hashes and proofs are not
interchangeable with ezkl's. There is no SRS and no trusted setup.

## How it works

```
PyTorch ──torch.onnx.export──▶ network.onnx ──compile_circuit (host)──▶ network.zpoq
                                     │                                     │
input.json, settings.json ───────────┼─────────────────────────────────────┤
                                     ▼                                     ▼
              ┌──────────────────── RISC Zero zkVM (guest) ───────────────────┐
              │ 0. (ONNX given) load + simplify with tract, compile ──┐        │
              │ 1. hash the circuit's architecture and its constants ◀┘        │
              │ 2. execute the circuit on integers                             │
              │ 3. commit to the journal, per settings:                        │
              │    public → values, hashed → SHA-256, private → nothing        │
              └────────────────────────────────────────────────────────────────┘
                                             ▼
                       proof.json (STARK receipt + journal)
```

One guest program serves every model, so its program hash (the image ID) is
the same for all of them. What identifies the model is the **architecture
hash**: in fixed point, the SHA-256 of the compiled circuit with every
constant's values removed (operations, shapes, scales); in float mode, of the
ONNX graph with every weight's data removed. That is the counterpart of
ezkl's verifying key, which fixes the circuit but, unless params are `fixed`,
not the weights.

### Fixed point (ezkl's scales)

As in ezkl, the model runs on integers. A real value x is stored as the
integer `round(x * 2^scale)` (rounding half away from zero) and read back as
`integer / 2^scale`. Scale 7 gives steps of 1/128, scale 10 steps of 1/1024
(about three decimal places). The settings are ezkl's, with its defaults:

| setting | default | meaning |
|---|---|---|
| `input_scale` | 7 | scale of the inputs |
| `param_scale` | 7 | scale of the weights and other constants |
| `scale_rebase_multiplier` | 1 | results above `rebase_scale * multiplier` are rescaled |
| `rebase_scale` | none: `max(input_scale, param_scale)` | the scale results are brought back to |

The rules follow ezkl's source:

- constants are quantized at `param_scale`, or, if used by one node only, at
  the largest scale among that node's inputs;
- matmul/einsum, conv and multiply add their input scales (7 + 7 = 14), and a
  conv's bias is quantized directly at the conv's output scale;
- add, subtract, max/min, concat and comparisons first multiply lower-scale
  inputs up to the highest scale;
- whenever a result's scale exceeds the rebase target, it is divided by the
  power of two that brings it back, rounding half away from zero;
- nonlinear functions (sigmoid, tanh, exp, softmax, GELU, ...) are computed on
  the dequantized value in f64 and quantized at the input's scale, as ezkl's
  lookup tables are;
- mean and average pooling divide with rounding; casts to integer types
  truncate but keep the scale.

The model is first loaded and simplified ("decluttered") by tract, as ezkl
does, then compiled into a circuit (`core/src/circuit.rs`, next section) that
runs on integers. Weights and inputs are quantized from their f32 bits with
integer operations only (exact: scaling by a power of two loses nothing), so
no software floating point is spent on them.

**Checked against ezkl.** `core/examples/qrun.rs` runs the fixed-point path
natively, and `tests/compare_ezkl.py` compares its output integers with ezkl's
(`gen_witness`, ezkl 23.0.5 from PyPI) on every example model in ezkl's
repository, at scales 7/7. Of the 110 models ezkl itself can run:

| result | models |
|---|---|
| identical integers | 92 |
| identical values, ezkl labels the output scale differently | 2 (`1l_topk`, `scatter_nd`) |
| within 1–2 units in the last place | 6: softmax, layer norm, rsqrt, softplus and two GELUs, which ezkl builds from its own multi-step approximations |
| ezkl's own output is wrong | 1 (`1l_mean`: the mean is 49.97 = 6396 at scale 7; ezkl gives 0) |
| not supported in fixed point | 7: LSTM/GRU (3 models + 1 scan), transposed conv (2), bit shifts (1) |
| example data does not match the model | 2 (`arange`, `bitwise_ops`) |

**Float mode.** `gen-settings --float` (Python: `float_mode=True`) writes no
scales, and the model then runs in f32 with tract (zpoq's original mode,
before fixed point was added). A settings file without `input_scale` is treated the same way.

### Compiled circuits (`compile_circuit`)

As in ezkl, a model can be compiled once on the host:

```
zpoq compile-circuit --model network.onnx --settings settings.json --compiled network.zpoq
```

`compile` (`core/src/circuit.rs`) walks the simplified tract graph once,
without data, and makes every fixed-point decision in advance: each constant's
scale (and its quantized values), every multiply-up to a common scale, every
rebase, the geometry of each einsum and convolution. Scales depend only on the
settings and the graph, never on the data, so nothing is lost. The result is a
flat list of steps on value slots:

- `Const` (load a quantized constant), `Upscale` (×2^k), `Rebase` (÷2^k, rounded);
- integer `Einsum` and `Conv` with precomputed geometry;
- `Map` (neg, abs, square, sign, truncating cast, ...), `DivConst`, `DivRound`;
- `Tract(op)`: a tract data-movement or comparison op (reshape, slice,
  gather, concat, pooling, reduce, ...) run on the integers, identified by
  name and parameters;
- `TractFloat(op, scale)`: a nonlinear op (sigmoid, softmax, ...) run on the
  dequantized values and quantized back, like ezkl's lookup tables.

The file is `"ZPOQCIRC"` followed by the circuit in postcard encoding: 219
bytes for the test MLP, 62 KB for LeNet-5 (62k weights).

`mock`, `execute`, `setup` and `prove` take either the ONNX file or the
compiled circuit as `--model`. The zkVM always executes a circuit: when given
ONNX, it compiles it itself first, with the same code, so both give the
**same circuit and the same hashes**. A vk made from the ONNX file verifies
proofs made from the compiled circuit and vice versa (tested). What changes is
the cost: running a precompiled circuit skips parsing and simplifying the ONNX
model inside the zkVM (see "Performance").

Symbolic input dimensions (a batch size) are fixed at compile time: from
`--input` if given, otherwise 1, as ezkl does. A circuit is tied to its scale
settings; using it with settings at other scales is refused.

Checked: on all 117 of ezkl's example models, the compiled path gives the same
integers as the previous (uncompiled) fixed-point evaluator, which is what the
ezkl comparison above was run on, and saving and reloading the circuit file
changes nothing.

### Witnesses (`gen_witness`, `check_witness`)

As in ezkl, `gen_witness` writes a `witness.json` with everything behind a
proof:

| field | contents |
|---|---|
| `inputs`, `outputs` | the integers the model ran on and produced (fixed point), whatever their visibility |
| `input_scales`, `output_scales`, `input_dims`, `output_dims` | their scales and shapes |
| `pretty_elements.rescaled_inputs` / `rescaled_outputs` | the same as real values (integer / 2^scale), as strings, as in ezkl |
| `processed_inputs` / `processed_params` / `processed_outputs` | the SHA-256 of each group (with the salt for inputs and outputs), computed whatever the visibility; ezkl's are Poseidon |
| `public` | exactly what a proof will make public |
| `input_data`, `salt`, `settings`, `quant`, `arch_hash`, `model_sha256` | what is needed to prove from the witness and to check it |

It is computed by running the zkVM program itself in a witness mode (no
proof), so every integer and hash is bit for bit what a proof will contain,
nonlinear functions included. A witness-mode output starts with a
`ZPOQWITN` header, so it can never be read as a journal or verify as a proof.
For the test MLP, the witness's integers and rescaled strings are identical to
ezkl's `gen_witness` output for the same model, input and scales.

**The witness contains private values.** It is for the prover's own debugging;
never share it.

- `prove --witness witness.json` (Python: `prove(..., witness="witness.json")`)
  proves from the witness, as ezkl's `prove` does: it uses the witness's input
  data and salt, refuses a different model file or settings, and refuses to
  write a proof that does not commit exactly the witness's `public` part.
- `check-witness --proof proof.json --witness witness.json` checks a proof
  against a witness: the receipt is valid, the settings, scales and
  architecture match, public values equal the witness's, and every committed
  hash equals the hash of the witness's values. It also recomputes the
  witness's own hashes from its listed values, so an edited witness is caught.
  It prints a report and exits non-zero (Python: raises, naming what differs)
  on any mismatch. This is the "does this proof really contain the inputs I
  think" check.

### What the verifier sees

The proof always makes public:

- the three visibility settings, e.g. `{"input_visibility": "private", ...}`
- the scale settings (`input_scale`, `param_scale`, `scale_rebase_multiplier`,
  `rebase_scale`), or null in float mode; ezkl's verifying key fixes them too
- the architecture hash
- the hash algorithm (`sha256`) and a format version
- `input_hash_mode` and `output_hash_mode`, each if it is `per_tensor`

and then, per setting:

| setting | inputs / outputs | params (weights) |
|---|---|---|
| `private` | nothing | nothing ("some weights for this architecture", as in ezkl) |
| `public` | the values (fixed point: the integers, their scale, and value / 2^scale) | the weights |
| `hashed` (`hashed/public`) | SHA-256: one over all inputs (or one per input, see "Per-input hashes") and one over all outputs | SHA-256 |
| `fixed` | not allowed | SHA-256, which the vk pins |

Everything else stays with the prover: private values, intermediate
activations, scales and shapes, and the original of anything hashed.

### What the verifier checks

`verify` checks, in order:

1. the vk is in a format this build understands (`zpoq_vk_version`) and uses
   SHA-256 (`hash_alg`);
2. the STARK is valid for the image ID in `vk.json` (dev-mode proofs are refused);
3. the journal's version and hash algorithm are the expected ones;
4. the journal's visibility settings (with the hash modes) and scale
   settings equal the vk's;
5. the architecture hash equals the vk's;
6. with `fixed` params, the weights hash equals the vk's.

The image ID always comes from the vk. The `image_id` field of `proof.json` is
only a label: when it differs from the vk's, `verify` stops early with a clear
message (the proof was made by another build or version of zpoq), but
relabelling a proof does not help, because the receipt itself is checked
against the vk's image ID. Likewise, the public values are always read from
the verified receipt, never from the `public` field of `proof.json` (that
field is there for convenience only).

`verify` does not compare the committed values with anything: it returns them,
and the caller decides whether they are the expected ones (for a hashed input,
by hashing their own copy of it). `check-witness` does this comparison against
a witness.

**Compared with ezkl's `verify`.** Each check has a counterpart in ezkl's: the
circuit is identified by the verifier's own vk (in zpoq, image ID plus
architecture hash), the public values are those the proof itself
authenticates, settings mismatches fail, `fixed` weights are pinned by the vk,
and comparing the public values with expected ones is left to the caller. zpoq
is stricter in four places: ezkl's `pretty_public_inputs` in the proof file
are not verified (zpoq ignores the file's `public` field and reads the
journal); zpoq refuses dev-mode (fake) proofs; it checks journal and vk
versions; and there is no SRS to trust. In both, the vk must come from a
source the verifier trusts.

### Hashes

All hashes are SHA-256 with fixed encodings, so anyone can recompute them.
`zpoq mock` runs the same guest program in the zkVM executor (no proof), so its
hashes match a proof's exactly:

- tensors: `"zpoq/tensors/v1"`, salt (u32 length + bytes, empty if none), u32
  count, then per tensor, all little-endian, in the order of the ONNX graph's
  inputs/outputs: fixed point `u8 2 | i32 scale | u32 rank | u64 dims | i64
  integers`, or f32 (float mode) `u8 1 | u32 rank | u64 dims | f32 values`.
  As in ezkl, hashed inputs and outputs are hashes of the quantized integers;
- params: `"zpoq/params/v1"`, u32 count, then per parameter: name, i32 data
  type, u32 rank, i64 dims, data (u32 length + little-endian bytes). In fixed
  point the parameters are the circuit's constants in order (quantized weights
  as i64 at their scale, named `const<i>/fixed/scale<s>`; raw integer and
  float constants likewise); in float mode, the ONNX initializers;
- architecture: fixed point `"zpoq/circuit-arch/v1"` followed by the circuit
  (postcard) with every constant's values removed; float mode `"zpoq/arch/v1"`
  followed by the ONNX protobuf with initializer data removed.

Hashed inputs and outputs can take a salt (`--salt <hex>`), so a hash of a value
from a small set (a label, a short input) cannot be guessed. ezkl does not
salt, so it is off by default.

**Per-tensor hashes (`input_hash_mode`, `output_hash_mode`).** By default (`"combined"`), hashed
inputs give one hash over all input tensors. With `"input_hash_mode":
"per_tensor"` in `run_args` (`gen-settings --input-hash-mode per_tensor`,
Python `input_hash_mode="per_tensor"`; requires `hashed` inputs), the proof
publishes one hash per input instead, in the order of the ONNX graph's inputs:
`"inputs": {"sha256": ["...", "..."]}`. Each is the tensor hash above of a list
holding only that input (count 1), with the same salt.

`"output_hash_mode": "per_tensor"` (`gen-settings --output-hash-mode
per_tensor`, Python `output_hash_mode="per_tensor"`; requires `hashed`
outputs) does the same for the outputs: `"outputs": {"sha256": ["...", ...]}`,
one hash per output in the order of the ONNX graph's outputs. The two modes are
independent and can be combined.

This lets proofs be chained or arranged in a tree without revealing values: a
per-tensor output hash of one proof equals the per-tensor input hash of the same
tensor in the next proof. With a single output, the combined output hash is
already that tensor's hash, so `output_hash_mode` is only needed for proofs with
several outputs. For the hashes to match, both must
have the same salt, shape and scale. `verify` checks one proof at a time;
comparing the hashes of linked proofs is up to the caller.

- The modes are committed in the proof and in the vk, so a proof made in one
  mode is refused by a vk for the other. Journals with either mode set to
  `per_tensor` have version 4; with both modes at the default, journals keep
  version 3 and are unchanged.
- Inputs are read as 32-bit floats, so hashes may not match if an output's
  integer (value * 2^scale) is larger than 2^24, because it can be rounded.
- With a shared salt, equal tensors have equal hashes, so anyone can see where
  the same tensor is used, within a proof and across proofs. Use a random salt,
  and a new one for each run.

## Installation

zpoq builds from source; the steps below are for Linux x86_64 (tested on
Ubuntu 26.04). You need Rust (stable, via [rustup](https://rustup.rs)) and RISC
Zero's toolchain. The first build takes a while: RISC Zero's prover includes
large C++ (and, for the GPU build, CUDA) kernels.

### Common steps

```bash
git clone https://github.com/disys-lab/zpoq
cd zpoq

# RISC Zero toolchain: the zkVM Rust compiler and r0vm
cargo install rzup
rzup install rust && rzup install r0vm && rzup show

# protoc is needed to build RISC Zero's dependencies
sudo apt-get install -y protobuf-compiler
```

### CPU build

```bash
CARGO_TARGET_DIR=target-cpu cargo build --release -p zpoq
```

Try it on the sample model:

```bash
cd examples/sample_proof
../../target-cpu/release/zpoq setup  --model network.zpoq --settings settings.json --vk /tmp/vk_cpu.json
time ../../target-cpu/release/zpoq prove --model network.zpoq --settings settings.json \
     --input input.json --proof /tmp/proof_cpu.json
../../target-cpu/release/zpoq verify --proof /tmp/proof_cpu.json --vk /tmp/vk_cpu.json
```

### GPU build (NVIDIA, CUDA)

RISC Zero's CUDA prover is a build option of `risc0-zkvm`; zpoq needs no code
change to use it. Requires an NVIDIA driver and the CUDA toolkit. The settings
below are for Ubuntu's packaged CUDA (`nvidia-cuda-toolkit`, installed under
`/usr/lib/cuda`) with CUDA 12.4, which supports gcc up to 13:

```bash
cd ~/zpoq    # the repository root
export CC=/usr/bin/gcc-13
export CXX=/usr/bin/g++-13
export NVCC_CCBIN=/usr/bin/g++-13
export CUDA_PATH=/usr/lib/cuda
export CUDA_LIBRARY_PATH=/usr/lib/cuda
CARGO_TARGET_DIR=target-gpu cargo build --release -p zpoq --features risc0-zkvm/cuda
```

Try it on the sample model:

```bash
cd examples/sample_proof
../../target-gpu/release/zpoq setup  --model network.zpoq --settings settings.json --vk /tmp/vk_gpu.json
time ../../target-gpu/release/zpoq prove --model network.zpoq --settings settings.json \
     --input input.json --proof /tmp/proof_gpu.json
../../target-gpu/release/zpoq verify --proof /tmp/proof_gpu.json --vk /tmp/vk_gpu.json
```

`verify` should print `"verified": true` and `"dev_mode": false`. The two
builds make the same proofs; only proving time differs.

The Python wrapper looks for the binary in `target/release`, so with these
build directories point it at one: `export ZPOQ_BIN=$PWD/target-gpu/release/zpoq`
(from the repository root), or put the binary on `PATH`.

Why these settings:

- `protoc`: with the CUDA feature, RISC Zero's Groth16 prover is compiled too,
  although zpoq never uses it.
- `CC` / `CXX`: the CUDA kernels are compiled through the `cc` crate, which
  passes `-ccbin` from `CXX`, so `NVCC_CCBIN` alone is overridden. Don't use
  nvcc's `-allow-unsupported-compiler` instead.
- `CUDA_LIBRARY_PATH`: the crate that locates CUDA on Linux only looks in
  `/usr/local/cuda*`, `/opt/cuda` and that variable.

#### Measured results

Sample model (`examples/sample_proof`: 4→8→3 MLP, scale 7, hashed input,
public output, fixed weights), succinct receipt, on a Dell Precision 3660
(Intel Core i9-13900K, 24 cores / 32 threads, 61 GB RAM; NVIDIA RTX 4090,
24 GB; Ubuntu 26.04, CUDA 12.4). Every proof verified (`"verified": true`,
`"dev_mode": false`) with the same output `[33, -45, 12]`, which matches
ezkl's `gen_witness`.

| Build | Proving time |
|---|---|
| CPU (`target-cpu`) | 15.0 s |
| GPU (`target-gpu`) | **1.8 s** (2.0 s on the first run) |

Proving time is wall-clock time from `time zpoq prove`. More measurements,
and ezkl on the same machine, are in "Performance".

## Usage

### Python (ezkl-style)

```python
import zpoq

zpoq.export(model, x, "network.onnx", "input.json")        # torch.onnx.export + input.json
zpoq.gen_settings("settings.json", input_visibility="private",
                  output_visibility="public", param_visibility="hashed",
                  input_scale=7, param_scale=7)                # ezkl's defaults
zpoq.compile_circuit("network.onnx", "network.zpoq", "settings.json")
w = zpoq.gen_witness("input.json", "network.zpoq", "witness.json", settings="settings.json")
w["pretty_elements"]["rescaled_outputs"]                    # inspect, debug
zpoq.setup("network.zpoq", "settings.json", "vk.json")
zpoq.prove("network.zpoq", "settings.json", proof_path="proof.json", witness="witness.json")
zpoq.check_witness("proof.json", "witness.json")           # proof commits what the witness says
zpoq.verify("proof.json", "vk.json")                       # returns the public values, or raises
```

`python/zpoq` calls the `zpoq` binary (found on `PATH`, via `ZPOQ_BIN`, or in
`target/release`). See `examples/simple_mlp.py`.

### CLI

```
zpoq gen-settings --settings settings.json --input-visibility private --output-visibility public --param-visibility hashed \
                  [--input-scale 7] [--param-scale 7] [--scale-rebase-multiplier 1] [--rebase-scale N] [--float] [--input-hash-mode per_tensor] [--output-hash-mode per_tensor]
zpoq compile-circuit --model network.onnx --settings settings.json --compiled network.zpoq [--input input.json]
zpoq gen-witness --model network.zpoq --settings settings.json --input input.json --witness witness.json [--salt HEX]
zpoq mock     --model network.zpoq --settings settings.json --input input.json   # public values only; --native for a quick native run
zpoq execute  --model network.zpoq --settings settings.json --input input.json   # cycle count, no proof (ZPOQ_TRACE=1: per stage)
zpoq setup    --model network.zpoq --settings settings.json --vk vk.json
zpoq prove    --model network.zpoq --settings settings.json (--input input.json | --witness witness.json) --proof proof.json [--salt HEX] [--segment-po2 19] [--receipt succinct|composite] [--optimize]
zpoq compress --proof proof.json --out succinct.json   # composite -> succinct, as a separate step
zpoq verify   --proof proof.json --vk vk.json
zpoq check-witness --proof proof.json --witness witness.json
```

`--model` takes an ONNX file or a compiled circuit everywhere. Existing ezkl
`settings.json` files work as they are; fields other than the visibilities and
scales are ignored.

## Layout

```
core/            shared by guest and host: settings, encodings, hashes, model split, tract inference
core/src/quant.rs  fixed-point helpers, ONNX -> simplified graph -> circuit
core/src/circuit.rs  compiled circuits: compiler (ezkl's scale rules), executor, file format, hashes
core/examples/   dev tools: qrun (fixed-point run, native), ops (tract ops per model), qcheck (quantizer check)
methods/guest/   the zkVM program (one for all models) and its three patched dependencies
methods/         builds the guest and embeds it (image ID) in the host
host/            the `zpoq` CLI: gen-settings, mock, execute, setup, prove, compress, verify
python/zpoq/     ezkl-style Python API over the CLI (import zpoq)
examples/        simple_mlp.py: PyTorch -> proof -> verify
tests/           test_e2e.py, compare_ezkl.py, ezkl_oracle.py
CHANGELOG.md     how the project evolved, and where compatibility breaks
```

## Development

For quick iteration, `RISC0_DEV_MODE=1` makes `prove` produce fake proofs, which
`verify` refuses unless given `--allow-dev`.

### Tests

```
python3 tests/test_e2e.py            # statement checks, with fast dev-mode proofs
python3 tests/test_e2e.py DIR        # plus cryptographic checks on a real proof in DIR
python3 tests/compare_ezkl.py EZKL_REPO  # fixed point vs ezkl on ezkl's example models (pip install ezkl)
```

With the `ezkl` package installed, `test_e2e.py` also checks that the output
integers equal ezkl's at scales 7 and 10. The suite also covers witnesses:
contents, `prove(witness=)` committing exactly the witness's public part,
`check_witness` passing, and catching an edited witness or a proof of other
inputs.

The first set covers each visibility mode, output equal to PyTorch, and that
`verify` refuses dev-mode proofs, other settings, another architecture, other
weights under `fixed`, `polycommit` and `hashed/private`. With a real proof it
also checks that a forged journal byte is rejected, that the `public` field of
`proof.json` is ignored, that a hashed output from the zkVM matches the native
hash, and that private inputs do not appear in the proof.

### Three patched dependencies (guest only)

tract was not written for the zkVM, so the guest patches three crates
(`methods/guest/stubs`, wired up in `methods/guest/Cargo.toml`):

- `inventory`: tract registers its matrix-multiply kernels through it, using
  static constructors. The zkVM target is added to the platforms that use
  `.init_array`, and the guest runs those constructors itself at start-up
  (`run_static_constructors` in `methods/guest/src/main.rs`). Without this, tract
  finds no kernels.
- `tar` (used by tract for model archives): built with its portable code paths,
  as on WebAssembly.
- `filetime` (used by `tar`): a stub; the guest has no file system.

The guest also enables `sys-getenv` (tract reads optional environment variables;
the guest sees none) and uses RISC Zero's accelerated `sha2`.

## Performance

All measurements are on one machine: a Dell Precision 3660 (Intel Core
i9-13900K, 24 cores / 32 threads, 61 GB RAM) with an NVIDIA RTX 4090 (24 GB),
Ubuntu 26.04, CUDA 12.4. "CPU" is the default build, "GPU" the CUDA build (see
"Installation"). Real proofs of the 4→8→3 MLP in `examples/simple_mlp.py`
(scale 7, private input, public output, fixed weights), succinct receipts,
default `--segment-po2 19`; times are wall-clock, median of three runs where
repeated:

| | compiled circuit, fixed point | ONNX in the zkVM, float mode |
|---|---|---|
| zkVM cycles (`zpoq execute`) | 0.10M | 2.58M |
| cycles proven, incl. paging and padding | 0.26M in 1 segment | 4.72M in 9 segments |
| proving time, CPU | 15.0 s | 263 s |
| proving time, GPU | **1.8 s** | 9.3 s |
| verification time | 0.01 s | 0.01 s |
| proof size | 223 KB receipt (448 KB as hex in `proof.json`) | the same |
| peak memory, CPU | 2.4 GB | 4.8 GB |
| peak memory, GPU | 0.4 GB RAM + 6.4 GB GPU | 0.5 GB RAM + 8.8 GB GPU |

The compiled proof's output, `[33, -45, 12]` at scale 7, is exactly what ezkl's
`gen_witness` gives for the same model and input.

With the default `--segment-po2 19`, the compiled run fits one segment of
2^18 cycles (39% computation, 58% paging, 3% reserved). Making the proof with
`prove --witness` changes nothing.

`examples/sample_proof/` has a real proof made this way (hashed input, public
output, fixed weights), with its model, compiled circuit, settings, vk and
witness (the sample input is not secret):

```
zpoq verify        --proof examples/sample_proof/proof.json --vk examples/sample_proof/vk.json
zpoq check-witness --proof examples/sample_proof/proof.json --witness examples/sample_proof/witness.json
```

The vk's image ID is that of the build that made it; a rebuilt guest gets a
different ID.

RISC Zero's prover scales with CPU cores and runs much faster on a GPU: 8x
here for the compiled circuit, 28x in float mode. Remote proving (Boundless)
is another option, but the prover then sees private inputs.

Where the cycles go in float mode, from `ZPOQ_TRACE=1 zpoq execute ...`:

| stage | cycles |
|---|---|
| split ONNX into architecture and weights, SHA-256 | 0.12M |
| tract: load the model | 0.33M |
| tract: type analysis | 0.93M |
| tract: graph optimiser (only with `--optimize`) | 3.27M |
| inference, without / with the optimiser | 1.10M / 0.03M |
| commitments | 0.01M |

So for small models, tract's fixed costs dominate, and its optimiser costs
more than it saves. It is off by default; `--optimize` turns it on, and
`zpoq execute` with and without it shows which is cheaper for a given model.
Cycle counts for some of ezkl's example models (no optimiser): `1l_conv`
1.3M, `2l_relu_fc` 1.5M, `3l_relu_conv_fc` 6.9M, `4l_relu_conv_fc` 7.1M,
`lenet_5` (62k parameters) 66.6M.

Options that trade speed for something else:

- `--segment-po2` (default 19): cycles per proving chunk, 2^po2. Smaller uses
  less memory on larger models. For the MLP, 18 splits the run into two
  segments and is slower (CPU 25.7 s, GPU 2.3 s) with no memory saving.
  If a run would end in a segment of fewer than 2^14 cycles, which a succinct
  receipt cannot lift, `prove` retries with the next larger size.
- `--receipt succinct` (default) folds all segments into one small receipt with
  a recursion step. `--receipt composite` skips that step, so it is faster, but
  the proof is larger (513 KB file for the MLP; CPU 11.3 s, GPU 1.6 s) and
  shows the number of segments, which hints at the
  model's size. `zpoq compress` turns a composite proof into a succinct one
  later, so the two steps can run separately (or on different machines).

### Compiled circuit versus ONNX versus float

zkVM cycles (`zpoq execute`) for the same model and input:

| model | float (ONNX) | fixed point, ONNX compiled in the zkVM | fixed point, compiled circuit |
|---|---|---|---|
| MLP 4→8→3 | 2.58M | 2.73M | **0.10M** |
| ezkl `1l_conv` | 1.32M | 1.16M | **0.05M** |
| ezkl `2l_relu_fc` | 1.49M | 2.00M | **0.06M** |
| ezkl `3l_relu_conv_fc` | 6.93M | 8.21M | **1.26M** |
| ezkl `4l_relu_conv_fc` | 7.16M | 9.98M | **1.37M** |
| ezkl `lenet_5` (62k parameters) | 66.87M | 39.43M | **20.35M** |

Integer inference is 3–10x cheaper than software floating point (32-bit
multiplies with 64-bit sums, contiguous dot products). Compiling ahead of time
removes the fixed cost of parsing and simplifying the model in the zkVM
(1–20M cycles), so what remains is the arithmetic itself.

### Scale versus speed

Unlike ezkl, where higher scales mean bigger lookup tables and more circuit
rows, zpoq runs the same steps at any scale; only the integers grow. Measured
with compiled circuits (`zpoq execute`; error = largest output difference from
the float model):

| scale | MLP cycles | MLP max error | LeNet-5 cycles | LeNet-5 max error |
|---|---|---|---|---|
| 4 | 94.3k | 0.037 | 18.70M | 0.145 |
| 7 (ezkl's default) | 94.3k | 0.0069 | 18.74M | 0.010 |
| 10 | 95.6k | 0.00092 | 18.83M | 0.0018 |
| 13 | 95.8k | 0.00007 | 19.77M | 0.00017 |
| 16 | 96.9k | 0.00001 | 19.92M | 0.00002 |
| 20 | 97.1k | ~0 | 21.01M | ~0 |

The small steps up (LeNet at 13 and 20) are layers whose values outgrow 32
bits, so the multiply kernels switch to 64-bit arithmetic. For the MLP,
proving time is the same at every scale: the run stays within one 2^18
segment.

**Advice:** 10–16 for 3–5 decimal places at a few percent extra cost; 7 only
for integer-for-integer agreement with ezkl at its defaults; stay at or below
about 20, see "Security model" on overflow.

### Compared with ezkl

Same MLP, same input, scale 7, private input, public output, fixed weights,
same machine. ezkl v22.2.2 built from source with its ICICLE GPU support
(`ENABLE_ICICLE_GPU` set for the GPU runs), KZG with a locally generated SRS
(2^17 rows):

| | ezkl CPU | ezkl GPU | zpoq CPU | zpoq GPU |
|---|---|---|---|---|
| prove | 1.8 s | **1.4 s** | 15.0 s | 1.8 s |
| setup | 1.6 s, plus the SRS | 1.2 s, plus the SRS | vk only, no keys | vk only, no keys |
| proving key | 554 MB | 554 MB | none | none |
| proof size | 18 KB | 18 KB | 223 KB | 223 KB |
| verify | 0.05 s | 0.24 s | 0.01 s | 0.01 s |
| output | `[33, -45, 12]` | `[33, -45, 12]` | `[33, -45, 12]` | `[33, -45, 12]` |
| post-quantum | no | no | yes | yes |

For a model this small, ezkl proves faster and its proofs are much smaller;
zpoq on the GPU is about as fast as ezkl on the CPU. zpoq's time is almost all
fixed zkVM overhead: 39% of the proven cycles are the computation, 58% paging
(memory the program touches, much of it tract code), and recursion folds the
proof into one receipt. The levers, largest first: a GPU (15.0 s → 1.8 s) or
more CPU cores; one segment instead of several (`--segment-po2 19` rather
than 18: 25.7 s → 15.0 s on the CPU); a lean zkVM program without tract for
compiled circuits (fewer pages, possibly the next smaller segment size; not
done); composite receipts (no recursion, larger proof); remote proving.

## Security model

zpoq does no cryptography of its own: proofs are RISC Zero STARKs (audited, in
production), hash-based and therefore post-quantum as long as the succinct or
composite receipts are used and never RISC Zero's BN254 Groth16 wrapper (zpoq
never uses it). There is no trusted setup. `verify` reads public values from
the cryptographic receipt only, never from the editable `public` field of
`proof.json`, and refuses dev-mode (fake) proofs.

**What a vk binds.** The vk holds the zkVM program's image ID, the
architecture hash (every step, shape and scale of the circuit), the visibility
and scale settings and, with `fixed` params, the weights hash. Changing any
of these (a different program, circuit, weights or settings) makes proofs fail
against the original vk; the tests cover each case. This is the same
one-to-one binding as ezkl's vk, split across several fields instead of one
key.

**Where the vk must come from.** As with ezkl, a vk proves nothing if the
prover supplies it: a vk made from a different program or circuit verifies
that one's proofs. Verifiers should either make the vk themselves (`zpoq
setup` on the published circuit or model and settings, with a trusted build:
deterministic, about a second), or get it, or at least the image ID, from a
source they trust. ezkl handles this the same way (regenerate the vk, or bake
it into a verified on-chain contract), and additionally requires trusting its
SRS ceremony.

**The image ID must come from a reproducible build.** It is a hash of the
compiled zkVM program; to trust it, verifiers must be able to rebuild the
published source and get the same ID (RISC Zero's Docker build). The builds
made so far used a hand-installed toolchain and are not reproducible.

**zpoq's own code defines what is proven.** The fixed-point compiler,
executor and integer kernels (`core/src/circuit.rs`, `core/src/quant.rs`) are
zpoq's own; a bug there would make every proof faithfully certify the wrong
computation. Because RISC Zero constrains every instruction, such a bug means
"always computes the wrong function", not "the prover gets free choices", which
is the main class of bugs in hand-built circuits like ezkl's
(under-constrained circuits). The exception is behaviour that depends on input
values, like overflow. ezkl has the same class of risk in its own circuits and
quantization, but has been audited (v21.0.0, Trail of Bits, March 2025); zpoq's
code has been tested (ezkl comparison on 110 models, the test suite) but not
audited or fuzzed.

**Known gaps, before real use:**

- **Integer overflow:** sums in the matmul and conv kernels can wrap around
  silently at high scales or with large activations, giving a wrong result
  that still proves. Scales up to 30 are accepted; keep to about 20 until
  overflow checks are added.
- **Verifier input limits:** `verify` decodes the receipt without a size
  limit, so a malicious proof file could exhaust the verifier's memory
  (denial of service, not forgery).
- **Privacy:** rests on RISC Zero's zero-knowledge property of its receipts.
  Hashed values without a salt can be guessed when inputs come from a small
  set, and equal inputs give equal hashes (linkable across proofs); composite
  receipts reveal the segment count; public outputs reveal what they reveal.
- **Supply chain:** pin and checksum dependencies and the RISC Zero toolchain;
  review the three patched crates in `methods/guest/stubs`.
- **Audit and fuzzing** of `circuit.rs`, `quant.rs` and the commitment code in
  `lib.rs`.

## Limitations and next steps

- **Float mode** (only with `--float`): f32 is emulated in software in the
  zkVM, and results can differ from a native run in the last bits (in testing,
  one of three outputs by 3 ULPs). Fixed point, the default, has neither
  problem: integer results are the same everywhere.
- **Fixed point covers ezkl's common ops** but not LSTM/GRU/scan, transposed
  conv or bit shifts (use float mode for those), and values must fit in 64-bit
  integers. Nonlinear functions are computed in f64 inside the zkVM, and casts
  to tract's symbolic-dimension type are treated as casts to i64.
- **Not supported:** `polycommit` (KZG, not post-quantum), `hashed/private`
  (ezkl's proof splitting; RISC Zero's proof composition could replace it),
  external-data ONNX files, on-chain data sources in `input.json`.
- **Compiled circuits trust their compiler.** Like ezkl's compiled circuit
  and vk, a circuit is derived off-chain from the model; the proof shows the
  circuit ran correctly, not that it came from a given ONNX file. Anyone can
  check that by compiling the ONNX file again (it is deterministic) and
  comparing architecture hashes, or by running `setup` on the ONNX file.
- **Circuits are tied to this build.** The compiled format depends on this
  version of zpoq and tract; recompile after upgrading.
- **Operator coverage** in float mode is tract's: 112 of ezkl's 117 example
  models run unchanged. Fixed point covers the 106 listed under "Fixed point".
- **Privacy depends on RISC Zero's zero-knowledge property.** RISC Zero's STARK
  receipts are zero-knowledge; check this again for any other zkVM.
- **The image ID must come from a trusted build.** A verifier should use the
  image ID from a reproducible build of this repository (RISC Zero supports
  reproducible builds via Docker), not one supplied by the prover.
- **No audit.** This is a prototype.

## AI assistance

This codebase was developed with substantial assistance from Claude
(Anthropic), principally for implementation and for the differential testing
against ezkl that keeps zpoq's fixed-point arithmetic compatible. The
project's architecture and design decisions were set by the authors.
