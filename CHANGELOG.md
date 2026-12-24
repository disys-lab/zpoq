# Changelog

zpoq was developed in stages; each stage started as a copy of the previous
one. Hashes, vks and proofs are **not** compatible across stages: regenerate
them when moving between versions (the journal version guards against mixing
them up).

## v0.1.4

- `prove` retries with larger segments when a run ends in a 2^13-row
  segment, which used to fail with "given zkr not found:
  lift_rv32im_v2_13.zkr": RISC Zero can end a run with such a segment, but
  succinct receipts can only lift segments of 2^14 or more. When proving fails
  and the run has such a segment, `prove` tries again with the next larger
  `--segment-po2`, up to 23; other failures are returned unchanged. Runs that
  fit are proven exactly as before. This is a workaround, not a guarantee: a
  run could leave a small final segment at every size (#3).
- `output_hash_mode: "per_tensor"` (`run_args`, `gen-settings
  --output-hash-mode`, Python `output_hash_mode=`): hashed outputs are published
  as one hash per output tensor, each equal to the per-tensor input hash of the
  same tensor in another proof, so proofs with several outputs can be chained
  tensor by tensor. Independent of `input_hash_mode`; either set to
  `per_tensor` gives a version 4 journal. The combined default is unchanged.
  The guest program changed, so its image ID did too: make new vks.

## v0.1.3

- Published v0.1.2 as a GitHub release; no code changes.

## v0.1.2

- `input_hash_mode: "per_tensor"` (`run_args`, `gen-settings
  --input-hash-mode`, Python `input_hash_mode=`): hashed inputs are published
  as one hash per input tensor, so that each can be compared with the output
  hash of another proof (README, "Hashes"). The mode is committed in the
  journal and the vk. Such journals have version 4. The default, `combined`, is
  unchanged: same hashes, and the same version 3 journals and vk format. The
  guest program changed, so its image ID did too: make new vks for proofs made
  with this version. Earlier proofs still verify against their own vks.
- GPU proving: `cargo build --release -p zpoq --features risc0-zkvm/cuda`
  (RISC Zero's CUDA prover; no code change).
- Benchmarks redone on one machine, which is now the only one reported: a
  Dell Precision 3660 (i9-13900K, 32 threads) with an RTX 4090. MLP proof:
  15.0 s CPU, 1.8 s GPU (float mode 263 s / 9.3 s). ezkl v22.2.2 on the same
  machine: 1.8 s CPU, 1.4 s GPU. Cycle counts are machine-independent and
  unchanged.
- README: new "Installation" section (before "Usage") with CPU and GPU builds,
  the settings Ubuntu's packaged CUDA needs (protoc, gcc 13 through
  `CC`/`CXX`, `CUDA_LIBRARY_PATH`) and the measured results. "Building" is now
  "Development" (dev mode, tests, patched dependencies).

## v0.1.1

- `verify` checks the vk itself: its format version (`zpoq_vk_version`, 3)
  and hash algorithm (`sha256`), with clear errors.
- `verify` reports a different program plainly: when the proof file's
  `image_id` label differs from the vk's, it says which build made the proof
  instead of "proof is invalid". The image ID used for verification still
  comes only from the vk.
- Verification reviewed against ezkl's `verify`: every check has a
  counterpart, and zpoq is stricter on unverified display values, dev-mode
  proofs, versions and trusted setup (README, "What the verifier checks").
- Tests: vks with another version, hash algorithm or image ID are refused, and
  so is a proof relabelled with another program's image ID.
- Release workflow (`.github/workflows/multi-build.yml`), staged as in
  disys-lab's other packages: `#bump` tags vX.Y.Z, `#linuxbuild` / `#macbuild`
  build and test, `#release` creates a GitHub Release, `#dockerbuild` pushes a
  linux/amd64 CLI image to ghcr.io/disys-lab/zpoq. `#release` and
  `#dockerbuild` need `#bump` in the same message, so each release and image
  matches exactly one tag. First release: v0.1.0.

## zpoq (renamed from pqzk-compile)

- Renamed: command `zpoq`, Python module `zpoq`, crates `zpoq-core` /
  `zpoq-methods`, compiled circuits `.zpoq` with header `ZPOQCIRC`, environment
  variables `ZPOQ_*`. Hash labels changed from `pqzk/...` to `zpoq/...`, so
  every hash differs from pqzk-compile's.
- Witnesses, as in ezkl: `gen_witness` (witness.json with `inputs`/`outputs`,
  `pretty_elements`, `processed_*` hashes, the public part), `prove --witness`,
  and `check_witness` (does a proof commit what a witness says). Witnesses are
  computed by the zkVM program in a witness mode, so they match proofs exactly.
- Hashes are computed only where the settings need them (or for a witness).
- README: independence note, witnesses, scale versus speed, comparison with
  ezkl, security model.
- Journal version 3, vk version 3.

## pqzk-compile

- `compile_circuit`: the simplified model is compiled once into a flat list of
  integer steps with every fixed-point decision made in advance; the zkVM runs
  the circuit directly. The zkVM always executes a circuit (compiling ONNX
  itself if given ONNX), so both routes give the same hashes and vk.
- In fixed point, the architecture and params hashes come from the circuit.
- The previous node-by-node evaluator was replaced by the compiler and
  executor; identical integers on all 116 of ezkl's example models that run.
- MLP proof: 75 min (float) → 5.3 min, then 192 s with one segment.
- Journal version 3.

## pqzk-quant

- ezkl-style fixed point: `input_scale`, `param_scale`,
  `scale_rebase_multiplier`, `rebase_scale`; ezkl's quantization, constant,
  rescaling and rebasing rules. Integer outputs identical to ezkl's on 92 of
  the 110 example models ezkl can run.
- Exact bit-level quantization of f32 values; integer matmul and conv kernels.
- Scales are committed in proofs and pinned in the vk.
- Float mode kept behind `--float` / `float_mode=True`.
- Journal version 2.

## pqzk

- First version: ezkl's workflow and settings (visibilities: private, public,
  hashed, fixed) on RISC Zero with tract running the model in f32.
- SHA-256 hashing, compiled guest, CLI and Python wrapper, `compress`,
  dev-mode refusal, tests with real proofs.
- Journal version 1.
