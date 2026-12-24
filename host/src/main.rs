//! zpoq: ezkl-style proofs of ONNX inference, made post-quantum by proving
//! the computation in the RISC Zero zkVM (a hash-based STARK).
//!
//! Commands mirror ezkl: gen-settings, mock, setup, prove, verify.

use std::{fs, path::PathBuf, time::Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::{Parser, Subcommand};
use zpoq_core::{circuit, hash_each_tensor, hash_params, hash_tensors, TensorHashes, Witness, WITNESS_MAGIC, split_model, CTensor, Committed, Journal, Param, ProveInput, Quant, Settings, TensorVals, Vis, HASH_ALG};
use zpoq_methods::{ZPOQ_GUEST_ELF, ZPOQ_GUEST_ID};
use risc0_zkvm::{default_executor, default_prover, Digest, ExecutorEnv, InnerReceipt, ProverOpts, Receipt, VerifierContext};
use serde_json::{json, Value};

#[derive(Parser)]
#[command(name = "zpoq", about = "zpoq (\"zee-pock\"): post-quantum zkML, ezkl-compatible. Independent project, not affiliated with Zkonduit.")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Write an ezkl-format settings.json.
    GenSettings {
        #[arg(long, default_value = "settings.json")]
        settings: PathBuf,
        #[arg(long, default_value = "private")]
        input_visibility: String,
        #[arg(long, default_value = "public")]
        output_visibility: String,
        #[arg(long, default_value = "private")]
        param_visibility: String,
        /// With hashed inputs: "combined" (default) publishes one hash over all
        /// input tensors; "per_tensor" one hash for each, so that each can be
        /// matched with another proof's output hash.
        #[arg(long, default_value = "combined")]
        input_hash_mode: String,
        /// With hashed outputs: "combined" (default) publishes one hash over all
        /// output tensors; "per_tensor" one hash for each, so that each can be
        /// matched with another proof's input hash.
        #[arg(long, default_value = "combined")]
        output_hash_mode: String,
        /// Fixed-point scale of the inputs: values are stored as round(x * 2^scale). ezkl's default is 7.
        #[arg(long, default_value_t = 7)]
        input_scale: i32,
        /// Fixed-point scale of the weights (ezkl's default: 7).
        #[arg(long, default_value_t = 7)]
        param_scale: i32,
        /// Rebase threshold: results whose scale exceeds rebase_scale * multiplier are
        /// divided back down to it (ezkl's default: 1).
        #[arg(long, default_value_t = 1)]
        scale_rebase_multiplier: u32,
        /// Scale to rebase to (default, as in ezkl: max(input_scale, param_scale)).
        #[arg(long)]
        rebase_scale: Option<i32>,
        /// Run the model in f32 instead of fixed point (not ezkl behaviour; writes no scales).
        #[arg(long)]
        float: bool,
    },
    /// Show what a proof would commit to, by running the guest in the zkVM
    /// executor without proving. Its hashes match the proof's exactly.
    Mock {
        /// Run tract's graph optimiser first (see `prove --optimize`).
        #[arg(long)]
        optimize: bool,
        /// Run natively instead: faster, but float results (and so hashes of
        /// outputs) can differ from the zkVM's in the last bits.
        #[arg(long)]
        native: bool,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        settings: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        salt: Option<String>,
    },
    /// Run the model in the zkVM without proving and report the cycle count.
    Execute {
        /// Run tract's graph optimiser first (see `prove --optimize`).
        #[arg(long)]
        optimize: bool,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        settings: PathBuf,
        #[arg(long)]
        input: PathBuf,
    },
    /// Write the verifying key: program ID, settings and model architecture hash.
    Setup {
        /// An ONNX file or a compiled circuit.
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        settings: PathBuf,
        #[arg(long, default_value = "vk.json")]
        vk: PathBuf,
        /// Input data used only to fix symbolic dimensions when compiling an
        /// ONNX file (otherwise they are 1).
        #[arg(long)]
        input: Option<PathBuf>,
    },
    /// Compile a model to a circuit for the settings' scales (ezkl's
    /// compile_circuit). The zkVM then runs the circuit directly, without
    /// parsing or simplifying the ONNX model.
    CompileCircuit {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        settings: PathBuf,
        #[arg(long, default_value = "network.zpoq")]
        compiled: PathBuf,
        /// Input data used only to fix symbolic dimensions (otherwise they are 1).
        #[arg(long)]
        input: Option<PathBuf>,
    },
    /// Prove inference on an ezkl-format input.json, or from a witness.json.
    Prove {
        /// Run tract's graph optimiser before inference. Costs a fixed number
        /// of cycles; pays off for larger models. Compare with `execute`.
        #[arg(long)]
        optimize: bool,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        settings: PathBuf,
        /// ezkl-format input.json (or give --witness instead).
        #[arg(long, required_unless_present = "witness")]
        input: Option<PathBuf>,
        /// Prove from a witness.json made by gen-witness (as ezkl's prove does):
        /// its input data and salt are used, and the proof must commit exactly
        /// what the witness says it will.
        #[arg(long)]
        witness: Option<PathBuf>,
        #[arg(long, default_value = "proof.json")]
        proof: PathBuf,
        /// Hex salt mixed into hashed inputs and outputs.
        #[arg(long)]
        salt: Option<String>,
        /// Segment size as a power of two (cycles per proving chunk). Smaller
        /// uses less memory: 18 fits in ~4 GB, 20 (RISC Zero's default) needs ~16 GB.
        #[arg(long, default_value_t = 19)]
        segment_po2: u32,
        /// "succinct" (default): one small receipt that hides how many segments
        /// the run took. "composite": skips the recursion step, so it is faster,
        /// but larger, and it reveals the segment count (a hint at model size).
        #[arg(long, default_value = "succinct")]
        receipt: String,
    },
    /// Compute the witness (ezkl's gen_witness): every value the model ran on
    /// and produced, private ones included, their hashes, and what a proof
    /// will make public. Runs the zkVM program without proving, so it matches
    /// a proof exactly. Contains private data: for the prover's own use.
    GenWitness {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        settings: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "witness.json")]
        witness: PathBuf,
        /// Hex salt mixed into hashed inputs and outputs.
        #[arg(long)]
        salt: Option<String>,
        #[arg(long)]
        optimize: bool,
    },
    /// Check that a proof commits to what a witness says: public values equal,
    /// hashes equal the hashes of the witness's values. For debugging.
    CheckWitness {
        #[arg(long)]
        proof: PathBuf,
        #[arg(long)]
        witness: PathBuf,
        /// Accept RISC0_DEV_MODE (fake) proofs. For testing only.
        #[arg(long)]
        allow_dev: bool,
    },
    /// Turn a composite proof into a succinct one (the recursion step of
    /// `prove --receipt succinct`, run separately).
    Compress {
        #[arg(long)]
        proof: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Verify a proof against a verifying key and print its public values.
    Verify {
        #[arg(long)]
        proof: PathBuf,
        #[arg(long)]
        vk: PathBuf,
        /// Accept RISC0_DEV_MODE (fake) proofs. For testing only.
        #[arg(long)]
        allow_dev: bool,
    },
}

// ---------------------------------------------------------------------------
// ezkl settings and inputs
// ---------------------------------------------------------------------------

/// Parses one ezkl visibility value, in either the settings.json form
/// ("Private", {"Hashed": {...}}) or the CLI/Python form ("hashed/public").
fn parse_vis(v: &Value, field: &str) -> Result<Vis> {
    let not_pq = || anyhow!("{field}: polycommit (KZG) is not post-quantum and is not supported");
    let hashed_private = || anyhow!("{field}: hashed/private (proof splitting) is not supported yet");
    match v {
        Value::String(s) => match s.to_ascii_lowercase().as_str() {
            "private" => Ok(Vis::Private),
            "public" => Ok(Vis::Public),
            "fixed" => Ok(Vis::Fixed),
            "hashed" | "hashed/public" => Ok(Vis::Hashed),
            "polycommit" | "kzgcommit" => Err(not_pq()),
            s if s.starts_with("hashed/private") => Err(hashed_private()),
            other => bail!("{field}: unknown visibility {other:?}"),
        },
        Value::Object(o) => match o.get("Hashed") {
            Some(h) if h.get("hash_is_public").and_then(Value::as_bool) == Some(true) => Ok(Vis::Hashed),
            Some(_) => Err(hashed_private()),
            None => bail!("{field}: unknown visibility {v}"),
        },
        _ => bail!("{field}: unknown visibility {v}"),
    }
}

/// The ezkl settings.json spelling of a visibility.
fn ezkl_vis(v: Vis) -> Value {
    match v {
        Vis::Private => json!("Private"),
        Vis::Public => json!("Public"),
        Vis::Fixed => json!("Fixed"),
        Vis::Hashed | Vis::HashedPerTensor => json!({"Hashed": {"hash_is_public": true, "outlets": []}}),
    }
}

/// Applies `input_hash_mode` or `output_hash_mode` ("combined", the default
/// when absent, or "per_tensor") to the visibility of that group; `group` is
/// "input" or "output".
fn with_hash_mode(group: &str, vis: Vis, mode: Option<&Value>) -> Result<Vis> {
    match mode {
        None | Some(Value::Null) => Ok(vis),
        Some(Value::String(m)) if m == "combined" => Ok(vis),
        Some(Value::String(m)) if m == "per_tensor" => {
            ensure!(vis == Vis::Hashed, "{group}_hash_mode \"per_tensor\" needs {group}_visibility \"hashed\"");
            Ok(Vis::HashedPerTensor)
        }
        Some(other) => bail!("{group}_hash_mode must be \"combined\" or \"per_tensor\", not {other}"),
    }
}

fn read_settings(path: &PathBuf) -> Result<(Settings, Option<Quant>)> {
    let v: Value = serde_json::from_slice(&fs::read(path).with_context(|| format!("reading {path:?}"))?)?;
    let ra = v.get("run_args").unwrap_or(&v);
    let get = |f: &str| -> Result<Vis> {
        match ra.get(f) {
            Some(x) => parse_vis(x, f),
            None => bail!("{path:?}: missing run_args.{f}"),
        }
    };
    let s = Settings {
        input_visibility: with_hash_mode("input", get("input_visibility")?, ra.get("input_hash_mode"))?,
        output_visibility: with_hash_mode("output", get("output_visibility")?, ra.get("output_hash_mode"))?,
        param_visibility: get("param_visibility")?,
    };
    s.validate().map_err(|e| anyhow!(e))?;
    // ezkl's scale settings. If input_scale is absent, the model runs in f32.
    let quant = match ra.get("input_scale") {
        None | Some(Value::Null) => None,
        Some(is) => {
            let int = |f: &str, v: Option<&Value>| -> Result<i64> {
                v.and_then(Value::as_i64).ok_or_else(|| anyhow!("{path:?}: run_args.{f} must be an integer"))
            };
            let q = Quant {
                input_scale: int("input_scale", Some(is))? as i32,
                param_scale: int("param_scale", ra.get("param_scale"))? as i32,
                scale_rebase_multiplier: match ra.get("scale_rebase_multiplier") {
                    None | Some(Value::Null) => 1,
                    v => int("scale_rebase_multiplier", v)? as u32,
                },
                rebase_scale: match ra.get("rebase_scale") {
                    None | Some(Value::Null) => None,
                    v => Some(int("rebase_scale", v)? as i32),
                },
            };
            q.validate().map_err(|e| anyhow!(e))?;
            Some(q)
        }
    };
    Ok((s, quant))
}

fn quant_json(q: &Option<Quant>) -> Value {
    match q {
        None => Value::Null,
        Some(q) => json!({
            "input_scale": q.input_scale,
            "param_scale": q.param_scale,
            "scale_rebase_multiplier": q.scale_rebase_multiplier,
            "rebase_scale": q.rebase_scale,
        }),
    }
}

/// `input_hash_mode` and `output_hash_mode` appear only when they are
/// "per_tensor", so everything made with the default mode reads as it did
/// before the settings existed.
fn settings_json(s: &Settings) -> Value {
    let mut v = json!({
        "input_visibility": s.input_visibility.canonical(),
        "output_visibility": s.output_visibility.canonical(),
        "param_visibility": s.param_visibility.canonical(),
    });
    if s.input_visibility == Vis::HashedPerTensor {
        v["input_hash_mode"] = json!("per_tensor");
    }
    if s.output_visibility == Vis::HashedPerTensor {
        v["output_hash_mode"] = json!("per_tensor");
    }
    v
}

fn hashes_json(hs: &[zpoq_core::Hash]) -> Value {
    json!(hs.iter().map(hex::encode).collect::<Vec<_>>())
}

/// A hex string, or a list of them in per-tensor mode.
fn tensor_hashes_json(h: &TensorHashes) -> Value {
    match h {
        TensorHashes::Combined(h) => json!(hex::encode(h)),
        TensorHashes::PerTensor(hs) => hashes_json(hs),
    }
}

/// Reads ezkl's input.json: {"input_data": [[...], ...]}.
fn read_inputs(path: &PathBuf) -> Result<Vec<Vec<f32>>> {
    let v: Value = serde_json::from_slice(&fs::read(path).with_context(|| format!("reading {path:?}"))?)?;
    let data = v.get("input_data").ok_or_else(|| anyhow!("{path:?}: missing input_data"))?;
    let lists = data.as_array().ok_or_else(|| anyhow!("input_data must be a list of lists (on-chain data sources are not supported)"))?;
    lists
        .iter()
        .map(|l| {
            l.as_array()
                .ok_or_else(|| anyhow!("input_data must be a list of lists"))?
                .iter()
                .map(|x| match x {
                    Value::Bool(b) => Ok(*b as u8 as f32),
                    _ => x.as_f64().map(|f| f as f32).ok_or_else(|| anyhow!("input values must be numbers or booleans")),
                })
                .collect()
        })
        .collect()
}

fn parse_salt(s: &Option<String>) -> Result<Option<Vec<u8>>> {
    s.as_ref().map(|h| hex::decode(h).context("salt must be hex")).transpose()
}

fn prove_input(model: &PathBuf, settings: &PathBuf, input: &PathBuf, salt: &Option<String>, optimize: bool) -> Result<ProveInput> {
    prove_input_data(model, settings, read_inputs(input)?, parse_salt(salt)?, optimize, false)
}

fn prove_input_data(
    model: &PathBuf,
    settings: &PathBuf,
    inputs: Vec<Vec<f32>>,
    salt: Option<Vec<u8>>,
    optimize: bool,
    witness: bool,
) -> Result<ProveInput> {
    let (settings, quant) = read_settings(settings)?;
    let bytes = fs::read(model).with_context(|| format!("reading {model:?}"))?;
    // The model is an ONNX file or a compiled circuit (recognised by its header).
    let (onnx, circuit) = if circuit::is_circuit(&bytes) { (vec![], Some(bytes)) } else { (bytes, None) };
    Ok(ProveInput {
        settings,
        quant,
        circuit,
        onnx,
        inputs,
        salt,
        optimize,
        witness,
    })
}

// ---------------------------------------------------------------------------
// Witness files
// ---------------------------------------------------------------------------

/// A tensor's values, scale and the ezkl-style "rescaled" strings.
fn tensor_parts(t: &CTensor) -> (Value, Value, Value) {
    match &t.vals {
        TensorVals::F32(d) => (json!(d), Value::Null, json!(d.iter().map(|x| x.to_string()).collect::<Vec<_>>())),
        TensorVals::Fixed { scale, values } => {
            let m = (1i64 << scale) as f64;
            (json!(values), json!(scale), json!(values.iter().map(|q| (*q as f64 / m).to_string()).collect::<Vec<_>>()))
        }
    }
}

fn witness_json(w: &Witness, model_bytes: &[u8], pi: &ProveInput) -> Value {
    let group = |ts: &[CTensor]| {
        let parts: Vec<_> = ts.iter().map(tensor_parts).collect();
        (
            json!(parts.iter().map(|p| p.0.clone()).collect::<Vec<_>>()),
            json!(parts.iter().map(|p| p.1.clone()).collect::<Vec<_>>()),
            json!(parts.iter().map(|p| p.2.clone()).collect::<Vec<_>>()),
            json!(ts.iter().map(|t| t.dims.clone()).collect::<Vec<_>>()),
        )
    };
    let (iv, isc, ir, idims) = group(&w.inputs);
    let (ov, osc, or, odims) = group(&w.outputs);
    let h = |x: &zpoq_core::Hash| hex::encode(x);
    json!({
        "zpoq_witness_version": w.version,
        "note": "contains private values: for the prover's own debugging, do not share",
        "model_sha256": hex::encode(zpoq_core::sha256(model_bytes)),
        "settings": settings_json(&pi.settings),
        "quant": quant_json(&pi.quant),
        "salt": pi.salt.as_ref().map(hex::encode),
        "input_data": pi.inputs,
        "inputs": iv, "input_scales": isc, "input_dims": idims,
        "outputs": ov, "output_scales": osc, "output_dims": odims,
        "processed_inputs": {"sha256": tensor_hashes_json(&w.processed_inputs)},
        "processed_params": {"sha256": h(&w.processed_params)},
        "processed_outputs": {"sha256": tensor_hashes_json(&w.processed_outputs)},
        "pretty_elements": {
            "rescaled_inputs": ir,
            "rescaled_outputs": or,
            "processed_inputs": tensor_hashes_json(&w.processed_inputs),
            "processed_params": h(&w.processed_params),
            "processed_outputs": tensor_hashes_json(&w.processed_outputs),
        },
        "arch_hash": hex::encode(w.journal.arch_hash),
        "public": journal_json(&w.journal),
    })
}

/// The tensors a witness file lists under `inputs` or `outputs`, as given.
fn witness_tensors(v: &Value, key: &str) -> Result<Vec<CTensor>> {
    let vals = v[key].as_array().ok_or_else(|| anyhow!("witness: missing {key}"))?;
    let scales = v[format!("{}_scales", &key[..key.len() - 1])].as_array().ok_or_else(|| anyhow!("witness: missing scales for {key}"))?;
    let dims = v[format!("{}_dims", &key[..key.len() - 1])].as_array().ok_or_else(|| anyhow!("witness: missing dims for {key}"))?;
    ensure!(vals.len() == scales.len() && vals.len() == dims.len(), "witness: {key} lists disagree in length");
    vals.iter()
        .zip(scales)
        .zip(dims)
        .map(|((x, s), d)| {
            let dims: Vec<u64> = serde_json::from_value(d.clone())?;
            let arr = x.as_array().ok_or_else(|| anyhow!("witness: {key} entries must be lists"))?;
            let vals = match s.as_i64() {
                Some(scale) => TensorVals::Fixed {
                    scale: scale as i32,
                    values: arr.iter().map(|q| q.as_i64().ok_or_else(|| anyhow!("witness: {key} values must be integers"))).collect::<Result<_>>()?,
                },
                None => TensorVals::F32(arr.iter().map(|q| q.as_f64().map(|f| f as f32).ok_or_else(|| anyhow!("witness: {key} values must be numbers"))).collect::<Result<_>>()?),
            };
            Ok(CTensor { dims, vals })
        })
        .collect()
}

fn run_witness(pi: &ProveInput) -> Result<Witness> {
    let info = default_executor().execute(guest_env(pi, None)?, ZPOQ_GUEST_ELF)?;
    let b = &info.journal.bytes;
    ensure!(b.starts_with(WITNESS_MAGIC), "the zkVM program did not return a witness");
    postcard::from_bytes(&b[WITNESS_MAGIC.len()..]).context("decoding witness")
}

/// A compiled circuit from file, or an ONNX model compiled now. The scales
/// must match the settings'.
fn load_or_compile(model: &PathBuf, q: &Quant, input: &Option<PathBuf>) -> Result<circuit::Circuit> {
    let bytes = fs::read(model).with_context(|| format!("reading {model:?}"))?;
    if circuit::is_circuit(&bytes) {
        let c = circuit::from_bytes(&bytes).map_err(|e| anyhow!(e))?;
        ensure!(c.quant == *q, "the circuit was compiled with other scale settings than {:?}", q);
        return Ok(c);
    }
    let split = split_model(&bytes).map_err(|e| anyhow!(e))?;
    let inputs = match input {
        Some(p) => read_inputs(p)?,
        None => zpoq_core::quant::placeholder_inputs(&split.proto).map_err(|e| anyhow!(e))?,
    };
    zpoq_core::quant::compile_onnx(&split.proto, &inputs, q, &mut |_| {}).map_err(|e| anyhow!(e))
}

fn guest_env(input: &ProveInput, segment_po2: Option<u32>) -> Result<ExecutorEnv<'static>> {
    let bytes = postcard::to_allocvec(input)?;
    let mut b = ExecutorEnv::builder();
    if std::env::var("ZPOQ_TRACE").is_ok() {
        b.env_var("ZPOQ_TRACE", "1");
    }
    if let Some(po2) = segment_po2 {
        b.segment_limit_po2(po2);
    }
    Ok(b.write(&(bytes.len() as u32))?.write_slice(&bytes).build()?)
}

// ---------------------------------------------------------------------------
// Journal display
// ---------------------------------------------------------------------------

fn tensors_json(c: &Committed<Vec<CTensor>>) -> Value {
    match c {
        Committed::Hidden => json!("hidden"),
        Committed::Hash(h) => json!({"sha256": hex::encode(h)}),
        Committed::Hashes(hs) => json!({"sha256": hashes_json(hs)}),
        Committed::Values(ts) => json!(ts
            .iter()
            .map(|t| match &t.vals {
                TensorVals::F32(d) => json!({"dims": t.dims, "data": d}),
                // "values" are the committed integers; "data" = values / 2^scale.
                TensorVals::Fixed { scale, values } => {
                    let m = (1i64 << scale) as f64;
                    json!({"dims": t.dims, "scale": scale, "values": values,
                           "data": values.iter().map(|q| *q as f64 / m).collect::<Vec<_>>()})
                }
            })
            .collect::<Vec<_>>()),
    }
}

fn params_json(c: &Committed<Vec<Param>>) -> Value {
    match c {
        Committed::Hidden => json!("hidden"),
        Committed::Hash(h) => json!({"sha256": hex::encode(h)}),
        Committed::Hashes(hs) => json!({"sha256": hashes_json(hs)}),
        Committed::Values(ps) => json!(ps
            .iter()
            .map(|p| json!({"name": p.name, "data_type": p.data_type, "dims": p.dims, "data_hex": hex::encode(&p.data)}))
            .collect::<Vec<_>>()),
    }
}

fn journal_json(j: &Journal) -> Value {
    json!({
        "version": j.version,
        "hash_alg": j.hash_alg,
        "settings": settings_json(&j.settings),
        "arch_hash": hex::encode(j.arch_hash),
        "quant": quant_json(&j.quant),
        "params": params_json(&j.params),
        "inputs": tensors_json(&j.inputs),
        "outputs": tensors_json(&j.outputs),
    })
}

/// Smallest segment size (2^po2 cycles) that a succinct receipt can lift
/// (risc0-circuit-recursion 4.2 `MIN_LIFT_PO2`).
const MIN_LIFT_PO2: u32 = 14;
/// Largest segment size RISC Zero proves (risc0-zkp `MAX_CYCLES_PO2` is 24,
/// exclusive).
const MAX_SEGMENT_PO2: u32 = 23;

/// Version of the vk format written by `setup` and accepted by `verify`.
const VK_VERSION: u64 = 3;

fn image_id_hex() -> String {
    hex::encode(Digest::from(ZPOQ_GUEST_ID).as_bytes())
}

fn write_json(path: &PathBuf, v: &Value) -> Result<()> {
    fs::write(path, serde_json::to_string_pretty(v)?).with_context(|| format!("writing {path:?}"))
}

fn hex_field(v: &Value, f: &str) -> Result<Vec<u8>> {
    hex::decode(v.get(f).and_then(Value::as_str).ok_or_else(|| anyhow!("missing {f}"))?).with_context(|| format!("{f} is not hex"))
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

fn main() -> Result<()> {
    // RISC Zero reports proving progress through `tracing`; RUST_LOG=info shows it.
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();
    match Cli::parse().cmd {
        Cmd::GenSettings {
            settings,
            input_visibility,
            output_visibility,
            param_visibility,
            input_hash_mode,
            output_hash_mode,
            input_scale,
            param_scale,
            scale_rebase_multiplier,
            rebase_scale,
            float,
        } => {
            let s = Settings {
                input_visibility: with_hash_mode("input", parse_vis(&json!(input_visibility), "input_visibility")?, Some(&json!(input_hash_mode)))?,
                output_visibility: with_hash_mode("output", parse_vis(&json!(output_visibility), "output_visibility")?, Some(&json!(output_hash_mode)))?,
                param_visibility: parse_vis(&json!(param_visibility), "param_visibility")?,
            };
            s.validate().map_err(|e| anyhow!(e))?;
            // ezkl's settings.json layout; ezkl-only fields are left out.
            let mut ra = json!({
                "input_visibility": ezkl_vis(s.input_visibility),
                "output_visibility": ezkl_vis(s.output_visibility),
                "param_visibility": ezkl_vis(s.param_visibility),
            });
            if s.input_visibility == Vis::HashedPerTensor {
                ra["input_hash_mode"] = json!("per_tensor");
            }
            if s.output_visibility == Vis::HashedPerTensor {
                ra["output_hash_mode"] = json!("per_tensor");
            }
            if !float {
                let q = Quant { input_scale, param_scale, scale_rebase_multiplier, rebase_scale };
                q.validate().map_err(|e| anyhow!(e))?;
                for (k, v) in quant_json(&Some(q)).as_object().unwrap() {
                    ra[k] = v.clone();
                }
            }
            write_json(&settings, &json!({"run_args": ra}))?;
            println!("wrote {settings:?}");
        }

        Cmd::Mock { optimize, native, model, settings, input, salt } => {
            let pi = prove_input(&model, &settings, &input, &salt, optimize)?;
            let j = if native {
                zpoq_core::execute(&pi).map_err(|e| anyhow!(e))?
            } else {
                let info = default_executor().execute(guest_env(&pi, None)?, ZPOQ_GUEST_ELF)?;
                postcard::from_bytes(&info.journal.bytes).context("decoding journal")?
            };
            println!("{}", serde_json::to_string_pretty(&journal_json(&j))?);
        }

        Cmd::Execute { optimize, model, settings, input } => {
            let pi = prove_input(&model, &settings, &input, &None, optimize)?;
            let t = Instant::now();
            let info = default_executor().execute(guest_env(&pi, None)?, ZPOQ_GUEST_ELF)?;
            let segments = info.segments.len();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "cycles": info.cycles(),
                    "segments": segments,
                    "seconds": t.elapsed().as_secs_f64(),
                }))?
            );
        }

        Cmd::CompileCircuit { model, settings, compiled, input } => {
            let (_, quant) = read_settings(&settings)?;
            let quant = quant.ok_or_else(|| anyhow!("compile-circuit needs fixed-point settings (input_scale, param_scale)"))?;
            let c = load_or_compile(&model, &quant, &input)?;
            let bytes = circuit::to_bytes(&c).map_err(|e| anyhow!(e))?;
            fs::write(&compiled, &bytes).with_context(|| format!("writing {compiled:?}"))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "compiled": compiled,
                    "bytes": bytes.len(),
                    "steps": c.steps.len(),
                    "constants": c.consts.len(),
                    "inputs": c.inputs.iter().map(|i| &i.dims).collect::<Vec<_>>(),
                    "output_scales": c.outputs.iter().map(|o| o.1.unwrap_or(0)).collect::<Vec<_>>(),
                    "arch_hash": hex::encode(circuit::arch_hash(&c).map_err(|e| anyhow!(e))?),
                }))?
            );
        }

        Cmd::Setup { model, settings, vk, input } => {
            let (s, quant) = read_settings(&settings)?;
            // Fixed point: the circuit's hashes. Float mode: the ONNX file's.
            let (arch_hash, params) = match &quant {
                Some(q) => {
                    let c = load_or_compile(&model, q, &input)?;
                    (circuit::arch_hash(&c).map_err(|e| anyhow!(e))?, circuit::params(&c))
                }
                None => {
                    let onnx = fs::read(&model).with_context(|| format!("reading {model:?}"))?;
                    ensure!(!circuit::is_circuit(&onnx), "a compiled circuit needs fixed-point settings");
                    let split = split_model(&onnx).map_err(|e| anyhow!(e))?;
                    (split.arch_hash, split.params)
                }
            };
            // With "fixed" params the vk pins the weights, as ezkl's does.
            let params_hash = (s.param_visibility == Vis::Fixed).then(|| hex::encode(hash_params(&params)));
            write_json(&vk, &json!({
                "zpoq_vk_version": VK_VERSION,
                "image_id": image_id_hex(),
                "hash_alg": HASH_ALG,
                "settings": settings_json(&s),
                "quant": quant_json(&quant),
                "arch_hash": hex::encode(arch_hash),
                "params_hash": params_hash,
            }))?;
            println!("wrote {vk:?}");
        }

        Cmd::Prove { optimize, model, settings, input, witness, proof, salt, segment_po2, receipt } => {
            // From input.json, or from a witness (its input data and salt).
            let (pi, expected) = match &witness {
                None => (prove_input(&model, &settings, input.as_ref().unwrap(), &salt, optimize)?, None),
                Some(wp) => {
                    let w: Value = serde_json::from_slice(&fs::read(wp).with_context(|| format!("reading {wp:?}"))?)?;
                    let model_bytes = fs::read(&model).with_context(|| format!("reading {model:?}"))?;
                    ensure!(
                        w["model_sha256"].as_str() == Some(hex::encode(zpoq_core::sha256(&model_bytes)).as_str()),
                        "the witness was made with a different model file"
                    );
                    let inputs: Vec<Vec<f32>> = serde_json::from_value(w["input_data"].clone()).context("witness: input_data")?;
                    let wsalt = w["salt"].as_str().map(hex::decode).transpose().context("witness: salt")?;
                    ensure!(salt.is_none() || parse_salt(&salt)? == wsalt, "--salt differs from the witness's salt");
                    let pi = prove_input_data(&model, &settings, inputs, wsalt, optimize, false)?;
                    ensure!(settings_json(&pi.settings) == w["settings"] && quant_json(&pi.quant) == w["quant"], "the witness was made with other settings");
                    (pi, Some(w["public"].clone()))
                }
            };
            // Fail fast, natively, before spending time proving.
            zpoq_core::execute(&pi).map_err(|e| anyhow!("model check failed: {e}"))?;
            let t = Instant::now();
            let opts = match receipt.as_str() {
                "succinct" => ProverOpts::succinct(),
                "composite" => ProverOpts::composite(),
                other => bail!("--receipt must be succinct or composite, not {other:?}"),
            };
            // RISC Zero may end a run with a segment as small as 2^13 cycles
            // (risc0-zkp MIN_CYCLES_PO2), but succinct receipts can only lift
            // segments of 2^14 or more (risc0-circuit-recursion MIN_LIFT_PO2), so
            // a run that spills just past a segment boundary cannot be proven.
            // Only when proving fails is the run executed again to check for such
            // a segment; then larger segments are used. Other errors are returned.
            let mut po2 = segment_po2;
            let info = loop {
                match default_prover().prove_with_opts(guest_env(&pi, Some(po2))?, ZPOQ_GUEST_ELF, &opts) {
                    Ok(info) => break info,
                    Err(e) => {
                        let session = default_executor().execute(guest_env(&pi, Some(po2))?, ZPOQ_GUEST_ELF)?;
                        let tiny = session.segments.iter().any(|s| s.po2 < MIN_LIFT_PO2);
                        if !(receipt == "succinct" && tiny && po2 < MAX_SEGMENT_PO2) {
                            return Err(e);
                        }
                        eprintln!("a segment below 2^{MIN_LIFT_PO2} cycles cannot be lifted; retrying with --segment-po2 {}", po2 + 1);
                        po2 += 1;
                    }
                }
            };
            let secs = t.elapsed().as_secs_f64();
            let receipt = info.receipt;
            let journal: Journal = postcard::from_bytes(&receipt.journal.bytes).context("decoding journal")?;
            if let Some(exp) = &expected {
                ensure!(&journal_json(&journal) == exp, "the proof does not commit what the witness says (public values differ); proof not written");
            }
            let dev = matches!(receipt.inner, InnerReceipt::Fake(_));
            let kind = match &receipt.inner {
                InnerReceipt::Composite(_) => "composite",
                InnerReceipt::Succinct(_) => "succinct",
                InnerReceipt::Fake(_) => "fake",
                _ => "other",
            };
            write_json(&proof, &json!({
                "zpoq_proof_version": 1,
                "image_id": image_id_hex(),
                "receipt_kind": kind,
                "dev_mode": dev,
                "public": journal_json(&journal),
                "receipt": hex::encode(bincode::serialize(&receipt)?),
            }))?;
            eprintln!("cycles: {}, segments: {}, proving: {secs:.1}s{}", info.stats.total_cycles, info.stats.segments, if dev { " (DEV MODE: not a real proof)" } else { "" });
            println!("wrote {proof:?}");
        }

        Cmd::GenWitness { model, settings, input, witness, salt, optimize } => {
            let pi = prove_input_data(&model, &settings, read_inputs(&input)?, parse_salt(&salt)?, optimize, true)?;
            let model_bytes = fs::read(&model)?;
            let w = run_witness(&pi)?;
            write_json(&witness, &witness_json(&w, &model_bytes, &pi))?;
            println!("wrote {witness:?}");
        }

        Cmd::CheckWitness { proof, witness, allow_dev } => {
            let p: Value = serde_json::from_slice(&fs::read(&proof)?)?;
            let w: Value = serde_json::from_slice(&fs::read(&witness)?)?;
            let receipt: Receipt = bincode::deserialize(&hex_field(&p, "receipt")?).context("decoding receipt")?;
            // The receipt must be valid for the program it names, so its
            // journal is what that program really committed.
            let image_id = Digest::try_from(hex_field(&p, "image_id")?.as_slice()).map_err(|_| anyhow!("bad image_id"))?;
            let is_fake = matches!(receipt.inner, InnerReceipt::Fake(_));
            ensure!(!is_fake || allow_dev, "this is a dev-mode (fake) proof; refusing it");
            receipt
                .verify_with_context(&VerifierContext::default().with_dev_mode(allow_dev), image_id)
                .map_err(|e| anyhow!("proof is invalid: {e}"))?;
            let j: Journal = postcard::from_bytes(&receipt.journal.bytes).context("decoding journal")?;

            let salt = w["salt"].as_str().map(hex::decode).transpose().context("witness: salt")?;
            let ins = witness_tensors(&w, "inputs")?;
            let outs = witness_tensors(&w, "outputs")?;
            let wh = |k: &str| w[k]["sha256"].as_str().unwrap_or("").to_string();
            let mut checks: Vec<Value> = Vec::new();
            let mut ok = true;
            let mut check = |item: &str, pass: bool, detail: String| {
                ok &= pass;
                checks.push(json!({"item": item, "ok": pass, "detail": detail}));
            };
            // The witness file agrees with itself (values vs their hashes).
            let group_hashes = |mode: &Value, ts: &[CTensor]| {
                tensor_hashes_json(&if mode == "per_tensor" {
                    TensorHashes::PerTensor(hash_each_tensor(ts, salt.as_deref()))
                } else {
                    TensorHashes::Combined(hash_tensors(ts, salt.as_deref()))
                })
            };
            let hi = group_hashes(&w["settings"]["input_hash_mode"], &ins);
            let ho = group_hashes(&w["settings"]["output_hash_mode"], &outs);
            check("witness inputs hash", hi == w["processed_inputs"]["sha256"], format!("sha256 of the listed inputs = {hi}"));
            check("witness outputs hash", ho == w["processed_outputs"]["sha256"], format!("sha256 of the listed outputs = {ho}"));
            // The proof against the witness.
            check("settings", settings_json(&j.settings) == w["settings"], "visibility settings".into());
            check("scales", quant_json(&j.quant) == w["quant"], "scale settings".into());
            check("architecture", hex::encode(j.arch_hash) == w["arch_hash"].as_str().unwrap_or(""), hex::encode(j.arch_hash));
            for (item, c, mine) in [("inputs", &j.inputs, &ins), ("outputs", &j.outputs, &outs)] {
                match c {
                    Committed::Hidden => check(item, true, "private: not in the proof, nothing to compare".into()),
                    Committed::Hash(h) => {
                        let my_hash = hex::encode(hash_tensors(mine, salt.as_deref()));
                        check(item, hex::encode(h) == my_hash, format!("proof commits sha256 {}; witness values hash to {my_hash}", hex::encode(h)))
                    }
                    Committed::Hashes(hs) => {
                        let my_hashes = hash_each_tensor(mine, salt.as_deref());
                        let differ: Vec<usize> = (0..hs.len().max(my_hashes.len())).filter(|i| hs.get(*i) != my_hashes.get(*i)).collect();
                        check(item, differ.is_empty(), if differ.is_empty() {
                            format!("proof commits sha256 {}, equal to the witness values' hashes", hashes_json(hs))
                        } else {
                            format!("tensors {differ:?} (counting from 0) differ: proof commits sha256 {}; witness values hash to {}", hashes_json(hs), hashes_json(&my_hashes))
                        })
                    }
                    Committed::Values(v) => check(item, v == mine, "public values equal to the witness's".into()),
                }
            }
            match &j.params {
                Committed::Hidden => check("params", true, "private: not in the proof, nothing to compare".into()),
                Committed::Hashes(_) => check("params", false, "unexpected per-tensor hashes".into()),
                Committed::Hash(h) => check("params", hex::encode(h) == wh("processed_params"), format!("proof commits sha256 {}", hex::encode(h))),
                Committed::Values(v) => {
                    let hp = hex::encode(hash_params(v));
                    check("params", hp == wh("processed_params"), format!("public params hash to {hp}"))
                }
            }
            println!("{}", serde_json::to_string_pretty(&json!({"consistent": ok, "dev_mode": is_fake, "checks": checks}))?);
            if !ok {
                std::process::exit(1);
            }
        }

        Cmd::Compress { proof, out } => {
            let mut p: Value = serde_json::from_slice(&fs::read(&proof)?)?;
            let receipt: Receipt = bincode::deserialize(&hex_field(&p, "receipt")?).context("decoding receipt")?;
            ensure!(matches!(receipt.inner, InnerReceipt::Composite(_)), "not a composite proof");
            let t = Instant::now();
            let succinct = default_prover().compress(&ProverOpts::succinct(), &receipt)?;
            p["receipt"] = json!(hex::encode(bincode::serialize(&succinct)?));
            p["receipt_kind"] = json!("succinct");
            write_json(&out, &p)?;
            eprintln!("compressed in {:.1}s", t.elapsed().as_secs_f64());
            println!("wrote {out:?}");
        }

        Cmd::Verify { proof, vk, allow_dev } => {
            let p: Value = serde_json::from_slice(&fs::read(&proof)?)?;
            let k: Value = serde_json::from_slice(&fs::read(&vk)?)?;
            // 0. The vk: a format and hash algorithm this build understands.
            ensure!(k["zpoq_vk_version"].as_u64() == Some(VK_VERSION),
                    "unsupported vk version {} (this build of zpoq expects {VK_VERSION}); regenerate the vk with `zpoq setup`",
                    k["zpoq_vk_version"]);
            ensure!(k["hash_alg"].as_str() == Some(HASH_ALG), "the vk's hash algorithm is {}, not {HASH_ALG}", k["hash_alg"]);

            // The proof file's image_id is only a label: what binds the program
            // is the receipt, checked against the vk's image ID below. When the
            // label already differs from the vk, say so plainly rather than
            // failing with a generic "proof is invalid".
            if let (Some(pid), Some(kid)) = (p["image_id"].as_str(), k["image_id"].as_str()) {
                ensure!(pid.eq_ignore_ascii_case(kid),
                        "the proof file says it was made by program {pid}, but the vk expects program {kid} (a different build or version of zpoq)");
            }

            let receipt: Receipt = bincode::deserialize(&hex_field(&p, "receipt")?).context("decoding receipt")?;

            // 1. The STARK: this exact guest program ran and produced this journal.
            //    The image ID comes from the vk, never from the proof file.
            let image_id = Digest::try_from(hex_field(&k, "image_id")?.as_slice()).map_err(|_| anyhow!("bad image_id"))?;
            let is_fake = matches!(receipt.inner, InnerReceipt::Fake(_));
            ensure!(!is_fake || allow_dev, "this is a dev-mode (fake) proof; refusing it");
            let ctx = VerifierContext::default().with_dev_mode(allow_dev);
            receipt.verify_with_context(&ctx, image_id).map_err(|e| anyhow!("proof is invalid: {e}"))?;

            // 2. The statement: read from the verified journal, never from the
            //    proof file's "public" field.
            let j: Journal = postcard::from_bytes(&receipt.journal.bytes).context("decoding journal")?;
            ensure!(j.version == j.settings.journal_version(), "unsupported journal version {}", j.version);
            ensure!(j.hash_alg == HASH_ALG, "unexpected hash algorithm {}", j.hash_alg);
            ensure!(settings_json(&j.settings) == k["settings"], "settings in the proof do not match the vk");
            ensure!(quant_json(&j.quant) == k["quant"], "scale settings in the proof do not match the vk");
            ensure!(hex::encode(j.arch_hash) == k["arch_hash"].as_str().unwrap_or(""), "model architecture does not match the vk");
            if let Some(ph) = k["params_hash"].as_str() {
                match &j.params {
                    Committed::Hash(h) if hex::encode(h) == ph => {}
                    _ => bail!("model weights do not match the vk (fixed params)"),
                }
            }
            println!("{}", serde_json::to_string_pretty(&json!({"verified": true, "dev_mode": is_fake, "public": journal_json(&j)}))?);
        }
    }
    Ok(())
}
