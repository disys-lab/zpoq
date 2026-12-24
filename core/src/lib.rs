//! zpoq-core: code shared by the zkVM guest and the host.
//!
//! It defines the ezkl-compatible visibility settings, the canonical byte
//! encodings that get hashed with SHA-256, the split of an ONNX model into
//! architecture and weights, the inference step (tract), and the journal
//! (the public outputs a proof commits to).

use prost::Message;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tract_onnx::pb;
use tract_onnx::prelude::*;

pub mod circuit;
pub mod quant;
pub use quant::Quant;

/// Version 2 adds fixed-point tensors and the scale settings; version 3 makes
/// fixed-point proofs commit to the compiled circuit's hashes.
pub const JOURNAL_VERSION: u32 = 3;
/// Version of a journal that commits one hash per input tensor, per output
/// tensor, or both. Every other journal keeps `JOURNAL_VERSION` and its exact
/// encoding.
pub const JOURNAL_VERSION_PER_TENSOR: u32 = 4;
pub const HASH_ALG: &str = "sha256";

pub type Hash = [u8; 32];

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

/// The ezkl visibility modes this library supports. ezkl's `polycommit`
/// (KZG) and `hashed/private/<outlets>` are rejected by the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Vis {
    Private,
    Public,
    Hashed,
    Fixed,
    /// `Hashed` with `input_hash_mode` or `output_hash_mode` "per_tensor":
    /// one hash per tensor instead of one over all of them. Inputs and
    /// outputs only, not params. Last, so that the encoding of the other
    /// modes is unchanged.
    HashedPerTensor,
}

impl Vis {
    /// The canonical spelling, as ezkl prints it.
    pub fn canonical(&self) -> &'static str {
        match self {
            Vis::Private => "private",
            Vis::Public => "public",
            Vis::Hashed | Vis::HashedPerTensor => "hashed/public",
            Vis::Fixed => "fixed",
        }
    }
}

/// The only part of the settings that is published: one mode each for the
/// inputs, the outputs and the params, as in ezkl's `run_args`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Settings {
    pub input_visibility: Vis,
    pub output_visibility: Vis,
    pub param_visibility: Vis,
}

impl Settings {
    pub fn validate(&self) -> Result<(), String> {
        if self.input_visibility == Vis::Fixed || self.output_visibility == Vis::Fixed {
            return Err("\"fixed\" is only allowed for param_visibility, as in ezkl".into());
        }
        if self.param_visibility == Vis::HashedPerTensor {
            return Err("per-tensor hashing is only supported for inputs and outputs".into());
        }
        Ok(())
    }

    /// The journal version a proof with these settings has.
    pub fn journal_version(&self) -> u32 {
        if self.input_visibility == Vis::HashedPerTensor || self.output_visibility == Vis::HashedPerTensor {
            JOURNAL_VERSION_PER_TENSOR
        } else {
            JOURNAL_VERSION
        }
    }
}

// ---------------------------------------------------------------------------
// Prover input and journal
// ---------------------------------------------------------------------------

/// A float tensor with its shape (float mode).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct F32Tensor {
    pub dims: Vec<u64>,
    pub data: Vec<f32>,
}

/// The values of a committed tensor: f32 (float mode) or fixed-point
/// integers with their scale (value = integer / 2^scale).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TensorVals {
    F32(Vec<f32>),
    Fixed { scale: i32, values: Vec<i64> },
}

/// A tensor as committed in the journal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CTensor {
    pub dims: Vec<u64>,
    pub vals: TensorVals,
}

impl From<F32Tensor> for CTensor {
    fn from(t: F32Tensor) -> Self {
        CTensor { dims: t.dims, vals: TensorVals::F32(t.data) }
    }
}

impl From<quant::FxOut> for CTensor {
    fn from(t: quant::FxOut) -> Self {
        CTensor { dims: t.dims.iter().map(|d| *d as u64).collect(), vals: TensorVals::Fixed { scale: t.scale, values: t.values } }
    }
}

/// One model weight (an ONNX initializer), in canonical little-endian bytes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Param {
    pub name: String,
    pub data_type: i32,
    pub dims: Vec<i64>,
    pub data: Vec<u8>,
}

/// What the host sends to the guest. Nothing in here is public unless the
/// guest commits it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProveInput {
    pub settings: Settings,
    pub onnx: Vec<u8>,
    /// One flat list per model input, as in ezkl's `input_data`.
    pub inputs: Vec<Vec<f32>>,
    /// Optional salt mixed into hashed inputs and outputs.
    pub salt: Option<Vec<u8>>,
    /// Run tract's graph optimiser before inference (float mode only). It
    /// changes how the model is evaluated, not what is proven. Off by default:
    /// for small models the optimiser costs far more cycles than it saves.
    pub optimize: bool,
    /// ezkl-style fixed point: Some(scales) runs the model on integers, as
    /// ezkl does; None runs it in f32 (float mode).
    pub quant: Option<Quant>,
    /// A circuit compiled on the host (`compile_circuit`). If None in
    /// fixed-point mode, the guest compiles `onnx` itself; the result, and so
    /// the proof's hashes, are the same.
    pub circuit: Option<Vec<u8>>,
    /// Witness mode (`gen_witness`): the guest outputs the full witness,
    /// private values included, instead of the journal. Only ever run in the
    /// executor; such output is not a journal and never verifies.
    pub witness: bool,
}

/// Header of a witness-mode output, so it can never be read as a journal.
pub const WITNESS_MAGIC: &[u8; 8] = b"ZPOQWITN";
pub const WITNESS_VERSION: u32 = 1;

/// Everything behind a proof (ezkl's witness): the values the model actually
/// ran on and produced, whatever their visibility, the hashes of all three
/// groups, and the journal a proof would commit. For the prover's own
/// debugging: it contains private values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Witness {
    pub version: u32,
    /// Quantized inputs (fixed point) or f32 inputs (float mode).
    pub inputs: Vec<CTensor>,
    pub outputs: Vec<CTensor>,
    /// SHA-256 of each group, computed whatever the visibility (with the salt
    /// for inputs and outputs, as hashed mode does).
    pub processed_inputs: TensorHashes,
    pub processed_outputs: TensorHashes,
    pub processed_params: Hash,
    pub journal: Journal,
}

/// The hashes of a proof's inputs or outputs: one over all of them, or one per
/// tensor (`input_hash_mode` / `output_hash_mode`), in the order of the ONNX
/// graph's inputs or outputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TensorHashes {
    Combined(Hash),
    PerTensor(Vec<Hash>),
}

/// The name this type had when only inputs could be hashed per tensor.
pub type InputHashes = TensorHashes;

/// A committed value: nothing, a hash, or the values themselves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Committed<T> {
    Hidden,
    Hash(Hash),
    Values(T),
    /// One hash per tensor (inputs or outputs). Last, so that the encoding of
    /// the other variants is unchanged.
    Hashes(Vec<Hash>),
}

/// The public outputs of a proof.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Journal {
    pub version: u32,
    pub hash_alg: String,
    pub settings: Settings,
    /// Always committed; plays the role of ezkl's verifying key. Fixed point:
    /// SHA-256 of the compiled circuit without its constants' values. Float
    /// mode: SHA-256 of the ONNX graph without its weights' data.
    pub arch_hash: Hash,
    /// The scale settings (always public, as in ezkl's settings and vk), or
    /// None in float mode.
    pub quant: Option<Quant>,
    pub params: Committed<Vec<Param>>,
    pub inputs: Committed<Vec<CTensor>>,
    pub outputs: Committed<Vec<CTensor>>,
}

// ---------------------------------------------------------------------------
// Canonical encodings and hashes
// ---------------------------------------------------------------------------

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_bytes(buf: &mut Vec<u8>, b: &[u8]) {
    put_u32(buf, b.len() as u32);
    buf.extend_from_slice(b);
}

pub fn sha256(data: &[u8]) -> Hash {
    Sha256::digest(data).into()
}

/// SHA-256 of a list of tensors:
/// "zpoq/tensors/v1" | salt (u32 length + bytes, empty if none) | u32 count |
/// per tensor, all little-endian:
///   f32:         u8 1 | u32 ndim | u64 dims | f32 values
///   fixed point: u8 2 | i32 scale | u32 ndim | u64 dims | i64 values
pub fn hash_tensors(tensors: &[CTensor], salt: Option<&[u8]>) -> Hash {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"zpoq/tensors/v1");
    put_bytes(&mut buf, salt.unwrap_or(&[]));
    put_u32(&mut buf, tensors.len() as u32);
    for t in tensors {
        let dims = |buf: &mut Vec<u8>| {
            put_u32(buf, t.dims.len() as u32);
            for d in &t.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
        };
        match &t.vals {
            TensorVals::F32(data) => {
                buf.push(1);
                dims(&mut buf);
                for x in data {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            TensorVals::Fixed { scale, values } => {
                buf.push(2);
                buf.extend_from_slice(&scale.to_le_bytes());
                dims(&mut buf);
                for x in values {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
    sha256(&buf)
}

/// Each tensor hashed on its own, exactly as `hash_tensors` hashes a list of
/// one. So the hash of a proof's only output equals the hash of the same
/// tensor (same shape, scale and salt) as one of several inputs of another.
pub fn hash_each_tensor(tensors: &[CTensor], salt: Option<&[u8]>) -> Vec<Hash> {
    tensors.iter().map(|t| hash_tensors(std::slice::from_ref(t), salt)).collect()
}

/// SHA-256 of the model weights, in the order the ONNX file lists them:
/// "zpoq/params/v1" | u32 count | per param: name | i32 ONNX data type |
/// u32 ndim | i64 dims | data (u32 length + LE bytes).
pub fn hash_params(params: &[Param]) -> Hash {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"zpoq/params/v1");
    put_u32(&mut buf, params.len() as u32);
    for p in params {
        put_bytes(&mut buf, p.name.as_bytes());
        buf.extend_from_slice(&p.data_type.to_le_bytes());
        put_u32(&mut buf, p.dims.len() as u32);
        for d in &p.dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        put_bytes(&mut buf, &p.data);
    }
    sha256(&buf)
}

// ---------------------------------------------------------------------------
// Model: split into architecture and weights
// ---------------------------------------------------------------------------

const ONNX_FLOAT: i32 = 1;
const ONNX_INT32: i32 = 6;
const ONNX_INT64: i32 = 7;
const ONNX_DOUBLE: i32 = 11;
const ONNX_EXTERNAL: i32 = 1;

/// The canonical little-endian bytes of an initializer.
fn initializer_bytes(t: &pb::TensorProto) -> Result<Vec<u8>, String> {
    if !t.raw_data.is_empty() {
        return Ok(t.raw_data.clone());
    }
    let mut out = Vec::new();
    match t.data_type {
        ONNX_FLOAT => t.float_data.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ONNX_INT32 => t.int32_data.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ONNX_INT64 => t.int64_data.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ONNX_DOUBLE => t.double_data.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        other => {
            let empty = t.int32_data.is_empty()
                && t.uint64_data.is_empty()
                && t.string_data.is_empty()
                && t.float_data.is_empty()
                && t.int64_data.is_empty()
                && t.double_data.is_empty();
            if !empty {
                return Err(format!(
                    "initializer {:?}: data type {other} stored outside raw_data is not supported",
                    t.name
                ));
            }
        }
    }
    Ok(out)
}

/// A parsed model: the proto, the hash of its weight-free architecture, and
/// its weights.
pub struct SplitModel {
    pub proto: pb::ModelProto,
    pub arch_hash: Hash,
    pub params: Vec<Param>,
}

pub fn split_model(onnx: &[u8]) -> Result<SplitModel, String> {
    let proto = pb::ModelProto::decode(onnx).map_err(|e| format!("not a valid ONNX file: {e}"))?;
    let graph = proto.graph.as_ref().ok_or("ONNX file has no graph")?;
    if !graph.sparse_initializer.is_empty() {
        return Err("sparse initializers are not supported".into());
    }
    let mut params = Vec::with_capacity(graph.initializer.len());
    for t in &graph.initializer {
        if t.data_location == Some(ONNX_EXTERNAL) || !t.external_data.is_empty() {
            return Err(format!(
                "initializer {:?} uses external data; export the model with all weights inside the .onnx file",
                t.name
            ));
        }
        params.push(Param {
            name: t.name.clone(),
            data_type: t.data_type,
            dims: t.dims.clone(),
            data: initializer_bytes(t)?,
        });
    }

    // Architecture: the same proto with every initializer's data removed
    // (names, types and shapes stay), re-encoded deterministically.
    let mut arch = proto.clone();
    if let Some(g) = arch.graph.as_mut() {
        for t in g.initializer.iter_mut() {
            t.raw_data.clear();
            t.float_data.clear();
            t.int32_data.clear();
            t.int64_data.clear();
            t.double_data.clear();
            t.uint64_data.clear();
            t.string_data.clear();
        }
    }
    let mut buf = b"zpoq/arch/v1".to_vec();
    arch.encode(&mut buf).map_err(|e| e.to_string())?;
    let arch_hash = sha256(&buf);

    Ok(SplitModel { proto, arch_hash, params })
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------

/// One model input as declared in the ONNX graph: element type and shape,
/// with `None` for symbolic dimensions (such as a batch size).
pub struct InputDecl {
    pub name: String,
    pub datum_type: DatumType,
    pub dims: Vec<Option<usize>>,
}

fn onnx_datum_type(elem_type: i32) -> Result<DatumType, String> {
    Ok(match elem_type {
        0 | 1 => DatumType::F32,
        2 => DatumType::U8,
        3 => DatumType::I8,
        4 => DatumType::U16,
        5 => DatumType::I16,
        6 => DatumType::I32,
        7 => DatumType::I64,
        9 => DatumType::Bool,
        10 => DatumType::F16,
        11 => DatumType::F64,
        12 => DatumType::U32,
        13 => DatumType::U64,
        other => return Err(format!("unsupported ONNX input element type {other}")),
    })
}

/// The model's real inputs: graph inputs that are not initializers.
pub fn input_decls(proto: &pb::ModelProto) -> Result<Vec<InputDecl>, String> {
    let graph = proto.graph.as_ref().ok_or("ONNX file has no graph")?;
    let inits: std::collections::HashSet<&str> =
        graph.initializer.iter().map(|t| t.name.as_str()).collect();
    let mut decls = Vec::new();
    for vi in graph.input.iter().filter(|vi| !inits.contains(vi.name.as_str())) {
        let tensor = match vi.r#type.as_ref().and_then(|t| t.value.as_ref()) {
            Some(pb::type_proto::Value::TensorType(t)) => t,
            _ => return Err(format!("input {:?} is not a tensor", vi.name)),
        };
        let shape = tensor.shape.as_ref().ok_or(format!("input {:?} has no shape", vi.name))?;
        let dims = shape
            .dim
            .iter()
            .map(|d| match &d.value {
                Some(pb::tensor_shape_proto::dimension::Value::DimValue(v)) if *v > 0 => Some(*v as usize),
                _ => None,
            })
            .collect();
        decls.push(InputDecl { name: vi.name.clone(), datum_type: onnx_datum_type(tensor.elem_type)?, dims });
    }
    Ok(decls)
}

/// Concrete shape for `n` values: one symbolic dimension is inferred from the
/// data length, any others are set to 1 (ezkl's default batch size).
pub(crate) fn concrete_shape(decl: &InputDecl, n: usize) -> Result<Vec<usize>, String> {
    let known: usize = decl.dims.iter().map(|d| d.unwrap_or(1)).product();
    let symbolic: Vec<usize> = decl.dims.iter().enumerate().filter(|(_, d)| d.is_none()).map(|(i, _)| i).collect();
    let mut shape: Vec<usize> = decl.dims.iter().map(|d| d.unwrap_or(1)).collect();
    if n != known && symbolic.len() == 1 && known > 0 && n % known == 0 {
        shape[symbolic[0]] = n / known;
    }
    let need: usize = shape.iter().product();
    if need != n {
        return Err(format!("input {:?}: shape {shape:?} needs {need} values, got {n}", decl.name));
    }
    Ok(shape)
}

/// Runs the model on flat inputs (given as f32, cast to each input's declared
/// type) and returns the inputs and outputs as f32 tensors.
pub fn run_model(proto: &pb::ModelProto, inputs: &[Vec<f32>], optimize: bool) -> Result<(Vec<F32Tensor>, Vec<F32Tensor>), String> {
    run_model_traced(proto, inputs, optimize, &mut |_| {})
}

pub fn run_model_traced(
    proto: &pb::ModelProto,
    inputs: &[Vec<f32>],
    optimize: bool,
    mark: &mut dyn FnMut(&str),
) -> Result<(Vec<F32Tensor>, Vec<F32Tensor>), String> {
    let err = |e: TractError| format!("{e:?}");
    let decls = input_decls(proto)?;
    if decls.len() != inputs.len() {
        return Err(format!("model has {} inputs but {} were given", decls.len(), inputs.len()));
    }
    let mut model = tract_onnx::onnx().model_for_proto_model(proto).map_err(err)?;
    mark("tract: model loaded");
    let mut tensors = TVec::new();
    let mut in_tensors = Vec::new();
    for (i, (decl, data)) in decls.iter().zip(inputs).enumerate() {
        let shape = concrete_shape(decl, data.len())?;
        model.set_input_fact(i, decl.datum_type.fact(&shape).into()).map_err(err)?;
        let t = Tensor::from_shape(&shape, data).map_err(err)?;
        let t = if decl.datum_type == DatumType::F32 { t } else { t.cast_to_dt(decl.datum_type).map_err(err)?.into_owned() };
        tensors.push(t.into());
        in_tensors.push(F32Tensor { dims: shape.iter().map(|d| *d as u64).collect(), data: data.clone() });
    }
    let typed = model.into_typed().map_err(err)?;
    mark("tract: typed");
    // tract's optimiser costs a fixed ~3.3M cycles in the zkVM. On a small MLP
    // the totals were: optimised 4.77M, decluttered 4.12M, typed graph as is
    // 2.57M. Larger models can recover the cost, so it is the prover's choice.
    let plan = if optimize {
        let m = typed.into_optimized().map_err(err)?;
        mark("tract: optimized");
        m.into_runnable().map_err(err)?
    } else {
        typed.into_runnable().map_err(err)?
    };
    mark("tract: plan");
    let outs = plan.run(tensors).map_err(err)?;
    mark("tract: inference");
    let mut out_tensors = Vec::new();
    for t in outs {
        let t = t.cast_to::<f32>().map_err(err)?;
        out_tensors.push(F32Tensor {
            dims: t.shape().iter().map(|d| *d as u64).collect(),
            data: t
                .try_as_plain_ram()
                .and_then(|v| v.as_slice::<f32>().map(|s| s.to_vec()))
                .map_err(err)?,
        });
    }
    Ok((in_tensors, out_tensors))
}

// ---------------------------------------------------------------------------
// The whole statement: what the guest proves
// ---------------------------------------------------------------------------

/// Runs the model and builds the journal according to the settings. The
/// guest calls this inside the zkVM; the host can call it natively to see
/// what a proof will contain.
pub fn execute(input: &ProveInput) -> Result<Journal, String> {
    execute_traced(input, &mut |_| {})
}

/// `execute`, calling `mark` after each stage (the guest uses it to report
/// cycle counts).
pub fn execute_traced(input: &ProveInput, mark: &mut dyn FnMut(&str)) -> Result<Journal, String> {
    Ok(execute_full(input, mark)?.journal)
}

/// Runs the model and returns the witness, which includes the journal.
pub fn execute_full(input: &ProveInput, mark: &mut dyn FnMut(&str)) -> Result<Witness, String> {
    input.settings.validate()?;
    // Fixed point runs a circuit (compiled on the host, or here from ONNX) and
    // commits to the circuit's hashes; float mode runs the ONNX model with
    // tract and commits to the ONNX file's.
    let (ins, outs, arch_hash, model_params): (Vec<CTensor>, Vec<CTensor>, Hash, Vec<Param>) = match &input.quant {
        Some(q) => {
            let c = match &input.circuit {
                Some(bytes) => circuit::from_bytes(bytes)?,
                None => {
                    let split = split_model(&input.onnx)?;
                    mark("split");
                    quant::compile_onnx(&split.proto, &input.inputs, q, mark)?
                }
            };
            if c.quant != *q {
                return Err("the circuit was compiled with other scale settings".into());
            }
            mark("circuit: loaded");
            let arch = circuit::arch_hash(&c)?;
            let params = circuit::params(&c);
            mark("circuit: hashes");
            let (i, o) = circuit::execute(&c, &input.inputs, mark)?;
            (i.into_iter().map(Into::into).collect(), o.into_iter().map(Into::into).collect(), arch, params)
        }
        None => {
            if input.circuit.is_some() {
                return Err("compiled circuits are fixed point; the settings have no scales".into());
            }
            let split = split_model(&input.onnx)?;
            mark("split + architecture hash");
            let (i, o) = run_model_traced(&split.proto, &input.inputs, input.optimize, mark)?;
            (i.into_iter().map(Into::into).collect(), o.into_iter().map(Into::into).collect(), split.arch_hash, split.params)
        }
    };
    let salt = input.salt.as_deref();

    // Hashes are computed only where the settings need them, or for a
    // witness (which reports all three); proving pays for nothing extra.
    let s = &input.settings;
    let need = |v: Vis| input.witness || matches!(v, Vis::Hashed | Vis::Fixed);
    let processed_params = if need(s.param_visibility) { hash_params(&model_params) } else { [0; 32] };
    let group = |v: Vis, t: &[CTensor]| match v {
        Vis::HashedPerTensor => TensorHashes::PerTensor(hash_each_tensor(t, salt)),
        v if need(v) => TensorHashes::Combined(hash_tensors(t, salt)),
        _ => TensorHashes::Combined([0; 32]),
    };
    let processed_inputs = group(s.input_visibility, &ins);
    let processed_outputs = group(s.output_visibility, &outs);
    let params = match input.settings.param_visibility {
        Vis::Private => Committed::Hidden,
        Vis::Public => Committed::Values(model_params),
        Vis::Hashed | Vis::Fixed => Committed::Hash(processed_params),
        Vis::HashedPerTensor => unreachable!("rejected by validate"),
    };
    let commit = |v: Vis, t: &Vec<CTensor>, h: &TensorHashes| match (v, h) {
        (Vis::Private, _) => Committed::Hidden,
        (Vis::Public, _) => Committed::Values(t.clone()),
        (Vis::Hashed, TensorHashes::Combined(h)) => Committed::Hash(*h),
        (Vis::HashedPerTensor, TensorHashes::PerTensor(hs)) => Committed::Hashes(hs.clone()),
        _ => unreachable!("rejected by validate"),
    };

    let journal = Journal {
        version: input.settings.journal_version(),
        hash_alg: HASH_ALG.into(),
        settings: input.settings,
        arch_hash,
        quant: input.quant,
        params,
        inputs: commit(input.settings.input_visibility, &ins, &processed_inputs),
        outputs: commit(input.settings.output_visibility, &outs, &processed_outputs),
    };
    mark("commitments");
    // Outside witness mode only the journal is used; skip carrying the values.
    let (ins, outs) = if input.witness { (ins, outs) } else { (vec![], vec![]) };
    Ok(Witness { version: WITNESS_VERSION, inputs: ins, outputs: outs, processed_inputs, processed_outputs, processed_params, journal })
}
