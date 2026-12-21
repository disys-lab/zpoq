//! Compiled circuits: zpoq's counterpart of ezkl's `compile_circuit`.
//!
//! `compile` walks the decluttered tract graph once, without data, and makes
//! every fixed-point decision in advance: which scale each constant is
//! quantized at, where inputs are multiplied up to a common scale, where
//! results are rebased, the geometry of every einsum and convolution. The
//! result is a `Circuit`: quantized constants plus a flat list of steps on
//! value slots. `execute` runs it on integers. Scales depend only on the
//! settings and the graph, never on the data, so this split loses nothing.
//!
//! The zkVM always executes a circuit: either one compiled on the host
//! (`zpoq compile-circuit`), or one it compiles itself from an ONNX file. Both
//! produce the same circuit, so the proof commits to the same hashes either
//! way:
//!
//! - architecture hash: the circuit with every constant's values removed;
//! - params hash: the quantized constants.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tract_onnx::prelude::*;
use tract_onnx::tract_core::ops::array::{
    Gather, GatherElements, GatherNd, MultiBroadcastTo, OneHot, Pad, PadMode, ScatterElements, ScatterNd, ScatterReduction,
    Slice, Tile, Topk, Trilu, TypedConcat,
};
use tract_onnx::tract_core::ops::binary::TypedBinOp;
use tract_onnx::tract_core::ops::cast::Cast;
use tract_onnx::tract_core::ops::change_axes::AxisOp;
use tract_onnx::tract_core::ops::cnn::{Conv, KernelFormat, MaxPool, PaddingSpec, PoolSpec, SumPool};
use tract_onnx::tract_core::ops::downsample::Downsample;
use tract_onnx::tract_core::ops::einsum::EinSum;
use tract_onnx::tract_core::ops::element_wise::ElementWiseOp;
use tract_onnx::tract_core::ops::konst::Const;
use tract_onnx::tract_core::ops::logic::Iff;
use tract_onnx::tract_core::ops::nn::{DataFormat, LayerNorm, Reduce, Reducer, Softmax, SoftmaxKind};
use tract_onnx::tract_core::ops::source::TypedSource;

use crate::quant::{
    div_pow2_round, div_round, dot, dot_strided, eval_op, f64_vec, i64_tensor, i64_vec, narrow, quantize_f32, quantize_tensor,
    terr, upscale, FxOut, Quant,
};

type R<T> = Result<T, String>;

pub const CIRCUIT_VERSION: u32 = 1;
/// File header of a compiled circuit.
pub const CIRCUIT_MAGIC: &[u8; 8] = b"ZPOQCIRC";

// ---------------------------------------------------------------------------
// The circuit
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Circuit {
    pub version: u32,
    pub quant: Quant,
    /// Value slots 0..inputs.len() are the model inputs.
    pub inputs: Vec<CInput>,
    /// Constants, loaded into slots by `SOp::Const` steps.
    pub consts: Vec<CConst>,
    /// Each step appends its outputs to the slots, in order.
    pub steps: Vec<Step>,
    /// Model outputs: slot, and its scale (None: raw integers, reported at scale 0).
    pub outputs: Vec<(usize, Option<i32>)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CInput {
    pub dims: Vec<usize>,
    /// Booleans stay raw; every other input is quantized at input_scale.
    pub boolean: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CConst {
    pub dims: Vec<usize>,
    pub data: CData,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CData {
    /// Fixed point: integers at a scale.
    Fixed { scale: i32, values: Vec<i64> },
    /// Raw integers or booleans (indices, masks, counts).
    Int { dt: Dt, values: Vec<i64> },
    /// Float constants used as such (a divisor).
    Float { values: Vec<f64> },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub op: SOp,
    pub ins: Vec<usize>,
    pub n_out: usize,
}

/// A datum type, serializable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dt {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
}

impl Dt {
    fn from(d: DatumType) -> R<Dt> {
        Ok(match d {
            DatumType::Bool => Dt::Bool,
            DatumType::U8 => Dt::U8,
            DatumType::U16 => Dt::U16,
            DatumType::U32 => Dt::U32,
            DatumType::U64 => Dt::U64,
            DatumType::I8 => Dt::I8,
            DatumType::I16 => Dt::I16,
            DatumType::I32 => Dt::I32,
            DatumType::I64 => Dt::I64,
            DatumType::F16 => Dt::F16,
            DatumType::F32 => Dt::F32,
            DatumType::F64 => Dt::F64,
            other => return Err(format!("unsupported datum type {other:?}")),
        })
    }
    fn dt(self) -> DatumType {
        match self {
            Dt::Bool => DatumType::Bool,
            Dt::U8 => DatumType::U8,
            Dt::U16 => DatumType::U16,
            Dt::U32 => DatumType::U32,
            Dt::U64 => DatumType::U64,
            Dt::I8 => DatumType::I8,
            Dt::I16 => DatumType::I16,
            Dt::I32 => DatumType::I32,
            Dt::I64 => DatumType::I64,
            Dt::F16 => DatumType::F16,
            Dt::F32 => DatumType::F32,
            Dt::F64 => DatumType::F64,
        }
    }
}

/// The steps. Fixed-point values are i64 tensors; the scale bookkeeping was
/// done at compile time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SOp {
    /// Loads constant i.
    Const(usize),
    /// x * 2^k
    Upscale { k: i32 },
    /// round(x / 2^k), half away from zero
    Rebase { k: i32 },
    Einsum(EinGeom),
    Conv(ConvGeom),
    /// A tract op evaluated on the integers as they are.
    Tract(TOp),
    /// A tract op evaluated in floating point: fixed-point inputs dequantized
    /// at `scale` (f64, or f32 if the op has no f64 kernel), float outputs
    /// quantized at `scale`.
    TractFloat { op: TOp, scale: i32 },
    /// round(x / c), c a float constant (second input).
    DivConst,
    /// round(x / n) for a constant n.
    DivRound { n: i64 },
    /// round(x / n) elementwise, n the second input.
    DivRoundBy,
    Map(MapF),
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MapF {
    Neg,
    Abs,
    Square,
    Sign,
    /// Cast to an integer type: truncate toward zero, keep the scale.
    TruncScale(i32),
    /// Scaled value to plain integer: round(x / 2^s).
    Unscale(i32),
    /// Raw integers or booleans to i64.
    ToI64,
    /// Fixed point at scale s to a raw type, via f32.
    ToRaw(i32, Dt),
}

// ---------------------------------------------------------------------------
// Tract ops, serializable
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PadSer {
    Explicit(Vec<usize>, Vec<usize>),
    ExplicitOnnxPool(Vec<usize>, Vec<usize>, bool),
    Valid,
    SameUpper,
    SameLower,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoolSer {
    pub data_format: u8,
    pub kernel_shape: Vec<usize>,
    pub padding: PadSer,
    pub dilations: Option<Vec<usize>>,
    pub strides: Option<Vec<usize>>,
    pub input_channels: usize,
    pub output_channels: usize,
}

fn df_to(d: DataFormat) -> u8 {
    match d {
        DataFormat::NCHW => 0,
        DataFormat::NHWC => 1,
        DataFormat::CHW => 2,
        DataFormat::HWC => 3,
    }
}
fn df_from(d: u8) -> DataFormat {
    match d {
        1 => DataFormat::NHWC,
        2 => DataFormat::CHW,
        3 => DataFormat::HWC,
        _ => DataFormat::NCHW,
    }
}

impl PoolSer {
    fn from(p: &PoolSpec) -> PoolSer {
        PoolSer {
            data_format: df_to(p.data_format),
            kernel_shape: p.kernel_shape.to_vec(),
            padding: match &p.padding {
                PaddingSpec::Explicit(a, b) => PadSer::Explicit(a.to_vec(), b.to_vec()),
                PaddingSpec::ExplicitOnnxPool(a, b, c) => PadSer::ExplicitOnnxPool(a.to_vec(), b.to_vec(), *c),
                PaddingSpec::Valid => PadSer::Valid,
                PaddingSpec::SameUpper => PadSer::SameUpper,
                PaddingSpec::SameLower => PadSer::SameLower,
            },
            dilations: p.dilations.as_ref().map(|d| d.to_vec()),
            strides: p.strides.as_ref().map(|d| d.to_vec()),
            input_channels: p.input_channels,
            output_channels: p.output_channels,
        }
    }
    fn to(&self) -> PoolSpec {
        PoolSpec {
            data_format: df_from(self.data_format),
            kernel_shape: self.kernel_shape.iter().copied().collect(),
            padding: match &self.padding {
                PadSer::Explicit(a, b) => PaddingSpec::Explicit(a.iter().copied().collect(), b.iter().copied().collect()),
                PadSer::ExplicitOnnxPool(a, b, c) => {
                    PaddingSpec::ExplicitOnnxPool(a.iter().copied().collect(), b.iter().copied().collect(), *c)
                }
                PadSer::Valid => PaddingSpec::Valid,
                PadSer::SameUpper => PaddingSpec::SameUpper,
                PadSer::SameLower => PaddingSpec::SameLower,
            },
            dilations: self.dilations.as_ref().map(|d| d.iter().copied().collect()),
            strides: self.strides.as_ref().map(|d| d.iter().copied().collect()),
            input_channels: self.input_channels,
            output_channels: self.output_channels,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RedSer {
    ArgMax(bool),
    ArgMin(bool),
    Max,
    Min,
    Sum,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TOp {
    Bin(String),
    Elem { name: String, param: Option<f64> },
    Softmax { axes: Vec<usize>, log: bool },
    LayerNorm { axis: usize, eps: f64 },
    AxisAdd(usize),
    AxisRm(usize),
    AxisMove(usize, usize),
    AxisReshape(usize, Vec<i64>, Vec<i64>),
    Slice { axis: usize, start: i64, end: i64 },
    Broadcast(Vec<usize>),
    Concat(usize),
    Gather(usize),
    GatherElements(usize),
    GatherNd(usize),
    Iff,
    Trilu(bool),
    Downsample { axis: usize, stride: isize, modulo: usize },
    Tile(Vec<i64>),
    Topk { axis: usize, largest: bool, fallback_k: i64 },
    ScatterNd(u8),
    ScatterElements(usize, u8),
    OneHot { axis: usize, dim: usize, dt: Dt, off: f64, on: f64 },
    /// Constant padding value given as i64 (fixed point or raw).
    Pad { pads: Vec<(usize, usize)>, value: Option<i64>, reflect: bool },
    MaxPool(PoolSer),
    SumPool { pool: PoolSer, include_pad: bool },
    Reduce { axes: Vec<usize>, r: RedSer },
    Cast(Dt),
    NearestUpsample(Vec<usize>),
}

/// Casts to tract's symbolic-dimension type are treated as casts to i64.
fn cast_target(to: DatumType) -> DatumType {
    if to == DatumType::TDim { DatumType::I64 } else { to }
}

fn tdim_i64(d: &TDim) -> R<i64> {
    d.to_i64().map_err(|_| format!("dimension {d} is not concrete"))
}

fn scatter_red_to(r: &ScatterReduction) -> u8 {
    match r {
        ScatterReduction::None => 0,
        ScatterReduction::Add => 1,
        ScatterReduction::Mul => 2,
        ScatterReduction::Min => 3,
        ScatterReduction::Max => 4,
    }
}
fn scatter_red_from(r: u8) -> ScatterReduction {
    match r {
        1 => ScatterReduction::Add,
        2 => ScatterReduction::Mul,
        3 => ScatterReduction::Min,
        4 => ScatterReduction::Max,
        _ => ScatterReduction::None,
    }
}

impl TOp {
    /// The serializable form of a tract op, or an error if unsupported.
    fn from_node(node: &TypedNode) -> R<TOp> {
        let name = node.op().name().to_string();
        if let Some(b) = node.op_as::<TypedBinOp>() {
            return Ok(TOp::Bin(b.0.name().to_string()));
        }
        if let Some(e) = node.op_as::<ElementWiseOp>() {
            use tract_onnx::tract_core::ops::{math::PowConst, nn::GeluApproximate, nn::LeakyRelu};
            let param = if let Some(l) = e.0.downcast_ref::<LeakyRelu>() {
                Some(l.alpha as f64)
            } else if let Some(g) = e.0.downcast_ref::<GeluApproximate>() {
                Some(g.fast_impl as u8 as f64)
            } else if let Some(p) = e.0.downcast_ref::<PowConst>() {
                Some(p.exponent as f64)
            } else {
                None
            };
            return Ok(TOp::Elem { name: e.0.name().to_string(), param });
        }
        if let Some(s) = node.op_as::<Softmax>() {
            if s.quant_output_dt.is_some() {
                return Err("quantized softmax is not supported".into());
            }
            return Ok(TOp::Softmax { axes: s.axes.to_vec(), log: matches!(s.kind, SoftmaxKind::LogSoftmax) });
        }
        if let Some(l) = node.op_as::<LayerNorm>() {
            return Ok(TOp::LayerNorm { axis: l.axis, eps: l.eps.cast_to_scalar::<f64>().map_err(terr)? });
        }
        if let Some(a) = node.op_as::<AxisOp>() {
            return Ok(match a {
                AxisOp::Add(i) => TOp::AxisAdd(*i),
                AxisOp::Rm(i) => TOp::AxisRm(*i),
                AxisOp::Move(f, t) => TOp::AxisMove(*f, *t),
                AxisOp::Reshape(at, from, to) => TOp::AxisReshape(
                    *at,
                    from.iter().map(tdim_i64).collect::<R<_>>()?,
                    to.iter().map(tdim_i64).collect::<R<_>>()?,
                ),
            });
        }
        if let Some(s) = node.op_as::<Slice>() {
            return Ok(TOp::Slice { axis: s.axis, start: tdim_i64(&s.start)?, end: tdim_i64(&s.end)? });
        }
        if let Some(b) = node.op_as::<MultiBroadcastTo>() {
            return Ok(TOp::Broadcast(b.shape.as_concrete().ok_or("symbolic broadcast")?.to_vec()));
        }
        if let Some(c) = node.op_as::<TypedConcat>() {
            return Ok(TOp::Concat(c.axis));
        }
        if let Some(g) = node.op_as::<Gather>() {
            if g.output_type.is_some() {
                return Err("typed gather is not supported".into());
            }
            return Ok(TOp::Gather(g.axis));
        }
        if let Some(g) = node.op_as::<GatherElements>() {
            return Ok(TOp::GatherElements(g.axis));
        }
        if let Some(g) = node.op_as::<GatherNd>() {
            return Ok(TOp::GatherNd(g.batch_dims));
        }
        if node.op_is::<Iff>() {
            return Ok(TOp::Iff);
        }
        if let Some(t) = node.op_as::<Trilu>() {
            return Ok(TOp::Trilu(t.upper));
        }
        if let Some(d) = node.op_as::<Downsample>() {
            return Ok(TOp::Downsample { axis: d.axis, stride: d.stride, modulo: d.modulo });
        }
        if let Some(t) = node.op_as::<Tile>() {
            return Ok(TOp::Tile(t.multipliers.iter().map(tdim_i64).collect::<R<_>>()?));
        }
        if let Some(t) = node.op_as::<Topk>() {
            // k is read from the second input at run time; the fallback is only
            // used for typing.
            return Ok(TOp::Topk { axis: t.axis, largest: t.largest, fallback_k: t.fallback_k.to_i64().unwrap_or(0) });
        }
        if let Some(s) = node.op_as::<ScatterNd>() {
            return Ok(TOp::ScatterNd(scatter_red_to(&s.reduction)));
        }
        if let Some(s) = node.op_as::<ScatterElements>() {
            return Ok(TOp::ScatterElements(s.axis, scatter_red_to(&s.reduction)));
        }
        if let Some(o) = node.op_as::<OneHot>() {
            return Ok(TOp::OneHot {
                axis: o.axis,
                dim: o.dim,
                dt: Dt::from(o.off.datum_type())?,
                off: o.off.cast_to_scalar::<f64>().map_err(terr)?,
                on: o.on.cast_to_scalar::<f64>().map_err(terr)?,
            });
        }
        if let Some(m) = node.op_as::<MaxPool>() {
            if m.with_index_outputs.is_some() {
                return Err("max pool with indices is not supported".into());
            }
            return Ok(TOp::MaxPool(PoolSer::from(&m.pool_spec)));
        }
        if let Some(r) = node.op_as::<Reduce>() {
            let red = match r.reducer {
                Reducer::ArgMax(l) => RedSer::ArgMax(l),
                Reducer::ArgMin(l) => RedSer::ArgMin(l),
                Reducer::Max => RedSer::Max,
                Reducer::Min => RedSer::Min,
                Reducer::Sum => RedSer::Sum,
                other => return Err(format!("reduce {other:?} has no direct form")),
            };
            return Ok(TOp::Reduce { axes: r.axes.to_vec(), r: red });
        }
        if let Some(c) = node.op_as::<Cast>() {
            return Ok(TOp::Cast(Dt::from(cast_target(c.to))?));
        }
        if let Some(u) = node.op_as::<tract_onnx::tract_core::ops::nn::NearestUpsample>() {
            return Ok(TOp::NearestUpsample(u.scales.to_vec()));
        }
        Err(format!("op {name} is not supported in fixed-point mode (use float mode)"))
    }

    /// Rebuilds the tract op.
    fn to_tract(&self) -> R<Box<dyn TypedOp>> {
        use tract_onnx::tract_core::ops::{logic, math, nn};
        Ok(match self {
            TOp::Bin(n) => {
                let b: TypedBinOp = match n.as_str() {
                    "Add" => math::add(),
                    "Sub" => math::sub(),
                    "Mul" => math::mul(),
                    "Div" => math::div(),
                    "Max" => math::max(),
                    "Min" => math::min(),
                    "Pow" => math::pow(),
                    "Rem" => math::rem(),
                    "ShiftLeft" => math::shift_left(),
                    "ShiftRight" => math::shift_right(),
                    "BitAnd" => logic::bitand(),
                    "BitOr" => logic::bitor(),
                    "BitXor" => logic::bitxor(),
                    "And" => logic::and(),
                    "Or" => logic::or(),
                    "Xor" => logic::xor(),
                    "Eq" => TypedBinOp(logic::comp_eq(), None),
                    "NE" => TypedBinOp(logic::comp_ne(), None),
                    "LT" => TypedBinOp(logic::comp_lt(), None),
                    "GT" => TypedBinOp(logic::comp_gt(), None),
                    "LTE" => TypedBinOp(logic::comp_lte(), None),
                    "GTE" => TypedBinOp(logic::comp_gte(), None),
                    other => return Err(format!("binary op {other} is not supported")),
                };
                Box::new(b)
            }
            TOp::Elem { name, param } => Box::new(match name.as_str() {
                "Abs" => math::abs(),
                "Acos" => math::acos(),
                "Acosh" => math::acosh(),
                "Asin" => math::asin(),
                "Asinh" => math::asinh(),
                "Atan" => math::atan(),
                "Atanh" => math::atanh(),
                "Ceil" => math::ceil(),
                "Cos" => math::cos(),
                "Cosh" => math::cosh(),
                "Erf" => math::erf(),
                "Exp" => math::exp(),
                "Floor" => math::floor(),
                "Ln" => math::ln(),
                "Neg" => math::neg(),
                "Recip" => math::recip(),
                "Round" => math::round(),
                "RoundHalfToEven" => math::round_half_to_even(),
                "Rsqrt" => math::rsqrt(),
                "Sign" => math::sign(),
                "Sin" => math::sin(),
                "Sinh" => math::sinh(),
                "Sqrt" => math::sqrt(),
                "Square" => math::square(),
                "Tan" => math::tan(),
                "Tanh" => math::tanh(),
                "Sigmoid" => nn::sigmoid(),
                "HardSwish" => nn::hard_swish(),
                "Silu" => nn::silu::silu(),
                "GeluExact" => nn::gelu_exact::gelu_exact(),
                "Not" => logic::not(),
                "LeakyRelu" => nn::leaky_relu(param.ok_or("LeakyRelu without alpha")? as f32),
                "GeluApproximate" => nn::gelu_approximate::gelu_approximate(param.ok_or("GeluApproximate without mode")? != 0.0),
                "PowConst" => math::pow_const(param.ok_or("PowConst without exponent")? as f32),
                other => return Err(format!("element-wise op {other} is not supported")),
            }),
            TOp::Softmax { axes, log } => Box::new(Softmax {
                axes: axes.iter().copied().collect(),
                quant_output_dt: None,
                kind: if *log { SoftmaxKind::LogSoftmax } else { SoftmaxKind::Softmax },
            }),
            TOp::LayerNorm { axis, eps } => Box::new(LayerNorm { axis: *axis, eps: Arc::new(tensor0(*eps as f32)) }),
            TOp::AxisAdd(i) => Box::new(AxisOp::Add(*i)),
            TOp::AxisRm(i) => Box::new(AxisOp::Rm(*i)),
            TOp::AxisMove(f, t) => Box::new(AxisOp::Move(*f, *t)),
            TOp::AxisReshape(at, from, to) => Box::new(AxisOp::Reshape(
                *at,
                from.iter().map(|d| TDim::Val(*d)).collect(),
                to.iter().map(|d| TDim::Val(*d)).collect(),
            )),
            TOp::Slice { axis, start, end } => Box::new(Slice { axis: *axis, start: TDim::Val(*start), end: TDim::Val(*end) }),
            TOp::Broadcast(s) => Box::new(MultiBroadcastTo { shape: ShapeFact::from_dims(s.iter().map(|d| *d as i64)) }),
            TOp::Concat(a) => Box::new(TypedConcat { axis: *a }),
            TOp::Gather(a) => Box::new(Gather { axis: *a, output_type: None }),
            TOp::GatherElements(a) => Box::new(GatherElements { axis: *a }),
            TOp::GatherNd(b) => Box::new(GatherNd { batch_dims: *b }),
            TOp::Iff => Box::new(Iff),
            TOp::Trilu(u) => Box::new(Trilu { upper: *u }),
            TOp::Downsample { axis, stride, modulo } => Box::new(Downsample { axis: *axis, stride: *stride, modulo: *modulo }),
            TOp::Tile(m) => Box::new(Tile { multipliers: m.iter().map(|d| TDim::Val(*d)).collect() }),
            TOp::Topk { axis, largest, fallback_k } => Box::new(Topk { axis: *axis, largest: *largest, fallback_k: TDim::Val(*fallback_k) }),
            TOp::ScatterNd(r) => Box::new(ScatterNd { reduction: scatter_red_from(*r) }),
            TOp::ScatterElements(a, r) => Box::new(ScatterElements { axis: *a, reduction: scatter_red_from(*r) }),
            TOp::OneHot { axis, dim, dt, off, on } => Box::new(OneHot {
                axis: *axis,
                dim: *dim,
                off: Arc::new(tensor0(*off).cast_to_dt(dt.dt()).map_err(terr)?.into_owned()),
                on: Arc::new(tensor0(*on).cast_to_dt(dt.dt()).map_err(terr)?.into_owned()),
            }),
            TOp::Pad { pads, value, reflect } => Box::new(Pad {
                pads: pads.clone(),
                mode: match value {
                    Some(v) => PadMode::Constant(Arc::new(tensor0(*v))),
                    None if *reflect => PadMode::Reflect,
                    None => PadMode::Edge,
                },
            }),
            TOp::MaxPool(p) => Box::new(MaxPool { pool_spec: p.to(), with_index_outputs: None }),
            TOp::SumPool { pool, include_pad } => Box::new(SumPool { pool_spec: pool.to(), count_include_pad: *include_pad, normalize: false }),
            TOp::Reduce { axes, r } => Box::new(Reduce {
                axes: axes.iter().copied().collect(),
                reducer: match r {
                    RedSer::ArgMax(l) => Reducer::ArgMax(*l),
                    RedSer::ArgMin(l) => Reducer::ArgMin(*l),
                    RedSer::Max => Reducer::Max,
                    RedSer::Min => Reducer::Min,
                    RedSer::Sum => Reducer::Sum,
                },
            }),
            TOp::Cast(dt) => Box::new(Cast { to: dt.dt() }),
            TOp::NearestUpsample(sc) => Box::new(tract_onnx::tract_core::ops::nn::NearestUpsample { scales: sc.iter().copied().collect() }),
        })
    }
}

// ---------------------------------------------------------------------------
// Einsum and convolution geometry
// ---------------------------------------------------------------------------

/// Integer einsum, fully resolved: output shape, the strides of each input
/// along each output axis, and the summed axes (merged when contiguous).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EinGeom {
    pub out_shape: Vec<usize>,
    /// Per output axis (in output order): its size and per-input strides.
    pub outer: Vec<(usize, Vec<usize>)>,
    /// Per summed axis: its size and per-input strides.
    pub inner: Vec<(usize, Vec<usize>)>,
}

fn ein_geom(axes: &tract_onnx::tract_core::axes::AxesMapping, shapes: &[Vec<usize>]) -> R<EinGeom> {
    let all: Vec<_> = axes.iter_all_axes().collect();
    let n_in = shapes.len();
    let strides_of = |shape: &[usize]| -> Vec<usize> {
        let mut st = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            st[i] = st[i + 1] * shape[i + 1];
        }
        st
    };
    let in_strides: Vec<Vec<usize>> = shapes.iter().map(|s| strides_of(s)).collect();
    let mut size = vec![1usize; all.len()];
    let mut st = vec![vec![0usize; n_in]; all.len()];
    for (a, ax) in all.iter().enumerate() {
        for k in 0..n_in {
            match ax.inputs[k].len() {
                0 => {}
                1 => {
                    let p = ax.inputs[k][0];
                    size[a] = size[a].max(shapes[k][p]);
                    if shapes[k][p] > 1 {
                        st[a][k] = in_strides[k][p];
                    }
                }
                _ => return Err("einsum: repeated axis in one input is not supported".into()),
            }
        }
    }
    let out_rank = all.iter().filter(|ax| !ax.outputs[0].is_empty()).count();
    let mut outer: Vec<Option<(usize, Vec<usize>)>> = vec![None; out_rank];
    let mut inner = Vec::new();
    for (a, ax) in all.iter().enumerate() {
        match ax.outputs[0].len() {
            0 => {
                if size[a] > 1 {
                    inner.push((size[a], st[a].clone()));
                }
            }
            1 => outer[ax.outputs[0][0]] = Some((size[a], st[a].clone())),
            _ => return Err("einsum: repeated output axis is not supported".into()),
        }
    }
    let outer: Vec<(usize, Vec<usize>)> = outer.into_iter().map(|o| o.ok_or_else(|| "einsum: missing output axis".to_string())).collect::<R<_>>()?;
    // Merge summed axes that are contiguous in every input.
    inner.sort_by(|x, y| y.1[0].cmp(&x.1[0]));
    let mut merged: Vec<(usize, Vec<usize>)> = Vec::new();
    for (sz, sts) in inner {
        if let Some((psz, psts)) = merged.last_mut() {
            if (0..n_in).all(|k| psts[k] == sts[k] * sz) {
                *psz *= sz;
                *psts = sts;
                continue;
            }
        }
        merged.push((sz, sts));
    }
    Ok(EinGeom { out_shape: outer.iter().map(|o| o.0).collect(), outer, inner: merged })
}

fn ein_exec(g: &EinGeom, ins: &[&Tensor]) -> R<Tensor> {
    let n_in = ins.len();
    let data: Vec<Vec<i64>> = ins.iter().map(|t| i64_vec(t)).collect::<R<_>>()?;
    let out_len: usize = g.out_shape.iter().product();
    let mut out = vec![0i64; out_len];
    let mut octr = vec![0usize; g.outer.len()];
    let mut base = vec![0usize; n_in];
    if n_in == 2 && g.inner.len() <= 1 {
        let (sa, sb, n) = match g.inner.first() {
            Some((sz, sts)) => (sts[0], sts[1], *sz),
            None => (0, 0, 1),
        };
        let nab = (narrow(&data[0]), narrow(&data[1]));
        for slot in out.iter_mut() {
            let (ba, bb) = (base[0], base[1]);
            *slot = match (&nab, sa == 1 && sb == 1) {
                ((Some(a), Some(b)), true) => dot(&a[ba..ba + n], &b[bb..bb + n]),
                ((Some(a), Some(b)), false) => dot_strided(a, ba, sa, b, bb, sb, n),
                (_, true) => dot(&data[0][ba..ba + n], &data[1][bb..bb + n]),
                _ => dot_strided(&data[0], ba, sa, &data[1], bb, sb, n),
            };
            advance(&g.outer, &mut octr, &mut base);
        }
    } else {
        let inner_len: usize = g.inner.iter().map(|x| x.0).product();
        let mut ictr = vec![0usize; g.inner.len()];
        let mut off = vec![0usize; n_in];
        for slot in out.iter_mut() {
            off.copy_from_slice(&base);
            ictr.iter_mut().for_each(|c| *c = 0);
            let mut acc: i64 = 0;
            for _ in 0..inner_len {
                let mut p: i64 = 1;
                for k in 0..n_in {
                    p *= data[k][off[k]];
                }
                acc += p;
                advance(&g.inner, &mut ictr, &mut off);
            }
            *slot = acc;
            advance(&g.outer, &mut octr, &mut base);
        }
    }
    i64_tensor(&g.out_shape, out)
}

/// Odometer step over axes (last fastest), updating per-input offsets.
#[inline]
fn advance(axes: &[(usize, Vec<usize>)], ctr: &mut [usize], off: &mut [usize]) {
    for j in (0..axes.len()).rev() {
        let (sz, st) = &axes[j];
        ctr[j] += 1;
        for k in 0..off.len() {
            off[k] += st[k];
        }
        if ctr[j] < *sz {
            return;
        }
        for k in 0..off.len() {
            off[k] -= st[k] * sz;
        }
        ctr[j] = 0;
    }
}

/// Integer convolution, fully resolved (layouts normalized to [N, C, ...]
/// and [O, I/group, ...] by the permutations below).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvGeom {
    pub batched: bool,
    pub channels_last: bool,
    /// Permutation of the kernel to [O, I/group, spatial...], if needed.
    pub kperm: Option<Vec<usize>>,
    pub group: usize,
    pub strides: Vec<usize>,
    pub dilations: Vec<usize>,
    pub pad_before: Vec<usize>,
    pub out_spatial: Vec<usize>,
    pub has_bias: bool,
}

fn conv_exec(g: &ConvGeom, x: &Tensor, k: &Tensor, bias: Option<&Tensor>) -> R<Tensor> {
    let mut x = x.clone();
    if !g.batched {
        x.insert_axis(0).map_err(terr)?;
    }
    if g.channels_last {
        let r = x.rank();
        let mut perm: Vec<usize> = vec![0, r - 1];
        perm.extend(1..r - 1);
        x = x.permute_axes(&perm).map_err(terr)?;
    }
    let k = match &g.kperm {
        Some(p) => k.clone().permute_axes(p).map_err(terr)?,
        None => k.clone(),
    };
    let xs = x.shape().to_vec();
    let ks = k.shape().to_vec();
    let (n, ci, sp) = (xs[0], xs[1], xs[2..].to_vec());
    let (co, ci_g, ksp) = (ks[0], ks[1], ks[2..].to_vec());
    if ci_g * g.group != ci || co % g.group != 0 {
        return Err("conv: channel counts do not match the groups".into());
    }
    let nsp = sp.len();
    let osp = &g.out_spatial;
    let xv = i64_vec(&x)?;
    let kv = i64_vec(&k)?;
    let sp_size: usize = sp.iter().product();
    let ksize: usize = ksp.iter().product();
    let osize: usize = osp.iter().product();
    let kcoords: Vec<Vec<usize>> = (0..ksize)
        .map(|mut i| {
            let mut c = vec![0; nsp];
            for a in (0..nsp).rev() {
                c[a] = i % ksp[a];
                i /= ksp[a];
            }
            c
        })
        .collect();
    let mut out = vec![0i64; n * co * osize];
    let co_g = co / g.group;
    let row = ci_g * ksize;
    let (k32, x32) = (narrow(&kv), narrow(&xv));
    let mut patch64 = vec![0i64; ci * ksize];
    let mut patch32 = vec![0i32; ci * ksize];
    let mut ocoord = vec![0usize; nsp];
    let mut taps: Vec<Option<usize>> = vec![None; ksize];
    for b in 0..n {
        for op in 0..osize {
            let mut rem = op;
            for a in (0..nsp).rev() {
                ocoord[a] = rem % osp[a];
                rem /= osp[a];
            }
            for (kp, kc) in kcoords.iter().enumerate() {
                let mut idx = 0usize;
                let mut inside = true;
                for a in 0..nsp {
                    let p = (ocoord[a] * g.strides[a] + kc[a] * g.dilations[a]) as isize - g.pad_before[a] as isize;
                    if p < 0 || p >= sp[a] as isize {
                        inside = false;
                        break;
                    }
                    idx = idx * sp[a] + p as usize;
                }
                taps[kp] = inside.then_some(idx);
            }
            match (&x32, &k32) {
                (Some(x32), Some(k32)) => {
                    for cin in 0..ci {
                        let base = (b * ci + cin) * sp_size;
                        for (kp, t) in taps.iter().enumerate() {
                            patch32[cin * ksize + kp] = t.map_or(0, |i| x32[base + i]);
                        }
                    }
                    for o in 0..co {
                        let grp = o / co_g;
                        out[(b * co + o) * osize + op] = dot(&patch32[grp * row..(grp + 1) * row], &k32[o * row..(o + 1) * row]);
                    }
                }
                _ => {
                    for cin in 0..ci {
                        let base = (b * ci + cin) * sp_size;
                        for (kp, t) in taps.iter().enumerate() {
                            patch64[cin * ksize + kp] = t.map_or(0, |i| xv[base + i]);
                        }
                    }
                    for o in 0..co {
                        let grp = o / co_g;
                        out[(b * co + o) * osize + op] = dot(&patch64[grp * row..(grp + 1) * row], &kv[o * row..(o + 1) * row]);
                    }
                }
            }
        }
    }
    if let Some(bias) = bias {
        let bv = i64_vec(bias)?;
        if !bv.is_empty() {
            for b in 0..n {
                for o in 0..co {
                    let bo = if bv.len() == 1 { bv[0] } else { bv[o] };
                    for v in &mut out[(b * co + o) * osize..(b * co + o + 1) * osize] {
                        *v += bo;
                    }
                }
            }
        }
    }
    let mut oshape = vec![n, co];
    oshape.extend(osp);
    let mut t = i64_tensor(&oshape, out)?;
    if g.channels_last {
        let r = t.rank();
        let mut perm: Vec<usize> = vec![0];
        perm.extend(2..r);
        perm.push(1);
        t = t.permute_axes(&perm).map_err(terr)?;
    }
    if !g.batched {
        t.remove_axis(0).map_err(terr)?;
    }
    Ok(t)
}

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

/// What the compiler knows about a value.
#[derive(Clone)]
enum K {
    /// Fixed point at a scale, in a slot.
    Fx(i32, usize),
    /// Raw integers or booleans, in a slot.
    Int(DatumType, usize),
    /// A float constant not yet quantized (the scale depends on its use).
    Const(Arc<Tensor>, usize /* uses */, usize /* node */),
}

struct Compiler {
    q: Quant,
    c: Circuit,
    next: usize,
    shapes: Vec<Vec<usize>>,
    /// Quantized constants already materialized: (node, scale) -> slot.
    cache: HashMap<(usize, i32), usize>,
}

impl Compiler {
    fn push_const(&mut self, dims: Vec<usize>, data: CData) -> usize {
        self.c.consts.push(CConst { dims: dims.clone(), data });
        let i = self.c.consts.len() - 1;
        self.emit1(SOp::Const(i), vec![], dims)
    }

    fn emit(&mut self, op: SOp, ins: Vec<usize>, out_shapes: Vec<Vec<usize>>) -> Vec<usize> {
        let n = out_shapes.len();
        self.c.steps.push(Step { op, ins, n_out: n });
        let ids: Vec<usize> = (self.next..self.next + n).collect();
        self.next += n;
        self.shapes.extend(out_shapes);
        ids
    }

    fn emit1(&mut self, op: SOp, ins: Vec<usize>, shape: Vec<usize>) -> usize {
        self.emit(op, ins, vec![shape])[0]
    }

    fn quantized(&mut self, t: &Arc<Tensor>, node: usize, scale: i32) -> R<usize> {
        if let Some(id) = self.cache.get(&(node, scale)) {
            return Ok(*id);
        }
        let values = i64_vec(&quantize_tensor(t, scale)?)?;
        let id = self.push_const(t.shape().to_vec(), CData::Fixed { scale, values });
        self.cache.insert((node, scale), id);
        Ok(id)
    }

    /// ezkl's constant rule and integer conversion: every input as fixed point.
    fn resolve(&mut self, ins: &[K]) -> R<Vec<(i32, usize)>> {
        let max_other = ins.iter().filter_map(|v| if let K::Fx(s, _) = v { Some(*s) } else { None }).max();
        let mut out = Vec::new();
        for v in ins {
            out.push(match v {
                K::Fx(s, id) => (*s, *id),
                K::Int(_, id) => {
                    let shape = self.shapes[*id].clone();
                    (0, self.emit1(SOp::Map(MapF::ToI64), vec![*id], shape))
                }
                K::Const(t, uses, node) => {
                    let s = if *uses == 1 { self.q.param_scale.max(max_other.unwrap_or(i32::MIN)) } else { self.q.param_scale };
                    (s, self.quantized(t, *node, s)?)
                }
            });
        }
        Ok(out)
    }

    fn homogenize(&mut self, ins: &[K]) -> R<(i32, Vec<usize>)> {
        let r = self.resolve(ins)?;
        let s = r.iter().map(|(s, _)| *s).max().unwrap_or(0);
        let mut ids = Vec::new();
        for (si, id) in r {
            ids.push(if si < s {
                let shape = self.shapes[id].clone();
                self.emit1(SOp::Upscale { k: s - si }, vec![id], shape)
            } else {
                id
            });
        }
        Ok((s, ids))
    }

    fn float_const(&mut self, t: &Arc<Tensor>) -> R<usize> {
        let values = f64_vec(t)?;
        Ok(self.push_const(t.shape().to_vec(), CData::Float { values }))
    }

    fn raw_const(&mut self, t: &Tensor) -> R<usize> {
        let t = if t.datum_type() == DatumType::TDim { t.cast_to::<i64>().map_err(terr)?.into_owned() } else { t.clone() };
        let dt = Dt::from(t.datum_type())?;
        let values = i64_vec(&t)?;
        Ok(self.push_const(t.shape().to_vec(), CData::Int { dt, values }))
    }

    fn rebase(&mut self, v: K) -> K {
        let target = self.q.rebase_target();
        match v {
            K::Fx(s, id) if s > target => {
                let shape = self.shapes[id].clone();
                K::Fx(target, self.emit1(SOp::Rebase { k: s - target }, vec![id], shape))
            }
            v => v,
        }
    }

    fn out_shape(node: &TypedNode, i: usize) -> R<Vec<usize>> {
        Ok(node.outputs[i].fact.shape.as_concrete().ok_or("symbolic shape")?.to_vec())
    }

    fn float_op(&mut self, node: &TypedNode, ins: &[K]) -> R<K> {
        let op = TOp::from_node(node)?;
        let (s, ids) = self.homogenize(ins)?;
        let shape = Self::out_shape(node, 0)?;
        let id = self.emit1(SOp::TractFloat { op, scale: s }, ids, shape);
        // Run on dequantized floats, the op returns floats (quantized back at
        // scale s) unless it is a comparison.
        let dt = node.outputs[0].fact.datum_type;
        Ok(if dt == DatumType::Bool { K::Int(dt, id) } else { K::Fx(s, id) })
    }

    fn node(&mut self, node: &TypedNode, ins: Vec<K>) -> R<Vec<K>> {
        let name = node.op().name().to_string();
        let shape0 = || Self::out_shape(node, 0);

        if name == "Identity" {
            return Ok(vec![ins[0].clone()]);
        }
        if name == "Topk" {
            let (s, data) = self.resolve(&ins[..1])?.remove(0);
            let mut ids = vec![data];
            for v in &ins[1..] {
                ids.push(match v {
                    K::Int(_, id) => *id,
                    other => self.resolve(std::slice::from_ref(other))?.remove(0).1,
                });
            }
            let op = TOp::from_node(node)?;
            let outs = self.emit(SOp::Tract(op), ids, vec![Self::out_shape(node, 0)?, Self::out_shape(node, 1)?]);
            return Ok(vec![K::Fx(s, outs[0]), K::Int(DatumType::I64, outs[1])]);
        }
        if let Some(e) = node.op_as::<EinSum>() {
            if e.quantized {
                return Err("quantized (QDQ) einsum is not supported".into());
            }
            let r = self.resolve(&ins)?;
            let s = r.iter().map(|(s, _)| s).sum();
            let shapes: Vec<Vec<usize>> = r.iter().map(|(_, id)| self.shapes[*id].clone()).collect();
            let g = ein_geom(&e.axes, &shapes)?;
            let out = g.out_shape.clone();
            let id = self.emit1(SOp::Einsum(g), r.iter().map(|x| x.1).collect(), out);
            return Ok(vec![K::Fx(s, id)]);
        }
        if let Some(c) = node.op_as::<Conv>() {
            return Ok(vec![self.conv(node, c, &ins)?]);
        }
        if let Some(b) = node.op_as::<TypedBinOp>() {
            let op = TOp::Bin(b.0.name().to_string());
            return Ok(vec![match name.as_str() {
                "Mul" => {
                    let r = self.resolve(&ins)?;
                    let id = self.emit1(SOp::Tract(op), vec![r[0].1, r[1].1], shape0()?);
                    K::Fx(r[0].0 + r[1].0, id)
                }
                "Add" | "Sub" | "Max" | "Min" => {
                    let (s, ids) = self.homogenize(&ins)?;
                    K::Fx(s, self.emit1(SOp::Tract(op), ids, shape0()?))
                }
                "Div" => match &ins[1] {
                    K::Const(c, _, _) => {
                        let c = c.clone();
                        let (s, a) = match &ins[0] {
                            K::Fx(s, id) => (*s, *id),
                            other => self.resolve(std::slice::from_ref(other))?.remove(0),
                        };
                        let cid = self.float_const(&c)?;
                        K::Fx(s, self.emit1(SOp::DivConst, vec![a, cid], shape0()?))
                    }
                    _ => self.float_op(node, &ins)?,
                },
                _ if node.outputs[0].fact.datum_type == DatumType::Bool => {
                    let ids = if ins.iter().all(|v| matches!(v, K::Int(DatumType::Bool, _))) {
                        ins.iter().map(|v| if let K::Int(_, id) = v { *id } else { unreachable!() }).collect()
                    } else {
                        self.homogenize(&ins)?.1
                    };
                    K::Int(DatumType::Bool, self.emit1(SOp::Tract(op), ids, shape0()?))
                }
                _ => self.float_op(node, &ins)?,
            }]);
        }
        if let Some(c) = node.op_as::<Cast>() {
            let shape = shape0()?;
            let c = Cast { to: cast_target(c.to) };
            return Ok(vec![match (&ins[0], c.to.is_float()) {
                (K::Fx(..), true) | (K::Const(..), true) => ins[0].clone(),
                (K::Int(_, id), true) => K::Fx(0, self.emit1(SOp::Map(MapF::ToI64), vec![*id], shape)),
                (K::Fx(s, id), false) if c.to != DatumType::Bool => K::Fx(*s, self.emit1(SOp::Map(MapF::TruncScale(*s)), vec![*id], shape)),
                (K::Fx(s, id), false) => K::Int(c.to, self.emit1(SOp::Map(MapF::ToRaw(*s, Dt::from(c.to)?)), vec![*id], shape)),
                (K::Const(t, _, _), false) => {
                    let t = t.cast_to_dt(c.to).map_err(terr)?.into_owned();
                    K::Int(c.to, self.raw_const(&t)?)
                }
                (K::Int(_, id), false) => K::Int(c.to, self.emit1(SOp::Tract(TOp::Cast(Dt::from(c.to)?)), vec![*id], shape)),
            }]);
        }
        if let Some(r) = node.op_as::<Reduce>() {
            let (s, id) = self.resolve(&ins)?.remove(0);
            let in_shape = self.shapes[id].clone();
            let count: usize = r.axes.iter().map(|a| in_shape[*a]).product();
            let shape = shape0()?;
            let axes = r.axes.to_vec();
            let sum = |me: &mut Self, src: usize| me.emit1(SOp::Tract(TOp::Reduce { axes: axes.clone(), r: RedSer::Sum }), vec![src], shape.clone());
            return Ok(vec![match r.reducer {
                Reducer::Sum | Reducer::Max | Reducer::Min => K::Fx(s, self.emit1(SOp::Tract(TOp::from_node(node)?), vec![id], shape)),
                Reducer::ArgMax(_) | Reducer::ArgMin(_) => {
                    K::Int(DatumType::I64, self.emit1(SOp::Tract(TOp::from_node(node)?), vec![id], shape))
                }
                Reducer::Mean => {
                    let t = sum(self, id);
                    K::Fx(s, self.emit1(SOp::DivRound { n: count as i64 }, vec![t], shape))
                }
                Reducer::MeanOfSquares => {
                    let sq = self.emit1(SOp::Map(MapF::Square), vec![id], in_shape);
                    let t = sum(self, sq);
                    K::Fx(2 * s, self.emit1(SOp::DivRound { n: count as i64 }, vec![t], shape))
                }
                other => return Err(format!("reduce {other:?} is not supported in fixed-point mode")),
            }]);
        }
        if let Some(p) = node.op_as::<SumPool>() {
            let (s, id) = self.resolve(&ins)?.remove(0);
            let pool = PoolSer::from(&p.pool_spec);
            let shape = shape0()?;
            let sums = self.emit1(SOp::Tract(TOp::SumPool { pool: pool.clone(), include_pad: p.count_include_pad }), vec![id], shape.clone());
            if !p.normalize {
                return Ok(vec![K::Fx(s, sums)]);
            }
            // The count under each window is static: computed now.
            let in_shape = self.shapes[id].clone();
            let ones = i64_tensor(&in_shape, vec![1; in_shape.iter().product()])?;
            let raw = SumPool { pool_spec: pool.to(), count_include_pad: p.count_include_pad, normalize: false };
            let counts = eval_op(&raw, vec![ones])?.remove(0);
            let cid = self.raw_const(&counts)?;
            return Ok(vec![K::Fx(s, self.emit1(SOp::DivRoundBy, vec![sums, cid], shape))]);
        }
        if let Some(p) = node.op_as::<Pad>() {
            let (s, id) = self.resolve(&ins[..1])?.remove(0);
            let (value, reflect) = match &p.mode {
                PadMode::Constant(v) => (Some(i64_vec(&quantize_tensor(v, s)?)?[0]), false),
                PadMode::Reflect => (None, true),
                PadMode::Edge => (None, false),
            };
            return Ok(vec![K::Fx(s, self.emit1(SOp::Tract(TOp::Pad { pads: p.pads.clone(), value, reflect }), vec![id], shape0()?))]);
        }
        if let Some(e) = node.op_as::<ElementWiseOp>() {
            let shape = shape0()?;
            return Ok(vec![match e.0.name().as_str() {
                "Neg" | "Abs" => {
                    let (s, id) = self.resolve(&ins)?.remove(0);
                    let f = if e.0.name() == "Neg" { MapF::Neg } else { MapF::Abs };
                    K::Fx(s, self.emit1(SOp::Map(f), vec![id], shape))
                }
                "Square" => {
                    let (s, id) = self.resolve(&ins)?.remove(0);
                    K::Fx(2 * s, self.emit1(SOp::Map(MapF::Square), vec![id], shape))
                }
                "Sign" => {
                    let (_, id) = self.resolve(&ins)?.remove(0);
                    K::Fx(0, self.emit1(SOp::Map(MapF::Sign), vec![id], shape))
                }
                "Not" => match &ins[0] {
                    K::Int(dt, id) => K::Int(*dt, self.emit1(SOp::Tract(TOp::from_node(node)?), vec![*id], shape)),
                    _ => return Err("Not on a non-boolean value".into()),
                },
                _ => self.float_op(node, &ins)?,
            }]);
        }
        match name.as_str() {
            "Softmax" | "LayerNorm" => Ok(vec![self.float_op(node, &ins)?]),
            "AddAxis" | "RmAxis" | "Reshape" | "MoveAxis" | "Slice" | "MultiBroadcastTo" | "Trilu" | "Gather" | "GatherElements"
            | "GatherNd" | "MaxPool" | "Onehot" | "Downsample" | "Tile" | "NearestUpsample" => {
                let op = TOp::from_node(node)?;
                let mut scale = None;
                let mut ids = Vec::new();
                for (i, v) in ins.iter().enumerate() {
                    let is_index = i > 0 && matches!(name.as_str(), "Gather" | "GatherElements" | "GatherNd" | "Onehot");
                    ids.push(match v {
                        K::Int(_, id) => *id,
                        K::Fx(s, id) if is_index => {
                            let shape = self.shapes[*id].clone();
                            self.emit1(SOp::Map(MapF::Unscale(*s)), vec![*id], shape)
                        }
                        _ if scale.is_none() => {
                            let (s, id) = self.resolve(std::slice::from_ref(v))?.remove(0);
                            scale = Some(s);
                            id
                        }
                        _ => self.resolve(std::slice::from_ref(v))?.remove(0).1,
                    });
                }
                let id = self.emit1(SOp::Tract(op), ids, shape0()?);
                Ok(vec![match scale {
                    Some(s) => K::Fx(s, id),
                    None => K::Int(node.outputs[0].fact.datum_type, id),
                }])
            }
            "Concat" => {
                let (s, ids) = self.homogenize(&ins)?;
                Ok(vec![K::Fx(s, self.emit1(SOp::Tract(TOp::from_node(node)?), ids, shape0()?))])
            }
            "ScatterNd" | "ScatterElements" => {
                let idx = match &ins[1] {
                    K::Int(_, id) => *id,
                    K::Fx(s, id) => {
                        let shape = self.shapes[*id].clone();
                        self.emit1(SOp::Map(MapF::Unscale(*s)), vec![*id], shape)
                    }
                    K::Const(t, _, _) => {
                        let t = t.cast_to::<i64>().map_err(terr)?.into_owned();
                        self.raw_const(&t)?
                    }
                };
                let (s, ids) = self.homogenize(&[ins[0].clone(), ins[2].clone()])?;
                Ok(vec![K::Fx(s, self.emit1(SOp::Tract(TOp::from_node(node)?), vec![ids[0], idx, ids[1]], shape0()?))])
            }
            "Iff" => {
                let cond = match &ins[0] {
                    K::Int(_, id) => *id,
                    _ => return Err("Iff condition is not boolean".into()),
                };
                let (s, mut ids) = self.homogenize(&ins[1..])?;
                ids.insert(0, cond);
                Ok(vec![K::Fx(s, self.emit1(SOp::Tract(TOp::Iff), ids, shape0()?))])
            }
            other => Err(format!("op {other} is not supported in fixed-point mode (use float mode)")),
        }
    }

    fn conv(&mut self, node: &TypedNode, c: &Conv, ins: &[K]) -> R<K> {
        if c.quantized {
            return Err("quantized (QDQ) conv is not supported".into());
        }
        let r = self.resolve(&ins[..2])?;
        let (sx, x) = r[0];
        let (sk, k) = r[1];
        let out_scale = sx + sk;
        let fmt = c.pool_spec.data_format;
        let batched = matches!(fmt, DataFormat::NCHW | DataFormat::NHWC);
        let channels_last = matches!(fmt, DataFormat::NHWC | DataFormat::HWC);
        let kr = self.shapes[k].len();
        let kperm = match c.kernel_fmt {
            KernelFormat::OIHW => None,
            KernelFormat::HWIO => {
                let mut p = vec![kr - 1, kr - 2];
                p.extend(0..kr - 2);
                Some(p)
            }
            KernelFormat::OHWI => {
                let mut p = vec![0, kr - 1];
                p.extend(1..kr - 1);
                Some(p)
            }
        };
        // Spatial input shape in [N, C, ...] order.
        let xs = &self.shapes[x];
        let sp: Vec<usize> = {
            let mut s = xs.clone();
            if !batched {
                s.insert(0, 1);
            }
            if channels_last {
                let c = s.remove(s.len() - 1);
                s.insert(1, c);
            }
            s[2..].to_vec()
        };
        let pads = c.pool_spec.computed_padding(&sp);
        let has_bias = ins.len() > 2;
        let mut ids = vec![x, k];
        if has_bias {
            ids.push(match &ins[2] {
                // A constant bias is quantized directly at the output scale (as ezkl does).
                K::Const(t, _, n) => {
                    let (t, n) = (t.clone(), *n);
                    self.quantized(&t, n, out_scale)?
                }
                other => {
                    let (sb, id) = self.resolve(std::slice::from_ref(other))?.remove(0);
                    if sb > out_scale {
                        return Err("conv bias scale exceeds the output scale".into());
                    }
                    if sb < out_scale {
                        let shape = self.shapes[id].clone();
                        self.emit1(SOp::Upscale { k: out_scale - sb }, vec![id], shape)
                    } else {
                        id
                    }
                }
            });
        }
        let g = ConvGeom {
            batched,
            channels_last,
            kperm,
            group: c.group,
            strides: c.pool_spec.strides().to_vec(),
            dilations: c.pool_spec.dilations().to_vec(),
            pad_before: pads.iter().map(|p| p.pad_before).collect(),
            out_spatial: pads.iter().map(|p| p.convoluted).collect(),
            has_bias,
        };
        Ok(K::Fx(out_scale, self.emit1(SOp::Conv(g), ids, Self::out_shape(node, 0)?)))
    }
}

/// Compiles a decluttered model (concrete input shapes) into a circuit.
pub fn compile(model: &TypedModel, q: &Quant) -> R<Circuit> {
    q.validate()?;
    let mut cp = Compiler {
        q: *q,
        c: Circuit { version: CIRCUIT_VERSION, quant: *q, inputs: vec![], consts: vec![], steps: vec![], outputs: vec![] },
        next: 0,
        shapes: vec![],
        cache: HashMap::new(),
    };
    let in_outlets = model.input_outlets().map_err(terr)?.to_vec();
    let mut vals: HashMap<OutletId, K> = HashMap::new();
    // Inputs take the first slots.
    for o in &in_outlets {
        let fact = model.outlet_fact(*o).map_err(terr)?;
        let dims = fact.shape.as_concrete().ok_or("model input has a symbolic shape")?.to_vec();
        let boolean = fact.datum_type == DatumType::Bool;
        cp.c.inputs.push(CInput { dims: dims.clone(), boolean });
        cp.shapes.push(dims);
        let id = cp.next;
        cp.next += 1;
        vals.insert(*o, if boolean { K::Int(DatumType::Bool, id) } else { K::Fx(q.input_scale, id) });
    }
    for id in model.eval_order().map_err(terr)? {
        let node = model.node(id);
        if node.op_as::<TypedSource>().is_some() {
            continue;
        }
        if let Some(c) = node.op_as::<Const>() {
            let t = c.val().clone();
            let v = if t.datum_type().is_float() {
                K::Const(t, model.outlet_successors(OutletId::new(id, 0)).len(), id)
            } else {
                let dt = t.datum_type();
                K::Int(dt, cp.raw_const(&t)?)
            };
            vals.insert(OutletId::new(id, 0), v);
            continue;
        }
        let ins: Vec<K> = node.inputs.iter().map(|o| vals.get(o).cloned().ok_or_else(|| format!("missing value for {o:?}"))).collect::<R<_>>()?;
        let outs = cp.node(node, ins).map_err(|e| format!("node {} ({}): {e}", node.name, node.op().name()))?;
        for (slot, v) in outs.into_iter().enumerate() {
            let v = cp.rebase(v);
            vals.insert(OutletId::new(id, slot), v);
        }
    }
    for o in model.output_outlets().map_err(terr)? {
        let v = vals.get(o).cloned().ok_or("missing output")?;
        let out = match v {
            K::Fx(s, id) => (id, Some(s)),
            K::Int(_, id) => (id, None),
            K::Const(t, _, node) => (cp.quantized(&t, node, q.param_scale)?, Some(q.param_scale)),
        };
        cp.c.outputs.push(out);
    }
    Ok(cp.c)
}

// ---------------------------------------------------------------------------
// Executor
// ---------------------------------------------------------------------------

fn map_i64(t: &Tensor, f: impl Fn(i64) -> i64) -> R<Tensor> {
    let v = i64_vec(t)?.into_iter().map(f).collect();
    i64_tensor(t.shape(), v)
}

/// Runs a circuit. Inputs are given as floats (as in ezkl's input.json).
/// Returns the quantized inputs and the outputs as fixed-point tensors.
pub fn execute(c: &Circuit, inputs: &[Vec<f32>], mark: &mut dyn FnMut(&str)) -> R<(Vec<FxOut>, Vec<FxOut>)> {
    if c.version != CIRCUIT_VERSION {
        return Err(format!("unsupported circuit version {}", c.version));
    }
    if inputs.len() != c.inputs.len() {
        return Err(format!("circuit has {} inputs but {} were given", c.inputs.len(), inputs.len()));
    }
    let q = &c.quant;
    let mut vals: Vec<Tensor> = Vec::new();
    let mut in_fx = Vec::new();
    for (ci, data) in c.inputs.iter().zip(inputs) {
        let n: usize = ci.dims.iter().product();
        if n != data.len() {
            return Err(format!("input needs shape {:?} ({n} values), got {}", ci.dims, data.len()));
        }
        if ci.boolean {
            let qv: Vec<i64> = data.iter().map(|x| *x as i64).collect();
            in_fx.push(FxOut { dims: ci.dims.clone(), scale: 0, values: qv.clone() });
            vals.push(i64_tensor(&ci.dims, qv)?.cast_to_dt(DatumType::Bool).map_err(terr)?.into_owned());
        } else {
            let qv = data.iter().map(|x| quantize_f32(*x, q.input_scale)).collect::<R<Vec<_>>>()?;
            in_fx.push(FxOut { dims: ci.dims.clone(), scale: q.input_scale, values: qv.clone() });
            vals.push(i64_tensor(&ci.dims, qv)?);
        }
    }
    mark("circuit: inputs");
    for (i, st) in c.steps.iter().enumerate() {
        let ins: Vec<&Tensor> = st.ins.iter().map(|id| vals.get(*id).ok_or_else(|| format!("step {i}: missing slot {id}"))).collect::<R<_>>()?;
        let outs: Vec<Tensor> = (|| -> R<Vec<Tensor>> { Ok(match &st.op {
            SOp::Const(ci) => {
                let k = c.consts.get(*ci).ok_or("missing constant")?;
                vec![match &k.data {
                    CData::Fixed { values, .. } => i64_tensor(&k.dims, values.clone())?,
                    CData::Int { dt, values } => i64_tensor(&k.dims, values.clone())?.cast_to_dt(dt.dt()).map_err(terr)?.into_owned(),
                    CData::Float { values } => Tensor::from_shape(&k.dims, values).map_err(terr)?,
                }]
            }
            SOp::Upscale { k } => vec![upscale(ins[0], *k)?],
            SOp::Rebase { k } => vec![map_i64(ins[0], |x| div_pow2_round(x, *k))?],
            SOp::Einsum(g) => vec![ein_exec(g, &ins)?],
            SOp::Conv(g) => vec![conv_exec(g, ins[0], ins[1], if g.has_bias { Some(ins[2]) } else { None })?],
            SOp::Tract(op) => eval_op(op.to_tract()?.as_ref(), ins.iter().map(|t| (*t).clone()).collect())?,
            SOp::TractFloat { op, scale } => {
                let op = op.to_tract()?;
                let d = (1i64 << scale) as f64;
                let deq = |as_f64: bool| -> R<Vec<Tensor>> {
                    ins.iter()
                        .map(|t| {
                            if t.datum_type() != DatumType::I64 {
                                return Ok((*t).clone());
                            }
                            let v = i64_vec(t)?;
                            if as_f64 {
                                Tensor::from_shape(t.shape(), &v.iter().map(|q| *q as f64 / d).collect::<Vec<_>>()).map_err(terr)
                            } else {
                                Tensor::from_shape(t.shape(), &v.iter().map(|q| (*q as f64 / d) as f32).collect::<Vec<_>>()).map_err(terr)
                            }
                        })
                        .collect()
                };
                let out = match eval_op(op.as_ref(), deq(true)?) {
                    Ok(o) => o,
                    Err(_) => eval_op(op.as_ref(), deq(false)?)?,
                };
                out.into_iter().map(|t| if t.datum_type().is_float() { quantize_tensor(&t, *scale) } else { Ok(t) }).collect::<R<_>>()?
            }
            SOp::DivConst => {
                let a: Vec<f64> = i64_vec(ins[0])?.into_iter().map(|q| q as f64).collect();
                let af = Tensor::from_shape(ins[0].shape(), &a).map_err(terr)?;
                let out = eval_op(&tract_onnx::tract_core::ops::math::div(), vec![af, ins[1].clone()])?.remove(0);
                let q: Vec<i64> = f64_vec(&out)?.into_iter().map(|x| x.round() as i64).collect();
                vec![i64_tensor(out.shape(), q)?]
            }
            SOp::DivRound { n } => vec![map_i64(ins[0], |x| div_round(x, *n))?],
            SOp::DivRoundBy => {
                let q: Vec<i64> = i64_vec(ins[0])?.into_iter().zip(i64_vec(ins[1])?).map(|(a, n)| div_round(a, n)).collect();
                vec![i64_tensor(ins[0].shape(), q)?]
            }
            SOp::Map(f) => vec![match f {
                MapF::Neg => map_i64(ins[0], |x| -x)?,
                MapF::Abs => map_i64(ins[0], |x| x.abs())?,
                MapF::Square => map_i64(ins[0], |x| x * x)?,
                MapF::Sign => map_i64(ins[0], i64::signum)?,
                MapF::TruncScale(s) => {
                    let m = 1i64 << s;
                    map_i64(ins[0], |x| (x / m) * m)?
                }
                MapF::Unscale(s) => map_i64(ins[0], |x| div_pow2_round(x, *s))?,
                MapF::ToI64 => ins[0].cast_to::<i64>().map_err(terr)?.into_owned(),
                MapF::ToRaw(s, dt) => crate::quant::dequantize(ins[0], *s)?.cast_to_dt(dt.dt()).map_err(terr)?.into_owned(),
            }],
        }) })()
        .map_err(|e| format!("step {i} ({}; inputs {:?}): {e}", step_name(&st.op), ins.iter().map(|t| t.shape().to_vec()).collect::<Vec<_>>()))?;
        if outs.len() != st.n_out {
            return Err(format!("step {i}: expected {} outputs, got {}", st.n_out, outs.len()));
        }
        vals.extend(outs);
        if std::env::var("ZPOQ_TRACE_STEPS").is_ok() {
            mark(&format!("step {}", step_name(&st.op)));
        }
    }
    mark("circuit: steps");
    let mut outs = Vec::new();
    for (id, scale) in &c.outputs {
        let t = vals.get(*id).ok_or("missing output slot")?;
        let t = t.cast_to::<i64>().map_err(terr)?;
        outs.push(FxOut { dims: t.shape().to_vec(), scale: scale.unwrap_or(0), values: i64_vec(&t)? });
    }
    Ok((in_fx, outs))
}

fn step_name(op: &SOp) -> String {
    match op {
        SOp::Tract(t) | SOp::TractFloat { op: t, .. } => format!("{:?}", t).split(['(', ' ', '{']).next().unwrap_or("?").to_string(),
        other => format!("{:?}", other).split(['(', ' ', '{']).next().unwrap_or("?").to_string(),
    }
}

// ---------------------------------------------------------------------------
// Files and hashes
// ---------------------------------------------------------------------------

/// Serializes a circuit: "ZPOQCIRC" | postcard(circuit).
pub fn to_bytes(c: &Circuit) -> R<Vec<u8>> {
    let mut out = CIRCUIT_MAGIC.to_vec();
    out.extend(postcard::to_allocvec(c).map_err(|e| e.to_string())?);
    Ok(out)
}

pub fn from_bytes(b: &[u8]) -> R<Circuit> {
    if !is_circuit(b) {
        return Err("not a compiled circuit".into());
    }
    postcard::from_bytes(&b[CIRCUIT_MAGIC.len()..]).map_err(|e| format!("corrupt circuit: {e}"))
}

pub fn is_circuit(b: &[u8]) -> bool {
    b.starts_with(CIRCUIT_MAGIC)
}

/// SHA-256 of the circuit with every constant's values removed: the
/// operations, shapes, scales and constant shapes. Plays the role of ezkl's
/// verifying key.
pub fn arch_hash(c: &Circuit) -> R<crate::Hash> {
    let mut stripped = c.clone();
    for k in stripped.consts.iter_mut() {
        match &mut k.data {
            CData::Fixed { values, .. } | CData::Int { values, .. } => values.clear(),
            CData::Float { values } => values.clear(),
        }
    }
    let mut buf = b"zpoq/circuit-arch/v1".to_vec();
    buf.extend(postcard::to_allocvec(&stripped).map_err(|e| e.to_string())?);
    Ok(crate::sha256(&buf))
}

/// The circuit's constants as params (quantized weights, and the few raw or
/// float constants), in slot order, for committing and hashing.
pub fn params(c: &Circuit) -> Vec<crate::Param> {
    c.consts
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let dims = k.dims.iter().map(|d| *d as i64).collect();
            match &k.data {
                CData::Fixed { scale, values } => crate::Param {
                    name: format!("const{i}/fixed/scale{scale}"),
                    data_type: 7, // ONNX INT64
                    dims,
                    data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                },
                CData::Int { dt, values } => crate::Param {
                    name: format!("const{i}/int/{dt:?}"),
                    data_type: 7,
                    dims,
                    data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                },
                CData::Float { values } => crate::Param {
                    name: format!("const{i}/float"),
                    data_type: 11, // ONNX DOUBLE
                    dims,
                    data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                },
            }
        })
        .collect()
}
