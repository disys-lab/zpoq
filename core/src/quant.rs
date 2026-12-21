//! Fixed-point (integer) inference with ezkl's scale semantics.
//!
//! A real value x is stored as the integer q = round(x * 2^scale) (rounding
//! half away from zero, as ezkl's `quantize_float` does) and read back as
//! q / 2^scale. The model is loaded and simplified ("decluttered") with tract,
//! as ezkl does, and each node is then evaluated on integers:
//!
//! - constants: quantized at `param_scale`, or, when used by a single node, at
//!   the largest scale among that node's inputs (ezkl's
//!   `rescale_const_with_single_use`);
//! - multiplicative ops (matmul/einsum, conv, mul, square): output scale is
//!   the sum of the input scales;
//! - ops that need equal scales (add, sub, max, min, concat, comparisons,
//!   where, ...): lower-scale inputs are multiplied by 2^diff first (ezkl's
//!   `homogenize_input_scales`);
//! - shape ops (reshape, slice, gather, transpose, ...): integers pass through;
//! - nonlinear ops (sigmoid, tanh, exp, softmax, ...): dequantize, apply the
//!   function, quantize at the input scale (ezkl evaluates these with lookup
//!   tables of the same function);
//! - after every op, if the output scale exceeds
//!   rebase_scale * scale_rebase_multiplier (rebase_scale defaults to
//!   max(input_scale, param_scale)), the result is divided by the power of two
//!   that brings it back to that scale, rounding half away from zero (ezkl's
//!   `RebaseScale`).

use serde::{Deserialize, Serialize};
use tract_onnx::pb;
use tract_onnx::prelude::*;

/// ezkl's scale settings (`run_args.input_scale`, `param_scale`,
/// `scale_rebase_multiplier`, `rebase_scale`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Quant {
    pub input_scale: i32,
    pub param_scale: i32,
    pub scale_rebase_multiplier: u32,
    pub rebase_scale: Option<i32>,
}

impl Quant {
    pub fn validate(&self) -> Result<(), String> {
        if !(0..=30).contains(&self.input_scale) || !(0..=30).contains(&self.param_scale) {
            return Err("input_scale and param_scale must be between 0 and 30".into());
        }
        if self.scale_rebase_multiplier < 1 {
            return Err("scale_rebase_multiplier must be >= 1".into());
        }
        if let Some(r) = self.rebase_scale {
            if !(0..=30).contains(&r) {
                return Err("rebase_scale must be between 0 and 30".into());
            }
        }
        Ok(())
    }

    /// Scales above this are rebased down to it.
    pub(crate) fn rebase_target(&self) -> i32 {
        self.rebase_scale.unwrap_or(self.input_scale.max(self.param_scale)) * self.scale_rebase_multiplier as i32
    }
}

/// A fixed-point tensor: integers and their scale.
#[derive(Clone, Debug, PartialEq)]
pub struct FxOut {
    pub dims: Vec<usize>,
    pub scale: i32,
    pub values: Vec<i64>,
}

type R<T> = Result<T, String>;

pub(crate) fn terr(e: TractError) -> String {
    format!("{e:?}")
}

pub(crate) fn pow2(k: i32) -> i64 {
    1i64 << k
}

/// round(x * 2^scale), half away from zero (f64::round), as ezkl does.
pub fn quantize(x: f64, scale: i32) -> R<i64> {
    let y = (x * (pow2(scale) as f64)).round();
    if !y.is_finite() || y.abs() > 4.0e18 {
        return Err(format!("value {x} does not fit at scale {scale}"));
    }
    Ok(y as i64)
}

/// round(q / 2^k), half away from zero; exact on integers.
pub(crate) fn div_pow2_round(q: i64, k: i32) -> i64 {
    if k <= 0 {
        return q;
    }
    let half = 1i64 << (k - 1);
    if q >= 0 {
        (q + half) >> k
    } else {
        -((-q + half) >> k)
    }
}

pub(crate) fn i64_vec(t: &Tensor) -> R<Vec<i64>> {
    let t = t.cast_to::<i64>().map_err(terr)?;
    t.try_as_plain_ram()
        .and_then(|v| v.as_slice::<i64>().map(|s| s.to_vec()))
        .map_err(terr)
}

pub(crate) fn f64_vec(t: &Tensor) -> R<Vec<f64>> {
    let t = t.cast_to::<f64>().map_err(terr)?;
    t.try_as_plain_ram()
        .and_then(|v| v.as_slice::<f64>().map(|s| s.to_vec()))
        .map_err(terr)
}

/// Operands as i32 when every value fits (products then need one 32x32->64
/// multiply on the zkVM's 32-bit CPU), else None.
pub(crate) fn narrow(v: &[i64]) -> Option<Vec<i32>> {
    v.iter().map(|x| i32::try_from(*x).ok()).collect()
}

/// Dot product of two strided sequences of length n.
#[inline]
pub(crate) fn dot_strided<T: Copy + Into<i64>>(a: &[T], mut ia: usize, sa: usize, b: &[T], mut ib: usize, sb: usize, n: usize) -> i64 {
    let mut acc: i64 = 0;
    for _ in 0..n {
        acc += a[ia].into() * b[ib].into();
        ia += sa;
        ib += sb;
    }
    acc
}

/// Dot product of two contiguous slices.
#[inline]
pub(crate) fn dot<T: Copy + Into<i64>>(a: &[T], b: &[T]) -> i64 {
    a.iter().zip(b).map(|(x, y)| (*x).into() * (*y).into()).sum()
}

pub(crate) fn i64_tensor(shape: &[usize], data: Vec<i64>) -> R<Tensor> {
    Tensor::from_shape(shape, &data).map_err(terr)
}

/// round(x * 2^scale), half away from zero, for an f32, using only integer
/// operations on its bits. Scaling by a power of two is exact, so this equals
/// `quantize(x as f64, scale)` bit for bit, without software floating point
/// (the zkVM has no FPU).
pub fn quantize_f32(x: f32, scale: i32) -> R<i64> {
    let bits = x.to_bits();
    let neg = bits >> 31 == 1;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = (bits & 0x7f_ffff) as i64;
    if exp == 0xff {
        return Err(format!("value {x} cannot be quantized"));
    }
    // x = m * 2^(e), with m an integer.
    let (m, e) = if exp == 0 { (frac, -149) } else { (frac | 0x80_0000, exp - 150) };
    let sh = e + scale;
    let mag = if m == 0 {
        0
    } else if sh >= 0 {
        if sh > 62 - 24 {
            return Err(format!("value {x} does not fit at scale {scale}"));
        }
        m << sh
    } else if -sh > 25 {
        0 // |x * 2^scale| < 0.5
    } else {
        (m + (1i64 << (-sh - 1))) >> -sh // half away from zero on the magnitude
    };
    Ok(if neg { -mag } else { mag })
}

/// round(a / n), half away from zero, for integers.
pub(crate) fn div_round(a: i64, n: i64) -> i64 {
    let q = (2 * a.abs() + n) / (2 * n);
    if a < 0 { -q } else { q }
}

pub(crate) fn quantize_tensor(t: &Tensor, scale: i32) -> R<Tensor> {
    let v = if t.datum_type() == DatumType::F32 {
        let t = t.try_as_plain_ram().map_err(terr)?;
        t.as_slice::<f32>().map_err(terr)?.iter().map(|x| quantize_f32(*x, scale)).collect::<R<Vec<_>>>()?
    } else {
        f64_vec(t)?.into_iter().map(|x| quantize(x, scale)).collect::<R<Vec<_>>>()?
    };
    i64_tensor(t.shape(), v)
}

pub(crate) fn upscale(t: &Tensor, by: i32) -> R<Tensor> {
    if by == 0 {
        return Ok(t.clone());
    }
    let m = pow2(by);
    let v = i64_vec(t)?
        .into_iter()
        .map(|q| q.checked_mul(m).ok_or_else(|| "overflow while rescaling".to_string()))
        .collect::<R<Vec<_>>>()?;
    i64_tensor(t.shape(), v)
}

pub(crate) fn dequantize(t: &Tensor, scale: i32) -> R<Tensor> {
    let d = pow2(scale) as f64;
    let v: Vec<f32> = i64_vec(t)?.into_iter().map(|q| (q as f64 / d) as f32).collect();
    Tensor::from_shape(t.shape(), &v).map_err(terr)
}


/// Evaluates a stateless tract op outside a plan.
pub(crate) fn eval_op(op: &dyn TypedOp, inputs: Vec<Tensor>) -> R<Vec<Tensor>> {
    let ins: TVec<TValue> = inputs.into_iter().map(|t| t.into_tvalue()).collect();
    match op.eval_out_of_plan(ins).map_err(terr)? {
        Some(outs) => Ok(outs.into_iter().map(|t| t.into_tensor()).collect()),
        None => Err(format!("op {} cannot be evaluated outside a plan", op.name())),
    }
}

/// Loads an ONNX model with tract, fixes the input shapes for the given input
/// data, and simplifies ("declutters") it, as ezkl does. This is the graph the
/// fixed-point evaluator runs, and what `compile_circuit` stores.
pub fn decluttered_model(proto: &pb::ModelProto, inputs: &[Vec<f32>], mark: &mut dyn FnMut(&str)) -> R<TypedModel> {
    let decls = crate::input_decls(proto)?;
    if decls.len() != inputs.len() {
        return Err(format!("model has {} inputs but {} were given", decls.len(), inputs.len()));
    }
    let mut model = tract_onnx::onnx().model_for_proto_model(proto).map_err(terr)?;
    mark("tract: model loaded");
    for (i, (decl, data)) in decls.iter().zip(inputs).enumerate() {
        let shape = crate::concrete_shape(decl, data.len())?;
        model.set_input_fact(i, decl.datum_type.fact(&shape).into()).map_err(terr)?;
    }
    let model = model.into_typed().and_then(|m| m.into_decluttered()).map_err(terr)?;
    mark("tract: typed + decluttered");
    Ok(model)
}

/// Runs an ONNX model in fixed point: build the decluttered graph, compile it
/// to a circuit, execute the circuit.
pub fn run_fixed(
    proto: &pb::ModelProto,
    inputs: &[Vec<f32>],
    q: &Quant,
    mark: &mut dyn FnMut(&str),
) -> R<(Vec<FxOut>, Vec<FxOut>)> {
    let c = compile_onnx(proto, inputs, q, mark)?;
    crate::circuit::execute(&c, inputs, mark)
}

/// Zero-filled inputs with the model's declared shapes (symbolic dimensions
/// set to 1, ezkl's default batch size), for compiling without input data.
pub fn placeholder_inputs(proto: &pb::ModelProto) -> R<Vec<Vec<f32>>> {
    Ok(crate::input_decls(proto)?
        .iter()
        .map(|d| vec![0.0; d.dims.iter().map(|x| x.unwrap_or(1)).product()])
        .collect())
}

/// ONNX to circuit (what `compile_circuit` does). Input data, if any, fixes
/// symbolic dimensions; otherwise they are set to 1.
pub fn compile_onnx(proto: &pb::ModelProto, inputs: &[Vec<f32>], q: &Quant, mark: &mut dyn FnMut(&str)) -> R<crate::circuit::Circuit> {
    q.validate()?;
    let model = decluttered_model(proto, inputs, mark)?;
    let c = crate::circuit::compile(&model, q)?;
    mark("circuit: compiled");
    Ok(c)
}
