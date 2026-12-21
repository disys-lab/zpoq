// Dev check: quantize_f32 equals round(x * 2^s) in f64, half away from zero.
fn main() {
    let mut rng: u64 = 0x9e3779b97f4a7c15;
    let mut n = 0u64;
    for s in 0..=24 {
        for i in 0..400_000u64 {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            let x = match i % 4 {
                0 => f32::from_bits(rng as u32),                       // any bit pattern
                1 => ((rng % 2_000_001) as f32 - 1_000_000.0) / 1024.0, // values on half-steps
                2 => (rng as u32 as f32 / u32::MAX as f32 - 0.5) * 8.0,
                _ => ((rng % 4001) as f32 - 2000.0) / 2f32.powi(s + 1), // exact ties at scale s
            };
            if !x.is_finite() { continue; }
            let a = zpoq_core::quant::quantize_f32(x, s);
            let b = zpoq_core::quant::quantize(x as f64, s);
            if let (Ok(a), Ok(b)) = (&a, &b) { assert_eq!(a, b, "x={x:e} s={s}"); n += 1; }
        }
    }
    println!("quantize_f32 == f64 round on {n} values");
}
