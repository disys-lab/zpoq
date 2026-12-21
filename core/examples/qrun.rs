// Dev tool: run a model in fixed point natively and print the outputs as JSON.
// usage: qrun model.onnx|circuit input.json input_scale param_scale rebase_multiplier
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    let input: serde_json::Value = serde_json::from_slice(&std::fs::read(&a[2]).unwrap()).unwrap();
    let inputs: Vec<Vec<f32>> = input["input_data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_array().unwrap().iter().map(|x| x.as_f64().unwrap_or_else(|| x.as_bool().unwrap() as u8 as f64) as f32).collect())
        .collect();
    let q = zpoq_core::Quant {
        input_scale: a[3].parse().unwrap(),
        param_scale: a[4].parse().unwrap(),
        scale_rebase_multiplier: a[5].parse().unwrap(),
        rebase_scale: None,
    };
    let r = if zpoq_core::circuit::is_circuit(&bytes) {
        zpoq_core::circuit::from_bytes(&bytes).and_then(|c| zpoq_core::circuit::execute(&c, &inputs, &mut |_| {}))
    } else if std::env::var("QRUN_VIA_FILE").is_ok() {
        // compile -> bytes -> load -> execute
        zpoq_core::split_model(&bytes)
            .and_then(|s| zpoq_core::quant::compile_onnx(&s.proto, &inputs, &q, &mut |_| {}))
            .and_then(|c| zpoq_core::circuit::to_bytes(&c))
            .and_then(|b| zpoq_core::circuit::from_bytes(&b))
            .and_then(|c| zpoq_core::circuit::execute(&c, &inputs, &mut |_| {}))
    } else {
        zpoq_core::split_model(&bytes).and_then(|s| zpoq_core::quant::run_fixed(&s.proto, &inputs, &q, &mut |_| {}))
    };
    match r {
        Ok((_, outs)) => println!(
            "{}",
            serde_json::json!({"outputs": outs.iter().map(|o| serde_json::json!({"scale": o.scale, "values": o.values})).collect::<Vec<_>>()})
        ),
        Err(e) => println!("{}", serde_json::json!({"error": e})),
    }
}
