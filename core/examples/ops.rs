// Lists the tract ops left after decluttering, per model (dev tool).
use tract_onnx::prelude::*;
fn main() {
    for path in std::env::args().skip(1) {
        let onnx = std::fs::read(&path).unwrap();
        let split = match zpoq_core::split_model(&onnx) { Ok(s) => s, Err(e) => { println!("{path}\tERR {e}"); continue } };
        let decls = match zpoq_core::input_decls(&split.proto) { Ok(d) => d, Err(e) => { println!("{path}\tERR {e}"); continue } };
        let r = (|| -> TractResult<Vec<String>> {
            let mut m = tract_onnx::onnx().model_for_proto_model(&split.proto)?;
            for (i, d) in decls.iter().enumerate() {
                let shape: Vec<usize> = d.dims.iter().map(|x| x.unwrap_or(1)).collect();
                m.set_input_fact(i, d.datum_type.fact(&shape).into())?;
            }
            let m = m.into_typed()?.into_decluttered()?;
            let mut names: Vec<String> = m.nodes().iter().map(|n| n.op().name().to_string()).collect();
            names.sort(); names.dedup();
            Ok(names)
        })();
        match r { Ok(n) => println!("{path}\t{}", n.join(",")), Err(e) => println!("{path}\tERR {e}") }
    }
}
