//! The generic zpoq guest: runs any ONNX model and commits a journal
//! according to the ezkl-style visibility settings. Nothing is public unless
//! it is committed here.
#![no_main]

use zpoq_core::{execute_full, ProveInput, WITNESS_MAGIC};
use risc0_zkvm::guest::env;

risc0_zkvm::guest::entry!(main);

/// The zkVM does not run ELF static constructors. tract registers its kernels
/// through the `inventory` crate (patched to use .init_array on this target),
/// so run the constructors before tract is used. They only link registry
/// nodes into lists and touch no input.
fn run_static_constructors() {
    extern "C" {
        static __init_array_start: unsafe extern "C" fn();
        static __init_array_end: unsafe extern "C" fn();
    }
    unsafe {
        let mut f = &raw const __init_array_start;
        let end = &raw const __init_array_end;
        while f < end {
            (*f)();
            f = f.add(1);
        }
    }
}

fn main() {
    run_static_constructors();

    let len: u32 = env::read();
    let mut buf = vec![0u8; len as usize];
    env::read_slice(&mut buf);
    let input: ProveInput = postcard::from_bytes(&buf).expect("malformed prover input");
    drop(buf);

    // Cycle counts per stage go to the host's stderr when ZPOQ_TRACE is set.
    let trace = std::env::var("ZPOQ_TRACE").is_ok();
    let mut last = env::cycle_count();
    let mut mark = |stage: &str| {
        if trace {
            let now = env::cycle_count();
            eprintln!("[guest] {stage}: {} cycles", now - last);
            last = now;
        }
    };
    mark("read input");
    let w = execute_full(&input, &mut mark).unwrap_or_else(|e| panic!("{e}"));
    if input.witness {
        // gen_witness (executor only): the full witness, behind a header that
        // makes it unreadable as a journal.
        let mut out = WITNESS_MAGIC.to_vec();
        out.extend(postcard::to_allocvec(&w).expect("witness encoding"));
        env::commit_slice(&out);
    } else {
        env::commit_slice(&postcard::to_allocvec(&w.journal).expect("journal encoding"));
    }
}
