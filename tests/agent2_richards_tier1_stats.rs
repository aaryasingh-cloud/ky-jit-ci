//! Actual Tier-1 native instrumentation on the unedited original Richards 5K fixture.
//! Checks compiled native code exists and reports exact emitted-code and transfer counters.
use jx_ir::backend::baseline::CompiledUnit;
use jx_ir::frontend;
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::vm::interpreter::Interpreter;
use std::time::Instant;

#[test]
fn original_richards_5k_tier1_counters() {
    let path = std::env::var("JX_TEST_RICHARDS_PATH").unwrap_or_else(|_| "/mnt/kyvelix-builds/kyjit-perf-20261217/fixtures/richards_5k.js".into());
    // The fixture is an external corpus file, not part of this tree: CI runners
    // do not have it. Absent fixture = nothing to measure, so skip instead of
    // failing the shard (a missing host file is not an engine regression).
    let Ok(src) = std::fs::read_to_string(&path) else {
        eprintln!("SKIP: original Richards 5K fixture not present at {path} (set JX_TEST_RICHARDS_PATH)");
        return;
    };
    let prog = frontend::parse(&src).expect("parse original Richards");
    let module = BytecodeLowerer::lower_program(&prog)
        .expect("lower original Richards")
        .module;
    let mut unit = CompiledUnit::compile(&module).expect("compile native Tier-1");
    let before = unit.stats();
    assert!(
        before.functions_compiled > 0,
        "must emit actual native functions"
    );
    let mut vm = Interpreter::new();
    let started = Instant::now();
    unit.run_program(&mut vm)
        .expect("Tier-1 must execute original Richards correctly");
    let exec_ms = started.elapsed().as_secs_f64() * 1000.0;
    let s = unit.stats();
    eprintln!("TIER1_HELPER_SAMPLES call/op/load/store/lex (count, inclusive ns) {:?}",
        jx_ir::backend::baseline::helper_time_samples());
    eprintln!("AGENT2_TIER1_RICHARDS5K functions_compiled={} declined={} code_bytes={} compilation_ms={:.3} execution_ms={:.3} native_calls={} vm_op_calls={} helper_calls={} guard_misses={} bailouts={} ic_hits={} gc_polls={} gc_collections={} native_lex_hits={}",
        s.functions_compiled,s.functions_declined,s.code_bytes,s.compile_nanos as f64/1e6,exec_ms,
        s.native_calls,s.vm_op_calls,s.helper_calls,s.guard_misses,s.bailouts,
        s.ic_hits,s.gc_polls,s.gc_collections,s.native_lex_hits);
}
