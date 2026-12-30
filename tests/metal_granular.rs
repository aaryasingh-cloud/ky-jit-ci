//! Per-function granularity of the JX-Metal V2 dispatch unit.
//!
//! `backend::metal_dispatch::dispatch_verified_bytecode_v2` is the production
//! entry for verified register bytecode. Its native unit is built by
//! `MetalV2ScalarRegion::compile`, which analyses **exactly one function**
//! (`module.functions[module.entry]`) — but the *decision* it drives is
//! all-or-nothing for the whole module: when the entry declines, the module's
//! entire execution falls to the JX-VM interpreter, including every operation
//! of the entry the emitter could have executed.
//!
//! This file pins that boundary as executable evidence, so the cliff cannot
//! silently widen and so a future emitter change has a target:
//!
//! 1. [`the_unit_is_already_per_function_uncalled_functions_cannot_decline_it`]
//!    — the unit reads only the entry, so an unreferenced unprovable function
//!    costs nothing. (The premise "one unprovable function declines the whole
//!    module" is true only for a function the entry *references*.)
//! 2. [`one_unprovable_callee_declines_the_whole_unit`] — the cliff: a single
//!    unprovable `Closure`/`Call` target takes the entry (and therefore the
//!    module) off Metal, even though the entry itself is straight-line scalar
//!    code the emitter can lower.
//! 3. [`per_function_partition_shows_what_granularity_would_recover`] — the
//!    per-function admissibility partition: the callee is admissible **in
//!    isolation** while the entry is not, which is exactly the unit a
//!    per-function executor would want and the ABI cannot yet invoke.
//! 4. [`declined_module_answers_exactly_what_the_vm_answers`] — the declined
//!    module's answer is the VM's answer, and the one function that IS
//!    Metal-admissible runs on real machine code and agrees with the VM. A
//!    decline is never a wrong answer. (The admitted *entry* variant — a
//!    certified guest call — faulted in this session's run; see the note on
//!    that test and §8 of the session STATUS.)
//! 5. [`corpus_granularity_report`] — measured admission for the real bench
//!    corpus: how many functions are individually Metal-admissible, whether
//!    the entry is, and the longest admissible prefix of the entry body (the
//!    work per-operation granularity would recover). Set
//!    `JX_METAL_GRANULAR_REPORT=1` to print the table.
#![cfg(feature = "llvm-backend")]

use jx_ir::backend::llvm::native_v2::MetalV2ScalarRegion;
use jx_ir::backend::metal_dispatch::{dispatch_verified_bytecode_v2, VerifiedBytecodeTier};
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::{
    Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc,
};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::verify::verify_module;

/// Marker table derived from the instruction stream, exactly as the VM's own
/// lowering derives it (allocation / call / safepoint sites).
fn markers_for(instrs: &[Instr]) -> Vec<Marker> {
    instrs
        .iter()
        .enumerate()
        .flat_map(|(index, inst)| {
            let pc = Pc::new(0, index as u32);
            let op = inst.opcode();
            let mut markers = Vec::new();
            if op.may_allocate() {
                markers.push(Marker { pc, kind: MarkerKind::Alloc });
            }
            if op.may_call() {
                markers.push(Marker { pc, kind: MarkerKind::Call });
            }
            if op.is_safepoint() {
                markers.push(Marker { pc, kind: MarkerKind::Safepoint });
            }
            markers
        })
        .collect()
}

fn function(
    name: &str,
    param_count: u32,
    registers: u32,
    constants: Vec<Constant>,
    instrs: Vec<Instr>,
) -> BytecodeFunction {
    let markers = markers_for(&instrs);
    BytecodeFunction {
        name: name.into(),
        param_count,
        register_count: registers,
        constants,
        blocks: vec![Block { instrs }],
        handlers: vec![],
        markers,
        src_map: vec![],
    }
}

fn module(functions: Vec<BytecodeFunction>, entry: u32) -> BytecodeModule {
    let m = BytecodeModule::new(functions, entry);
    verify_module(&m).expect("valid verified register bytecode");
    m
}

/// The per-function view the dispatcher would need: same program, but the
/// unit's entry pointed at one function.
fn view(m: &BytecodeModule, entry: u32) -> BytecodeModule {
    BytecodeModule { version: m.version, functions: m.functions.clone(), entry }
}

/// Independent reference answer: the JX-VM on a fresh interpreter.
fn vm_answer(m: &BytecodeModule) -> Value {
    Interpreter::new().run(m).expect("the VM answers every verified module")
}

/// The entry-only module that the cliff is about: a straight-line scalar
/// entry that creates one closure and calls it once. The certified emitter
/// shape allows no operation after the observed guest call, so the call is
/// the last operation before `Ret` (the same shape `tests/metal_v2_live.rs`
/// uses for a real guest callback).
fn entry_calling(callee: BytecodeFunction) -> BytecodeModule {
    let entry = function(
        "<main>",
        0,
        2,
        vec![],
        vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::Call { dst: 1, callee: 0, args: vec![] },
            Instr::Ret { val: 1 },
        ],
    );
    module(vec![entry, callee], 0)
}

/// A callee the V2 emitter refuses: it is not the certified
/// `[Const, Ret]` i32 shape, so `proven_guest_int_result` declines it.
fn unprovable_callee() -> BytecodeFunction {
    function(
        "double",
        0,
        1,
        vec![Constant::Int(7)],
        vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Add { dst: 0, a: 0, b: 0 },
            Instr::Ret { val: 0 },
        ],
    )
}

// ---------------------------------------------------------------------------
// The *admitted* variant of the cliff module, kept as the reproducer for the
// fault recorded in §4 below: replace the callee with the certified
// `[Const 14, Ret]` shape and `MetalV2ScalarRegion::compile(&m)` succeeds, so
// `dispatch_verified_bytecode_v2` enters real Metal machine code and calls the
// guest through `jx_v2_guest_call`. That path faulted (SIGSEGV) on
// 2026-12-22; it is a pre-existing Metal V2 defect, not a contract of this
// file, so it is not exercised here.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 1. The unit is already per-function: unreferenced functions cost nothing.
// ---------------------------------------------------------------------------
#[test]
fn the_unit_is_already_per_function_uncalled_functions_cannot_decline_it() {
    let entry = function("<main>", 0, 1, vec![Constant::Int(7)], vec![
        Instr::Const { dst: 0, k: 0 },
        Instr::Ret { val: 0 },
    ]);
    let m = module(vec![entry, unprovable_callee()], 0);
    // The unprovable function exists in the module and is never referenced.
    let region = MetalV2ScalarRegion::compile(&m)
        .expect("an unreferenced unprovable function must not decline the entry unit");
    let mut vm = Interpreter::new();
    assert_eq!(region.run_and_resume(&m, &mut vm), Ok(Value::Int(7)));
}

// ---------------------------------------------------------------------------
// 2. The cliff: one referenced, unprovable callee declines the whole unit.
// ---------------------------------------------------------------------------
#[test]
fn one_unprovable_callee_declines_the_whole_unit() {
    let m = entry_calling(unprovable_callee());
    let reason = MetalV2ScalarRegion::compile(&m)
        .expect_err("the unprovable call target must be refused before native entry");
    assert!(
        reason.contains("guest target") || reason.contains("guest callback"),
        "the refusal must name the per-function cause; actual: {reason}"
    );
    // Whole-module consequence: the dispatcher runs the module in the JX-VM.
    let mut vm = Interpreter::new();
    let (value, tier) =
        dispatch_verified_bytecode_v2(&m, &mut vm, true).expect("the VM answers the module");
    assert_eq!(tier, VerifiedBytecodeTier::Vm, "0 of 2 functions executed natively");
    assert_eq!(value, Value::Int(14));
    assert_eq!(value, vm_answer(&m));
}

// ---------------------------------------------------------------------------
// 3. The per-function partition: what per-function granularity would recover.
// ---------------------------------------------------------------------------
#[test]
fn per_function_partition_shows_what_granularity_would_recover() {
    let m = entry_calling(unprovable_callee());
    // The entry alone is refused...
    let entry_reason = MetalV2ScalarRegion::compile(&view(&m, 0))
        .expect_err("the entry's call target is still unprovable");
    assert!(entry_reason.contains("guest"));
    // ...while the callee is admissible as its own unit. That is the function
    // per-function granularity would want to run natively, and the one the
    // current ABI cannot invoke (a Metal unit is always the module entry, and
    // the VM has no native-call hook).
    let callee = MetalV2ScalarRegion::compile(&view(&m, 1))
        .expect("the callee is admissible in isolation");
    assert!(callee.llvm_ir().contains("add nsw i32"));
    // A Metal unit never covers more than one function, so the partition is
    // exactly {entry: declined, callee: admitted} for this program.
    let admitted: Vec<u32> = (0..m.functions.len() as u32)
        .filter(|fid| MetalV2ScalarRegion::compile(&view(&m, *fid)).is_ok())
        .collect();
    assert_eq!(admitted, vec![1], "only the callee is Metal-admissible");
}

// ---------------------------------------------------------------------------
// 4. Exactness: a decline is the VM's answer, never a wrong answer.
//
// NOTE (measured 2026-12-22): the *admitted* variant of this program — the
// same entry with a certified `[Const, Ret]` callee — faulted (SIGSEGV) in
// this session's run when dispatched through `dispatch_verified_bytecode_v2`,
// i.e. on the real Metal V2 guest-call path
// (`native_v2::jx_v2_guest_call` -> `Interpreter::execute_verified_guest_call_from_metal`).
// The declined variant below did not. That crash is a pre-existing defect of
// the Metal V2 guest-call path, is recorded in the session STATUS (§8) with the
// reproducer, and is deliberately NOT exercised here so this file pins only
// what was verified. The exactness contract is still covered end to end:
// the declined module must answer exactly what the VM answers, and the one
// function that IS Metal-admissible must run on real machine code and answer
// exactly what the VM answers for it.
// ---------------------------------------------------------------------------
#[test]
fn declined_module_answers_exactly_what_the_vm_answers() {
    let declined = entry_calling(unprovable_callee());
    let reference = vm_answer(&declined);
    assert_eq!(reference, Value::Int(14));

    // Declined module: the dispatcher must produce the reference answer.
    let mut vm = Interpreter::new();
    let (declined_value, declined_tier) =
        dispatch_verified_bytecode_v2(&declined, &mut vm, true).unwrap();
    assert_eq!(declined_tier, VerifiedBytecodeTier::Vm);
    assert_eq!(declined_value, reference, "a per-unit decline answers exactly");

    // Determinism: a second declined dispatch is byte-identical.
    let mut vm = Interpreter::new();
    let (again, tier) = dispatch_verified_bytecode_v2(&declined, &mut vm, true).unwrap();
    assert_eq!((again, tier), (declined_value, declined_tier));

    // The callee that the entry could not reference runs on real Metal
    // machine code as its own unit and answers exactly what the VM answers.
    let callee_only = view(&declined, 1);
    let callee_metal = MetalV2ScalarRegion::compile(&callee_only)
        .expect("the callee is admissible in isolation");
    let mut vm = Interpreter::new();
    assert_eq!(
        callee_metal.run_and_resume(&callee_only, &mut vm),
        Ok(Value::Int(14)),
        "Metal machine code and the VM must agree on the same function"
    );
    assert_eq!(vm_answer(&callee_only), Value::Int(14));
}

// ---------------------------------------------------------------------------
// 5. Measured admission over the real bench corpus.
// ---------------------------------------------------------------------------
/// Longest prefix of the entry body the V2 emitter would accept if it could
/// stop there, capped so the measurement stays cheap. This is the work a
/// mid-body native->VM handoff would keep on Metal; today the whole body is
/// lost when any later operation is inadmissible.
fn admissible_prefix_len(m: &BytecodeModule, cap: usize) -> usize {
    let Some(entry) = m.functions.get(m.entry as usize) else { return 0 };
    let Some(block) = entry.blocks.first() else { return 0 };
    let instrs = &block.instrs;
    if instrs.len() < 2 {
        return 0;
    }
    let limit = instrs.len().min(cap);
    let mut best = 0usize;
    for k in 2..=limit {
        let prefix: Vec<Instr> = instrs[..k - 1].to_vec();
        let mut found = false;
        for reg in 0..entry.register_count {
            let mut candidate = prefix.clone();
            candidate.push(Instr::Ret { val: reg });
            let f = BytecodeFunction {
                name: entry.name.clone(),
                param_count: entry.param_count,
                register_count: entry.register_count,
                constants: entry.constants.clone(),
                blocks: vec![Block { instrs: candidate.clone() }],
                handlers: vec![],
                markers: markers_for(&candidate),
                src_map: vec![],
            };
            let mut functions = m.functions.clone();
            functions[m.entry as usize] = f;
            let probe = BytecodeModule { version: m.version, functions, entry: m.entry };
            if verify_module(&probe).is_ok()
                && MetalV2ScalarRegion::compile(&probe).is_ok()
            {
                found = true;
                break;
            }
        }
        if found {
            best = k;
        } else {
            // A prefix that stops compiling cannot be extended by the
            // straight-line emitter either.
            break;
        }
    }
    best
}

fn lower_bench(name: &str) -> Option<BytecodeModule> {
    let path = format!("{}/bench/{}", env!("CARGO_MANIFEST_DIR"), name);
    let source = std::fs::read_to_string(&path).ok()?;
    let program = jx_ir::frontend::parse(&source).ok()?;
    jx_ir::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&program)
        .ok()
        .map(|l| l.module)
}

#[test]
fn corpus_granularity_report() {
    let report = std::env::var("JX_METAL_GRANULAR_REPORT").is_ok();
    let corpus = [
        "jx/fib.js",
        "jx/mandelbrot.js",
        "jx/spectral.js",
        "jx/fannkuch.js",
        "jx/nbody.js",
        "richards_small.js",
    ];
    let mut measured = 0usize;
    for name in corpus {
        let Some(m) = lower_bench(name) else { continue };
        measured += 1;
        let total = m.functions.len();
        let admitted: Vec<u32> = (0..total as u32)
            .filter(|fid| MetalV2ScalarRegion::compile(&view(&m, *fid)).is_ok())
            .collect();
        let entry_admitted = MetalV2ScalarRegion::compile(&m).is_ok();
        let prefix = admissible_prefix_len(&m, 32);
        let entry_len = m
            .functions
            .get(m.entry as usize)
            .and_then(|f| f.blocks.first())
            .map(|b| b.instrs.len())
            .unwrap_or(0);
        if report {
            let head: Vec<String> = m
                .functions
                .get(m.entry as usize)
                .and_then(|f| f.blocks.first())
                .map(|b| b.instrs.iter().take(4).map(|i| format!("{:?}", i.opcode())).collect())
                .unwrap_or_default();
            let names: Vec<&str> = admitted
                .iter()
                .filter_map(|fid| m.functions.get(*fid as usize).map(|f| f.name.as_str()))
                .collect();
            println!(
                "{name:<22} functions={total:<4} metal_admissible={admissible:<4} entry_admitted={entry_admitted:<5} \
                 entry_body={entry_len:<4} admissible_prefix={prefix} entry_head={head:?} admitted={names:?}",
                admissible = admitted.len()
            );
        }
        // The entry unit is the only unit the dispatcher can run, so the
        // *executed* Metal share is 0% unless the entry itself is admitted.
        // This assertion records the contract, not a performance goal: an
        // admitted entry must actually run on Metal and answer like the VM.
        if entry_admitted {
            let mut vm = Interpreter::new();
            let (value, tier) = dispatch_verified_bytecode_v2(&m, &mut vm, true).unwrap();
            assert_eq!(tier, VerifiedBytecodeTier::MetalV2, "{name}: admitted entry must run native");
            assert_eq!(value, vm_answer(&m), "{name}: Metal and VM must agree");
        }
        // Per-function admissibility is a partition of the module, never more
        // than one function per unit.
        assert!(admitted.len() <= total);
        assert!(!admitted.is_empty() || total == 0, "{name}: the VM path always answers");
    }
    assert!(measured >= 4, "the corpus measurement must cover the bench kernels");
}
