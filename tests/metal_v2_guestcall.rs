//! Register-assignment battery for the Metal V2 certified guest-call transfer.
//!
//! The compiled V2 unit spills every live VM register into its own stack slot,
//! calls `jx_v2_guest_call` through the real JIT'd LLVM instruction stream, and
//! then hands the whole register file to the JX-VM at the exact `AfterCall`
//! bytecode PC. Nothing in that handoff may depend on *which* register number
//! holds the closure or receives the result: the bytecode verifier already
//! proved the assignment legal, so every assignment the verifier accepts must
//! either answer exactly what the interpreter answers or be declined before any
//! native instruction runs (the VM then answers it).
//!
//! This file exists because the handoff DID depend on it: the shape
//! `<main> = [Closure{dst:0}, Call{dst:1,callee:0}, Ret{1}]` with the certified
//! guest `[Const 14, Ret]` died with SIGSEGV, while the mirrored assignment
//! (closure in r1, result in r0) — the shape
//! `tests/metal_v2_live.rs::guest_call_module` uses — worked.
//!
//! Each case runs in its own PROCESS (`guestcall_case_runner` re-executed with
//! `JX_V2_GUESTCALL_CASE=<index>`), because a SIGSEGV is not catchable and would
//! otherwise take the whole test binary with it; an "it crashed" result must be
//! attributable to the one assignment that crashed.

#![cfg(feature = "llvm-backend")]

use jx_ir::backend::llvm::native_v2::MetalV2ScalarRegion;
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::verify::verify_module;

/// One register assignment of one program shape.
#[derive(Clone, Copy, Debug)]
struct Case {
    name: &'static str,
    /// `register_count` of `<main>`.
    registers: u32,
    /// Register that receives the guest closure.
    closure: u32,
    /// Register that receives the call result.
    dst: u32,
    /// Register returned by `<main>`.
    ret: u32,
    /// `Const` instructions emitted before the `Closure` (register, value).
    pre: &'static [(u32, i32)],
    /// Constant returned by the certified guest `[Const, Ret]`.
    guest: i32,
    /// True when the guest is NOT the certified `[Const, Ret]` shape, so the
    /// unit must decline and the JX-VM must answer.
    unprovable_guest: bool,
}

const CASES: &[Case] = &[
    // The exact shape that used to fault: closure in r0, result in r1.
    Case { name: "closure_r0_result_r1", registers: 2, closure: 0, dst: 1, ret: 1, pre: &[], guest: 14, unprovable_guest: false },
    // The mirrored shape the committed `metal_v2_live` test uses.
    Case { name: "closure_r1_result_r0", registers: 2, closure: 1, dst: 0, ret: 0, pre: &[], guest: 81, unprovable_guest: false },
    // The faulting shape with a negative certified answer.
    Case { name: "closure_r0_result_r1_neg", registers: 2, closure: 0, dst: 1, ret: 1, pre: &[], guest: -5, unprovable_guest: false },
    // A live i32 in r2 that must survive the guest call untouched.
    Case { name: "live_r2_across_call", registers: 3, closure: 0, dst: 1, ret: 1, pre: &[(2, 7)], guest: 14, unprovable_guest: false },
    // Live value below the result register: r1 live, result in r2.
    Case { name: "live_r1_result_r2", registers: 3, closure: 0, dst: 2, ret: 2, pre: &[(1, 9)], guest: 14, unprovable_guest: false },
    // Live values on both sides of the closure register.
    Case { name: "live_r0_r2_closure_r1_result_r3", registers: 4, closure: 1, dst: 3, ret: 3, pre: &[(0, 3), (2, 4)], guest: 21, unprovable_guest: false },
    // Result register numerically before the callee register.
    Case { name: "result_r0_closure_r2", registers: 3, closure: 2, dst: 0, ret: 0, pre: &[(1, 5)], guest: 33, unprovable_guest: false },
    // Highest register pair of a four-register frame.
    Case { name: "closure_r2_result_r3", registers: 4, closure: 2, dst: 3, ret: 3, pre: &[(0, 1), (1, 2)], guest: 47, unprovable_guest: false },
    // Callee register reused as the result register.
    Case { name: "in_place_callee_is_dst", registers: 2, closure: 0, dst: 0, ret: 0, pre: &[], guest: 64, unprovable_guest: false },
    // Wide frame with the pair at the top.
    Case { name: "wide_frame_top_pair", registers: 8, closure: 6, dst: 7, ret: 7, pre: &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)], guest: 99, unprovable_guest: false },
    // A guest that is NOT the certified `[Const, Ret]` shape: the unit declines
    // and the JX-VM answers. The same shape must never fault either.
    Case { name: "declined_unprovable_guest", registers: 2, closure: 0, dst: 1, ret: 1, pre: &[], guest: 14, unprovable_guest: true },
];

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

fn module_for(case: &Case) -> BytecodeModule {
    // `<main>`: the prelude constants, the closure, the call, the return.
    let mut main_instrs = Vec::new();
    let mut main_constants = Vec::new();
    for (index, &(reg, value)) in case.pre.iter().enumerate() {
        main_instrs.push(Instr::Const { dst: reg, k: index as u32 });
        main_constants.push(Constant::Int(value));
    }
    main_instrs.push(Instr::Closure { dst: case.closure, fid: 1 });
    main_instrs.push(Instr::Call { dst: case.dst, callee: case.closure, args: vec![] });
    main_instrs.push(Instr::Ret { val: case.ret });

    let main = BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count: case.registers,
        constants: main_constants,
        blocks: vec![Block { instrs: main_instrs.clone() }],
        handlers: vec![],
        markers: markers_for(&main_instrs),
        src_map: vec![],
    };
    // The guest has its OWN constant pool: `Const{dst:0,k:0}` indexes it.
    let guest_instrs = if case.unprovable_guest {
        vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Const { dst: 0, k: 0 },
            Instr::Ret { val: 0 },
        ]
    } else {
        vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }]
    };
    let guest = BytecodeFunction {
        name: "guest".into(),
        param_count: 0,
        register_count: 1,
        constants: vec![Constant::Int(case.guest)],
        blocks: vec![Block { instrs: guest_instrs.clone() }],
        handlers: vec![],
        markers: markers_for(&guest_instrs),
        src_map: vec![],
    };
    let module = BytecodeModule::new(vec![main, guest], 0);
    verify_module(&module).expect("battery module must be real verified bytecode");
    module
}

/// The interpreter's answer for the same module — the correctness floor.
fn vm_answer(module: &BytecodeModule) -> Value {
    Interpreter::new()
        .run(module)
        .expect("the JX-VM must answer the battery module")
}

fn render(value: &Value) -> String {
    format!("{value:?}")
}

/// One case: compile the unit, run it if it was admitted, and report the answer
/// plus how the unit was selected. Never fabricates an answer.
fn run_case(case: &Case) -> (String, String) {
    let module = module_for(case);
    match MetalV2ScalarRegion::compile(&module) {
        Ok(region) => {
            let mut vm = Interpreter::new();
            let value = region
                .run_and_resume(&module, &mut vm)
                .unwrap_or_else(|reason| panic!("{}: admitted unit failed: {reason}", case.name));
            (render(&value), "admitted".to_string())
        }
        Err(reason) => {
            // A declined unit is answered by the JX-VM, exactly once, through
            // the same dispatcher the driver uses.
            let mut vm = Interpreter::new();
            let (value, tier) = jx_ir::backend::metal_dispatch::dispatch_verified_bytecode_v2(
                &module, &mut vm, true,
            )
            .expect("a declined unit must be answered by the JX-VM");
            assert!(
                matches!(tier, jx_ir::backend::metal_dispatch::VerifiedBytecodeTier::Vm),
                "{}: a refused unit must report the VM tier",
                case.name
            );
            (render(&value), format!("declined ({reason})"))
        }
    }
}

/// Child half: re-executed once per case so a SIGSEGV is attributable.
#[test]
fn guestcall_case_runner() {
    let Ok(index) = std::env::var("JX_V2_GUESTCALL_CASE") else {
        return;
    };
    let case = CASES[index.parse::<usize>().expect("case index")];
    let (answer, how) = run_case(&case);
    println!("JX_V2_GUESTCALL case={} answer={} {}", case.name, answer, how);
}

fn spawn_case(index: usize) -> (Option<i32>, String, String, String) {
    let exe = std::env::current_exe().expect("current test binary");
    let output = std::process::Command::new(exe)
        .args(["--exact", "guestcall_case_runner", "--nocapture", "--test-threads=1"])
        .env("JX_V2_GUESTCALL_CASE", index.to_string())
        .output()
        .expect("re-exec the test binary for one case");
    (
        output.status.code(),
        format!("{:?}", output.status),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

#[test]
fn every_register_assignment_answers_exactly_what_the_vm_answers() {
    let mut failures = Vec::new();
    for (index, case) in CASES.iter().enumerate() {
        let module = module_for(case);
        let expected = render(&vm_answer(&module));
        let (code, status, stdout, stderr) = spawn_case(index);
        if code != Some(0) {
            failures.push(format!(
                "{}: child process did not exit cleanly ({status}); a SIGSEGV shows as signal 11\n\
                 stdout: {stdout}\nstderr: {stderr}",
                case.name
            ));
            continue;
        }
        let line = stdout
            .lines()
            .find(|line| line.starts_with("JX_V2_GUESTCALL "))
            .unwrap_or_else(|| panic!("{}: child printed no answer: {stdout}", case.name));
        let answer = line
            .split("answer=")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .unwrap_or_else(|| panic!("{}: malformed child line: {line}", case.name));
        if answer != expected {
            failures.push(format!(
                "{}: Metal answered {answer}, the JX-VM answered {expected} ({line})",
                case.name
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "register-assignment battery failed:\n{}",
        failures.join("\n")
    );
}

/// The reported reproducer, asserted directly in this process as well: the
/// faulting shape must never reach native code, and the JX-VM's answer (`14`)
/// must be the answer the dispatcher returns. A SIGSEGV here fails the whole
/// binary, so this is the strongest form of the "no crash on the reproducer"
/// claim available without catching signals.
#[test]
fn the_reported_reproducer_answers_14_and_never_enters_native_code() {
    let case = CASES[0];
    assert_eq!(case.name, "closure_r0_result_r1");
    let module = module_for(&case);
    assert_eq!(vm_answer(&module), Value::Int(14));
    assert!(
        MetalV2ScalarRegion::compile(&module).is_err(),
        "the closure-in-r0 handoff is outside the proven assignment set and must decline"
    );
    let mut vm = Interpreter::new();
    let (value, tier) =
        jx_ir::backend::metal_dispatch::dispatch_verified_bytecode_v2(&module, &mut vm, true)
            .expect("the declined unit is answered by the JX-VM");
    assert_eq!(tier, jx_ir::backend::metal_dispatch::VerifiedBytecodeTier::Vm);
    assert_eq!(value, Value::Int(14));
    assert_eq!(vm.heap.active_root_count(), 0);
}

/// The assignment the committed `metal_v2_live` test uses must stay admitted:
/// a fix that declines everything would remove a proven native capability.
#[test]
fn the_proven_assignment_stays_admitted_and_answers_the_vm_answer() {
    let case = CASES[1];
    assert_eq!(case.name, "closure_r1_result_r0");
    let module = module_for(&case);
    let region = MetalV2ScalarRegion::compile(&module)
        .expect("the lowerer-reachable assignment must stay native");
    assert!(region.llvm_ir().contains("@jx_v2_guest_call"));
    let mut vm = Interpreter::new();
    assert_eq!(region.run_and_resume(&module, &mut vm), Ok(Value::Int(81)));
    assert_eq!(vm_answer(&module), Value::Int(81));
    assert_eq!(vm.heap.active_root_count(), 0);
}
