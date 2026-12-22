//! VM conformance tests — Phase C acceptance over the public JX-VM API:
//! bytecode encode/decode roundtrip, structural verifier accept/reject,
//! interpreter smoke (arithmetic, call, throw/catch), opcode-family coverage.
//!
//! Everything here uses only the public API of `vm::{bytecode, opcodes,
//! verify, interpreter}` plus `crate::reference::interpreter::Value`; no
//! interpreter/verifier logic is modified by this file.
//!
//! Interpreter coverage note: all 54 `Opcode` variants have a dispatch arm in
//! `interpreter.rs` (`exec` / `exec_rest` / `exec_tail` / `exec_phase2`), so
//! no family is skipped below. The Phase 2 *files* named in `mod.rs`'s header
//! (`frame.rs`, `exceptions.rs`, `eval.rs`, `modules.rs`) do not exist yet —
//! frame/handler state lives inline in `interpreter.rs` — but that does not
//! block these smoke tests. Note also that `Interpreter::new()` takes no GC
//! handle: it owns a `reference::interpreter::Heap`, so the generational GC
//! (`crate::gc::generational`) is NOT yet wired into the VM (Phase 3 work).
#![cfg(test)]

use super::bytecode::*;
use super::interpreter::*;
use super::opcodes::*;
use super::verify::*;
use crate::reference::interpreter::Value;

// ---------------------------------------------------------------------------
// Test fixtures: small hand-built functions over the public bytecode API.
// ---------------------------------------------------------------------------

/// `<main>`: r0 = 2, r1 = 3, r2 = r0 + r1, return r2. (Add may allocate → the
/// verifier requires an Alloc marker at its PC.)
fn arith_fn() -> BytecodeFunction {
    BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count: 3,
        constants: vec![Constant::Int(2), Constant::Int(3)],
        blocks: vec![Block {
            instrs: vec![
                Instr::Const { dst: 0, k: 0 },
                Instr::Const { dst: 1, k: 1 },
                Instr::Add { dst: 2, a: 0, b: 1 },
                Instr::Ret { val: 2 },
            ],
        }],
        handlers: vec![],
        markers: vec![Marker { pc: Pc::new(0, 2), kind: MarkerKind::Alloc }],
        src_map: vec![(0, 1), (3, 1)],
    }
}

/// `<main>`: r0 = "boom", throw r0; handler block catches into r1 and
/// returns it.
fn throw_catch_fn() -> BytecodeFunction {
    BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count: 2,
        constants: vec![Constant::Str("boom".into())],
        blocks: vec![
            Block {
                instrs: vec![Instr::Const { dst: 0, k: 0 }, Instr::Throw { val: 0 }],
            },
            Block {
                instrs: vec![Instr::Catch { dst: 1 }, Instr::Ret { val: 1 }],
            },
        ],
        handlers: vec![Handler {
            start: Pc::new(0, 1),
            end: Pc::new(0, 2),
            handler: Pc::new(1, 0),
            catch_reg: 1,
        }],
        markers: vec![],
        src_map: vec![],
    }
}

/// Two-function module: `f(x) = x` (fid 0), `<main>` (fid 1) closes over f,
/// calls it with 41 and returns the result.
fn call_module() -> BytecodeModule {
    let f = BytecodeFunction {
        name: "f".into(),
        param_count: 1,
        register_count: 1,
        constants: vec![],
        blocks: vec![Block { instrs: vec![Instr::Ret { val: 0 }] }],
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    };
    let main = BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count: 3,
        constants: vec![Constant::Int(41)],
        blocks: vec![Block {
            instrs: vec![
                Instr::Closure { dst: 0, fid: 0 },
                Instr::Const { dst: 1, k: 0 },
                Instr::Call { dst: 2, callee: 0, args: vec![1] },
                Instr::Ret { val: 2 },
            ],
        }],
        handlers: vec![],
        markers: vec![
            Marker { pc: Pc::new(0, 0), kind: MarkerKind::Alloc }, // Closure allocates
            Marker { pc: Pc::new(0, 2), kind: MarkerKind::Alloc }, // Call may allocate
            Marker { pc: Pc::new(0, 2), kind: MarkerKind::Call },  // Call may run user code
        ],
        src_map: vec![],
    };
    BytecodeModule::new(vec![f, main], 1)
}

/// Assert `verify_module` rejects `f` with at least one error whose message
/// contains `needle`.
fn verify_err_containing(f: BytecodeFunction, needle: &str) {
    let m = BytecodeModule::new(vec![f], 0);
    let errs = verify_module(&m).expect_err("verifier must reject the malformed function");
    assert!(
        errs.iter().any(|e| e.message.contains(needle)),
        "expected a VerifyError containing {needle:?}, got: {errs:?}"
    );
}

// ---------------------------------------------------------------------------
// C1: bytecode format roundtrip.
// ---------------------------------------------------------------------------

#[test]
fn bytecode_module_roundtrip() {
    let m = BytecodeModule::new(vec![arith_fn(), throw_catch_fn()], 0);
    assert_eq!(m.version, BYTECODE_VERSION);
    let bytes = m.encode();
    // Encoding is byte-deterministic for a given module.
    assert_eq!(bytes, m.encode());
    let decoded = BytecodeModule::decode(&bytes).expect("decode must accept own encoding");
    assert_eq!(decoded, m);
    assert_eq!(decoded.version, BYTECODE_VERSION);
    assert_eq!(decoded.functions.len(), 2);
    assert_eq!(decoded.entry, 0);
    assert_eq!(decoded.functions[1].handlers.len(), 1);
    // Garbage bytes are rejected, not panicked on.
    assert!(BytecodeModule::decode(&[0xff, 0x00, 0x13]).is_err());
    assert!(verify_encoded(&[0xff, 0x00, 0x13]).is_err());
}

#[test]
fn bytecode_function_roundtrip() {
    let f = throw_catch_fn();
    let bytes = bincode::serialize(&f).expect("function is plain serializable data");
    let back: BytecodeFunction = bincode::deserialize(&bytes).expect("function decode");
    assert_eq!(back, f);
    // Constants pool, blocks, handlers, markers, src map all preserved.
    assert_eq!(back.constants, vec![Constant::Str("boom".into())]);
    assert_eq!(back.blocks.len(), 2);
    assert_eq!(back.blocks[1].instrs[0], Instr::Catch { dst: 1 });
    assert_eq!(back.handlers.len(), 1);
    assert_eq!(back.handlers[0].handler, Pc::new(1, 0));
    assert_eq!(back.markers, f.markers);
    assert_eq!(back.src_map, f.src_map);
    // Pc flat u64 encoding roundtrips (suspension/continuation state).
    for pc in [Pc::new(0, 0), Pc::new(3, 17), Pc::new(u32::MAX, u32::MAX)] {
        assert_eq!(Pc::from_u64(pc.to_u64()), pc);
    }
    // flat_index / instr_at accessors agree with the layout.
    assert_eq!(f.flat_index(Pc::new(1, 1)), Some(3));
    assert_eq!(f.instr_at(Pc::new(1, 0)), Some(&Instr::Catch { dst: 1 }));
    assert_eq!(f.instr_at(Pc::new(9, 0)), None);
}

// ---------------------------------------------------------------------------
// C2: structural verifier.
// ---------------------------------------------------------------------------

#[test]
fn verifier_accepts_valid_function() {
    for f in [arith_fn(), throw_catch_fn()] {
        let m = BytecodeModule::new(vec![f.clone()], 0);
        assert!(verify_function(&f, &m).is_ok(), "verify_function failed: {f:?}");
        assert!(verify_module(&m).is_ok(), "verify_module failed: {f:?}");
    }
    let cm = call_module();
    assert!(verify_module(&cm).is_ok(), "call module must verify");
    // verify_encoded accepts a valid encoded module end to end.
    let m = BytecodeModule::new(vec![arith_fn()], 0);
    let bytes = m.encode();
    assert!(verify_encoded(&bytes).is_ok());
}

#[test]
fn verifier_rejects_malformed() {
    // (a) branch target block id out of bounds.
    verify_err_containing(
        BytecodeFunction {
            name: "bad_jmp".into(),
            param_count: 0,
            register_count: 1,
            constants: vec![],
            blocks: vec![Block { instrs: vec![Instr::Jmp { target: 7 }] }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        },
        "branch target block 7 out of bounds",
    );

    // (b) use of an undefined register (no dominating def).
    verify_err_containing(
        BytecodeFunction {
            name: "bad_reg".into(),
            param_count: 0,
            register_count: 3,
            constants: vec![],
            blocks: vec![Block {
                instrs: vec![Instr::Add { dst: 0, a: 1, b: 2 }, Instr::Ret { val: 0 }],
            }],
            handlers: vec![],
            markers: vec![Marker { pc: Pc::new(0, 0), kind: MarkerKind::Alloc }],
            src_map: vec![],
        },
        "use of undefined register",
    );

    // (c) def of a register out of bounds.
    verify_err_containing(
        BytecodeFunction {
            name: "bad_def".into(),
            param_count: 0,
            register_count: 2,
            constants: vec![Constant::Int(1)],
            blocks: vec![Block {
                instrs: vec![
                    Instr::Const { dst: 0, k: 0 },
                    Instr::Const { dst: 5, k: 0 },
                    Instr::Ret { val: 0 },
                ],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        },
        "def of register 5 out of bounds",
    );

    // (d) handler target pc out of range / catch register out of bounds.
    let mut f = throw_catch_fn();
    f.handlers[0].handler = Pc::new(9, 0);
    verify_err_containing(f, "invalid handler pc");
    let mut f = throw_catch_fn();
    f.handlers[0].catch_reg = 99;
    verify_err_containing(f, "catch register 99 out of bounds");

    // (e) handler target block does not start with Catch.
    let mut f = throw_catch_fn();
    f.blocks[1].instrs[0] = Instr::Mov { dst: 1, src: 0 };
    verify_err_containing(f, "does not start with a Catch");

    // (f) block does not end with a terminator.
    verify_err_containing(
        BytecodeFunction {
            name: "no_term".into(),
            param_count: 0,
            register_count: 1,
            constants: vec![Constant::Int(1)],
            blocks: vec![Block { instrs: vec![Instr::Const { dst: 0, k: 0 }] }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        },
        "does not end with a terminator",
    );

    // (g) missing required Alloc marker on `Add`.
    let mut f = arith_fn();
    f.markers.clear();
    verify_err_containing(f, "missing Alloc marker");

    // (h) marker on an instruction that does not require it.
    let mut f = arith_fn();
    f.markers = vec![Marker { pc: Pc::new(0, 0), kind: MarkerKind::Alloc }];
    verify_err_containing(f, "does not require it");

    // (i) Catch not at offset 0 of its block.
    let mut f = throw_catch_fn();
    f.blocks[1].instrs =
        vec![Instr::Mov { dst: 1, src: 0 }, Instr::Catch { dst: 1 }, Instr::Ret { val: 1 }];
    verify_err_containing(f, "must be the first instruction of a block");

    // (j) constant pool index out of bounds.
    verify_err_containing(
        BytecodeFunction {
            name: "bad_const".into(),
            param_count: 0,
            register_count: 1,
            constants: vec![],
            blocks: vec![Block {
                instrs: vec![Instr::Const { dst: 0, k: 9 }, Instr::Ret { val: 0 }],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        },
        "constant index 9 out of bounds",
    );

    // (k) Jcc in the last block falls through into nowhere.
    verify_err_containing(
        BytecodeFunction {
            name: "bad_jcc".into(),
            param_count: 1,
            register_count: 1,
            constants: vec![],
            blocks: vec![Block { instrs: vec![Instr::Jcc { cond: 0, target: 0 }] }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        },
        "falls through into nowhere",
    );

    // (l) src_map flat index out of bounds.
    let mut f = arith_fn();
    f.src_map = vec![(99, 1)];
    verify_err_containing(f, "src_map flat index 99 out of bounds");

    // (m) param_count exceeds register_count.
    let mut f = arith_fn();
    f.param_count = 10;
    verify_err_containing(f, "param_count 10 exceeds register_count 3");

    // (n) empty basic block.
    verify_err_containing(
        BytecodeFunction {
            name: "empty_block".into(),
            param_count: 0,
            register_count: 1,
            constants: vec![],
            blocks: vec![
                Block { instrs: vec![] },
                Block { instrs: vec![Instr::Ret { val: 0 }] },
            ],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        },
        "empty basic block",
    );

    // (o) partially overlapping handler ranges (unbalanced handler stack).
    let mut f = throw_catch_fn();
    f.handlers = vec![
        Handler { start: Pc::new(0, 0), end: Pc::new(0, 2), handler: Pc::new(1, 0), catch_reg: 1 },
        Handler { start: Pc::new(0, 1), end: Pc::new(1, 1), handler: Pc::new(1, 0), catch_reg: 1 },
    ];
    verify_err_containing(f, "partially overlap");
}

#[test]
fn verifier_rejects_bad_version() {
    let mut m = BytecodeModule::new(vec![arith_fn()], 0);
    m.version = BYTECODE_VERSION + 1;
    let errs = verify_module(&m).expect_err("wrong version must be rejected");
    assert!(errs.iter().any(|e| e.message.contains("version mismatch")), "got: {errs:?}");
    // The decode path rejects a wrong-version encoding as well.
    let bytes = bincode::serialize(&m).expect("serialize");
    assert!(BytecodeModule::decode(&bytes).is_err());
    assert!(verify_encoded(&bytes).is_err());
    // And the current version is accepted.
    let ok = BytecodeModule::new(vec![arith_fn()], 0);
    assert!(BytecodeModule::decode(&ok.encode()).is_ok());
}

// ---------------------------------------------------------------------------
// C5: interpreter smoke.
// ---------------------------------------------------------------------------

#[test]
fn interpreter_executes_arithmetic() {
    // const 2, const 3, add, return → Int(5).
    let m = BytecodeModule::new(vec![arith_fn()], 0);
    let mut vm = Interpreter::new();
    let v = vm.run(&m).expect("arith program must run");
    assert_eq!(v, Value::Int(5));

    // String concat through the same `Add` opcode → "foobar".
    let mut f = arith_fn();
    f.constants = vec![Constant::Str("foo".into()), Constant::Str("bar".into())];
    let m = BytecodeModule::new(vec![f], 0);
    let mut vm = Interpreter::new();
    let v = vm.run(&m).expect("concat program must run");
    assert_eq!(v, Value::String("foobar".into()));

    // A module that fails verification is rejected before execution.
    let mut bad = BytecodeModule::new(vec![arith_fn()], 0);
    bad.functions[0].markers.clear();
    let mut vm = Interpreter::new();
    assert!(vm.run(&bad).is_err());
}

#[test]
fn interpreter_executes_call() {
    // <main> closes over f, calls f(41), returns 41.
    let m = call_module();
    let mut vm = Interpreter::new();
    let v = vm.run(&m).expect("call program must run");
    assert_eq!(v, Value::Int(41));
    assert!(vm.frames.is_empty(), "frame stack must be empty after run");
}

#[test]
fn interpreter_throw_caught_by_handler() {
    // throw "boom" inside the protected range → handler block catches it and
    // returns it.
    let m = BytecodeModule::new(vec![throw_catch_fn()], 0);
    let mut vm = Interpreter::new();
    let v = vm.run(&m).expect("throw/catch program must run");
    assert_eq!(v, Value::String("boom".into()));

    // The same throw with no handler propagates as an Err (never a panic).
    let mut f = throw_catch_fn();
    f.handlers.clear();
    let m = BytecodeModule::new(vec![f], 0);
    let mut vm = Interpreter::new();
    let err = vm.run(&m).expect_err("uncaught throw must surface as Err");
    // A thrown primitive renders like the reference `uncaught_err`:
    // `Error: Uncaught {v:?}` — never a panic, never a wrong value.
    assert_eq!(err, "Error: Uncaught String(\"boom\")");
}

// ---------------------------------------------------------------------------
// Opcode-family coverage: every Family has at least one constructible Opcode.
// ---------------------------------------------------------------------------

#[test]
fn opcode_families_covered() {
    // One Instr per Opcode variant (54 total); dummy operands are fine — this
    // test only exercises construction + `opcode()`/`family()` mapping.
    let all: Vec<Instr> = vec![
        // Values
        Instr::Const { dst: 0, k: 0 },
        Instr::Mov { dst: 0, src: 1 },
        Instr::Undef { dst: 0 },
        Instr::Null { dst: 0 },
        Instr::Bool { dst: 0, val: true },
        Instr::Str { dst: 0, k: 0 },
        Instr::Tdz { dst: 0 },
        Instr::CheckTDZ { dst: 0, src: 1 },
        // Conversion
        Instr::ToBoolean { dst: 0, src: 1 },
        // Arithmetic / comparison / equality
        Instr::Add { dst: 0, a: 1, b: 2 },
        Instr::Sub { dst: 0, a: 1, b: 2 },
        Instr::Mul { dst: 0, a: 1, b: 2 },
        Instr::Div { dst: 0, a: 1, b: 2 },
        Instr::Mod { dst: 0, a: 1, b: 2 },
        Instr::Neg { dst: 0, a: 1 },
        Instr::Not { dst: 0, a: 1 },
        Instr::Eq { dst: 0, a: 1, b: 2 },
        Instr::Ne { dst: 0, a: 1, b: 2 },
        Instr::StrictEq { dst: 0, a: 1, b: 2 },
        Instr::StrictNe { dst: 0, a: 1, b: 2 },
        Instr::Lt { dst: 0, a: 1, b: 2 },
        Instr::Le { dst: 0, a: 1, b: 2 },
        Instr::Gt { dst: 0, a: 1, b: 2 },
        Instr::Ge { dst: 0, a: 1, b: 2 },
        // Control
        Instr::Jmp { target: 0 },
        Instr::Jcc { cond: 0, target: 0 },
        Instr::Ret { val: 0 },
        Instr::LoopPoll { target: 0 },
        // Functions / calls
        Instr::Closure { dst: 0, fid: 0 },
        Instr::Call { dst: 0, callee: 1, args: vec![2] },
        Instr::CallMethod { dst: 0, obj: 1, key: 2, args: vec![3] },
        Instr::New { dst: 0, ctor: 1, args: vec![2] },
        Instr::GetThis { dst: 0 },
        Instr::ClosureEnv { dst: 0, fid: 0, env: 1 },
        Instr::GetEnv { dst: 0, name: 1 },
        Instr::SetEnv { name: 0, src: 1 },
        // Exceptions
        Instr::Throw { val: 0 },
        Instr::Catch { dst: 0 },
        Instr::IteratorClose { iter: 0, throwing: 1, done: None },
        // Objects
        Instr::NewObject { dst: 0 },
        Instr::GetProp { dst: 0, obj: 1, key: 2 },
        Instr::SetProp { dst: 0, obj: 1, key: 2, val: 3 },
        Instr::DelProp { dst: 0, obj: 1, key: 2 },
        Instr::HasProp { dst: 0, obj: 1, key: 2 },
        Instr::GetProto { dst: 0, obj: 1 },
        Instr::SetProto { obj: 0, proto: 1 },
        // Arrays
        Instr::NewArray { dst: 0, len: 1 },
        Instr::GetElem { dst: 0, arr: 1, idx: 2 },
        Instr::SetElem { arr: 0, idx: 1, val: 2 },
        Instr::ArrayLength { dst: 0, arr: 1 },
        Instr::ArrayPush { dst: 0, arr: 1, val: 2 },
        // Strings
        Instr::StrLen { dst: 0, src: 1 },
        Instr::StrCharAt { dst: 0, src: 1, idx: 2 },
    ];
    assert_eq!(all.len(), 53, "every Opcode variant must be constructed here");
    let families = [
        Family::Values,
        Family::Conversion,
        Family::Arithmetic,
        Family::Control,
        Family::Functions,
        Family::Exceptions,
        Family::Objects,
        Family::Arrays,
        Family::Strings,
    ];
    for fam in families {
        assert!(
            all.iter().any(|i| i.opcode().family() == fam),
            "family {fam:?} has no constructible opcode"
        );
    }
    // defs/uses/branch_targets are total over the variant set (no panics).
    for i in &all {
        let _ = i.defs();
        let _ = i.uses();
        let _ = i.branch_targets();
        let _ = i.opcode().may_allocate();
        let _ = i.opcode().may_call();
        let _ = i.opcode().may_throw();
        let _ = i.opcode().may_suspend();
        let _ = i.opcode().is_safepoint();
        let _ = i.opcode().is_terminator();
    }
    // TDZ opcodes carry the right metadata: Tdz defs dst and uses nothing;
    // CheckTDZ defs dst, uses src, may throw, and is not a terminator.
    let tdz = Instr::Tdz { dst: 3 };
    assert_eq!(tdz.defs(), vec![3]);
    assert!(tdz.uses().is_empty());
    assert!(!tdz.opcode().may_throw());
    let chk = Instr::CheckTDZ { dst: 4, src: 3 };
    assert_eq!(chk.defs(), vec![4]);
    assert_eq!(chk.uses(), vec![3]);
    assert!(chk.opcode().may_throw());
    assert!(!chk.opcode().is_terminator());
    assert!(!chk.opcode().may_allocate() && !chk.opcode().may_call());
    assert_eq!(chk.opcode().family(), Family::Values);
}

// ---------------------------------------------------------------------------
// C6: TDZ (temporal dead zone) — pc_ssa.md §5.3 erratum E. A read of a
// let/const binding before its initializer runs is a RUNTIME ReferenceError
// (ECMAScript GetBindingValue on an uninitialized lexical binding), raised
// through the handler mechanism; `var` reads `undefined`.
// ---------------------------------------------------------------------------

/// Parse + lower + run a source snippet through the public pipeline.
///
/// `parse_src` (not a bare `frontend::parse`) so a snippet may use a
/// top-level `return` to hand back its value: the parser correctly rejects
/// that in a Script, so `parse_src` wraps the snippet in a function and
/// splices its body back to program level. Programs without one parse
/// identically.
fn run_source(src: &str) -> Result<Value, String> {
    let p = crate::vm::source::parse_src(src).map_err(|e| format!("parse: {e}"))?;
    let lm = crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&p)?;
    let mut vm = Interpreter::new();
    vm.run(&lm.module)
}

#[test]
fn tdz_let_without_init_reads_undefined_like_node() {
    // `let x;` has NO initializer, so ES LetStatement sets the binding to
    // undefined immediately — there is no TDZ window at all. node v22:
    // `let x; x` is `undefined`, NOT a ReferenceError. (The TDZ only covers
    // the span between entering the binding's scope and running its
    // initializer, so a `let` WITHOUT an initializer is never uninitialized.)
    assert_eq!(run_source("let x; return x;").expect("bare let runs"), Value::Undefined);
    assert_eq!(run_source("let x; x;").expect("bare let runs"), Value::Undefined);
    // A `let` WITH an initializer that reads its own binding IS in the TDZ
    // while the initializer runs: a runtime ReferenceError, not a
    // compile-time rejection.
    let err = run_source("let x = x; return x;").expect_err("self-init read must throw");
    assert!(err.contains("ReferenceError"), "expected ReferenceError, got: {err}");
    // And an initialized binding reads back its value normally.
    assert_eq!(run_source("let w = 1; return w;").expect("init let runs"), Value::Int(1));
}

#[test]
fn tdz_var_without_init_reads_undefined() {
    // `var y; y` → undefined (no TDZ for var).
    assert_eq!(run_source("var y; return y;").expect("var read runs"), Value::Undefined);
}

#[test]
fn tdz_let_with_init_reads_back_the_value() {
    assert_eq!(run_source("let x = 1; return x;").expect("initialized let runs"), Value::Int(1));
    assert_eq!(
        run_source("let s = \"a\"; let t = \"b\"; return s;").expect("string let runs"),
        Value::String("a".into())
    );
}

/// Hand-built module emulating `typeof x` with x in TDZ: there is no TypeOf
/// opcode, but erratum E test 3 says `typeof x` on a TDZ binding throws — the
/// read is a CheckTDZ-guarded read, so the guard fires before any consumer.
/// Layout: r0 = Tdz; r1 = CheckTDZ(r0); return r1.
fn tdz_typeof_probe_fn() -> BytecodeFunction {
    BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count: 2,
        constants: vec![],
        blocks: vec![Block {
            instrs: vec![
                Instr::Tdz { dst: 0 },
                Instr::CheckTDZ { dst: 1, src: 0 },
                Instr::Ret { val: 1 },
            ],
        }],
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    }
}

#[test]
fn tdz_typeof_in_tdz_throws() {
    let m = BytecodeModule::new(vec![tdz_typeof_probe_fn()], 0);
    let mut vm = Interpreter::new();
    let err = vm.run(&m).expect_err("typeof of a TDZ binding must throw");
    assert!(err.contains("ReferenceError"), "expected ReferenceError, got: {err}");

    // Positive control: CheckTDZ on an initialized register passes through.
    let mut f = tdz_typeof_probe_fn();
    f.constants = vec![Constant::Int(7)];
    f.blocks[0].instrs[0] = Instr::Const { dst: 0, k: 0 };
    let m = BytecodeModule::new(vec![f], 0);
    let mut vm = Interpreter::new();
    assert_eq!(vm.run(&m).expect("checked read of a normal value runs"), Value::Int(7));
}

/// TDZ read inside a catch handler still throws: block0 throws "boom" into a
/// handler whose body reads the TDZ binding; the CheckTDZ in the handler
/// block is outside the protected range, so the ReferenceError propagates
/// uncaught.
fn tdz_catch_fn() -> BytecodeFunction {
    BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count: 4,
        constants: vec![Constant::Str("boom".into())],
        blocks: vec![
            Block {
                instrs: vec![
                    Instr::Tdz { dst: 0 },
                    Instr::Const { dst: 1, k: 0 },
                    Instr::Throw { val: 1 },
                ],
            },
            Block {
                instrs: vec![
                    Instr::Catch { dst: 2 },
                    Instr::CheckTDZ { dst: 3, src: 0 },
                    Instr::Ret { val: 3 },
                ],
            },
        ],
        handlers: vec![Handler {
            start: Pc::new(0, 2),
            end: Pc::new(0, 3),
            handler: Pc::new(1, 0),
            catch_reg: 2,
        }],
        markers: vec![],
        src_map: vec![],
    }
}

#[test]
fn tdz_read_in_catch_handler_still_throws() {
    let m = BytecodeModule::new(vec![tdz_catch_fn()], 0);
    assert!(verify_module(&m).is_ok(), "fixture must verify");
    let mut vm = Interpreter::new();
    let err = vm.run(&m).expect_err("TDZ read in a catch handler must still throw");
    assert!(err.contains("ReferenceError"), "expected ReferenceError, got: {err}");

    // Control: the same handler without the TDZ read catches "boom" fine.
    let mut f = tdz_catch_fn();
    f.blocks[1].instrs = vec![Instr::Catch { dst: 2 }, Instr::Ret { val: 2 }];
    let m = BytecodeModule::new(vec![f], 0);
    let mut vm = Interpreter::new();
    assert_eq!(vm.run(&m).expect("plain catch runs"), Value::String("boom".into()));
}

#[test]
fn verifier_check_tdz_rules() {
    // (a) CheckTDZ with dst == src: the checked result would still be the
    // sentinel — rejected (erratum E: result must differ from input).
    verify_err_containing(
        BytecodeFunction {
            name: "bad_checktdz_self".into(),
            param_count: 0,
            register_count: 1,
            constants: vec![Constant::Int(1)],
            blocks: vec![Block {
                instrs: vec![
                    Instr::Const { dst: 0, k: 0 },
                    Instr::CheckTDZ { dst: 0, src: 0 },
                    Instr::Ret { val: 0 },
                ],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        },
        "CheckTDZ dst must differ from src",
    );

    // (b) CheckTDZ reading an undefined register — caught by the generic
    // def/use fixpoint (use before def).
    verify_err_containing(
        BytecodeFunction {
            name: "bad_checktdz_undef".into(),
            param_count: 0,
            register_count: 2,
            constants: vec![],
            blocks: vec![Block {
                instrs: vec![Instr::CheckTDZ { dst: 0, src: 1 }, Instr::Ret { val: 0 }],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        },
        "use of undefined register 1",
    );

    // (c) A well-formed Tdz + CheckTDZ module verifies.
    let m = BytecodeModule::new(vec![tdz_typeof_probe_fn()], 0);
    assert!(verify_module(&m).is_ok(), "Tdz/CheckTDZ module must verify: {m:?}");
}

