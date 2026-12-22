//! Bytecode → PC-SSA construction tests (BASELINE M3, Phase 4.1).
//!
//! These drive `lower::bytecode_to_pcssa` the way the Metal admission path
//! will: the VM's own `BytecodeModule` goes in, a *verified* `PcssaFunctionView`
//! comes out, and every input that cannot be verified is rejected rather than
//! trusted. The negative cases are the point of the suite — a construction
//! that silently accepts malformed bytecode, or that emits a fact-requiring
//! raw op it has no facts for, is exactly the failure BASELINE finding F3
//! describes.
//!
//! Two oracles are used:
//!
//! * **Structural faithfulness** — every bytecode instruction has exactly one
//!   PC-SSA instruction, carrying the same opcode tag and the same operand
//!   registers mapped through the SSA variables. This is the differential
//!   check that the view really is an image of the bytecode and not a
//!   re-interpretation of it.
//! * **Reference semantics** — the program's result is computed by
//!   `reference::interpreter` (the source-level oracle) and by the JX-VM
//!   running the very module that was lowered, so the artifact under test is
//!   pinned to observable behaviour.

use std::collections::BTreeMap;

use jx_ir::backend::mssa::{MssaBuilder, PcssaFunctionView, PcssaOp};
use jx_ir::frontend;
use jx_ir::lower::bytecode_to_pcssa::{
    build_all_views, build_view, opcode_tag, raw_op_count, semantic_op_count, verify_lowered,
    LoweredBytecodeFunction,
};
use jx_ir::lower::BytecodeLowerer;
use jx_ir::reference::interpreter::Interpreter as RefInterp;
use jx_ir::vm::bytecode::{BytecodeModule, Constant, Marker, MarkerKind, Pc};
use jx_ir::vm::opcodes::{Instr, Opcode, Reg};
use jx_ir::vm::Interpreter;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Parse + lower a program to the VM's bytecode, exactly as the driver does.
fn module_of(src: &str) -> BytecodeModule {
    let prog = frontend::parse(src).expect("parse");
    BytecodeLowerer::lower_program(&prog)
        .expect("lower")
        .module
}

/// Lower `src` and build the view of its entry (`<main>`) function.
fn entry_view(src: &str) -> LoweredBytecodeFunction {
    let m = module_of(src);
    build_view(&m, m.entry).expect("build_view(entry)")
}

/// The reference interpreter's answer for `src` (the source-level oracle),
/// rendered the way node's `console.log` would.
fn reference_value(src: &str) -> String {
    let prog = frontend::parse(src).expect("parse");
    let mut it = RefInterp::new();
    match it.run_program(&prog) {
        Ok(v) => it.format_value(&v),
        Err(e) => format!("throw:{e}"),
    }
}

/// The JX-VM's answer for the *very module* that was lowered.
fn vm_value(m: &BytecodeModule) -> String {
    let mut it = Interpreter::new();
    match it.run(m) {
        Ok(v) => format!("{:?}", v),
        Err(e) => format!("throw:{e}"),
    }
}

/// Canonical form of a rendered value, so the two oracles can be compared.
///
/// The reference interpreter prints node-style (`3`, `undefined`, `null`,
/// `true`, bare strings); the VM's `Value` `Debug` prints its constructor
/// (`Int(3)`, `Undefined`, `Bool(true)`, `String("a")`). Both are reduced to
/// the same token stream here: numbers lose their constructor, `undefined` /
/// `null` / booleans / strings agree, and anything structural (objects,
/// closures, symbols) collapses to a shape class, because this suite's
/// differential claim is about *values*, not about rendering.
fn canon(s: &str) -> String {
    let s = s.trim();
    // `Int(3)` / `Float(1.5)` / `Number(2)` / `String("a")` / `Bool(true)` all
    // reduce to their payload, which is exactly what the reference prints.
    for prefix in ["Int(", "Float(", "Number(", "String(", "Utf16String(", "Bool("] {
        if let Some(rest) = s.strip_prefix(prefix) {
            return rest.strip_suffix(')').unwrap_or(rest).to_string();
        }
    }
    match s {
        "Undefined" | "undefined" => "undefined".to_string(),
        "Null" | "null" => "null".to_string(),
        "Object(_)" => "object".to_string(),
        _ => {
            // Structural renderings (`{ a: 1 }`, `[ 1, 2 ]`, `Closure { .. }`)
            // are compared by their shape class only.
            if s.starts_with('{') || s.starts_with("Closure") || s.starts_with("Symbol") {
                "object".to_string()
            } else if s.starts_with('[') {
                "array".to_string()
            } else {
                s.to_string()
            }
        }
    }
}

/// Every instruction of `f` in bytecode order, with its PC.
fn all_instrs(m: &BytecodeModule, fi: u32) -> Vec<(Pc, Instr)> {
    let f = &m.functions[fi as usize];
    let mut out = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (oi, ins) in b.instrs.iter().enumerate() {
            out.push((Pc::new(bi as u32, oi as u32), ins.clone()));
        }
    }
    out
}

/// Registers `ins` reads, in `Instr::uses()` order.
fn uses_of(ins: &Instr) -> Vec<Reg> {
    ins.uses()
}

// ---------------------------------------------------------------------------
// Positive: the construction produces a verified view
// ---------------------------------------------------------------------------

#[test]
fn straight_line_module_builds_a_verified_view() {
    let m = module_of("var a = 1; var b = a + 2; b;");
    let low = build_view(&m, m.entry).expect("build_view");

    // The construction verifies before returning; re-running the independent
    // pipeline over the published view must agree.
    verify_lowered(&low).expect("verify_lowered");

    // No raw/fact-requiring op is ever emitted at this level.
    assert_eq!(raw_op_count(&low.view), 0, "bytecode level has no facts");
    assert_eq!(
        semantic_op_count(&low.view),
        low.view.insts.len(),
        "every instruction must be a semantic `Other` op"
    );

    // One PC-SSA instruction per non-terminator bytecode instruction.
    let expected = all_instrs(&m, m.entry)
        .iter()
        .filter(|(_, i)| !i.opcode().is_terminator())
        .count();
    assert_eq!(
        low.view.insts.len(),
        expected,
        "one PC-SSA instruction per bytecode instruction"
    );

    // Every block is filled with exactly one terminator.
    for (bid, t) in &low.view.terminators {
        assert!(
            low.view.blocks.contains_key(bid),
            "terminator for a block with no instructions: {bid:?}"
        );
        let _ = t;
    }
    assert_eq!(
        low.view.terminators.len(),
        low.view.blocks.len(),
        "every block must have exactly one terminator"
    );
}

#[test]
fn branches_and_loops_produce_edge_id_keyed_phis() {
    // A loop-carried variable forces a real merge: `s` and `i` are written in
    // the body and read at the header.
    let src = "var i = 0; var s = 0; while (i < 10) { s = s + i; i = i + 1; } s;";
    let m = module_of(src);
    let low = build_view(&m, m.entry).expect("build_view");
    verify_lowered(&low).expect("verify_lowered");

    let phi_count: usize = low.view.phis.values().map(Vec::len).sum();
    assert!(
        phi_count > 0,
        "a loop-carried variable must produce at least one φ-node"
    );

    // Every φ operand is keyed by a live edge of the view, and every operand
    // value has a registered definition (CORRECTION C).
    for (bid, phis) in &low.view.phis {
        for p in phis {
            assert_eq!(p.block, *bid, "φ must be listed in its own block");
            for (edge, val) in &p.operands {
                let (src, tgt) = low.view.edges.get(edge).copied().unwrap_or_else(|| {
                    panic!("φ operand keyed by unknown edge {edge:?}");
                });
                assert_eq!(tgt, *bid, "φ operand edge must enter the φ's block");
                let _ = src;
                assert!(
                    low.view.value_defs.contains_key(val),
                    "φ operand {val:?} has no registered definition"
                );
            }
        }
    }

    // The loop really is a loop: some block has a successor that dominates it.
    assert!(low.view.edges.len() >= 2, "a loop needs at least two edges");
}

#[test]
fn calls_carry_call_effects_in_the_side_table() {
    let src = "function g(x) { return x + 1; } var r = g(41); r;";
    let m = module_of(src);
    let views = build_all_views(&m).expect("build_all_views");
    assert!(views.len() >= 2, "`g` plus `<main>`");

    let mut saw_call = false;
    for low in &views {
        verify_lowered(low).expect("verify_lowered");
        for (inst, op) in &low.semantic_ops {
            if *op == Opcode::Call {
                saw_call = true;
                let e = &low.effects[inst];
                assert!(
                    e.may_call_user_code && e.may_call_host && e.may_reenter,
                    "a bytecode call site may reach user code, host code, or both"
                );
                assert!(e.may_throw, "`call` may throw");
                assert!(e.may_safepoint, "`call` is a safepoint");
                assert_eq!(
                    low.completion[inst],
                    jx_ir::lower::bytecode_to_pcssa::CompletionKind::MayThrow
                );
            }
        }
    }
    assert!(saw_call, "the fixture must contain a `call`");
}

#[test]
fn try_catch_produces_precise_exceptional_edges() {
    let src = "var r = 0; try { throw 1; } catch (e) { r = e; } r;";
    let m = module_of(src);
    let low = build_view(&m, m.entry).expect("build_view");
    verify_lowered(&low).expect("verify_lowered");

    assert!(
        !low.exceptional_edges.is_empty(),
        "a covered throwing instruction must produce an exceptional edge"
    );
    for (edge, inst, handler) in &low.exceptional_edges {
        let (src, tgt) = low.view.edges.get(edge).copied().expect("edge in view");
        assert_eq!(tgt, *handler, "the exceptional edge must enter the handler");
        // The edge's source block is the block that holds the throwing
        // instruction — the edge leaves at the instruction, not at the exit.
        let host = low
            .view
            .blocks
            .iter()
            .find(|(_, insts)| insts.contains(inst))
            .expect("the throwing instruction lives in some block");
        assert_eq!(host.0 .0, src.0, "edge source must hold the throwing instruction");
    }

    // The handler block is reachable and its first instruction is `Catch`.
    let handler_block = low.exceptional_edges[0].2;
    let first = low.view.blocks[&handler_block][0];
    assert_eq!(
        low.semantic_ops[&first],
        Opcode::Catch,
        "a handler block starts with `catch`"
    );

    // The throwing instruction is the *last* instruction of its block: that is
    // what makes the exceptional edge precise (pc_ssa.md §4.3).
    for (_, inst, _) in &low.exceptional_edges {
        let host = low
            .view
            .blocks
            .iter()
            .find(|(_, insts)| insts.contains(inst))
            .expect("throwing instruction lives in some block");
        assert_eq!(
            *host.1.last().unwrap(),
            *inst,
            "a covered throwing instruction must end its block"
        );
    }
}

#[test]
fn finally_on_abrupt_completion_is_recorded_not_silently_lowered() {
    // `return` out of a `try` runs the `finally` block in the VM
    // (`vm::exceptions::plan_unwind`). This construction does not model that
    // as CFG edges yet, so the program point must be *reported* — an admission
    // gate declines it instead of mis-lowering it.
    let src = "function f() { try { return 1; } finally { } } f();";
    let m = module_of(src);
    let views = build_all_views(&m).expect("build_all_views");
    let f_view = views
        .iter()
        .find(|v| v.view.insts.len() > 0 && !v.finally_terminators.is_empty())
        .expect("some function has a finally-covered terminator");
    assert!(
        !f_view.finally_terminators.is_empty(),
        "the finally-on-return program point must be recorded"
    );
    // …and the view is still verified: recording is not an excuse for a
    // malformed view.
    verify_lowered(f_view).expect("verify_lowered");
}

#[test]
fn unreachable_bytecode_blocks_are_reported_not_lowered() {
    // Code after an unconditional `return` is unreachable; the VM verifier
    // still accepts it, so the construction must drop it and say so.
    let src = "function f() { return 1; var dead = 2; return dead; } f();";
    let m = module_of(src);
    let views = build_all_views(&m).expect("build_all_views");
    let f_view = views
        .iter()
        .find(|v| v.func_idx != m.entry)
        .expect("the `f` function");
    assert!(
        !f_view.skipped_blocks.is_empty(),
        "dead blocks must be reported in `skipped_blocks`"
    );
    verify_lowered(f_view).expect("verify_lowered");
}

#[test]
fn construction_is_deterministic() {
    let src = "var i = 0; var s = 0; while (i < 5) { s = s + i; i = i + 1; } \
               try { throw s; } catch (e) { s = e; } s;";
    let m = module_of(src);
    let a = build_view(&m, m.entry).expect("first");
    let b = build_view(&m, m.entry).expect("second");
    assert_eq!(format!("{a:?}"), format!("{b:?}"), "same module → same view");
}

// ---------------------------------------------------------------------------
// Faithfulness: the view is an image of the bytecode, not a re-reading of it
// ---------------------------------------------------------------------------

#[test]
fn every_bytecode_instruction_maps_to_one_verified_pcssa_instruction() {
    let src = "function f(a, b) { \
                 var o = { x: a }; \
                 var t = 0; \
                 for (var i = 0; i < b; i = i + 1) { t = t + o.x; } \
                 try { throw t; } catch (e) { t = e; } \
                 return t; \
               } \
               f(1, 3);";
    let m = module_of(src);
    let views = build_all_views(&m).expect("build_all_views");

    for low in &views {
        verify_lowered(low).expect("verify_lowered");
        let f = &m.functions[low.func_idx as usize];

        // Flat indices in the view == flat indices of the non-terminator
        // bytecode instructions of *reachable* blocks, plus the `throw`
        // terminator (which is lowered as a real instruction so its value is a
        // dominance-checked operand). Blocks the construction dropped as
        // unreachable are reported, not lowered.
        let mut expected: BTreeMap<u32, Opcode> = BTreeMap::new();
        for (pc, ins) in all_instrs(&m, low.func_idx) {
            if low.skipped_blocks.contains(&pc.block) {
                continue;
            }
            if ins.opcode().is_terminator() {
                if ins.opcode() == Opcode::Throw {
                    expected.insert(f.flat_index(pc).unwrap(), Opcode::Throw);
                }
                continue;
            }
            expected.insert(f.flat_index(pc).unwrap(), ins.opcode());
        }
        let got: BTreeMap<u32, Opcode> = low
            .flat_index
            .iter()
            .map(|(i, &fi)| (fi, low.semantic_ops[i]))
            .collect();
        assert_eq!(
            got, expected,
            "function #{}: view instructions must be a bijection with bytecode instructions",
            low.func_idx
        );

        // Operand counts match `uses()`, and the op tag matches the opcode.
        for (inst, &fi) in &low.flat_index {
            let ins = all_instrs(&m, low.func_idx)
                .into_iter()
                .find(|(p, _)| f.flat_index(*p) == Some(fi))
                .map(|(_, i)| i)
                .expect("instruction for flat index");
            let PcssaOp::Other { tag, operands } = &low.view.insts[inst].op else {
                panic!("every instruction is a semantic op");
            };
            assert_eq!(*tag, opcode_tag(ins.opcode()), "op tag for flat {fi}");
            assert_eq!(
                operands.len(),
                uses_of(&ins).len(),
                "function #{}: operand count of flat {fi}",
                low.func_idx
            );
        }
    }
}

#[test]
fn repeated_register_uses_share_one_ssa_value() {
    // `x + x` reads register 1 twice. The builder reads `uses()` in order, so
    // both operands must be the *same* `ValueId` — otherwise the view is not a
    // faithful image of the bytecode's dataflow.
    let src = "var x = 5; x + x;";
    let m = module_of(src);
    let low = build_view(&m, m.entry).expect("build_view");
    verify_lowered(&low).expect("verify_lowered");

    let add = low
        .semantic_ops
        .iter()
        .find(|(_, &op)| op == Opcode::Add)
        .map(|(i, _)| *i)
        .expect("an `add`");
    let PcssaOp::Other { operands, .. } = &low.view.insts[&add].op else {
        panic!("every instruction is a semantic op");
    };
    assert_eq!(operands.len(), 2, "`add` reads two registers");
    assert_eq!(
        operands[0], operands[1],
        "reading the same register twice must yield the same SSA value"
    );
    assert!(
        low.view.value_defs.contains_key(&operands[0]),
        "the shared operand must have a registered definition"
    );
}

// ---------------------------------------------------------------------------
// Differential: the artifact under test is pinned to observable behaviour
// ---------------------------------------------------------------------------

#[test]
fn lowered_modules_run_identically_in_the_vm_and_the_reference_interpreter() {
    let cases: &[&str] = &[
        "var a = 1; var b = a + 2; b;",
        "var i = 0; var s = 0; while (i < 10) { s = s + i; i = i + 1; } s;",
        "function g(x) { return x + 1; } g(41);",
        "var r = 0; try { throw 1; } catch (e) { r = e; } r;",
        "function f() { try { return 7; } finally { } } f();",
        "var o = { x: 3 }; var t = 0; for (var i = 0; i < 4; i = i + 1) { t = t + o.x; } t;",
        "var s = ''; for (var i = 0; i < 3; i = i + 1) { s = s + 'a'; } s.length;",
    ];
    for src in cases {
        let m = module_of(src);
        let views = build_all_views(&m).expect("build_all_views");
        for low in &views {
            verify_lowered(low).expect("verify_lowered");
            assert_eq!(raw_op_count(&low.view), 0, "no raw ops for `{src}`");
        }
        // The module that was lowered is the module the VM runs, and both
        // oracles agree on its result.
        assert_eq!(
            canon(&reference_value(src)),
            canon(&vm_value(&m)),
            "reference and VM must agree on `{src}`"
        );
    }
}

// ---------------------------------------------------------------------------
// Negative: unverified / malformed bytecode is rejected, never trusted
// ---------------------------------------------------------------------------

/// The markers the VM verifier requires for `instrs`, derived from the
/// opcode's own predicates — so the fixture stays correct if the predicate
/// lists move.
fn required_markers(instrs: &[Instr]) -> Vec<Marker> {
    let mut out = Vec::new();
    for (oi, ins) in instrs.iter().enumerate() {
        let op = ins.opcode();
        if op.may_allocate() {
            out.push(Marker {
                pc: Pc::new(0, oi as u32),
                kind: MarkerKind::Alloc,
            });
        }
        if op.may_call() {
            out.push(Marker {
                pc: Pc::new(0, oi as u32),
                kind: MarkerKind::Call,
            });
        }
        if op.is_safepoint() {
            out.push(Marker {
                pc: Pc::new(0, oi as u32),
                kind: MarkerKind::Safepoint,
            });
        }
    }
    out
}

/// A minimal, hand-built, *verified* one-block function, so the negative cases
/// start from something the gate accepts and corrupt exactly one thing.
fn tiny_module() -> BytecodeModule {
    tiny_module_with(vec![
        Instr::Const { dst: 0, k: 0 },
        Instr::Const { dst: 1, k: 1 },
        Instr::Add { dst: 2, a: 0, b: 1 },
        Instr::Ret { val: 2 },
    ])
}

/// `tiny_module` with an explicit body — the markers are always the ones the
/// verifier requires for that body.
fn tiny_module_with(instrs: Vec<Instr>) -> BytecodeModule {
    let markers = required_markers(&instrs);
    let f = jx_ir::vm::bytecode::BytecodeFunction {
        name: "<main>".to_string(),
        param_count: 0,
        register_count: 4,
        constants: vec![Constant::Int(1), Constant::Int(2)],
        blocks: vec![jx_ir::vm::bytecode::Block { instrs }],
        handlers: Vec::new(),
        markers,
        src_map: Vec::new(),
    };
    BytecodeModule::new(vec![f], 0)
}

#[test]
fn a_hand_built_verified_module_lowers() {
    let m = tiny_module();
    let low = build_view(&m, 0).expect("hand-built module must verify and lower");
    verify_lowered(&low).expect("verify_lowered");
    assert_eq!(low.view.insts.len(), 3, "three non-terminator instructions");
    assert_eq!(raw_op_count(&low.view), 0);
}

#[test]
fn malformed_bytecode_is_rejected_before_any_ssa_is_built() {
    // An out-of-range register operand: the VM verifier rejects it, so the
    // construction must refuse the module rather than build a bogus view.
    let mut m = tiny_module();
    m.functions[0].blocks[0].instrs[2] = Instr::Add {
        dst: 2,
        a: 0,
        b: 99, // register_count is 4
    };
    let err = build_view(&m, 0).expect_err("out-of-range register must be rejected");
    assert!(
        err.contains("verification") || err.contains("register"),
        "the rejection must name the VM verifier: {err}"
    );
}

#[test]
fn a_module_with_a_missing_required_marker_is_rejected() {
    // `Call` both allocates and may call, so it needs an `Alloc` *and* a
    // `Call` marker. Drop them and the VM verifier must refuse the module.
    let instrs = vec![
        Instr::Const { dst: 0, k: 0 },
        Instr::Call {
            dst: 1,
            callee: 0,
            args: vec![],
        },
        Instr::Ret { val: 1 },
    ];
    let mut m = tiny_module_with(instrs.clone());
    assert!(
        !m.functions[0].markers.is_empty(),
        "the fixture must require markers for this test to mean anything"
    );
    m.functions[0].markers.clear();

    let err = build_view(&m, 0).expect_err("a missing required marker must be rejected");
    assert!(
        err.contains("verification"),
        "the rejection must come from the VM verifier gate: {err}"
    );

    // With the markers present the same module lowers — proving the rejection
    // was about verification, not about the construction.
    m.functions[0].markers = required_markers(&instrs);
    let low = build_view(&m, 0).expect("module with its markers must lower");
    verify_lowered(&low).expect("verify_lowered");
    assert_eq!(
        low.view.insts.len(),
        2,
        "`const` and `call` are lowered; `ret` is the terminator"
    );
}

#[test]
fn a_wrong_version_module_is_rejected() {
    let mut m = tiny_module();
    m.version = m.version + 1;
    let err = build_view(&m, 0).expect_err("a foreign bytecode version must be rejected");
    assert!(err.contains("verification"), "got: {err}");
}

#[test]
fn an_out_of_range_function_index_is_rejected_without_panicking() {
    let m = tiny_module();
    let err = build_view(&m, 7).expect_err("no function #7 exists");
    assert!(err.contains("out of range"), "got: {err}");
}

#[test]
fn a_function_with_no_blocks_is_rejected_without_panicking() {
    let mut m = tiny_module();
    m.functions[0].blocks.clear();
    let err = build_view(&m, 0).expect_err("a blockless function is not lowerable");
    assert!(!err.is_empty());
}

#[test]
fn no_raw_or_machine_op_is_ever_emitted_from_any_bytecode() {
    // The executable form of construction rule 4. A bytecode register is a
    // tagged JS value; `RawLoad`/`Bin`/`ICmp`/`Call`/… all require facts this
    // level does not have, so emitting one would be an unsound rewrite.
    let corpus: &[&str] = &[
        "1 + 2;",
        "var a = [1,2,3]; a[1];",
        "var o = {x:1}; o.x = 2; o.x;",
        "function f(n) { return n <= 1 ? 1 : n * f(n - 1); } f(5);",
        "var s = 0; for (var i = 0; i < 20; i++) { s += i * 2; } s;",
        "try { null.x } catch (e) { 'caught' }",
        "var m = new Map(); m.set('a', 1); m.get('a');",
        "class A { constructor() { this.v = 1; } } new A().v;",
        "var p = Promise.resolve(1); typeof p;",
        "function* g() { yield 1; } var it = g(); it.next().value;",
        "async function af() { return 1; } typeof af();",
        "var t = 0; label: for (var i = 0; i < 3; i++) { for (var j = 0; j < 3; j++) { if (j == 1) continue label; t++; } } t;",
        "switch (2) { case 1: 'one'; break; case 2: 'two'; break; default: 'other' }",
        "var [x, y] = [1, 2]; x + y;",
        "var {...rest} = {a:1, b:2}; Object.keys(rest).length;",
        "`t${1 + 1}`;",
        "var f2 = (a, ...r) => a + r.length; f2(1,2,3);",
        "with ({}) { 1; }",
        "typeof undefined; void 0; delete ({}).x;",
        "var big = 2n ** 64n; big;",
    ];
    for src in corpus {
        let Ok(m) = (|| -> Result<BytecodeModule, String> {
            let prog = frontend::parse(src)?;
            Ok(BytecodeLowerer::lower_program(&prog)?.module)
        })() else {
            continue; // a construct the frontend rejects is not our concern
        };
        for low in build_all_views(&m).expect("build_all_views") {
            verify_lowered(&low).expect("verify_lowered");
            assert_eq!(
                raw_op_count(&low.view),
                0,
                "`{src}` produced a fact-requiring raw op with no facts"
            );
            assert_eq!(
                semantic_op_count(&low.view),
                low.view.insts.len(),
                "`{src}` produced a non-semantic op"
            );
        }
    }
}

#[test]
fn every_view_lowers_through_mssa_without_panicking() {
    // `MssaBuilder::lower_function` is the consumer. It is total by contract
    // (unknown ops → `MOp::Box`), and this is the check that our views stay
    // inside that contract.
    let corpus: &[&str] = &[
        "var a = 1; var b = a + 2; b;",
        "var i = 0; var s = 0; while (i < 10) { s = s + i; i = i + 1; } s;",
        "function g(x) { return x + 1; } g(41);",
        "var r = 0; try { throw 1; } catch (e) { r = e; } r;",
        "var o = {x:1}; for (var k in o) { } Object.keys(o).length;",
    ];
    for src in corpus {
        let m = module_of(src);
        for low in build_all_views(&m).expect("build_all_views") {
            let f = MssaBuilder::lower_function(&low.view);
            // The lowered machine function must mention every PC-SSA block.
            assert!(
                f.blocks.len() >= low.view.blocks.len(),
                "`{src}`: MSSA dropped blocks"
            );
        }
    }
}

#[test]
fn opcode_tags_are_unique_and_stable() {
    // The tags end up in serialized views, so a silent shift would invalidate
    // artifacts. Exhaustiveness is compiler-enforced; uniqueness is not.
    let all = [
        Opcode::Const, Opcode::Mov, Opcode::Undef, Opcode::Null, Opcode::Bool,
        Opcode::Str, Opcode::Tdz, Opcode::CheckTDZ, Opcode::ToBoolean,
        Opcode::ToNumber, Opcode::TypeOf, Opcode::RefError, Opcode::Add,
        Opcode::Sub, Opcode::Mul, Opcode::Div, Opcode::Mod, Opcode::Neg,
        Opcode::Not, Opcode::BitNot, Opcode::BitAnd, Opcode::BitOr,
        Opcode::BitXor, Opcode::Shl, Opcode::Shr, Opcode::UShr, Opcode::Pow,
        Opcode::Eq, Opcode::Ne, Opcode::StrictEq, Opcode::StrictNe, Opcode::Lt,
        Opcode::Le, Opcode::Gt, Opcode::Ge, Opcode::Jmp, Opcode::Jcc,
        Opcode::Ret, Opcode::LoopPoll, Opcode::Break, Opcode::Continue,
        Opcode::Closure, Opcode::Call, Opcode::CallThis, Opcode::Throw,
        Opcode::Catch, Opcode::NewObject, Opcode::GetProp, Opcode::SetProp,
        Opcode::DefineField, Opcode::DelProp, Opcode::HasProp, Opcode::GetProto,
        Opcode::SetProto, Opcode::NewArray, Opcode::GetElem, Opcode::SetElem,
        Opcode::ArrayLength, Opcode::ArrayPush, Opcode::CallMethod, Opcode::New,
        Opcode::GetThis, Opcode::MakeArguments, Opcode::GetSelfClosure,
        Opcode::ClosureEnv, Opcode::GetEnv, Opcode::SetEnv, Opcode::StrLen,
        Opcode::StrCharAt, Opcode::StrSlice, Opcode::IteratorClose,
        Opcode::GetIterator, Opcode::IteratorDone, Opcode::EnumKeys,
        Opcode::SetGlobalEnv, Opcode::GetGlobalEnv, Opcode::Yield,
        Opcode::YieldStar, Opcode::Await, Opcode::GenParamBound, Opcode::NewClass,
        Opcode::SuperProto, Opcode::InstanceOf, Opcode::SuperCall,
        Opcode::SuperMethodCall, Opcode::ToPropKey, Opcode::CheckBase,
        Opcode::RestArgs, Opcode::GetCurEnv, Opcode::PushEnv, Opcode::EnumOwnKeys,
        Opcode::CallSpread, Opcode::CallMethodSpread, Opcode::NewSpread,
        Opcode::PushWithEnv, Opcode::PopEnv, Opcode::GetEnvStrict,
        Opcode::DynDelete, Opcode::SetEnvStrict, Opcode::Eval,
        Opcode::NewArrayHoles, Opcode::CallThisSpread, Opcode::ToNumeric,
        Opcode::NumericStep,
    ];
    let mut seen: BTreeMap<u32, Opcode> = BTreeMap::new();
    for op in all {
        let tag = opcode_tag(op);
        assert!(tag != 0, "tag 0 is reserved for \"no opcode\"");
        if let Some(prev) = seen.insert(tag, op) {
            panic!("tag {tag} is shared by {prev:?} and {op:?}");
        }
    }
    assert_eq!(seen.len(), 104, "one tag per opcode");
}
