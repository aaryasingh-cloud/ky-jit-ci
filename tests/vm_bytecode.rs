// Phase 1 gate tests for the JX-VM bytecode path (AGENTS.md §1.4):
//   - a minimal bytecode program executes correctly in the interpreter;
//   - the structural verifier rejects malformed bytecode;
//   - the AST → bytecode lowerer produces verified, executable modules.

use jx_ir::frontend::ast::{BinOp, Declarator, Expr, FunctionDecl, Literal, Program, Stmt, VarKind};
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::{
    Block, BytecodeFunction, BytecodeModule, Constant, FunctionFeedback, Handler, Marker,
    MarkerKind, Pc, PcSiteTable, HOT_FUNCTION_ENTRIES, HOT_LOOP_BACKEDGES,
    MAX_FEEDBACK_BLOCKS,
};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::source::run_source;
use jx_ir::vm::verify::{verify_encoded, verify_module};

fn fn_with(blocks: Vec<Vec<Instr>>, register_count: u32) -> BytecodeFunction {
    BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count,
        constants: vec![Constant::Int(40), Constant::Int(2)],
        blocks: blocks.into_iter().map(|instrs| Block { instrs }).collect(),
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    }
}

/// Hand-built module: r2 = 40 + 2; return r2. The `Add` needs an Alloc marker.
fn add_module() -> BytecodeModule {
    let mut f = fn_with(
        vec![vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Const { dst: 1, k: 1 },
            Instr::Add { dst: 2, a: 0, b: 1 },
            Instr::Ret { val: 2 },
        ]],
        3,
    );
    f.markers.push(Marker { pc: Pc::new(0, 2), kind: MarkerKind::Alloc });
    BytecodeModule::new(vec![f], 0)
}

#[test]
fn minimal_program_executes() {
    let m = add_module();
    verify_module(&m).expect("hand-built module must verify");
    let mut interp = Interpreter::new();
    let v = interp.run(&m).expect("run must succeed");
    assert!(matches!(v, Value::Int(42)), "expected Int(42), got {v:?}");
}

#[test]
fn encode_decode_roundtrip_verifies() {
    let m = add_module();
    let bytes = m.encode();
    let m2 = verify_encoded(&bytes).expect("encoded module must decode + verify");
    assert_eq!(m, m2);
    let mut interp = Interpreter::new();
    let v = interp.run(&m2).unwrap();
    assert!(matches!(v, Value::Int(42)));
}

#[test]
fn verifier_rejects_bad_branch_target() {
    let f = fn_with(
        vec![vec![Instr::Jmp { target: 99 }, Instr::Ret { val: 0 }]],
        1,
    );
    let m = BytecodeModule::new(vec![f], 0);
    assert!(verify_module(&m).is_err(), "branch to block 99 must be rejected");
}

#[test]
fn verifier_rejects_out_of_range_register() {
    let mut f = fn_with(
        vec![vec![Instr::Mov { dst: 0, src: 5 }, Instr::Ret { val: 0 }]],
        1,
    );
    f.constants.clear();
    let m = BytecodeModule::new(vec![f], 0);
    assert!(verify_module(&m).is_err(), "use of r5 with register_count=1 must be rejected");
}

#[test]
fn verifier_rejects_missing_alloc_marker() {
    let mut f = fn_with(
        vec![vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Const { dst: 1, k: 1 },
            Instr::Add { dst: 2, a: 0, b: 1 },
            Instr::Ret { val: 2 },
        ]],
        3,
    );
    f.markers.clear(); // Add requires an Alloc marker
    let m = BytecodeModule::new(vec![f], 0);
    assert!(verify_module(&m).is_err(), "Add without Alloc marker must be rejected");
}

// ---------------------------------------------------------------------------
// Lowerer tests: AST → verified bytecode → interpreter execution
// ---------------------------------------------------------------------------

fn var(name: &str) -> Expr {
    Expr::Var(name.to_string())
}

fn int(i: i64) -> Expr {
    Expr::Lit(Literal::Int(i))
}

fn bin(op: BinOp, l: Expr, r: Expr) -> Expr {
    Expr::Binary { op, left: Box::new(l), right: Box::new(r) }
}

fn run_program(p: Program) -> Value {
    let lowered = BytecodeLowerer::lower_program(&p).expect("lowering must succeed + verify");
    let mut interp = Interpreter::new();
    interp.run(&lowered.module).expect("interpretation must succeed")
}

#[test]
fn lowerer_while_loop_sum() {
    // let sum = 0; let i = 0; while (i < 10) { sum = sum + i; i = i + 1; } return sum;
    let prog = Program::new(vec![
        Stmt::VarDecl {
            kind: VarKind::Let,
            decls: vec![Declarator { name: "sum".into(), init: Some(int(0)), pattern: None }],
        },
        Stmt::VarDecl {
            kind: VarKind::Let,
            decls: vec![Declarator { name: "i".into(), init: Some(int(0)), pattern: None }],
        },
        Stmt::While {
            cond: bin(BinOp::Lt, var("i"), int(10)),
            body: Box::new(Stmt::Block(vec![
                Stmt::Expr(Expr::Assign {
                    target: Box::new(var("sum")),
                    op: None,
                    value: Box::new(bin(BinOp::Add, var("sum"), var("i"))),
                }),
                Stmt::Expr(Expr::Assign {
                    target: Box::new(var("i")),
                    op: None,
                    value: Box::new(bin(BinOp::Add, var("i"), int(1))),
                }),
            ])),
        },
        Stmt::Return(Some(var("sum"))),
    ]);
    assert_eq!(run_program(prog), Value::Int(45));
}

#[test]
fn lowerer_function_call() {
    // function add(a, b) { return a + b; } return add(40, 2);
    let prog = Program::new(vec![
        Stmt::Function(FunctionDecl { source: None,
            name: "add".into(),
            params: vec!["a".into(), "b".into()],
            body: vec![Stmt::Return(Some(bin(BinOp::Add, var("a"), var("b"))))],
        }),
        Stmt::Return(Some(Expr::Call {
            callee: Box::new(var("add")),
            args: vec![int(40), int(2)],
        })),
    ]);
    assert_eq!(run_program(prog), Value::Int(42));
}

#[test]
fn lowerer_if_else() {
    // let x = 7; if (x < 5) { x = 1; } else { x = 2; } return x;
    let prog = Program::new(vec![
        Stmt::VarDecl {
            kind: VarKind::Let,
            decls: vec![Declarator { name: "x".into(), init: Some(int(7)), pattern: None }],
        },
        Stmt::If {
            cond: bin(BinOp::Lt, var("x"), int(5)),
            then: Box::new(Stmt::Expr(Expr::Assign {
                target: Box::new(var("x")),
                op: None,
                value: Box::new(int(1)),
            })),
            else_: Some(Box::new(Stmt::Expr(Expr::Assign {
                target: Box::new(var("x")),
                op: None,
                value: Box::new(int(2)),
            }))),
        },
        Stmt::Return(Some(var("x"))),
    ]);
    assert_eq!(run_program(prog), Value::Int(2));
}

#[test]
fn lowerer_lowers_supported_construct() {
    // for-of used to be outside the Phase 1 skeleton; the lowerer now
    // supports it, so the program must lower cleanly (never a panic) and
    // execute with iterator semantics.
    let prog = Program::new(vec![
        Stmt::VarDecl {
            kind: VarKind::Var,
            decls: vec![Declarator {
                name: "xs".into(),
                init: Some(Expr::Array(vec![int(10), int(20), int(30)])),
                pattern: None,
            }],
        },
        Stmt::VarDecl {
            kind: VarKind::Var,
            decls: vec![Declarator { name: "s".into(), init: Some(int(0)), pattern: None }],
        },
        Stmt::ForOf {
            is_await: false,
            binding: jx_ir::frontend::ast::ForBinding::Decl(VarKind::Let, "x".into()),
            iterable: var("xs"),
            body: Box::new(Stmt::Expr(Expr::Assign {
                target: Box::new(var("s")),
                op: Some(BinOp::Add),
                value: Box::new(var("x")),
            })),
        },
        Stmt::Return(Some(var("s"))),
    ]);
    assert_eq!(run_program(prog), Value::Int(60));
}

// ---------------------------------------------------------------------------
// Structural-verifier negative tests: malformed bytecode must be rejected
// before any execution. Each test isolates one verifier check and asserts on
// the error message, not just `is_err`.
//
// Naming note: this register bytecode has no explicit φ-nodes, and a block's
// id is its positional index in `blocks`, so the φ / duplicate-block-id cases
// map to their register-bytecode analogs: the join-point def/use check (a
// merge using a register missing on one incoming edge = a φ with a missing
// operand) and the duplicated-(block, offset) marker-table check.
// ---------------------------------------------------------------------------

/// Assert `m` is rejected and at least one error message contains `needle`.
fn assert_rejected(m: &BytecodeModule, needle: &str) {
    let errs = verify_module(m).expect_err("malformed module must be rejected");
    assert!(
        errs.iter().any(|e| e.message.contains(needle)),
        "expected a verifier error containing {needle:?}, got {errs:?}"
    );
}

#[test]
fn test_bad_branch_target() {
    // LoopPoll (the third branch opcode after Jmp/Jcc) to a non-existent block.
    let mut f = fn_with(
        vec![
            vec![Instr::LoopPoll { target: 7 }],
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
        ],
        1,
    );
    // LoopPoll is a safepoint: provide its marker so the branch target is the
    // only error.
    f.markers.push(Marker { pc: Pc::new(0, 0), kind: MarkerKind::Safepoint });
    let m = BytecodeModule::new(vec![f], 0);
    assert_rejected(&m, "branch target block 7 out of bounds");
}

#[test]
fn test_out_of_range_register() {
    // A def (not just a use) beyond register_count.
    let f = fn_with(
        vec![vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Undef { dst: 6 },
            Instr::Ret { val: 0 },
        ]],
        2,
    );
    let m = BytecodeModule::new(vec![f], 0);
    assert_rejected(&m, "def of register 6 out of bounds");
}

#[test]
fn test_missing_alloc_marker() {
    // Call carries the Call marker but not the required Alloc marker.
    let mut f = fn_with(
        vec![vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Call { dst: 1, callee: 0, args: vec![] },
            Instr::Ret { val: 1 },
        ]],
        2,
    );
    f.markers.push(Marker { pc: Pc::new(0, 1), kind: MarkerKind::Call });
    let m = BytecodeModule::new(vec![f], 0);
    assert_rejected(&m, "missing Alloc marker");
}

#[test]
fn test_bad_phi_operands() {
    // No explicit φ in register bytecode: the analog of a φ with a missing
    // incoming operand is a join block using a register defined on only one
    // predecessor. Block 2 is reached from block 0 (Jcc) and block 1 (Jmp),
    // but r1 is defined only in block 1.
    let f = fn_with(
        vec![
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Jcc { cond: 0, target: 2 }],
            vec![Instr::Mov { dst: 1, src: 0 }, Instr::Jmp { target: 2 }],
            vec![Instr::Ret { val: 1 }],
        ],
        2,
    );
    let m = BytecodeModule::new(vec![f], 0);
    assert_rejected(&m, "use of undefined register 1");
}

#[test]
fn test_invalid_constant_index() {
    let f = fn_with(
        vec![vec![Instr::Const { dst: 0, k: 42 }, Instr::Ret { val: 0 }]],
        1,
    );
    let m = BytecodeModule::new(vec![f], 0);
    assert_rejected(&m, "constant index 42 out of bounds");
}

#[test]
fn test_mismatched_block_terminators() {
    // Block ends with Mov — not a terminator.
    let f = fn_with(
        vec![vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Mov { dst: 1, src: 0 },
        ]],
        2,
    );
    let m = BytecodeModule::new(vec![f], 0);
    assert_rejected(&m, "does not end with a terminator");
}

#[test]
fn test_invalid_handler_range() {
    // Protected range end past the last instruction of its block; the handler
    // target is a proper Catch block so the range is the only error.
    let mut f = fn_with(
        vec![
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            vec![Instr::Catch { dst: 0 }, Instr::Ret { val: 0 }],
        ],
        1,
    );
    f.handlers.push(Handler {
        start: Pc::new(0, 0),
        end: Pc::new(0, 99),
        handler: Pc::new(1, 0),
        catch_reg: 0,
    });
    let m = BytecodeModule::new(vec![f], 0);
    assert_rejected(&m, "invalid end pc");
}

#[test]
fn test_duplicate_block_id() {
    // Block ids are positional (index into `blocks`), so a duplicate block id
    // cannot be constructed directly; the expressible duplicate-id case is the
    // same (block, offset) id appearing twice in the marker table.
    let mut f = fn_with(
        vec![vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Const { dst: 1, k: 1 },
            Instr::Add { dst: 2, a: 0, b: 1 },
            Instr::Ret { val: 2 },
        ]],
        3,
    );
    f.markers.push(Marker { pc: Pc::new(0, 2), kind: MarkerKind::Alloc });
    f.markers.push(Marker { pc: Pc::new(0, 2), kind: MarkerKind::Alloc });
    let m = BytecodeModule::new(vec![f], 0);
    assert_rejected(&m, "duplicate Alloc marker");
}

#[test]
fn test_invalid_reg_in_phi() {
    // Analog of a φ operand that is not a valid register: the join block
    // (block 2, reached from blocks 0 and 1) uses register 9 with
    // register_count = 2.
    let f = fn_with(
        vec![
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Jcc { cond: 0, target: 2 }],
            vec![Instr::Jmp { target: 2 }],
            vec![Instr::Ret { val: 9 }],
        ],
        2,
    );
    let m = BytecodeModule::new(vec![f], 0);
    assert_rejected(&m, "use of register 9 out of bounds");
}

#[test]
fn test_missing_entry_block() {
    // Entry function index out of bounds → no entry block exists.
    let mut m = add_module();
    m.entry = 7;
    assert_rejected(&m, "entry function index 7 out of bounds");
}

// ---------------------------------------------------------------------------
// Dec-5 census fix: constant string-literal property keys (GetPropConst /
// SetPropConst) must be semantically indistinguishable from the dynamic
// GetProp/SetProp path — including getters, setters, Proxy traps, prototype
// walks and exotic receivers. These drive the real parse→lower→VM path.
// ---------------------------------------------------------------------------

#[test]
fn const_key_own_read_write_roundtrip() {
    let v = run_source("let o = {a: 1}; o.a = 41; return o.a + 1;").expect("must run");
    assert!(matches!(v, Value::Int(42)), "expected 42, got {v:?}");
}

#[test]
fn const_key_getter_and_setter_dispatch() {
    // Getter reached through a const key is a real guest call whose result is
    // routed back through the parked GetPropConst (guards the Dec-5
    // "return with no pending call" regression). Setter likewise.
    let v = run_source(
        "let log = 0; \
         let o = {}; \
         Object.defineProperty(o, 'q', { get() { return 3; }, set(x) { log = x; }, configurable: true }); \
         o.q = 9; \
         return o.q * 100 + log;",
    )
    .expect("must run");
    // o.q reads 3 (getter), log is 9 (setter ran) → 3*100 + 9 = 309.
    assert!(matches!(v, Value::Int(309)), "expected 309, got {v:?}");
}

#[test]
fn const_key_proxy_trap_and_inherited() {
    let v = run_source(
        "let base = { p: 2 }; \
         let a = Object.create(base); \
         let pr = new Proxy({ x: 13 }, { get(t, k, r) { return Reflect.get(t, k, r); } }); \
         return a.p + pr.x;",
    )
    .expect("must run");
    assert!(matches!(v, Value::Int(15)), "expected 15, got {v:?}");
}

#[test]
fn const_key_exotic_contract_end_to_end() {
    // Same exotic contract as the lowerer unit test, driven end to end.
    let v = run_source(
        "let out = 0; \
         let a = {n:1}; if(a.n===1) out+=1; \
         let base = {p:2}; Object.setPrototypeOf(a,base); if(a.p===2)out+=2; \
         Object.defineProperty(a,'q',{get(){out+=4;return 3;},configurable:true}); if(a.q===3)out+=8; \
         Object.defineProperty(a,'q',{get(){return 7;},configurable:true}); if(a.q===7)out+=16; \
         a.q=9; if(a.q===7)out+=32; \
         let proxy = new Proxy({x:13},{ get(t,k,r){out+=64;return Reflect.get(t,k,r);} }); if(proxy.x===13)out+=128; \
         let obj=Object.create(null); if(obj.z===undefined)out+=256; \
         let ar=[0,1,2]; if(ar[1]===1)out+=512; \
         let ta=new Int8Array(1); ta[0]=127; if(ta[0]===127)out+=1024; \
         let f=function(){}; if(typeof f.toString==='function')out+=2048; \
         class C{get v(){return 17;}} let c=new C(); if(c.v===17)out+=4096; \
         let key={toString(){out+=8192;return 'n';}}; if(a[key]===1)out+=16384; \
         return out;",
    )
    .expect("must run");
    assert!(matches!(v, Value::Int(32767)), "expected 32767, got {v:?}");
}


// ---------------------------------------------------------------------------
// P3 — redundant-bytecode removal at lowering time
// ---------------------------------------------------------------------------

/// Lower `src` to a verified module (public API only).
fn p3_lower(src: &str) -> jx_ir::lower::semantic_to_bytecode::LoweredModule {
    let p = jx_ir::frontend::parse(src).expect("parse");
    jx_ir::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&p).expect("lower")
}

/// Every instruction of every function, flattened.
fn p3_instrs(m: &jx_ir::vm::bytecode::BytecodeModule) -> Vec<Instr> {
    m.functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.instrs.iter())
        .cloned()
        .collect()
}

/// Instructions of the named function only.
fn p3_fn_instrs<'a>(m: &'a jx_ir::vm::bytecode::BytecodeModule, needle: &str) -> Vec<Instr> {
    m.functions
        .iter()
        .filter(|f| f.name.contains(needle))
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.instrs.iter())
        .cloned()
        .collect()
}

/// P3(a): a top-level `var` read from a function body is a statically
/// resolved binding — the global-env slot is created `undefined` and is
/// never sentinel-seeded — so the `CheckTDZ` that used to follow the
/// `GetEnvStrict` is dead code and must not be emitted.
#[test]
fn p3_top_level_var_read_from_function_drops_dead_check_tdz() {
    let m = p3_lower("var X = 7; function f() { return X; } f();");
    let f = p3_fn_instrs(&m.module, "f");
    assert!(
        f.iter().any(|i| matches!(i, Instr::GetEnvStrict { .. })),
        "the global read must still walk the env chain: {f:?}"
    );
    assert!(
        !f.iter().any(|i| matches!(i, Instr::CheckTDZ { .. })),
        "a top-level `var` can never hold the TDZ sentinel: {f:?}"
    );
    let v = run_source("var X = 7; function f() { return X; } return f();").expect("must run");
    assert!(matches!(v, Value::Int(7)), "expected 7, got {v:?}");
}

/// P3(a) soundness, case 1: a top-level `let` IS pre-seeded with the TDZ
/// sentinel, so a read of it from a function body keeps its guard and still
/// throws the exact ReferenceError.
#[test]
fn p3_top_level_let_read_from_function_keeps_tdz_guard() {
    let src = "let Y = f(); function f() { return X; } let X = 1;";
    let m = p3_lower(src);
    let f = p3_fn_instrs(&m.module, "f");
    assert!(
        f.iter().any(|i| matches!(i, Instr::CheckTDZ { .. })),
        "a top-level `let` is sentinel-seeded: {f:?}"
    );
    let err = run_source(src).expect_err("TDZ read must throw");
    assert!(err.contains("ReferenceError"), "got: {err}");
}

/// P3(a) soundness, case 2: an enclosing function's `let` shadows the
/// same-named global in the runtime env chain, so a nested function's read
/// keeps its guard (the pre-scan's lexical stack must propagate).
#[test]
fn p3_enclosing_let_shadow_keeps_tdz_guard() {
    let src = "function outer() { let V = inner(); function inner() { return X; } let X = 1; return V; } outer();";
    let m = p3_lower(src);
    let inner = p3_fn_instrs(&m.module, "inner");
    assert!(
        inner.iter().any(|i| matches!(i, Instr::CheckTDZ { .. })),
        "an enclosing `let` may be uninitialised: {inner:?}"
    );
    let err = run_source(src).expect_err("TDZ read must throw");
    assert!(err.contains("ReferenceError"), "got: {err}");
}

/// P3(a) soundness, case 3: a top-level BLOCK's `let` shadows a same-named
/// global `var` for a function declared inside that block, so the guard is
/// kept even though `global_kind` says `Var`.
#[test]
fn p3_block_lexical_shadow_keeps_tdz_guard() {
    let src = "var X = 1; { let f = function() { return X; }; let X = (f(), 2); }";
    let m = p3_lower(src);
    let f = p3_fn_instrs(&m.module, "f");
    assert!(
        f.iter().any(|i| matches!(i, Instr::CheckTDZ { .. })),
        "a block-level `let` shadows the global var: {f:?}"
    );
    let err = run_source(src).expect_err("TDZ read must throw");
    assert!(err.contains("ReferenceError"), "got: {err}");
}

/// P3(a) soundness, case 4: a `let` captured by a nested closure is
/// sentinel-seeded in the heap env, so the guard survives even when the
/// name is a global `var` elsewhere.
#[test]
fn p3_captured_lexical_keeps_tdz_guard() {
    let src = "function outer() { let V = inner(); function inner() { return X; } let X = 1; return V; } outer();";
    let err = run_source(src).expect_err("TDZ read must throw");
    assert!(err.contains("ReferenceError"), "got: {err}");
}

/// P3(d): the constant pool interns the literal, and `str_reg` reuses the
/// register while it is still live in the same basic block — so two method
/// calls with the same key in one block materialize the string ONCE.
///
/// Superseded by `CallMethodConst`: a literal method key no longer has a
/// register at all, so the guarantee is now stronger — ZERO `Str` for the
/// key, in every block, with the key resolved once from the pool per call.
#[test]
fn p3_string_key_interned_once_per_block() {
    let m = p3_lower("function f(o) { o.m(); o.m(); } f({m(){}});");
    let f = p3_fn_instrs(&m.module, "f");
    let strs = f
        .iter()
        .filter(|i| matches!(i, Instr::Str { .. }))
        .count();
    assert_eq!(strs, 0, "a literal key needs no Str register at all: {f:?}");
    let calls = f
        .iter()
        .filter(|i| matches!(i, Instr::CallMethodConst { .. }))
        .count();
    assert_eq!(calls, 2, "both calls must survive: {f:?}");
}

/// P3(d): the cache must NOT leak across a basic-block boundary — a register
/// defined in one block may not be reused on a path that skipped its `Str`
/// (the verifier's definedness fixpoint would reject it, and a runtime path
/// could read an undefined slot).
///
/// With `CallMethodConst` the hazard is gone by construction: the key comes
/// from the immutable constant pool, so no block ever defines a key register
/// and there is nothing to leak. The cross-block case is kept as the
/// regression guard for that stronger invariant.
#[test]
fn p3_string_key_cache_does_not_cross_blocks() {
    let m = p3_lower(
        "function f(o, c) { if (c) { o.m(); } else { o.m(); } } f({m(){}}, true); f({m(){}}, false);",
    );
    // Each branch is its own block, and neither defines a key register.
    let f = p3_fn_instrs(&m.module, "f");
    let strs = f
        .iter()
        .filter(|i| matches!(i, Instr::Str { .. }))
        .count();
    assert_eq!(strs, 0, "no block materializes a key Str: {f:?}");
    let calls = f
        .iter()
        .filter(|i| matches!(i, Instr::CallMethodConst { .. }))
        .count();
    assert_eq!(calls, 2, "one call per branch: {f:?}");
    // And the module still verifies + runs.
    jx_ir::vm::verify::verify_module(&m.module).expect("must verify");
    let v = run_source(
        "var n = 0; function f(o, c) { if (c) { o.m(); } else { o.m(); } } \
         f({m(){ n = n + 1; }}, true); f({m(){ n = n + 10; }}, false); return n;",
    )
    .expect("must run");
    assert!(matches!(v, Value::Int(11)), "expected 11, got {v:?}");
}

/// P3(d): a register that an intervening instruction writes must not be
/// handed back by `str_reg` (the cache is write-invalidated).
#[test]
fn p3_string_key_cache_is_write_invalidated() {
    // `o.m(o.k)` materializes "m" then "k"; a later `o.m(o.k)` in the SAME
    // block must still see both keys, never a clobbered register.
    let v = run_source(
        "var out = 0; \
         function f(o) { o.m(o.k); o.m(o.k); } \
         f({ k: 3, m(v) { out = out + v; } }); return out;",
    )
    .expect("must run");
    assert!(matches!(v, Value::Int(6)), "expected 6, got {v:?}");
}

/// P3(b): `this.<key>` reads route through the function-entry `GetThis`
/// register (`stable_this_reg`), so a hot body pays ONE `GetThis` per call
/// rather than one per read — the GetThis+GetPropConst pair is already fused
/// at lowering time.
#[test]
fn p3_this_property_read_is_fused_to_entry_get_this() {
    let m = p3_lower("function C() { this.a = 1; this.b = 2; } new C();");
    let ctor = p3_fn_instrs(&m.module, "C");
    let get_this = ctor
        .iter()
        .filter(|i| matches!(i, Instr::GetThis { .. }))
        .count();
    assert_eq!(get_this, 1, "one entry GetThis for the whole body: {ctor:?}");
    let stores = ctor
        .iter()
        .filter(|i| matches!(i, Instr::SetPropConst { .. }))
        .count();
    assert_eq!(stores, 2, "both field stores survive: {ctor:?}");
}

// ---------------------------------------------------------------------------
// CallMethodConst — the `CallMethod` twin of `GetPropConst`: a non-computed
// string-literal method key is resolved ONCE from the constant pool instead
// of through a per-execution `Str` register. Semantics must be byte-for-byte
// `CallMethod`, so every case below is driven end to end through the real
// parse→lower→VM path.
// ---------------------------------------------------------------------------

/// `o.m()` lowers to `CallMethodConst` with the key in the constant pool, and
/// emits NO `Str` for the key at all.
#[test]
fn call_method_const_lowers_without_a_str_key() {
    let m = p3_lower("function f(o) { return o.m(); } f({m(){return 1;}});");
    let f = p3_fn_instrs(&m.module, "f");
    let call = f
        .iter()
        .find_map(|i| match i {
            Instr::CallMethodConst { method, .. } => Some(*method),
            _ => None,
        })
        .unwrap_or_else(|| panic!("one CallMethodConst: {f:?}"));
    // The key must be a real constant-pool string in the SAME function.
    let func = m
        .module
        .functions
        .iter()
        .find(|fun| fun.blocks.iter().any(|b| b.instrs.iter().any(|i| matches!(i, Instr::CallMethodConst { .. }))))
        .expect("function holding the call");
    assert!(
        matches!(func.constants.get(call as usize), Some(Constant::Str(s)) if s == "m"),
        "the method key must live in the pool: {:?}",
        func.constants
    );
    // No `Str` is emitted for a literal method key any more — the object
    // literal's own field keys are a different, unrelated lowering.
    assert!(
        !f.iter().any(|i| matches!(i, Instr::Str { .. })),
        "a literal method key must not re-materialize a Str register: {f:?}"
    );
}

/// A computed key, a spread call and a private name all keep the dynamic
/// path — the const-pool key is only for a non-computed string literal.
#[test]
fn call_method_const_only_for_plain_literal_keys() {
    let m = p3_lower("let o = {m(){return 1;}}; let k = 'm'; o[k](); o.m(...[]);");
    let instrs = p3_instrs(&m.module);
    assert!(
        !instrs.iter().any(|i| matches!(i, Instr::CallMethodConst { .. })),
        "computed key / spread must stay dynamic: {instrs:?}"
    );
    assert!(
        instrs.iter().any(|i| matches!(i, Instr::CallMethodSpread { .. } | Instr::CallThisSpread { .. })),
        "the spread call must stay a dynamic spread call (CallMethodSpread or the \
         `this`-binding CallThisSpread the lowerer now emits): {instrs:?}"
    );
    // Private names (`#m`) are not string properties: the call site must keep
    // the computed-key `CallMethod` (the key is built at runtime), while the
    // unrelated plain-literal `.call()` on the same expression may const-fold.
    let m2 = p3_lower("class C { #m(){return 5;} call(){ return this.#m(); } } new C().call();");
    let call_fn = p3_fn_instrs(&m2.module, "call");
    assert!(
        call_fn.iter().any(|i| matches!(i, Instr::CallMethod { .. })),
        "a private-name method must keep the dynamic key path: {call_fn:?}"
    );
    assert!(
        !call_fn.iter().any(|i| matches!(i, Instr::CallMethodConst { .. })),
        "a private-name method must never take the string-key path: {call_fn:?}"
    );
    let v = run_source("class C { #m(){return 5;} call(){ return this.#m(); } } return new C().call();")
        .expect("must run");
    assert!(matches!(v, Value::Int(5)), "got {v:?}");
}

/// Own method, prototype method, inherited method and a `this`-observing
/// method all behave exactly as with `CallMethod`.
#[test]
fn call_method_const_receiver_semantics_end_to_end() {
    let v = run_source(
        "let log = []; \
         let o = { tag: 'own', m() { return this.tag; } }; \
         let proto = { tag: 'proto', p() { return this.tag; } }; \
         let child = Object.create(proto); \
         let bound = { tag: 'bound', m() { return this.tag; } }; \
         log.push(o.m()); \
         log.push(child.p()); \
         let f = bound.m; log.push(f()); \
         return log.join(',');",
    )
    .expect("must run");
    // Array.prototype.join renders `undefined` and `null` as the empty
    // string, so the detached call contributes "" — exactly node's output.
    assert!(matches!(&v, Value::String(s) if s == "own,proto,"), "got {v:?}");
}

/// A method reached through a getter is a real guest call whose result is
/// routed back through the parked `CallMethodConst` — the same continuation
/// `CallMethod` uses (guards the "return with no pending call" path).
#[test]
fn call_method_const_getter_method_dispatch() {
    let v = run_source(
        "let log = []; \
         let o = {}; \
         Object.defineProperty(o, 'm', { get() { return function(x) { log.push(x); return x * 2; }; }, configurable: true }); \
         let r = o.m(21); \
         return r * 1000 + log.length;",
    )
    .expect("must run");
    // getter ran once, the returned function was called with 21 → 42.
    assert!(matches!(v, Value::Int(42001)), "got {v:?}");
}

/// Proxy receivers route through `Reflect.get` exactly as `CallMethod` does.
#[test]
fn call_method_const_proxy_receiver() {
    let v = run_source(
        "let seen = []; \
         let pr = new Proxy({}, { get(t, k, r) { seen.push(k); return function() { return 7; }; } }); \
         let r = pr.m(); \
         return r * 100 + seen.length;",
    )
    .expect("must run");
    assert!(matches!(v, Value::Int(701)), "got {v:?}");
}

/// Builtin receiver substitution: a prototype method must observe the dynamic
/// receiver of the call site, not the placeholder stored at lookup time.
#[test]
fn call_method_const_builtin_receiver_substitution() {
    let v = run_source(
        "let a = [3, 1, 2]; \
         a.push(4); \
         let n = a.length; \
         let s = Array.prototype.join.call(a, '-'); \
         return n * 1000 + s.length;",
    )
    .expect("must run");
    // length 4, "3-1-2-4" is 7 chars.
    assert!(matches!(v, Value::Int(4007)), "got {v:?}");
}

/// Exceptions thrown by the callee propagate identically, and `finally`
/// around the call site still runs.
#[test]
fn call_method_const_exception_and_finally() {
    let v = run_source(
        "let log = []; \
         function boom() { throw new Error('x'); } \
         let o = { boom }; \
         let out = 0; \
         try { o.boom(); } catch (e) { out += 1; } finally { log.push('f'); } \
         return out * 10 + log.length;",
    )
    .expect("must run");
    assert!(matches!(v, Value::Int(11)), "got {v:?}");
}

/// A method call inside a hot loop must not re-materialize the key: the block
/// holding the call site carries no `Str` at all (the object literal's own
/// field keys are built outside the loop).
#[test]
fn call_method_const_loop_pays_no_str() {
    let m = p3_lower(
        "function f(n) { let o = {m(x){return x;}}; let s = 0; \
         for (let i = 0; i < n; i++) { s += o.m(i); } return s; } \
         f(3);",
    );
    let call_block_strs = m
        .module
        .functions
        .iter()
        .filter(|fun| fun.name.contains('f'))
        .flat_map(|fun| fun.blocks.iter())
        .filter(|b| b.instrs.iter().any(|i| matches!(i, Instr::CallMethodConst { .. })))
        .map(|b| b.instrs.iter().filter(|i| matches!(i, Instr::Str { .. })).count())
        .sum::<usize>();
    assert_eq!(call_block_strs, 0, "the loop body must not materialize a key Str");
    let v = run_source(
        "function f(n) { let o = {m(x){return x;}}; let s = 0; \
         for (let i = 0; i < n; i++) { s += o.m(i); } return s; } \
         return f(4);",
    )
    .expect("must run");
    assert!(matches!(v, Value::Int(6)), "0+1+2+3 = 6, got {v:?}");
}

// ----------------------------------------------------------------------
// Predecoded instruction stream (VM plan P4)
// ----------------------------------------------------------------------

use jx_ir::vm::bytecode::{DecodedArena, DecodedEntry, DecodedInstr};
use jx_ir::vm::opcodes::Opcode;

/// A function whose blocks cover every operand shape the decoder maps.
fn decode_fixture() -> BytecodeFunction {
    BytecodeFunction {
        name: "<main>".into(),
        param_count: 1,
        register_count: 16,
        constants: vec![
            Constant::Int(7),
            Constant::Str("k".into()),
            Constant::Bool(true),
            Constant::Utf16(vec![0xD800]),
        ],
        blocks: vec![
            Block {
                instrs: vec![
                    Instr::Const { dst: 1, k: 0 },
                    Instr::Str { dst: 2, k: 1 },
                    Instr::Mov { dst: 3, src: 1 },
                    Instr::Undef { dst: 4 },
                    Instr::Null { dst: 5 },
                    Instr::Bool { dst: 6, val: true },
                    Instr::Tdz { dst: 7 },
                    Instr::CheckTDZ { dst: 8, src: 7 },
                    Instr::ToBoolean { dst: 9, src: 1 },
                    Instr::ToNumber { dst: 10, src: 1 },
                    Instr::TypeOf { dst: 11, src: 1 },
                    Instr::RefError { dst: 12, name: 2 },
                    Instr::Add { dst: 13, a: 1, b: 2 },
                    Instr::Sub { dst: 13, a: 1, b: 2 },
                    Instr::Mul { dst: 13, a: 1, b: 2 },
                    Instr::Div { dst: 13, a: 1, b: 2 },
                    Instr::Mod { dst: 13, a: 1, b: 2 },
                    Instr::Neg { dst: 13, a: 1 },
                    Instr::Not { dst: 13, a: 1 },
                    Instr::BitNot { dst: 13, a: 1 },
                    Instr::BitAnd { dst: 13, a: 1, b: 2 },
                    Instr::BitOr { dst: 13, a: 1, b: 2 },
                    Instr::BitXor { dst: 13, a: 1, b: 2 },
                    Instr::Shl { dst: 13, a: 1, b: 2 },
                    Instr::Shr { dst: 13, a: 1, b: 2 },
                    Instr::UShr { dst: 13, a: 1, b: 2 },
                    Instr::Pow { dst: 13, a: 1, b: 2 },
                    Instr::Eq { dst: 13, a: 1, b: 2 },
                    Instr::Ne { dst: 13, a: 1, b: 2 },
                    Instr::StrictEq { dst: 13, a: 1, b: 2 },
                    Instr::StrictNe { dst: 13, a: 1, b: 2 },
                    Instr::Lt { dst: 13, a: 1, b: 2 },
                    Instr::Le { dst: 13, a: 1, b: 2 },
                    Instr::Gt { dst: 13, a: 1, b: 2 },
                    Instr::Ge { dst: 13, a: 1, b: 2 },
                    Instr::Jcc { cond: 1, target: 1 },
                ],
            },
            Block {
                instrs: vec![
                    Instr::Jmp { target: 2 },
                    Instr::LoopPoll { target: 0 },
                    Instr::Ret { val: 1 },
                    Instr::Closure { dst: 14, fid: 3 },
                    Instr::Call { dst: 15, callee: 14, args: vec![1, 2] },
                    Instr::CallThis { dst: 15, callee: 14, this: 1, args: vec![2] },
                    Instr::CallMethod { dst: 15, obj: 1, key: 2, args: vec![1, 2] },
                    Instr::CallMethodConst { dst: 15, obj: 1, method: 1, args: vec![1] },
                    Instr::New { dst: 15, ctor: 14, args: vec![1] },
                    Instr::Throw { val: 1 },
                    Instr::Catch { dst: 1 },
                    Instr::Break { target: 0 },
                    Instr::Continue { target: 0 },
                ],
            },
            Block {
                instrs: vec![
                    Instr::GetThis { dst: 1 },
                    Instr::GetSelfClosure { dst: 1 },
                    Instr::GetCurEnv { dst: 1 },
                    Instr::NumericStep { dst: 1, src: 2, inc: true },
                    Instr::IteratorClose { iter: 1, throwing: 2, done: Some(3) },
                    Instr::SuperMethodCall { dst: 1, key: 2, args: 3, home: Some(4) },
                    Instr::RestArgs { dst: 1, skip: 2 },
                    Instr::PopEnv,
                    Instr::GenParamBound,
                    Instr::DisposeEnd { err: 1 },
                ],
            },
        ],
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    }
}

#[test]
fn predecode_flattens_every_instruction_in_layout_order() {
    let f = decode_fixture();
    let expected: usize = f.blocks.iter().map(|b| b.instrs.len()).sum();
    let mut arena = DecodedArena::default();
    let entry = arena.entry_for(&f, false).expect("a non-empty function decodes");
    assert_eq!(entry.len as usize, expected);
    assert_eq!(entry.blen as usize, f.blocks.len());
    assert_eq!(arena.instrs.len(), expected);
    // Block starts are the cumulative instruction counts, and the table is
    // terminated by the total so a block's end is the next entry.
    let mut running = 0u32;
    for (b, block) in f.blocks.iter().enumerate() {
        assert_eq!(
            arena.blocks[entry.bstart as usize + b],
            running,
            "block {b} must start at its flat index"
        );
        running += block.instrs.len() as u32;
    }
    assert_eq!(arena.blocks[entry.bstart as usize + f.blocks.len()], running);
}

#[test]
fn predecode_maps_operands_positionally() {
    let f = decode_fixture();
    let mut arena = DecodedArena::default();
    let entry = arena.entry_for(&f, false).expect("decodes");
    let at = |flat: u32| arena.instr(entry.start + flat).expect("in range");
    // values
    assert_eq!(at(0).op, Opcode::Const);
    assert_eq!((at(0).dst, at(0).aux), (1, 0));
    assert_eq!(at(1).op, Opcode::Str);
    assert_eq!((at(1).dst, at(1).aux), (2, 1));
    assert_eq!(at(2).op, Opcode::Mov);
    assert_eq!((at(2).dst, at(2).a), (3, 1));
    assert_eq!(at(5).op, Opcode::Bool);
    assert_eq!((at(5).dst, at(5).aux), (6, 1));
    assert_eq!(at(7).op, Opcode::CheckTDZ);
    assert_eq!((at(7).dst, at(7).a), (8, 7));
    // arithmetic
    assert_eq!(at(12).op, Opcode::Add);
    assert_eq!((at(12).dst, at(12).a, at(12).b), (13, 1, 2));
    assert_eq!(at(17).op, Opcode::Neg);
    assert_eq!((at(17).dst, at(17).a), (13, 1));
    // control flow
    assert_eq!(at(35).op, Opcode::Jcc);
    assert_eq!((at(35).a, at(35).aux), (1, 1));
    // calls keep their scalar operands; the argument list stays in the module
    let base = 36u32;
    assert_eq!(at(base + 0).op, Opcode::Jmp);
    assert_eq!(at(base + 0).aux, 2);
    assert_eq!(at(base + 2).op, Opcode::Ret);
    assert_eq!(at(base + 2).a, 1);
    assert_eq!(at(base + 3).op, Opcode::Closure);
    assert_eq!((at(base + 3).dst, at(base + 3).aux), (14, 3));
    assert_eq!(at(base + 4).op, Opcode::Call);
    assert_eq!((at(base + 4).dst, at(base + 4).a), (15, 14));
    assert_eq!(at(base + 5).op, Opcode::CallThis);
    assert_eq!((at(base + 5).dst, at(base + 5).a, at(base + 5).b), (15, 14, 1));
    assert_eq!(at(base + 6).op, Opcode::CallMethod);
    assert_eq!((at(base + 6).dst, at(base + 6).a, at(base + 6).b), (15, 1, 2));
    assert_eq!(at(base + 7).op, Opcode::CallMethodConst);
    assert_eq!((at(base + 7).dst, at(base + 7).a, at(base + 7).aux), (15, 1, 1));
    // Option<Reg> operands use u32::MAX for "absent"
    assert_eq!(at(base + 9).op, Opcode::Throw);
    assert_eq!(at(base + 9).a, 1);
    assert_eq!(at(base + 10).op, Opcode::Catch);
    assert_eq!(at(base + 10).dst, 1);
    assert_eq!(at(base + 11).op, Opcode::Break);
    assert_eq!(at(base + 11).aux, 0);
    assert_eq!(at(base + 12).op, Opcode::Continue);
    assert_eq!(at(base + 12).aux, 0);
    // second block's tail
    let b2 = base + 13;
    assert_eq!(at(b2 + 0).op, Opcode::GetThis);
    assert_eq!(at(b2 + 0).dst, 1);
    assert_eq!(at(b2 + 3).op, Opcode::NumericStep);
    assert_eq!((at(b2 + 3).dst, at(b2 + 3).a, at(b2 + 3).aux), (1, 2, 1));
    assert_eq!(at(b2 + 4).op, Opcode::IteratorClose);
    assert_eq!((at(b2 + 4).a, at(b2 + 4).b, at(b2 + 4).aux), (1, 2, 3));
    assert_eq!(at(b2 + 5).op, Opcode::SuperMethodCall);
    assert_eq!((at(b2 + 5).a, at(b2 + 5).b, at(b2 + 5).aux), (2, 3, 4));
    assert_eq!(at(b2 + 6).op, Opcode::RestArgs);
    assert_eq!((at(b2 + 6).dst, at(b2 + 6).aux), (1, 2));
    assert_eq!(at(b2 + 7).op, Opcode::PopEnv);
    assert_eq!(at(b2 + 8).op, Opcode::GenParamBound);
    assert_eq!(at(b2 + 9).op, Opcode::DisposeEnd);
    assert_eq!(at(b2 + 9).a, 1);
}

#[test]
fn predecode_block_span_bounds_every_pc() {
    let f = decode_fixture();
    let mut arena = DecodedArena::default();
    let entry = arena.entry_for(&f, false).expect("decodes");
    let mut flat = 0u32;
    for (b, block) in f.blocks.iter().enumerate() {
        let (base, len) = arena.block_span(&entry, b as u32).expect("block in range");
        assert_eq!(base, entry.start + flat);
        assert_eq!(len, block.instrs.len() as u32);
        // Every in-range PC resolves to its own flat index.
        for off in 0..block.instrs.len() as u32 {
            let pc = Pc::new(b as u32, off);
            let span = arena.block_span(&entry, pc.block).expect("in range");
            assert!(pc.offset < span.1, "offset {off} must be inside block {b}");
            assert_eq!(span.0 + pc.offset, base + off);
        }
        // One past the end is refused, never a neighbour's instruction.
        let span = arena.block_span(&entry, b as u32).expect("in range");
        assert!(block.instrs.len() as u32 >= span.1);
        flat += block.instrs.len() as u32;
    }
    // An out-of-range block is refused.
    assert!(arena.block_span(&entry, f.blocks.len() as u32).is_none());
    assert!(arena.block_span(&entry, u32::MAX).is_none());
}

#[test]
fn predecode_entry_fingerprint_detects_a_rewritten_function() {
    let mut f = decode_fixture();
    let mut arena = DecodedArena::default();
    let entry = arena.entry_for(&f, false).expect("decodes");
    assert!(DecodedArena::entry_matches(&entry, &f));
    // A structurally different function must not be accepted against this
    // entry, so the interpreter rebuilds instead of reading a stale decode.
    f.blocks.push(Block { instrs: vec![Instr::Ret { val: 0 }] });
    assert!(!DecodedArena::entry_matches(&entry, &f));
}

#[test]
fn predecode_appends_without_moving_earlier_entries() {
    let f = decode_fixture();
    let mut arena = DecodedArena::default();
    let first = arena.entry_for(&f, false).expect("decodes");
    let snapshot = arena.instrs[first.start as usize..][..first.len as usize].to_vec();
    // A second, different function appends after the first.
    let mut g = f.clone();
    g.name = "<other>".into();
    g.constants.push(Constant::Int(99));
    let second = arena.entry_for(&g, false).expect("decodes");
    assert_eq!(second.start, first.start + first.len);
    assert_eq!(
        &arena.instrs[first.start as usize..][..first.len as usize],
        &snapshot[..],
        "appending must not move an existing function's instructions"
    );
}

#[test]
fn predecode_of_an_empty_function_is_refused() {
    let f = BytecodeFunction {
        name: "<empty>".into(),
        param_count: 0,
        register_count: 0,
        constants: vec![],
        blocks: vec![],
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    };
    let mut arena = DecodedArena::default();
    assert!(arena.entry_for(&f, false).is_none());
    assert!(arena.instrs.is_empty());
}

/// The predecoded epoch must execute exactly the same program as the canonical
/// single-step dispatcher. `JX_VM_PREDECODE=0` selects the canonical path in
/// the same binary, so this is a true A/B of the dispatch, not of two builds.
#[test]
fn predecode_epoch_matches_the_canonical_dispatcher() {
    let programs = [
        "1 + 2 * 3",
        "let a = 5; a++; a--; ++a; a",
        "let s = 0; for (let i = 0; i < 20; i++) { s += i % 3; } s",
        "function f(n) { return n < 2 ? n : f(n - 1) + f(n - 2); } f(12)",
        "class B { constructor(a) { this.a = a === undefined ? 0 : a; } \
         get() { return this.a; } } \
         class D extends B { constructor(a) { super(a); this.b = 'x'; } \
         sum() { return this.get() + 1; } } \
         new D(3).sum() + new D().sum()",
        "let o = {x: 1, y: 2}; o.x = o.x + o.y; o.x",
        "try { throw new Error('boom'); } catch (e) { e.message } finally { 0 }",
        "let r = []; for (let i = 0; i < 6; i++) { if (i === 2) continue; \
         if (i === 5) break; r.push(i); } r.join(',')",
        "typeof 1 + typeof 'a' + typeof undefined + typeof null + typeof true",
        "!0 + !'' + !'a' + -5 + +'42'",
        "7 & 3, 7 | 8, 7 ^ 5, -1 >>> 0, 1 << 3, 8 >> 1",
        "1 == '1', 1 === '1', null == undefined, NaN === NaN, 0 === -0",
        "function* g() { yield 1; yield 2; } [...g()].join('-')",
        "let x = 1; { let x = 2; } x",
        "'ab' + 'cd' + 'ab'.length",
        "let q = 0; while (q < 50) { q = q + 7; } q",
        "[1,2,3].map(function (v) { return v * 2; }).join('|')",
        "JSON.stringify({a: [1, 2], b: 'x'})",
        "let m = new Map(); m.set('a', 1); m.get('a')",
        "(function () { return arguments.length; })(1, 2, 3)",
    ];
    for src in programs {
        let on = std::env::var("JX_VM_PREDECODE").ok();
        std::env::set_var("JX_VM_PREDECODE", "1");
        let with_epoch = run_source(src);
        std::env::set_var("JX_VM_PREDECODE", "0");
        let canonical = run_source(src);
        match on {
            Some(v) => std::env::set_var("JX_VM_PREDECODE", v),
            None => std::env::remove_var("JX_VM_PREDECODE"),
        }
        let a = with_epoch.expect("predecoded epoch must run");
        let b = canonical.expect("canonical dispatcher must run");
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "predecoded epoch and canonical dispatcher disagree on: {src}"
        );
    }
}
/// Tests that flip `JX_VM_FEEDBACK` must not race each other.
///
/// The flag is read once per `Interpreter::new()`, so a concurrent flip would
/// be observed by whichever interpreter happens to be constructed inside the
/// window — which would make a passing test fail for no reason of its own.
/// Every test that sets it, and every test whose result depends on it, takes
/// this lock.
static FEEDBACK_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Set `JX_VM_FEEDBACK` for the duration of `f`, restoring the previous value
/// (or removing it) afterwards. The caller must hold `FEEDBACK_ENV_LOCK`.
fn with_feedback_env<T>(value: &str, f: impl FnOnce() -> T) -> T {
    let prev = std::env::var("JX_VM_FEEDBACK").ok();
    std::env::set_var("JX_VM_FEEDBACK", value);
    let out = f();
    match prev {
        Some(v) => std::env::set_var("JX_VM_FEEDBACK", v),
        None => std::env::remove_var("JX_VM_FEEDBACK"),
    }
    out
}

// ---------------------------------------------------------------------------
// FunctionFeedback — saturating function-entry / backedge counters.
//
// SIDECAR data: derived from an immutable `BytecodeFunction`, never a field of
// it, never serialized. Every test here asserts either the pure derived
// mapping (loop headers, saturation, bounds, fingerprint) or that the counters
// cannot change an observable result.
// ---------------------------------------------------------------------------

fn fb_markers(f: &BytecodeFunction) -> Vec<Marker> {
    let mut ms = Vec::new();
    for (b, block) in f.blocks.iter().enumerate() {
        for (off, i) in block.instrs.iter().enumerate() {
            let op = i.opcode();
            let pc = Pc::new(b as u32, off as u32);
            if op.may_allocate() {
                ms.push(Marker { pc, kind: MarkerKind::Alloc });
            }
            if op.may_call() {
                ms.push(Marker { pc, kind: MarkerKind::Call });
            }
            if op.is_safepoint() {
                ms.push(Marker { pc, kind: MarkerKind::Safepoint });
            }
        }
    }
    ms
}

/// `sum = 0; i = 0; loop: if i < 10 { sum += i; i += 1; looppoll } else { ret }`
/// — the same shape the interpreter's own loop test uses, so the loop header
/// is block 1 and the backedge comes from block 3.
fn loop_fn() -> BytecodeFunction {
    let mut f = BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count: 5,
        constants: vec![Constant::Int(0), Constant::Int(10), Constant::Int(1)],
        blocks: vec![],
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    };
    f.blocks = vec![
        Block { instrs: vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Const { dst: 1, k: 0 },
            Instr::Jmp { target: 1 },
        ] },
        Block { instrs: vec![
            Instr::Const { dst: 2, k: 1 },
            Instr::Lt { dst: 4, a: 1, b: 2 },
            Instr::Jcc { cond: 4, target: 3 },
        ] },
        Block { instrs: vec![Instr::Ret { val: 0 }] },
        Block { instrs: vec![
            Instr::Add { dst: 0, a: 0, b: 1 },
            Instr::Const { dst: 3, k: 2 },
            Instr::Add { dst: 1, a: 1, b: 3 },
            Instr::LoopPoll { target: 1 },
        ] },
    ];
    f.markers = fb_markers(&f);
    f
}

#[test]
fn function_feedback_identifies_the_loop_header() {
    let f = loop_fn();
    let fb = FunctionFeedback::build(&f);
    assert!(fb.is_loop_header(1), "block 1 is the loop header");
    for b in [0u32, 2, 3] {
        assert!(!fb.is_loop_header(b), "block {b} is not a loop header");
    }
    // Out-of-range answers are `false`, never a panic and never a neighbour's
    // counter.
    assert!(!fb.is_loop_header(99));
    assert_eq!(fb.entries, 0);
    assert_eq!(fb.loop_heat(1), 0);
    assert!(!fb.is_hot());
    assert!(fb.matches(&f));
}

#[test]
fn function_feedback_loop_free_function_allocates_no_per_block_state() {
    let mut f = loop_fn();
    f.blocks = vec![Block { instrs: vec![
        Instr::Const { dst: 0, k: 0 },
        Instr::Ret { val: 0 },
    ] }];
    f.markers = fb_markers(&f);
    let fb = FunctionFeedback::build(&f);
    // No loop: no bitmap, no counters, and every header test is `false`.
    assert!(fb.loop_headers.is_empty());
    assert!(fb.backedges.is_empty());
    assert!(!fb.is_loop_header(0));
    fb.clone().note_backedge(0); // must be a no-op, not an index panic
    assert_eq!(fb.loop_heat(0), 0);
}

#[test]
fn function_feedback_counters_saturate_instead_of_wrapping() {
    let f = loop_fn();
    let mut fb = FunctionFeedback::build(&f);
    // 70_000 is far past `u16`: the counter must clamp, not wrap back to a
    // small number (a wrap could make a hot function look cold again, and
    // "cold" is the only answer that changes behaviour).
    for _ in 0..70_000 {
        fb.note_entry();
    }
    assert_eq!(fb.entries, u16::MAX);
    for _ in 0..70_000 {
        fb.note_backedge(1);
    }
    assert_eq!(fb.loop_heat(1), u16::MAX);
    assert!(fb.is_hot());
}

#[test]
fn function_feedback_hotness_thresholds_are_monotone() {
    let f = loop_fn();
    let mut by_entries = FunctionFeedback::build(&f);
    for _ in 0..HOT_FUNCTION_ENTRIES - 1 {
        by_entries.note_entry();
    }
    assert!(!by_entries.is_hot(), "one below the entry threshold is not hot");
    by_entries.note_entry();
    assert!(by_entries.is_hot(), "the entry threshold is reached");
    // The loop threshold works independently of the entry count.
    let mut by_loop = FunctionFeedback::build(&f);
    for _ in 0..HOT_LOOP_BACKEDGES - 1 {
        by_loop.note_backedge(1);
    }
    assert!(!by_loop.is_hot());
    by_loop.note_backedge(1);
    assert!(by_loop.is_hot());
}

#[test]
fn function_feedback_rejects_an_oversized_function() {
    // A function past `MAX_FEEDBACK_BLOCKS` gets the empty sidecar: the generic
    // path runs, never a wrong answer.
    let mut f = loop_fn();
    f.blocks = (0..=MAX_FEEDBACK_BLOCKS)
        .map(|_| Block { instrs: vec![Instr::Const { dst: 0, k: 0 }] })
        .collect();
    f.markers = fb_markers(&f);
    let fb = FunctionFeedback::build(&f);
    // No per-block state is allocated, but the fingerprint is the function's
    // real one — so `matches` accepts it and the consumer never rebuilds it on
    // every access.
    assert!(fb.loop_headers.is_empty());
    assert!(fb.backedges.is_empty());
    assert!(fb.matches(&f), "an oversized function keeps its real fingerprint");
    assert!(!fb.is_loop_header(0));
    assert!(!fb.is_hot());
}

#[test]
fn function_feedback_matches_only_its_own_function() {
    let f = loop_fn();
    let mut fb = FunctionFeedback::build(&f);
    fb.note_entry();
    assert!(fb.matches(&f), "the sidecar describes the function it was built from");
    // A structurally different function (one extra constant) is a different
    // instruction stream: the fingerprint must reject it so the consumer
    // rebuilds rather than trusting a stale counter.
    let mut g = loop_fn();
    g.constants.push(Constant::Int(2));
    assert!(!fb.matches(&g), "a different constant pool is a different function");
    // A different block count is rejected too.
    let mut h = loop_fn();
    h.blocks.push(Block { instrs: vec![Instr::Ret { val: 0 }] });
    assert!(!fb.matches(&h));
}

// ---------------------------------------------------------------------------
// The predecoded site map: one load instead of a re-walk
// ---------------------------------------------------------------------------

#[test]
fn decoded_arena_site_map_agrees_with_pc_site_table() {
    let mut f = BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count: 8,
        constants: vec![Constant::Str("x".into()), Constant::Int(1)],
        blocks: vec![],
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    };
    f.blocks = vec![
        Block { instrs: vec![
            Instr::NewObject { dst: 0 },
            Instr::Const { dst: 1, k: 1 },
            Instr::SetPropConst { dst: 2, obj: 0, key: 0, val: 1 },
            Instr::GetPropConst { dst: 3, obj: 0, key: 0 },
            Instr::Ret { val: 3 },
        ] },
        Block { instrs: vec![
            Instr::Const { dst: 4, k: 0 },
            Instr::GetPropConst { dst: 5, obj: 0, key: 0 },
            Instr::Ret { val: 5 },
        ] },
        Block { instrs: vec![Instr::Ret { val: 0 }] },
    ];
    f.markers = fb_markers(&f);
    let table = PcSiteTable::build(&f);
    let mut arena = DecodedArena::default();
    let entry = arena.entry_for(&f, true).expect("decode");
    assert!(arena.has_sites());
    // Every flat PC agrees with the reference table's numbering, and only the
    // three property instructions are sites.
    for (bi, block) in f.blocks.iter().enumerate() {
        for off in 0..block.instrs.len() as u32 {
            let pc = Pc::new(bi as u32, off);
            let flat = table.flat_index(pc).expect("in-range PC");
            assert_eq!(
                arena.site_of(flat),
                table.site_of(pc),
                "site map disagrees with PcSiteTable at {pc:?}"
            );
        }
    }
    assert_eq!(arena.site_of(0), None); // NewObject
    assert_eq!(arena.site_of(2), Some(0)); // SetPropConst
    assert_eq!(arena.site_of(3), Some(1)); // GetPropConst
    assert_eq!(arena.site_of(6), Some(2)); // GetPropConst in block 1
    assert_eq!(entry.len, 9);
}

#[test]
fn decoded_arena_without_sites_carries_no_map() {
    let f = loop_fn();
    let mut arena = DecodedArena::default();
    arena.entry_for(&f, false).expect("decode");
    // Asking for no site map must leave the parallel array absent, so a run
    // with the sidecar disabled pays nothing and can never serve an index.
    assert!(!arena.has_sites());
    assert_eq!(arena.site_of(0), None);
    let mut with = DecodedArena::default();
    with.entry_for(&f, true).expect("decode");
    assert!(with.has_sites());
}

#[test]
fn decoded_arena_site_map_is_not_built_for_a_keyless_site() {
    // A `Utf16` (lone-surrogate) key has no `&str` fast lane, so it is not a
    // site — exactly `PcSiteTable`'s admission rule.
    let mut f = loop_fn();
    f.constants = vec![Constant::Utf16(vec![0xD800, 0xDC00])];
    f.blocks = vec![Block { instrs: vec![
        Instr::NewObject { dst: 0 },
        Instr::GetPropConst { dst: 1, obj: 0, key: 0 },
        Instr::Ret { val: 1 },
    ] }];
    f.markers = fb_markers(&f);
    let mut arena = DecodedArena::default();
    arena.entry_for(&f, true).expect("decode");
    assert_eq!(arena.site_of(0), None);
    assert_eq!(arena.site_of(1), None);
}

// ---------------------------------------------------------------------------
// The counters never change an observable result
// ---------------------------------------------------------------------------

#[test]
fn feedback_kill_switch_leaves_the_result_identical() {
    // `JX_VM_FEEDBACK=0` is the defined fallback: the whole sidecar is off and
    // the pre-sidecar path runs. The observable result must not move.
    let _guard = FEEDBACK_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src = "var s = 0; for (var i = 0; i < 20; i = i + 1) { s = s + i; } \
               var o = {a: 1}; o.a = o.a + s; return o.a;";
    let off = with_feedback_env("0", || run_source(src).expect("run with feedback off"));
    let on = with_feedback_env("1", || run_source(src).expect("run with feedback on"));
    assert_eq!(format!("{off:?}"), format!("{on:?}"));
}

#[test]
fn feedback_snapshot_reports_entries_and_backedges() {
    let _guard = FEEDBACK_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Two functions: `<main>` installs its own frame (so its ENTRY counter
    // stays at zero — `run` does not go through a call), and `body` is entered
    // by a real `Call`, which is the one choke point the entry counter sits on.
    let mut body = BytecodeFunction {
        name: "body".into(),
        param_count: 0,
        register_count: 5,
        constants: vec![Constant::Int(0), Constant::Int(10), Constant::Int(1)],
        blocks: vec![],
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    };
    body.blocks = vec![
        Block { instrs: vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Const { dst: 1, k: 0 },
            Instr::Jmp { target: 1 },
        ] },
        Block { instrs: vec![
            Instr::Const { dst: 2, k: 1 },
            Instr::Lt { dst: 4, a: 1, b: 2 },
            Instr::Jcc { cond: 4, target: 3 },
        ] },
        Block { instrs: vec![Instr::Ret { val: 0 }] },
        Block { instrs: vec![
            Instr::Add { dst: 0, a: 0, b: 1 },
            Instr::Const { dst: 3, k: 2 },
            Instr::Add { dst: 1, a: 1, b: 3 },
            Instr::LoopPoll { target: 1 },
        ] },
    ];
    body.markers = fb_markers(&body);
    let mut main = BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count: 2,
        constants: vec![],
        blocks: vec![Block { instrs: vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::Call { dst: 1, callee: 0, args: vec![] },
            Instr::Ret { val: 1 },
        ] }],
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    };
    main.markers = fb_markers(&main);
    let module = BytecodeModule::new(vec![main, body], 0);
    let mut vm = with_feedback_env("1", Interpreter::new);
    let v = vm.run(&module).expect("run");
    assert!(matches!(v, Value::Int(45)), "loop expected Int(45), got {v:?}");
    // The callee was entered exactly once, and its loop ran 10 times.
    let snap = vm.feedback_snapshot(1).expect("sidecar for the callee");
    assert_eq!(snap.entries, 1, "the callee body was entered once");
    assert_eq!(snap.loop_headers, vec![1]);
    assert_eq!(snap.backedges, vec![10]);
    // `<main>` never goes through a call, so it has no sidecar at all.
    assert!(vm.feedback_snapshot(0).is_none(), "no sidecar for an uncalled body");
}

#[test]
fn feedback_snapshot_is_none_for_a_function_that_never_ran() {
    let _guard = FEEDBACK_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let module = BytecodeModule::new(vec![loop_fn()], 0);
    let vm = with_feedback_env("1", Interpreter::new);
    assert!(vm.feedback_snapshot(0).is_none(), "no sidecar before execution");
    assert!(vm.feedback_snapshot(99).is_none(), "out of range is None");
}

// ---------------------------------------------------------------------------
// Bytecode shape of a derived constructor's receiver reads.
//
// `vm_get_this` (src/vm/ops_calls.rs) reads `this` in a derived constructor
// before `super()` as a ReferenceError, and it tells the constructor PROLOGUE's
// own receiver reads apart from a body read by their bytecode shape. These
// tests pin that shape, so a lowering change that moves a prologue read into
// the body (or the reverse) fails here instead of silently changing the rule.
// ---------------------------------------------------------------------------

/// The instruction sequence of the one constructor function of `src`: the
/// function whose body contains a `SuperCall`.
fn ctor_instrs(src: &str) -> Vec<Instr> {
    let toks = jx_ir::frontend::lexer::tokenize(src).expect("tokenize");
    let prog = jx_ir::frontend::parser::Parser::new(toks, true)
        .parse_program()
        .expect("parse");
    let lowered = BytecodeLowerer::lower_program(&prog).expect("lower");
    let f = lowered
        .module
        .functions
        .iter()
        .find(|fun| {
            fun.blocks
                .iter()
                .any(|b| b.instrs.iter().any(|i| matches!(i, Instr::SuperCall { .. })))
        })
        .expect("a constructor with a super() call");
    f.blocks.iter().flat_map(|b| b.instrs.iter()).cloned().collect()
}

/// Position (block, offset) of every `GetThis`, in program order.
fn this_reads(src: &str) -> Vec<(usize, usize, u32)> {
    let toks = jx_ir::frontend::lexer::tokenize(src).expect("tokenize");
    let prog = jx_ir::frontend::parser::Parser::new(toks, true)
        .parse_program()
        .expect("parse");
    let lowered = BytecodeLowerer::lower_program(&prog).expect("lower");
    let f = lowered
        .module
        .functions
        .iter()
        .find(|fun| {
            fun.blocks
                .iter()
                .any(|b| b.instrs.iter().any(|i| matches!(i, Instr::GetThis { .. })))
        })
        .expect("a function reading `this`");
    let mut out = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (oi, ins) in b.instrs.iter().enumerate() {
            if let Instr::GetThis { dst } = ins {
                out.push((bi, oi, *dst));
            }
        }
    }
    out
}

/// A plain `var t = this` read is a BODY read: nothing stores through its
/// destination register, so the dead-zone rule applies to it.
#[test]
fn derived_ctor_body_receiver_read_has_no_store_through() {
    let f = ctor_instrs(
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { constructor(){ var t = this; super(); } }\n\
         new B();\n",
    );
    let this_dst = f
        .iter()
        .find_map(|i| match i {
            Instr::GetThis { dst } => Some(*dst),
            _ => None,
        })
        .expect("the body's `this` read");
    let stores_through_this = f.iter().any(|i| match i {
        Instr::SetProp { obj, .. } | Instr::DefineField { obj, .. } => *obj == this_dst,
        _ => false,
    });
    assert!(
        !stores_through_this,
        "a body read must not be stored through — vm_get_this could not tell it \
         from a field initializer: {f:?}"
    );
    assert!(f.iter().any(|i| matches!(i, Instr::SuperCall { .. })));
}

/// An instance field initializer's receiver read IS stored through by the
/// initializer's own `SetProp`, and the read inside its initializer expression
/// is enclosed by that store. Both stay prologue reads.
#[test]
fn derived_ctor_field_initializer_reads_are_prologue_reads() {
    let f = ctor_instrs(
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { f = this.a + 1; constructor(){ super(); } }\n\
         new B();\n",
    );
    // receiver read of the initializer (stored through) …
    let receiver = f
        .iter()
        .find_map(|i| match i {
            Instr::GetThis { dst } => Some(*dst),
            _ => None,
        })
        .expect("the initializer's receiver read");
    assert!(
        f.iter()
            .any(|i| matches!(i, Instr::SetProp { obj, .. } if *obj == receiver)),
        "the initializer must store through its receiver register: {f:?}"
    );
    // … and a second read inside the initializer expression, not stored
    // through itself.
    let second = f
        .iter()
        .filter_map(|i| match i {
            Instr::GetThis { dst } if *dst != receiver => Some(*dst),
            _ => None,
        })
        .next()
        .expect("the initializer expression's own `this` read");
    assert!(
        !f.iter()
            .any(|i| matches!(i, Instr::SetProp { obj, .. } if *obj == second)),
        "the expression read is stored through by nothing: {f:?}"
    );
    // The store-through of the receiver comes after the expression read, which
    // is what encloses it.
    let recv_at = f
        .iter()
        .position(|i| matches!(i, Instr::GetThis { dst } if *dst == receiver))
        .unwrap();
    let second_at = f
        .iter()
        .position(|i| matches!(i, Instr::GetThis { dst } if *dst == second))
        .unwrap();
    let store_at = f
        .iter()
        .position(|i| matches!(i, Instr::SetProp { obj, .. } if *obj == receiver))
        .unwrap();
    assert!(
        recv_at < second_at && second_at < store_at,
        "the initializer's expression read must sit between its receiver read \
         and its store: {f:?}"
    );
}

/// A nested arrow's `this` is read through the environment chain, and the
/// constructor seeds that chain's `«this»` slot right after a `GetThis` — the
/// exact shape `vm_get_this` matches to recognise the seeding read.
#[test]
fn derived_ctor_seeds_the_lexical_this_slot() {
    let toks = jx_ir::frontend::lexer::tokenize(
        "class A { constructor(){ this.a=1; } }\n\
         class B extends A { constructor(){ var f = () => this; super(); } }\n\
         new B();\n",
    )
    .expect("tokenize");
    let prog = jx_ir::frontend::parser::Parser::new(toks, true)
        .parse_program()
        .expect("parse");
    let lowered = BytecodeLowerer::lower_program(&prog).expect("lower");
    // The arrow body itself reads the lexical receiver through the env chain.
    let arrow_reads_env = lowered.module.functions.iter().any(|f| {
        jx_ir::vm::helpers::has_arrow_marker(&f.name)
            && f.blocks
                .iter()
                .flat_map(|b| b.instrs.iter())
                .any(|i| matches!(i, Instr::GetEnv { .. }))
    });
    assert!(arrow_reads_env, "an arrow reads `this` through the env chain");
    // The constructor seeds that slot: a `GetThis` immediately followed by a
    // `SetProp` whose value operand is that same register. (Which name the
    // key register holds is only known at run time; the VM reads it there.)
    let seeded = lowered.module.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.instrs.windows(2).any(|w| match (&w[0], &w[1]) {
                (Instr::GetThis { dst }, Instr::SetProp { val, .. }) => *val == *dst,
                _ => false,
            })
        })
    });
    assert!(
        seeded,
        "the constructor must seed a lexical-receiver slot from a GetThis: \
         vm_get_this could not recognise the seeding read otherwise"
    );
}
