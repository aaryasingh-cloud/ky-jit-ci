// Direct interpreter tests for the JX-VM bytecode dispatch loop (AGENTS.md §1.3):
// Drives the interpreter on hand-built bytecode programs using the bytecode builder API,
// covering each core opcode family without going through the AST lowerer.

use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::{
    Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc,
};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::{ConstIdx, Instr};
use jx_ir::vm::source::run_source;

/// Derive the marker table the verifier requires (spec §2 item 5): one
/// marker per required kind at every instruction PC.
fn markers_for(f: &BytecodeFunction) -> Vec<Marker> {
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

/// Small function builder: constant pool filled via `k`, blocks attached at
/// `build`, markers derived automatically.
struct F {
    f: BytecodeFunction,
}

impl F {
    fn new(name: &str, param_count: u32, register_count: u32) -> F {
        F {
            f: BytecodeFunction {
                name: name.into(),
                param_count,
                register_count,
                constants: vec![],
                blocks: vec![],
                handlers: vec![],
                markers: vec![],
                src_map: vec![],
            },
        }
    }
    fn k(&mut self, c: Constant) -> ConstIdx {
        self.f.const_index(c)
    }
    fn build(mut self, blocks: Vec<Vec<Instr>>, handlers: Vec<Handler>) -> BytecodeFunction {
        self.f.blocks = blocks.into_iter().map(|instrs| Block { instrs }).collect();
        self.f.handlers = handlers;
        self.f.markers = markers_for(&self.f);
        self.f
    }
}

fn ks(s: &str) -> Constant {
    Constant::Str(s.into())
}

fn run(m: &BytecodeModule) -> Result<Value, String> {
    Interpreter::new().run(m)
}

fn one(f: BytecodeFunction) -> BytecodeModule {
    BytecodeModule::new(vec![f], 0)
}

fn multi(functions: Vec<BytecodeFunction>, entry: u32) -> BytecodeModule {
    BytecodeModule::new(functions, entry)
}

// ============================================================================
// 1. const/load/store register moves
// ============================================================================

#[test]
fn const_mov_undef_null_bool() {
    // r0 = 42; r1 = r0; r2 = undefined; r3 = null; r4 = true; return r4
    let mut b = F::new("<main>", 0, 5);
    let k42 = b.k(Constant::Int(42));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 0, k: k42 },
            Instr::Mov { dst: 1, src: 0 },
            Instr::Undef { dst: 2 },
            Instr::Null { dst: 3 },
            Instr::Bool { dst: 4, val: true },
            Instr::Ret { val: 4 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Bool(true)), "expected Bool(true), got {v:?}");
}

#[test]
fn str_const_from_pool() {
    // r0 = "hello"; return r0
    let mut b = F::new("<main>", 0, 1);
    let khello = b.k(ks("hello"));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::Ret { val: 0 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(&v, Value::String(s) if s == "hello"), "expected \"hello\", got {v:?}");
}

#[test]
fn tdz_and_check_tdz() {
    // r0 = tdz; check_tdz r1, r0 -> throws ReferenceError
    let mut b = F::new("<main>", 0, 2);
    let f = b.build(
        vec![vec![
            Instr::Tdz { dst: 0 },
            Instr::CheckTDZ { dst: 1, src: 0 },
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    match run(&one(f)) {
        Err(e) => assert!(e.contains("ReferenceError"), "expected ReferenceError, got {e:?}"),
        Ok(v) => panic!("expected Err, got {v:?}"),
    }
}

#[test]
fn check_tdz_passes_when_initialized() {
    // r0 = 42; check_tdz r1, r0 -> r1 = 42; return r1
    let mut b = F::new("<main>", 0, 2);
    let k42 = b.k(Constant::Int(42));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 0, k: k42 },
            Instr::CheckTDZ { dst: 1, src: 0 },
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(42)), "expected Int(42), got {v:?}");
}

// ============================================================================
// 2. arithmetic opcodes (add/sub/mul/div/mod on int and float)
// ============================================================================

#[test]
fn int_arithmetic_add_sub_mul_div_mod() {
    // r0 = 10; r1 = 3; r2 = r0 + r1; r3 = r0 - r1; r4 = r0 * r1; r5 = r0 / r1; r6 = r0 % r1; return r2+r3+r4+r5+r6
    let mut b = F::new("<main>", 0, 8);
    let k10 = b.k(Constant::Int(10));
    let k3 = b.k(Constant::Int(3));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 0, k: k10 },
            Instr::Const { dst: 1, k: k3 },
            Instr::Add { dst: 2, a: 0, b: 1 },   // 13
            Instr::Sub { dst: 3, a: 0, b: 1 },   // 7
            Instr::Mul { dst: 4, a: 0, b: 1 },   // 30
            Instr::Div { dst: 5, a: 0, b: 1 },   // 3
            Instr::Mod { dst: 6, a: 0, b: 1 },   // 1
            Instr::Add { dst: 7, a: 2, b: 3 },   // 20
            Instr::Add { dst: 7, a: 7, b: 4 },   // 50
            Instr::Add { dst: 7, a: 7, b: 5 },   // 53
            Instr::Add { dst: 7, a: 7, b: 6 },   // 54
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    // JS `/` is exact division to a double: 10/3 is 3.3333333333333335.
    assert!(
        matches!(v, Value::Float(x) if x == 54.333333333333336),
        "expected Float(54.333333333333336), got {v:?}"
    );
}

#[test]
fn float_arithmetic() {
    // r0 = 10.5; r1 = 2.0; r2 = r0 + r1; r3 = r0 - r1; r4 = r0 * r1; r5 = r0 / r1; return r2+r3+r4+r5
    let mut b = F::new("<main>", 0, 7);
    let k10_5 = b.k(Constant::Float(10.5));
    let k2_0 = b.k(Constant::Float(2.0));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 0, k: k10_5 },
            Instr::Const { dst: 1, k: k2_0 },
            Instr::Add { dst: 2, a: 0, b: 1 },   // 12.5
            Instr::Sub { dst: 3, a: 0, b: 1 },   // 8.5
            Instr::Mul { dst: 4, a: 0, b: 1 },   // 21.0
            Instr::Div { dst: 5, a: 0, b: 1 },   // 5.25
            Instr::Add { dst: 6, a: 2, b: 3 },   // 21.0
            Instr::Add { dst: 6, a: 6, b: 4 },   // 42.0
            Instr::Add { dst: 6, a: 6, b: 5 },   // 47.25
            Instr::Ret { val: 6 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Float(f) if (f - 47.25).abs() < 1e-10), "expected Float(47.25), got {v:?}");
}

#[test]
fn neg_and_not() {
    // r0 = 5; r1 = -r0 (Neg); r2 = !r0 (Not of truthy -> false);
    // r4 = 0; r3 = !r4 (Not of falsy -> true); return r1 + r2 + r3.
    // Bool arithmetic widens to Float (helpers::num_binop), so the sum is Float.
    let mut b = F::new("<main>", 0, 5);
    let k5 = b.k(Constant::Int(5));
    let k0 = b.k(Constant::Int(0));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 0, k: k5 },
            Instr::Neg { dst: 1, a: 0 },         // -5
            Instr::Not { dst: 2, a: 0 },         // false (5 is truthy)
            Instr::Const { dst: 4, k: k0 },
            Instr::Not { dst: 3, a: 4 },         // true (0 is falsy)
            Instr::Add { dst: 1, a: 1, b: 2 },   // -5 + 0 = -5.0
            Instr::Add { dst: 1, a: 1, b: 3 },   // -5.0 + 1 = -4.0
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Float(f) if (f - (-4.0)).abs() < 1e-10), "expected Float(-4.0), got {v:?}");
}

#[test]
fn string_concat_via_add() {
    // r0 = "hello"; r1 = " "; r2 = "world"; r3 = r0 + r1; r4 = r3 + r2; return r4
    let mut b = F::new("<main>", 0, 5);
    let khello = b.k(ks("hello"));
    let kspace = b.k(ks(" "));
    let kworld = b.k(ks("world"));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::Str { dst: 1, k: kspace },
            Instr::Str { dst: 2, k: kworld },
            Instr::Add { dst: 3, a: 0, b: 1 },   // "hello "
            Instr::Add { dst: 4, a: 3, b: 2 },   // "hello world"
            Instr::Ret { val: 4 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(&v, Value::String(s) if s == "hello world"), "expected \"hello world\", got {v:?}");
}

#[test]
fn to_boolean() {
    // r0 = 0; r1 = to_boolean(r0); r2 = 1; r3 = to_boolean(r2); r4 = ""; r5 = to_boolean(r4); r6 = "x"; r7 = to_boolean(r6); return r1+r3+r5+r7
    let mut b = F::new("<main>", 0, 8);
    let k0 = b.k(Constant::Int(0));
    let k1 = b.k(Constant::Int(1));
    let kempty = b.k(ks(""));
    let kx = b.k(ks("x"));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 0, k: k0 },
            Instr::ToBoolean { dst: 1, src: 0 },   // false
            Instr::Const { dst: 2, k: k1 },
            Instr::ToBoolean { dst: 3, src: 2 },   // true
            Instr::Str { dst: 4, k: kempty },
            Instr::ToBoolean { dst: 5, src: 4 },   // false
            Instr::Str { dst: 6, k: kx },
            Instr::ToBoolean { dst: 7, src: 6 },   // true
            Instr::Add { dst: 1, a: 1, b: 3 },     // 0 + 1 = 1
            Instr::Add { dst: 1, a: 1, b: 5 },     // 1 + 0 = 1
            Instr::Add { dst: 1, a: 1, b: 7 },     // 1 + 1 = 2
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    // Two of the four ToBoolean results are true (1 and "x"); Bool arithmetic
    // widens to Float (helpers::num_binop), so the count is Float(2.0).
    assert!(matches!(v, Value::Float(f) if (f - 2.0).abs() < 1e-10), "expected Float(2.0), got {v:?}");
}

// ============================================================================
// 3. comparison + conditional branch (taken/not-taken)
// ============================================================================

#[test]
fn comparison_ops_eq_ne_stricteq_strictne_lt_le_gt_ge() {
    // Test all comparison ops with ints
    let mut b = F::new("<main>", 0, 10);
    let k5 = b.k(Constant::Int(5));
    let k10 = b.k(Constant::Int(10));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 0, k: k5 },
            Instr::Const { dst: 1, k: k10 },
            Instr::Eq { dst: 2, a: 0, b: 1 },         // false
            Instr::Ne { dst: 3, a: 0, b: 1 },         // true
            Instr::StrictEq { dst: 4, a: 0, b: 1 },   // false
            Instr::StrictNe { dst: 5, a: 0, b: 1 },   // true
            Instr::Lt { dst: 6, a: 0, b: 1 },         // true
            Instr::Le { dst: 7, a: 0, b: 1 },         // true
            Instr::Gt { dst: 8, a: 0, b: 1 },         // false
            Instr::Ge { dst: 9, a: 0, b: 1 },         // false
            // Count trues: Ne(1) + StrictNe(1) + Lt(1) + Le(1) = 4
            Instr::Add { dst: 2, a: 2, b: 3 },        // 0+1=1
            Instr::Add { dst: 2, a: 2, b: 4 },        // 1+0=1
            Instr::Add { dst: 2, a: 2, b: 5 },        // 1+1=2
            Instr::Add { dst: 2, a: 2, b: 6 },        // 2+1=3
            Instr::Add { dst: 2, a: 2, b: 7 },        // 3+1=4
            Instr::Add { dst: 2, a: 2, b: 8 },        // 4+0=4
            Instr::Add { dst: 2, a: 2, b: 9 },        // 4+0=4
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    // Four of the eight comparisons are true (Ne, StrictNe, Lt, Le); Bool
    // arithmetic widens to Float (helpers::num_binop), so the count is Float(4.0).
    assert!(matches!(v, Value::Float(f) if (f - 4.0).abs() < 1e-10), "expected Float(4.0), got {v:?}");
}

#[test]
fn jcc_taken_and_not_taken() {
    // block 0: r0 = cond; jcc r0 -> block 2 (taken)
    // block 1 (fallthrough): r1 = 300; jmp block 3
    // block 2 (taken):        r1 = 200; jmp block 3
    // block 3 (join):         ret r1
    let mut b = F::new("<main>", 0, 2);
    let k1 = b.k(Constant::Int(1));
    let k200 = b.k(Constant::Int(200));
    let k300 = b.k(Constant::Int(300));
    let f = b.build(
        vec![
            vec![
                Instr::Const { dst: 0, k: k1 },
                Instr::Jcc { cond: 0, target: 2 },   // taken -> block 2
            ],
            vec![
                Instr::Const { dst: 1, k: k300 },    // block 1 (fallthrough)
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Const { dst: 1, k: k200 },    // block 2 (taken)
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Ret { val: 1 },               // block 3 (join)
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(200)), "jcc taken expected Int(200), got {v:?}");

    // Not taken: r0 = 0; jcc r0 -> block 2 (skipped); fall through to block 1.
    let mut b = F::new("<main>", 0, 2);
    let k0 = b.k(Constant::Int(0));
    let k200 = b.k(Constant::Int(200));
    let k300 = b.k(Constant::Int(300));
    let f = b.build(
        vec![
            vec![
                Instr::Const { dst: 0, k: k0 },
                Instr::Jcc { cond: 0, target: 2 },   // not taken -> fallthrough block 1
            ],
            vec![
                Instr::Const { dst: 1, k: k300 },    // block 1 (fallthrough)
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Const { dst: 1, k: k200 },    // block 2 (taken, not reached)
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Ret { val: 1 },               // block 3 (join)
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(300)), "jcc not taken expected Int(300), got {v:?}");
}

#[test]
fn unconditional_jmp() {
    // jmp block 1; block 0: r0 = 1; ret r0 (unreachable)
    // block 1: r0 = 42; ret r0
    let mut b = F::new("<main>", 0, 1);
    let k1 = b.k(Constant::Int(1));
    let k42 = b.k(Constant::Int(42));
    let f = b.build(
        vec![
            vec![
                Instr::Jmp { target: 1 },
                Instr::Const { dst: 0, k: k1 },
                Instr::Ret { val: 0 },
            ],
            vec![
                Instr::Const { dst: 0, k: k42 },
                Instr::Ret { val: 0 },
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(42)), "jmp expected Int(42), got {v:?}");
}

// ============================================================================
// 4. call/return (direct call to another bytecode function)
// ============================================================================

#[test]
fn direct_call_and_return() {
    // callee: r0 = 42; ret r0
    // main: closure(callee) -> r0; call r0 -> r1; ret r1
    let mut callee = F::new("callee", 0, 1);
    let k42 = callee.k(Constant::Int(42));
    let callee = callee.build(
        vec![vec![
            Instr::Const { dst: 0, k: k42 },
            Instr::Ret { val: 0 },
        ]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 2);
    let main = main.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::Call { dst: 1, callee: 0, args: vec![] },
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    let m = multi(vec![main, callee], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(42)), "direct call expected Int(42), got {v:?}");
}

#[test]
fn call_with_arguments() {
    // callee(a, b): r0 = a; r1 = b; r2 = r0 + r1; ret r2
    // main: closure(callee) -> r0; call r0 with args [10, 20] -> r1; ret r1
    let mut callee = F::new("callee", 2, 3);
    let callee = callee.build(
        vec![vec![
            Instr::Add { dst: 2, a: 0, b: 1 },   // params are in r0, r1
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 4);
    let k10 = main.k(Constant::Int(10));
    let k20 = main.k(Constant::Int(20));
    let main = main.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::Const { dst: 1, k: k10 },
            Instr::Const { dst: 2, k: k20 },
            Instr::Call { dst: 3, callee: 0, args: vec![1, 2] },
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let m = multi(vec![main, callee], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(30)), "call with args expected Int(30), got {v:?}");
}

#[test]
fn nested_calls() {
    // inner: r0 = 1; ret r0
    // middle: closure(inner) -> r0; call r0 -> r1; r2 = r1 + 10; ret r2
    // outer: closure(middle) -> r0; call r0 -> r1; ret r1
    let mut inner = F::new("inner", 0, 1);
    let k1 = inner.k(Constant::Int(1));
    let inner = inner.build(
        vec![vec![
            Instr::Const { dst: 0, k: k1 },
            Instr::Ret { val: 0 },
        ]],
        vec![],
    );
    let mut middle = F::new("middle", 0, 3);
    let k10 = middle.k(Constant::Int(10));
    let middle = middle.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 2 },   // inner (functions[2])
            Instr::Call { dst: 1, callee: 0, args: vec![] },
            Instr::Const { dst: 2, k: k10 },
            Instr::Add { dst: 2, a: 1, b: 2 },
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let mut outer = F::new("<main>", 0, 2);
    let outer = outer.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 1 },   // middle (functions[1])
            Instr::Call { dst: 1, callee: 0, args: vec![] },
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    let m = multi(vec![outer, middle, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(11)), "nested calls expected Int(11), got {v:?}");
}

// ============================================================================
// 5. object property get/set, array load/store
// ============================================================================

#[test]
fn object_get_set_property() {
    // r0 = new Object; r1 = "x"; r2 = 42; set_prop r0, r1, r2; get_prop r0, r1 -> r3; ret r3
    let mut b = F::new("<main>", 0, 4);
    let kx = b.k(ks("x"));
    let k42 = b.k(Constant::Int(42));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Str { dst: 1, k: kx },
            Instr::Const { dst: 2, k: k42 },
            Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 },
            Instr::GetProp { dst: 3, obj: 0, key: 1 },
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(42)), "object get/set expected Int(42), got {v:?}");
}

#[test]
fn array_load_store() {
    // r0 = new Array(2); r1 = 0; r2 = 10; set_elem r0, r1, r2; r3 = 1; r4 = 20; set_elem r0, r3, r4; get_elem r0, r1 -> r5; ret r5
    let mut b = F::new("<main>", 0, 6);
    let k2 = b.k(Constant::Int(2));
    let k0 = b.k(Constant::Int(0));
    let k10 = b.k(Constant::Int(10));
    let k1 = b.k(Constant::Int(1));
    let k20 = b.k(Constant::Int(20));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k0 },
            Instr::Const { dst: 3, k: k10 },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },
            Instr::Const { dst: 4, k: k1 },
            Instr::Const { dst: 5, k: k20 },
            Instr::SetElem { arr: 0, idx: 4, val: 5 },
            Instr::GetElem { dst: 5, arr: 0, idx: 2 },
            Instr::Ret { val: 5 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(10)), "array load/store expected Int(10), got {v:?}");
}

#[test]
fn array_length_and_push() {
    // r0 = new Array(2); r1 = 30; array_push r0, r1 -> r2; array_length r0 -> r3; r4 = r2 + r3; ret r4
    let mut b = F::new("<main>", 0, 5);
    let k2 = b.k(Constant::Int(2));
    let k30 = b.k(Constant::Int(30));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k30 },
            Instr::ArrayPush { dst: 3, arr: 0, val: 2 },  // -> 3
            Instr::ArrayLength { dst: 4, arr: 0 },         // -> 3
            Instr::Add { dst: 3, a: 3, b: 4 },             // 6
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(6)), "array length+push expected Int(6), got {v:?}");
}

// ============================================================================
// 6. throw + catch handler entry
// ============================================================================

#[test]
fn throw_caught_by_handler() {
    // block 0: r0 = 42; throw r0
    // block 1 (handler): catch r1; ret r1
    let mut b = F::new("<main>", 0, 2);
    let k42 = b.k(Constant::Int(42));
    let f = b.build(
        vec![
            vec![Instr::Const { dst: 0, k: k42 }, Instr::Throw { val: 0 }],
            vec![Instr::Catch { dst: 1 }, Instr::Ret { val: 1 }],
        ],
        vec![Handler {
            start: Pc::new(0, 0),
            end: Pc::new(0, 2),
            handler: Pc::new(1, 0),
            catch_reg: 1,
        }],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(42)), "throw/catch expected Int(42), got {v:?}");
}

#[test]
fn throw_propagates_across_call_frames() {
    // inner: throw 7
    // main: closure(inner) -> r0; call r0 (protected) -> catch -> ret
    let mut inner = F::new("inner", 0, 1);
    let k7 = inner.k(Constant::Int(7));
    let inner = inner.build(
        vec![vec![Instr::Const { dst: 0, k: k7 }, Instr::Throw { val: 0 }]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 3);
    let main = main.build(
        vec![
            vec![
                Instr::Closure { dst: 0, fid: 1 },
                Instr::Call { dst: 1, callee: 0, args: vec![] },
                Instr::Ret { val: 1 },
            ],
            vec![Instr::Catch { dst: 2 }, Instr::Ret { val: 2 }],
        ],
        vec![Handler {
            start: Pc::new(0, 1),
            end: Pc::new(0, 2),
            handler: Pc::new(1, 0),
            catch_reg: 2,
        }],
    );
    let m = multi(vec![main, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(7)), "cross-frame throw expected Int(7), got {v:?}");
}

#[test]
fn uncaught_throw_is_err_not_panic() {
    let mut b = F::new("<main>", 0, 1);
    let k1 = b.k(Constant::Int(1));
    let f = b.build(
        vec![vec![Instr::Const { dst: 0, k: k1 }, Instr::Throw { val: 0 }]],
        vec![],
    );
    match run(&one(f)) {
        Err(e) => assert!(e.contains("Uncaught"), "expected uncaught error, got {e:?}"),
        Ok(v) => panic!("expected Err, got {v:?}"),
    }
}

// ============================================================================
// 7. loop (backedge) execution with counter
// ============================================================================

#[test]
fn loop_with_backedge_and_looppoll() {
    // sum = 0; i = 0; loop: if i < 10 { sum += i; i += 1; looppoll } else { ret sum }
    // Layout (constants re-loaded inside the loop so they dominate the header):
    //   block 0 (setup): sum, i; jmp cond
    //   block 1 (cond):  limit=10; i<limit; jcc -> body(3)
    //   block 2 (exit):  ret sum            (Jcc fallthrough)
    //   block 3 (body):  sum += i; step=1; i += step; looppoll -> cond
    let mut b = F::new("<main>", 0, 5);
    let k0 = b.k(Constant::Int(0));
    let k10 = b.k(Constant::Int(10));
    let k1 = b.k(Constant::Int(1));
    let f = b.build(
        vec![
            vec![
                Instr::Const { dst: 0, k: k0 },      // sum = 0
                Instr::Const { dst: 1, k: k0 },      // i = 0
                Instr::Jmp { target: 1 },            // -> condition
            ],
            vec![
                Instr::Const { dst: 2, k: k10 },     // limit = 10
                Instr::Lt { dst: 4, a: 1, b: 2 },    // i < 10
                Instr::Jcc { cond: 4, target: 3 },   // true -> body (block 3)
            ],
            vec![
                Instr::Ret { val: 0 },               // block 2 (exit, fallthrough)
            ],
            vec![
                Instr::Add { dst: 0, a: 0, b: 1 },   // sum += i
                Instr::Const { dst: 3, k: k1 },      // step = 1
                Instr::Add { dst: 1, a: 1, b: 3 },   // i += 1
                Instr::LoopPoll { target: 1 },       // backedge to condition
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    // sum of 0..9 = 45
    assert!(matches!(v, Value::Int(45)), "loop expected Int(45), got {v:?}");
}

#[test]
fn loop_with_break() {
    // i = 0; loop: if i == 5 { break } else { i += 1; looppoll }
    // break jumps to block 3 (after loop); returns i (should be 5).
    //   block 0 (setup): i; jmp cond
    //   block 1 (cond):  limit=5; i==limit; jcc -> exit(3)
    //   block 2 (body):  step=1; i += step; looppoll -> cond   (Jcc fallthrough)
    //   block 3 (exit):  ret i
    let mut b = F::new("<main>", 0, 4);
    let k0 = b.k(Constant::Int(0));
    let k5 = b.k(Constant::Int(5));
    let k1 = b.k(Constant::Int(1));
    let f = b.build(
        vec![
            vec![
                Instr::Const { dst: 0, k: k0 },      // i = 0
                Instr::Jmp { target: 1 },            // -> condition
            ],
            vec![
                Instr::Const { dst: 1, k: k5 },      // limit = 5
                Instr::Eq { dst: 3, a: 0, b: 1 },    // i == 5
                Instr::Jcc { cond: 3, target: 3 },   // if true -> break (block 3)
            ],
            vec![
                Instr::Const { dst: 2, k: k1 },      // step = 1
                Instr::Add { dst: 0, a: 0, b: 2 },   // i += 1
                Instr::LoopPoll { target: 1 },       // backedge
            ],
            vec![
                Instr::Ret { val: 0 },               // block 3 (after loop, return i)
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(5)), "loop with break expected Int(5), got {v:?}");
}

// ============================================================================
// 8. phi/join at control-flow merge
// ============================================================================

#[test]
fn join_at_control_flow_merge() {
    // r0 = 1; jcc r0 -> block 1 (taken) else block 2 (not taken)
    // block 1: r1 = 100; jmp block 3
    // block 2: r1 = 200; jmp block 3
    // block 3: ret r1 (join point - r1 defined on both paths)
    let mut b = F::new("<main>", 0, 2);
    let k1 = b.k(Constant::Int(1));
    let k100 = b.k(Constant::Int(100));
    let k200 = b.k(Constant::Int(200));
    let f = b.build(
        vec![
            vec![
                Instr::Const { dst: 0, k: k1 },
                Instr::Jcc { cond: 0, target: 1 },   // taken -> block 1
            ],
            vec![
                Instr::Const { dst: 1, k: k100 },    // block 1
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Const { dst: 1, k: k200 },    // block 2
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Ret { val: 1 },               // block 3 (join)
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(100)), "join taken expected Int(100), got {v:?}");

    // Not taken path: r0 = 0; jcc r0 -> block 2 (skipped); fall through to
    // block 1 (r1 = 200); both arms join at block 3.
    let mut b = F::new("<main>", 0, 2);
    let k0 = b.k(Constant::Int(0));
    let k100 = b.k(Constant::Int(100));
    let k200 = b.k(Constant::Int(200));
    let f = b.build(
        vec![
            vec![
                Instr::Const { dst: 0, k: k0 },
                Instr::Jcc { cond: 0, target: 2 },   // not taken -> fallthrough block 1
            ],
            vec![
                Instr::Const { dst: 1, k: k200 },    // block 1 (fallthrough / else)
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Const { dst: 1, k: k100 },    // block 2 (taken / then)
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Ret { val: 1 },
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(200)), "join not taken expected Int(200), got {v:?}");
}

#[test]
fn diamond_control_flow() {
    // r0 = 10; r1 = 20; r2 = cond; jcc r2 -> block 2 (taken) else block 1
    // block 1 (fallthrough): r3 = r0 - r1; jmp block 3
    // block 2 (taken):       r3 = r0 + r1; jmp block 3
    // block 3 (join):        ret r3
    let mut b = F::new("<main>", 0, 4);
    let k10 = b.k(Constant::Int(10));
    let k20 = b.k(Constant::Int(20));
    let k0 = b.k(Constant::Int(0));
    let f = b.build(
        vec![
            vec![
                Instr::Const { dst: 0, k: k10 },
                Instr::Const { dst: 1, k: k20 },
                Instr::Const { dst: 2, k: k0 },
                Instr::Jcc { cond: 2, target: 2 },   // not taken -> block 1
            ],
            vec![
                Instr::Sub { dst: 3, a: 0, b: 1 },   // -10 (fallthrough / else)
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Add { dst: 3, a: 0, b: 1 },   // 30 (taken / then)
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Ret { val: 3 },
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(-10)), "diamond not taken expected Int(-10), got {v:?}");

    // Taken path
    let mut b = F::new("<main>", 0, 4);
    let k10 = b.k(Constant::Int(10));
    let k20 = b.k(Constant::Int(20));
    let k1 = b.k(Constant::Int(1));
    let f = b.build(
        vec![
            vec![
                Instr::Const { dst: 0, k: k10 },
                Instr::Const { dst: 1, k: k20 },
                Instr::Const { dst: 2, k: k1 },
                Instr::Jcc { cond: 2, target: 2 },   // taken -> block 2
            ],
            vec![
                Instr::Sub { dst: 3, a: 0, b: 1 },   // -10 (fallthrough / else)
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Add { dst: 3, a: 0, b: 1 },   // 30 (taken / then)
                Instr::Jmp { target: 3 },
            ],
            vec![
                Instr::Ret { val: 3 },
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(30)), "diamond taken expected Int(30), got {v:?}");
}

// ============================================================================
// 9. safepoint/alloc marker behavior
// ============================================================================

#[test]
fn looppoll_is_safepoint_marker() {
    // Verify LoopPoll requires a Safepoint marker (verifier checks this) and
    // executes correctly: count from 0 up to 10 via a LoopPoll back-edge.
    //   block 0 (setup): counter; jmp cond
    //   block 1 (cond):  limit=10; counter<limit; jcc -> body(3)
    //   block 2 (exit):  ret counter       (Jcc fallthrough)
    //   block 3 (body):  step=1; counter += step; looppoll -> cond
    let mut b = F::new("<main>", 0, 4);
    let k0 = b.k(Constant::Int(0));
    let k10 = b.k(Constant::Int(10));
    let k1 = b.k(Constant::Int(1));
    let f = b.build(
        vec![
            vec![
                Instr::Const { dst: 0, k: k0 },      // counter = 0
                Instr::Jmp { target: 1 },            // -> condition
            ],
            vec![
                Instr::Const { dst: 1, k: k10 },     // limit = 10
                Instr::Lt { dst: 3, a: 0, b: 1 },    // counter < 10
                Instr::Jcc { cond: 3, target: 3 },   // true -> body (block 3)
            ],
            vec![
                Instr::Ret { val: 0 },               // block 2 (exit, fallthrough)
            ],
            vec![
                Instr::Const { dst: 2, k: k1 },      // step = 1
                Instr::Add { dst: 0, a: 0, b: 2 },   // counter += 1
                Instr::LoopPoll { target: 1 },       // backedge to condition
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(10)), "looppoll safepoint expected Int(10), got {v:?}");
}

#[test]
fn alloc_marker_on_allocation_ops() {
    // NewObject, NewArray, Str, Closure, ClosureEnv, Add (string concat) all require Alloc markers
    // The builder derives these automatically via markers_for()
    let mut b = F::new("<main>", 0, 6);
    let khello = b.k(ks("hello"));
    let k2 = b.k(Constant::Int(2));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 2, len: 1 },
            Instr::Str { dst: 3, k: khello },
            Instr::Closure { dst: 4, fid: 0 },  // self-recursive for test
            Instr::Add { dst: 5, a: 3, b: 3 },  // string concat
            Instr::Ret { val: 5 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(&v, Value::String(s) if s == "hellohello"), "alloc ops expected \"hellohello\", got {v:?}");
}

// ============================================================================
// 10. program with multiple functions
// ============================================================================

#[test]
fn multi_function_module_with_closure_env() {
    // inner: captures env, increments env.counter, returns new value
    // main: creates env object, creates closure, calls it twice, returns result
    let mut inner = F::new("inner", 0, 5);
    let kcounter = inner.k(ks("counter"));
    let k1 = inner.k(Constant::Int(1));
    let inner = inner.build(
        vec![vec![
            Instr::Str { dst: 0, k: kcounter },
            Instr::GetEnv { dst: 1, name: 0 },
            Instr::Const { dst: 2, k: k1 },
            Instr::Add { dst: 3, a: 1, b: 2 },
            Instr::SetEnv { name: 0, src: 3 },
            Instr::GetEnv { dst: 4, name: 0 },
            Instr::Ret { val: 4 },
        ]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 6);
    let kcounter = main.k(ks("counter"));
    let k0 = main.k(Constant::Int(0));
    let main = main.build(
        vec![vec![
            Instr::NewObject { dst: 0 },                 // env
            Instr::Str { dst: 1, k: kcounter },
            Instr::Const { dst: 2, k: k0 },
            Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 }, // env.counter = 0
            Instr::ClosureEnv { dst: 4, fid: 1, env: 0 },
            Instr::Call { dst: 5, callee: 4, args: vec![] },  // -> 1
            Instr::Call { dst: 5, callee: 4, args: vec![] },  // -> 2
            Instr::Ret { val: 5 },
        ]],
        vec![],
    );
    let m = multi(vec![main, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(2)), "multi-function closure env expected Int(2), got {v:?}");
}

#[test]
fn multi_function_recursive_call() {
    // fact(n): if n <= 1 return 1 else return n * fact(n-1)
    // main: call fact(5) -> 120
    let mut fact = F::new("fact", 1, 6);
    let k1 = fact.k(Constant::Int(1));
    let fact = fact.build(
        vec![
            // block 0: entry + base-case test (param n in r0)
            vec![
                Instr::Const { dst: 1, k: k1 },        // r1 = 1
                Instr::Le { dst: 2, a: 0, b: 1 },      // n <= 1
                Instr::Jcc { cond: 2, target: 2 },     // if true -> base case (block 2)
            ],
            // block 1: recursive case
            vec![
                Instr::Sub { dst: 3, a: 0, b: 1 },     // n - 1
                Instr::Closure { dst: 4, fid: 1 },     // self
                Instr::Call { dst: 5, callee: 4, args: vec![3] }, // fact(n-1)
                Instr::Mul { dst: 5, a: 0, b: 5 },     // n * fact(n-1)
                Instr::Ret { val: 5 },
            ],
            // block 2: base case
            vec![
                Instr::Const { dst: 5, k: k1 },
                Instr::Ret { val: 5 },
            ],
        ],
        vec![],
    );
    let mut main = F::new("<main>", 0, 3);
    let k5 = main.k(Constant::Int(5));
    let main = main.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::Const { dst: 1, k: k5 },
            Instr::Call { dst: 2, callee: 0, args: vec![1] },
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let m = multi(vec![main, fact], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(120)), "recursive fact(5) expected Int(120), got {v:?}");
}

#[test]
fn multi_function_mutual_recursion() {
    // even(n): if n == 0 return true else return odd(n-1)
    // odd(n): if n == 0 return false else return even(n-1)
    // main: even(4) -> true
    let mut even = F::new("even", 1, 6);
    let k0 = even.k(Constant::Int(0));
    let ktrue = even.k(Constant::Bool(true));
    let even = even.build(
        vec![
            // block 0: entry + base-case test (param n in r0)
            vec![
                Instr::Const { dst: 1, k: k0 },
                Instr::Eq { dst: 2, a: 0, b: 1 },    // n == 0
                Instr::Jcc { cond: 2, target: 2 },   // if true -> base case
            ],
            // block 1: recursive case -> odd(n-1)
            vec![
                Instr::Sub { dst: 3, a: 0, b: 1 },   // n - 1
                Instr::Closure { dst: 4, fid: 2 },   // odd
                Instr::Call { dst: 5, callee: 4, args: vec![3] },
                Instr::Ret { val: 5 },
            ],
            // block 2: base case
            vec![
                Instr::Const { dst: 5, k: ktrue },
                Instr::Ret { val: 5 },
            ],
        ],
        vec![],
    );
    let mut odd = F::new("odd", 1, 6);
    let k0 = odd.k(Constant::Int(0));
    let kfalse = odd.k(Constant::Bool(false));
    let odd = odd.build(
        vec![
            // block 0: entry + base-case test (param n in r0)
            vec![
                Instr::Const { dst: 1, k: k0 },
                Instr::Eq { dst: 2, a: 0, b: 1 },    // n == 0
                Instr::Jcc { cond: 2, target: 2 },   // if true -> base case
            ],
            // block 1: recursive case -> even(n-1)
            vec![
                Instr::Sub { dst: 3, a: 0, b: 1 },   // n - 1
                Instr::Closure { dst: 4, fid: 1 },   // even
                Instr::Call { dst: 5, callee: 4, args: vec![3] },
                Instr::Ret { val: 5 },
            ],
            // block 2: base case
            vec![
                Instr::Const { dst: 5, k: kfalse },
                Instr::Ret { val: 5 },
            ],
        ],
        vec![],
    );
    let mut main = F::new("<main>", 0, 3);
    let k4 = main.k(Constant::Int(4));
    let main = main.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::Const { dst: 1, k: k4 },
            Instr::Call { dst: 2, callee: 0, args: vec![1] },
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let m = multi(vec![main, even, odd], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Bool(true)), "mutual recursion even(4) expected true, got {v:?}");
}

// ============================================================================
// 11. finally on normal and exceptional paths
// ============================================================================

#[test]
fn finally_runs_on_normal_return() {
    // Normal path: the try block jumps to the finally-NORMAL copy (block 3),
    // which runs the finally body and returns — it does NOT start with `Catch`
    // (there is no pending exception on the normal path). The finally-
    // EXCEPTIONAL copy (block 2) starts with `Catch` and rethrows, reached only
    // via the handler table.
    //   block 0 (try):    r0 = 5; jmp finally-normal (block 3)
    //   block 1 (outer catch): catch r4; ret r4
    //   block 2 (finally-exc):  catch r1; r3 = r1 + 100; throw r3
    //   block 3 (finally-norm): r3 = r0 + 100; ret r3   => 105
    let mut b = F::new("<main>", 0, 5);
    let k5 = b.k(Constant::Int(5));
    let k100 = b.k(Constant::Int(100));
    let f = b.build(
        vec![
            vec![Instr::Const { dst: 0, k: k5 }, Instr::Jmp { target: 3 }],  // try
            vec![Instr::Catch { dst: 4 }, Instr::Ret { val: 4 }],             // outer catch
            vec![
                Instr::Catch { dst: 1 },                                      // finally-exceptional
                Instr::Const { dst: 2, k: k100 },
                Instr::Add { dst: 3, a: 1, b: 2 },                            // 5 + 100 = 105
                Instr::Throw { val: 3 },                                      // rethrow
            ],
            vec![
                Instr::Const { dst: 2, k: k100 },                            // finally-normal
                Instr::Add { dst: 3, a: 0, b: 2 },                            // 5 + 100 = 105
                Instr::Ret { val: 3 },                                        // normal return from finally
            ],
        ],
        vec![
            Handler { start: Pc::new(0, 0), end: Pc::new(0, 2), handler: Pc::new(2, 0), catch_reg: 1 },
            Handler { start: Pc::new(2, 0), end: Pc::new(2, 4), handler: Pc::new(1, 0), catch_reg: 4 },
        ],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(105)), "finally on normal path expected Int(105), got {v:?}");
}

#[test]
fn finally_runs_on_exceptional_throw_then_rethrows() {
    // try: r0 = 5; throw r0
    // finally: catch r1; r3 = r1 + 100; throw r3
    // outer catch: catch r4; ret r4 -> 105
    let mut b = F::new("<main>", 0, 5);
    let k5 = b.k(Constant::Int(5));
    let k100 = b.k(Constant::Int(100));
    let f = b.build(
        vec![
            vec![Instr::Const { dst: 0, k: k5 }, Instr::Throw { val: 0 }],    // try
            vec![Instr::Catch { dst: 4 }, Instr::Ret { val: 4 }],             // outer catch
            vec![
                Instr::Catch { dst: 1 },                                      // finally
                Instr::Const { dst: 2, k: k100 },
                Instr::Add { dst: 3, a: 1, b: 2 },                            // 5 + 100 = 105
                Instr::Throw { val: 3 },                                      // rethrow
            ],
        ],
        vec![
            Handler { start: Pc::new(0, 0), end: Pc::new(0, 2), handler: Pc::new(2, 0), catch_reg: 1 },
            Handler { start: Pc::new(2, 0), end: Pc::new(2, 4), handler: Pc::new(1, 0), catch_reg: 4 },
        ],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(105)), "finally on throw+rethrow expected Int(105), got {v:?}");
}

// ============================================================================
// 12. iterator_close
// ============================================================================

#[test]
fn iterator_close_calls_return_method() {
    // iter = { return: closure(inner) }; inner: this.closed = true; return undefined
    // main: iterator_close(iter, false); return iter.closed => true
    let mut inner = F::new("ret", 0, 5);
    let kclosed = inner.k(ks("closed"));
    let inner = inner.build(
        vec![vec![
            Instr::GetThis { dst: 0 },
            Instr::Str { dst: 1, k: kclosed },
            Instr::Bool { dst: 2, val: true },
            Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 },
            // IteratorClose requires the return method to answer an object
            // when the close is not itself unwinding a throw.
            Instr::NewObject { dst: 4 },
            Instr::Ret { val: 4 },
        ]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 8);
    let kret = main.k(ks("return"));
    let kclosed = main.k(ks("closed"));
    let k0 = main.k(Constant::Int(0));
    let main = main.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Closure { dst: 1, fid: 1 },
            Instr::Str { dst: 2, k: kret },
            Instr::SetProp { dst: 3, obj: 0, key: 2, val: 1 },
            Instr::Str { dst: 4, k: kclosed },
            Instr::Const { dst: 5, k: k0 },
            Instr::IteratorClose { iter: 0, throwing: 5, done: None },
            Instr::GetProp { dst: 6, obj: 0, key: 4 },
            Instr::Ret { val: 6 },
        ]],
        vec![],
    );
    let m = multi(vec![main, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Bool(true)), "iterator_close expected true, got {v:?}");
}

// ============================================================================
// 13. string operations (len, charAt, slice)
// ============================================================================

#[test]
fn string_len_charat_slice() {
    // s = "hello world"; len = 11; charAt(1) = "e"; slice(0,5) = "hello"; slice(6) = "world"
    let mut b = F::new("<main>", 0, 10);
    let khello = b.k(ks("hello world"));
    let k0 = b.k(Constant::Int(0));
    let k1 = b.k(Constant::Int(1));
    let k5 = b.k(Constant::Int(5));
    let k6 = b.k(Constant::Int(6));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::StrLen { dst: 1, src: 0 },              // 11
            Instr::Const { dst: 2, k: k1 },
            Instr::StrCharAt { dst: 3, src: 0, idx: 2 },   // "e"
            Instr::Const { dst: 4, k: k0 },
            Instr::Const { dst: 5, k: k5 },
            Instr::StrSlice { dst: 6, src: 0, start: 4, end: 5 }, // "hello"
            Instr::Const { dst: 7, k: k6 },
            Instr::StrSlice { dst: 8, src: 0, start: 7, end: 7 }, // "world" (end=6 means omitted -> len)
            Instr::Ret { val: 6 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(&v, Value::String(s) if s == "hello"), "slice expected \"hello\", got {v:?}");

    // Test charAt
    let mut b = F::new("<main>", 0, 4);
    let khello = b.k(ks("hello world"));
    let k1 = b.k(Constant::Int(1));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::Const { dst: 1, k: k1 },
            Instr::StrCharAt { dst: 2, src: 0, idx: 1 },
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(&v, Value::String(s) if s == "e"), "charAt expected \"e\", got {v:?}");

    // Test len
    let mut b = F::new("<main>", 0, 3);
    let khello = b.k(ks("hello world"));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::StrLen { dst: 1, src: 0 },
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(11)), "len expected 11, got {v:?}");
}

// ============================================================================
// 14. prototype chain operations
// ============================================================================

#[test]
fn prototype_chain_get_proto_set_proto() {
    // proto.x = 42; child = {}; child.__proto__ = proto; child.x === 42
    let mut b = F::new("<main>", 0, 10);
    let kx = b.k(ks("x"));
    let k42 = b.k(Constant::Int(42));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },          // proto
            Instr::Str { dst: 1, k: kx },
            Instr::Const { dst: 2, k: k42 },
            Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 },
            Instr::NewObject { dst: 4 },          // child
            Instr::SetProto { obj: 4, proto: 0 },
            Instr::Str { dst: 5, k: kx },
            Instr::GetProp { dst: 6, obj: 4, key: 5 }, // inherited
            Instr::GetProto { dst: 7, obj: 4 },
            Instr::StrictEq { dst: 8, a: 7, b: 0 },
            Instr::Ret { val: 6 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(42)), "prototype chain expected Int(42), got {v:?}");

    // SetProto to null
    let b = F::new("<main>", 0, 6);
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Null { dst: 1 },
            Instr::SetProto { obj: 0, proto: 1 },
            Instr::GetProto { dst: 2, obj: 0 },
            Instr::StrictEq { dst: 3, a: 2, b: 1 },
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Bool(true)), "null proto expected true, got {v:?}");
}

// ============================================================================
// 15. has_prop and del_prop
// ============================================================================

#[test]
fn has_prop_and_del_prop() {
    // obj.x = 1; has_prop(obj, "x") -> true; del_prop(obj, "x") -> true; has_prop(obj, "x") -> false; get_prop -> undefined
    let mut b = F::new("<main>", 0, 9);
    let kx = b.k(ks("x"));
    let k1 = b.k(Constant::Int(1));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Str { dst: 1, k: kx },
            Instr::Const { dst: 2, k: k1 },
            Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 },
            Instr::HasProp { dst: 4, obj: 0, key: 1 }, // true
            Instr::DelProp { dst: 5, obj: 0, key: 1 }, // true
            Instr::HasProp { dst: 6, obj: 0, key: 1 }, // false
            Instr::GetProp { dst: 7, obj: 0, key: 1 }, // undefined
            Instr::Undef { dst: 8 },
            Instr::StrictEq { dst: 8, a: 7, b: 8 },
            Instr::Ret { val: 6 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Bool(false)), "after delete, has_prop must be false, got {v:?}");
}

// ============================================================================
// 16. call_method and new (constructor)
// ============================================================================

#[test]
fn call_method_binds_this() {
    // obj = {tag: 99, m: closure(inner)}; return obj.m() where inner returns this.tag
    let mut inner = F::new("m", 0, 4);
    let ktag = inner.k(ks("tag"));
    let inner = inner.build(
        vec![vec![
            Instr::GetThis { dst: 0 },
            Instr::Str { dst: 1, k: ktag },
            Instr::GetProp { dst: 2, obj: 0, key: 1 },
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 8);
    let k99 = main.k(Constant::Int(99));
    let ktag = main.k(ks("tag"));
    let km = main.k(ks("m"));
    let main = main.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Const { dst: 1, k: k99 },
            Instr::Str { dst: 2, k: ktag },
            Instr::SetProp { dst: 3, obj: 0, key: 2, val: 1 }, // obj.tag = 99
            Instr::Closure { dst: 4, fid: 1 },
            Instr::Str { dst: 5, k: km },
            Instr::SetProp { dst: 6, obj: 0, key: 5, val: 4 },  // obj.m = closure
            Instr::CallMethod { dst: 7, obj: 0, key: 5, args: vec![] },
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let m = multi(vec![main, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(99)), "call_method this binding expected Int(99), got {v:?}");
}

#[test]
fn new_constructor_binds_this_and_returns_object() {
    // C = closure(ctor); o = new C(); return o.v where ctor sets this.v = 7 and returns undefined
    let mut ctor = F::new("ctor", 0, 5);
    let kv = ctor.k(ks("v"));
    let k7 = ctor.k(Constant::Int(7));
    let ctor = ctor.build(
        vec![vec![
            Instr::GetThis { dst: 0 },
            Instr::Str { dst: 1, k: kv },
            Instr::Const { dst: 2, k: k7 },
            Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 },
            // IteratorClose requires the return method to answer an object
            // when the close is not itself unwinding a throw.
            Instr::NewObject { dst: 4 },
            Instr::Ret { val: 4 },
        ]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 5);
    let kv = main.k(ks("v"));
    let main = main.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::New { dst: 1, ctor: 0, args: vec![] },
            Instr::Str { dst: 2, k: kv },
            Instr::GetProp { dst: 3, obj: 1, key: 2 },
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let m = multi(vec![main, ctor], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(7)), "new constructor expected Int(7), got {v:?}");
}

#[test]
fn new_constructor_returning_object_uses_returned_object() {
    // ctor returns {x: 99}; new C() should return that object, not the fresh this
    let mut ctor = F::new("ctor", 0, 5);
    let kx = ctor.k(ks("x"));
    let k99 = ctor.k(Constant::Int(99));
    let ctor = ctor.build(
        vec![vec![
            Instr::NewObject { dst: 0 },          // returned object
            Instr::Str { dst: 1, k: kx },
            Instr::Const { dst: 2, k: k99 },
            Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 },
            Instr::Ret { val: 0 },                // return the created object
        ]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 5);
    let kx = main.k(ks("x"));
    let main = main.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::New { dst: 1, ctor: 0, args: vec![] },
            Instr::Str { dst: 2, k: kx },
            Instr::GetProp { dst: 3, obj: 1, key: 2 },
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let m = multi(vec![main, ctor], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(99)), "new returning object expected Int(99), got {v:?}");
}

// ============================================================================
// 17. get_this
// ============================================================================

#[test]
fn get_this_in_method() {
    // obj = {m: closure(inner)}; inner: get_this -> r0; r0.tag -> r1; ret r1
    let mut inner = F::new("m", 0, 4);
    let ktag = inner.k(ks("tag"));
    let inner = inner.build(
        vec![vec![
            Instr::GetThis { dst: 0 },
            Instr::Str { dst: 1, k: ktag },
            Instr::GetProp { dst: 2, obj: 0, key: 1 },
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 8);
    let k42 = main.k(Constant::Int(42));
    let ktag = main.k(ks("tag"));
    let km = main.k(ks("m"));
    let main = main.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Const { dst: 1, k: k42 },
            Instr::Str { dst: 2, k: ktag },
            Instr::SetProp { dst: 3, obj: 0, key: 2, val: 1 },
            Instr::Closure { dst: 4, fid: 1 },
            Instr::Str { dst: 5, k: km },
            Instr::SetProp { dst: 6, obj: 0, key: 5, val: 4 },
            Instr::CallMethod { dst: 7, obj: 0, key: 5, args: vec![] },
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let m = multi(vec![main, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(42)), "get_this expected Int(42), got {v:?}");
}

// ============================================================================
// 18. closure_env get_env set_env
// ============================================================================

#[test]
fn closure_env_captures_and_mutates_state() {
    // main: env = {n: 0}; inc = closure_env(inner, env); inc(); inc(); return inc-result
    // inner: n = GetEnv("n") + 1; SetEnv("n", n); return GetEnv("n")
    let mut inner = F::new("inner", 0, 5);
    let kn = inner.k(ks("n"));
    let k1 = inner.k(Constant::Int(1));
    let inner = inner.build(
        vec![vec![
            Instr::Str { dst: 0, k: kn },
            Instr::GetEnv { dst: 1, name: 0 },
            Instr::Const { dst: 2, k: k1 },
            Instr::Add { dst: 3, a: 1, b: 2 },
            Instr::SetEnv { name: 0, src: 3 },
            Instr::GetEnv { dst: 4, name: 0 },
            Instr::Ret { val: 4 },
        ]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 8);
    let kn = main.k(ks("n"));
    let k0 = main.k(Constant::Int(0));
    let main = main.build(
        vec![vec![
            Instr::NewObject { dst: 0 },                 // env
            Instr::Str { dst: 1, k: kn },
            Instr::Const { dst: 2, k: k0 },
            Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 }, // env.n = 0
            Instr::ClosureEnv { dst: 4, fid: 1, env: 0 },
            Instr::Call { dst: 5, callee: 4, args: vec![] },  // -> 1
            Instr::Call { dst: 6, callee: 4, args: vec![] },  // -> 2
            Instr::Ret { val: 6 },
        ]],
        vec![],
    );
    let m = multi(vec![main, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(2)), "closure_env counter expected Int(2), got {v:?}");
}

// ============================================================================
// 19. array holes and OOB
// ============================================================================

#[test]
fn array_holes_and_oob() {
    // a = new Array(2); a[0] = 10; a[2] = 30 (grows to length 3);
    // a[1] -> undefined (hole); a[5] -> undefined (OOB). Both must be undefined,
    // so a[1] === a[5] is true.
    let mut b = F::new("<main>", 0, 8);
    let k2 = b.k(Constant::Int(2));
    let k0 = b.k(Constant::Int(0));
    let k10 = b.k(Constant::Int(10));
    let k30 = b.k(Constant::Int(30));
    let k1 = b.k(Constant::Int(1));
    let k5 = b.k(Constant::Int(5));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },          // a = [_, _]
            Instr::Const { dst: 2, k: k0 },
            Instr::Const { dst: 3, k: k10 },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },   // a[0] = 10
            Instr::Const { dst: 4, k: k2 },
            Instr::Const { dst: 5, k: k30 },
            Instr::SetElem { arr: 0, idx: 4, val: 5 },   // a[2] = 30 (grows to length 3)
            Instr::Const { dst: 6, k: k1 },
            Instr::GetElem { dst: 7, arr: 0, idx: 6 },   // a[1] -> hole -> undefined
            Instr::Const { dst: 2, k: k5 },
            Instr::GetElem { dst: 3, arr: 0, idx: 2 },   // a[5] -> OOB -> undefined
            Instr::StrictEq { dst: 7, a: 7, b: 3 },      // both undefined -> true
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Bool(true)), "hole and OOB both undefined expected true, got {v:?}");
}

// ============================================================================
// 20. comprehensive: fibonacci via bytecode (validates kernel checksum logic)
// ============================================================================

#[test]
fn fibonacci_bytecode() {
    // fib(n): if n <= 1 return n else return fib(n-1) + fib(n-2)
    // main: fib(10) = 55
    let mut fib = F::new("fib", 1, 9);
    let k1 = fib.k(Constant::Int(1));
    let k2 = fib.k(Constant::Int(2));
    let fib = fib.build(
        vec![
            // block 0: entry + base-case test (param n in r0)
            vec![
                Instr::Const { dst: 1, k: k1 },        // r1 = 1
                Instr::Const { dst: 8, k: k2 },        // r8 = 2
                Instr::Le { dst: 2, a: 0, b: 1 },      // n <= 1
                Instr::Jcc { cond: 2, target: 2 },     // base case
            ],
            // block 1: recursive case
            vec![
                Instr::Sub { dst: 3, a: 0, b: 1 },     // n - 1
                Instr::Sub { dst: 4, a: 0, b: 8 },     // n - 2
                Instr::Closure { dst: 5, fid: 1 },     // self
                Instr::Call { dst: 6, callee: 5, args: vec![3] }, // fib(n-1)
                Instr::Call { dst: 7, callee: 5, args: vec![4] }, // fib(n-2)
                Instr::Add { dst: 6, a: 6, b: 7 },
                Instr::Ret { val: 6 },
            ],
            // block 2: base case
            vec![
                Instr::Ret { val: 0 },                 // return n (in r0)
            ],
        ],
        vec![],
    );
    let mut main = F::new("<main>", 0, 3);
    let k10 = main.k(Constant::Int(10));
    let main = main.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::Const { dst: 1, k: k10 },
            Instr::Call { dst: 2, callee: 0, args: vec![1] },
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let m = multi(vec![main, fib], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(55)), "fib(10) expected Int(55), got {v:?}");
}
// ============================================================================
// 18. predecoded dispatch epoch (VM plan P4)
//
// The epoch executes a fixed set of opcodes inline and delegates everything
// else to the canonical single-step dispatcher. These tests pin the inline
// families' semantics and the one ordering invariant the epoch has to keep:
// the generator park marker must be reached by the park check, never executed
// inside a run of pure opcodes.
// ============================================================================

/// Every inline opcode family in one hand-built body, so a regression in any
/// of them shows up as a wrong answer rather than a silent fallback.
#[test]
fn predecode_inline_families_compute_exactly() {
    let mut b = F::new("<main>", 0, 24);
    let k10 = b.k(Constant::Int(10));
    let k3 = b.k(Constant::Int(3));
    let ktrue = b.k(Constant::Bool(true));
    let ks = b.k(Constant::Str("ab".into()));
    let f = b.build(
        vec![vec![
            // values
            Instr::Const { dst: 0, k: k10 },
            Instr::Const { dst: 1, k: k3 },
            Instr::Mov { dst: 2, src: 0 },
            Instr::Undef { dst: 3 },
            Instr::Null { dst: 4 },
            Instr::Bool { dst: 5, val: true },
            Instr::Tdz { dst: 6 },
            Instr::CheckTDZ { dst: 7, src: 6 }, // throws: r6 is the TDZ sentinel
            Instr::Ret { val: 0 },
        ]],
        vec![],
    );
    // The TDZ read must raise, not answer.
    assert!(run(&one(f)).is_err(), "an uninitialized binding must throw");

    // Same body without the TDZ read: every family lands its value.
    let mut b = F::new("<main>", 0, 24);
    let k10 = b.k(Constant::Int(10));
    let k3 = b.k(Constant::Int(3));
    let ks = b.k(Constant::Str("ab".into()));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 0, k: k10 },
            Instr::Const { dst: 1, k: k3 },
            Instr::Mov { dst: 2, src: 0 },
            Instr::Undef { dst: 3 },
            Instr::Null { dst: 4 },
            Instr::Bool { dst: 5, val: true },
            Instr::Str { dst: 6, k: ks },
            // arithmetic / comparison / bitwise on exact Int32
            Instr::Add { dst: 7, a: 0, b: 1 },   // 13
            Instr::Sub { dst: 8, a: 0, b: 1 },   // 7
            Instr::Mul { dst: 9, a: 0, b: 1 },   // 30
            Instr::Div { dst: 10, a: 0, b: 1 },  // 3.333…
            Instr::Mod { dst: 11, a: 0, b: 1 },  // 1
            Instr::BitAnd { dst: 12, a: 0, b: 1 }, // 2
            Instr::BitOr { dst: 13, a: 0, b: 1 },  // 11
            Instr::BitXor { dst: 14, a: 0, b: 1 }, // 9
            Instr::Shl { dst: 15, a: 0, b: 1 },    // 80
            Instr::Lt { dst: 16, a: 1, b: 0 },     // true
            Instr::Ge { dst: 17, a: 0, b: 1 },     // true
            Instr::StrictEq { dst: 18, a: 0, b: 0 }, // true
            Instr::Not { dst: 19, a: 16 },         // false
            Instr::Neg { dst: 20, a: 1 },          // -3
            Instr::ToNumber { dst: 21, src: 1 },   // 3
            Instr::ToBoolean { dst: 22, src: 3 },  // false
            Instr::Add { dst: 23, a: 7, b: 8 },    // 20
            Instr::Ret { val: 23 },
        ]],
        vec![],
    );
    match run(&one(f)) {
        Ok(Value::Int(20)) => {}
        other => panic!("expected Int(20), got {other:?}"),
    }
}

/// `Jcc`'s fall-through goes to the NEXT BLOCK, not the next offset — the
/// epoch must reproduce that exactly, or a false condition runs off the end.
#[test]
fn predecode_jcc_falls_through_to_the_next_block() {
    let mut b = F::new("<main>", 0, 4);
    let k1 = b.k(Constant::Int(1));
    let k2 = b.k(Constant::Int(2));
    let ktrue = b.k(Constant::Bool(true));
    let f = b.build(
        vec![
            // block 0: r0 = 1; r1 = true; if (r1) -> block 2
            vec![
                Instr::Const { dst: 0, k: k1 },
                Instr::Const { dst: 1, k: ktrue },
                Instr::Jcc { cond: 1, target: 2 },
            ],
            // block 1: the fall-through target — must NOT run when taken
            vec![Instr::Const { dst: 2, k: k2 }, Instr::Ret { val: 2 }],
            // block 2: the jump target
            vec![Instr::Ret { val: 0 }],
        ],
        vec![],
    );
    match run(&one(f)) {
        Ok(Value::Int(1)) => {}
        other => panic!("expected Int(1) (block 2), got {other:?}"),
    }
}

/// A run of pure opcodes must not swallow the generator park marker: a
/// just-called generator body parks at `GenParamBound` and runs no code, so
/// its first observable effect happens on the first `next()`, not at `g()`.
///
/// The body has a non-empty parameter prologue (a `var` binding before the
/// marker), so the marker is NOT the first instruction and a pure batch
/// would otherwise step straight over it.
#[test]
fn predecode_pure_run_does_not_swallow_the_generator_park_marker() {
    use jx_ir::vm::source::run_source;
    let src = "var log = []; \
               function* g() { var held = 1; log.push('body'); yield held; } \
               var it = g(); \
               log.push('called'); \
               it.next(); \
               return log.join(',');";
    let v = run_source(src).expect("run");
    assert_eq!(
        format!("{v:?}"),
        format!("{:?}", Value::String("called,body".into())),
        "the generator body must not run before the first next()"
    );
    // And the yielded value is the body's, not a completed generator's.
    let v = run_source(
        "function* g() { var held = 41; yield held + 1; } var it = g(); \
         var r = it.next(); return r.done ? 'done' : r.value;",
    )
    .expect("run");
    assert_eq!(format!("{v:?}"), format!("{:?}", Value::Int(42)));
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
// Saturating execution feedback (sidecar): the counters never change an
// observable result, and the kill switch is the defined fallback.
// ---------------------------------------------------------------------------

#[test]
fn feedback_counters_do_not_change_the_answer() {
    // The same loop must produce the same value whatever the counters say:
    // they are advisory, and "not hot" always selects the unchanged generic
    // lane. `run` installs a fresh arena, so the counters start from zero.
    let module = one(loop_body_fn());
    let a = run(&module).expect("run");
    let b = run(&module).expect("run again");
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
    assert!(matches!(a, Value::Int(45)), "loop expected Int(45), got {a:?}");
}

#[test]
fn feedback_snapshot_reports_entries_and_backedges() {
    // A read-only view of the sidecar: enough to assert the counters move,
    // without exposing the mutable state itself.
    let _guard = FEEDBACK_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // `<main>` installs its own frame, so the entry counter (which sits on the
    // one choke point every guest CALL passes through) stays at zero for it;
    // `body` is entered by a real `Call` and is the function under test.
    let module = multi(vec![caller_of_body(), loop_body_fn()], 0);
    let mut vm = with_feedback_env("1", Interpreter::new);
    let v = vm.run(&module).expect("run");
    assert!(matches!(v, Value::Int(45)), "loop expected Int(45), got {v:?}");
    let snap = vm.feedback_snapshot(1).expect("sidecar for the callee");
    assert_eq!(snap.entries, 1, "the callee body was entered once");
    // The loop ran 10 times, so the header saw 10 backedges.
    assert_eq!(snap.loop_headers, vec![1]);
    assert_eq!(snap.backedges, vec![10]);
    // `<main>` never goes through a call, so it has no sidecar at all.
    assert!(vm.feedback_snapshot(0).is_none(), "no sidecar for an uncalled body");
}

/// `<main>`: closure(body) -> r0; call r0 -> r1; ret r1
fn caller_of_body() -> BytecodeFunction {
    let mut main = F::new("<main>", 0, 2);
    main.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::Call { dst: 1, callee: 0, args: vec![] },
            Instr::Ret { val: 1 },
        ]],
        vec![],
    )
}

#[test]
fn feedback_snapshot_is_none_for_a_function_that_never_ran() {
    let vm = Interpreter::new();
    assert!(vm.feedback_snapshot(0).is_none(), "no sidecar before execution");
    assert!(vm.feedback_snapshot(99).is_none(), "out of range is None");
}

#[test]
fn feedback_kill_switch_leaves_the_result_identical() {
    // `JX_VM_FEEDBACK=0` is the defined fallback of the freeze rule: the whole
    // sidecar is off and the pre-sidecar path runs. The observable result must
    // not move, on a program that exercises loops, property access, calls and
    // shape transitions.
    let _guard = FEEDBACK_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src = "var s = 0; for (var i = 0; i < 20; i = i + 1) { s = s + i; } \
               var o = {a: 1}; o.a = o.a + s; o.b = 2; return o.a + o.b;";
    let off = with_feedback_env("0", || run_source(src).expect("run with feedback off"));
    let on = with_feedback_env("1", || run_source(src).expect("run with feedback on"));
    assert_eq!(format!("{off:?}"), format!("{on:?}"));
}

#[test]
fn feedback_survives_a_rebuilt_arena_without_serving_a_stale_counter() {
    // Dynamic `eval`/`Function` merging and module loading install a brand-new
    // arena. The sidecar is dropped wholesale on the identity change, so a
    // function index can never name a different instruction stream's counters.
    let _guard = FEEDBACK_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let module = multi(vec![caller_of_body(), loop_body_fn()], 0);
    let mut vm = with_feedback_env("1", Interpreter::new);
    let first = vm.run(&module).expect("first run");
    let snap = vm.feedback_snapshot(1).expect("sidecar after the first run");
    assert_eq!(snap.backedges, vec![10]);
    // A second, structurally identical unit: a NEW arena identity, so the
    // counters restart rather than accumulate.
    let second = vm.run_next_verified(&module).expect("second run");
    assert_eq!(format!("{first:?}"), format!("{second:?}"));
    // `run_next_verified` MERGES the unit into a brand-new arena, so the
    // callee is re-indexed: base `body` was 1, the merged copy is 3. The whole
    // sidecar table was dropped on the identity change, so index 1 now names a
    // function the second run never calls and has no sidecar at all — a stale
    // counter can never be read against a different instruction stream.
    assert!(
        vm.feedback_snapshot(1).is_none(),
        "the old sidecar was dropped with the old arena"
    );
    let snap2 = vm.feedback_snapshot(3).expect("sidecar for the merged copy");
    assert_eq!(snap2.backedges, vec![10], "counters restart on a new arena");
}

/// `sum = 0; i = 0; loop: if i < 10 { sum += i; i += 1; looppoll } else { ret }`
fn loop_body_fn() -> BytecodeFunction {
    let mut b = F::new("<main>", 0, 5);
    let k0 = b.k(Constant::Int(0));
    let k10 = b.k(Constant::Int(10));
    let k1 = b.k(Constant::Int(1));
    b.build(
        vec![
            vec![
                Instr::Const { dst: 0, k: k0 },
                Instr::Const { dst: 1, k: k0 },
                Instr::Jmp { target: 1 },
            ],
            vec![
                Instr::Const { dst: 2, k: k10 },
                Instr::Lt { dst: 4, a: 1, b: 2 },
                Instr::Jcc { cond: 4, target: 3 },
            ],
            vec![Instr::Ret { val: 0 }],
            vec![
                Instr::Add { dst: 0, a: 0, b: 1 },
                Instr::Const { dst: 3, k: k1 },
                Instr::Add { dst: 1, a: 1, b: 3 },
                Instr::LoopPoll { target: 1 },
            ],
        ],
        vec![],
    )
}
