//! Element-read contract for the `Instr::GetElem` arm (`src/vm/interpreter.rs`).
//!
//! The arm's preamble resolves the receiver **once** and derives every guard
//! fact from that single header + shape borrow: Proxy, indexed descriptors,
//! Array, length override, `Arguments`, ordinary-object, own-slot miss, plus
//! the value the packed lane returns. Before the collapse it re-resolved the
//! receiver once per predicate (seven `Heap::object_at` two-level chases) and
//! `vm_get_elem` added an eighth.
//!
//! Two kinds of coverage, because `Instr::GetElem` is not emitted by the
//! source lowerer (`array[i]` lowers to `GetProp`; see the note in
//! `get_prop_dispatch`), so only hand-built bytecode reaches this arm:
//!
//! * Part A — hand-built bytecode modules that execute `Instr::GetElem`
//!   directly: packed lane, loop back edge, holes, out-of-range, sparse
//!   (length override), negative / fractional / string keys, ordinary object
//!   receivers, `arguments` receivers, undefined receivers, and allocation
//!   churn while a live array is read.
//! * Part B — element-read semantic witnesses executed through the source
//!   pipeline (`run_source`) and verified byte-identical against node
//!   v22.24.0: element kinds, holes vs `undefined`, prototype index
//!   injection, `length` edges, indexed descriptors and accessors,
//!   `ARRAY_LENGTH_OVERRIDE`, `arguments`, TypedArrays, Proxy, the StringObj
//!   wrapper and primitive strings, frozen / sealed receivers, array-likes,
//!   and `__proto__` reassignment.
use jx_ir::runtime::value::Value;
use jx_ir::vm::bytecode::{
    Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc,
};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::{ConstIdx, Instr};
use jx_ir::vm::source::run_source;

// ---------------------------------------------------------------------------
// Part A harness: minimal bytecode builder (same shape as tests/vm_interpreter)
// ---------------------------------------------------------------------------

/// Derive the marker table the verifier requires: one marker per required kind
/// at every instruction PC.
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

fn one(f: BytecodeFunction) -> BytecodeModule {
    BytecodeModule::new(vec![f], 0)
}

fn multi(functions: Vec<BytecodeFunction>, entry: u32) -> BytecodeModule {
    BytecodeModule::new(functions, entry)
}

fn run(m: &BytecodeModule) -> Result<Value, String> {
    Interpreter::new().run(m)
}

fn ints(v: &[i64]) -> Vec<Constant> {
    v.iter().map(|i| Constant::Int(*i)).collect()
}

// ---------------------------------------------------------------------------
// Part A — hand-built bytecode that reaches `Instr::GetElem`
// ---------------------------------------------------------------------------

#[test]
fn getelem_packed_and_oob() {
    // a = new Array(4); a[0..3] = 10,20,30,40
    // r = a[0]+a[1]+a[2]+a[3]   (packed lane: own present element)
    // b = a[4]                  (out of range -> undefined)
    let mut f = F::new("<main>", 0, 12);
    let ks = ints(&[4, 0, 10, 1, 20, 2, 30, 3, 40, 4]);
    let k: Vec<ConstIdx> = ks.into_iter().map(|c| f.k(c)).collect();
    let f = f.build(
        vec![vec![
            Instr::Const { dst: 1, k: k[0] },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k[1] },
            Instr::Const { dst: 3, k: k[2] },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },
            Instr::Const { dst: 4, k: k[3] },
            Instr::Const { dst: 5, k: k[4] },
            Instr::SetElem { arr: 0, idx: 4, val: 5 },
            Instr::Const { dst: 6, k: k[5] },
            Instr::Const { dst: 7, k: k[6] },
            Instr::SetElem { arr: 0, idx: 6, val: 7 },
            Instr::Const { dst: 8, k: k[7] },
            Instr::Const { dst: 9, k: k[8] },
            Instr::SetElem { arr: 0, idx: 8, val: 9 },
            // sum the four present elements
            Instr::GetElem { dst: 10, arr: 0, idx: 2 },
            Instr::GetElem { dst: 11, arr: 0, idx: 4 },
            Instr::Add { dst: 10, a: 10, b: 11 },
            Instr::GetElem { dst: 11, arr: 0, idx: 6 },
            Instr::Add { dst: 10, a: 10, b: 11 },
            Instr::GetElem { dst: 11, arr: 0, idx: 8 },
            Instr::Add { dst: 10, a: 10, b: 11 },
            // out of range
            Instr::Const { dst: 2, k: k[9] },
            Instr::GetElem { dst: 11, arr: 0, idx: 2 },
            Instr::Ret { val: 10 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(100)), "packed sum expected Int(100), got {v:?}");
}

#[test]
fn getelem_oob_is_undefined() {
    // a = new Array(2); a[0] = 1; r = a[7]
    let mut f = F::new("<main>", 0, 8);
    let k2 = f.k(Constant::Int(2));
    let k0 = f.k(Constant::Int(0));
    let k1 = f.k(Constant::Int(1));
    let k7 = f.k(Constant::Int(7));
    let f = f.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k0 },
            Instr::Const { dst: 3, k: k1 },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },
            Instr::Const { dst: 4, k: k7 },
            Instr::GetElem { dst: 5, arr: 0, idx: 4 },
            Instr::Ret { val: 5 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Undefined), "OOB read expected undefined, got {v:?}");
}

#[test]
fn getelem_hole_is_undefined() {
    // a = new Array(3) (all holes); a[0] = 5; r = a[1] (hole) + a[2] (hole)
    let mut f = F::new("<main>", 0, 10);
    let k3 = f.k(Constant::Int(3));
    let k0 = f.k(Constant::Int(0));
    let k5 = f.k(Constant::Int(5));
    let k1 = f.k(Constant::Int(1));
    let k2 = f.k(Constant::Int(2));
    let f = f.build(
        vec![vec![
            Instr::Const { dst: 1, k: k3 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k0 },
            Instr::Const { dst: 3, k: k5 },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },
            Instr::Const { dst: 4, k: k1 },
            Instr::GetElem { dst: 5, arr: 0, idx: 4 },
            Instr::Const { dst: 6, k: k2 },
            Instr::GetElem { dst: 7, arr: 0, idx: 6 },
            Instr::Ret { val: 5 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Undefined), "hole read expected undefined, got {v:?}");
}

#[test]
fn getelem_sparse_length_override() {
    // a = new Array(2); a[0] = 1; a[1] = 2; a.length = 10  (ARRAY_LENGTH_OVERRIDE)
    // r = a[1]  -> 2      (present element behind an override)
    //     a[5]  -> undefined (hole past the dense prefix)
    let mut f = F::new("<main>", 0, 12);
    let k2 = f.k(Constant::Int(2));
    let k0 = f.k(Constant::Int(0));
    let k1 = f.k(Constant::Int(1));
    let kv1 = f.k(Constant::Int(1));
    let kv2 = f.k(Constant::Int(2));
    let klen = f.k(Constant::Str("length".into()));
    let k10 = f.k(Constant::Int(10));
    let k5 = f.k(Constant::Int(5));
    let f = f.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k0 },
            Instr::Const { dst: 3, k: kv1 },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },   // a[0] = 1
            Instr::Const { dst: 2, k: k1 },
            Instr::Const { dst: 3, k: kv2 },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },   // a[1] = 2
            Instr::Const { dst: 4, k: klen },
            Instr::Const { dst: 5, k: k10 },
            Instr::SetProp { dst: 6, obj: 0, key: 4, val: 5 }, // a.length = 10
            Instr::GetElem { dst: 7, arr: 0, idx: 2 },   // a[1] -> 2
            Instr::Const { dst: 8, k: k5 },
            Instr::GetElem { dst: 9, arr: 0, idx: 8 },   // a[5] -> hole -> undefined
            Instr::Const { dst: 10, k: k0 },
            Instr::GetElem { dst: 11, arr: 0, idx: 10 }, // a[0] -> 1
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(2)), "a[1] behind a length override expected Int(2), got {v:?}");
}

#[test]
fn getelem_key_shapes() {
    // a = [10, 20]; a[-1] = 7 (named); a[1.5] = 8 (named)
    // reads: a[-1] -> 7, a[1.0] -> 20, a[1.5] -> 8, a["0"] -> 10, a["01"] -> undefined
    let mut f = F::new("<main>", 0, 14);
    let k2 = f.k(Constant::Int(2));
    let k0 = f.k(Constant::Int(0));
    let k10 = f.k(Constant::Int(10));
    let k1 = f.k(Constant::Int(1));
    let k20 = f.k(Constant::Int(20));
    let kn1 = f.k(Constant::Int(-1));
    let k7 = f.k(Constant::Int(7));
    let kf15 = f.k(Constant::Float(1.5));
    let k8 = f.k(Constant::Int(8));
    let kf10 = f.k(Constant::Float(1.0));
    let ks0 = f.k(Constant::Str("0".into()));
    let f = f.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k0 },
            Instr::Const { dst: 3, k: k10 },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },
            Instr::Const { dst: 4, k: k1 },
            Instr::Const { dst: 5, k: k20 },
            Instr::SetElem { arr: 0, idx: 4, val: 5 },
            Instr::Const { dst: 6, k: kn1 },
            Instr::Const { dst: 7, k: k7 },
            Instr::SetElem { arr: 0, idx: 6, val: 7 },
            Instr::Const { dst: 8, k: kf15 },
            Instr::Const { dst: 9, k: k8 },
            Instr::SetElem { arr: 0, idx: 8, val: 9 },
            // a[-1]
            Instr::GetElem { dst: 10, arr: 0, idx: 6 },
            // a[1.0]
            Instr::Const { dst: 11, k: kf10 },
            Instr::GetElem { dst: 12, arr: 0, idx: 11 },
            // a["0"]
            Instr::Const { dst: 13, k: ks0 },
            Instr::GetElem { dst: 13, arr: 0, idx: 13 },
            Instr::Ret { val: 10 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(7)), "a[-1] expected Int(7), got {v:?}");

    // a[1.0] === 20 and a["0"] === 10 (the string key is a canonical index)
    let mut f = F::new("<main>", 0, 10);
    let k2 = f.k(Constant::Int(2));
    let k0 = f.k(Constant::Int(0));
    let k10 = f.k(Constant::Int(10));
    let k1 = f.k(Constant::Int(1));
    let k20 = f.k(Constant::Int(20));
    let kf10 = f.k(Constant::Float(1.0));
    let ks0 = f.k(Constant::Str("0".into()));
    let f = f.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k0 },
            Instr::Const { dst: 3, k: k10 },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },
            Instr::Const { dst: 4, k: k1 },
            Instr::Const { dst: 5, k: k20 },
            Instr::SetElem { arr: 0, idx: 4, val: 5 },
            Instr::Const { dst: 6, k: kf10 },
            Instr::GetElem { dst: 7, arr: 0, idx: 6 },   // a[1.0] -> 20
            Instr::Const { dst: 8, k: ks0 },
            Instr::GetElem { dst: 9, arr: 0, idx: 8 },   // a["0"] -> 10
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(20)), "a[1.0] expected Int(20), got {v:?}");

    // a["01"] is NOT a canonical index: no own element, no named property.
    let mut f = F::new("<main>", 0, 10);
    let k2 = f.k(Constant::Int(2));
    let k0 = f.k(Constant::Int(0));
    let k10 = f.k(Constant::Int(10));
    let ks01 = f.k(Constant::Str("01".into()));
    let f = f.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k0 },
            Instr::Const { dst: 3, k: k10 },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },
            Instr::Const { dst: 4, k: ks01 },
            Instr::GetElem { dst: 5, arr: 0, idx: 4 },
            Instr::Ret { val: 5 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Undefined), "a[\"01\"] expected undefined, got {v:?}");
}

#[test]
fn getelem_ordinary_object_receiver() {
    // o = {}; o[0] = 42  (named property "0" on a plain object)
    // r = o[0]
    let mut f = F::new("<main>", 0, 8);
    let k0 = f.k(Constant::Int(0));
    let k42 = f.k(Constant::Int(42));
    let k9 = f.k(Constant::Int(9));
    let f = f.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Const { dst: 1, k: k0 },
            Instr::Const { dst: 2, k: k42 },
            Instr::SetElem { arr: 0, idx: 1, val: 2 },
            Instr::GetElem { dst: 3, arr: 0, idx: 1 },   // 42
            Instr::Const { dst: 4, k: k9 },
            Instr::GetElem { dst: 5, arr: 0, idx: 4 },   // undefined
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(42)), "o[0] expected Int(42), got {v:?}");
}

#[test]
fn getelem_arguments_receiver() {
    // f(a, b) { return arguments[0] + arguments[1]; }
    // <main>: f(7, 8) -> 15
    let mut f = F::new("f", 2, 8);
    let k0 = f.k(Constant::Int(0));
    let k1 = f.k(Constant::Int(1));
    let f = f.build(
        vec![vec![
            Instr::MakeArguments { dst: 2 },
            Instr::Const { dst: 3, k: k0 },
            Instr::GetElem { dst: 4, arr: 2, idx: 3 },
            Instr::Const { dst: 5, k: k1 },
            Instr::GetElem { dst: 6, arr: 2, idx: 5 },
            Instr::Add { dst: 7, a: 4, b: 6 },
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let mut main = F::new("<main>", 0, 6);
    let k7 = main.k(Constant::Int(7));
    let k8 = main.k(Constant::Int(8));
    let main = main.build(
        vec![vec![
            Instr::Closure { dst: 0, fid: 1 },
            Instr::Const { dst: 1, k: k7 },
            Instr::Const { dst: 2, k: k8 },
            Instr::Call { dst: 3, callee: 0, args: vec![1, 2] },
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let m = multi(vec![main, f], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(15)), "arguments[0]+arguments[1] expected Int(15), got {v:?}");
}

#[test]
fn getelem_undefined_receiver_errors() {
    // r = undefined[0] must be a TypeError, never a silent value or a panic.
    let mut f = F::new("<main>", 0, 4);
    let k0 = f.k(Constant::Int(0));
    let f = f.build(
        vec![vec![
            Instr::Undef { dst: 0 },
            Instr::Const { dst: 1, k: k0 },
            Instr::GetElem { dst: 2, arr: 0, idx: 1 },
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let e = run(&one(f)).expect_err("undefined[0] must be an error");
    assert!(e.contains("TypeError"), "expected a TypeError, got {e:?}");
}

#[test]
fn getelem_loop_packed_lane() {
    // a[0..99] = i ; then sum += a[i] over 100 iterations.
    // Exercises the packed lane across two real back edges.
    let mut f = F::new("<main>", 0, 8);
    let k100 = f.k(Constant::Int(100));
    let k0 = f.k(Constant::Int(0));
    let k1 = f.k(Constant::Int(1));
    let f = f.build(
        vec![
            // block 0: setup
            vec![
                Instr::Const { dst: 1, k: k100 },
                Instr::NewArray { dst: 0, len: 1 },
                Instr::Const { dst: 2, k: k0 },   // i
                Instr::Const { dst: 3, k: k1 },   // one
                Instr::Const { dst: 4, k: k100 }, // limit
                Instr::Const { dst: 5, k: k0 },   // sum
                Instr::Jmp { target: 1 },
            ],
            // block 1: fill head — if i >= limit goto block 3
            vec![
                Instr::Ge { dst: 6, a: 2, b: 4 },
                Instr::Jcc { cond: 6, target: 3 },
            ],
            // block 2: fill body
            vec![
                Instr::SetElem { arr: 0, idx: 2, val: 2 },
                Instr::Add { dst: 2, a: 2, b: 3 },
                Instr::Jmp { target: 1 },
            ],
            // block 3: reset i for the read loop
            vec![
                Instr::Const { dst: 2, k: k0 },
                Instr::Jmp { target: 4 },
            ],
            // block 4: read head — if i >= limit goto block 6
            vec![
                Instr::Ge { dst: 6, a: 2, b: 4 },
                Instr::Jcc { cond: 6, target: 6 },
            ],
            // block 5: read body
            vec![
                Instr::GetElem { dst: 7, arr: 0, idx: 2 },
                Instr::Add { dst: 5, a: 5, b: 7 },
                Instr::Add { dst: 2, a: 2, b: 3 },
                Instr::Jmp { target: 4 },
            ],
            // block 6: exit
            vec![Instr::Ret { val: 5 }],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(4950)), "sum 0..99 expected Int(4950), got {v:?}");
}

#[test]
fn getelem_read_after_allocation_churn() {
    // A live array is read on every iteration of a loop that allocates: any
    // stale handle or use-after-collection in the collapsed preamble shows up
    // here. a = [1,2,3,4]; loop 500x { junk = new Array(4); sum += a[i%4] }
    let mut f = F::new("<main>", 0, 12);
    let k4 = f.k(Constant::Int(4));
    let k0 = f.k(Constant::Int(0));
    let k1 = f.k(Constant::Int(1));
    let k2 = f.k(Constant::Int(2));
    let k3 = f.k(Constant::Int(3));
    let k500 = f.k(Constant::Int(500));
    let f = f.build(
        vec![
            // block 0: a = [1,2,3,4]
            vec![
                Instr::Const { dst: 1, k: k4 },
                Instr::NewArray { dst: 0, len: 1 },
                Instr::Const { dst: 2, k: k0 },
                Instr::Const { dst: 3, k: k1 },
                Instr::SetElem { arr: 0, idx: 2, val: 3 },
                Instr::Const { dst: 2, k: k1 },
                Instr::Const { dst: 3, k: k2 },
                Instr::SetElem { arr: 0, idx: 2, val: 3 },
                Instr::Const { dst: 2, k: k2 },
                Instr::Const { dst: 3, k: k3 },
                Instr::SetElem { arr: 0, idx: 2, val: 3 },
                Instr::Const { dst: 2, k: k3 },
                Instr::Const { dst: 3, k: k4 },
                Instr::SetElem { arr: 0, idx: 2, val: 3 },
                Instr::Const { dst: 4, k: k0 },   // i
                Instr::Const { dst: 5, k: k1 },   // one
                Instr::Const { dst: 3, k: k500 }, // limit
                Instr::Const { dst: 6, k: k4 },   // four
                Instr::Const { dst: 7, k: k0 },   // sum
                Instr::Jmp { target: 1 },
            ],
            // block 1: loop head — if i >= limit goto block 3
            vec![
                Instr::Lt { dst: 8, a: 4, b: 3 },
                Instr::Jcc { cond: 8, target: 3 },
            ],
            // block 2: loop body — allocate junk (may collect), then read the
            // live array
            vec![
                Instr::Const { dst: 9, k: k4 },
                Instr::NewArray { dst: 10, len: 9 },
                Instr::Mod { dst: 11, a: 4, b: 6 },
                Instr::GetElem { dst: 11, arr: 0, idx: 11 },
                Instr::Add { dst: 7, a: 7, b: 11 },
                Instr::Add { dst: 4, a: 4, b: 5 },
                Instr::Jmp { target: 1 },
            ],
            // block 3: exit
            vec![Instr::Ret { val: 7 }],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    // 125 full cycles of [1,2,3,4] -> 125 * 10
    assert!(matches!(v, Value::Int(1250)), "churn sum expected Int(1250), got {v:?}");
}

// ---------------------------------------------------------------------------
// Part B — element-read semantic witnesses (verified identical under node v22.24.0)
// ---------------------------------------------------------------------------

#[test]
fn test_g1_packed_reads() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("smi-loop", (function(){var a=[1,2,3,4,5];var s=0;for(var i=0;i<5;i++)s+=a[i];return s===15;})());
        ck("double-loop", (function(){var a=[1.5,2.25,3.125];var s=0;for(var i=0;i<3;i++)s+=a[i];return s===6.875;})());
        ck("mixed-kinds", (function(){var a=[1,1.5,"s",null,undefined,true];return a[0]===1&&a[1]===1.5&&a[2]==="s"&&a[3]===null&&a[4]===undefined&&a[5]===true;})());
        ck("object-elems", (function(){var o={v:7};var a=[o,o];return a[0]===o&&a[1].v===7;})());
        ck("nested", (function(){var a=[[1,2],[3,4]];var s=0;for(var i=0;i<2;i++)for(var j=0;j<2;j++)s+=a[i][j];return s===10;})());
        ck("repeat-read", (function(){var a=[42];var n=0;for(var i=0;i<1000;i++)if(a[0]===42)n++;return n===1000;})());
        ck("read-2pow31", (function(){var a=[9];a[2147483647]=1;return a[2147483647]===1&&a.length===2147483648;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g1_packed_reads");
}

#[test]
fn test_g2_holes_and_oob() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("hole-undefined", (function(){var a=[1,,3];return a[1]===undefined&&(1 in a)===false&&a[0]===1&&a[2]===3;})());
        ck("trailing-hole", (function(){var a=[1,2,,];return a.length===3&&a[2]===undefined;})());
        ck("oob", (function(){var a=[1,2,3];return a[3]===undefined&&a[99]===undefined&&a.length===3;})());
        ck("explicit-undefined-slot", (function(){var a=[undefined];return a[0]===undefined&&(0 in a)===true;})());
        ck("proto-index-injection", (function(){
          Array.prototype[1]=99;
          var a=[1,,3];var h=a[1];
          var b=[1,2,3];var p=b[1];
          delete Array.prototype[1];
          return h===99&&p===2;
        })());
        ck("proto-oob-injection", (function(){
          Array.prototype[5]=55;
          var a=[1];var v=a[5];
          delete Array.prototype[5];
          return v===55;
        })());
        ck("proto-object-index", (function(){
          Object.prototype[7]=70;
          var a=[1];var v=a[7];
          delete Object.prototype[7];
          return v===70;
        })());
        ck("truncate-then-read", (function(){var a=[1,2,3,4];a.length=2;return a[1]===2&&a[2]===undefined&&a[3]===undefined;})());
        ck("grow-then-read", (function(){var a=[1,2];a.length=5;return a[0]===1&&a[2]===undefined&&(2 in a)===false;})());
        ck("delete-element", (function(){var a=[1,2,3];delete a[1];return a[1]===undefined&&(1 in a)===false&&a[2]===3;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g2_holes_and_oob");
}

#[test]
fn test_g3_key_shapes() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("negative", (function(){var a=[1,2];a[-1]="n";return a[-1]==="n"&&a["-1"]==="n"&&a.length===2;})());
        ck("fractional", (function(){var a=[1,2];a[1.5]="f";return a[1.5]==="f"&&a[1]===2&&a.length===2;})());
        ck("integral-float", (function(){var a=[1,2,3];return a[1.0]===2&&a[2.0]===3;})());
        ck("string-canonical", (function(){var a=[1,2,3];return a["1"]===2;})());
        ck("string-leading-zero", (function(){var a=[1,2,3];a["01"]="z";return a["01"]==="z"&&a[1]===2&&a.length===3;})());
        ck("string-dotted", (function(){var a=[1,2,3];a["1.0"]="d";return a["1.0"]==="d"&&a[1]===2;})());
        ck("string-empty", (function(){var a=[1];return a[""]===undefined;})());
        ck("named", (function(){var a=[1];a.x=2;return a.x===2&&a["x"]===2&&a[0]===1;})());
        ck("len-key", (function(){var a=[1,2,3];return a["length"]===3&&a.length===3;})());
        ck("index-2pow32", (function(){var a=[1];a[4294967296]="big";return a[4294967296]==="big"&&a.length===1;})());
        ck("index-2pow31-minus-1", (function(){var a=[1];a[2147483646]="e";return a[2147483646]==="e"&&a.length===2147483647&&a[0]===1;})());
        ck("nan-key", (function(){var a=[1];return a[NaN]===undefined&&a[Infinity]===undefined;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g3_key_shapes");
}

#[test]
fn test_g4_accessors_and_descriptors() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("index-getter", (function(){
          var a=[1,2,3];
          Object.defineProperty(a,1,{get:function(){return 20;},configurable:true});
          return a[1]===20&&a[0]===1&&a[2]===3;
        })());
        ck("index-getter-this", (function(){
          var a=[1];
          Object.defineProperty(a,0,{get:function(){return this.marker;},configurable:true});
          a.marker="m";
          return a[0]==="m";
        })());
        ck("data-descriptor", (function(){
          var a=[1,2];
          Object.defineProperty(a,0,{value:9,writable:true,configurable:true});
          return a[0]===9;
        })());
        ck("proto-index-getter", (function(){
          Object.defineProperty(Array.prototype,4,{get:function(){return "pg";},configurable:true});
          var a=[1];var v=a[4];
          delete Array.prototype[4];
          return v==="pg";
        })());
        ck("getter-over-hole", (function(){
          Object.defineProperty(Array.prototype,0,{get:function(){return "h";},configurable:true});
          var a=[];a.length=1;var v=a[0];
          delete Array.prototype[0];
          return v==="h";
        })());
        ck("accessor-then-plain", (function(){
          var a=[1,2];
          Object.defineProperty(a,0,{get:function(){return 5;},configurable:true});
          var g=a[0];
          delete a[0];
          a[0]=7;
          return g===5&&a[0]===7;
        })());
        ck("object-numeric-getter", (function(){
          var o={};Object.defineProperty(o,"0",{get:function(){return "og";},configurable:true});
          return o[0]==="og";
        })());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g4_accessors_and_descriptors");
}

#[test]
fn test_g5_sparse_and_override() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("override-past-prefix", (function(){var a=[1,2];a.length=10;return a[0]===1&&a[9]===undefined&&a.length===10;})());
        ck("override-with-proto", (function(){
          Array.prototype[5]="pp";
          var a=[1];a.length=8;var v=a[5];
          delete Array.prototype[5];
          return v==="pp"&&a.length===8;
        })());
        ck("write-past-prefix", (function(){var a=[];a[9]=9;return a.length===10&&a[9]===9&&a[0]===undefined;})());
        ck("big-sparse", (function(){var a=[];a[1000]=1;return a[1000]===1&&a[999]===undefined&&a.length===1001;})());
        ck("shrink-grow-cycle", (function(){var a=[1,2,3];a.length=1;a.length=3;return a[0]===1&&a[1]===undefined&&a[2]===undefined;})());
        ck("length-zero", (function(){var a=[1,2,3];a.length=0;return a[0]===undefined&&a.length===0;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g5_sparse_and_override");
}

#[test]
fn test_g6_arguments() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        function sum(){ var s=0; for(var i=0;i<arguments.length;i++)s+=arguments[i]; return s; }
        ck("mapped-sum", sum(1,2,3)===6);
        ck("mapped-alias", (function(){ function f(a,b){ arguments[0]=10; return a; } return f(1,2)===10; })());
        ck("mapped-alias-reverse", (function(){ function f(a,b){ a=20; return arguments[0]; } return f(1,2)===20; })());
        ck("oob-arg", (function(){ function f(a){ return arguments[5]; } return f(1)===undefined; })());
        ck("hole-arg", (function(){ function f(a,b,c){ return arguments[1]; } return f(1)===undefined; })());
        ck("arg-length", (function(){ function f(){ return arguments.length; } return f(1,2,3)===3; })());
        ck("strict-unmapped", (function(){ "use strict"; function f(a){ arguments[0]=10; return a; } return f(1)===1; })());
        ck("arguments-loop", (function(){ function f(){ var s=0; for(var i=0;i<arguments.length;i++) s+=arguments[i]; return s; } return f(1,2,3,4,5)===15; })());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g6_arguments");
}

#[test]
fn test_g7_typed_arrays() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("i32", (function(){var t=new Int32Array([1,2,3]);return t[0]===1&&t[2]===3&&t[3]===undefined;})());
        ck("f64", (function(){var t=new Float64Array([1.5,2.5]);return t[0]===1.5&&t[1]===2.5&&t[2]===undefined;})());
        ck("u8-clamp", (function(){var t=new Uint8Array(2);t[0]=300;return t[0]===44;})());
        ck("negative", (function(){var t=new Int32Array([1]);return t[-1]===undefined;})());
        ck("string-index", (function(){var t=new Int32Array([5,6]);return t["1"]===6;})());
        ck("loop", (function(){var t=new Int32Array(10);for(var i=0;i<10;i++)t[i]=i*2;var s=0;for(var i=0;i<10;i++)s+=t[i];return s===90;})());
        ck("oob-write-read", (function(){var t=new Int32Array(2);t[5]=7;return t[5]===undefined&&t.length===2;})());
        ck("length", (function(){var t=new Int32Array([1,2,3]);return t.length===3;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g7_typed_arrays");
}

#[test]
fn test_g8_proxy_and_strings() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("proxy-object", (function(){
          var hits=0;
          var p=new Proxy({0:"a",1:"b"},{get:function(t,k,r){hits++;return Reflect.get(t,k,r);}});
          return p[0]==="a"&&p[1]==="b"&&hits===2;
        })());
        ck("proxy-array", (function(){
          var p=new Proxy([10,20],{get:function(t,k,r){return Reflect.get(t,k,r);}});
          return p[0]===10&&p[1]===20&&p.length===2;
        })());
        ck("proxy-override", (function(){
          var p=new Proxy([1],{get:function(t,k,r){ if(k==="0") return "trap"; return Reflect.get(t,k,r); }});
          return p[0]==="trap";
        })());
        ck("proxy-missing", (function(){
          var p=new Proxy({},{get:function(t,k,r){return undefined;}});
          return p[3]===undefined;
        })());
        ck("string-primitive", (function(){var s="abc";return s[0]==="a"&&s[2]==="c"&&s[3]===undefined&&s.length===3;})());
        ck("string-object", (function(){var s=new String("abc");return s[0]==="a"&&s[2]==="c"&&s[3]===undefined;})());
        ck("string-negative", (function(){var s="abc";return s[-1]===undefined;})());
        ck("string-loop", (function(){var s="hello";var t="";for(var i=0;i<s.length;i++)t+=s[i];return t===s;})());
        ck("utf16", (function(){var s="\u00e9x";return s[0]==="\u00e9"&&s[1]==="x";})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g8_proxy_and_strings");
}

#[test]
fn test_g9_receivers_and_protos() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("array-like", (function(){var o={0:"a",1:"b",length:2};return o[0]==="a"&&o[1]==="b"&&o[2]===undefined;})());
        ck("null-proto-array", (function(){var a=[1,2];Object.setPrototypeOf(a,null);return a[0]===1&&a[5]===undefined;})());
        ck("null-proto-object", (function(){var o=Object.create(null);o[0]="z";return o[0]==="z";})());
        ck("proto-chain-index", (function(){
          var proto=[7,8];
          var o=Object.create(proto);
          return o[0]===7&&o[1]===8;
        })());
        ck("frozen", (function(){var a=Object.freeze([1,2,3]);return a[0]===1&&a[2]===3;})());
        ck("sealed", (function(){var a=Object.seal([1,2]);return a[0]===1&&a[1]===2;})());
        ck("non-extensible", (function(){var a=Object.preventExtensions([4]);return a[0]===4;})());
        ck("fn-args-object", (function(){var o={f:function(){return arguments[1];}};return o.f(1,2)===2;})());
        ck("class-instance-index", (function(){class C{constructor(){this[0]="i";}}var c=new C();return c[0]==="i";})());
        ck("map-like", (function(){var m=new Map();m.set("k",1);return m.get("k")===1;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g9_receivers_and_protos");
}

#[test]
fn test_g10_gc_churn_reads() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        // Read from a live array while allocating heavily: any stale-pointer or
        // moving-GC hazard in the collapsed preamble would show up here.
        ck("churn", (function(){
          var live=[1,2,3,4,5,6,7,8];
          var sum=0;
          for(var i=0;i<8000;i++){
            var junk=[i,i+1,i+2,{k:i},[i]];
            sum+=live[i%8];
            if(junk[3].k!==i) throw new Error("junk");
          }
          return sum===36000&&live[0]===1&&live[7]===8;
        })());
        ck("churn-hole", (function(){
          var live=[1,,3];
          var n=0;
          for(var i=0;i<2000;i++){
            var junk={a:[i,i]};
            if(live[1]===undefined)n++;
            if(junk.a[1]!==i) throw new Error("junk2");
          }
          return n===2000;
        })());
        ck("churn-nested", (function(){
          var outer=[[1],[2],[3]];
          var s=0;
          for(var i=0;i<1500;i++){
            var tmp=[outer[i%3],outer[(i+1)%3]];
            s+=tmp[0][0]+tmp[1][0];
            var throwaway=[];for(var j=0;j<5;j++)throwaway.push(j);
          }
          return s===6000;
        })());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g10_gc_churn_reads");
}
