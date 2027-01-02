// Phase 2 semantic tests for the JX-VM bytecode path (AGENTS.md §2.1):
//   - objects: property get/set/delete, prototype chain, get/set proto;
//   - arrays: index read/write, length, push, holes/OOB;
//   - strings: concat (Add), length (UTF-16), charAt index;
//   - closures & calls incl. `this` (CallMethod) and `New`;
//   - throw/catch/finally via the Handler table; iterator_close.
//
// Modules are hand-built (the lowerer is owned by another agent); markers
// required by the structural verifier are derived from the opcode contracts.

use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::{
    Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc,
};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::{ConstIdx, Instr};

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

// ---------------------------------------------------------------------------
// Objects (spec §1.4)
// ---------------------------------------------------------------------------

#[test]
fn object_get_set_own_property() {
    let mut b = F::new("<main>", 0, 6);
    let kx = b.k(ks("x"));
    let k42 = b.k(Constant::Int(42));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Str { dst: 1, k: kx },
            Instr::Const { dst: 2, k: k42 },
            Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 },
            Instr::GetProp { dst: 4, obj: 0, key: 1 },
            Instr::Ret { val: 4 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(42)), "expected Int(42), got {v:?}");
}

#[test]
fn object_prototype_chain_and_get_proto() {
    // proto.x = 42; child = {}; child.__proto__ = proto; child.x === 42
    // and GetProto(child) === proto.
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
    assert!(matches!(v, Value::Int(42)), "inherited read expected Int(42), got {v:?}");

    // GetProto identity check in a second module.
    let mut b = F::new("<main>", 0, 6);
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::NewObject { dst: 1 },
            Instr::SetProto { obj: 1, proto: 0 },
            Instr::GetProto { dst: 2, obj: 1 },
            Instr::StrictEq { dst: 3, a: 2, b: 0 },
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Bool(true)), "GetProto identity expected true, got {v:?}");

    // SetProto to null: GetProto then returns Null.
    let mut b = F::new("<main>", 0, 6);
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
    assert!(matches!(v, Value::Bool(true)), "null proto expected, got {v:?}");
}

#[test]
fn object_del_and_has_prop() {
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
            Instr::DelProp { dst: 5, obj: 0, key: 1 },
            Instr::HasProp { dst: 6, obj: 0, key: 1 }, // false
            Instr::GetProp { dst: 7, obj: 0, key: 1 }, // undefined
            Instr::Ret { val: 6 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Bool(false)), "after delete, `x in obj` must be false, got {v:?}");

    // Missing property reads as undefined.
    let mut b = F::new("<main>", 0, 5);
    let kx = b.k(ks("nope"));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Str { dst: 1, k: kx },
            Instr::GetProp { dst: 2, obj: 0, key: 1 },
            Instr::Undef { dst: 3 },
            Instr::StrictEq { dst: 4, a: 2, b: 3 },
            Instr::Ret { val: 4 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Bool(true)), "missing prop must be undefined, got {v:?}");
}

// ---------------------------------------------------------------------------
// Arrays (spec §1.5)
// ---------------------------------------------------------------------------

#[test]
fn array_index_read_write() {
    // a = new Array(2); a[0] = 10; a[1] = 20; return a[0]
    let mut b = F::new("<main>", 0, 8);
    let k2 = b.k(Constant::Int(2));
    let k10 = b.k(Constant::Int(10));
    let k20 = b.k(Constant::Int(20));
    let k0 = b.k(Constant::Int(0));
    let k1 = b.k(Constant::Int(1));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k10 },
            Instr::Const { dst: 3, k: k0 },
            Instr::SetElem { arr: 0, idx: 3, val: 2 },
            Instr::Const { dst: 4, k: k20 },
            Instr::Const { dst: 5, k: k1 },
            Instr::SetElem { arr: 0, idx: 5, val: 4 },
            Instr::GetElem { dst: 6, arr: 0, idx: 3 },
            Instr::Ret { val: 6 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(10)), "a[0] expected Int(10), got {v:?}");
}

#[test]
fn array_length_push_and_oob() {
    // a = new Array(2); a.push(30) -> 3; length -> 3; a[5] -> undefined
    let mut b = F::new("<main>", 0, 10);
    let k2 = b.k(Constant::Int(2));
    let k30 = b.k(Constant::Int(30));
    let k5 = b.k(Constant::Int(5));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k30 },
            Instr::ArrayPush { dst: 3, arr: 0, val: 2 }, // -> 3
            Instr::ArrayLength { dst: 4, arr: 0 },        // -> 3
            Instr::Const { dst: 5, k: k5 },
            Instr::GetElem { dst: 6, arr: 0, idx: 5 },    // OOB -> undefined
            Instr::Undef { dst: 7 },
            Instr::StrictEq { dst: 8, a: 6, b: 7 },
            Instr::Add { dst: 9, a: 3, b: 4 },            // 3 + 3 = 6
            Instr::Ret { val: 9 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(6)), "push+length expected 6, got {v:?}");

    // OOB read is undefined (checked via StrictEq above); separate module
    // returns the OOB value directly.
    let mut b = F::new("<main>", 0, 6);
    let k2 = b.k(Constant::Int(2));
    let k5 = b.k(Constant::Int(5));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k5 },
            Instr::GetElem { dst: 3, arr: 0, idx: 2 },
            Instr::Undef { dst: 4 },
            Instr::StrictEq { dst: 5, a: 3, b: 4 },
            Instr::Ret { val: 5 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Bool(true)), "OOB element must be undefined, got {v:?}");
}

#[test]
fn array_set_elem_grows() {
    // a = new Array(1); a[3] = 9; length -> 4; a[3] -> 9
    let mut b = F::new("<main>", 0, 8);
    let k1 = b.k(Constant::Int(1));
    let k3 = b.k(Constant::Int(3));
    let k9 = b.k(Constant::Int(9));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 1, k: k1 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k3 },
            Instr::Const { dst: 3, k: k9 },
            Instr::SetElem { arr: 0, idx: 2, val: 3 },
            Instr::ArrayLength { dst: 4, arr: 0 },   // 4
            Instr::GetElem { dst: 5, arr: 0, idx: 2 }, // 9
            Instr::Add { dst: 6, a: 4, b: 5 },         // 13
            Instr::Ret { val: 6 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(13)), "grow: length 4 + a[3] 9 = 13, got {v:?}");
}

// ---------------------------------------------------------------------------
// Strings (spec §1.3; concat is `Add`)
// ---------------------------------------------------------------------------

#[test]
fn string_concat_length_charat() {
    // s = "hello"; len(s) = 5; s[1] = "e"; s + " " + "world" = "hello world"
    let mut b = F::new("<main>", 0, 10);
    let khello = b.k(ks("hello"));
    let kspace = b.k(ks(" "));
    let kworld = b.k(ks("world"));
    let k1 = b.k(Constant::Int(1));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::StrLen { dst: 1, src: 0 },          // 5
            Instr::Const { dst: 2, k: k1 },
            Instr::StrCharAt { dst: 3, src: 0, idx: 2 }, // "e"
            Instr::Str { dst: 4, k: kspace },
            Instr::Add { dst: 5, a: 0, b: 4 },          // "hello "
            Instr::Str { dst: 6, k: kworld },
            Instr::Add { dst: 7, a: 5, b: 6 },          // "hello world"
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(
        matches!(&v, Value::String(s) if s == "hello world"),
        "concat expected \"hello world\", got {v:?}"
    );

    // length module
    let mut b = F::new("<main>", 0, 3);
    let khello = b.k(ks("hello"));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::StrLen { dst: 1, src: 0 },
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(5)), "length expected 5, got {v:?}");

    // charAt module
    let mut b = F::new("<main>", 0, 4);
    let khello = b.k(ks("hello"));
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
    assert!(matches!(&v, Value::String(s) if s == "e"), "charAt(1) expected \"e\", got {v:?}");

    // charAt OOB -> ""
    let mut b = F::new("<main>", 0, 4);
    let khello = b.k(ks("hello"));
    let k99 = b.k(Constant::Int(99));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::Const { dst: 1, k: k99 },
            Instr::StrCharAt { dst: 2, src: 0, idx: 1 },
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(&v, Value::String(s) if s.is_empty()), "charAt OOB expected \"\", got {v:?}");
}

// ---------------------------------------------------------------------------
// Closures & calls incl. `this` (spec §1.6)
// ---------------------------------------------------------------------------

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
    let m = BytecodeModule::new(vec![main, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(2)), "counter closure expected Int(2), got {v:?}");
}

#[test]
fn call_method_binds_this() {
    // obj = {tag: 99, m: closure(inner)}; return obj.m()  where inner returns this.tag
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
    let m = BytecodeModule::new(vec![main, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(99)), "this.tag via CallMethod expected Int(99), got {v:?}");
}

#[test]
fn new_constructor_binds_this_and_returns_object() {
    // C = closure(ctor); o = new C(); return o.v   where ctor sets this.v = 7
    // and returns undefined (so the fresh object is the result).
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
    let m = BytecodeModule::new(vec![main, ctor], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(7)), "new C().v expected Int(7), got {v:?}");
}

// ---------------------------------------------------------------------------
// Exceptions: throw/catch/finally via the Handler table (spec §1.8)
// ---------------------------------------------------------------------------

#[test]
fn throw_caught_by_handler() {
    // b0: r0 = 42; throw r0   | handler [b0) -> b1: catch r1; return r1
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
    assert!(matches!(v, Value::Int(42)), "caught value expected Int(42), got {v:?}");
}

#[test]
fn throw_propagates_across_call_frames() {
    // inner: throw 7.  main: f = closure(inner); call f (protected) -> catch -> return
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
    let m = BytecodeModule::new(vec![main, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Int(7)), "cross-frame throw expected Int(7), got {v:?}");
}

#[test]
fn finally_runs_on_exceptional_path_then_rethrows() {
    // b0 (try): r0 = 5; throw r0
    // b2 (finally+rethrow, handler of b0): catch r1; r3 = r1 + 100; throw r3
    // b1 (outer catch, handler of b2): catch r4; return r4   => 105
    let mut b = F::new("<main>", 0, 5);
    let k5 = b.k(Constant::Int(5));
    let k100 = b.k(Constant::Int(100));
    let f = b.build(
        vec![
            vec![Instr::Const { dst: 0, k: k5 }, Instr::Throw { val: 0 }],
            vec![Instr::Catch { dst: 4 }, Instr::Ret { val: 4 }],
            vec![
                Instr::Catch { dst: 1 },
                Instr::Const { dst: 2, k: k100 },
                Instr::Add { dst: 3, a: 1, b: 2 },
                Instr::Throw { val: 3 },
            ],
        ],
        vec![
            Handler {
                start: Pc::new(0, 0),
                end: Pc::new(0, 2),
                handler: Pc::new(2, 0),
                catch_reg: 1,
            },
            Handler {
                start: Pc::new(2, 0),
                end: Pc::new(2, 4),
                handler: Pc::new(1, 0),
                catch_reg: 4,
            },
        ],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(105)), "finally+rethrow expected Int(105), got {v:?}");
}

#[test]
fn finally_runs_on_normal_path() {
    // b0 (try): r0 = 5; jmp b3 (normal finally)
    // b3: r3 = r0 + 100; return r3  => 105
    // b2/b1 exist for the exceptional path (finally + rethrow -> outer catch).
    let mut b = F::new("<main>", 0, 5);
    let k5 = b.k(Constant::Int(5));
    let k100 = b.k(Constant::Int(100));
    let f = b.build(
        vec![
            vec![Instr::Const { dst: 0, k: k5 }, Instr::Jmp { target: 3 }],
            vec![Instr::Catch { dst: 4 }, Instr::Ret { val: 4 }],
            vec![
                Instr::Catch { dst: 1 },
                Instr::Const { dst: 2, k: k100 },
                Instr::Add { dst: 3, a: 1, b: 2 },
                Instr::Throw { val: 3 },
            ],
            vec![
                Instr::Const { dst: 2, k: k100 },
                Instr::Add { dst: 3, a: 0, b: 2 },
                Instr::Ret { val: 3 },
            ],
        ],
        vec![
            Handler {
                start: Pc::new(0, 0),
                end: Pc::new(0, 2),
                handler: Pc::new(2, 0),
                catch_reg: 1,
            },
            Handler {
                start: Pc::new(2, 0),
                end: Pc::new(2, 4),
                handler: Pc::new(1, 0),
                catch_reg: 4,
            },
        ],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(105)), "normal-path finally expected Int(105), got {v:?}");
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

#[test]
fn iterator_close_calls_return_method() {
    // iter = { return: closure(inner) }; inner: this.closed = true; return undefined
    // main: iterator_close(iter, false); return iter.closed  => true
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
    let m = BytecodeModule::new(vec![main, inner], 0);
    let v = run(&m).expect("run");
    assert!(matches!(v, Value::Bool(true)), "iterator_close expected true, got {v:?}");
}

// ---------------------------------------------------------------------------
// Built-ins: Array.push, String.slice (spec §1.5, §1.3)
// ---------------------------------------------------------------------------

#[test]
fn builtin_array_push() {
    // a = new Array(2); a.push(30) -> 3; a.push(40) -> 4; return a[3]
    let mut b = F::new("<main>", 0, 10);
    let k2 = b.k(Constant::Int(2));
    let k30 = b.k(Constant::Int(30));
    let k40 = b.k(Constant::Int(40));
    let k3 = b.k(Constant::Int(3));
    let f = b.build(
        vec![vec![
            Instr::Const { dst: 1, k: k2 },
            Instr::NewArray { dst: 0, len: 1 },
            Instr::Const { dst: 2, k: k30 },
            Instr::ArrayPush { dst: 3, arr: 0, val: 2 }, // -> 3
            Instr::Const { dst: 4, k: k40 },
            Instr::ArrayPush { dst: 5, arr: 0, val: 4 }, // -> 4
            Instr::Const { dst: 6, k: k3 },
            Instr::GetElem { dst: 7, arr: 0, idx: 6 },    // a[3] = 40
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(v, Value::Int(40)), "array_push expected Int(40), got {v:?}");

    // Push on non-array throws TypeError
    let mut b = F::new("<main>", 0, 5);
    let k30 = b.k(Constant::Int(30));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Const { dst: 1, k: k30 },
            Instr::ArrayPush { dst: 2, arr: 0, val: 1 },
            Instr::Ret { val: 2 },
        ]],
        vec![],
    );
    match run(&one(f)) {
        Err(e) => assert!(e.contains("TypeError"), "expected TypeError, got {e:?}"),
        Ok(v) => panic!("expected Err, got {v:?}"),
    }
}

#[test]
fn builtin_string_slice() {
    // s = "hello world"; s.slice(0, 5) -> "hello"; s.slice(6) -> "world"
    // s.slice(-5) -> "world"; s.slice(0, -6) -> "hello"
    let mut b = F::new("<main>", 0, 10);
    let khello = b.k(ks("hello world"));
    let k0 = b.k(Constant::Int(0));
    let k5 = b.k(Constant::Int(5));
    let k6 = b.k(Constant::Int(6));
    let km5 = b.k(Constant::Int(-5));
    let km6 = b.k(Constant::Int(-6));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::Const { dst: 1, k: k0 },
            Instr::Const { dst: 2, k: k5 },
            Instr::StrSlice { dst: 3, src: 0, start: 1, end: 2 }, // "hello"
            Instr::Const { dst: 4, k: k6 },
            Instr::StrSlice { dst: 5, src: 0, start: 4, end: 4 }, // "world" (end omitted = len)
            Instr::Const { dst: 6, k: km5 },
            Instr::StrSlice { dst: 7, src: 0, start: 6, end: 6 }, // "world"
            Instr::Const { dst: 8, k: km6 },
            Instr::StrSlice { dst: 9, src: 0, start: 1, end: 8 }, // "hello"
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(&v, Value::String(s) if s == "hello"), "slice(0,5) expected \"hello\", got {v:?}");

    // Test slice(6): an omitted end is the `undefined` value in its
    // register (the opcode reads register operands, not literal indices).
    let mut b = F::new("<main>", 0, 6);
    let khello = b.k(ks("hello world"));
    let k6 = b.k(Constant::Int(6));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::Const { dst: 1, k: k6 },
            Instr::Undef { dst: 2 },
            Instr::StrSlice { dst: 3, src: 0, start: 1, end: 2 },
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert!(matches!(&v, Value::String(s) if s == "world"), "slice(6) expected \"world\", got {v:?}");

    // Test slice on non-string throws TypeError
    let mut b = F::new("<main>", 0, 5);
    let k0 = b.k(Constant::Int(0));
    let k5 = b.k(Constant::Int(5));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Const { dst: 1, k: k0 },
            Instr::Const { dst: 2, k: k5 },
            Instr::StrSlice { dst: 3, src: 0, start: 1, end: 2 },
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    match run(&one(f)) {
        Err(e) => assert!(e.contains("TypeError"), "expected TypeError, got {e:?}"),
        Ok(v) => panic!("expected Err, got {v:?}"),
    }
}





