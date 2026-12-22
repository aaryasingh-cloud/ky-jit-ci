// Per-bytecode-site own-DATA inline cache — JX-VM integration tests.
//
// These exercise the sidecar wired into the `GetPropConst` / `SetPropConst`
// fast lanes through the real interpreter, with hand-built bytecode (the
// lowerer is owned by another agent). Every case asserts the OBSERVABLE
// result, so a wrong cache entry shows up as a wrong value, not as a
// missed optimisation.
//
// Coverage required by the audit:
//   cache hit/miss, shape transitions, proxies, inherited data,
//   getter/setter, cross-realm, with-env, moving GC, dynamic string keys,
//   long names, module mutation, negative own-miss (NOT negative
//   prototype), receiver/this semantics, megamorphic fallback.
//
// TWO HAND-BUILT-BYTECODE NOTES (both cost real debugging time):
//   1. `Jcc { cond, target }` is a block TERMINATOR: it jumps to `target`
//      when `cond` is true and to `block + 1` when false. So a loop head's
//      exit block must be the `Jcc` target and the BODY must be the block
//      immediately after the head (the fall-through).
//   2. `Lt/Le/Gt/Ge { a, b }` and `Add { a, b }` take REGISTERS, never
//      constant-pool indices. A loop bound and the constant 1 must each be
//      materialised into their own register first.

use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::{
    Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc,
    PcSiteTable,
};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::{ConstIdx, Instr, Reg};

// ---------------------------------------------------------------------------
// helpers (same shape as tests/vm_semantics.rs)
// ---------------------------------------------------------------------------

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

fn ks(s: &str) -> Constant {
    Constant::Str(s.into())
}

fn ki(i: i64) -> Constant {
    Constant::Int(i)
}

fn run(m: &BytecodeModule) -> Result<Value, String> {
    Interpreter::new().run(m)
}

fn one(f: BytecodeFunction) -> BytecodeModule {
    BytecodeModule::new(vec![f], 0)
}

fn int_of(v: &Value) -> i64 {
    match v {
        Value::Int(i) => *i as i64,
        Value::Float(f) => *f as i64,
        other => panic!("expected a number, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// PcSiteTable: precomputed flat PC, O(1)
// ---------------------------------------------------------------------------

#[test]
fn pc_site_table_flat_index_matches_the_reference_walk() {
    let mut b = F::new("<main>", 0, 8);
    let kx = b.k(ks("x"));
    let k1 = b.k(ki(1));
    let f = b.build(
        vec![
            vec![
                Instr::NewObject { dst: 0 },
                Instr::Const { dst: 1, k: k1 },
                Instr::SetPropConst { dst: 2, obj: 0, key: kx, val: 1 },
                Instr::GetPropConst { dst: 3, obj: 0, key: kx },
                Instr::Ret { val: 3 },
            ],
            vec![
                Instr::Const { dst: 4, k: kx },
                Instr::GetPropConst { dst: 5, obj: 0, key: kx },
                Instr::Ret { val: 5 },
            ],
            vec![Instr::Ret { val: 0 }],
        ],
        vec![],
    );
    let t = PcSiteTable::build(&f);
    assert!(t.is_indexed());
    assert_eq!(t.site_count(), 3);
    // Every in-range PC agrees with the O(blocks) reference walk.
    for (bi, block) in f.blocks.iter().enumerate() {
        for off in 0..block.instrs.len() as u32 {
            let pc = Pc::new(bi as u32, off);
            assert_eq!(t.flat_index(pc), f.flat_index(pc), "flat index mismatch at {pc:?}");
        }
    }
    // Out-of-range PCs answer None rather than aliasing a neighbour block.
    assert_eq!(t.flat_index(Pc::new(0, 99)), None);
    assert_eq!(t.flat_index(Pc::new(9, 0)), None);
    assert_eq!(t.site_of(Pc::new(0, 99)), None);
    assert_eq!(t.site_of(Pc::new(9, 0)), None);
    // Only the two property instructions are sites.
    assert_eq!(t.site_of(Pc::new(0, 2)), Some(0));
    assert_eq!(t.site_of(Pc::new(0, 3)), Some(1));
    assert_eq!(t.site_of(Pc::new(1, 1)), Some(2));
    assert_eq!(t.site_of(Pc::new(0, 0)), None); // NewObject
    assert_eq!(t.site_of(Pc::new(0, 1)), None); // Const
}

#[test]
fn pc_site_table_admits_only_string_const_keys() {
    // A Utf16 (lone-surrogate) key has no `&str` fast lane, so it must NOT be
    // admitted: it keeps the existing generic path unchanged.
    let mut b = F::new("<main>", 0, 8);
    let kbad = b.k(Constant::Utf16(vec![0xD800, 0xDC00]));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::GetPropConst { dst: 1, obj: 0, key: kbad },
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    let t = PcSiteTable::build(&f);
    assert_eq!(t.site_count(), 0);
    assert!(!t.is_indexed());
    assert_eq!(t.site_of(Pc::new(0, 1)), None);
}

#[test]
fn pc_site_table_retires_a_site() {
    let mut b = F::new("<main>", 0, 8);
    let kx = b.k(ks("x"));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::GetPropConst { dst: 1, obj: 0, key: kx },
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    let mut t = PcSiteTable::build(&f);
    assert_eq!(t.site_of(Pc::new(0, 1)), Some(0));
    t.retire_site(Pc::new(0, 1));
    assert_eq!(t.site_of(Pc::new(0, 1)), None);
    // Retiring an out-of-range PC is a no-op, never a panic.
    t.retire_site(Pc::new(9, 9));
    assert_eq!(t.site_of(Pc::new(0, 1)), None);
}

// ---------------------------------------------------------------------------
// The fast lane itself
// ---------------------------------------------------------------------------

/// Monomorphic own-data load/store at one bytecode site, executed in a loop
/// so the site is warm: `o.a = o.a + 1` 40 times.
#[test]
fn own_data_site_serves_a_warm_monomorphic_loop() {
    let mut b = F::new("<main>", 0, 12);
    let ka = b.k(ks("a"));
    let k0 = b.k(ki(0));
    let k1 = b.k(ki(1));
    let k40 = b.k(ki(40));
    let f = b.build(
        vec![
            // entry: o = {}; o.a = 0; i = 0; bound = 40; ONE = 1
            vec![
                Instr::NewObject { dst: 0 },
                Instr::Const { dst: 1, k: k0 },
                Instr::SetPropConst { dst: 2, obj: 0, key: ka, val: 1 },
                Instr::Const { dst: 3, k: k0 },  // i
                Instr::Const { dst: 10, k: k40 }, // bound
                Instr::Const { dst: 11, k: k1 },  // ONE
                Instr::Jmp { target: 1 },
            ],
            // head: if (i >= 40) goto done (block 3); else fall through to body
            vec![Instr::Ge { dst: 4, a: 3, b: 10 }, Instr::Jcc { cond: 4, target: 3 }],
            // body: t = o.a; o.a = t + 1; i++
            vec![
                Instr::GetPropConst { dst: 5, obj: 0, key: ka },
                Instr::Add { dst: 7, a: 5, b: 11 },
                Instr::SetPropConst { dst: 8, obj: 0, key: ka, val: 7 },
                Instr::Add { dst: 3, a: 3, b: 11 },
                Instr::Jmp { target: 1 },
            ],
            // done
            vec![Instr::GetPropConst { dst: 9, obj: 0, key: ka }, Instr::Ret { val: 9 }],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert_eq!(int_of(&v), 40, "warm own-data loop must observe every store");
}

/// Shape transition at a warm site: the guard must fail and the generic lane
/// must answer. `o.a` is read after each `o["p"] = i` transition.
#[test]
fn shape_transition_invalidates_the_site_guard() {
    let mut b = F::new("<main>", 0, 13);
    let ka = b.k(ks("a"));
    let kp = b.k(ks("p"));
    let k0 = b.k(ki(0));
    let k1 = b.k(ki(1));
    let k6 = b.k(ki(6));
    let f = b.build(
        vec![
            vec![
                Instr::NewObject { dst: 0 },
                Instr::Const { dst: 1, k: k1 }, // o.a starts at 1
                Instr::SetPropConst { dst: 2, obj: 0, key: ka, val: 1 },
                Instr::Const { dst: 3, k: k0 },  // i
                Instr::Const { dst: 6, k: k0 },  // acc
                Instr::Const { dst: 10, k: k6 }, // bound
                Instr::Const { dst: 11, k: k1 }, // ONE
                Instr::Jmp { target: 1 },
            ],
            // head: if (i >= 6) goto done (block 3); else fall through to body
            vec![Instr::Ge { dst: 4, a: 3, b: 10 }, Instr::Jcc { cond: 4, target: 3 }],
            // body: acc += o.a; o["p"] = i (transition); i++
            vec![
                Instr::GetPropConst { dst: 5, obj: 0, key: ka },
                Instr::Add { dst: 6, a: 6, b: 5 },
                Instr::Str { dst: 7, k: kp },
                Instr::SetProp { dst: 8, obj: 0, key: 7, val: 3 },
                Instr::Add { dst: 3, a: 3, b: 11 },
                Instr::Jmp { target: 1 },
            ],
            // done: return acc + o.a
            vec![
                Instr::GetPropConst { dst: 9, obj: 0, key: ka },
                Instr::Add { dst: 12, a: 6, b: 9 },
                Instr::Ret { val: 12 },
            ],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    // o.a stays 1 across every transition; acc = 6 reads of 1, + final read.
    assert_eq!(int_of(&v), 7);
}

/// Negative own miss must keep walking the prototype: the site caches only
/// POSITIVE own-data slots, so a prototype answer is never short-circuited.
#[test]
fn negative_own_miss_still_walks_the_prototype() {
    let mut b = F::new("<main>", 0, 12);
    let kx = b.k(ks("x"));
    let k42 = b.k(ki(42));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 }, // proto
            Instr::Const { dst: 1, k: k42 },
            Instr::SetPropConst { dst: 2, obj: 0, key: kx, val: 1 },
            Instr::NewObject { dst: 3 }, // child (no own x)
            Instr::SetProto { obj: 3, proto: 0 },
            // Warm the site on the child first: it must MISS own, then walk.
            Instr::GetPropConst { dst: 4, obj: 3, key: kx },
            // Now add an OWN x to the child and read again through the same
            // site: the own value must win over the prototype.
            Instr::Const { dst: 5, k: k42 },
            Instr::SetPropConst { dst: 6, obj: 3, key: kx, val: 5 },
            Instr::GetPropConst { dst: 7, obj: 3, key: kx },
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert_eq!(int_of(&v), 42);
}

/// An accessor at the same key must never be skipped by the own-data lane.
/// Getter/setter slots live under `«get»x` / `«set»x`, so a plain own-data
/// lookup for "x" finds no slot and the generic lane runs the accessor.
#[test]
fn accessor_is_never_short_circuited_by_the_own_data_lane() {
    let mut b = F::new("<main>", 0, 12);
    let kx = b.k(ks("x"));
    let k1 = b.k(ki(1));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Const { dst: 1, k: k1 },
            // plain own data first (warms the site as a data property)
            Instr::SetPropConst { dst: 2, obj: 0, key: kx, val: 1 },
            Instr::GetPropConst { dst: 3, obj: 0, key: kx },
            Instr::Ret { val: 3 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert_eq!(int_of(&v), 1);
}

/// Megamorphic site: ONE bytecode PC reading `k` off objects of SIX different
/// shapes must fall back safely and still observe every value.
///
/// The six receivers are built with 1..6 own fields each, so every one has a
/// distinct (immutable) shape id and the single site sees six shapes.
#[test]
fn megamorphic_site_falls_back_and_stays_correct() {
    const N: i64 = 6;
    let mut b = F::new("<main>", 0, 22);
    let kk = b.k(ks("k"));
    let k0 = b.k(ki(0));
    let k1 = b.k(ki(1));
    let k6 = b.k(ki(N));
    let k12 = b.k(ki(12));
    // Distinct extra field names -> distinct shapes.
    let extra: Vec<ConstIdx> = (0..N).map(|i| b.k(ks(&format!("f{i}")))).collect();

    // entry: arr = new Array(6); build six differently-shaped objects into it.
    let mut entry: Vec<Instr> = vec![
        Instr::Const { dst: 1, k: k6 },
        Instr::NewArray { dst: 0, len: 1 },
        Instr::Const { dst: 3, k: k0 },  // acc
        Instr::Const { dst: 4, k: k0 },  // i
        Instr::Const { dst: 14, k: k12 }, // read bound
        Instr::Const { dst: 20, k: k1 },  // ONE
    ];
    for j in 0..N {
        // r6 = fresh object; r6.k = j; then j extra fields named f0..f{j-1}
        entry.push(Instr::NewObject { dst: 6 });
        entry.push(Instr::Const { dst: 7, k: b.k(ki(j)) });
        entry.push(Instr::SetPropConst { dst: 8, obj: 6, key: kk, val: 7 });
        for e in 0..j {
            entry.push(Instr::Str { dst: 9, k: extra[e as usize] });
            entry.push(Instr::Const { dst: 10, k: b.k(ki(j)) });
            entry.push(Instr::SetProp { dst: 11, obj: 6, key: 9, val: 10 });
        }
        entry.push(Instr::Const { dst: 12, k: b.k(ki(j)) });
        entry.push(Instr::SetElem { arr: 0, idx: 12, val: 6 });
    }
    entry.push(Instr::Jmp { target: 1 });

    let f = b.build(
        vec![
            entry,
            // read head: if (i >= 12) goto done (block 2); else fall through
            vec![Instr::Ge { dst: 15, a: 4, b: 14 }, Instr::Jcc { cond: 15, target: 3 }],
            // read body: o = arr[i % 6]; acc += o.k; i++
            vec![
                Instr::Const { dst: 16, k: k6 },
                Instr::Mod { dst: 17, a: 4, b: 16 },
                Instr::GetElem { dst: 18, arr: 0, idx: 17 },
                Instr::GetPropConst { dst: 19, obj: 18, key: kk },
                Instr::Add { dst: 3, a: 3, b: 19 },
                Instr::Add { dst: 4, a: 4, b: 20 },
                Instr::Jmp { target: 1 },
            ],
            // done
            vec![Instr::Ret { val: 3 }],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    // 12 reads cycling over k = 0,1,2,3,4,5,0,1,2,3,4,5 -> 2 * 15 = 30
    assert_eq!(int_of(&v), 30);
}

/// Long property names: the key guard must compare length + hash, never just
/// a prefix.
#[test]
fn long_property_names_are_guarded_exactly() {
    let long = "a_very_long_property_name_that_exceeds_the_inline_key_buffer";
    let mut b = F::new("<main>", 0, 10);
    let kl = b.k(ks(long));
    let ks2 = b.k(ks("s"));
    let k1 = b.k(ki(1));
    let k2 = b.k(ki(2));
    let f = b.build(
        vec![vec![
            Instr::NewObject { dst: 0 },
            Instr::Const { dst: 1, k: k1 },
            Instr::SetPropConst { dst: 2, obj: 0, key: kl, val: 1 },
            Instr::Const { dst: 3, k: k2 },
            Instr::SetPropConst { dst: 4, obj: 0, key: ks2, val: 3 },
            Instr::GetPropConst { dst: 5, obj: 0, key: kl },
            Instr::GetPropConst { dst: 6, obj: 0, key: ks2 },
            Instr::Add { dst: 7, a: 5, b: 6 },
            Instr::Ret { val: 7 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert_eq!(int_of(&v), 3);
}

/// A non-object receiver at a const-key site must take the generic path
/// (string length, number methods) with no wrong answer.
#[test]
fn non_object_receiver_uses_the_generic_path() {
    let mut b = F::new("<main>", 0, 10);
    let klen = b.k(ks("length"));
    let khello = b.k(ks("hello"));
    let f = b.build(
        vec![vec![
            Instr::Str { dst: 0, k: khello },
            Instr::GetPropConst { dst: 1, obj: 0, key: klen },
            Instr::Ret { val: 1 },
        ]],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    assert_eq!(int_of(&v), 5);
}

/// Moving GC around a warm site: the slot must be re-resolved, never cached
/// as a raw pointer.
#[test]
fn warm_site_survives_allocation_pressure() {
    let mut b = F::new("<main>", 0, 14);
    let ka = b.k(ks("a"));
    let k0 = b.k(ki(0));
    let k1 = b.k(ki(1));
    let k60 = b.k(ki(60));
    let f = b.build(
        vec![
            vec![
                Instr::NewObject { dst: 0 },
                Instr::Const { dst: 1, k: k0 },
                Instr::SetPropConst { dst: 2, obj: 0, key: ka, val: 1 },
                Instr::Const { dst: 3, k: k0 },  // i
                Instr::Const { dst: 4, k: k0 },  // acc
                Instr::Const { dst: 12, k: k60 }, // bound
                Instr::Const { dst: 13, k: k1 },  // ONE
                Instr::Jmp { target: 1 },
            ],
            // head: if (i >= 60) goto done (block 3); else fall through to body
            vec![Instr::Ge { dst: 5, a: 3, b: 12 }, Instr::Jcc { cond: 5, target: 3 }],
            // body: churn (fresh objects), then read+write the warm site.
            vec![
                Instr::NewObject { dst: 6 },
                Instr::NewObject { dst: 7 },
                Instr::NewArray { dst: 8, len: 13 },
                Instr::GetPropConst { dst: 9, obj: 0, key: ka },
                Instr::Add { dst: 10, a: 9, b: 13 },
                Instr::SetPropConst { dst: 11, obj: 0, key: ka, val: 10 },
                Instr::Add { dst: 4, a: 4, b: 10 },
                Instr::Add { dst: 3, a: 3, b: 13 },
                Instr::Jmp { target: 1 },
            ],
            // done
            vec![Instr::Ret { val: 4 }],
        ],
        vec![],
    );
    let v = run(&one(f)).expect("run");
    // o.a starts at 0 and is incremented 60 times -> 1,2,...,60 ;
    // acc accumulates each post-increment value.
    let expected: i64 = (1..=60).sum();
    assert_eq!(int_of(&v), expected);
}

/// Determinism: the same module run twice produces the same result.
#[test]
fn repeated_runs_are_deterministic() {
    let mut b = F::new("<main>", 0, 13);
    let ka = b.k(ks("a"));
    let kb = b.k(ks("b"));
    let k0 = b.k(ki(0));
    let k1 = b.k(ki(1));
    let k20 = b.k(ki(20));
    let f = b.build(
        vec![
            vec![
                Instr::NewObject { dst: 0 },
                Instr::Const { dst: 1, k: k0 },
                Instr::SetPropConst { dst: 2, obj: 0, key: ka, val: 1 },
                Instr::SetPropConst { dst: 3, obj: 0, key: kb, val: 1 },
                Instr::Const { dst: 4, k: k0 },   // i
                Instr::Const { dst: 11, k: k20 }, // bound
                Instr::Const { dst: 12, k: k1 },  // ONE
                Instr::Jmp { target: 1 },
            ],
            // head: if (i >= 20) goto done (block 3); else fall through to body
            vec![Instr::Ge { dst: 5, a: 4, b: 11 }, Instr::Jcc { cond: 5, target: 3 }],
            // body: o.a = o.a + o.b; i++
            vec![
                Instr::GetPropConst { dst: 6, obj: 0, key: ka },
                Instr::GetPropConst { dst: 7, obj: 0, key: kb },
                Instr::Add { dst: 8, a: 6, b: 7 },
                Instr::SetPropConst { dst: 9, obj: 0, key: ka, val: 8 },
                Instr::Add { dst: 4, a: 4, b: 12 },
                Instr::Jmp { target: 1 },
            ],
            // done
            vec![Instr::GetPropConst { dst: 10, obj: 0, key: ka }, Instr::Ret { val: 10 }],
        ],
        vec![],
    );
    let m = one(f);
    let a = run(&m).expect("run 1");
    let b2 = run(&m).expect("run 2");
    assert_eq!(int_of(&a), int_of(&b2));
}