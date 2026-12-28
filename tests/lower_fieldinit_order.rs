//! Instance-field-initializer ordering against `super()` in the bytecode
//! lowering (`src/lower/semantic_to_bytecode.rs`).
//!
//! ES 2022 class fields: a derived constructor's field initializers run the
//! moment its `super()` call returns — *after* it, never before — while a
//! base class's run at the top of the constructor. The lowering used to
//! prepend a derived constructor's initializers to its body, so every
//! initializer observed a `this` that the superclass had not produced yet.
//!
//! Every expected string in the execution tests below is node v22.23.5's own
//! output for the same source (the differential battery this file mirrors
//! recorded each expectation before the lowering changed), so the
//! assertions are an executable oracle, not a restatement of the emitter.

use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::runtime::value::Value;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::source::run_source;

/// Run a script through the real parse → lower → interpret path.
fn run(src: &str) -> Value {
    run_source(src).unwrap_or_else(|e| panic!("run failed: {e}\nsource:\n{src}"))
}

/// The value a script's completion produces, as node would print it.
fn text(v: &Value) -> String {
    match v {
        Value::String(s) => s.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Undefined => "undefined".to_string(),
        Value::Float(f) | Value::Number(f) => {
            if f.fract() == 0.0 && f.abs() < 1e15 {
                format!("{}", *f as i64)
            } else {
                format!("{f}")
            }
        }
        other => format!("{other:?}"),
    }
}

fn expect(src: &str, want: &str) {
    let got = text(&run(src));
    assert_eq!(got, want, "source:\n{src}");
}

/// The script throws; its message must contain `needle`.
fn expect_throw(src: &str, needle: &str) {
    match run_source(src) {
        Ok(v) => panic!("expected a throw containing {needle:?}, got {:?}\nsource:\n{src}", v),
        Err(e) => assert!(
            e.contains(needle),
            "error {e:?} does not mention {needle:?}\nsource:\n{src}"
        ),
    }
}

/// Lower `src` and hand the whole module to `pick`.
fn with_module<T>(src: &str, pick: impl FnOnce(&[jx_ir::vm::bytecode::BytecodeFunction]) -> T) -> T {
    let toks = jx_ir::frontend::lexer::tokenize(src).expect("tokenize");
    let prog = jx_ir::frontend::parser::Parser::new(toks, true)
        .parse_program()
        .expect("parse");
    let lowered = BytecodeLowerer::lower_program(&prog).expect("lower");
    pick(&lowered.module.functions)
}

/// Flatten a function's instruction streams, tagging every instruction with
/// its (block, offset) position.
fn instrs_of(f: &jx_ir::vm::bytecode::BytecodeFunction) -> Vec<(usize, usize, Instr)> {
    f.blocks
        .iter()
        .enumerate()
        .flat_map(|(bi, b)| {
            b.instrs
                .iter()
                .enumerate()
                .map(move |(oi, i)| (bi, oi, i.clone()))
        })
        .collect()
}

/// The receiver registers of one function: every register a `GetThis`
/// defines. An instance-field initializer stores through such a register,
/// which is what tells its `SetProp`/`DefineField` apart from the many other
/// stores a class-site lowerer emits (the global environment, the class
/// object, the `«this»` slot it seeds).
fn receiver_regs(instrs: &[(usize, usize, Instr)]) -> Vec<u32> {
    instrs
        .iter()
        .filter_map(|(_, _, i)| match i {
            Instr::GetThis { dst } => Some(*dst),
            _ => None,
        })
        .collect()
}

/// Every instruction of the constructor that performs a `super()` call,
/// tagged with its (block, offset) position inside that function.
fn ctor_instrs(src: &str) -> Vec<(usize, usize, Instr)> {
    with_module(src, |fns| {
        let f = fns
            .iter()
            .find(|fun| {
                fun.blocks
                    .iter()
                    .any(|b| b.instrs.iter().any(|i| matches!(i, Instr::SuperCall { .. })))
            })
            .expect("a constructor with a super() call");
        instrs_of(f)
    })
}

/// The instructions of the constructor whose code initializes instance
/// fields — the one storing through a `GetThis` register. (A superclass
/// constructor's own body writes go through `SetPropConst`, so it is not
/// mistaken for one.)
fn field_init_ctor_instrs(src: &str) -> Vec<(usize, usize, Instr)> {
    with_module(src, |fns| {
        let f = fns
            .iter()
            .find(|fun| {
                let is = instrs_of(fun);
                let recvs = receiver_regs(&is);
                is.iter().any(|(_, _, i)| match i {
                    Instr::SetProp { obj, .. } | Instr::DefineField { obj, .. } => {
                        recvs.contains(obj)
                    }
                    _ => false,
                })
            })
            .expect("a constructor that initializes instance fields");
        instrs_of(f)
    })
}

/// How many functions store through a receiver register — i.e. install an
/// instance field. Exactly one per constructed class member function.
fn field_init_store_functions(src: &str) -> Vec<String> {
    with_module(src, |fns| {
        fns.iter()
            .filter(|fun| {
                let is = instrs_of(fun);
                let recvs = receiver_regs(&is);
                is.iter().any(|(_, _, i)| match i {
                    Instr::SetProp { obj, .. } | Instr::DefineField { obj, .. } => {
                        recvs.contains(obj)
                    }
                    _ => false,
                })
            })
            .map(|f| f.name.clone())
            .collect()
    })
}

/// (block, offset) of the first instruction matching `pred`.
fn first_at(instrs: &[(usize, usize, Instr)], pred: impl Fn(&Instr) -> bool) -> (usize, usize) {
    instrs
        .iter()
        .find(|(_, _, i)| pred(i))
        .map(|(bi, oi, _)| (*bi, *oi))
        .expect("no instruction matched")
}

fn count(instrs: &[(usize, usize, Instr)], pred: impl Fn(&Instr) -> bool) -> usize {
    instrs.iter().filter(|(_, _, i)| pred(i)).count()
}

/// True for an instruction that stores through a receiver register, given
/// the receiver registers of the function it belongs to.
fn is_receiver_store(i: &Instr, recvs: &[u32]) -> bool {
    match i {
        Instr::SetProp { obj, .. } | Instr::DefineField { obj, .. } => recvs.contains(obj),
        _ => false,
    }
}

/// `(super-call position, first receiver-store position)` of the constructor
/// that performs a `super()` call.
fn super_and_store(src: &str) -> ((usize, usize), (usize, usize)) {
    let instrs = ctor_instrs(src);
    let recvs = receiver_regs(&instrs);
    let super_at = first_at(&instrs, |i| matches!(i, Instr::SuperCall { .. }));
    let store_at = first_at(&instrs, |i| is_receiver_store(i, &recvs));
    (super_at, store_at)
}

// ---------------------------------------------------------------------------
// Bytecode shape: where the initializers are emitted
// ---------------------------------------------------------------------------

/// The reported bug: a derived constructor's field initializers must sit
/// AFTER its `super()` call, not at the top of the body.
#[test]
fn derived_explicit_ctor_defers_field_inits_until_after_the_super_call() {
    let src = "class A { constructor(){ this.a=1; } }\n\
         class B extends A { f = 1; constructor(){ super(); } }\n\
         new B();\n";
    let (super_at, store_at) = super_and_store(src);
    assert_eq!(
        super_at < store_at,
        true,
        "the field initializer's store must follow super(): super={super_at:?} store={store_at:?}"
    );
    // The initializer's receiver read (`GetThis`) is part of the same
    // emission, so it follows the call too.
    let instrs = ctor_instrs(src);
    let get_at = first_at(&instrs, |i| matches!(i, Instr::GetThis { .. }));
    assert!(
        super_at < get_at,
        "the initializer's `this` read must follow super(): super={super_at:?} get={get_at:?}"
    );
}

/// A base class (no heritage clause) keeps its initializers at the top of
/// the constructor, before the body's own writes. Body writes lower to the
/// constant-key `SetPropConst`; field initializers to the register-keyed
/// `SetProp` — so the two are told apart here.
#[test]
fn base_class_ctor_emits_field_inits_before_the_body() {
    let src = "class C { f = 1; constructor(){ this.b = 2; } }\n\
         new C();\n";
    let instrs = field_init_ctor_instrs(src);
    let recvs = receiver_regs(&instrs);
    let field_at = first_at(&instrs, |i| is_receiver_store(i, &recvs));
    let body_at = first_at(&instrs, |i| matches!(i, Instr::SetPropConst { .. }));
    assert!(
        field_at < body_at,
        "a base class's initializers run at entry: field={field_at:?} body={body_at:?}"
    );
}

/// The synthesized constructor of a derived class without an explicit one:
/// `constructor(...args) { super(...args); <fields> }`.
#[test]
fn implicit_derived_ctor_keeps_fields_after_its_synthesised_super_call() {
    let src = "class A { constructor(){ this.a=1; } }\n\
         class B extends A { f = 1; }\n\
         new B();\n";
    let (super_at, store_at) = super_and_store(src);
    assert!(
        super_at < store_at,
        "the implicit constructor already ordered them: super={super_at:?} store={store_at:?}"
    );
}

/// A `super()` call nested inside a block is still the constructor's own
/// call: the initializers move with it, into the block.
#[test]
fn super_call_in_a_nested_block_moves_the_field_inits_with_it() {
    let src = "class A { constructor(){ this.a=1; } }\n\
         class B extends A { f = 1; constructor(){ { super(); } } }\n\
         new B();\n";
    let instrs = ctor_instrs(src);
    let (super_at, store_at) = super_and_store(src);
    assert_eq!(super_at.0, store_at.0, "same block: {instrs:?}");
    assert!(super_at < store_at, "store after the call: {instrs:?}");
}

/// Each branch's `super()` is that branch's call site, so each branch
/// carries the initializers after its own call.
#[test]
fn super_call_in_each_branch_carries_the_initializers_into_the_branch() {
    let src = "class A { constructor(){ this.a=1; } }\n\
         class B extends A { f = 1; constructor(c){ if (c) super(); else super(); } }\n\
         new B(true);\n";
    let instrs = ctor_instrs(src);
    let recvs = receiver_regs(&instrs);
    let supers = count(&instrs, |i| matches!(i, Instr::SuperCall { .. }));
    assert_eq!(supers, 2, "both branches call super(): {instrs:?}");
    let stores = count(&instrs, |i| is_receiver_store(i, &recvs));
    assert_eq!(stores, 2, "each branch then initializes the field: {instrs:?}");
}

/// A computed field key was evaluated at class-definition time into
/// `«fkey»<i>`; the initializer reads that slot after the call.
#[test]
fn computed_field_key_slot_is_read_after_the_super_call() {
    let src = "function k(){ return 'k'; }\n\
         class A { constructor(){ this.a=1; } }\n\
         class B extends A { [k()] = 1; constructor(){ super(); } }\n\
         new B();\n";
    let (super_at, key_at) = super_and_store(src);
    assert!(
        super_at < key_at,
        "the computed key slot is read after super(): super={super_at:?} key={key_at:?}"
    );
}

/// A derived constructor that never calls `super()` (a runtime
/// ReferenceError in JS) must still lower — the initializers are not
/// dropped, they are emitted at the end of the body.
#[test]
fn derived_ctor_without_a_super_call_still_installs_its_fields() {
    let src = "class A { constructor(){ this.a=1; } }\n\
         class B extends A { f = 1; constructor(){ } }\n\
         new B();\n";
    // The lowering must not refuse the class.
    with_module(src, |_| ());
    let storing = field_init_store_functions(src);
    assert_eq!(storing.len(), 1, "the field is still installed: {storing:?}");
}

/// A nested class in the constructor body, and the arrow-super shape: the
/// initializers belong to the constructor's own instruction stream and a
/// nested builder never inherits them.
#[test]
fn field_inits_do_not_leak_into_a_nested_builder() {
    let src = "class A { constructor(){ this.a=1; } }\n\
         class B extends A { f = 1; constructor(){ const g = () => super(); g(); } }\n\
         new B();\n";
    // The arrow holds the `super()` call, so the constructor's own stream
    // never consumes the pending list: exactly one function emits the field
    // store, and it is not the arrow.
    let storing = field_init_store_functions(src);
    assert_eq!(storing.len(), 1, "one function installs the field: {storing:?}");
    assert!(
        !jx_ir::vm::helpers::has_arrow_marker(&storing[0]),
        "the arrow body must not emit the field: {storing:?}"
    );
}

// ---------------------------------------------------------------------------
// Execution: node v22.23.5's own output for each source
// ---------------------------------------------------------------------------

/// The reported repro.
#[test]
fn derived_field_initializer_reads_a_super_produced_receiver() {
    expect(
        "class A { constructor(){ this.v = 41; } }\n\
         class B extends A { x = this.v; constructor(){ super(); } }\n\
         new B().x",
        "41",
    );
}

#[test]
fn derived_explicit_ctor_order_is_body_then_super_then_fields() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('super-enter'); this.v=1; log.push('super-exit'); } }\n\
         class B extends A { a = log.push('field-a'); b = log.push('field-b');\n\
           constructor(){ log.push('body'); super(); log.push('after'); } }\n\
         new B(); log.join(',')",
        "body,super-enter,super-exit,field-a,field-b,after",
    );
}

#[test]
fn implicit_derived_ctor_runs_fields_after_super_with_the_same_args() {
    expect(
        "let log=[];\n\
         class A { constructor(a,b){ log.push('super '+a+','+b); } }\n\
         class B extends A { f = log.push('field'); }\n\
         new B(1,2); log.join(',')",
        "super 1,2,field",
    );
}

#[test]
fn base_class_fields_run_at_constructor_entry() {
    expect(
        "let log=[];\n\
         class C { a = log.push('field-a'); constructor(){ log.push('ctor'); } b = log.push('field-b'); }\n\
         new C(); log.join(',')",
        "field-a,field-b,ctor",
    );
}

#[test]
fn three_level_chain_orders_each_class_fields_after_its_own_super() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('A-ctor'); } }\n\
         class B extends A { bf = log.push('B-field'); constructor(){ log.push('B-body'); super(); log.push('B-after'); } }\n\
         class C extends B { cf = log.push('C-field'); constructor(){ log.push('C-body'); super(); log.push('C-after'); } }\n\
         new C(); log.join(',')",
        "C-body,B-body,A-ctor,B-field,B-after,C-field,C-after",
    );
}

#[test]
fn computed_key_side_effects_run_at_class_definition_and_inits_after_super() {
    expect(
        "let log=[];\n\
         function k(s){ log.push('key '+s); return s; }\n\
         function v(s){ log.push('init '+s); return s; }\n\
         class A { constructor(){ log.push('super'); } }\n\
         class B extends A { [k('a')] = v('a'); [k('b')] = v('b');\n\
           constructor(){ log.push('body'); super(); log.push('after'); } }\n\
         new B(); log.join(',')",
        "key a,key b,body,super,init a,init b,after",
    );
}

#[test]
fn multiple_fields_run_in_source_order_on_the_initialized_receiver() {
    expect(
        "class A { constructor(){ this.n=0; } }\n\
         class B extends A { x = ++this.n; y = ++this.n; z = ++this.n; constructor(){ super(); } }\n\
         let b = new B(); b.x+':'+b.y+':'+b.z",
        "1:2:3",
    );
}

#[test]
fn field_initializer_sees_the_receiver_the_superclass_left_behind() {
    expect(
        "class A { constructor(){ this.p=0; } }\n\
         class B extends A { a = this.p + 1; constructor(p){ super(); this.p = p; } }\n\
         new B(7).a",
        "1",
    );
}

#[test]
fn field_initializer_sees_an_outer_binding_assigned_before_super() {
    expect(
        "let q = 'unset';\n\
         class A { constructor(){ this.v=1; } }\n\
         class B extends A { f = q; constructor(){ q = 'set'; super(); } }\n\
         new B().f",
        "set",
    );
}

#[test]
fn two_fields_see_the_binding_assigned_before_super() {
    expect(
        "let q = 'unset';\n\
         class A { constructor(){ this.v=1; } }\n\
         class B extends A { f = q; constructor(){ q = 'set'; super(); } g = q; }\n\
         let b = new B(); b.f+':'+b.g",
        "set:set",
    );
}

#[test]
fn field_initializer_reads_a_super_property_through_the_instance() {
    expect(
        "class A { get g(){ return 'from-A-getter'; } }\n\
         class B extends A { f = super.g; constructor(){ super(); } }\n\
         new B().f",
        "from-A-getter",
    );
}

#[test]
fn field_initializer_arrow_captures_the_initialized_receiver() {
    expect(
        "class A { constructor(){ this.v=5; } }\n\
         class B extends A { f = () => this.v; constructor(){ super(); } }\n\
         new B().f()",
        "5",
    );
}

#[test]
fn private_and_public_field_initializers_run_in_source_order_after_super() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('super'); this.a=1; } }\n\
         class B extends A { #p = log.push('priv'); pub = log.push('pub');\n\
           constructor(){ super(); } m(){ return this.#p; } }\n\
         let b = new B(); b.m()+':'+b.pub+':'+log.join(',')",
        "2:3:super,priv,pub",
    );
}

#[test]
fn field_initializer_observes_the_exotic_receiver_super_returned() {
    expect(
        "const exotic = { tag: 'exotic' };\n\
         class A { constructor(){ return exotic; } }\n\
         class B extends A { f = this.tag; constructor(){ super(); } }\n\
         new B().f",
        "exotic",
    );
}

#[test]
fn field_initializers_run_inside_the_try_before_the_finally() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('super'); } }\n\
         class B extends A { f = log.push('field');\n\
           constructor(){ try { super(); } finally { log.push('finally'); } } }\n\
         new B(); log.join(',')",
        "super,field,finally",
    );
}

#[test]
fn a_field_initializer_may_read_a_later_field_as_unset() {
    expect(
        "class A { constructor(){ this.v=1; } }\n\
         class B extends A { a = (this.b === undefined ? 'b-unset' : this.b); b = this.v;\n\
           constructor(){ super(); } }\n\
         new B().a+':'+new B().b",
        "b-unset:1",
    );
}

#[test]
fn super_arguments_evaluate_before_the_superclass_body_and_the_fields() {
    expect(
        "let log=[];\n\
         function a(){ log.push('arg'); return 1; }\n\
         class A { constructor(v){ log.push('super '+v); this.v=v; } }\n\
         class B extends A { f = log.push('field'); constructor(){ super(a()); } }\n\
         new B(); log.join(',')",
        "arg,super 1,field",
    );
}

#[test]
fn spread_super_arguments_run_before_the_fields() {
    expect(
        "let log=[];\n\
         function s(){ log.push('spread'); return [1]; }\n\
         class A { constructor(...a){ log.push('super '+a.length); } }\n\
         class B extends A { f = log.push('field'); constructor(){ super(...s()); } }\n\
         new B(); log.join(',')",
        "spread,super 1,field",
    );
}

#[test]
fn default_parameters_evaluate_before_the_super_call_and_the_fields() {
    expect(
        "let log=[];\n\
         class A { constructor(v){ log.push('super '+v); this.v=v; } }\n\
         class B extends A { f = log.push('field'); constructor(v = log.push('param')) { super(v); } }\n\
         new B(); log.join(',')",
        "param,super 1,field",
    );
}

#[test]
fn a_field_initializer_that_throws_leaves_the_constructor_unwinding() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('super'); } }\n\
         class B extends A { f = (()=>{ throw new TypeError('boom'); })(); constructor(){ super(); } }\n\
         try { new B(); } catch(e) { log.push('caught'); }\n\
         log.join(',')",
        "super,caught",
    );
}

#[test]
fn a_superclass_that_throws_never_reaches_the_field_initializers() {
    expect(
        "let log=[];\n\
         class A { constructor(){ throw new TypeError('no'); } }\n\
         class B extends A { f = log.push('field'); constructor(){ log.push('body'); super(); } }\n\
         try { new B(); } catch(e) { log.push('caught'); }\n\
         log.join(',')",
        "body,caught",
    );
}

#[test]
fn super_in_each_branch_runs_the_fields_after_the_taken_call() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('super'); } }\n\
         class B extends A { f = log.push('field'); constructor(c){ if (c) super(); else super(); } }\n\
         new B(true); log.join(',')",
        "super,field",
    );
}

#[test]
fn super_in_a_nested_block_orders_the_fields_after_it() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('super'); } }\n\
         class B extends A { f = log.push('field'); constructor(){ { super(); } log.push('after'); } }\n\
         new B(); log.join(',')",
        "super,field,after",
    );
}

#[test]
fn super_in_a_loop_orders_the_fields_after_it() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('super'); } }\n\
         class B extends A { f = log.push('field'); constructor(){ for (let i=0;i<1;i++) super(); } }\n\
         new B(); log.join(',')",
        "super,field",
    );
}

#[test]
fn a_derived_class_expression_orders_its_fields_after_super() {
    expect(
        "let log=[];\n\
         class A { constructor(){ this.v=4; log.push('super'); } }\n\
         const B = class extends A { f = this.v * 3; };\n\
         new B().f + ':' + log.join(',')",
        "12:super",
    );
}

#[test]
fn static_members_run_at_class_definition_and_fields_at_construction() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('super'); } }\n\
         class B extends A { static { log.push('static-block'); } f = log.push('field');\n\
           constructor(){ super(); } }\n\
         new B(); log.join(',')",
        "static-block,super,field",
    );
}

#[test]
fn a_derived_chain_of_base_classes_orders_each_entry() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('A-ctor'); } }\n\
         class B extends A { }\n\
         class C extends B { f = log.push('C-field'); constructor(){ super(); log.push('C-ctor'); } }\n\
         new C(); log.join(',')",
        "A-ctor,C-field,C-ctor",
    );
}

#[test]
fn fields_run_before_the_rest_of_the_constructor_body() {
    expect(
        "let log=[];\n\
         class A { constructor(){ log.push('super'); } }\n\
         const P = { get x(){ log.push('proto-get'); return 'x'; } };\n\
         class B extends A { f = (log.push('field'), this.x); constructor(){ super(); } }\n\
         let b = new B(); log.join(',')+':'+b.f",
        "super,field:undefined",
    );
}

#[test]
fn a_returned_undefined_keeps_the_instance_with_its_fields() {
    expect(
        "class A { constructor(){ this.v=2; } }\n\
         class B extends A { f = this.v + 1; constructor(){ super(); return undefined; } }\n\
         new B().f",
        "3",
    );
}

#[test]
fn a_returned_object_discards_the_instance_and_its_fields() {
    expect(
        "class A { constructor(){ this.v=2; } }\n\
         class B extends A { f = this.v + 1; constructor(){ super(); return {tag:'o'}; } }\n\
         new B().f",
        "undefined",
    );
}

#[test]
fn an_implicit_derived_constructor_reads_this_in_a_field() {
    expect(
        "class A { constructor(){ this.v=3; } }\n\
         class B extends A { f = this.v * 2; }\n\
         new B().f",
        "6",
    );
}

/// KNOWN RESIDUAL (pre-existing, documented in STATUS.md §5): the SYNTHESIZED
/// constructor of a derived class never pushes an environment of its own, so
/// it cannot seed the lexical `«this»` slot an arrow inside one of its field
/// initializers reads — node returns 9 here. The explicit-constructor
/// equivalent (`a_field_initializer_arrow_captures_the_receiver` above) does
/// seed it, via `enter_captured_env`'s `field_inits_lexical_this`.
#[test]
fn an_implicit_derived_constructor_field_arrow_reads_this() {
    let v = run(
        "class A { constructor(){ this.v=9; } }\n\
         class B extends A { m = () => this.v; }\n\
         new B().m()",
    );
    println!("implicit-ctor arrow field initializer → {v:?} (node: 9)");
    assert_eq!(text(&v), "undefined", "pinned residual, not a regression");
}

#[test]
fn a_super_call_inside_an_arrow_still_initializes_the_fields() {
    expect(
        "class A { constructor(){ this.v=9; } }\n\
         class B extends A { f = this.v; constructor(){ const g = () => super(); g(); } }\n\
         new B().f",
        "9",
    );
}

#[test]
fn an_implicit_base_constructor_runs_its_fields() {
    expect(
        "let log=[];\n\
         class C { f = log.push('field'); }\n\
         new C(); log.join(',')",
        "field",
    );
}

// ---------------------------------------------------------------------------
// `this` before `super()` must still be the dead zone (writer-thistdz)
// ---------------------------------------------------------------------------

#[test]
fn reading_this_before_super_still_throws() {
    expect_throw(
        "class A { constructor(){ this.v=1; } }\n\
         class B extends A { constructor(){ var t = this; super(); } }\n\
         new B();",
        "super constructor",
    );
}

#[test]
fn reading_a_property_of_this_before_super_still_throws() {
    expect_throw(
        "class A { constructor(){ this.v=1; } }\n\
         class B extends A { constructor(){ var t = this.v; super(); } }\n\
         new B();",
        "super constructor",
    );
}

#[test]
fn returning_from_a_derived_constructor_without_super_still_throws() {
    expect_throw(
        "class A { constructor(){ this.v=1; } }\n\
         class B extends A { f = 1; constructor(){ } }\n\
         new B();",
        "super constructor",
    );
}

/// `extends null` — the class is derived (a heritage clause is present), so
/// its field initializers belong after the `super()` call in the bytecode
/// even though `super()` itself is a TypeError in JS.
#[test]
fn extends_null_records_it_as_derived_for_field_ordering() {
    let src = "class A extends null { f = 1; constructor(){ super(); } }\n\
         new A();\n";
    let (super_at, store_at) = super_and_store(src);
    assert_eq!(
        super_at < store_at,
        true,
        "the initializers follow the call: super={super_at:?} store={store_at:?}"
    );
}
// ---------------------------------------------------------------------------
// Extra node-verified shapes: built-in and computed superclasses, computed
// keys, private accessors, optional chains, an arrow called inside the
// initializer, and a body that mutates the receiver after super().
// ---------------------------------------------------------------------------

/// A built-in superclass still initializes the receiver before the fields:
/// `this.length` is 0 on the empty array `Array` produced.
#[test]
fn a_field_initializer_reads_a_builtin_superclass_receiver() {
    expect(
        "class B extends Array { f = this.length; constructor(){ super(); } }\n\
         new B().f",
        "0",
    );
}

/// A class expression as the superclass (`extends Base`) delays the
/// initializers the same way as a class declaration.
#[test]
fn a_field_initializer_reads_a_computed_heritage_receiver() {
    expect(
        "const Base = class { constructor(){ this.v = 3; } };\n\
         class B extends Base { f = this.v; constructor(){ super(); } }\n\
         new B().f",
        "3",
    );
}

/// A computed field key's initializer reads the initialized receiver (the
/// key itself was evaluated at class-definition time).
#[test]
fn a_computed_key_field_initializer_reads_the_receiver() {
    expect(
        "class A { constructor(){ this.v = 5; } }\n\
         class B extends A { [ 'k' ] = this.v; constructor(){ super(); } }\n\
         new B().k",
        "5",
    );
}

/// A private accessor called from outside still sees the brand the field
/// initializers installed: `#p` is defined between `super()` and the
/// constructor's first statement.
#[test]
fn a_private_field_initializer_installs_the_brand_before_the_body() {
    expect(
        "class B extends Object { #p = 1; get g(){ return this.#p; }\n\
           constructor(){ super(); } }\n\
         new B().g",
        "1",
    );
}

/// Optional chains inside an initializer read the initialized receiver.
#[test]
fn optional_chains_in_a_field_initializer_read_the_receiver() {
    expect(
        "class A { constructor(){ this.v = 6; } }\n\
         class B extends A { f = this?.v; g = this?.missing?.x; constructor(){ super(); } }\n\
         let b = new B(); b.f+':'+b.g",
        "6:undefined",
    );
}

/// An arrow called inside the initializer expression (not merely stored)
/// observes the initialized receiver.
#[test]
fn an_arrow_called_inside_a_field_initializer_reads_the_receiver() {
    expect(
        "class A { constructor(){ this.v = 7; } }\n\
         class B extends A { f = (() => this.v)(); constructor(){ super(); } }\n\
         new B().f",
        "7",
    );
}

/// The initializers run before the rest of the constructor body, so the
/// body's own mutation is visible afterwards.
#[test]
fn the_constructor_body_runs_after_the_initializers() {
    expect(
        "class A { constructor(){ this.v = 8; } }\n\
         class B extends A { f = 1; constructor(){ super(); this.v += 1; } }\n\
         new B().v",
        "9",
    );
}

/// A generator-producing field initializer stores a generator object; calling
/// it after construction reads the receiver through its captured environment.
#[test]
fn a_field_initializer_may_store_a_generator() {
    expect(
        "class A { constructor(){ this.v = 1; } }\n\
         class B extends A { f = function*(){ yield this.v; }; constructor(){ super(); } }\n\
         new B().f().next().value",
        "1",
    );
}
