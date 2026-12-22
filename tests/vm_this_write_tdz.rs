//! `this` WRITES in a derived constructor before `super()` — the residual
//! `this`-TDZ hole.
//!
//! ES 8.1.1.3.4 `GetThisBinding`: a derived constructor's `this` binding is
//! uninitialised until `super()` completes, so every access — read OR write —
//! before the call is a ReferenceError. The plain read (`var t = this`), the
//! dot write (`this.x = 1`) and the computed write (`this[k()] = 1`) were
//! already covered. What slipped through was every write form that lowers
//! through `read_target`/`write_target` on a NON-computed key: the lowerer
//! materialises the receiver once (`GetThis r`) and then stores the new value
//! back through that same register (`SetProp { obj: r, .. }` / `DefineField`),
//! which is byte-for-byte the shape of an instance field initialiser's
//! receiver read — so a store-through scan could not tell a body
//! `this.x += 1` / `this.x++` / `this.x ||= 1` / `this.#p = 1` apart from the
//! initialiser the VM's prologue had to leave alone.
//!
//! The fix removes the store-through scan: `vm_get_this`
//! (`src/vm/ops_calls.rs`) now recognises the ONE receiver read its own
//! prologue performs — the lexical-`«this»` seeding read at function entry —
//! and throws on everything else, because the lowerer emits instance field
//! initialisers at the `super()` call site (ES 2022 InitializeInstanceElements),
//! so no legitimate field-initialiser read can ever run while
//! `super_initialized` is false.
//!
//! Every expected value below was taken from node v22.23.5 running the
//! identical source.

use jx_ir::vm::source::run_source;

/// node's exact wording for the constructor rule (ES 8.1.1.3.4 / 15.9.1).
const CTOR_TDZ: &str =
    "ReferenceError: Must call super constructor in derived class before accessing 'this' \
     or returning from derived constructor";

/// Run `src`, requiring the constructor-rule ReferenceError verbatim.
fn expect_ctor_tdz(src: &str, what: &str) {
    let err = run_source(src).expect_err(what);
    assert_eq!(err, CTOR_TDZ, "{what}: wrong error");
}

/// Run `src`, requiring the derived-constructor ReferenceError in either of its
/// two node wordings: an access before `super()`, or a return without one.
fn expect_ctor_rule(src: &str, what: &str) {
    let err = run_source(src).expect_err(what);
    assert!(
        err.starts_with(
            "ReferenceError: Must call super constructor in derived class before "
        ),
        "{what}: expected the constructor rule, got: {err}"
    );
}

/// Run `src`, requiring it to complete and return the expected value.
fn expect_value(src: &str, want: i64, what: &str) {
    let v = run_source(src).unwrap_or_else(|e| panic!("{what}: must run, got {e}"));
    assert!(
        matches!(v, jx_ir::reference::interpreter::Value::Int(n) if n as i64 == want),
        "{what}: expected {want}, got {v:?}"
    );
}

/// Run `src` and return the integer it evaluated to, requiring success.
fn int_of(src: &str, what: &str) -> i64 {
    let v = run_source(src).unwrap_or_else(|e| panic!("{what}: must run, got {e}"));
    match v {
        jx_ir::reference::interpreter::Value::Int(n) => n as i64,
        other => panic!("{what}: expected an int, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 1. The residual hole: every write form `read_target`/`write_target` lowers
//    through a retained receiver register — dot-key compound assignment,
//    update expressions, logical assignment and private-field writes.
// ---------------------------------------------------------------------------

#[test]
fn dot_compound_write_before_super_throws() {
    for op in ["+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "<<=", ">>=", ">>>="] {
        expect_ctor_tdz(
            &format!(
                "class A {{}}\nclass B extends A {{ constructor(){{ this.x {op} 1; super(); }} }}\nnew B();"
            ),
            &format!("this.x {op} 1 before super()"),
        );
    }
}

#[test]
fn dot_logical_compound_write_before_super_throws() {
    for op in ["||=", "&&=", "??="] {
        expect_ctor_tdz(
            &format!(
                "class A {{}}\nclass B extends A {{ constructor(){{ this.x {op} 1; super(); }} }}\nnew B();"
            ),
            &format!("this.x {op} 1 before super()"),
        );
    }
}

#[test]
fn dot_update_before_super_throws() {
    for (form, label) in [
        ("this.x++", "postfix ++"),
        ("this.x--", "postfix --"),
        ("++this.x", "prefix ++"),
        ("--this.x", "prefix --"),
    ] {
        expect_ctor_tdz(
            &format!(
                "class A {{}}\nclass B extends A {{ constructor(){{ {form}; super(); }} }}\nnew B();"
            ),
            label,
        );
    }
}

#[test]
fn private_write_before_super_throws_ctor_rule_not_type_error() {
    // The brand check used to fire first (a TypeError, because the receiver is
    // the pre-allocated instance). node reports the ReferenceError: the
    // receiver access itself is what is illegal.
    expect_ctor_tdz(
        "class A {}\nclass B extends A { #p = 1; constructor(){ this.#p = 2; super(); } }\nnew B();",
        "this.#p = 2 before super()",
    );
    expect_ctor_tdz(
        "class A {}\nclass B extends A { #p = 1; constructor(){ this.#p += 2; super(); } }\nnew B();",
        "this.#p += 2 before super()",
    );
}

// The forms that already threw must keep throwing (regression pins).
#[test]
fn other_write_forms_before_super_still_throw() {
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ this.x = 1; super(); } }\nnew B();",
        "dot write before super()",
    );
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ this[k()] = 1; super(); } }\n\
         function k(){ return 'x'; }\nnew B();",
        "computed write before super()",
    );
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ this[k()] += 1; super(); } }\n\
         function k(){ return 'x'; }\nnew B();",
        "computed compound write before super()",
    );
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ this[k()]++; super(); } }\n\
         function k(){ return 'x'; }\nnew B();",
        "computed update before super()",
    );
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ this.x = this.x + 1; super(); } }\nnew B();",
        "explicit read-modify-write before super()",
    );
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ super.x = 1; super(); } }\nnew B();",
        "super dot write before super()",
    );
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ super.x += 1; super(); } }\nnew B();",
        "super compound write before super()",
    );
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ delete this[k()]; super(); } }\n\
         function k(){ return 'x'; }\nnew B();",
        "computed delete before super()",
    );
}

#[test]
fn compound_write_before_super_in_control_flow_throws() {
    // In a block, in a loop head, in a branch, and with no `super()` at all.
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ if (true) { this.x += 1; } super(); } }\nnew B();",
        "compound write inside if before super()",
    );
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ for (var i = 0; i < 1; i++) { this.x++; } super(); } }\nnew B();",
        "update inside loop before super()",
    );
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ this.x += 1; } }\nnew B();",
        "compound write with no super() at all",
    );
    // A getter/setter firing is impossible — the receiver access throws first,
    // and a guest `catch` that swallows it lets the later `super()` run (node
    // too), so the constructor completes with no field ever written.
    let v = run_source(
        "class A {}\nclass B extends A { constructor(){ try { this.x += 1; } catch (e) {} super(); } }\n\
         return typeof new B();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::String(s)) => assert_eq!(s, "object"),
        other => panic!("expected 'object', got {other:?}"),
    }
}

#[test]
fn compound_write_before_super_inside_caught_try_reports_reference_error() {
    let v = run_source(
        "class A {}\n\
         class B extends A { constructor(){ var seen = ''; try { this.x += 1; } catch (e) { seen = e.name; } \
          super(); this.reported = seen; } m(){ return this.reported; } }\n\
         return new B().m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::String(s)) => {
            assert_eq!(s, "ReferenceError", "the swallowed write is a ReferenceError")
        }
        other => panic!("expected 'ReferenceError', got {other:?}"),
    }
}

#[test]
fn compound_write_before_super_is_a_ctor_rule_not_a_type_error() {
    // The write used to reach a receiver the superclass never produced (the
    // pre-allocated instance) and either silently succeed or report a
    // TypeError. The receiver ACCESS is the illegal step.
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ var k = 'x'; this[k] = 1; super(); } }\nnew B();",
        "var-key write before super()",
    );
}

// ---------------------------------------------------------------------------
// 2. AFTER super(): every one of those write forms must work.
// ---------------------------------------------------------------------------

#[test]
fn every_write_form_after_super_works() {
    expect_value(
        "class A { constructor(){ this.n = 1; } }\n\
         class B extends A { constructor(){ super(); this.n += 10; } m(){ return this.n; } }\n\
         return new B().m();",
        11,
        "this.n += 10 after super()",
    );
    expect_value(
        "class A { constructor(){ this.n = 1; } }\n\
         class B extends A { constructor(){ super(); this.n++; } m(){ return this.n; } }\n\
         return new B().m();",
        2,
        "this.n++ after super()",
    );
    expect_value(
        "class A { constructor(){ this.n = 5; } }\n\
         class B extends A { constructor(){ super(); --this.n; } m(){ return this.n; } }\n\
         return new B().m();",
        4,
        "--this.n after super()",
    );
    expect_value(
        "class A { constructor(){ this.n = 0; } }\n\
         class B extends A { constructor(){ super(); this.n ||= 7; } m(){ return this.n; } }\n\
         return new B().m();",
        7,
        "this.n ||= 7 after super()",
    );
    expect_value(
        "class A { constructor(){ this.n = 3; } }\n\
         class B extends A { constructor(){ super(); var k = 'n'; this[k] += 4; } m(){ return this.n; } }\n\
         return new B().m();",
        7,
        "computed this[k] += 4 after super()",
    );
    expect_value(
        "class A {}\nclass B extends A { #p = 1; constructor(){ super(); this.#p = 42; } get p(){ return this.#p; } }\n\
         return new B().p;",
        42,
        "private write after super()",
    );
    expect_value(
        "class A { constructor(){ this.a = 1; } }\n\
         class B extends A { constructor(){ super(); var k = 'k'; this[k] = 9; } m(){ return this.k; } }\n\
         return new B().m();",
        9,
        "var-key write after super()",
    );
    expect_value(
        "class A extends Array { constructor(){ super(1); this[0] = 9; } }\n\
         return new A()[0];",
        9,
        "array element write after super()",
    );
}

#[test]
fn private_write_after_super_round_trips() {
    // Read the private field back through a method so the value is observable.
    let v = run_source(
        "class A {}\n\
         class B extends A { #p = 1; constructor(){ super(); this.#p = 42; } get p(){ return this.#p; } }\n\
         return new B().p;",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 42),
        other => panic!("expected 42, got {other:?}"),
    }
}

#[test]
fn compound_write_after_super_reads_the_written_value() {
    expect_value(
        "class A { constructor(){ this.n = 1; } }\n\
         class B extends A { constructor(){ super(); this.n *= 3; this.n -= 2; } m(){ return this.n; } }\n\
         return new B().m();",
        1,
        "chained compound writes after super()",
    );
}

// ---------------------------------------------------------------------------
// 3. Instance field initialisers: they run AFTER super() and legitimately
//    touch the receiver — no false throw, node's values.
// ---------------------------------------------------------------------------

#[test]
fn field_initializers_after_super_are_not_false_throws() {
    // f = 2 (plain initialiser), g = this.a + 1 = 2 (receiver read inside the
    // initialiser expression): both run after `super()`.
    let v = run_source(
        "class A { constructor(){ this.a = 1; } }\n\
         class B extends A { f = 2; g = this.a + 1; constructor(){ super(); } m(){ return this.f * 10 + this.g; } }\n\
         return new B().m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 22, "f=2, g=2"),
        other => panic!("expected 22, got {other:?}"),
    }
}

#[test]
fn field_initializer_expression_may_write_to_this() {
    // `f = (this.a = 7)` inside an initializer: a write through the receiver
    // AFTER super() is ordinary code.
    let v = run_source(
        "class A { constructor(){ this.a = 1; } }\n\
         class B extends A { f = (this['a'] = 7); constructor(){ super(); } \
          m(){ return this.f * 10 + this.a; } }\n\
         return new B().m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 77, "f=7, a=7"),
        other => panic!("expected 77, got {other:?}"),
    }
}

#[test]
fn implicit_derived_ctor_field_initializers_work() {
    let v = run_source(
        "class A { constructor(){ this.a = 1; } }\n\
         class B extends A { f = this.a + 5; }\n\
         return new B().f;",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 6),
        other => panic!("expected 6, got {other:?}"),
    }
}

#[test]
fn derived_ctor_without_super_still_throws_the_ctor_rule() {
    // Field initialisers are parked until `super()`; a constructor that never
    // calls it throws the constructor rule (node: same message).
    expect_ctor_tdz(
        "class A {}\nclass B extends A { f = 1; constructor(){ } }\nnew B();",
        "fields + no super()",
    );
    expect_ctor_rule(
        "class A {}\nclass B extends A { f = 1; constructor(){ if (false) super(); } }\nnew B();",
        "fields + unreachable super()",
    );
}

#[test]
fn field_inits_in_both_super_branches() {
    let v = run_source(
        "class A { constructor(){ this.a = 1; } }\n\
         class B extends A { f = this.a; constructor(c){ if (c) super(1); else super(2); } m(){ return this.f; } }\n\
         return new B(true).m() * 10 + new B(false).m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 11, "1 and 1"),
        other => panic!("expected 11, got {other:?}"),
    }
}

#[test]
fn base_class_field_initializers_at_entry_still_work() {
    let v = run_source("class A { f = this.constructor.name.length; }\nreturn new A().f;");
    match v {
        // node: "A".length === 1
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 1),
        other => panic!("expected 1, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 4. Ordinary classes, static initialisers, methods: no TDZ anywhere.
// ---------------------------------------------------------------------------

#[test]
fn base_class_writes_are_unaffected() {
    let v = run_source(
        "class A { constructor(){ var k = 'v'; this[k] = 1; this.w = 2; } \
         m(){ return this.v * 10 + this.w; } }\n\
         return new A().m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 12),
        other => panic!("expected 12, got {other:?}"),
    }
}

#[test]
fn base_class_compound_and_update_writes_work() {
    let v = run_source(
        "class A { constructor(){ this.n = 1; this.n += 4; this.n++; } \
         m(){ return this.n; } }\n\
         return new A().m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 6),
        other => panic!("expected 6, got {other:?}"),
    }
}

#[test]
fn static_block_and_static_field_writes_work() {
    // `this` in a static initialiser is the class object — never a TDZ.
    let v = run_source(
        "class A { static { this.tagged = 1; } static f = this.name.length; static m(){ return this.tagged; } }\n\
         return A.tagged * 10 + A.f + A.m();",
    );
    match v {
        // tagged=1, f=1 ("A".length), m()=1
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 12),
        other => panic!("expected 12, got {other:?}"),
    }
}

#[test]
fn methods_and_getters_are_not_in_the_dead_zone() {
    let v = run_source(
        "class A { get g(){ return 11; } m(){ return this.g + 1; } }\n\
         class B extends A { constructor(){ super(); } }\n\
         return new B().m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 12),
        other => panic!("expected 12, got {other:?}"),
    }
}

#[test]
fn nested_plain_function_write_is_a_plain_type_error_not_tdz() {
    // A plain function inside the constructor body has its own `this`
    // (undefined, strict): the write is a TypeError, never the ctor rule —
    // the nested frame carries no class link.
    let err = run_source(
        "class A {}\n\
         class B extends A { constructor(){ function g(){ this[k()] = 1; } g(); super(); } }\n\
         function k(){ return 'x'; }\nnew B();",
    )
    .expect_err("plain-function write to undefined this");
    assert!(
        err.starts_with("TypeError"),
        "expected TypeError, got: {err}"
    );
}

// ---------------------------------------------------------------------------
// 5. Arrows inherit the dead zone; the seeding read keeps them working after
//    super() (the prologue read the rule must NOT break).
// ---------------------------------------------------------------------------

#[test]
fn arrow_before_super_inherits_the_dead_zone() {
    expect_ctor_tdz(
        "class A {}\n\
         class B extends A { constructor(){ var f = () => { this[k()] = 1; }; f(); super(); } }\n\
         function k(){ return 'x'; }\nnew B();",
        "arrow write before super()",
    );
    expect_ctor_tdz(
        "class A {}\n\
         class B extends A { constructor(){ var f = () => { this.x += 1; }; f(); super(); } }\nnew B();",
        "arrow compound write before super()",
    );
    expect_ctor_tdz(
        "class A {}\n\
         class B extends A { constructor(){ var f = () => this.x; f(); super(); } }\nnew B();",
        "arrow read before super()",
    );
}

#[test]
fn arrow_after_super_reads_and_writes_the_receiver() {
    let v = run_source(
        "class A { constructor(){ this.a = 4; } }\n\
         class B extends A { constructor(){ super(); var f = () => { this.b = 8; }; f(); } \
          m(){ return this.a * 10 + this.b; } }\n\
         return new B().m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 48),
        other => panic!("expected 48, got {other:?}"),
    }
}

#[test]
fn arrow_created_before_super_called_after_super_sees_the_receiver() {
    // The lexical-`«this»` seeding read is the prologue read the rule leaves
    // alone: the slot holds the TDZ sentinel until `super()` completes and the
    // bound receiver afterwards.
    let v = run_source(
        "class A { constructor(){ this.a = 6; } }\n\
         class B extends A { constructor(){ var f = () => this.a; super(); } \
          m(){ return this.seen; } }\n\
         return new B().m();",
    );
    match v {
        // `this.seen` is undefined (Int path not taken); pinned below instead.
        Ok(jx_ir::reference::interpreter::Value::Undefined) => {}
        other => panic!("expected undefined, got {other:?}"),
    }
    // The real assertion: the arrow created BEFORE super() writes through the
    // receiver once super() has completed.
    let v = run_source(
        "class A { constructor(){ this.a = 6; } }\n\
         class B extends A { constructor(){ var f = () => { this.taken = this.a; }; super(); f(); } \
          m(){ return this.taken; } }\n\
         return new B().m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 6),
        other => panic!("expected 6, got {other:?}"),
    }
}

#[test]
fn eval_before_super_throws_and_after_super_works() {
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(){ eval('this.x = 1'); super(); } }\nnew B();",
        "direct eval write before super()",
    );
    let v = run_source(
        "class A { constructor(){ this.a = 1; } }\n\
         class B extends A { constructor(){ super(); eval('this.b = 2'); } \
          m(){ return this.a * 10 + this.b; } }\n\
         return new B().m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 12),
        other => panic!("expected 12, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 6. Parameter defaults and computed class keys run before super(): they are
//    guest receiver accesses and throw.
// ---------------------------------------------------------------------------

#[test]
fn computed_class_key_reading_this_before_super_throws() {
    expect_ctor_tdz(
        "class A {}\n\
         class B extends A { constructor(){ var C = class extends A { [this.k](){} }; super(); } }\nnew B();",
        "computed class key before super()",
    );
}

#[test]
fn parameter_default_reading_this_before_super_throws() {
    expect_ctor_tdz(
        "class A {}\nclass B extends A { constructor(a = this[k()]){ super(); } }\n\
         function k(){ return 'x'; }\nnew B();",
        "parameter default before super()",
    );
}

// ---------------------------------------------------------------------------
// 7. Ordinary inheritance and chains keep working end to end.
// ---------------------------------------------------------------------------

#[test]
fn deep_chain_with_writes_still_works() {
    // a=1, b=2 (a computed-key write after super()), c=3.
    let v = run_source(
        "class A { constructor(){ this.a = 1; } }\n\
         class B extends A { constructor(){ super(); this[k()] = 2; } m(){ return this.a * 100 + this.b; } }\n\
         function k(){ return 'b'; }\n\
         class C extends B { constructor(){ super(); this.c = 3; } m(){ return super.m() * 10 + this.c; } }\n\
         return new C().m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 1023, "a=1,b=2,c=3"),
        other => panic!("expected 1023, got {other:?}"),
    }
}

#[test]
fn normal_derived_usage_with_new_target_and_super_args() {
    // v = 3+1 = 4, extra = 3.
    let v = run_source(
        "class A { constructor(v){ this.v = v; } }\n\
         class B extends A { constructor(v){ super(v + 1); this[k()] = v; } \
          m(){ return this.v * 100 + this.extra; } }\n\
         function k(){ return 'extra'; }\n\
         return new B(3).m();",
    );
    match v {
        Ok(jx_ir::reference::interpreter::Value::Int(n)) => assert_eq!(n, 403, "v=4, extra=3"),
        other => panic!("expected 403, got {other:?}"),
    }
}

#[test]
fn int_of_is_exercised_by_the_readback_helpers() {
    // `int_of` exists for callers that only need the number; keep it honest.
    let n = int_of("return 7 * 6;", "plain arithmetic");
    assert_eq!(n, 42);
}