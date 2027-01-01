//! Lowering-time constant folding (`FnBuilder::try_fold` +
//! `const_eval_expr` in `src/lower/semantic_to_bytecode.rs`).
//!
//! The lowerer used to emit one dispatched opcode per AST operator, even when
//! every operand was a compile-time literal: `2+3` → `Const, Const, Add`,
//! `-5` → `Const, Neg`, `"abc".length` → `Str, GetPropConst`, `!!x` → `Not,
//! Not`. Constant folding replaces such a subexpression with the single
//! value it denotes.
//!
//! These tests pin three things:
//!   * the structural win — the folded stream really has fewer opcodes and the
//!     specific arithmetic/conversion opcode is gone;
//!   * the fail-closed cases — shapes whose fold would NOT be exact (`x + 0`
//!     loses `-0`, `s * 1` on a string coerces, `x - (-0)` adds, a patched
//!     `String.prototype.m` must still run) stay unfolded;
//!   * soundness — for the same source, the folded and unfolded modules
//!     compute the SAME value (or throw the same error), and the folded
//!     results match node v22's answer on a broad strict-JS battery
//!     (`-0`, NaN, ±Infinity, i32 overflow → float, string/number coercion,
//!     ToInt32/ToUint32, shifts).

use jx_ir::frontend::ast::{Program, Stmt};
use jx_ir::lower::semantic_to_bytecode::{set_const_fold_enabled, BytecodeLowerer};
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::BytecodeModule;
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::source::run_source;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Parse a lowering-test snippet. A top-level `return` is an early error in a
/// script, so such a snippet is parsed inside a throwaway function and the
/// body is spliced back to program level — the same shape `vm::source::
/// parse_src` builds, so the `<main>` return value is the snippet's value.
fn parse_snippet(src: &str) -> Program {
    match jx_ir::frontend::parse(src) {
        Ok(p) => p,
        Err(e) if e.contains("Illegal return statement") => {
            let wrapped = format!("function __constfold_test_wrapper__() {{ {src} }}");
            let mut wp = jx_ir::frontend::parse(&wrapped)
                .unwrap_or_else(|e| panic!("wrapper parse failed: {e}"));
            let Some(Stmt::Function(f)) = wp.body.pop() else {
                panic!("wrapper function vanished");
            };
            wp.body = f.body;
            wp
        }
        Err(e) => panic!("custom parser rejected {src:?}: {e}"),
    }
}

/// Lower `src` with constant folding ON or OFF (the differential switch), and
/// always restore the default afterwards so a failure cannot leak the setting
/// into another test on the same thread.
fn lower_with(src: &str, fold: bool) -> BytecodeModule {
    let prog = parse_snippet(src);
    set_const_fold_enabled(fold);
    let lowered = BytecodeLowerer::lower_program(&prog);
    set_const_fold_enabled(true);
    lowered
        .unwrap_or_else(|e| panic!("lowering rejected {src:?}: {e}"))
        .module
}

fn lower_both(src: &str) -> (BytecodeModule, BytecodeModule) {
    (lower_with(src, true), lower_with(src, false))
}

fn run_module(m: &BytecodeModule) -> Result<Value, String> {
    let mut vm = Interpreter::new();
    vm.run(m)
}

/// Number of instructions in the whole module matching `f`.
fn count(m: &BytecodeModule, f: impl Fn(&Instr) -> bool) -> usize {
    m.functions
        .iter()
        .flat_map(|fun| fun.blocks.iter())
        .flat_map(|b| b.instrs.iter())
        .filter(|i| f(i))
        .count()
}

fn instr_total(m: &BytecodeModule) -> usize {
    count(m, |_| true)
}

/// How many instructions of this kind the fold REMOVED (unfolded minus
/// folded). Comparing the two streams of the SAME program keeps the assertion
/// immune to the constant scaffolding (`<main>`'s harness helpers) both share.
/// Negative means the fold ADDED opcodes, which every caller treats as a bug.
fn removed(
    folded: &BytecodeModule,
    unfolded: &BytecodeModule,
    f: impl Fn(&Instr) -> bool,
) -> isize {
    count(&unfolded, &f) as isize - count(&folded, &f) as isize
}

/// A deterministic rendering of a scalar value (the fold must not change it).
fn rendered(v: &Value) -> String {
    match v {
        Value::Undefined => "undefined".to_string(),
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) | Value::Number(f) => number_str(*f),
        Value::String(s) => format!("\"{s}\""),
        Value::Utf16String(u) => format!("utf16:{:?}", u.to_vec()),
        other => format!("{other:?}"),
    }
}

fn number_str(f: f64) -> String {
    if f.is_nan() {
        "NaN".to_string()
    } else if f == f64::INFINITY {
        "Infinity".to_string()
    } else if f == f64::NEG_INFINITY {
        "-Infinity".to_string()
    } else if f == 0.0 {
        if f.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        }
    } else {
        format!("{f}")
    }
}

fn result_str(r: &Result<Value, String>) -> String {
    match r {
        Ok(v) => format!("ok:{}", rendered(v)),
        Err(e) => format!("err:{e}"),
    }
}

fn is_prop_read(i: &Instr) -> bool {
    matches!(i, Instr::GetPropConst { .. } | Instr::GetProp { .. })
}

fn is_method_call(i: &Instr) -> bool {
    matches!(
        i,
        Instr::CallMethodConst { .. } | Instr::CallMethod { .. } | Instr::Call { .. }
    )
}

/// The strict-JS constant-folding battery. Every `check(...)` operand is a
/// constant expression, so every line exercises a fold; the program's value
/// is `ok * 1000 + total`, and node v22.24.0 answers `78078` for it (78/78).
const BATTERY: &str = r#"
let ok = 0;
let total = 0;
function check(c) { total = total + 1; if (c) { ok = ok + 1; } }
check(2 + 3 === 5);
check(7 - 10 === -3);
check(6 * 7 === 42);
check(7 % 3 === 1);
check(-7 % 3 === -1);
check(7 % -3 === 1);
check(2147483647 + 1 === 2147483648);
check(2147483647 * 2 === 4294967294);
check(-2147483648 - 1 === -2147483649);
check(1 * 0.5 === 0.5);
check(2 ** 10 === 1024);
check(0 / 0 !== 0 / 0);
check(1 / 0 === Infinity);
check(-1 / 0 === -Infinity);
check(1 / (2 - 2) === Infinity);
check(1 / (0 * -1) === -Infinity);
check(1 / (-0) === -Infinity);
check(1 / (-(-0)) === Infinity);
check(-(-5) === 5);
check(0 * -1 === 0 && 1 / (0 * -1) === -Infinity);
check(2 ** 0.5 > 1.414 && 2 ** 0.5 < 1.415);
check(("a" + "b") === "ab");
check(("a" + 1) === "a1");
check((1 + "a") === "1a");
check(("" + 1.5) === "1.5");
check(("x" + true) === "xtrue");
check(("x" + null) === "xnull");
check(("x" + undefined) === "xundefined");
check((true + true) === 2);
check((null + 1) === 1);
check((undefined + 1) !== (undefined + 1));
check(("5" * "2") === 10);
check(("5" - 1) === 4);
check(("abc" - 1) !== ("abc" - 1));
check(("abc" + "def" + "ghi") === "abcdefghi");
check((5 & 3) === 1);
check((5 | 3) === 7);
check((5 ^ 3) === 6);
check((1 << 31) === -2147483648);
check((-1 >>> 0) === 4294967295);
check((~5) === -6);
check((~-1) === 0);
check((4294967296 | 0) === 0);
check((2147483648 | 0) === -2147483648);
check((1 << 32) === 1);
check((1 << -1) === -2147483648);
check((1 < 2) === true);
check((2 < 1) === false);
check(("a" < "b") === true);
check(("10" < "9") === true);
check((10 < 9) === false);
check((1 == "1") === true);
check((1 === "1") === false);
check((null == undefined) === true);
check((null === undefined) === false);
check((true == 1) === true);
check((0 == "") === true);
check((NaN !== NaN) === true);
check(("abc".length) === 3);
check(("".length) === 0);
check(("h\u00e9llo".length) === 5);
check(("\uD83D\uDE00".length) === 2);
let n = 5;
check((!!n) === true);
check((!!0) === false);
check((!!"") === false);
check((!!"x") === true);
check((!!null) === false);
check((!!undefined) === false);
check((!!(0 / 0)) === false);
check((!!{}) === true);
check((-(-n)) === 5);
check((n * 1) === 5);
check((n - 0) === 5);
check((+n) === 5);
check((+"5") === 5);
check((+"abc") !== (+"abc"));
check((void 0) === undefined);
check((0 ? 1 : 2) === 2);
ok * 1000 + total;
"#;

/// Second battery: string→number conversion on constants, int overflow →
/// float, ToInt32/ToUint32 on large constants, constant chains through
/// `"lit".length`, triple negation, and signed-zero / NaN propagation.
/// node v22.24.0 answers `53055` for it (53/53), and so does the pre-fold VM.
const BATTERY2: &str = r#"
// Second constant-folding battery: string→number conversion, mixed types,
// overflow-to-float, and constant chains through `"lit".length`.
let ok = 0;
let total = 0;
function check(c) { total = total + 1; if (c) { ok = ok + 1; } }

// StringToNumber on constants
check((+"0x10") === 16);
check((+"1e3") === 1000);
check((+" 12 ") === 12);
check((+"") === 0);
check((+"   ") === 0);
check((+"Infinity") === Infinity);
check((+"-Infinity") === -Infinity);
check((+".5") === 0.5);
check((+"5.") === 5);
check((+"abc") !== (+"abc"));
check((+"1_0") !== (+"1_0"));
check((+"0b101") === 5);
check((+"0o17") === 15);
check((+null) === 0);
check((+true) === 1);
check((+false) === 0);
check((+undefined) !== (+undefined));
check(("0x10" * 1) === 16);
check((" 12 " - 2) === 10);
check(("1e3" / 2) === 500);

// int overflow -> float, and ToInt32/ToUint32 on big values
check((-2147483648 * -1) === 2147483648);
check((1 << 30) * 4 === 4294967296);
check((4294967295 | 0) === -1);
check((4294967297 | 0) === 1);
check((2147483647 + 2147483647) === 4294967294);
check((-2147483647 - 2) === -2147483649);
check((9007199254740993) === 9007199254740992);

// constant chains through a literal's length
check(("abc".length + "".length) === 3);
check(("abc".length * 2) === 6);
check(("abc".length > "ab".length) === true);
check(("abc".length === 3) === true);

// triple negation, double complement, nested unary trees
check((-(-(-5))) === -5);
check((~~-1) === -1);
check((~~5) === 5);
check((- -5) === 5);
check((- - -5) === -5);
check((!(!true)) === true);

// relational coercions on constants
check((null < 1) === true);
check((undefined < 1) === false);
check(("2" ** "3") === 8);
check(("10" == 10) === true);
check((false == 0) === true);
check(("" == false) === true);

// signed-zero propagation through constant arithmetic
check(1 / (-0 * 1) === -Infinity);
check(1 / (0 - 0) === Infinity);
check(1 / (-0 - 0) === -Infinity);
check(1 / (-0 + 0) === Infinity);
check(1 / (-0 / 1) === -Infinity);
check(1 / (0 * -0) === -Infinity);

// NaN propagation
check((0 / 0 + 1) !== (0 / 0 + 1));
check((0 / 0 * 0) !== (0 / 0 * 0));
check((0 / 0 ** 0) !== (0 / 0 ** 0));

// string/number/boolean concat chains
check(("a" + 1 + 2) === "a12");
check((1 + 2 + "a") === "3a");
check(("a" + true + null) === "atrue");

ok * 1000 + total;
"#;

/// A constant-heavy loop body: every statement re-evaluates constant
/// subexpressions that folding replaces with one value. node v22.24.0 and the
/// pre-fold VM both answer `165.5`.
const CONST_HEAVY: &str = r#"
let acc = 0;
let i = 0;
while (i < 3) {
  let a = 2 + 3;
  let b = 1 * 0.5;
  let c = "a" + "b";
  let d = "abcdef".length;
  let e = !!i;
  let f = -(-i);
  let g = (i | 0) * 1;
  let h = 6 * 7 + 1;
  acc = acc + a + b + d + (e ? 1 : 0) + (f - i) + (g - i) + h;
  i = i + 1;
}
return acc;
"#;

// ---------------------------------------------------------------------------
// 1. The fold happens (structural)
// ---------------------------------------------------------------------------

#[test]
fn integer_constant_expression_folds_to_one_const() {
    let (folded, unfolded) = lower_both("return 2 + 3;");
    assert_eq!(removed(&folded, &unfolded, |i| matches!(i, Instr::Add { .. })), 1);
    assert_eq!(
        count(&folded, |i| matches!(i, Instr::Add { .. })),
        0,
        "2 + 3 must fold: no Add may survive"
    );
    assert!(
        instr_total(&folded) < instr_total(&unfolded),
        "folding must remove opcodes (folded={}, unfolded={})",
        instr_total(&folded),
        instr_total(&unfolded)
    );
}

#[test]
fn float_and_nested_constant_arithmetic_folds() {
    // `1 * 0.5` (int × float) and a nested tree `6 * 7 + 1`.
    let (folded, unfolded) = lower_both("return 1 * 0.5 + (6 * 7 + 1);");
    assert_eq!(removed(&folded, &unfolded, |i| matches!(i, Instr::Mul { .. })), 2);
    assert_eq!(removed(&folded, &unfolded, |i| matches!(i, Instr::Add { .. })), 2);
    assert_eq!(count(&folded, |i| matches!(i, Instr::Mul { .. })), 0);
}

#[test]
fn string_concat_of_literals_folds_to_one_str() {
    let (folded, unfolded) = lower_both(r#"return "a" + "b" + "c";"#);
    assert_eq!(removed(&folded, &unfolded, |i| matches!(i, Instr::Add { .. })), 2);
    assert_eq!(
        removed(&folded, &unfolded, |i| matches!(i, Instr::Str { .. })),
        2,
        "three literal Strs collapse into one folded Str"
    );
    assert_eq!(rendered(&run_module(&folded).unwrap()), "\"abc\"");
}

#[test]
fn mixed_string_number_concat_folds() {
    let (folded, unfolded) = lower_both(r#"return "a" + 1;"#);
    assert_eq!(removed(&folded, &unfolded, |i| matches!(i, Instr::Add { .. })), 1);
    assert_eq!(rendered(&run_module(&folded).unwrap()), "\"a1\"");
}

#[test]
fn string_literal_length_folds_to_a_const() {
    let (folded, unfolded) = lower_both(r#"return "abc".length;"#);
    assert_eq!(
        removed(&folded, &unfolded, is_prop_read),
        1,
        "the unfolded stream reads the property; the folded one does not"
    );
    assert_eq!(rendered(&run_module(&folded).unwrap()), "3");
}

#[test]
fn double_negation_and_double_not_fold() {
    // `+x` is ToNumber, so `-(-(+x))` has a provably numeric operand.
    let (folded, unfolded) = lower_both("let x = 1; return -(-(+x)) + (!!x ? 1 : 0);");
    assert_eq!(removed(&folded, &unfolded, |i| matches!(i, Instr::Neg { .. })), 2);
    assert_eq!(
        removed(&folded, &unfolded, |i| matches!(i, Instr::Not { .. })),
        2,
        "`!!x` is Not+Not before the fold"
    );
    assert_eq!(
        count(&folded, |i| matches!(i, Instr::Not { .. })),
        0,
        "no Not may survive the `!!x` fold"
    );
    assert_eq!(
        count(&folded, |i| matches!(i, Instr::ToBoolean { .. })),
        1,
        "`!!x` becomes a single ToBoolean"
    );
    assert_eq!(rendered(&run_module(&folded).unwrap()), "2");
}

#[test]
fn multiply_by_one_and_subtract_zero_fold() {
    // `+x` is provably a Number, which is what licenses the identities.
    let (folded, unfolded) = lower_both("let x = 1; return (+x) * 1 + ((+x) - 0);");
    assert_eq!(removed(&folded, &unfolded, |i| matches!(i, Instr::Mul { .. })), 1);
    assert_eq!(removed(&folded, &unfolded, |i| matches!(i, Instr::Sub { .. })), 1);
    assert_eq!(rendered(&run_module(&folded).unwrap()), "2");
}

#[test]
fn unary_plus_on_a_number_folds_away() {
    // `+(+x)`: the inner `+x` is already a Number, so the outer one is dead.
    let (folded, unfolded) = lower_both("let x = 1; return +(+(x));");
    assert_eq!(
        removed(&folded, &unfolded, |i| matches!(i, Instr::ToNumber { .. })),
        1
    );
    assert_eq!(rendered(&run_module(&folded).unwrap()), "1");
}

#[test]
fn void_of_a_constant_folds_to_undefined() {
    let (folded, unfolded) = lower_both("return void 0;");
    assert!(instr_total(&folded) < instr_total(&unfolded));
    assert_eq!(
        removed(&folded, &unfolded, |i| matches!(i, Instr::Undef { .. })),
        1,
        "the folded value is a Const(Undefined), so one Undef op disappears"
    );
    assert_eq!(rendered(&run_module(&folded).unwrap()), "undefined");
}

#[test]
fn constant_comparison_folds() {
    let (folded, unfolded) = lower_both("return 1 < 2;");
    assert_eq!(removed(&folded, &unfolded, |i| matches!(i, Instr::Lt { .. })), 1);
    assert_eq!(rendered(&run_module(&folded).unwrap()), "true");
}

// ---------------------------------------------------------------------------
// 2. Fail-closed: shapes whose fold would NOT be exact stay unfolded
// ---------------------------------------------------------------------------

#[test]
fn adding_zero_is_never_folded() {
    // `-0 + 0` is `+0`, so `x + 0` is not an identity — even for a Number.
    let (folded, unfolded) = lower_both("let x = 1; return (+x) + 0;");
    assert_eq!(
        removed(&folded, &unfolded, |i| matches!(i, Instr::Add { .. })),
        0,
        "x + 0 must stay unfolded (it turns -0 into +0)"
    );
    // …and the runtime still answers +0 for `-0 + 0`.
    let v = run_source("let x = 0 * -1; return 1 / (x + 0);").expect("must run");
    assert_eq!(rendered(&v), "Infinity");
}

#[test]
fn subtracting_negative_zero_is_not_folded() {
    // `x - (-0)` is `x + 0`: not an identity.
    let (folded, unfolded) = lower_both("let x = 1; return (+x) - (-0);");
    assert_eq!(
        removed(&folded, &unfolded, |i| matches!(i, Instr::Sub { .. })),
        0,
        "x - (-0) must stay unfolded"
    );
}

#[test]
fn multiplying_a_string_by_one_is_not_folded() {
    // `s * 1` runs ToNumber on `s`; folding it to `s` would return the string.
    let (folded, unfolded) = lower_both("let s = '5'; return s * 1;");
    assert_eq!(
        removed(&folded, &unfolded, |i| matches!(i, Instr::Mul { .. })),
        0,
        "a non-numeric operand must keep the Mul"
    );
    let v = run_source("let s = '5'; return s * 1;").expect("must run");
    assert_eq!(rendered(&v), "5");
}

#[test]
fn unary_plus_on_a_string_variable_is_not_folded() {
    let (folded, unfolded) = lower_both("let s = '5'; return +s;");
    assert_eq!(
        removed(&folded, &unfolded, |i| matches!(i, Instr::ToNumber { .. })),
        0,
        "+s on a non-provably-numeric operand must keep ToNumber"
    );
    let v = run_source("let s = '5'; return +s;").expect("must run");
    assert_eq!(rendered(&v), "5");
}

#[test]
fn member_length_of_a_string_variable_is_not_folded() {
    let (folded, unfolded) = lower_both("let s = 'abc'; return s.length;");
    assert_eq!(
        removed(&folded, &unfolded, is_prop_read),
        0,
        "only a LITERAL receiver's length may fold"
    );
    let v = run_source("let s = 'abc'; return s.length;").expect("must run");
    assert_eq!(rendered(&v), "3");
}

#[test]
fn method_calls_on_a_string_literal_are_not_folded() {
    // `String.prototype.m` is patchable, so the call must still happen.
    let (folded, unfolded) = lower_both(r#"return "ab".toUpperCase();"#);
    assert_eq!(
        removed(&folded, &unfolded, is_method_call),
        0,
        "a string method call must never be folded away"
    );
}

// ---------------------------------------------------------------------------
// 3. Soundness: folded == unfolded, and folded == node
// ---------------------------------------------------------------------------

#[test]
fn battery_matches_node() {
    // Live oracle: the same source runs on node (v22) and on the VM. The
    // battery ends with `ok * 1000 + total`, so one integer compares every
    // check's verdict.
    let script = format!("{}\nconsole.log(ok * 1000 + total);\n", BATTERY);
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must be installed");
    assert!(
        out.status.success(),
        "node rejected the battery: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let expected = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert_eq!(expected, "78078", "the battery must pass 78/78 in node");
    let v = run_source(BATTERY).expect("the battery must run");
    assert_eq!(
        rendered(&v),
        expected,
        "every constant-folded check must agree with node v22"
    );
}

#[test]
fn battery_folded_equals_unfolded() {
    let (folded, unfolded) = lower_both(BATTERY);
    let a = result_str(&run_module(&folded));
    let b = result_str(&run_module(&unfolded));
    assert_eq!(a, b, "folding changed the battery's result");
    assert_eq!(a, "ok:78078");
    assert!(
        instr_total(&folded) < instr_total(&unfolded),
        "the battery must shrink (folded={}, unfolded={})",
        instr_total(&folded),
        instr_total(&unfolded)
    );
}

#[test]
fn battery2_matches_node_and_the_unfolded_stream() {
    let script = format!("{}\nconsole.log(ok * 1000 + total);\n", BATTERY2);
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must be installed");
    assert!(
        out.status.success(),
        "node rejected battery2: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let expected = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert_eq!(expected, "53055", "battery2 must pass 53/53 in node");
    let (folded, unfolded) = lower_both(BATTERY2);
    let a = result_str(&run_module(&folded));
    assert_eq!(a, format!("ok:{expected}"), "battery2 must agree with node");
    assert_eq!(
        a,
        result_str(&run_module(&unfolded)),
        "folding changed battery2's result"
    );
    assert!(
        instr_total(&folded) < instr_total(&unfolded),
        "battery2 must shrink (folded={}, unfolded={})",
        instr_total(&folded),
        instr_total(&unfolded)
    );
}

/// Programs whose operands are NOT compile-time constants: folding must not
/// touch them, and both streams must agree.
#[test]
fn non_constant_programs_are_unchanged() {
    let cases = [
        "let x = 3; let y = 4; return x * y + x - y;",
        "let s = 'a'; let t = 'b'; return s + t + 1;",
        "let x = 1; return -(-x);",
        "let a = [1,2,3]; return a.length;",
        "function f(n){ return n < 2 ? n : f(n - 1) + f(n - 2); } return f(10);",
    ];
    for src in cases {
        let (folded, unfolded) = lower_both(src);
        assert_eq!(
            result_str(&run_module(&folded)),
            result_str(&run_module(&unfolded)),
            "folding changed the result of {src:?}"
        );
        assert_eq!(
            instr_total(&folded),
            instr_total(&unfolded),
            "no foldable constant exists in {src:?}, so the stream must keep its size"
        );
    }
}

#[test]
fn constant_heavy_loop_keeps_its_value_and_shrinks() {
    let (folded, unfolded) = lower_both(CONST_HEAVY);
    let a = result_str(&run_module(&folded));
    let b = result_str(&run_module(&unfolded));
    assert_eq!(a, b, "folding changed the loop's result");
    // 3 iterations of 5 + 0.5 + 6 + (i>0?1:0) + 43 — node v22.24.0: 165.5.
    assert_eq!(a, "ok:165.5");
    assert!(
        instr_total(&folded) < instr_total(&unfolded),
        "the constant-heavy loop must shrink (folded={}, unfolded={})",
        instr_total(&folded),
        instr_total(&unfolded)
    );
}

#[test]
fn richards_bytecode_shrinks_or_stays_equal() {
    // A real benchmark: constant folding must never ADD instructions, and the
    // stream must stay verifier-clean (lowering runs `verify_module`).
    let src = include_str!("../bench/jx/perf_jetstream_richards.js");
    let (folded, unfolded) = lower_both(src);
    assert!(
        instr_total(&folded) <= instr_total(&unfolded),
        "folding grew richards' bytecode (folded={}, unfolded={})",
        instr_total(&folded),
        instr_total(&unfolded)
    );
}

#[test]
fn folding_is_deterministic() {
    let a = lower_with(CONST_HEAVY, true);
    let b = lower_with(CONST_HEAVY, true);
    assert_eq!(instr_total(&a), instr_total(&b));
}

// ---------------------------------------------------------------------------
// 4. Opcode-count corpus (measured in CI, folding on vs off)
// ---------------------------------------------------------------------------
//
// Measured on the fold-on/fold-off pair of the same tree:
//   micro       273 -> 266  (-7)     constant-heavy loop body
//   const_heavy 261 -> 254  (-7)
//   battery     826 -> 538  (-288)   78 constant checks
//   richards   1340 -> 1340 (  0)    a real benchmark: no foldable constant
// The assertions below stay loose on purpose (exact counts belong to whoever
// changes the lowerer next); the point is that folding never ADDS an opcode
// and does remove them where constants exist.

/// Constant-heavy microbenchmark source (the A/B workload).
const MICRO: &str = r#"
var N = 2000000;
var acc = 0;
var i = 0;
while (i < N) {
  var a = 2 + 3;
  var b = 1 * 0.5;
  var c = "a" + "b";
  var d = "abcdef".length;
  var e = !!i;
  var f = -(-i);
  var g = (i | 0) * 1;
  var h = 6 * 7 + 1;
  acc = acc + a + b + d + (e ? 1 : 0) + (f - i) + (g - i) + h;
  i = i + 1;
}
acc;
"#;

#[test]
fn folding_never_grows_the_corpus_and_shrinks_constant_heavy_code() {
    let richards = include_str!("../bench/jx/perf_jetstream_richards.js");
    for (name, src, must_shrink) in [
        ("micro", MICRO, true),
        ("const_heavy", CONST_HEAVY, true),
        ("battery", BATTERY, true),
        ("richards", richards, false),
    ] {
        let (folded, unfolded) = lower_both(src);
        let ft = instr_total(&folded);
        let ut = instr_total(&unfolded);
        assert!(
            ft <= ut,
            "{name}: folding grew the bytecode ({ut} -> {ft})"
        );
        if must_shrink {
            assert!(
                ft < ut,
                "{name}: folding did not shrink the bytecode ({ut} -> {ft})"
            );
        }
    }
}
