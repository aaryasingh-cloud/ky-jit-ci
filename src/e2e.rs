// End-to-end pipeline tests: parse → lower to SSA → compile to x86-64 → execute.
//
// These exercise the whole compiler the way `src/bin/jx.rs` does, and are the
// regression net for the codegen and lowering bugs found while building it.

use crate::backend::x86_64::X86Codegen;
use crate::frontend;
use crate::frontend::ast::{Program, Stmt};
use crate::lower::{AstLowerer, LoweredProgram};
use crate::region::Region;

/// Parse an end-to-end snippet, tolerating a top-level `return`.
///
/// The parser is deliberately strict: a `return` outside every function body is
/// an early SyntaxError in a Script (node v22 rejects it too) and
/// `frontend::parse` enforces that. The snippets here are written the way the
/// whole harness is written — as a function body whose trailing `return` hands
/// back `<main>`'s result. So a snippet carrying one is parsed inside a
/// throwaway function wrapper and the wrapper's body is spliced back to program
/// level: the identical statement list, whose explicit top-level `Stmt::Return`
/// `AstLowerer::lower_program` preserves as `<main>`'s return. Snippets that
/// already parse are returned verbatim, so a program without a top-level
/// `return` keeps byte-identical behaviour. This mirrors
/// `crate::vm::source::parse_src`.
pub(crate) fn parse_program(src: &str) -> Result<Program, String> {
    match frontend::parse(src) {
        Ok(p) => Ok(p),
        Err(e) if e.contains("Illegal return statement") => {
            let wrapped = format!("function __e2e_wrapper__() {{ {} }}", src);
            let mut wp = frontend::parse(&wrapped)?;
            let Some(Stmt::Function(f)) = wp.body.pop() else {
                return Err("e2e: wrapper function vanished".into());
            };
            wp.body = f.body;
            Ok(wp)
        }
        Err(e) => Err(e),
    }
}

/// Compile and run a program, returning `<main>`'s integer result.
pub fn run(src: &str) -> Result<i64, String> {
    let prog = parse_program(src)?;
    // The region must outlive every `Function` the lowering produces: the IR
    // holds raw pointers into it (see AGENTS.md §4, rule 11).
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region).lower_program(&prog)?;
    let compiled = compile_all(&mut region, &lowered)?;
    crate::backend::x86_64::reset_trap();
    let result = unsafe { compiled[0].call_i64() };
    // A guard that failed at runtime unwinds through its trap stub rather than
    // killing the process; surface it as the clean error it is.
    if let Some(trap) = crate::backend::x86_64::last_trap() {
        return Err(format!("runtime trap {} (a guard failed)", trap));
    }
    Ok(result)
}

/// Compile every function of a lowered program and resolve cross-function
/// calls. `<main>` is `FId(1)` at index 0, so a function's index is `fid - 1`.
pub fn compile_all(
    region: &mut Region,
    lowered: &LoweredProgram,
) -> Result<Vec<crate::ssa::braun::CompiledCode>, String> {
    let mut compiled = Vec::with_capacity(lowered.functions.len());
    for f in &lowered.functions {
        compiled.push(X86Codegen::new(region, f).compile());
    }
    let entries: Vec<*const u8> =
        compiled.iter().map(|c| c.entry_ptr() as *const u8).collect();
    for code in &mut compiled {
        let patches = std::mem::take(&mut code.func_patches);
        for (offset, fid) in patches {
            let idx = (fid as usize).saturating_sub(1);
            if let Some(&target) = entries.get(idx) {
                code.patch_func_addr(offset, target);
            }
        }
    }
    // The shared globals area every `Op::GlobalBase` refers to. Leaked, because
    // generated code holds raw pointers into it and outlives this call.
    let globals: Vec<i64> = vec![0; lowered.global_slots.max(1)];
    let globals_base = Box::leak(globals.into_boxed_slice()).as_ptr() as *const u8;
    for code in &mut compiled {
        let patches = std::mem::take(&mut code.global_patches);
        for offset in patches {
            code.patch_global_addr(offset, globals_base);
        }
    }
    Ok(compiled)
}

fn ok(src: &str, want: i64) {
    match run(src) {
        Ok(v) => assert_eq!(v, want, "wrong result for `{}`", src),
        Err(e) => panic!("`{}` failed: {}", src, e),
    }
}

#[test]
fn test_e2e_const() {
    ok("return 42;", 42);
}

#[test]
fn test_e2e_arithmetic() {
    ok("return 1 + 2;", 3);
    ok("return 2 + 3 * 4;", 14);
    ok("return (2 + 3) * 4;", 20);
    ok("return 100 - 58;", 42);
    ok("return 6 * 7;", 42);
    ok("return 84 / 2;", 42);
    ok("return 85 % 5;", 0);
    ok("let x = 5; return -x;", -5);
}

#[test]
fn test_e2e_variables() {
    ok("let x = 7; return x;", 7);
    ok("let a = 1; let b = 2; let c = 3; return a + b + c;", 6);
    ok("let x = 1; x = 42; return x;", 42);
    ok("let x = 10; x += 5; return x;", 15);
    ok("let i = 0; i++; return i;", 1);
    ok("let i = 5; i--; return i;", 4);
}

#[test]
fn test_e2e_if_else() {
    ok("if (1) { return 10; } else { return 20; }", 10);
    ok("if (0) { return 10; } else { return 20; }", 20);
    ok("let x = 0; if (1) { x = 5; } return x;", 5);
    ok("let a = 1; let b = 0; if (a) { if (b) { return 1; } else { return 2; } } return 3;", 2);
}

#[test]
fn test_e2e_loops() {
    ok("let i = 0; while (i < 5) { i = i + 1; } return i;", 5);
    ok("let s = 0; let i = 1; while (i <= 10) { s = s + i; i = i + 1; } return s;", 55);
    ok("let s = 0; for (let i = 0; i < 10; i = i + 1) { s = s + i; } return s;", 45);
    ok("let n = 0; for (let i = 0; i < 100; i = i + 1) { n = n + 1; } return n;", 100);
    ok("let s = 0; for (let i = 0; i < 3; i = i + 1) { for (let j = 0; j < 3; j = j + 1) { s = s + 1; } } return s;", 9);
}

#[test]
fn test_e2e_break_continue() {
    ok("let i = 0; while (i < 100) { if (i > 4) { break; } i = i + 1; } return i;", 5);
    ok("let s = 0; for (let i = 0; i < 10; i = i + 1) { if (i > 4) { continue; } s = s + i; } return s;", 10);
}

#[test]
fn test_e2e_loop_with_nested_if() {
    // Regression: an assignment inside a nested `if` used to be lost when the
    // block's scope was popped, so the loop counter never advanced.
    ok(
        "let s = 0; let i = 0; while (i < 5) { if (i > 2) { s = s + 100; } else { s = s + 1; } i = i + 1; } return s;",
        203,
    );
}

#[test]
fn test_e2e_ternary_and_logical() {
    ok("let c = 1; return c ? 10 : 20;", 10);
    ok("let c = 0; return c ? 10 : 20;", 20);
    ok("let x = 5; return x > 3 ? x + 1 : x - 1;", 6);
    ok("let a = 1; let b = 2; return a && b;", 2);
    ok("let a = 1; let b = 0; return a && b;", 0);
    ok("let a = 0; let b = 2; return a && b;", 0);
    ok("let a = 0; let b = 7; return a || b;", 7);
    ok("let a = 5; let b = 7; return a || b;", 5);
}

#[test]
fn test_e2e_comparisons() {
    ok("return 3 < 5;", 1);
    ok("return 5 < 3;", 0);
    ok("return 5 <= 5;", 1);
    ok("return 5 >= 6;", 0);
    ok("return 5 == 5;", 1);
    ok("return 5 != 5;", 0);
}

#[test]
fn test_e2e_arrays() {
    ok("let a = [1, 2, 3]; return a[0];", 1);
    ok("let a = [10, 20, 30]; return a[1];", 20);
    ok("let a = [1, 2, 3]; return a[0] + a[1] + a[2];", 6);
    ok("let a = [1, 2, 3]; return a.length;", 3);
    ok("let a = [5, 5, 5, 5]; a[2] = 99; return a[2];", 99);
    ok(
        "let a = [1,2,3,4,5]; let s = 0; for (let i = 0; i < a.length; i = i + 1) { s = s + a[i]; } return s;",
        15,
    );
}

#[test]
fn test_e2e_objects() {
    // Regression: the shape guard used to load the shape id *through* the
    // object-pointer register, so the following field load dereferenced the
    // shape id instead of the object.
    ok("let o = {x: 1}; return o.x;", 1);
    ok("let o = {x: 1, y: 2}; return o.x;", 1);
    ok("let o = {a: 10, b: 20, c: 30}; return o.b;", 20);
    ok("let o = {x: 1, y: 2}; return o.x + o.y;", 3);
}

#[test]
fn test_e2e_numeric_kernels() {
    ok("let a = 0; let b = 1; for (let i = 0; i < 10; i = i + 1) { let t = a + b; a = b; b = t; } return a;", 55);
    ok("let r = 1; for (let i = 1; i <= 6; i = i + 1) { r = r * i; } return r;", 720);
    ok("let r = 1; for (let i = 0; i < 8; i = i + 1) { r = r * 2; } return r;", 256);
    ok(
        "let n = 27; let s = 0; while (n > 1) { if (n % 2 == 0) { n = n / 2; } else { n = 3 * n + 1; } s = s + 1; } return s;",
        111,
    );
}

#[test]
fn test_e2e_errors_are_reported() {
    assert!(run("return nope;").is_err(), "undefined variable must error");
    assert!(run("let o = {a: 1, a: 2}; return o;").is_err(), "duplicate property must error");
    assert!(run("break;").is_err(), "break outside a loop must error");
}

#[test]
fn test_e2e_deterministic() {
    let src = "let s = 0; for (let i = 0; i < 20; i = i + 1) { s = s + i * i; } return s;";
    let first = run(src).unwrap();
    for _ in 0..5 {
        assert_eq!(run(src).unwrap(), first, "same source must give the same result");
    }
    assert_eq!(first, 2470);
}

#[test]
fn test_e2e_function_calls() {
    ok("function f() { return 7; } return f();", 7);
    ok("function add(a, b) { return a + b; } return add(3, 4);", 7);
    ok("function f(x) { return x; } return f(1) + f(2);", 3);
    ok("function f(n) { if (n < 2) { return n; } return 5; } return f(2);", 5);
    ok("function f(n) { if (n < 2) { return n; } return n; } return f(1);", 1);
    // A call whose result is printed must not change the program's value.
    ok("function f() { return 7; } print(f()); return 0;", 0);
}

#[test]
fn test_e2e_recursion() {
    ok("function fib(n) { if (n < 2) { return n; } return fib(n - 1) + fib(n - 2); } return fib(1);", 1);
    ok("function fib(n) { if (n < 2) { return n; } return fib(n - 1) + fib(n - 2); } return fib(10);", 55);
    ok("function fib(n) { if (n < 2) { return n; } return fib(n - 1) + fib(n - 2); } return fib(20);", 6765);
    ok("function fact(n) { if (n <= 1) { return 1; } return n * fact(n - 1); } return fact(10);", 3628800);
    // Mutual recursion through two functions.
    ok(
        "function ev(n) { if (n == 0) { return 1; } return od(n - 1); } function od(n) { if (n == 0) { return 0; } return ev(n - 1); } return ev(10);",
        1,
    );
}

#[test]
fn test_e2e_print_builtin() {
    // `print` is the one builtin; it must not disturb the program's result.
    ok("print(1); print(2); return 0;", 0);
    ok("let s = 0; for (let i = 0; i < 3; i = i + 1) { print(i); } return s;", 0);
}
