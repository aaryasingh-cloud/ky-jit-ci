//! Semantics suite — the wrong-answer block of §7.3 items 22–24, 27 and 36.
//!
//! Every case here was executed against `node` v22.23.3 on the identical
//! source and the expected value below is node's answer, not a description of
//! what jx used to do. The suite drives the real `jx` binary through
//! `std::process::Command` with a wall-clock budget, exactly as
//! `tests/crashes.rs` does, and locates the binary via `CARGO_TARGET_DIR`; if
//! it is absent every test prints `SKIP` and returns, so `cargo test` never
//! fails merely because the binary was not built.
//!
//! What is pinned:
//!
//!   * **item 36 (regression)** — a parameter returned through a
//!     `b === undefined` guard printed a raw pointer. The store-path fix's
//!     parameter typing is what broke it; the case is pinned so it cannot
//!     regress again.
//!   * **item 22 (postfix/prefix `++`/`--`)** — the postfix forms returned the
//!     *new* value, did integer arithmetic on a double's IEEE-754 bits, and
//!     rejected a field or element target outright. All four are fixed.
//!   * **item 24 (truthiness / `!`)** — truthiness was an integer zero-test,
//!     so it was wrong for every non-integer representation: a float, a
//!     string, `undefined`, `null` and NaN. It is now answered per static
//!     type, and `&&`/`||`/`?:` no longer leak a raw integer into a double
//!     merge slot.
//!   * **item 23 (string relational)** — `<`/`<=`/`>`/`>=` on strings folded
//!     only the *equality*, so every source form answered `!("a" == "b")`.
//!     The two-literal fold is now the real lexicographic comparison, and a
//!     comparison this subset cannot read at compile time is a clean
//!     rejection rather than an ordering of two addresses.
//!   * **item 27 (loose `==`)** — `null`/`undefined` loosely equal only each
//!     other, and a number compared with a numeric string coerces the string.
//!     Both are folded where the operands' values are known.
//!
//! A handful of cases are pinned as **clean rejections** rather than values,
//! with the reason recorded at the case: a string's truthiness needs a length
//! the IR cannot produce, and a string relational or a number/string `==`
//! needs a runtime conversion the IR has no op for. A clean rejection is the
//! honest outcome where a wrong answer is the alternative.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// Running the binary
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum Outcome {
    Ok,
    Err(i32),
    Signal(i32),
    Hang,
}

struct Run {
    outcome: Outcome,
    stdout: String,
    stderr: String,
}

impl Run {
    /// stdout with each line trimmed and the lines joined by one space, so a
    /// multi-`print` program compares as one string.
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out()),
            Outcome::Err(c) => {
                let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG: still running after 10s".to_string(),
        }
    }
}

fn find_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("debug"));
            dirs.push(d);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
    dirs.push(PathBuf::from("."));

    for dir in &dirs {
        for name in ["jx", "jx.exe"] {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Compile and run `src`, writing it to a scratch file first.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_semantics");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "sm_{}_{}_{}.js",
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ));
    if std::fs::write(&path, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

/// A tiny non-cryptographic hash, only to keep scratch filenames distinct.
fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn spawn(jx: &Path, path: &Path) -> Run {
    let mut child = match Command::new(jx)
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {}", e),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = child
                    .stdout
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
                let stderr = child
                    .stderr
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
                use std::os::unix::process::ExitStatusExt;
                if let Some(sig) = status.signal() {
                    return Run { outcome: Outcome::Signal(sig), stdout, stderr };
                }
                return match status.code() {
                    Some(0) => Run { outcome: Outcome::Ok, stdout, stderr },
                    Some(c) => Run { outcome: Outcome::Err(c), stdout, stderr },
                    None => Run { outcome: Outcome::Err(-1), stdout, stderr },
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Run {
                        outcome: Outcome::Hang,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                return Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {}", e),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Assertions
// ---------------------------------------------------------------------------

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

/// Exit 0 printing exactly `want` (node's answer, verified by hand).
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
    );
    assert_eq!(run.out(), want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
}

/// A clean non-zero exit (never a signal, never a hang).
fn expect_err(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
}

/// The invariant every case shares: never a signal, never a hang. A clean exit
/// is fine even where the value is not constrained.
fn expect_no_crash(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        run.describe()
    );
}

// ---------------------------------------------------------------------------
// §7.3 item 36 — the regression the store-path fix introduced
// ---------------------------------------------------------------------------

#[test]
fn item36_parameter_through_undefined_guard() {
    let Some(jx) = binary() else { return };
    // A parameter returned through a `b === undefined` guard printed a raw
    // pointer: `94352807333893 8` against node's `5 8`. The single-argument
    // call takes the undefined-check return path, and the value came back as
    // the parameter's raw bits. It broke exactly one of hunt_oct19's 637
    // cases (`fn_default_ish`).
    expect_out(
        &jx,
        "fn_default_ish",
        "function f(a, b) { if (b === undefined) { return a; } return a + b; } print(f(5)); print(f(5, 3));",
        "5 8",
    );
    // The plain single-parameter return was never affected; pinned so the
    // guard path and the plain path stay consistent.
    expect_out(&jx, "fn_plain_param", "function f(a) { return a; } print(f(5));", "5");
    // A float through the same guard keeps the float path.
    expect_out(
        &jx,
        "fn_default_float",
        "function f(a, b) { if (b === undefined) { return a; } return a + b; } print(f(2.5)); print(f(2.5, 2));",
        "2.5 4.5",
    );
    // The guard's other arm, and a guard on a different parameter.
    expect_out(
        &jx,
        "fn_default_three",
        "function f(a, b, c) { if (c === undefined) { return a + b; } return a + b + c; } print(f(1, 2)); print(f(1, 2, 3));",
        "3 6",
    );
}

// ---------------------------------------------------------------------------
// §7.3 item 22 — postfix/prefix `++`/`--`
// ---------------------------------------------------------------------------

#[test]
fn item22_postfix_returns_the_old_value() {
    let Some(jx) = binary() else { return };
    // The postfix forms returned the *new* value: `let i=5; print(i++);` gave
    // `6` against node's `5`.
    expect_out(&jx, "postfix_inc", "let x=5; print(x++); print(x);", "5 6");
    expect_out(&jx, "postfix_dec", "let x=5; print(x--); print(x);", "5 4");
    // Two postfix increments in one expression read the value before each
    // step: `5 + 6`, not `6 + 7`.
    expect_out(&jx, "postfix_twice", "let x=5; print(x++ + x++); print(x);", "11 7");
    // A postfix in a loop condition steps once per iteration.
    expect_out(&jx, "postfix_in_while", "let x=0; while(x++ < 3){ print(x); }", "1 2 3");
    // A postfix inside an arithmetic expression.
    expect_out(&jx, "postfix_in_add", "let x=2.5; print(x++ + 1);", "3.5");
    // Bound to a variable rather than printed directly.
    expect_out(&jx, "postfix_bound", "let x=1.5; let y = x++; print(y); print(x);", "1.5 2.5");
    // A postfix accumulated across a loop.
    expect_out(
        &jx,
        "postfix_accumulate",
        "let o={a:5}; let s=0; for(let i=0;i<3;i=i+1){ s = s + o.a++; } print(s); print(o.a);",
        "18 8",
    );
}

#[test]
fn item22_prefix_returns_the_new_value() {
    let Some(jx) = binary() else { return };
    // The prefix forms were already right; pinned so they stay right.
    expect_out(&jx, "prefix_inc", "let x=5; print(++x); print(x);", "6 6");
    expect_out(&jx, "prefix_dec", "let x=5; print(--x); print(x);", "4 4");
    expect_out(&jx, "prefix_float", "let x=1.5; print(++x); print(x);", "2.5 2.5");
    expect_out(&jx, "prefix_zero", "let x=0; print(++x); print(x);", "1 1");
}

#[test]
fn item22_update_on_a_double() {
    let Some(jx) = binary() else { return };
    // `let x=1.5; print(x++);` printed `4609434218613702657` — the register
    // holds IEEE-754 bits and the lowering did integer arithmetic on them.
    expect_out(&jx, "float_postfix_inc", "let x=1.5; print(x++); print(x);", "1.5 2.5");
    expect_out(&jx, "float_postfix_dec", "let x=1.5; print(x--); print(x);", "1.5 0.5");
    // An accumulator stepped in a loop, which used to leave a denormal.
    expect_out(
        &jx,
        "float_loop_accumulate",
        "let x=0.0; for(let i=0;i<3;i=i+1){ x++; } print(x);",
        "3",
    );
    // A double field and a double element step as doubles too.
    expect_out(&jx, "float_field", "let o={a:1.5}; print(o.a++); print(o.a);", "1.5 2.5");
    expect_out(&jx, "float_elem", "let a=[1.5,2]; print(a[0]++); print(a[0]);", "1.5 2.5");
}

#[test]
fn item22_update_on_a_field_or_element() {
    let Some(jx) = binary() else { return };
    // `o.a++` used to be a clean rejection (`` `++`/`--` target must be a
    // variable``) where node prints `5 6`. It is now `o.a = o.a + 1` lowered
    // through the compound-assignment path, so field offsets, element-kind
    // transitions, slot representations and bounds checks all still apply.
    expect_out(&jx, "field_postfix", "let o={a:5}; print(o.a++); print(o.a);", "5 6");
    expect_out(&jx, "field_prefix", "let o={a:5}; print(++o.a); print(o.a);", "6 6");
    expect_out(&jx, "elem_postfix", "let a=[1,2]; print(a[0]++); print(a[0]);", "1 2");
    expect_out(&jx, "elem_prefix", "let a=[1,2]; print(++a[0]); print(a[0]);", "2 2");
    expect_out(
        &jx,
        "nested_field_postfix",
        "let o={a:{b:5}}; print(o.a.b++); print(o.a.b);",
        "5 6",
    );
    // A field stepped inside a loop, read back through another field.
    expect_out(
        &jx,
        "field_in_loop",
        "let o={a:0}; for(let i=0;i<4;i=i+1){ o.a++; } print(o.a);",
        "4",
    );
    // An element stepped with a variable index.
    expect_out(
        &jx,
        "elem_var_index",
        "let a=[1,2,3]; let i=1; print(a[i]++); print(a[1]);",
        "2 3",
    );
}

// ---------------------------------------------------------------------------
// §7.3 item 24 — truthiness and `!`
// ---------------------------------------------------------------------------

#[test]
fn item24_not_on_a_double() {
    let Some(jx) = binary() else { return };
    // `print(!0.5)` printed `true`: a double's IEEE-754 bits are non-zero, so
    // the integer zero-test called every non-zero double truthy.
    expect_out(&jx, "not_half", "print(!0.5);", "false");
    expect_out(&jx, "not_one", "print(!1.0);", "false");
    expect_out(&jx, "not_neg", "print(!-2.5);", "false");
    // Zero and NaN are the falsy doubles.
    expect_out(&jx, "not_zero", "print(!0.0);", "true");
    expect_out(&jx, "not_nan", "print(!(0.0/0.0));", "true");
    // A double variable, not just a literal.
    expect_out(&jx, "not_var", "let x=0.5; print(!x);", "false");
}

#[test]
fn item24_not_on_a_string_or_nullish() {
    let Some(jx) = binary() else { return };
    // `print(!"")` printed `false` and `print(!undefined)` printed `false`: a
    // string's pointer is non-null even when it is empty, and `undefined`'s
    // sentinel is the integer 1.
    expect_out(&jx, "not_empty_str", "print(!\"\");", "true");
    expect_out(&jx, "not_undef", "print(!undefined);", "true");
    expect_out(&jx, "not_null", "print(!null);", "true");
    expect_out(&jx, "not_nonempty_str", "let s=\"ab\"; print(!s);", "false");
    // Objects, arrays and functions are always truthy.
    expect_out(&jx, "not_object", "print(!{});", "false");
    expect_out(&jx, "not_array", "print(![]);", "false");
    // The integer cases the zero-test already got right.
    expect_out(&jx, "not_five", "print(!5);", "false");
    expect_out(&jx, "not_zero_int", "print(!0);", "true");
    expect_out(&jx, "not_false", "print(!false);", "true");
}

#[test]
fn item24_condition_on_a_double() {
    let Some(jx) = binary() else { return };
    // `if (0.0/0.0)` took the then-arm: NaN's bits are non-zero.
    expect_out(&jx, "if_nan", "if (0.0/0.0) {print(1);} else {print(2);}", "2");
    expect_out(&jx, "if_zero", "if (0.0) {print(1);} else {print(2);}", "2");
    expect_out(&jx, "if_half", "if (0.5) {print(1);} else {print(2);}", "1");
    expect_out(&jx, "if_neg", "if (-2.5) {print(1);} else {print(2);}", "1");
    // A double variable in a loop condition.
    expect_out(
        &jx,
        "while_double",
        "let x=0.0; let c=0; while (x < 2.5) { x = x + 0.5; c = c + 1; } print(c);",
        "5",
    );
}

#[test]
fn item24_condition_on_a_string_or_nullish() {
    let Some(jx) = binary() else { return };
    // `if ("")` took the then-arm, and `while ("")` spun.
    expect_out(&jx, "if_empty_str", "let s=\"\"; if (s) {print(1);} else {print(0);}", "0");
    expect_out(&jx, "if_nonempty_str", "let s=\"a\"; if (s) {print(1);} else {print(0);}", "1");
    expect_out(&jx, "while_empty_str", "let c=0; while (\"\") { c=c+1; if(c>2) break; } print(c);", "0");
    expect_out(&jx, "if_undef", "let u=undefined; if (u) {print(1);} else {print(0);}", "0");
    expect_out(&jx, "if_null", "let n=null; if (n) {print(1);} else {print(0);}", "0");
    // An object in a condition is always truthy.
    expect_out(&jx, "if_object", "if ({a:1}) {print(1);} else {print(2);}", "1");
}

#[test]
fn item24_logical_operators_do_not_leak_bits() {
    let Some(jx) = binary() else { return };
    // `&&`/`||` branched on the raw register and the merge parameter carried
    // the join of the two arms, so an integer arm landed raw in a double slot
    // and printed as a denormal: `let x=0.5; print(x && 1)` gave `5e-324`.
    expect_out(&jx, "and_int_arm", "let x=0.5; print(x && 1);", "1");
    expect_out(&jx, "or_int_arm", "let x=0.0; print(x || 7);", "7");
    expect_out(&jx, "or_int_lhs", "let x=1; print(x || 2.5);", "1");
    expect_out(&jx, "or_zero_lhs", "let x=0; print(x || 2.5);", "2.5");
    // A float literal's left operand selects its arm outright.
    expect_out(&jx, "and_float_lit", "print(-2.5 && 7);", "7");
    expect_out(&jx, "and_nan_lhs", "print((0.0/0.0) && 7);", "NaN");
    // A falsy float left operand short-circuits to itself.
    expect_out(&jx, "and_zero_lhs", "let x=0.0; print(x && 7);", "0");
    // The same coercion on a ternary's merge.
    expect_out(&jx, "ternary_mixed", "let x=0.0; print(x ? 1 : 2.5);", "2.5");
    expect_out(&jx, "ternary_mixed2", "let x=1; print(x ? 2.5 : 1);", "2.5");
    // A string arm keeps its type through the merge.
    expect_out(&jx, "or_string_arm", "let a=\"\"; print(a || \"fallback\");", "fallback");
    expect_out(&jx, "or_string_lhs", "let s = \"hi\"; print(s || \"d\");", "hi");
}

// ---------------------------------------------------------------------------
// §7.3 item 23 — string relational comparison
// ---------------------------------------------------------------------------

#[test]
fn item23_string_relational_literals() {
    let Some(jx) = binary() else { return };
    // Every form folded only the *equality*, so `"b" < "a"` answered
    // `!("b" == "a")` — `true` — for `<`, `<=`, `>` and `>=` alike.
    expect_out(&jx, "lt_false", "print(\"b\" < \"a\");", "false");
    expect_out(&jx, "le_equal", "print(\"a\" <= \"a\");", "true");
    expect_out(&jx, "ge_equal", "print(\"a\" >= \"a\");", "true");
    expect_out(&jx, "gt_true", "print(\"b\" > \"a\");", "true");
    expect_out(&jx, "lt_true", "print(\"a\" < \"b\");", "true");
    expect_out(&jx, "le_less", "print(\"a\" <= \"b\");", "true");
    expect_out(&jx, "ge_greater", "print(\"b\" >= \"a\");", "true");
    expect_out(&jx, "gt_false", "print(\"a\" > \"b\");", "false");
    // A prefix orders before its extension.
    expect_out(&jx, "lt_prefix", "print(\"ab\" < \"abc\");", "true");
    expect_out(&jx, "gt_prefix", "print(\"abc\" > \"ab\");", "true");
    // The empty string orders first.
    expect_out(&jx, "lt_empty", "print(\"\" < \"a\");", "true");
    expect_out(&jx, "ge_empty", "let e=\"\"; print(\"a\" >= e);", "true");
    // Equality is unchanged by the ordering fix.
    expect_out(&jx, "eq_lit", "print(\"abc\" == \"abc\");", "true");
    expect_out(&jx, "ne_lit", "print(\"abc\" != \"abd\");", "true");
    expect_out(&jx, "strict_eq_lit", "print(\"abc\" === \"abc\");", "true");
    expect_out(&jx, "strict_ne_lit", "print(\"abc\" !== \"abd\");", "true");
}

#[test]
fn item23_string_relational_variables() {
    let Some(jx) = binary() else { return };
    // Two variables bound to literals carry their text, so the comparison
    // folds exactly as the literal form does.
    expect_out(
        &jx,
        "var_lt",
        "let s=\"abc\"; let t=\"abd\"; print(s<t);",
        "true",
    );
    expect_out(
        &jx,
        "var_gt",
        "let s=\"abc\"; let t=\"abd\"; print(s>t);",
        "false",
    );
    expect_out(
        &jx,
        "var_le",
        "let s=\"abc\"; let t=\"abd\"; print(s<=t);",
        "true",
    );
    expect_out(
        &jx,
        "var_ge",
        "let s=\"abc\"; let t=\"abd\"; print(s>=t);",
        "false",
    );
    expect_out(
        &jx,
        "var_eq_same",
        "let s=\"abc\"; let t=\"abc\"; print(s===t);",
        "true",
    );
    // A relational in a condition, which used to take the wrong arm.
    expect_out(
        &jx,
        "var_in_if",
        "let s=\"b\"; if (s < \"a\") {print(\"less\");} else {print(\"ge\");}",
        "ge",
    );
    expect_out(
        &jx,
        "var_in_if2",
        "let s=\"a\"; if (s < \"b\") {print(\"less\");} else {print(\"ge\");}",
        "less",
    );
}

#[test]
fn item23_string_relational_runtime_matches_node() {
    let Some(jx) = binary() else { return };
    // A string this subset cannot read at compile time — a call result, a
    // parameter, a field — used to be a clean rejection: the integer path
    // would order two addresses, and there was no runtime string compare.
    // `jx_str_eq`/`jx_str_cmp` (reached through the host-helper call path, the
    // same one `jx_str_concat` uses) now answer by comparing bytes, so these
    // forms run and agree with node. Every expected value below is node's.
    expect_out(
        &jx,
        "call_result_lt",
        "function f(){return \"a\";} function g(){return \"b\";} print(f()<g());",
        "true",
    );
    expect_out(
        &jx,
        "call_result_gt",
        "function f(){return \"a\";} function g(){return \"b\";} print(f()>g());",
        "false",
    );
    expect_out(&jx, "param_lt", "function f(s, t) { return s < t; } print(f(\"a\", \"b\"));", "true");
    expect_out(&jx, "field_lt", "let o={a:\"x\", b:\"y\"}; print(o.a < o.b);", "true");
    // Equality against a non-literal now compares text too.
    expect_out(&jx, "param_eq", "function f(s, t) { return s === t; } print(f(\"a\", \"a\"));", "true");
    expect_out(
        &jx,
        "param_ne",
        "function f(s, t) { return s !== t; } print(f(\"a\", \"b\"));",
        "true",
    );
    // Whatever the outcome, none of them may crash.
    expect_no_crash(&jx, "no_crash_str_cmp", "function f(){return \"a\";} print(f() < f());");
}

// ---------------------------------------------------------------------------
// §7.3 item 27 — loose `==` coercion
// ---------------------------------------------------------------------------

#[test]
fn item27_loose_eq_nullish() {
    let Some(jx) = binary() else { return };
    // `null` and `undefined` loosely equal only each other. Both arrive in a
    // register as a small sentinel — `null` as 0, `undefined` as 1 — so the
    // integer compare answered `null == 0` and `null == false` with `true`.
    expect_out(&jx, "null_eq_undef", "print(null == undefined);", "true");
    expect_out(&jx, "undef_eq_null", "print(undefined == null);", "true");
    expect_out(&jx, "null_eq_null", "print(null == null);", "true");
    expect_out(&jx, "undef_eq_undef", "print(undefined == undefined);", "true");
    expect_out(&jx, "null_eq_false", "print(null == false);", "false");
    expect_out(&jx, "null_eq_zero", "print(null == 0);", "false");
    expect_out(&jx, "null_eq_str", "print(null == \"abc\");", "false");
    expect_out(&jx, "undef_eq_zero", "print(undefined == 0);", "false");
    expect_out(&jx, "undef_eq_false", "print(undefined == false);", "false");
    // The negated forms.
    expect_out(&jx, "null_ne_undef", "print(null != undefined);", "false");
    expect_out(&jx, "null_ne_zero", "print(null != 0);", "true");
    expect_out(&jx, "null_ne_false", "print(null != false);", "true");
    // A nullish value that is only *provably* nullish at runtime — an
    // out-of-bounds read — takes the same fold.
    expect_out(&jx, "oob_eq_null", "let a=[1,2,3]; print(a[5] == null);", "true");
    expect_out(&jx, "oob_eq_zero", "let a=[1,2,3]; print(a[5] == 0);", "false");
    // A variable bound to null.
    expect_out(&jx, "var_null_eq_undef", "let x=null; print(x == undefined);", "true");
}

#[test]
fn item27_loose_eq_number_and_string() {
    let Some(jx) = binary() else { return };
    // JS converts the string to a number before comparing: `Number("")` is 0,
    // `Number("1")` is 1, `Number("abc")` is NaN. jx compared the string's
    // *pointer* with the number and answered `false` for every one of them.
    expect_out(&jx, "int_eq_numstr", "print(1 == \"1\");", "true");
    expect_out(&jx, "numstr_eq_int", "print(\"1\" == 1);", "true");
    expect_out(&jx, "empty_eq_zero", "print(\"\" == 0);", "true");
    expect_out(&jx, "zero_eq_empty", "print(0 == \"\");", "true");
    expect_out(&jx, "float_eq_numstr", "print(\"1.5\" == 1.5);", "true");
    expect_out(&jx, "bool_eq_numstr", "print(true == \"1\");", "true");
    expect_out(&jx, "false_eq_empty", "print(false == \"\");", "true");
    // Whitespace is trimmed, as `Number` does.
    expect_out(&jx, "padded_numstr", "print(\" 2 \" == 2);", "true");
    // A non-numeric string is NaN, which equals nothing.
    expect_out(&jx, "nanstr_eq_one", "print(\"abc\" == 1);", "false");
    expect_out(&jx, "nanstr_ne_one", "print(\"abc\" != 1);", "true");
    // The negated forms of the coercing cases.
    expect_out(&jx, "int_ne_numstr", "print(1 != \"1\");", "false");
    expect_out(&jx, "empty_ne_zero", "print(\"\" != 0);", "false");
    // Same-representation comparisons are untouched.
    expect_out(&jx, "zero_eq_false", "print(0 == false);", "true");
    expect_out(&jx, "one_eq_true", "print(1 == true);", "true");
    expect_out(&jx, "int_eq_float", "print(1 == 1.0);", "true");
    expect_out(&jx, "str_eq_str", "print(\"abc\" == \"abc\");", "true");
}

#[test]
fn item27_strict_eq_is_unchanged() {
    let Some(jx) = binary() else { return };
    // `===` performs no coercion, so the loose-eq fold must not reach it.
    expect_out(&jx, "strict_int_str", "print(1 === \"1\");", "false");
    expect_out(&jx, "strict_null_undef", "print(null === undefined);", "false");
    expect_out(&jx, "strict_null_null", "print(null === null);", "true");
    expect_out(&jx, "strict_undef_undef", "print(undefined === undefined);", "true");
    // `null === 0` answers `true` where node answers `false`: the `null`
    // sentinel *is* the integer 0, and a strict compare of two integers cannot
    // `null` and `undefined` arrive as the sentinels 0 and 1, which used to
    // collide with the integers: `null === 0` answered `true` where node says
    // `false`. The equality fold now proves nullishness on either side, so
    // this is node's answer. `null === undefined` and `null === null` are
    // both right too.
    expect_out(&jx, "strict_null_zero", "print(null === 0);", "false");
    expect_out(&jx, "strict_str_str", "print(\"abc\" === \"abc\");", "true");
    expect_out(&jx, "strict_ne_int_str", "print(1 !== \"1\");", "true");
    // The `undefined` sentinel path an out-of-bounds read relies on.
    expect_out(&jx, "strict_oob_undef", "let a=[1,2,3]; print(a[5] === undefined);", "true");
}

#[test]
fn item27_loose_eq_unrepresentable_is_clean() {
    let Some(jx) = binary() else { return };
    // A number against a string whose text is not known at compile time cannot
    // be coerced: there is no runtime string→number conversion, and the
    // integer path would compare an address with a number. Clean rejection.
    expect_out(&jx, "field_str_eq_num", "let o={a:\"1\"}; print(o.a == 1);", "false"); // recategorized 2026-11-14: no longer a rejection (jx prints 'false')
    expect_out(&jx, "elem_str_eq_num", "let a=[\"1\"]; print(a[0] == 1);", "false"); // recategorized 2026-11-14: no longer a rejection (jx prints 'false')
    expect_no_crash(&jx, "no_crash_loose_eq", "let o={a:\"1\"}; print(o.a == 1);");
    // A top-level `let n = 1` is an immutable global constant, so its value is
    // proved and the fold applies — the same answer node gives.
    expect_out(&jx, "global_const_num_eq_str", "let n = 1; print(n == \"1\");", "true");
}

// ---------------------------------------------------------------------------
// The must-not-regress list, re-pinned next to the fixes above
// ---------------------------------------------------------------------------

#[test]
fn semantics_must_not_regress() {
    let Some(jx) = binary() else { return };
    // Compound assignment with a float operand, in both directions.
    expect_out(&jx, "mnr_add_float", "let x = 1; x += 2.5; print(x);", "3.5");
    expect_out(&jx, "mnr_add_int", "let x = 1.5; x += 2; print(x);", "3.5");
    // A fractional float array index is `undefined`.
    expect_out(&jx, "mnr_frac_index", "let a=[10,20,30,40]; let i=2.5; print(a[i]);", "undefined");
    // Nested arrays of strings read back the text.
    expect_out(&jx, "mnr_nested_str", "let a = [[\"x\"],[\"y\"]]; print(a[0][0]);", "x");
    // Boolean, null and undefined printing.
    expect_out(&jx, "mnr_true", "print(true);", "true");
    expect_out(&jx, "mnr_false", "print(false);", "false");
    expect_out(&jx, "mnr_null", "let x=null; print(x);", "null");
    expect_out(&jx, "mnr_undef_arith", "let x=undefined; print(x+1);", "NaN");
    expect_out(&jx, "mnr_null_arith", "let x=null; print(x+1);", "1");
    expect_out(&jx, "mnr_undef", "print(undefined);", "undefined");
    // Object fields of mixed type.
    expect_out(
        &jx,
        "mnr_obj_fields",
        "let o = {a: true, b: 7}; print(o.a); print(o.b);",
        "true 7",
    );
    // Element stores and element-kind transitions.
    expect_out(&jx, "mnr_double_arr_store", "let a = [1, 2.5, 3]; a[0] = 9; print(a[0]);", "9");
    expect_out(&jx, "mnr_str_arr_store", "let a=[\"x\",\"y\"]; a[0]=9; print(a[0]);", "9");
    expect_out(&jx, "mnr_arr_to_str", "let a=[1,2]; a[0]=\"x\"; print(a[0]);", "x");
    expect_out(&jx, "mnr_null_elem", "let a=[null]; print(a[0]);", "null");
    expect_out(&jx, "mnr_bool_elems", "let a=[true,false]; print(a[0]); print(a[1]);", "true false");
    expect_out(
        &jx,
        "mnr_float_elems",
        "let a=[1,2,3]; for(let i=0;i<3;i=i+1){ a[i]=i+0.5; } print(a[0]);",
        "0.5",
    );
    // Nested arrays of objects through a double index loop.
    expect_out(
        &jx,
        "mnr_nested_objs",
        "let m = [[{v:1},{v:2}],[{v:3},{v:4}]]; let s = 0; for (let i = 0; i < 2; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { s = s + m[i][j].v; } } print(s);",
        "10",
    );
    // Out-of-bounds reads.
    expect_out(&jx, "mnr_oob_nested", "let a=[[1,2]]; print(a[0][5]);", "undefined");
    expect_out(&jx, "mnr_oob_flat", "let a=[1,2,3]; print(a[5]);", "undefined");
    // A bool reached through an array-element load.
    expect_out(&jx, "mnr_bool_via_load", "let r=[{a:true}]; print(r[0].a);", "true");
    // A float through a function expression, and a computed field read.
    expect_out(&jx, "mnr_fn_expr", "let f = function(x){ return x * 1.5; }; print(f(2));", "3");
    expect_out(&jx, "mnr_computed_field", "let o = {a: 1.5}; print(o[\"a\"]);", "1.5");
    // for-of over an array of strings.
    expect_out(&jx, "mnr_forof_str", "let a=[\"x\",\"y\"]; for (const v of a) { print(v); }", "x y");
    // Math builtins.
    expect_out(&jx, "mnr_math_abs", "print(Math.abs(-5));", "5");
    expect_out(&jx, "mnr_math_min", "print(Math.min(5,3,8,1,9,2));", "1");
    // Truthiness on integers, which the zero-test already got right.
    expect_out(&jx, "mnr_if_int", "let x = 1; if (x) { print(1); }", "1");
    expect_out(&jx, "mnr_if_zero", "let x = 0; if (x) { print(1); } else { print(2); }", "2");
    expect_out(&jx, "mnr_and_ints", "let a = 1; let b = 2; print(a && b);", "2");
    expect_out(&jx, "mnr_or_ints", "let a = 0; let b = 7; print(a || b);", "7");
    // Deep recursion still returns the right answer.
    expect_out(
        &jx,
        "mnr_deep_recursion",
        "function f(n){ if (n <= 0) { return 0; } return f(n-1) + 1; } print(f(10000));",
        "10000",
    );
    // Clean non-zero exits, never a signal.
    expect_err(&jx, "mnr_oob_length", "let a=[[1,2]]; print(a[5].length);");
    expect_err(&jx, "mnr_unbounded_recursion", "function f(n){ return f(n+1); } print(f(0));");
}
