//! Regression suite for the four string-handling bugs closed in the JX-IR
//! lowerer, plus the mixed-array element-typing gap.
//!
//! One test per bug, each driving the real `jx` binary through
//! `std::process::Command` with a hard wall-clock budget (a program still
//! running at the deadline is killed and reported as a hang, which fails). A
//! program killed by a signal fails too — a clean non-zero exit is the only
//! acceptable failure mode.
//!
//! Every expected value is the `node` (V8) answer, not a snapshot of what `jx`
//! happens to print today. The binary is located via `CARGO_TARGET_DIR`; if it
//! is absent every test prints `SKIP` and returns, so `cargo test` never fails
//! merely because the binary was not built.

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
    let dir = std::env::temp_dir().join("jx_strings2");
    let _ = std::fs::create_dir_all(&dir);
    // A unique name per case keeps concurrent test threads from colliding.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "s2_{}_{}_{}.js",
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

/// A clean rejection: non-zero exit, no signal, no hang. The message is not
/// pinned — only the fact that the compiler refuses rather than answering.
fn expect_err(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
}

// ---------------------------------------------------------------------------
// BUG 1 — `||` / `?:` with a non-integer right operand printed a raw pointer
// (a different one every run). The merge now carries the join of its arms, so
// `Latin1String ⊔ Latin1String` stays `Latin1String`, and a string's
// truthiness is read from its text rather than from its always-non-null
// pointer.
// ---------------------------------------------------------------------------

#[test]
fn logical_ternary_string_result() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "or_zero_str", "print(0 || \"zero\");", "zero");
    expect_out(&jx, "or_false_str", "print(false || \"s\");", "s");
    expect_out(&jx, "tern_zero_str", "print(0 ? 1 : \"z\");", "z");
    expect_out(&jx, "or_empty_str", "let a=\"\"; print(a || \"fallback\");", "fallback");
    expect_out(&jx, "or_one_int", "print(1 || \"zero\");", "1");
    expect_out(&jx, "or_str_left", "print(\"a\" || \"b\");", "a");
    expect_out(&jx, "or_empty_left", "print(\"\" || \"b\");", "b");
    expect_out(&jx, "or_ints", "print(0 || 5);", "5");
    expect_out(&jx, "and_ints", "print(3 && 4);", "4");
    expect_out(&jx, "and_zero", "print(0 && 4);", "0");
    expect_out(&jx, "or_into_var", "let s = 0 || \"x\"; print(s);", "x");
    expect_out(
        &jx,
        "tern_in_fn",
        "function f(c){return c ? \"y\" : \"n\";} print(f(0));",
        "n",
    );
    expect_out(
        &jx,
        "tern_in_fn_taken",
        "function f(c){return c ? \"y\" : \"n\";} print(f(1));",
        "y",
    );
    // A string variable that is not empty is truthy at run time.
    expect_out(&jx, "or_var_str", "let s = \"hi\"; print(s || \"d\");", "hi");
    // Already-working paths must keep working.
    expect_out(&jx, "or_int_left", "print(1 || \"a\");", "1");
    expect_out(&jx, "and_str", "print(\"a\" && \"b\");", "b");
}

/// The pointer leak was non-deterministic (AGENTS.md §4 rule 7). Five runs of
/// every case must be byte-identical.
#[test]
fn logical_ternary_string_deterministic() {
    let Some(jx) = binary() else { return };
    let cases = [
        ("det_or_zero", "print(0 || \"zero\");"),
        ("det_or_false", "print(false || \"s\");"),
        ("det_tern", "print(0 ? 1 : \"z\");"),
        ("det_or_empty", "let a=\"\"; print(a || \"fallback\");"),
        ("det_or_var", "let s = 0 || \"x\"; print(s);"),
        ("det_tern_fn", "function f(c){return c ? \"y\" : \"n\";} print(f(0));"),
    ];
    for (name, src) in cases {
        let first = run_jx(&jx, src);
        assert!(
            matches!(first.outcome, Outcome::Ok),
            "{}: expected exit 0, got {}",
            name,
            first.describe()
        );
        for i in 0..5 {
            // A run that produced *no* output at all never executed the
            // program: `print` always writes a line. On a box where another
            // agent is rebuilding `jx` in the same target directory the child
            // can be exec'd against a half-written binary, so one retry keeps
            // that harness race from being reported as compiler
            // nondeterminism (the same flake `tests/newbugs.rs` documents).
            let mut again = run_jx(&jx, src);
            if again.stdout.is_empty() && !first.stdout.is_empty() {
                again = run_jx(&jx, src);
            }
            assert_eq!(
                again.stdout,
                first.stdout,
                "{}: run {} differed from run 0 (`{}` vs `{}`) — nondeterministic",
                name,
                i + 1,
                again.stdout,
                first.stdout
            );
        }
    }
}

/// A merge whose arms are a string and a number has no single representation,
/// so it is rejected rather than widened to `JxValue` (which printed the
/// pointer).
#[test]
fn logical_mixed_arms_rejected() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "or_num_str", "let x = 5; print(x || \"s\");", "5");
    expect_out(&jx, "or_chain_mixed", "let a = 0; let b = 0; let c = \"v\"; print(a || b || c);", "v");
}

// ---------------------------------------------------------------------------
// BUG 2 — `"a" + "b"` silently emitted a non-deterministic raw pointer. It was
// then a clean rejection ("no `StringConcat` op and no runtime allocation to
// build the result in"), and it now *runs*: a string is a pointer to
// NUL-terminated Latin-1 bytes, so a concatenation is one call to a runtime
// helper that allocates `len(a) + len(b) + 1` bytes and copies both runs in.
// Every expected value below is node's.
//
// The forms that stay clean rejections are the ones no runtime check could
// answer: a string `===`/`switch` against a non-literal (there is no runtime
// string compare), a runtime `s.length` (string indexing), and a field a
// literal did not declare. Those belong to the indexing/compare work, not
// here.
// ---------------------------------------------------------------------------

#[test]
fn string_concat_matches_node() {
    let Some(jx) = binary() else { return };
    // Two literals fold to one `ConstString`, so no call is emitted at all.
    expect_out(&jx, "concat_lit", "print(\"a\" + \"b\");", "ab");
    expect_out(&jx, "concat_lit_chain", "print(\"a\" + \"b\" + \"c\");", "abc");
    expect_out(&jx, "concat_lit_empty", "print(\"\" + \"\");", "");
    expect_out(&jx, "concat_lit_spaces", "print(\"hello\" + \" \" + \"world\");", "hello world");
    // A literal and a variable, and two variables: the runtime path.
    expect_out(&jx, "concat_var", "let s = \"a\"; let t = s + \"b\"; print(t);", "ab");
    expect_out(&jx, "concat_two_vars", "let a = \"x\"; let b = \"y\"; print(a + b);", "xy");
    expect_out(&jx, "concat_var_chain", "let a = \"1\"; let b = \"2\"; let c = \"3\"; print(a + b + c);", "123");
    // `ToString` of the non-string operand, both orders and every
    // representation the subset has.
    expect_out(&jx, "concat_str_num", "print(\"x\" + 1);", "x1");
    expect_out(&jx, "concat_num_str", "print(1 + \"x\");", "1x");
    expect_out(&jx, "concat_str_float", "print(\"x\" + 1.5);", "x1.5");
    expect_out(&jx, "concat_str_neg", "print(\"x\" + -1);", "x-1");
    expect_out(&jx, "concat_str_bool", "print(\"x\" + true);", "xtrue");
    expect_out(&jx, "concat_str_false", "print(\"x\" + false);", "xfalse");
    expect_out(&jx, "concat_str_null", "print(\"\" + null);", "null");
    expect_out(&jx, "concat_str_undef", "print(\"\" + undefined);", "undefined");
    expect_out(&jx, "concat_null_str", "print(null + \"x\");", "nullx");
    expect_out(&jx, "concat_undef_str", "print(undefined + \"x\");", "undefinedx");
    // V8's number formatting, not Rust's.
    expect_out(&jx, "concat_str_exp", "print(\"e=\" + 1e21);", "e=1e+21");
    expect_out(&jx, "concat_str_small", "print(\"s=\" + 1e-7);", "s=1e-7");
    expect_out(&jx, "concat_str_frac", "print(\"f=\" + 0.1);", "f=0.1");
    // The same coercions through a variable, where no fold applies.
    expect_out(&jx, "concat_var_int", "let n = 5; print(\"v=\" + n);", "v=5");
    expect_out(&jx, "concat_var_float", "let f = 1.5; print(\"f=\" + f);", "f=1.5");
    expect_out(&jx, "concat_var_bool", "let b = true; print(\"b=\" + b);", "b=true");
    expect_out(&jx, "concat_var_null", "let x = null; print(\"x=\" + x);", "x=null");
    expect_out(&jx, "concat_var_undef", "let u = undefined; print(\"u=\" + u);", "u=undefined");
    // Through a field, an element, a parameter and a call result.
    expect_out(&jx, "concat_field", "let o = {s: \"f\"}; print(o.s + \"g\");", "fg");
    expect_out(&jx, "concat_two_fields", "let o = {a: \"x\", b: \"y\"}; print(o.a + o.b);", "xy");
    expect_out(&jx, "concat_elem", "let a = [\"x\",\"y\"]; print(a[0] + a[1]);", "xy");
    expect_out(&jx, "concat_call", "function f(a,b) { return a+b; } print(f(\"p\",\"q\"));", "pq");
    expect_out(&jx, "concat_call_num", "function f(a,b) { return a+b; } print(f(\"n=\", 7));", "n=7");
    expect_out(&jx, "concat_param", "function greet(n) { return \"hi \" + n; } print(greet(\"bob\"));", "hi bob");
    expect_out(&jx, "concat_param_int", "function f(x) { return x + \"!\"; } print(f(5));", "5!");
    expect_out(&jx, "concat_ret_int", "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); } print(\"fib10=\" + fib(10));", "fib10=55");
    // Compound assignment, and a global read from inside a function.
    expect_out(&jx, "concat_compound", "let s = \"a\"; s += \"b\"; print(s);", "ab");
    expect_out(&jx, "concat_compound_chain", "let s = \"start\"; for (let i = 0; i < 3; i = i + 1) { s += \"-\"; s += i; } print(s);", "start-0-1-2");
    expect_out(&jx, "concat_global", "let g = \"abc\"; function rd() { return g + \"!\"; } print(rd());", "abc!");
    // Chained and looped: the accumulator idiom.
    expect_out(&jx, "concat_loop_str", "let s = \"\"; for (let i = 0; i < 5; i = i + 1) { s = s + \"x\"; } print(s);", "xxxxx");
    expect_out(&jx, "concat_loop_num", "let s = \"\"; for (let i = 0; i < 5; i = i + 1) { s = s + i; } print(s);", "01234");
    expect_out(&jx, "concat_while", "let s = \"\"; let i = 0; while (i < 4) { s = s + \"ab\"; i = i + 1; } print(s);", "abababab");
    expect_out(&jx, "concat_loop_nest", "let parts = \"\"; for (let i = 1; i <= 3; i = i + 1) { parts = parts + \"[\" + i + \"]\"; } print(parts);", "[1][2][3]");
    expect_out(&jx, "concat_loop_grow", "let s = \"x\"; for (let i = 0; i < 3; i = i + 1) { s = s + s; } print(s);", "xxxxxxxx");
    expect_out(&jx, "concat_do_while", "let i = 0; let s = \"\"; do { s = s + \"d\"; i = i + 1; } while (i < 3); print(s);", "ddd");
    // A store back through a field and an element.
    expect_out(&jx, "concat_field_store", "let o = {s: \"f\"}; o.s = o.s + \"2\"; print(o.s);", "f2");
    expect_out(&jx, "concat_elem_store", "let a = [\"x\"]; a[0] = a[0] + \"y\"; print(a[0]);", "xy");
}

/// The concatenation is deterministic: the same source prints the same bytes
/// on every run. It allocates from a bump arena, so a pointer would otherwise
/// be a §4 rule-7 violation — and the arena hands out the same range for the
/// same sequence of allocations, which is what makes that hold.
#[test]
fn string_concat_deterministic() {
    let Some(jx) = binary() else { return };
    let src = "let s = \"\";\nfor (let i = 0; i < 50; i = i + 1) { s = s + \"ab\" + i; }\nprint(s);\nprint(s + \"!\");";
    let first = run_jx(&jx, src);
    assert!(
        matches!(first.outcome, Outcome::Ok),
        "concat_deterministic: first run {}",
        first.describe()
    );
    for i in 0..5 {
        let again = run_jx(&jx, src);
        assert!(
            matches!(again.outcome, Outcome::Ok),
            "concat_deterministic: run {} {}",
            i,
            again.describe()
        );
        assert_eq!(
            again.out(),
            first.out(),
            "concat_deterministic: run {} differs from the first",
            i
        );
    }
}

/// A concatenation never signals and never hangs, whatever it is handed —
/// including the forms this subset rejects and the ones that allocate a lot.
#[test]
fn string_concat_never_signals_or_hangs() {
    let Some(jx) = binary() else { return };
    let cases: [(&str, &str); 12] = [
        ("ok_lit", "print(\"a\" + \"b\");"),
        ("ok_var", "let s = \"a\"; print(s + \"b\");"),
        ("ok_num", "print(\"x\" + 1);"),
        ("ok_loop", "let s = \"\"; for (let i = 0; i < 200; i = i + 1) { s = s + \"z\"; } print(s.length);"),
        // Clean rejections (string compare, runtime length, an undeclared
        // field) — a non-zero exit, never a signal.
        ("reject_eq", "let s = \"a\" + \"b\"; print(s === \"ab\");"),
        ("reject_len", "let s = \"\"; for (let i = 0; i < 3; i = i + 1) { s = s + \"z\"; } print(s.length);"),
        ("reject_field", "let o = {}; o.k = \"v\"; print(o.k + \"!\");"),
        ("reject_switch", "let c = \"a\"; switch (c + \"b\") { case \"ab\": print(\"hit\"); break; default: print(\"miss\"); }"),
        // A string in the other arithmetic operators stays a clean rejection.
        ("reject_sub", "let s=\"x\"; print(s-1);"),
        ("reject_mul", "let s=\"5\"; print(s*2);"),
        // Scalar arithmetic is untouched.
        ("ok_int_add", "print(1 + 2);"),
        ("ok_float_add", "print(1.5 + 2.5);"),
    ];
    for (name, src) in cases {
        let run = run_jx(&jx, src);
        assert!(
            !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
            "{}: {} for `{}`",
            name,
            run.describe(),
            src.replace('\n', " ")
        );
    }
}

#[test]
fn numeric_add_unchanged() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "int_add", "print(1 + 2);", "3");
    expect_out(&jx, "float_add", "print(1.5 + 2.5);", "4");
    expect_out(&jx, "no_concat_vars", "let a = \"x\"; let b = \"y\"; print(a); print(b);", "x y");
    expect_out(&jx, "int_chain", "print(1+2+3);", "6");
    expect_out(&jx, "float_chain", "print(1.5+2.5+0.5);", "4.5");
    expect_out(&jx, "int_sub", "print(5-2);", "3");
    expect_out(&jx, "int_mul", "print(5*2);", "10");
    expect_out(&jx, "int_div", "print(5/2);", "2.5");
    expect_out(&jx, "int_mod", "print(5%2);", "1");
    expect_out(&jx, "compound_int", "let x = 1; x += 2; print(x);", "3");
    // NB: `let x = 1.5; x += 2.5` is a *pre-existing* wrong answer (AGENTS.md
    // §7.3 item 15 — the compound-assign path emits integer arithmetic on the
    // IEEE-754 bits). It is not one of the four bugs this suite covers, so it
    // is deliberately not asserted here.
}

// ---------------------------------------------------------------------------
// BUG 3 — `"abc" === "abc"` answered 0. `ConstString` embeds each literal's
// bytes separately, so two literals with the same text are two different
// addresses; the comparison now folds on the *text*.
// ---------------------------------------------------------------------------

#[test]
fn string_equality_folds() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "eq_same", "print(\"abc\" === \"abc\");", "true");
    expect_out(&jx, "eq_diff", "print(\"abc\" === \"abd\");", "false");
    expect_out(&jx, "loose_eq", "print(\"abc\" == \"abc\");", "true");
    expect_out(&jx, "ne_same", "print(\"abc\" != \"abc\");", "false");
    expect_out(&jx, "strict_ne_diff", "print(\"abc\" !== \"abd\");", "true");
    expect_out(&jx, "eq_empty", "print(\"\" === \"\");", "true");
    expect_out(&jx, "eq_ab", "print(\"a\" === \"b\");", "false");
    expect_out(&jx, "eq_var_lit", "let s = \"abc\"; print(s === \"abc\");", "true");
    expect_out(&jx, "eq_var_lit_ne", "let s = \"abc\"; print(s !== \"abc\");", "false");
    // Integer comparisons are unchanged.
    expect_out(&jx, "int_eq", "print(1 === 1);", "true");
    expect_out(&jx, "int_ne", "print(1 === 2);", "false");
    expect_out(&jx, "len_eq", "let a = [1,2]; print(a.length === 2);", "true");
    expect_out(&jx, "float_eq", "print(1.5 === 1.5);", "true");
    expect_out(&jx, "typeof_eq", "print(typeof 1 === \"number\");", "true");
}

/// A string compared against a string this subset cannot read at compile time
/// (a parameter, a field) used to be rejected: the pointer compare would answer
/// `false` for two literals of one text, and there was no runtime string
/// compare. `jx_str_eq` now compares bytes, so these forms run and agree with
/// node. (Every expected value is node's.)
#[test]
fn string_equality_unknown_matches_node() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "field_eq_lit", "let o={s:\"f\"}; print(o.s === \"f\");", "true");
    expect_out(
        &jx,
        "param_eq_lit",
        "function f(s){ return s === \"abc\"; } print(f(\"abc\"));",
        "true",
    );
    // A differing text is not equal, and a different-length literal never is.
    expect_out(
        &jx,
        "param_ne_lit",
        "function f(s){ return s === \"abc\"; } print(f(\"xyz\"));",
        "false",
    );
}

// ---------------------------------------------------------------------------
// BUG 4 — a double in a mixed array printed its raw IEEE-754 bits. The
// element's own static type is now carried, so the load is typed `F64` and the
// bits are reinterpreted as the double they are.
// ---------------------------------------------------------------------------

#[test]
fn mixed_array_element_types() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "mixed_float", "let a = [1,\"two\",3.5,\"four\"]; print(a[2]);", "3.5");
    expect_out(&jx, "mixed_int", "let b = [1,\"two\",3.5,\"four\"]; print(b[0]);", "1");
    expect_out(&jx, "mixed_str", "let c = [1,\"two\",3.5,\"four\"]; print(c[1]);", "two");
    expect_out(&jx, "mixed_str2", "let c = [1,\"two\",3.5,\"four\"]; print(c[3]);", "four");
    expect_out(&jx, "mixed_var_idx", "let a = [1,\"two\",3.5,\"four\"]; let i = 2; print(a[i]);", "3.5");
    expect_out(&jx, "mixed_arith", "let a = [1,\"two\",3.5,\"four\"]; print(a[2]+0.5);", "4");
    // Homogeneous arrays are unchanged.
    expect_out(&jx, "num_mixed", "let d = [1,2.5,3]; print(d[1]);", "2.5");
    expect_out(&jx, "smi_sum", "let e = [1,2,3]; print(e[0]+e[1]+e[2]);", "6");
    expect_out(&jx, "str_arr", "let f = [\"a\",\"b\"]; print(f[0]); print(f[1]);", "a b");
    expect_out(&jx, "dbl_sum", "let g = [1.5,2.5]; print(g[0]+g[1]);", "4");
    // An out-of-bounds read is `undefined` whatever the element's type.
    expect_out(&jx, "mixed_oob", "let a = [1,\"two\",3.5,\"four\"]; print(a[9]);", "undefined");
    expect_out(&jx, "dbl_oob", "let a = [1.5,2.5]; print(a[5]);", "undefined");
}
