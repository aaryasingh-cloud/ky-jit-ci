//! Differential suite for string **concatenation** — `s1 + s2` on strings.
//!
//! Every case is run through the real `jx` binary *and* through `node`
//! (v22.23.3, the oracle) on the identical source, and the two are compared.
//! That is the point: an expected value copied out of `jx`'s own output would
//! pin whatever the compiler happens to do today, including a wrong answer.
//! Where node and jx cannot agree because the feature is out of scope (string
//! `===`, runtime `s.length`, an undeclared field), the case is pinned as a
//! *clean rejection* instead — a non-zero exit with no signal and no hang.
//!
//! The representation this exercises: a string is a pointer to NUL-terminated
//! Latin-1 bytes, so a concatenation is one call to a runtime helper that
//! allocates `len(a) + len(b) + 1` bytes and copies both runs in. The result
//! is typed `Latin1String`, so `print` writes its bytes, a field or element
//! slot keeps its pointer, and a further `+` chains.
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built. `node` is located the same way, and a missing `node`
//! skips the differential half rather than guessing.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(20);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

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
            Outcome::Hang => "HANG: still running after 20s".to_string(),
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

/// `node` on the PATH, which is the oracle every expected value comes from.
fn find_node() -> Option<PathBuf> {
    for d in std::env::var("PATH").unwrap_or_default().split(':') {
        if d.is_empty() {
            continue;
        }
        let p = PathBuf::from(d).join("node");
        if p.is_file() {
            return Some(p);
        }
    }
    None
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

/// Compile and run `src` with `jx`, writing it to a scratch file first.
///
/// A unique name per *call* keeps concurrent test threads from colliding: the
/// source hash alone is not enough, because two cases whose source is the same
/// hash to the same path and one thread's `remove_file` would delete the file
/// out from under the other's child (the documented `/tmp/jx_*` harness race).
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_strconcat");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "c_{}_{}_{}.js",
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

/// Run `src` with node, prepending the `print` shim node does not have.
fn run_node(node: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_strconcat");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "n_{}_{}_{}.js",
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ));
    let shimmed = format!("var print=console.log;\n{}", src);
    if std::fs::write(&path, shimmed).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let run = spawn(node, &path);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(bin: &Path, path: &Path) -> Run {
    let mut cmd = Command::new(bin);
    cmd.arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn: {}", e),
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

fn binaries() -> Option<(PathBuf, PathBuf)> {
    let jx = find_binary();
    if jx.is_none() {
        println!("SKIP: jx binary not found");
    }
    let node = find_node();
    if node.is_none() {
        println!("SKIP: node binary not found");
    }
    match (jx, node) {
        (Some(j), Some(n)) => Some((j, n)),
        _ => None,
    }
}

/// `jx` and node must agree exactly: same stdout, and both exit 0.
fn agree(jx: &Path, node: &Path, name: &str, src: &str) {
    let j = run_jx(jx, src);
    let n = run_node(node, src);
    assert!(
        matches!(j.outcome, Outcome::Ok),
        "{}: jx did not exit 0 — {}\n     src : {}",
        name,
        j.describe(),
        src.replace('\n', " ")
    );
    assert!(
        matches!(n.outcome, Outcome::Ok),
        "{}: node did not exit 0 — {}\n     src : {}",
        name,
        n.describe(),
        src.replace('\n', " ")
    );
    assert_eq!(
        j.out(),
        n.out(),
        "{}: jx and node disagree\n     src : {}",
        name,
        src.replace('\n', " ")
    );
}

/// `jx` must reject cleanly — non-zero exit, no signal, no hang — because the
/// form is out of scope (string compare, runtime length, an undeclared field).
/// node runs it, so the disagreement is recorded rather than hidden.
///
/// 2026-12-24: no case in this file needs it any more — every form it used to
/// pin now answers exactly what node answers, so the pins moved to `agree`.
/// The helper stays for the next out-of-scope form; it is not dead code by
/// intent, only by current corpus.
#[allow(dead_code)]
fn reject(jx: &Path, node: &Path, name: &str, src: &str) {
    let j = run_jx(jx, src);
    assert!(
        matches!(j.outcome, Outcome::Err(_)),
        "{}: expected a clean rejection, got {}\n     src : {}",
        name,
        j.describe(),
        src.replace('\n', " ")
    );
    // The oracle runs it; the pin is that jx refuses rather than answering.
    let n = run_node(node, src);
    assert!(
        matches!(n.outcome, Outcome::Ok),
        "{}: node no longer runs this form — the case may be movable to `agree`\n     src : {}",
        name,
        src.replace('\n', " ")
    );
}

// ---------------------------------------------------------------------------
// The corpus
// ---------------------------------------------------------------------------

#[test]
fn concat_literal_pairs_match_node() {
    let Some((jx, node)) = binaries() else { return };
    agree(&jx, &node, "lit_ab", "print(\"a\" + \"b\");");
    agree(&jx, &node, "lit_abc", "print(\"a\" + \"b\" + \"c\");");
    agree(&jx, &node, "lit_five", "print(\"a\" + \"b\" + \"c\" + \"d\" + \"e\");");
    agree(&jx, &node, "lit_empty", "print(\"\" + \"\");");
    agree(&jx, &node, "lit_words", "print(\"hello\" + \" \" + \"world\");");
    agree(&jx, &node, "lit_long", "print(\"the quick brown fox \" + \"jumps over the lazy dog\");");
    agree(&jx, &node, "lit_punct", "print(\"a,b\" + \"c.d\" + \"e!f\");");
    agree(&jx, &node, "lit_quotes", "print(\"it's\" + \" a \\\"test\\\"\");");
    agree(&jx, &node, "lit_tab", "print(\"tab\\there\" + \"\\n\");");
    // A literal and a variable, and two variables.
    agree(&jx, &node, "lit_var", "let s = \"ab\"; print(s + \"cd\");");
    agree(&jx, &node, "var_var", "let a = \"x\"; let b = \"y\"; print(a + b);");
    agree(&jx, &node, "var_chain", "let a = \"1\"; let b = \"2\"; let c = \"3\"; print(a + b + c);");
    agree(&jx, &node, "var_reassign", "let s = \"a\"; s = s + \"b\"; s = s + \"c\"; print(s);");
    agree(&jx, &node, "var_alias", "let s = \"a\"; let t = s; print(t + s);");
}

#[test]
fn concat_coercion_matches_node() {
    let Some((jx, node)) = binaries() else { return };
    // `ToString` of the non-string operand, both orders.
    agree(&jx, &node, "str_int", "print(\"x\" + 1);");
    agree(&jx, &node, "int_str", "print(1 + \"x\");");
    agree(&jx, &node, "str_float", "print(\"x\" + 1.5);");
    agree(&jx, &node, "str_neg_int", "print(\"x\" + -1);");
    agree(&jx, &node, "str_neg_float", "print(\"x\" + -1.5);");
    agree(&jx, &node, "str_true", "print(\"x\" + true);");
    agree(&jx, &node, "str_false", "print(\"x\" + false);");
    agree(&jx, &node, "str_null", "print(\"\" + null);");
    agree(&jx, &node, "str_undef", "print(\"\" + undefined);");
    agree(&jx, &node, "null_str", "print(null + \"x\");");
    agree(&jx, &node, "undef_str", "print(undefined + \"x\");");
    agree(&jx, &node, "true_str", "print(true + \"x\");");
    agree(&jx, &node, "str_zero", "print(\"n=\" + 0);");
    agree(&jx, &node, "str_big", "print(\"big=\" + 123456789);");
    agree(&jx, &node, "str_neg_big", "print(\"big=\" + -123456789);");
    // V8's number formatting, which is not Rust's.
    agree(&jx, &node, "str_frac", "print(\"f=\" + 0.1);");
    agree(&jx, &node, "str_exp_big", "print(\"e=\" + 1e21);");
    agree(&jx, &node, "str_exp_small", "print(\"s=\" + 1e-7);");
    agree(&jx, &node, "str_tiny", "print(\"t=\" + 5e-324);");
    agree(&jx, &node, "str_nan", "print(\"nan=\" + (0.0/0.0));");
    agree(&jx, &node, "str_inf", "print(\"inf=\" + (1.0/0.0));");
    agree(&jx, &node, "str_neg_inf", "print(\"ninf=\" + (-1.0/0.0));");
    agree(&jx, &node, "str_huge", "print(\"h=\" + 1.7976931348623157e308);");
    // The same coercions through a variable, where no fold applies.
    agree(&jx, &node, "var_int", "let n = 5; print(\"v=\" + n);");
    agree(&jx, &node, "var_float", "let f = 1.5; print(\"f=\" + f);");
    agree(&jx, &node, "var_bool", "let b = true; print(\"b=\" + b);");
    agree(&jx, &node, "var_false", "let b = false; print(\"b=\" + b);");
    agree(&jx, &node, "var_null", "let x = null; print(\"x=\" + x);");
    agree(&jx, &node, "var_undef", "let u = undefined; print(\"u=\" + u);");
    agree(&jx, &node, "var_neg", "let n = -7; print(\"v=\" + n);");
    // A computed operand, so no fold and no literal in sight.
    agree(&jx, &node, "computed_int", "let a = 2; let b = 3; print(\"sum=\" + (a + b));");
    agree(&jx, &node, "computed_float", "let a = 1.5; print(\"half=\" + (a * 2));");
    // `1 + 2 + "x"` is `3 + "x"` in JS, not `"12x"`.
    agree(&jx, &node, "num_first", "print(1 + 2 + \"x\");");
    agree(&jx, &node, "str_first", "print(\"x\" + 1 + 2);");
}

#[test]
fn concat_through_values_matches_node() {
    let Some((jx, node)) = binaries() else { return };
    // Object fields — the declared field type is the proof the slot holds a
    // pointer, even though a field load is typed `JxValue`.
    agree(&jx, &node, "field", "let o = {s: \"f\"}; print(o.s + \"g\");");
    agree(&jx, &node, "two_fields", "let o = {a: \"x\", b: \"y\"}; print(o.a + o.b);");
    agree(&jx, &node, "three_fields", "let o = {a: \"1\", b: \"2\", c: \"3\"}; print(o.a + o.b + o.c);");
    agree(&jx, &node, "field_store", "let o = {s: \"f\"}; o.s = o.s + \"2\"; print(o.s);");
    agree(&jx, &node, "field_num", "let o = {n: 5}; print(\"n=\" + o.n);");
    // Array elements.
    agree(&jx, &node, "elem", "let a = [\"x\",\"y\"]; print(a[0] + a[1]);");
    agree(&jx, &node, "elem_var", "let a = [\"p\",\"q\"]; let s = a[0]; print(s + a[1]); print(s);");
    agree(&jx, &node, "elem_store", "let a = [\"x\"]; a[0] = a[0] + \"y\"; print(a[0]);");
    agree(&jx, &node, "elem_nested", "let a = [[\"n\"],[\"m\"]]; print(a[0][0] + a[1][0]);");
    agree(&jx, &node, "elem_int", "let a = [1,2,3]; let s = \"\"; for (let i = 0; i < 3; i = i + 1) { s = s + a[i]; } print(s);");
    // Parameters and call results.
    agree(&jx, &node, "param_str", "function f(a, b) { return a + b; } print(f(\"p\",\"q\"));");
    agree(&jx, &node, "param_num", "function f(a, b) { return a + b; } print(f(\"n=\", 7));");
    agree(&jx, &node, "param_mixed", "function greet(n) { return \"hi \" + n; } print(greet(\"bob\"));");
    agree(&jx, &node, "param_int", "function f(x) { return x + \"!\"; } print(f(5));");
    agree(&jx, &node, "param_two_sites", "function f(x) { return x + \"!\"; } print(f(\"a\")); print(f(\"b\"));");
    agree(&jx, &node, "ret_int", "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); } print(\"fib10=\" + fib(10));");
    agree(&jx, &node, "ret_str", "function f() { return \"r\"; } print(f() + \"!\");");
    agree(&jx, &node, "method", "let o = {f: function() { return \"m\"; }}; print(o.f() + \"!\");");
    agree(&jx, &node, "wrap", "let msg = \"hello\"; function wrap(s) { return \"[\" + s + \"]\"; } print(wrap(msg));");
    // Globals, read from inside a function.
    agree(&jx, &node, "global", "let g = \"glob\"; print(g + \"!\");");
    agree(&jx, &node, "global_in_fn", "let g = \"abc\"; function rd() { return g + \"!\"; } print(rd());");
    // Compound assignment.
    agree(&jx, &node, "compound", "let s = \"a\"; s += \"b\"; print(s);");
    agree(&jx, &node, "compound_chain", "let s = \"start\"; for (let i = 0; i < 3; i = i + 1) { s += \"-\"; s += i; } print(s);");
    agree(&jx, &node, "compound_field", "let o = {s: \"f\"}; o.s += \"g\"; print(o.s);");
    // `push` grows the array, so the element is a real load.
    agree(&jx, &node, "pushed", "let a = []; a.push(\"x\"); print(a[0] + \"y\");");
}

#[test]
fn concat_chained_and_looped_matches_node() {
    let Some((jx, node)) = binaries() else { return };
    agree(&jx, &node, "loop_str", "let s = \"\"; for (let i = 0; i < 5; i = i + 1) { s = s + \"x\"; } print(s);");
    agree(&jx, &node, "loop_num", "let s = \"\"; for (let i = 0; i < 5; i = i + 1) { s = s + i; } print(s);");
    agree(&jx, &node, "while", "let s = \"\"; let i = 0; while (i < 4) { s = s + \"ab\"; i = i + 1; } print(s);");
    agree(&jx, &node, "do_while", "let i = 0; let s = \"\"; do { s = s + \"d\"; i = i + 1; } while (i < 3); print(s);");
    agree(&jx, &node, "nested_parts", "let parts = \"\"; for (let i = 1; i <= 3; i = i + 1) { parts = parts + \"[\" + i + \"]\"; } print(parts);");
    agree(&jx, &node, "doubling", "let s = \"x\"; for (let i = 0; i < 3; i = i + 1) { s = s + s; } print(s);");
    agree(&jx, &node, "bound_var", "let n = 3; let s = \"a\"; for (let i = 0; i < n; i = i + 1) { s = s + \"b\"; } print(s);");
    agree(&jx, &node, "nested_loops", "let s = \"\"; for (let i = 0; i < 3; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { s = s + i + j; } } print(s);");
    agree(&jx, &node, "loop_fn", "function tag(i) { return \"<\" + i + \">\"; } let s = \"\"; for (let i = 0; i < 3; i = i + 1) { s = s + tag(i); } print(s);");
    agree(&jx, &node, "loop_break", "let s = \"\"; for (let i = 0; i < 10; i = i + 1) { if (i === 3) { break; } s = s + i; } print(s);");
    agree(&jx, &node, "loop_continue", "let s = \"\"; for (let i = 0; i < 5; i = i + 1) { if (i % 2 === 0) { continue; } s = s + i; } print(s);");
    agree(&jx, &node, "loop_cond", "let s = \"\"; for (let i = 0; i < 6; i = i + 1) { if (i > 3) { s = s + i; } else { s = s + \"-\"; } } print(s);");
    // A long accumulator, printed rather than measured: a runtime `s.length`
    // is the string-indexing task's, so the *text* is what is compared here.
    // The arena is a bump allocator, so this is also the case that would expose
    // a leak as a wrong answer.
    agree(&jx, &node, "loop_long", "let s = \"\"; for (let i = 0; i < 300; i = i + 1) { s = s + \"ab\"; } print(s);");
    agree(&jx, &node, "loop_grow_quad", "let s = \"a\"; for (let i = 0; i < 10; i = i + 1) { s = s + s; } print(s);");
}

#[test]
fn concat_mixed_representation_forms_answer_node() {
    let Some((jx, node)) = binaries() else { return };
    // These ten programs were pinned as clean rejections while the string
    // representation work was incomplete: a `switch` on a string, an
    // undeclared field, and a merge whose arms are a string and a scalar all
    // had no single representation in the compiled lane. The runtime tag now
    // carries the merge, so every one of them answers exactly what node
    // answers, and the pins are node's answers instead of refusals. (Verified
    // 2026-12-24 against node v22.24.0; the compiled lane and the VM agree.)
    agree(&jx, &node, "switch_concat", "let c = \"a\"; switch (c + \"b\") { case \"ab\": print(\"hit\"); break; default: print(\"miss\"); }");
    // A field the object literal did not declare.
    agree(&jx, &node, "undeclared_field", "let o = {}; o.k = \"v\"; print(o.k + \"!\");");
    // A merge whose arms are a string and a scalar, through `if` and through a
    // loop header.
    agree(&jx, &node, "merge_if_str_int", "let x; if (1) { x = \"s\"; } else { x = 0; } print(x.a);");
    agree(&jx, &node, "merge_if_int_str", "let x; if (1) { x = 0; } else { x = \"s\"; } print(x.a);");
    agree(&jx, &node, "merge_loop_float", "let s = -1.5; for (let i = 0; i < 3; i = i + 1) { s = s + \"bb\"; } print(s);");
    agree(&jx, &node, "merge_loop_int", "let s = 0; for (let i = 0; i < 3; i = i + 1) { s = s + \"a\"; } print(s);");
    agree(&jx, &node, "merge_loop_bool", "let s = false; for (let i = 0; i < 5; i = i + 1) { s = s + \"tab\"; } print(s);");
    agree(&jx, &node, "merge_loop_rev", "let s = \"a\"; for (let i = 0; i < 3; i = i + 1) { s = 5; } print(s);");
    // A function boundary that mixes a string and a scalar.
    agree(&jx, &node, "boundary_mix", "function f(a, b) { return a + b; } print(f(1.5, 2)); print(f(\"a\",\"b\"));");
    agree(&jx, &node, "boundary_param", "function g(v) { return v; } let y = g(1); let z = g(\"x\"); print(y); print(z);");
}

/// A standalone `-o` build cannot call the host helper: the ELF writer
/// relocates only the eight runtime symbols it knows about, and a string
/// concatenation calls a ninth. Emitting it anyway would produce a binary that
/// jumps to an address it does not contain — a SIGSEGV — so the driver rejects
/// the program instead. The in-memory path is unaffected.
#[test]
fn concat_standalone_build_is_a_clean_rejection() {
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found");
        return;
    };
    let dir = std::env::temp_dir().join("jx_strconcat");
    let _ = std::fs::create_dir_all(&dir);
    // A pair of literals folds to one `ConstString` and emits no call, so it
    // still builds; a runtime concatenation does not.
    for (name, src, want_ok) in [
        ("folded", "print(\"a\" + \"b\");", true),
        ("runtime", "let s = \"a\";\nprint(s + \"b\");", false),
    ] {
        let path = dir.join(format!("sa_{}.js", name));
        if std::fs::write(&path, src).is_err() {
            continue;
        }
        let out = dir.join(format!("sa_{}.bin", name));
        let run = std::process::Command::new(&jx)
            .arg("-o")
            .arg(&out)
            .arg(&path)
            .output();
        let _ = std::fs::remove_file(&path);
        let Ok(out_run) = run else {
            println!("SKIP: could not spawn jx -o");
            return;
        };
        if want_ok {
            assert!(
                out_run.status.success(),
                "{}: `-o` should have built the folded form, got {}",
                name,
                String::from_utf8_lossy(&out_run.stderr).trim()
            );
            // The emitted binary must print what the in-memory path prints.
            let emitted = std::process::Command::new(&out).output();
            let _ = std::fs::remove_file(&out);
            if let Ok(e) = emitted {
                assert_eq!(
                    String::from_utf8_lossy(&e.stdout).trim(),
                    "ab",
                    "{}: standalone binary printed the wrong thing",
                    name
                );
            }
        } else {
            assert!(
                !out_run.status.success(),
                "{}: `-o` should have rejected a runtime concatenation",
                name
            );
            assert!(
                String::from_utf8_lossy(&out_run.stderr).contains("standalone"),
                "{}: the rejection should name the standalone build, got `{}`",
                name,
                String::from_utf8_lossy(&out_run.stderr).trim()
            );
            let _ = std::fs::remove_file(&out);
        }
    }
}

#[test]
fn concat_arithmetic_untouched() {
    let Some((jx, node)) = binaries() else { return };
    // Integer and float addition are unaffected by the concatenation path.
    agree(&jx, &node, "int_add", "print(1 + 2);");
    agree(&jx, &node, "float_add", "print(1.5 + 2.5);");
    agree(&jx, &node, "mixed_add", "print(1 + 2.5);");
    agree(&jx, &node, "int_chain", "print(1 + 2 + 3);");
    agree(&jx, &node, "float_chain", "print(1.5 + 2.5 + 3.5);");
    agree(&jx, &node, "int_var", "let a = 3; let b = 4; print(a + b);");
    agree(&jx, &node, "float_var", "let a = 1.5; let b = 2.5; print(a + b);");
    agree(&jx, &node, "fn_add", "function add(a,b){return a+b;} print(add(3,4));");
    agree(&jx, &node, "loop_sum", "let s = 0; for (let i = 1; i <= 10; i = i + 1) { s = s + i; } print(s);");
    agree(&jx, &node, "loop_fsum", "let s = 0.0; for (let i = 0; i < 5; i = i + 1) { s = s + 0.5; } print(s);");
    // A string in the other arithmetic operators converts with ToNumber, as in
    // node: `"x" - 1` is NaN and `"5" * 2` is 10. (2026-12-24: the runtime
    // string→number conversion exists, so these are pinned to node's answers
    // instead of the old clean-rejection pins, which recorded a missing
    // coercion rather than a language rule.)
    agree(&jx, &node, "str_sub", "let s=\"x\"; print(s-1);");
    agree(&jx, &node, "str_mul", "let s=\"5\"; print(s*2);");
    // An array or object operand concatenates through ToPrimitive, exactly as
    // node does (`[1,2] + 1` is "1,21"; `{a:1} + 1` is "[object Object]1").
    // 2026-12-24: the compiled lane answers these now, so the old clean-reject
    // pins are replaced by node's answers.
    agree(&jx, &node, "arr_add", "let a=[[1,2],[3,4]]; print(a[0]+1);");
    agree(&jx, &node, "obj_add", "let o={a:1}; print(o+1);");
}

/// The five benchmark kernels' checksums must not move: concatenation shares
/// the lowering's `+` path, so a mistake there would show up here first.
#[test]
fn concat_kernel_checksums_unchanged() {
    let jx = match find_binary() {
        Some(b) => b,
        None => {
            println!("SKIP: jx binary not found");
            return;
        }
    };
    let kernels: [(&str, &str); 5] = [
        ("fib", "832040"),
        ("mandelbrot", "97350000"),
        ("spectral", "0"),
        ("fannkuch", "-29539"),
        ("nbody", "-5902"),
    ];
    // The ports live in `bench/jx/` next to the crate root.
    let root = std::env::var("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    for (name, want) in kernels {
        let path = root.join("bench").join("jx").join(format!("{}.js", name));
        if !path.is_file() {
            println!("SKIP: {} not found at {}", name, path.display());
            continue;
        }
        let run = spawn(&jx, &path);
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "kernel {}: {}",
            name,
            run.describe()
        );
        assert_eq!(
            run.out().trim(),
            want,
            "kernel {}: checksum moved",
            name
        );
    }
}

/// A concatenation is deterministic: the same source prints the same bytes on
/// every run. It allocates from a bump arena, so a pointer would otherwise be
/// a §4 rule-7 violation — and the arena hands out the same range for the same
/// sequence of allocations, which is what makes that hold.
#[test]
fn concat_deterministic() {
    let jx = match find_binary() {
        Some(b) => b,
        None => {
            println!("SKIP: jx binary not found");
            return;
        }
    };
    let cases: [(&str, &str); 6] = [
        ("lit", "print(\"a\" + \"b\" + \"c\");"),
        ("var", "let s = \"a\"; let t = \"b\"; print(s + t);"),
        ("num", "print(\"x\" + 1 + 2.5 + true + null);"),
        ("loop", "let s = \"\"; for (let i = 0; i < 50; i = i + 1) { s = s + \"ab\" + i; } print(s);"),
        ("field", "let o = {a: \"x\", b: \"y\"}; print(o.a + o.b + o.a);"),
        ("fn", "function f(x) { return \"[\" + x + \"]\"; } let s = \"\"; for (let i = 0; i < 20; i = i + 1) { s = s + f(i); } print(s);"),
    ];
    for (name, src) in cases {
        let first = run_jx(&jx, src);
        assert!(
            matches!(first.outcome, Outcome::Ok),
            "{}: first run {}",
            name,
            first.describe()
        );
        for i in 0..5 {
            let again = run_jx(&jx, src);
            assert!(
                matches!(again.outcome, Outcome::Ok),
                "{}: run {} {}",
                name,
                i,
                again.describe()
            );
            assert_eq!(
                again.out(),
                first.out(),
                "{}: run {} differs from the first",
                name,
                i
            );
        }
    }
}

/// Nothing in this suite's corpus may signal or hang — a clean non-zero exit is
/// the only acceptable failure mode, for the agreeing cases and the rejected
/// ones alike.
#[test]
fn concat_never_signals_or_hangs() {
    let Some((jx, node)) = binaries() else { return };
    let cases: [(&str, &str); 26] = [
        ("lit", "print(\"a\" + \"b\");"),
        ("lit_chain", "print(\"a\" + \"b\" + \"c\");"),
        ("var", "let s = \"a\"; print(s + \"b\");"),
        ("two_vars", "let a = \"x\"; let b = \"y\"; print(a + b);"),
        ("str_int", "print(\"x\" + 1);"),
        ("int_str", "print(1 + \"x\");"),
        ("str_float", "print(\"x\" + 1.5);"),
        ("str_bool", "print(\"x\" + true);"),
        ("str_null", "print(\"\" + null);"),
        ("str_undef", "print(\"\" + undefined);"),
        ("field", "let o = {s: \"f\"}; print(o.s + \"g\");"),
        ("elem", "let a = [\"x\",\"y\"]; print(a[0] + a[1]);"),
        ("param", "function f(a,b) { return a+b; } print(f(\"p\",\"q\"));"),
        ("global", "let g = \"abc\"; function rd() { return g + \"!\"; } print(rd());"),
        ("compound", "let s = \"a\"; s += \"b\"; print(s);"),
        ("loop", "let s = \"\"; for (let i = 0; i < 200; i = i + 1) { s = s + \"z\"; } print(s);"),
        ("loop_grow", "let s = \"a\"; for (let i = 0; i < 14; i = i + 1) { s = s + s; } print(s);"),
        ("nested", "let parts = \"\"; for (let i = 1; i <= 5; i = i + 1) { parts = parts + \"[\" + i + \"]\"; } print(parts);"),
        // Rejections.
        ("reject_eq", "let s = \"a\" + \"b\"; print(s === \"ab\");"),
        ("reject_len", "let s = \"\"; for (let i = 0; i < 3; i = i + 1) { s = s + \"z\"; } print(s.length);"),
        ("reject_field", "let o = {}; o.k = \"v\"; print(o.k + \"!\");"),
        ("reject_switch", "let c = \"a\"; switch (c + \"b\") { case \"ab\": print(\"hit\"); break; default: print(\"miss\"); }"),
        ("reject_sub", "let s=\"x\"; print(s-1);"),
        ("reject_mul", "let s=\"5\"; print(s*2);"),
        ("reject_arr", "let a=[[1,2],[3,4]]; print(a[0]+1);"),
        // Scalar arithmetic, unchanged.
        ("int_add", "print(1 + 2);"),
    ];
    for (name, src) in cases {
        let j = run_jx(&jx, src);
        assert!(
            !matches!(j.outcome, Outcome::Signal(_) | Outcome::Hang),
            "{}: {} for `{}`",
            name,
            j.describe(),
            src.replace('\n', " ")
        );
        // The oracle runs every one of them; a hang there is a harness problem,
        // not a compiler one, but it is worth knowing about.
        let n = run_node(&node, src);
        assert!(
            !matches!(n.outcome, Outcome::Signal(_) | Outcome::Hang),
            "{}: node {} for `{}`",
            name,
            n.describe(),
            src.replace('\n', " ")
        );
    }
}
