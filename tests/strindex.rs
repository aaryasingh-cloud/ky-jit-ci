//! Differential pins for runtime string **indexing** (`s[i]`, `s.length`) and
//! **comparison** (`<`/`<=`/`>`/`>=` and `===`/`==`/`!==`/`!=`) on strings whose
//! text is not known at compile time.
//!
//! Both features are reached through the host-helper call path — the same one
//! `jx_str_concat` uses (`Op::Call` whose callee is a `FuncAddr` in the reserved
//! `HOST_HELPER_FID_BASE` range): `jx_str_charat` allocates the i-th character
//! as a 1-char string (or the `undefined` sentinel when out of range),
//! `jx_str_length` is `strlen`, and `jx_str_eq`/`jx_str_cmp` compare bytes. A
//! `s[i]` result is a string pointer or the `undefined` sentinel, so every
//! consumer that would dereference it recognises the sentinel (a real pointer
//! is never `1`) rather than faulting.
//!
//! Every expected value is the `node` (V8) answer, taken by running the
//! identical source under node v22.23.3. The binary is located via
//! `CARGO_TARGET_DIR`; if it is absent every test prints `SKIP` and returns.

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
    let dir = std::env::temp_dir().join("jx_strindex");
    let _ = std::fs::create_dir_all(&dir);
    // A unique name per case keeps concurrent test threads from colliding (the
    // scratch-file race AGENTS.md records).
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "si_{}_{}_{}.js",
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

/// The invariant every case shares: never a signal, never a hang.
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
// Indexing — `s[i]` and `s.length`
// ---------------------------------------------------------------------------

#[test]
fn strindex_literal_index() {
    let Some(jx) = binary() else { return };
    // A compile-time index into a compile-time-known string still folds to the
    // character; an out-of-range or negative index is `undefined`.
    expect_out(&jx, "s0", "let s = \"abcde\"; print(s[0]);", "a");
    expect_out(&jx, "s4", "let s = \"abcde\"; print(s[4]);", "e");
    expect_out(&jx, "s99", "let s = \"abcde\"; print(s[99]);", "undefined");
    expect_out(&jx, "sneg", "let s = \"abcde\"; print(s[-1]);", "undefined");
    expect_out(&jx, "lit0", "print(\"xyz\"[0]);", "x");
    expect_out(&jx, "lit_oob", "print(\"xyz\"[9]);", "undefined");
}

#[test]
fn strindex_variable_index() {
    let Some(jx) = binary() else { return };
    // A runtime index is the gap: `s[i]` with a variable `i` answers the
    // character when in range and `undefined` when out of range.
    expect_out(&jx, "var_in", "let s = \"hello\"; let i = 1; print(s[i]);", "e");
    expect_out(&jx, "var_in0", "let s = \"hello\"; let i = 0; print(s[i]);", "h");
    expect_out(&jx, "var_oob", "let s = \"hello\"; let i = 99; print(s[i]);", "undefined");
    // A string whose text is not compile-time-known (a parameter).
    expect_out(&jx, "param", "function at(s, i) { return s[i]; } print(at(\"world\", 2));", "r");
    expect_out(&jx, "param_oob", "function at(s, i) { return s[i]; } print(at(\"world\", 9));", "undefined");
}

#[test]
fn strindex_length() {
    let Some(jx) = binary() else { return };
    // `s.length` is the character count; a runtime string's length is a
    // `strlen` helper call.
    expect_out(&jx, "len_lit", "let s = \"abcde\"; print(s.length);", "5");
    expect_out(&jx, "len_minus1", "let s = \"abcde\"; print(s.length - 1);", "4");
    expect_out(&jx, "len_param", "function len(s) { return s.length; } print(len(\"hello\"));", "5");
    expect_out(&jx, "len_empty", "let s = \"\"; print(s.length);", "0");
}

#[test]
fn strindex_in_a_loop() {
    let Some(jx) = binary() else { return };
    // The character in a loop: iterate a string by index, and count matches.
    expect_out(
        &jx,
        "walk",
        "let s = \"abcdef\"; let out = \"\"; for (let i = 0; i < s.length; i = i + 1) { out = out + s[i]; } print(out);",
        "abcdef",
    );
    expect_out(
        &jx,
        "count",
        "let s = \"hello\"; let c = 0; for (let i = 0; i < s.length; i = i + 1) { if (s[i] === \"l\") { c = c + 1; } } print(c);",
        "2",
    );
    // The character in a condition (truthiness): a 1-char string is truthy, an
    // out-of-range read is `undefined` (falsy).
    expect_out(
        &jx,
        "cond",
        "let s = \"aba\"; let c = 0; for (let i = 0; i < s.length; i = i + 1) { if (s[i]) { c = c + 1; } } print(c);",
        "3",
    );
}

#[test]
fn strindex_concat_and_readback() {
    let Some(jx) = binary() else { return };
    // A `s[i]` result concatenates as its character (or `undefined` when out of
    // range, matching node's coercion), and reads back from a field/element.
    expect_out(
        &jx,
        "concat_in",
        "function at(s, i) { return s[i]; } print(at(\"hi\", 0) + \"!\");",
        "h!",
    );
    expect_out(
        &jx,
        "concat_oob",
        "function at(s, i) { return s[i]; } print(at(\"hi\", 9) + \"!\");",
        "undefined!",
    );
    expect_out(
        &jx,
        "field_read",
        "function at(s, i) { return s[i]; } let o = { a: at(\"hi\", 0), b: at(\"hi\", 9) }; print(o.a); print(o.b);",
        "h undefined",
    );
}

// ---------------------------------------------------------------------------
// Comparison — `<`/`<=`/`>`/`>=` and `===`/`==`/`!==`/`!=` on runtime strings
// ---------------------------------------------------------------------------

#[test]
fn strcmp_relational() {
    let Some(jx) = binary() else { return };
    // Lexicographic ordering of two strings whose text is not compile-time
    // known (parameters). For Latin-1, byte order is JS's code-unit order.
    expect_out(&jx, "lt_true", "function lt(a, b) { return a < b; } print(lt(\"a\", \"b\"));", "true");
    expect_out(&jx, "lt_false", "function lt(a, b) { return a < b; } print(lt(\"b\", \"a\"));", "false");
    expect_out(&jx, "le_eq", "function le(a, b) { return a <= b; } print(le(\"a\", \"a\"));", "true");
    expect_out(&jx, "gt_true", "function gt(a, b) { return a > b; } print(gt(\"b\", \"a\"));", "true");
    expect_out(&jx, "ge_eq", "function ge(a, b) { return a >= b; } print(ge(\"a\", \"a\"));", "true");
    // Prefix and different-length: a shorter string that is a prefix sorts
    // first.
    expect_out(&jx, "prefix_lt", "function lt(a, b) { return a < b; } print(lt(\"ab\", \"abc\"));", "true");
    expect_out(&jx, "prefix_gt", "function lt(a, b) { return a < b; } print(lt(\"abc\", \"ab\"));", "false");
    expect_out(&jx, "differ", "function lt(a, b) { return a < b; } print(lt(\"abc\", \"abd\"));", "true");
}

#[test]
fn strcmp_equality() {
    let Some(jx) = binary() else { return };
    // Value equality of two strings whose text is not compile-time known.
    expect_out(&jx, "eq_same", "function eq(a, b) { return a === b; } print(eq(\"abc\", \"abc\"));", "true");
    expect_out(&jx, "eq_diff", "function eq(a, b) { return a === b; } print(eq(\"abc\", \"abd\"));", "false");
    expect_out(&jx, "loose_same", "function eq(a, b) { return a == b; } print(eq(\"abc\", \"abc\"));", "true");
    expect_out(&jx, "ne_diff", "function ne(a, b) { return a !== b; } print(ne(\"abc\", \"abd\"));", "true");
    expect_out(&jx, "ne_same", "function ne(a, b) { return a !== b; } print(ne(\"abc\", \"abc\"));", "false");
    // Different length is never equal.
    expect_out(&jx, "eq_len", "function eq(a, b) { return a === b; } print(eq(\"ab\", \"abc\"));", "false");
}

#[test]
fn strcmp_vs_literal() {
    let Some(jx) = binary() else { return };
    // A runtime string against a compile-time literal.
    expect_out(&jx, "vs_lit_lt", "function c(s) { return s < \"c\"; } print(c(\"b\"));", "true");
    expect_out(&jx, "vs_lit_gt", "function c(s) { return s < \"c\"; } print(c(\"d\"));", "false");
    expect_out(&jx, "vs_lit_eq", "function c(s) { return s === \"abc\"; } print(c(\"abc\"));", "true");
    expect_out(&jx, "vs_lit_ne", "function c(s) { return s === \"abc\"; } print(c(\"xyz\"));", "false");
    // A field load against a literal.
    expect_out(&jx, "field_vs_lit", "let o = { a: \"x\", b: \"y\" }; print(o.a < o.b);", "true");
}

#[test]
fn strcmp_charat_operand() {
    let Some(jx) = binary() else { return };
    // A `s[i]` result compared with a literal: the character when in range,
    // and `undefined` (every ordering comparison false, equality only against
    // another `undefined`) when out of range.
    expect_out(&jx, "charat_eq", "let w = \"hello\"; let i = 1; print(w[i] === \"e\");", "true");
    expect_out(&jx, "charat_ne", "let w = \"hello\"; let i = 1; print(w[i] === \"x\");", "false");
    expect_out(&jx, "charat_lt", "function at(s, i) { return s[i]; } print(at(\"abc\", 0) < \"b\");", "true");
    expect_out(&jx, "charat_oob_lt", "function at(s, i) { return s[i]; } print(at(\"abc\", 99) < \"b\");", "false");
    expect_out(&jx, "charat_oob_le", "function at(s, i) { return s[i]; } print(at(\"abc\", 99) <= \"b\");", "false");
    expect_out(&jx, "charat_oob_ge", "function at(s, i) { return s[i]; } print(at(\"abc\", 99) >= \"b\");", "false");
    expect_out(&jx, "charat_undef", "print(\"abc\"[99] === undefined);", "true");
    expect_out(&jx, "charat_notundef", "print(\"abc\"[0] === undefined);", "false");
}

// ---------------------------------------------------------------------------
// Determinism (§4 rule 7) and the never-signal invariant
// ---------------------------------------------------------------------------

#[test]
fn strindex_deterministic() {
    let Some(jx) = binary() else { return };
    // A raw pointer leaked to stdout would differ run to run; every form here
    // must be byte-identical across five runs.
    let cases = [
        ("det_index", "function at(s,i){return s[i];} print(at(\"hello\",1)); print(at(\"hello\",9));"),
        ("det_len", "function len(s){return s.length;} print(len(\"world\"));"),
        ("det_cmp", "function lt(a,b){return a<b;} print(lt(\"b\",\"a\")); print(lt(\"a\",\"b\"));"),
        ("det_loop", "let s=\"abc\"; let o=\"\"; for(let i=0;i<s.length;i=i+1){o=o+s[i];} print(o);"),
    ];
    for (name, src) in cases {
        let first = run_jx(&jx, src);
        assert!(
            matches!(first.outcome, Outcome::Ok),
            "{}: expected exit 0, got {}",
            name,
            first.describe()
        );
        for _ in 0..4 {
            let again = run_jx(&jx, src);
            assert_eq!(
                again.stdout, first.stdout,
                "{}: nondeterministic stdout",
                name
            );
        }
    }
}

#[test]
fn strindex_never_signals_or_hangs() {
    let Some(jx) = binary() else { return };
    // A sweep over the shapes that touch the sentinel: an out-of-range index
    // concatenated, indexed again, measured, stored, and compared. None may
    // signal or hang; a clean rejection is acceptable where node would throw.
    let cases = [
        ("oob_concat", "function at(s,i){return s[i];} print(at(\"abc\",9) + \"x\");"),
        ("oob_nested", "function at(s,i){return s[i];} print(at(\"abc\",9)[0]);"),
        ("oob_len", "function at(s,i){return s[i];} print(at(\"abc\",9).length);"),
        ("oob_field", "function at(s,i){return s[i];} let o={a:at(\"abc\",9)}; print(o.a);"),
        ("oob_arr", "function at(s,i){return s[i];} let a=[at(\"abc\",9)]; print(a[0]);"),
        ("oob_eq", "function at(s,i){return s[i];} print(at(\"abc\",9) === undefined);"),
        ("cmp_param", "function f(s,t){return s<t;} print(f(\"a\",\"b\"));"),
    ];
    for (name, src) in cases {
        expect_no_crash(&jx, name, src);
    }
}
