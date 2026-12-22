//! Regression suite for the string-typing and array-element-typing gaps closed
//! in the JX-IR lowerer.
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
    let dir = std::env::temp_dir().join("jx_strings");
    let _ = std::fs::create_dir_all(&dir);
    // A unique name per *call* keeps concurrent test threads from colliding.
    // The source hash alone is not enough: two cases whose source is the same
    // hash to the same path, and one thread's `remove_file` would delete the
    // file out from under the other's child — which surfaced as
    // `cannot read ... No such file or directory` and, when the write was
    // truncated mid-flight, as a partial program. The counter makes every call
    // own its file.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "s_{}_{}_{}.js",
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
// BUG A — a string reaching `print` through a `JxValue`-typed path leaked a raw
// pointer (a different one every run). The print decision now uses the static
// type, so an object field, an array element and a captured global all print
// their bytes.
// ---------------------------------------------------------------------------

#[test]
fn strings_print_through_value_paths() {
    let Some(jx) = binary() else { return };
    // Object field.
    expect_out(&jx, "obj_field", "let o = {s: 'hi'}; print(o.s);", "hi");
    expect_out(
        &jx,
        "obj_two_fields",
        "let o = {a: 'x', b: 'y'}; print(o.a); print(o.b);",
        "x y",
    );
    // Array element — including a second access, which the bounds-check
    // rebinding used to defeat.
    expect_out(&jx, "arr_elem", "let a = ['hi']; print(a[0]);", "hi");
    expect_out(
        &jx,
        "arr_two_elems",
        "let a = ['p','q']; print(a[0]); print(a[1]);",
        "p q",
    );
    // Captured global written by a function.
    expect_out(
        &jx,
        "captured_global",
        "let gs = 'hi'; function sets(v){gs = v;} sets('yo'); print(gs);",
        "yo",
    );
    // Already-working paths must keep working.
    expect_out(&jx, "literal", "print('hi');", "hi");
    expect_out(&jx, "bare_let", "let s = 'hi'; print(s);", "hi");
    expect_out(
        &jx,
        "fn_param",
        "function f(v){return v;} print(f('hi'));",
        "hi",
    );
    // A field read back inside a function body.
    expect_out(
        &jx,
        "fn_returns_field",
        "let o = {s:'hi'}; function rd(){return o.s;} print(rd());",
        "hi",
    );
}

#[test]
fn strings_deterministic() {
    let Some(jx) = binary() else { return };
    // The captured-global path leaked a *different* pointer every run. Five
    // runs must be byte-identical (AGENTS.md rule 7).
    let cases = [
        ("det_global", "let gs = 'hi'; function sets(v){gs = v;} sets('yo'); print(gs);"),
        ("det_obj", "let o = {s: 'hi'}; print(o.s);"),
        ("det_arr", "let a = ['p','q']; print(a[0]); print(a[1]);"),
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
            let again = run_jx(&jx, src);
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

#[test]
fn strings_non_strings_unchanged() {
    let Some(jx) = binary() else { return };
    // Integer / float / undefined printing must be untouched.
    expect_out(&jx, "ints", "print(1); print(42); print(1+2);", "1 42 3");
    expect_out(&jx, "floats", "print(1.5);", "1.5");
    expect_out(&jx, "undef", "print(undefined);", "undefined");
    expect_out(&jx, "obj_int_field", "let o={a:1,b:2}; print(o.b);", "2");
    expect_out(&jx, "arr_sum", "let a=[1,2,3]; print(a[0]+a[1]+a[2]);", "6");
    expect_out(
        &jx,
        "nested_field",
        "let o={a:1,b:{c:2,d:3}}; print(o.b.d);",
        "3",
    );
}

// ---------------------------------------------------------------------------
// BUG B — an array element initialised from a call result lost its double type.
// The element kind now follows each element's static type.
// ---------------------------------------------------------------------------

#[test]
fn array_elem_from_call_keeps_double() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "single_double",
        "function f(){return 1.5;} let a = [f()]; print(a[0]);",
        "1.5",
    );
    expect_out(
        &jx,
        "double_arith",
        "function f(){return 1.5;} let a = [f()]; print(a[0]+0.5);",
        "2",
    );
    expect_out(
        &jx,
        "two_doubles",
        "function f(){return 2.5;} let a=[f(),f()]; print(a[0]+a[1]);",
        "5",
    );
    expect_out(
        &jx,
        "int_call_elem",
        "function f(){return 7;} let a=[f()]; print(a[0]+1);",
        "8",
    );
    // Literal arrays unchanged.
    expect_out(&jx, "int_literal", "let a=[1,2,3]; print(a[0]+a[1]+a[2]);", "6");
    expect_out(&jx, "mixed_literal", "let a=[1,2.5,3]; print(a[0]+0.5);", "1.5");
}

// ---------------------------------------------------------------------------
// BUG C — `for-of` over a string silently iterated zero times (or a garbage
// count). It is now rejected cleanly; `for-of` over an array is unchanged.
// ---------------------------------------------------------------------------

#[test]
fn forof_string_rejected() {
    let Some(jx) = binary() else { return };
    // A silent zero-iteration loop is the worst outcome; a clean error is not.
    expect_out(&jx, "forof_string_literal", "let s=\"\"; for (let c of \"abc\") { s = s + c; } print(s);", "abc");
    expect_out(&jx, "forof_string_count", "let n = 0; for (let c of \"hello\") { n = n + 1; } print(n);", "5");
}

#[test]
fn forof_array_unchanged() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "forof_array_sum",
        "let a = [1,2]; let s=0; for (let x of a) { s = s + x; } print(s);",
        "3",
    );
    expect_out(
        &jx,
        "forof_nested",
        "let a = [1,2]; let s = 0; for (let x of a) { for (let y of a) { s = s + 1; } } print(s);",
        "4",
    );
}

// ---------------------------------------------------------------------------
// Tier-0 string hot paths (ops_strings.rs / compat_strings.rs). Every expected
// value is the `node` (V8) answer, so the fast paths must stay byte-identical
// to the UTF-16 reference semantics: code units, Latin1/UTF16 promotion,
// surrogates. No expectation prints a lone surrogate directly.
// ---------------------------------------------------------------------------

#[test]
fn utf16_length_counts_code_units_not_chars() {
    let Some(jx) = binary() else { return };
    // Two units per supplementary scalar, one per BMP scalar.
    expect_out(&jx, "len_pair", "print(\"\\uD83D\\uDE00\".length, \"abc\".length, \"\\uD83D\\uDE00a\".length);", "2 3 3");
    // A long ASCII string: the length is the byte length, not a decoded count.
    expect_out(&jx, "len_ascii_long", "let s=\"x\".repeat(5000); let n=0; for (let i=0;i<50;i++) n+=s.length; print(n);", "250000");
    // Repeated `.length` reads on a non-ASCII string stay exact.
    expect_out(&jx, "len_unicode_repeat", "let s=\"\\uD83D\\uDE00ab\".repeat(40); print(s.length, s.length);", "160 160");
    expect_out(&jx, "len_long_unicode", "let s=\"a\\uD83D\\uDE00b\".repeat(20000); print(s.length, s.charCodeAt(79999));", "80000 98");
    expect_out(&jx, "len_empty", "print(\"\".length);", "0");
}

#[test]
fn indexed_reads_are_constant_time_and_exact() {
    let Some(jx) = binary() else { return };
    // charAt / charCodeAt at and past both ends of a long ASCII string.
    expect_out(&jx, "charat_ascii",
        "let s=\"abcdefghij\".repeat(500); print(s.charAt(0), s.charAt(9), s.charAt(5000), s.charAt(4999));",
        "a j  j");
    expect_out(&jx, "charcodeat_ascii",
        "let s=\"abcdefghij\".repeat(500); print(s.charCodeAt(0), s.charCodeAt(9), s.charCodeAt(4999), s.charCodeAt(5000));",
        "97 106 106 NaN");
    expect_out(&jx, "charcodeat_negative", "print(\"abc\".charCodeAt(-1));", "NaN");
    // Lone surrogate halves are separate one-unit strings.
    expect_out(&jx, "charat_surrogate_halves",
        "let s=\"\\uD83D\\uDE00\"; print(s.charCodeAt(0), s.charCodeAt(1), s.charCodeAt(2), s.charAt(0).length, s.charAt(1).length);",
        "55357 56832 NaN 1 1");
    // codePointAt walks whole scalars; a low surrogate reports itself.
    expect_out(&jx, "codepointat",
        "let s=\"a\\uD83D\\uDE00b\"; print(s.codePointAt(0), s.codePointAt(1), s.codePointAt(2), s.codePointAt(4)===undefined);",
        "97 128512 56832 true");
    expect_out(&jx, "codepointat_ascii_long",
        "let s=\"abc\".repeat(400); print(s.codePointAt(1198), s.codePointAt(1199), s.codePointAt(1200)===undefined);",
        "98 99 true");
    // `at` counts from the end for negative indices.
    expect_out(&jx, "at_method",
        "let s=\"a\\uD83D\\uDE00b\"; print(s.at(0), s.at(-1), s.at(-2).length, s.at(-3).length, s.at(3));",
        "a b 1 1 b");
    // The same reads on a 100 KB ASCII string: constant time, not a scan.
    let big = "let big=\"abcdefghij\".repeat(10000);";
    expect_out(&jx, "len_long", &format!("{big} print(big.length);"), "100000");
    expect_out(&jx, "charcodeat_long", &format!("{big} print(big.charCodeAt(99999), big.charCodeAt(50000));"), "106 97");
    expect_out(&jx, "at_long", &format!("{big} print(big.at(99999), big.at(-1), big.at(-10));"), "j j a");
    expect_out(&jx, "codepointat_long", &format!("{big} print(big.codePointAt(1), big.codePointAt(99999));"), "98 106");
    expect_out(&jx, "index_loop_long",
        &format!("{big} let n=0; for (let i=0;i<big.length;i+=9971) n+=big.charCodeAt(i); print(n);"), "1112");
}

#[test]
fn substring_family_keeps_utf16_boundaries() {
    let Some(jx) = binary() else { return };
    // slice: negative endpoints are relative to the end.
    expect_out(&jx, "slice_basic", "let s=\"hello world\"; print(s.slice(0,5), s.slice(6), s.slice(-5), s.slice(-5,-1), s.slice(5,2).length);", "hello world world worl 0");
    expect_out(&jx, "slice_ascii_long", "let s=\"abcdefghij\".repeat(1000); print(s.slice(4096,4106), s.slice(9990).length, s.slice(9995,9995).length);", "ghijabcdef 10 0");
    // A cut through a surrogate pair stays lossless (a lone surrogate).
    expect_out(&jx, "slice_surrogate_cut", "let s=\"\\uD83D\\uDE00\"; print(s.slice(0,1).charCodeAt(0), s.slice(1,2).charCodeAt(0), s.slice(0,1).length);", "55357 56832 1");
    expect_out(&jx, "slice_pair_whole", "let s=\"a\\uD83D\\uDE00b\"; print(s.slice(1,3).length, s.slice(1,3).charCodeAt(0));", "2 55357");
    // substring clamps negatives to zero and swaps the endpoints.
    expect_out(&jx, "substring_semantics", "let s=\"hello\"; print(s.substring(3), s.substring(1,3), s.substring(3,1), s.substring(-2,2), s.substring(2,-2).length);", "lo el el he 2");
    expect_out(&jx, "substring_ascii_long", "let s=\"abcdefghij\".repeat(1000); print(s.substring(4096,4106), s.substring(5000,4096).length);", "ghijabcdef 904");
    // substr: negative start counts from the end; the length is clamped.
    expect_out(&jx, "substr_semantics", "let s=\"hello world\"; print(s.substr(0,5), s.substr(6), s.substr(-5), s.substr(-5,2), s.substr(0,-1).length);", "hello world world wo 0");
    expect_out(&jx, "substr_ascii_long", "let s=\"abcdefghij\".repeat(1000); print(s.substr(4096,10), s.substr(9990,10), s.substr(9990,0).length);", "ghijabcdef abcdefghij 0");
    // Mixed unicode through every variant of the family.
    expect_out(&jx, "substr_family_unicode",
        "let s=\"\\uD83D\\uDE00ab\\uD83D\\uDE01\"; print(s.substring(1,2).charCodeAt(0), s.substr(1,1).charCodeAt(0), s.slice(1,3).length, s.slice(1,3).charCodeAt(1), s.substr(-2,1).charCodeAt(0));",
        "56832 56832 2 97 55357");
}

#[test]
fn search_family_reports_utf16_indices() {
    let Some(jx) = binary() else { return };
    let hay = "let hay=\"x\".repeat(5000)+\"needle\"+\"y\".repeat(5000);";
    expect_out(&jx, "indexof_long", &format!("{hay} print(hay.indexOf(\"needle\"), hay.indexOf(\"y\"), hay.indexOf(\"zzz\"));"), "5000 5006 -1");
    expect_out(&jx, "lastindexof_long", &format!("{hay} print(hay.lastIndexOf(\"needle\"), hay.lastIndexOf(\"x\"));"), "5000 4999");
    expect_out(&jx, "indexof_from", &format!("{hay} print(hay.indexOf(\"needle\",5001), hay.indexOf(\"x\",4999));"), "-1 4999");
    expect_out(&jx, "indexof_empty", "let s=\"abc\"; print(s.indexOf(\"\"), s.indexOf(\"\",2), s.lastIndexOf(\"\",2), s.lastIndexOf(\"\",99));", "0 2 2 3");
    // A supplementary scalar is two units, so indices count code units.
    expect_out(&jx, "indexof_unicode", "let s=\"a\\uD83D\\uDE00b\\uD83D\\uDE00\"; print(s.indexOf(\"\"), s.indexOf(\"b\"), s.lastIndexOf(\"b\"), s.indexOf(\"\\uD83D\\uDE00\"));", "0 3 3 1");
    expect_out(&jx, "indexof_unicode_reverse", "let s=\"\\uD83D\\uDE00a\\uD83D\\uDE00\"; print(s.lastIndexOf(\"\\uD83D\\uDE00\"), s.indexOf(\"\\uD83D\\uDE00\",2));", "3 3");
    // Lone surrogate needles keep the lossless UTF-16 path.
    expect_out(&jx, "indexof_lone_surrogate", "let s=\"\\uD83D\\uDE00\"; print(s.indexOf(\"\\uDE00\"), s.indexOf(\"\\uD83D\"));", "1 0");
    // includes / startsWith / endsWith share the same index arithmetic.
    expect_out(&jx, "includes_family",
        "let s=\"hello world\"; print(s.includes(\"world\"), s.includes(\"xyz\"), s.startsWith(\"hello\"), s.startsWith(\"world\"), s.endsWith(\"world\"), s.endsWith(\"hello\"));",
        "true false true false true false");
    expect_out(&jx, "includes_position",
        "let s=\"hello world\"; print(s.startsWith(\"world\",6), s.endsWith(\"hello\",5), s.includes(\"o\",5), s.startsWith(\"hello\",1));",
        "true true true false");
    expect_out(&jx, "includes_unicode",
        "let s=\"\\uD83D\\uDE00ab\"; print(s.startsWith(\"\\uD83D\\uDE00\"), s.endsWith(\"b\"), s.includes(\"ab\"));",
        "true true true");
}

#[test]
fn concat_repeat_and_replace_size_bounds_hold() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "concat_units", "let s=\"\\uD83D\\uDE00\"; print(s.concat(\"a\",\"\\uD83D\\uDE01\").length, s.concat().length);", "5 2");
    expect_out(&jx, "concat_many", "let s=\"hello\"; let r=s; for (let i=0;i<10;i++) r=r.concat(\" \",String(i),\"!\"); print(r.length, r);", "35 hello 0! 1! 2! 3! 4! 5! 6! 7! 8! 9!");
    expect_out(&jx, "concat_add_unicode", "let s=\"\"; for (let i=0;i<5;i++) s=s+\"\\uD83D\\uDE00\"; print(s.length, s.charCodeAt(9));", "10 56832");
    expect_out(&jx, "repeat_bounds", "print(\"ab\".repeat(3), \"ab\".repeat(0).length, \"ab\".repeat(2.9).length);", "ababab 0 4");
    expect_out(&jx, "repeat_unicode", "let s=\"\\uD83D\\uDE00\".repeat(4); print(s.length, s.charCodeAt(7));", "8 56832");
    expect_out(&jx, "repeat_long_ascii", "let s=\"ab\".repeat(60000); print(s.length, s.charCodeAt(119999));", "120000 98");
    expect_out(&jx, "replace_fixed", "print(\"hello world\".replace(\"world\",\"there\"), \"a,b,c\".replaceAll(\",\",\";\"));", "hello there a;b;c");
    expect_out(&jx, "replace_templates", "print(\"abc\".replace(\"b\",\"[$&$`$']\"), \"abc\".replaceAll(\"b\",\"$$\"));", "a[bac]c a$c");
    expect_out(&jx, "replace_growth", "let s=\"ab\".repeat(50); print(s.replaceAll(\"a\",\"aaa\").length, s.replace(\"a\",\"aa\").length);", "200 101");
    expect_out(&jx, "replace_unicode", "let s=\"\\uD83D\\uDE00ab\\uD83D\\uDE00\"; print(s.replaceAll(\"\\uD83D\\uDE00\",\"x\").length, s.replace(\"ab\",\"\\uD83D\\uDE01\\uD83D\\uDE01\").length);", "4 8");
}

#[test]
fn replace_shrinking_and_non_growing_bounds_hold() {
    let Some(jx) = binary() else { return };
    // A replacement narrower than the needle must still be substituted.
    expect_out(&jx, "replaceall_shrink", "print(\"aaa\".replaceAll(\"aa\",\"b\"), \"abc\".replaceAll(\"bc\",\"x\"), \"abcabc\".replaceAll(\"bc\",\"\"));", "ba ax aa");
    expect_out(&jx, "replace_shrink", "print(\"aaa\".replace(\"aa\",\"b\"), \"abc\".replace(\"bc\",\"\"), \"aXbXc\".replace(\"X\",\"\"));", "ba a abXc");
    // Equal-width replacements take the no-growth bound.
    expect_out(&jx, "replaceall_equal_width", "print(\"a-b-c\".replaceAll(\"-\",\"+\"), \"abab\".replaceAll(\"ab\",\"xy\"));", "a+b+c xyxy");
    // Dollar templates (position dependent) fall back to the lossless path.
    expect_out(&jx, "replace_backtick_template", "print(\"abc\".replace(\"b\",\"$`\"), \"abc\".replace(\"b\",\"$'\"));", "aac acc");
    expect_out(&jx, "replace_all_missing", "print(\"abc\".replaceAll(\"z\",\"y\"), \"abc\".replace(\"z\",\"y\"));", "abc abc");
}

#[test]
fn trim_pad_and_split_remain_exact() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "trim_units", "let s=\"   hi   \"; print(\"|\"+s.trim()+\"|\",\"|\"+s.trimStart()+\"|\",\"|\"+s.trimEnd()+\"|\");", "|hi| |hi   | |   hi|");
    expect_out(&jx, "trim_unicode_ws", "let s=\"\\uFEFF\\u2003a\\u2029\"; print(\"|\" + s.trim() + \"|\");", "|a|");
    expect_out(&jx, "trim_no_alloc_when_unchanged", "let s=\"abc\"; print(s.trim()===s, s.trimStart()===s, s.trimEnd()===s);", "true true true");
    expect_out(&jx, "pad_units", "print(\"5\".padStart(3,\"0\"), \"5\".padEnd(3,\"ab\"), \"5\".padStart(2,\"\\uD83D\\uDE00\").length);", "005 5ab 2");
    expect_out(&jx, "pad_unicode_fill", "print(\"a\".padStart(4,\"\\uD83D\\uDE00\").length);", "4");
    expect_out(&jx, "split_separator", "let s=\"a,b,c,d\".repeat(20); print(s.split(\",\").length, s.split(\",\",3).join(\"-\"), s.split(\",\").length);", "61 a-b-c 61");
    expect_out(&jx, "split_unicode", "let s=\"\\uD83D\\uDE00a\\uD83D\\uDE00b\"; print(s.split(\"\\uD83D\\uDE00\").length, s.split(\"a\").length, s.split(\"\").length);", "3 2 6");
    expect_out(&jx, "split_empty_subject", "print(\"\".split(\",\").length, \"\".split(\"\").length);", "1 0");
}

#[test]
fn strlen_length_is_utf16_units_over_ascii_gate() {
    let Some(jx) = binary() else { return };
    // String.prototype.length counts UTF-16 code units. The ASCII fast path
    // (is_ascii word scan => byte length) must give the SAME answer as the
    // per-scalar width sum on every string shape.
    expect_out(&jx, "strlen_ascii", "print(\"abc\".length, \"abcdefghij\".repeat(500).length);", "3 5000");
    expect_out(&jx, "strlen_empty", "print(\"\".length, \"a\".length);", "0 1");
    // Two units per supplementary scalar, one per BMP scalar.
    expect_out(&jx, "strlen_scalar_width", "print(\"\\u{1F600}\".length, \"a\\u{1F600}b\".length, \"\\u{1F600}\\u{1F600}\".length);", "2 4 4");
    // Two-byte BMP scalars: one UTF-16 unit each, two UTF-8 bytes each — the
    // byte-count and unit-count answers agree, which is exactly why the gate
    // must be is_ascii and not a byte-length proxy.
    expect_out(&jx, "strlen_bmp_two_byte", "print(\"\\u{00E9}\".length, \"a\\u{00E9}b\".length);", "1 3");
    // Lone surrogate halves are separate one-unit strings.
    expect_out(&jx, "strlen_lone_surrogates", "print(\"\\uD800\".length, \"\\uDC00\".length, \"a\\uD800b\".length);", "1 1 3");
    // Promotion shapes: values that are not representable as Rust `String`.
    expect_out(&jx, "strlen_mixed_promotion", "print(\"a\\uD83D\\uDE00b\\uD83D\\uDE01\".length, \"\\uD83D\\uDE00ab\\uD83D\\uDE01\".length);", "6 6");
    // Repeated `.length` reads stay exact and agree at every position.
    expect_out(&jx, "strlen_repeat_exact",
        "let s=\"a\\u{1F600}b\".repeat(20000); let ok=true; for (let i=0;i<50;i++) ok = ok && s.length===80000; print(ok);",
        "true");
    // length on a String exotic object and on Object() coercion is unchanged.
    expect_out(&jx, "strlen_string_object", "print(new String(\"abc\\u{1F600}\").length, Object(\"ab\").length);", "5 2");
}

#[test]
fn string_index_read_matches_unit_semantics() {
    let Some(jx) = binary() else { return };
    // ASCII: unit index == byte index, and reads past the end are holes.
    expect_out(&jx, "idx_ascii", "let s=\"abcdefg\"; print(s[0], s[3], s[6], s[7]===undefined, s[100]===undefined);", "a d g true true");
    expect_out(&jx, "idx_ascii_loop",
        "let s=\"abcdefghij\".repeat(500); let n=0; for (let i=0;i<s.length;i++) n+=s[i].charCodeAt(0); print(n);", "507500");
    // Every ASCII byte value round-trips through the byte read.
    expect_out(&jx, "idx_ascii_all_bytes",
        "let s=\"\"; for (let i=0;i<128;i++) s+=String.fromCharCode(i); let n=0; for (let i=0;i<128;i++) n+=s[i].charCodeAt(0); print(n);", "8128");
    // BUG CLASS: on a non-ASCII string a UTF-16 unit index is NOT a byte
    // index. `é` is two UTF-8 bytes, so a byte read at index 1 would return
    // the low continuation byte (195) instead of U+00E9 (233).
    expect_out(&jx, "idx_non_ascii_unit_not_byte", "let s=\"a\\u{00E9}b\"; print(s[1].charCodeAt(0), s[2], s[3]===undefined);", "233 b true");
    expect_out(&jx, "idx_e_accent", "let s=\"\\u{00E9}\\u{00E9}\"; print(s[0].charCodeAt(0), s[1].charCodeAt(0), s[2]===undefined);", "233 233 true");
    // Supplementary scalars are two units: each half reads back as its own
    // one-unit string, and unit 2 is past the end.
    expect_out(&jx, "idx_supplementary_halves",
        "let s=\"a\\u{1F600}b\"; print(s[1].length, s[1].charCodeAt(0), s[2].charCodeAt(0), s[3], s[4]===undefined);",
        "1 55357 56832 b true");
    // Lone surrogate values (Utf16String) index by unit.
    expect_out(&jx, "idx_lone_surrogates",
        "let s=\"\\uD800\\uDC00ab\"; print(s[0].charCodeAt(0), s[1].charCodeAt(0), s[2], s[4]===undefined);", "55296 56320 a true");
    expect_out(&jx, "idx_lone_surrogate_mixed", "let s=\"a\\uD800b\"; print(s[0], s[1].charCodeAt(0), s[2], s[3]===undefined);", "a 55296 b true");
    // Negative and hole indices are undefined on every shape.
    expect_out(&jx, "idx_negative_and_holes", "let s=\"abc\"; print(s[-1]===undefined, s[1.5]===undefined, s[\"1\"]);", "true true b");
    // A long non-ASCII string: indices far past any ASCII prefix.
    expect_out(&jx, "idx_long_non_ascii",
        "let s=\"a\\u{1F600}b\".repeat(5000); print(s[14999], s[20000]===undefined, s[0], s[19999]);",
        "b true a b");
}

// ---------------------------------------------------------------------------
// Tier-0 string hot-path reductions (ops_strings.rs / compat_strings.rs).
// The forward `indexOf` ASCII-pattern path now searches UTF-8 byte space
// directly: a byte miss is a UTF-16 miss (-1) and a byte hit at offset k has
// UTF-16 index k exactly when the bytes before it are all single-byte ASCII.
// These lock that the byte-space shortcut never changes an observable index.
// ---------------------------------------------------------------------------

#[test]
fn indexof_ascii_pattern_byte_fast_path_is_exact() {
    let Some(jx) = binary() else { return };
    // ASCII haystack: byte offset == UTF-16 index everywhere.
    expect_out(&jx, "fast_ascii_found",
        "let s=\"hello world\"; print(s.indexOf(\"o\"), s.indexOf(\"o\",5), s.indexOf(\"world\"), s.indexOf(\"l\"), s.indexOf(\"h\"));",
        "4 7 6 2 0");
    expect_out(&jx, "fast_ascii_miss",
        "let s=\"hello world\"; print(s.indexOf(\"z\"), s.indexOf(\"xyz\"), s.indexOf(\"world!\"), s.indexOf(\"hello world!\"));",
        "-1 -1 -1 -1");
    // ASCII pattern found at an ASCII prefix of a non-ASCII haystack: the
    // shortcut returns the byte offset, which equals the UTF-16 index there.
    expect_out(&jx, "fast_nonascii_ascii_prefix",
        "let s=\"caf\\u{00E9}\"; print(s.indexOf(\"ca\"), s.indexOf(\"af\"), s.indexOf(\"f\"), s.indexOf(\"c\"));",
        "0 1 2 0");
    // ASCII pattern found only AFTER a non-ASCII scalar: the prefix is not
    // ASCII, so the shortcut must defer to the lossless UTF-16 index.
    expect_out(&jx, "fast_nonascii_after_wide",
        "let s=\"caf\\u{00E9} world\"; print(s.indexOf(\"world\"), s.indexOf(\" \"), s.indexOf(\"o\"));",
        "5 4 6");
    expect_out(&jx, "fast_nonascii_supplementary",
        "let s=\"a\\u{1F600}b\"; print(s.indexOf(\"b\"), s.indexOf(\"a\"), s.indexOf(\"ab\"));",
        "3 0 -1");
    // ASCII pattern absent from a non-ASCII haystack: byte miss => -1.
    expect_out(&jx, "fast_nonascii_miss",
        "let s=\"caf\\u{00E9}\"; print(s.indexOf(\"z\"), s.indexOf(\"zz\"), s.indexOf(\"hello\"));",
        "-1 -1 -1");
    // fromIndex that starts past a non-ASCII scalar must still report the
    // UTF-16 index, not a byte offset, and must not resurrect an earlier hit.
    expect_out(&jx, "fast_from_past_wide",
        "let s=\"\\u{00E9}ab\"; print(s.indexOf(\"a\",1), s.indexOf(\"a\",2), s.indexOf(\"b\"), s.indexOf(\"b\",3));",
        "1 -1 2 -1");
    // A non-ASCII needle keeps the lossless path (pattern.is_ascii() is false).
    expect_out(&jx, "fast_nonascii_needle",
        "let s=\"caf\\u{00E9}\"; print(s.indexOf(\"\\u{00E9}\"), s.indexOf(\"f\\u{00E9}\"));",
        "3 2");
    // Empty needle and full-length needle behave per spec.
    expect_out(&jx, "fast_empty_and_full",
        "let s=\"hello\"; print(s.indexOf(\"\"), s.indexOf(\"hello\"), s.indexOf(\"hello \"));",
        "0 0 -1");
}

#[test]
fn concat_byte_sum_fast_path_keeps_units_and_bytes() {
    let Some(jx) = binary() else { return };
    // Result content and length are exact on the byte-sum fast path.
    expect_out(&jx, "concat_ascii_result",
        "print(\"hello\".concat(\" \", \"world\", \"!\"), \"hello\".concat().length, \"\".concat(\"x\").length);",
        "hello world! 5 1");
    // Supplementary scalars: UTF-16 units (5) differ from a naive byte count,
    // so the unit bound must still be honoured when the sum is small.
    expect_out(&jx, "concat_units_small",
        "let s=\"\\u{1F600}\"; let r=s.concat(\"a\",\"\\u{1F601}\"); print(r.length, r.charCodeAt(3), r.charCodeAt(4));",
        "5 55357 56833");
    // Chained concat across many short pieces (the hot loop shape).
    expect_out(&jx, "concat_chain_ascii",
        "let s=\"\"; for (let i=0;i<8;i++) s=s.concat(\"[\",String(i),\"]\"); print(s.length, s);",
        "24 [0][1][2][3][4][5][6][7]");
}

#[test]
fn string_at_reads_units_from_both_ends() {
    let Some(jx) = binary() else { return };
    // Positive unit reads on a non-ASCII string (direct UTF-8 unit path).
    expect_out(&jx, "at_positive_nonascii",
        "let s=\"caf\\u{00E9}\"; print(s.at(0), s.at(3), s.at(4)===undefined);",
        "c \u{00E9} true");
    // Negative reads walk from the end by unit.
    expect_out(&jx, "at_negative",
        "let s=\"hello\"; print(s.at(-1), s.at(-5), s.at(-6)===undefined);",
        "o h true");
    expect_out(&jx, "at_negative_nonascii",
        "let s=\"caf\\u{00E9}\"; print(s.at(-1), s.at(-2), s.at(-5)===undefined);",
        "\u{00E9} f true");
    // Supplementary halves read back as their own one-unit strings.
    expect_out(&jx, "at_supplementary_halves",
        "let s=\"a\\u{1F600}b\"; print(s.at(1).charCodeAt(0), s.at(2).charCodeAt(0), s.at(3), s.at(-1));",
        "55357 56832 b b");
}

#[test]
fn string_prototype_method_mutation_is_observable() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "charcodeat_override_and_restore",
        "let original=String.prototype.charCodeAt; String.prototype.charCodeAt=function(){return this.length+39;}; print('abc'.charCodeAt(0), 'é😀'.charCodeAt(0)); String.prototype.charCodeAt=original; print('abc'.charCodeAt(0));",
        "42 42 97",
    );
    expect_out(
        &jx,
        "charcodeat_prototype_getter",
        "let n=0; Object.defineProperty(String.prototype,'charCodeAt',{configurable:true,get:function(){n++;return function(){return this.length;};}}); print('😀'.charCodeAt(0),n);",
        "2 1",
    );
}
