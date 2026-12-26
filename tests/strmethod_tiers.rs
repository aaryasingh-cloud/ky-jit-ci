//! Tier parity for a **non-computed property read on a string receiver** —
//! `s.toString`, `s.valueOf`, `s.charAt`, `s.slice`, `s.constructor`, …
//!
//! The bug this pins: the SSA lowering's string arm answered `undefined` for
//! every non-computed read whose name was not `length`, reasoning "a string has
//! no fields, so a property read finds nothing". That is only true of *own*
//! properties: JS boxes the primitive, finds no own property, and then walks the
//! prototype chain — where `String.prototype` carries the method. So on every
//! tier that runs native code the read answered a value where node answers a
//! function:
//!
//! ```text
//! var s = "abc"; function f(){ return typeof s.toString; }
//! print(f());                          // native: "undefined"  node: "function"
//! var g = s.toString; typeof g;        // native: "undefined"  node: "function"
//! ```
//!
//! It was never a *value* that could be patched at one consumer: the answer is a
//! function object this subset has no representation for, and a program may
//! monkey-patch `String.prototype.<name>` before the read, so no name can be
//! resolved statically. The read is therefore a clean refusal
//! (`AstLowerer::lower_member`) and `type_of` types it `JxValue` instead of
//! `Undefined` — which is what closes the `typeof` path, since `typeof` reads
//! the static type and never lowers its operand (a bare `typeof s.toString`
//! then trips `note_type_unresolved`). Either way `<main>`/the function runs on
//! the bytecode VM, which boxes the primitive and walks the chain exactly.
//!
//! `.length` and an index read are untouched: a string answers those itself
//! (`length` is an own, non-configurable property of the wrapper, so no
//! prototype patch can shadow it), and the fast paths stay native.
//!
//! Every expected value below was taken from node v22.24.0 on the identical
//! source (node is never spawned from this suite). The binary is located via
//! `CARGO_TARGET_DIR`; if it is absent every test prints `SKIP` and returns, so
//! `cargo test` never fails merely because the binary was not built.
//!
//! `--tier=legacy-native-only` and `--tier=metal-only` are *declining* tiers: a
//! clean non-zero exit is accepted, but a wrong value never is.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(30);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

/// Tiers that must reproduce node's answer exactly.
const STRICT_TIERS: [&str; 4] = ["", "--tier=hybrid", "--tier=vm-only", "--tier=reference-only"];
/// Tiers allowed to decline the program cleanly, but never to answer wrongly.
const DECLINE_TIERS: [&str; 2] = ["--tier=legacy-native-only", "--tier=metal-only"];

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
                let first = self
                    .stderr
                    .lines()
                    .map(|l| l.trim())
                    .find(|l| !l.is_empty())
                    .unwrap_or("");
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} - CRASH", s),
            Outcome::Hang => "HANG: still running after 30s".to_string(),
        }
    }

    /// True when the process named a JS error of this kind on stderr — the way
    /// the VM reports a `TypeError` node would also have thrown. The colon
    /// keeps a refusal *message* that merely mentions the word from matching.
    fn threw(&self, name: &str) -> bool {
        matches!(self.outcome, Outcome::Err(_)) && self.stderr.contains(&format!("{}:", name))
    }
}

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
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

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

type Case = (&'static str, &'static str, &'static str);
/// (name, source, stdout node printed before throwing, error name)
type ThrowCase = (&'static str, &'static str, &'static str, &'static str);

/// Run `src` on `tier` ("" for the default tier).
fn run_tier(jx: &Path, tier: &str, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_strmethod_tiers");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "sm_{}_{}_{}.js",
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src) ^ fnv(tier)
    ));
    if std::fs::write(&path, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let mut cmd = Command::new(jx);
    if !tier.is_empty() {
        cmd.arg(tier);
    }
    let mut child = match cmd
        .arg(&path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {}", e),
            };
        }
    };
    let start = Instant::now();
    let run = loop {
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
                    break Run { outcome: Outcome::Signal(sig), stdout, stderr };
                }
                break match status.code() {
                    Some(0) => Run { outcome: Outcome::Ok, stdout, stderr },
                    Some(c) => Run { outcome: Outcome::Err(c), stdout, stderr },
                    None => Run { outcome: Outcome::Err(-1), stdout, stderr },
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    break Run {
                        outcome: Outcome::Hang,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                break Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {}", e),
                }
            }
        }
    };
    let _ = std::fs::remove_file(&path);
    run
}

/// A tier that must reproduce node's answer exactly.
fn expect_exact(jx: &Path, tier: &str, name: &str, src: &str, want: &str) {
    let run = run_tier(jx, tier, src);
    let label = if tier.is_empty() { "default" } else { tier };
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{} [{}]: expected exit 0 printing `{}`, got {}",
        name,
        label,
        want,
        run.describe()
    );
    assert_eq!(run.out(), want, "{} [{}]: wrong answer", name, label);
}

/// A tier that may decline cleanly — never a wrong value, a signal or a hang.
fn expect_exact_or_clean_decline(jx: &Path, tier: &str, name: &str, src: &str, want: &str) {
    let run = run_tier(jx, tier, src);
    let label = if tier.is_empty() { "default" } else { tier };
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{} [{}]: must never signal or hang, got {}",
        name,
        label,
        run.describe()
    );
    match run.outcome {
        Outcome::Ok => assert_eq!(run.out(), want, "{} [{}]: wrong answer", name, label),
        // A clean refusal is always acceptable: the generic path stays the
        // correctness floor. What must never happen is a different *value*.
        Outcome::Err(_) => {}
        Outcome::Signal(_) | Outcome::Hang => unreachable!(),
    }
}

/// A tier that must raise the same error node raises.
fn expect_throw(jx: &Path, tier: &str, name: &str, src: &str, prefix: &str, err: &str) {
    let run = run_tier(jx, tier, src);
    let label = if tier.is_empty() { "default" } else { tier };
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{} [{}]: must never signal or hang, got {}",
        name,
        label,
        run.describe()
    );
    assert!(
        run.threw(err),
        "{} [{}]: expected a {} like node, got {}",
        name,
        label,
        err,
        run.describe()
    );
    assert_eq!(
        run.out(),
        prefix,
        "{} [{}]: output before the throw differs from node",
        name,
        label
    );
}

/// A declining tier on a program node *throws* on: a clean exit is a decline,
/// a non-zero exit may be the throw itself — but a value must never be printed
/// in its place.
fn expect_throw_or_clean_decline(jx: &Path, tier: &str, name: &str, src: &str, prefix: &str) {
    let run = run_tier(jx, tier, src);
    let label = if tier.is_empty() { "default" } else { tier };
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{} [{}]: must never signal or hang, got {}",
        name,
        label,
        run.describe()
    );
    match run.outcome {
        Outcome::Ok => panic!(
            "{} [{}]: node throws here, so answering `{}` is a wrong answer ({})",
            name,
            label,
            run.out(),
            run.describe()
        ),
        Outcome::Err(_) => {
            // A refusal declines the program *before* entry, so it runs nothing
            // and prints nothing; a throw is the same error node raises after
            // the same output. Only the latter has to match node's prefix.
            if run.threw("Error") {
                assert_eq!(
                    run.out(),
                    prefix,
                    "{} [{}]: output before the throw differs from node",
                    name,
                    label
                );
            }
        }
        Outcome::Signal(_) | Outcome::Hang => unreachable!(),
    }
}

fn check_all(cases: &[Case]) {
    let Some(jx) = binary() else { return };
    for &(name, src, want) in cases {
        for tier in STRICT_TIERS {
            expect_exact(&jx, tier, name, src, want);
        }
        for tier in DECLINE_TIERS {
            expect_exact_or_clean_decline(&jx, tier, name, src, want);
        }
    }
}

fn check_all_throw(cases: &[ThrowCase]) {
    let Some(jx) = binary() else { return };
    for &(name, src, prefix, err) in cases {
        for tier in STRICT_TIERS {
            expect_throw(&jx, tier, name, src, prefix, err);
        }
        for tier in DECLINE_TIERS {
            expect_throw_or_clean_decline(&jx, tier, name, src, prefix);
        }
    }
}

/// The battery: every case is a *function* body read, so it is the native
/// tiers that have to answer (top-level code is interpreted anyway).
const CASES: [Case; 52] = [
    // --- the reported hole: `typeof s.<method>` ---
    ("typeof_toString", "var s = \"abc\"; function f(){ return typeof s.toString; } print(f());", "function"),
    ("typeof_valueOf", "var s = \"abc\"; function f(){ return typeof s.valueOf; } print(f());", "function"),
    ("typeof_charAt", "var s = \"abc\"; function f(){ return typeof s.charAt; } print(f());", "function"),
    ("typeof_charCodeAt", "var s = \"abc\"; function f(){ return typeof s.charCodeAt; } print(f());", "function"),
    ("typeof_slice", "var s = \"abc\"; function f(){ return typeof s.slice; } print(f());", "function"),
    ("typeof_indexOf", "var s = \"abc\"; function f(){ return typeof s.indexOf; } print(f());", "function"),
    ("typeof_toUpperCase", "var s = \"abc\"; function f(){ return typeof s.toUpperCase; } print(f());", "function"),
    ("typeof_toLowerCase", "var s = \"abc\"; function f(){ return typeof s.toLowerCase; } print(f());", "function"),
    ("typeof_trim", "var s = \"abc\"; function f(){ return typeof s.trim; } print(f());", "function"),
    ("typeof_split", "var s = \"abc\"; function f(){ return typeof s.split; } print(f());", "function"),
    ("typeof_concat", "var s = \"abc\"; function f(){ return typeof s.concat; } print(f());", "function"),
    ("typeof_constructor", "var s = \"abc\"; function f(){ return typeof s.constructor; } print(f());", "function"),
    // --- a name no prototype carries is `undefined`, and must stay so ---
    ("typeof_unknown", "var s = \"abc\"; function f(){ return typeof s.foo; } print(f());", "undefined"),
    ("typeof_unknown2", "var s = \"abc\"; function f(){ return typeof s.nope; } print(f());", "undefined"),
    // --- every receiver shape ---
    ("typeof_literal", "function f(){ return typeof \"abc\".toString; } print(f());", "function"),
    ("typeof_param", "function f(t){ return typeof t.toString; } print(f(\"abc\"));", "function"),
    ("typeof_local", "function f(){ var t = \"xyz\"; return typeof t.toString; } print(f());", "function"),
    ("typeof_field", "var o = { s: \"abc\" }; function f(){ return typeof o.s.toString; } print(f());", "function"),
    ("typeof_elem", "var a = [\"abc\"]; function f(){ return typeof a[0].toString; } print(f());", "function"),
    ("typeof_concat_recv", "var s = \"ab\"; function f(){ return typeof (s + \"c\").toString; } print(f());", "function"),
    ("typeof_binding", "var s = \"abc\"; function f(){ var t = s.toString; return typeof t; } print(f());", "function"),
    // --- identity with the prototype method (the literal claim in the report) ---
    ("identity", "var s = \"abc\"; function f(){ return s.toString === String.prototype.toString; } print(f());", "true"),
    ("identity_valueOf", "var s = \"abc\"; function f(){ return s.valueOf === String.prototype.valueOf; } print(f());", "true"),
    ("identity_charAt", "var s = \"abc\"; function f(){ return s.charAt === String.prototype.charAt; } print(f());", "true"),
    // --- the method read used as a value, then invoked ---
    ("call_this_str", "var s = \"abc\"; function f(){ var g = s.valueOf; return g.call(\"q\"); } print(f());", "q"),
    // --- the read inside the comparisons and tests that decide from the value ---
    ("eq_undefined", "var s = \"abc\"; function f(){ return s.toString === undefined; } print(f());", "false"),
    ("ne_undefined", "var s = \"abc\"; function f(){ return s.toString !== undefined; } print(f());", "true"),
    ("eq_null", "var s = \"abc\"; function f(){ return s.toString == null; } print(f());", "false"),
    ("typeof_cmp_function", "var s = \"abc\"; function f(){ return typeof s.toString === \"function\"; } print(f());", "true"),
    ("truthy", "var s = \"abc\"; function f(){ if (s.toString) { return \"t\"; } return \"f\"; } print(f());", "t"),
    ("eq_other_method", "var s = \"abc\"; function f(){ return s.toString === s.valueOf; } print(f());", "false"),
    ("self_identity", "var s = \"abc\"; function f(){ return s.toString === s.toString; } print(f());", "true"),
    // A name no prototype carries really is `undefined`, and must stay so.
    ("unknown_eq_undefined", "var s = \"abc\"; function f(){ return s.foo === undefined; } print(f());", "true"),
    // --- the method read crossing a boundary, a store and a chained read ---
    ("call_arg", "function g(x){ return typeof x; } function f(){ return g(\"abc\".toString); } print(f());", "function"),
    ("field_store", "var o = {}; function f(){ o.m = \"abc\".toString; return typeof o.m; } print(f());", "function"),
    ("elem_store", "var a = [\"z\"]; function f(){ a[0] = \"abc\".valueOf; return typeof a[0]; } print(f());", "function"),
    ("method_arity", "function f(){ var s = \"abc\"; return s.toString.length; } print(f());", "0"),
    ("constructor_identity", "function f(){ var s = \"abc\"; return s.constructor === String; } print(f());", "true"),
    // --- the call form itself keeps working ---
    ("call_direct", "var s = \"abc\"; function f(){ return s.toString(); } print(f());", "abc"),
    ("call_valueOf", "var s = \"abc\"; function f(){ return s.valueOf(); } print(f());", "abc"),
    ("call_charAt", "var s = \"abc\"; function f(){ return s.charAt(1); } print(f());", "b"),
    ("call_upper", "var s = \"abc\"; function f(){ return s.toUpperCase(); } print(f());", "ABC"),
    // --- a monkey-patched prototype: the name cannot be resolved statically ---
    ("patch_typeof", "String.prototype.toString = function(){ return \"patched\"; }; var s = \"abc\"; function f(){ return typeof s.toString; } print(f());", "function"),
    ("patch_call", "String.prototype.toString = function(){ return \"patched\"; }; var s = \"abc\"; function f(){ return s.toString(); } print(f());", "patched"),
    ("patch_unknown", "String.prototype.foo = 7; var s = \"abc\"; function f(){ return s.foo; } print(f());", "7"),
    ("patch_unknown_typeof", "String.prototype.foo = 7; var s = \"abc\"; function f(){ return typeof s.foo; } print(f());", "number"),
    // --- `.length` is a string's own property: exact, on every tier ---
    ("length_var", "var s = \"abc\"; function f(){ return s.length; } print(f());", "3"),
    ("length_param", "function f(t){ return t.length; } print(f(\"hello\"));", "5"),
    ("length_typeof", "var s = \"abc\"; function f(){ return typeof s.length; } print(f());", "number"),
    ("length_empty", "var s = \"\"; function f(){ return s.length; } print(f());", "0"),
    // --- an index read is likewise untouched ---
    ("index_lit", "var s = \"abc\"; function f(){ return s[1]; } print(f());", "b"),
    ("index_typeof", "var s = \"abc\"; function f(){ return typeof s[1]; } print(f());", "string"),
];

/// Detaching the method from its receiver is a `TypeError` in node (the method
/// brand-checks `this`), and must never become a value.
const THROW_CASES: [ThrowCase; 2] = [
    ("detached_on_number", "var s = \"abc\"; function f(){ var g = s.toString; return g.call(123); } print(f());", "", "TypeError"),
    ("detached_no_this", "var s = \"abc\"; function f(){ var g = s.toString; return g(); } print(f());", "", "TypeError"),
];

/// Every program in the battery, on every tier.
#[test]
fn string_method_read_matches_node_on_every_tier() {
    check_all(&CASES);
}

/// A detached method call throws the same error node throws.
#[test]
fn string_method_read_throws_like_node() {
    check_all_throw(&THROW_CASES);
}

/// The reported shape on its own, so a failure names it directly: node prints
/// `function true abc`.
#[test]
fn reported_typeof_identity_and_call() {
    let Some(jx) = binary() else { return };
    let src = "var s = \"abc\";\n\
               function ti(){ return typeof s.toString; }\n\
               function eq(){ return s.toString === String.prototype.toString; }\n\
               function call(){ return s.toString(); }\n\
               print(ti()); print(eq()); print(call());\n";
    for tier in STRICT_TIERS {
        expect_exact(&jx, tier, "reported", src, "function true abc");
    }
    for tier in DECLINE_TIERS {
        expect_exact_or_clean_decline(&jx, tier, "reported", src, "function true abc");
    }
}

/// The fail-closed rule must not swallow the parts of a string this subset does
/// answer: `.length` stays on the native path even on a tier with no VM
/// fallback, so an exit-0 answer there proves native code ran. (A *runtime*
/// index read is a separate refusal — it may answer `undefined` — so only the
/// compile-time `.length` forms are required to stay native here.)
#[test]
fn length_stays_on_the_native_path() {
    let Some(jx) = binary() else { return };
    for (name, src, want) in [
        ("length_native", "var s = \"abc\"; function f(){ return s.length; } print(f());", "3"),
        (
            "length_arith_native",
            "var s = \"abc\"; function f(){ return s.length * 2 + 1; } print(f());",
            "7",
        ),
        (
            "length_loop_native",
            "var s = \"abcdef\"; function f(){ var n = 0; for (var i = 0; i < s.length; i = i + 1) { n = n + 1; } return n; } print(f());",
            "6",
        ),
        ("length_param_native", "function f(t){ return t.length; } print(f(\"hello\"));", "5"),
    ] {
        // Required, not merely allowed: a decline here would mean the rule is
        // too broad (it would also cost the walk-every-string fast paths).
        expect_exact(&jx, "--tier=legacy-native-only", name, src, want);
        for tier in STRICT_TIERS {
            expect_exact(&jx, tier, name, src, want);
        }
    }
}

/// The answer does not depend on how many times the program runs.
#[test]
fn string_method_read_is_deterministic() {
    let Some(jx) = binary() else { return };
    let src = "var s = \"abc\";\n\
               function a(){ return typeof s.toString; }\n\
               function b(){ return typeof s.foo; }\n\
               function c(){ return s.toString; }\n\
               for (var i = 0; i < 3; i = i + 1) { print(a() + \" \" + b() + \" \" + typeof c()); }\n";
    let want = "function undefined function function undefined function function undefined function";
    let first = run_tier(&jx, "", src);
    for _ in 0..2 {
        let again = run_tier(&jx, "", src);
        assert_eq!(
            again.out(),
            first.out(),
            "the answer changed between identical runs: {} vs {}",
            first.describe(),
            again.describe()
        );
    }
    expect_exact(&jx, "", "deterministic", src, want);
}
