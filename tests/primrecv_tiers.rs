//! Tier parity for a **property read on a number / boolean primitive
//! receiver** — `n.toString`, `n.toFixed`, `n.valueOf`, `n.constructor`,
//! `n.length`, `b.toString`, …
//!
//! The bug this pins: the SSA lowering's *scalar* arm answered `undefined` for
//! every property read through a value the static proofs place at a raw
//! number/boolean, reasoning "a primitive has no fields, so a property read
//! finds nothing". That is true only of *own* properties. JS boxes the
//! primitive, finds no own property, and then walks the prototype chain, where
//! `Number.prototype` carries the methods — *function objects* — and where a
//! program may have put anything at all. So on every tier that ran native code:
//!
//! ```text
//! let n = 5; typeof n.toString        // native: "undefined"  node: "function"
//! let n = 5; n.toString === undefined // native: true         node: false
//! let n = 5; n.constructor === Number // native: false        node: true
//! Number.prototype.foo = 7; n.foo     // native: undefined    node: 7
//! Number.prototype.length = 9; n.length // native: undefined  node: 9
//! ```
//!
//! `.length` is *not* an exception the way it is for a string (where the
//! wrapper's own `length` is non-writable and non-configurable): `Number.prototype`
//! has no own `length`, so `Number.prototype.length = 9` is a legal patch and
//! `(5).length` then answers `9` — verified against node. No name is therefore
//! provably `undefined`, so the read is a clean refusal
//! (`AstLowerer::lower_member`) for every access form, and `type_of` types it
//! `JxValue` instead of `Undefined`. The type half is what closes the `typeof`
//! path (a bare `typeof n.toString` never lowers its operand — it reads the
//! static type — and now trips `note_type_unresolved`), and removing the same
//! fold from `is_undefined_expr` is what closes `n.toString === undefined`,
//! the truthiness test and the destructuring default, which otherwise answered
//! from the *predicate* without ever lowering the read.
//!
//! Either way the whole function declines **before entry** and the JX-VM — the
//! bytecode interpreter, which boxes the primitive and walks the chain exactly
//! — answers. Arrays, objects and strings are not scalar receivers, so
//! `a.length` / `o.length` / `s.length` keep their native fast paths; the suite
//! proves that with a `--tier=legacy-native-only` run, which has no VM fallback.
//!
//! Every expected value below was taken from node v22.24.0 on the identical
//! source (node is never spawned from this suite); `/tmp`-side
//! `check_cases.js` re-evaluated all of them in a fresh realm per case, so a
//! `Number.prototype` patch cannot leak between cases. The binary is located
//! via `CARGO_TARGET_DIR`; when it is absent every test prints `SKIP` and
//! returns, so `cargo test` never fails merely because the binary was not
//! built.
//!
//! `--tier=legacy-native-only` and `--tier=metal-only` are *declining* tiers: a
//! clean non-zero exit is accepted, a wrong value never is.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(30);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

/// Tiers that must reproduce node's answer exactly.
const STRICT_TIERS: [&str; 4] = [
    "",
    "--tier=hybrid",
    "--tier=vm-only",
    "--tier=reference-only",
];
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
                    .filter(|l| !l.is_empty())
                    .find(|l| !l.contains("hot_path_pins"))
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

/// Run `src` on `tier` ("" for the default tier).
fn run_tier(jx: &Path, tier: &str, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_primrecv_tiers");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "pr_{}_{}_{}.js",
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
                    break Run {
                        outcome: Outcome::Signal(sig),
                        stdout,
                        stderr,
                    };
                }
                break match status.code() {
                    Some(0) => Run {
                        outcome: Outcome::Ok,
                        stdout,
                        stderr,
                    },
                    Some(c) => Run {
                        outcome: Outcome::Err(c),
                        stdout,
                        stderr,
                    },
                    None => Run {
                        outcome: Outcome::Err(-1),
                        stdout,
                        stderr,
                    },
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

/// The battery. Every case reads through a receiver the static proofs place at
/// a raw number/boolean (a top-level `var` would be an untyped global slot, a
/// different path), so it is the native tiers that have to get it right.
const CASES: [Case; 70] = [
    // --- `typeof` on a prototype method name: the reported hole ---
    ("number_toString_typeof", "var n = 5; function f(){ return typeof n.toString; } print(f());", "function"),
    ("number_valueOf_typeof", "var n = 5; function f(){ return typeof n.valueOf; } print(f());", "function"),
    ("number_toFixed_typeof", "var n = 5; function f(){ return typeof n.toFixed; } print(f());", "function"),
    ("number_toPrecision_typeof", "var n = 5; function f(){ return typeof n.toPrecision; } print(f());", "function"),
    ("number_toExponential_typeof", "var n = 5; function f(){ return typeof n.toExponential; } print(f());", "function"),
    ("number_toLocaleString_typeof", "var n = 5; function f(){ return typeof n.toLocaleString; } print(f());", "function"),
    ("number_constructor_typeof", "var n = 5; function f(){ return typeof n.constructor; } print(f());", "function"),
    ("number_constructor_identity", "var n = 5; function f(){ return n.constructor === Number; } print(f());", "true"),
    // --- other prototype members `typeof` must see (`Object.prototype`) ---
    ("number_hasOwnProperty_typeof", "var n = 5; function f(){ return typeof n.hasOwnProperty; } print(f());", "function"),
    ("number_proto_typeof", "var n = 5; function f(){ return typeof n.__proto__; } print(f());", "object"),
    ("number_destructure_typeof", "var n = 5; function f(){ var {toString} = n; return typeof toString; } print(f());", "function"),
    // --- a name no prototype carries is `undefined`, and must stay so ---
    ("number_unknown_typeof", "var n = 5; function f(){ return typeof n.foo; } print(f());", "undefined"),
    ("number_unknown_value", "var n = 5; function f(){ return n.foo; } print(f());", "undefined"),
    ("number_length_value", "var n = 5; function f(){ return n.length; } print(f());", "undefined"),
    ("number_length_typeof", "var n = 5; function f(){ return typeof n.length; } print(f());", "undefined"),
    // --- every receiver shape ---
    ("number_literal_typeof", "function f(){ return typeof (5).toString; } print(f());", "function"),
    ("number_param_typeof", "function g(t){ return typeof t.toFixed; } print(g(5));", "function"),
    ("number_local_typeof", "function f(){ let n = 5; return typeof n.toPrecision; } print(f());", "function"),
    ("number_float_receiver", "var x = 2.5; function f(){ return typeof x.toFixed; } print(f());", "function"),
    ("number_const_typeof", "function f(){ const n = 3; return typeof n.toFixed; } print(f());", "function"),
    ("number_assign_typeof", "function f(){ var n = 3; n = 4; return typeof n.toString; } print(f());", "function"),
    ("number_neg_typeof", "function f(){ var n = -3; return typeof n.toString; } print(f());", "function"),
    ("number_math_typeof", "function f(){ var n = Math.abs(-3); return typeof n.toString; } print(f());", "function"),
    ("number_two_reads", "function f(){ var n = 5; return typeof n.toString + typeof n.valueOf; } print(f());", "functionfunction"),
    ("number_calc_receiver", "var x = 2 + 3; function f(){ return typeof x.toString; } print(f());", "function"),
    ("number_field_receiver", "var o = { v: 5 }; function f(){ return typeof o.v.toString; } print(f());", "function"),
    ("number_elem_receiver", "var a = [5]; function f(){ return typeof a[0].toString; } print(f());", "function"),
    ("number_result_receiver", "function g(){ return 5; } function f(){ return typeof g().toString; } print(f());", "function"),
    // --- the read inside the tests that decide from the value ---
    ("number_eq_undefined", "var n = 5; function f(){ return n.toString === undefined; } print(f());", "false"),
    ("number_ne_undefined", "var n = 5; function f(){ return n.toString !== undefined; } print(f());", "true"),
    ("number_eq_null", "var n = 5; function f(){ return n.toString == null; } print(f());", "false"),
    ("number_typeof_cmp", "var n = 5; function f(){ return typeof n.toString === \"function\"; } print(f());", "true"),
    ("number_truthy", "var n = 5; function f(){ if (n.toString) { return \"t\"; } return \"f\"; } print(f());", "t"),
    ("number_binding_typeof", "var n = 5; function f(){ var g = n.toString; return typeof g; } print(f());", "function"),
    ("number_read_as_arg", "function g(x){ return typeof x; } var n = 5; function f(){ return g(n.toString); } print(f());", "function"),
    ("number_read_into_field", "var o = {}; var n = 5; function f(){ o.m = n.toString; return typeof o.m; } print(f());", "function"),
    // --- a literal-key computed read is the same read ---
    ("number_computed_typeof", "var n = 5; function f(){ return typeof n[\"toString\"]; } print(f());", "function"),
    ("number_computed_eq_undefined", "var n = 5; function f(){ return n[\"valueOf\"] === undefined; } print(f());", "false"),
    // --- the call form itself keeps working ---
    ("number_toString_call", "var n = 5; function f(){ return n.toString(); } print(f());", "5"),
    ("number_valueOf_call", "var n = 5; function f(){ return n.valueOf(); } print(f());", "5"),
    ("number_toFixed_call", "var n = 5; function f(){ return n.toFixed(2); } print(f());", "5.00"),
    ("number_toPrecision_call", "var n = 5; function f(){ return n.toPrecision(2); } print(f());", "5.0"),
    ("number_toExponential_call", "var n = 255; function f(){ return n.toExponential(2); } print(f());", "2.55e+2"),
    ("number_toLocaleString_call", "var n = 5; function f(){ return n.toLocaleString(); } print(f());", "5"),
    // `Number.prototype.toString.length` is 1 (the radix parameter).
    ("number_arity", "var n = 5; function f(){ return n.toString.length; } print(f());", "1"),
    // --- monkey-patched `Number.prototype`: no name resolves statically ---
    ("number_patch_foo_value", "Number.prototype.foo = 7; var n = 5; function f(){ return n.foo; } print(f());", "7"),
    ("number_patch_foo_typeof", "Number.prototype.foo = 7; var n = 5; function f(){ return typeof n.foo; } print(f());", "number"),
    ("number_patch_length_value", "Number.prototype.length = 9; var n = 5; function f(){ return n.length; } print(f());", "9"),
    ("number_patch_length_typeof", "Number.prototype.length = 9; var n = 5; function f(){ return typeof n.length; } print(f());", "number"),
    ("number_patch_toString_typeof", "Number.prototype.toString = function(){ return \"patched\"; }; var n = 5; function f(){ return typeof n.toString; } print(f());", "function"),
    ("number_index_unpatched", "var n = 5; function f(){ return n[0]; } print(f());", "undefined"),
    // --- boolean receivers: the same rule ---
    ("boolean_toString_typeof", "function f(){ var b = true; return typeof b.toString; } print(f());", "function"),
    ("boolean_local_typeof", "function f(){ let b = true; return typeof b.toString; } print(f());", "function"),
    ("boolean_valueOf_typeof", "function f(){ var b = true; return typeof b.valueOf; } print(f());", "function"),
    ("boolean_constructor_identity", "function f(){ var b = true; return b.constructor === Boolean; } print(f());", "true"),
    ("boolean_length_typeof", "function f(){ var b = true; return typeof b.length; } print(f());", "undefined"),
    ("boolean_unknown_typeof", "function f(){ var b = true; return typeof b.foo; } print(f());", "undefined"),
    ("boolean_eq_undefined", "function f(){ var b = true; return b.toString === undefined; } print(f());", "false"),
    ("boolean_truthy", "function f(){ var b = false; if (b.valueOf) { return \"t\"; } return \"f\"; } print(f());", "t"),
    ("boolean_toString_call", "function f(){ var b = true; return b.toString(); } print(f());", "true"),
    ("boolean_valueOf_call", "function f(){ var b = false; return b.valueOf(); } print(f());", "false"),
    ("boolean_literal_typeof", "function f(){ return typeof (true).valueOf; } print(f());", "function"),
    ("boolean_patch_foo_value", "Boolean.prototype.foo = \"p\"; function f(){ var b = true; return b.foo; } print(f());", "p"),
    ("boolean_param_toString_typeof", "function g(b){ return typeof b.toString; } print(g(true));", "function"),
    // --- controls: arrays, objects and strings are NOT scalar receivers ---
    ("array_length", "var a = [1,2,3]; function f(){ return a.length; } print(f());", "3"),
    ("array_length_loop", "var a = [1,2,3,4]; function f(){ var s = 0; for (var i = 0; i < a.length; i = i + 1) { s = s + a[i]; } return s; } print(f());", "10"),
    ("object_length", "var o = { length: 4 }; function f(){ return o.length; } print(f());", "4"),
    ("object_field", "var o = { v: 5 }; function f(){ return typeof o.v; } print(f());", "number"),
    ("string_length", "var s = \"abc\"; function f(){ return s.length; } print(f());", "3"),
    ("string_toString_typeof", "var s = \"abc\"; function f(){ return typeof s.toString; } print(f());", "function"),
];

/// Every program in the battery, on every tier.
#[test]
fn primitive_receiver_read_matches_node_on_every_tier() {
    check_all(&CASES);
}

/// The reported shape on its own, so a failure names it directly: node prints
/// `function function function undefined`.
#[test]
fn reported_number_and_boolean_repro() {
    let Some(jx) = binary() else { return };
    let src = "var n = 5;\n\
               function a(){ return typeof n.toString; }\n\
               function b(){ return typeof n.toFixed; }\n\
               function c(){ return typeof n.length; }\n\
               print(a(), b(), c());\n";
    for tier in STRICT_TIERS {
        expect_exact(&jx, tier, "reported", src, "function function undefined");
    }
    for tier in DECLINE_TIERS {
        expect_exact_or_clean_decline(&jx, tier, "reported", src, "function function undefined");
    }
}

/// The refusal must not swallow what this subset *does* answer natively:
/// `.length` on an array or an object (and a string's own `.length`) still has
/// to answer with **exit 0 on `--tier=legacy-native-only`** — a decline there
/// would mean the rule is too broad and the kernels' array walks lost their
/// native path.
#[test]
fn array_object_and_string_length_stay_on_the_native_path() {
    let Some(jx) = binary() else { return };
    for (name, src, want) in [
        ("array_length_native", "var a = [1,2,3]; function f(){ return a.length; } print(f());", "3"),
        (
            "array_length_walk_native",
            "var a = [1,2,3,4]; function f(){ var s = 0; for (var i = 0; i < a.length; i = i + 1) { s = s + a[i]; } return s; } print(f());",
            "10",
        ),
        (
            "array_length_grow_native",
            "function f(){ var a = []; for (var i = 0; i < 5; i = i + 1) { a[i] = i; } return a.length; } print(f());",
            "5",
        ),
        // NOTE: an object's own `length` field is *not* in this list: the
        // `.length` arm refuses every non-array receiver today
        // ("`.length` is only supported on arrays"), which is pre-existing and
        // unrelated to this fix (the `object_length` case in `CASES` only
        // requires the correct value, which the VM answers).
        ("string_length_native", "var s = \"abc\"; function f(){ return s.length; } print(f());", "3"),
        ("field_read_native", "var o = { v: 5 }; function f(){ return o.v + 1; } print(f());", "6"),
    ] {
        // Required, not merely allowed.
        expect_exact(&jx, "--tier=legacy-native-only", name, src, want);
        for tier in STRICT_TIERS {
            expect_exact(&jx, tier, name, src, want);
        }
    }
}

/// A patched **numeric** index on `Number.prototype` (`n[0]`). The lowering now
/// refuses the read, so the answer comes from the VM — which honours the patch
/// and matches node (`7`). `reference-only` is a separate interpreter that does
/// not consult a numeric prototype key here (pre-existing, not part of this
/// fix), so it is checked for "no wrong value" only.
#[test]
fn patched_numeric_index_answers_like_node_where_the_vm_does() {
    let Some(jx) = binary() else { return };
    let src = "Number.prototype[0] = 7; var n = 5; function f(){ return n[0]; } print(f());";
    for tier in ["", "--tier=hybrid", "--tier=vm-only"] {
        expect_exact(&jx, tier, "patch_index", src, "7");
    }
    for tier in DECLINE_TIERS {
        expect_exact_or_clean_decline(&jx, tier, "patch_index", src, "7");
    }
    let run = run_tier(&jx, "--tier=reference-only", src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "patch_index [reference-only]: must never signal or hang, got {}",
        run.describe()
    );
    if matches!(run.outcome, Outcome::Ok) {
        assert_eq!(
            run.out(),
            "undefined",
            "patch_index [reference-only]: the reference interpreter's answer changed — \
             re-check whether it now matches node (`7`)"
        );
    }
}

/// The answer does not depend on how many times the program runs.
#[test]
fn primitive_receiver_read_is_deterministic() {
    let Some(jx) = binary() else { return };
    let src = "var n = 5;\n\
               function a(){ return typeof n.toString; }\n\
               function b(){ return typeof n.foo; }\n\
               function c(){ return n.toString === undefined; }\n\
               for (var i = 0; i < 3; i = i + 1) { print(a() + \" \" + b() + \" \" + c()); }\n";
    let want = "function undefined false function undefined false function undefined false";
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
