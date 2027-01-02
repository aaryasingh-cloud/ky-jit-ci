//! Tier parity for a **string index read with a runtime index** — `s[i]`
//! where `i` is a parameter, a variable, a call result or a coerced value.
//!
//! The bug this pins: on the default (native) tier a runtime string index was
//! lowered to `jx_str_charat` and the result typed `Latin1String`, but the
//! helper answers the `undefined` *sentinel* (`1`) when the index falls
//! outside the text. The value was carried as a bare pointer with no tag, so
//! the three consumers that decide from the **static type** answered the
//! character case for a miss:
//!
//! ```text
//! var s = "abc"; function f(j){ return typeof s[j]; }
//! print(f(5));            // native: "string"  node: "undefined"
//! print(s[5] === undefined);   // native: false     node: true
//! print(s[5].length);          // native: 0         node: throws TypeError
//! ```
//!
//! The same mis-typing answered the *index* incorrectly for the coercions node
//! performs before the lookup (`s[1.5]`, `s[true]`, `s["1"]` are property keys,
//! not indices), and `s[5] + 1` answered the text `"undefined1"` where node
//! coerces `undefined` to NaN.
//!
//! The runtime-index read is now a clean refusal (`AstLowerer::
//! lower_string_charat`) unless the index's proven range lies inside a
//! compile-time-known ASCII text, and `type_of` types the unproven read
//! `JxValue` instead of a string. So `<main>` runs on the bytecode VM, which
//! performs ToPropertyKey, the own-property lookup and the prototype walk
//! exactly. The fold paths (`s[1]` with known text, `s[99]` past the end) are
//! untouched.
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
    let dir = std::env::temp_dir().join("jx_strindex_tiers");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "si_{}_{}_{}.js",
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

/// A tier that must raise the same error node raises, after the same output.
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

/// A declining tier on a program node *throws* on: a clean exit is a decline,
/// a non-zero exit may be the throw itself — but a value must never be
/// printed in its place.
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

/// Every runtime-string-index program in the battery, on every tier.
#[test]
fn runtime_string_index_matches_node_on_every_tier() {
    check_all(&CASES);
}

/// The programs node throws on (`undefined.length`) must throw the same error,
/// not answer a value.
#[test]
fn runtime_string_index_oob_throws_like_node() {
    check_all_throw(&THROW_CASES);
}

/// The reported shape on its own, so a failure names it directly.
#[test]
fn reported_typeof_equality_and_length() {
    let Some(jx) = binary() else { return };
    // The exact repro from the bug report: in range, out of range, and the
    // `.length` that must throw. node prints `string false` / `undefined true`
    // / `TypeError`.
    let src = "var s=\"abc\"; var i=1;\n\
               print(typeof s[i], s[i]===undefined);\n\
               i=5;\n\
               print(typeof s[i], s[i]===undefined);\n\
               try{print(s[i].length)}catch(e){print(e.name)}\n";
    for tier in STRICT_TIERS {
        expect_exact(
            &jx,
            tier,
            "reported",
            src,
            "string false undefined true TypeError",
        );
    }
    for tier in DECLINE_TIERS {
        expect_exact_or_clean_decline(
            &jx,
            tier,
            "reported",
            src,
            "string false undefined true TypeError",
        );
    }
}

/// The exact fast path the refusal keeps: an index whose proven range lies
/// inside a compile-time-known ASCII text still reads the character natively,
/// and stays exact for the consumers that read its static type.
#[test]
fn provably_in_bounds_index_stays_exact() {
    let Some(jx) = binary() else { return };
    for (src, want) in [
        ("var s=\"abc\"; var i=0; print(s[i]);", "a"),
        ("var s=\"abc\"; var i=2; print(s[i], s[i].length, typeof s[i]);", "c 1 string"),
        ("var s=\"abc\"; var i=2; print(s[i] === \"c\", s[i] === undefined);", "true false"),
        // Folded: a compile-time index and a compile-time text.
        ("let s=\"abcde\"; print(s[0], s[4], s[99], s[-1]);", "a e undefined undefined"),
        // Folded: the index is a constant, so an out-of-range one is `undefined`.
        ("print(\"xyz\"[9] === undefined, typeof \"xyz\"[9]);", "true undefined"),
    ] {
        for tier in STRICT_TIERS {
            expect_exact(&jx, tier, "in_bounds", src, want);
        }
        for tier in DECLINE_TIERS {
            expect_exact_or_clean_decline(&jx, tier, "in_bounds", src, want);
        }
    }
}

/// Determinism: a leaked pointer would differ run to run.
#[test]
fn runtime_string_index_is_deterministic() {
    let Some(jx) = binary() else { return };
    let src = "var s=\"hello\"; function f(j){ return s[j]; } function t(j){ return typeof s[j]; } \
               print(f(1), f(9), t(1), t(9));";
    let first = run_tier(&jx, "", src);
    assert!(
        matches!(first.outcome, Outcome::Ok),
        "determinism probe must run, got {}",
        first.describe()
    );
    for _ in 0..4 {
        let again = run_tier(&jx, "", src);
        assert_eq!(again.stdout, first.stdout, "nondeterministic stdout");
    }
}

const CASES: [Case; 57] = [
    ("typeof_in", "var s = \"abc\"; function f(j) { return typeof s[j]; } print(f(1));", "string"),
    ("typeof_oob", "var s = \"abc\"; function f(j) { return typeof s[j]; } print(f(5));", "undefined"),
    ("typeof_neg", "var s = \"abc\"; function f(j) { return typeof s[j]; } print(f(-1));", "undefined"),
    ("typeof_both", "var s = \"abc\"; function f(j) { return typeof s[j]; } print(f(1)); print(f(5));", "string undefined"),
    ("typeof_cmp", "var s = \"abc\"; function f(j) { return typeof s[j] === \"string\"; } print(f(1)); print(f(5));", "true false"),
    ("typeof_global_idx", "var s = \"abc\"; var i = 5; function f() { return typeof s[i]; } print(f());", "undefined"),
    ("typeof_local", "function h() { var t = \"abc\"; var j = 5; return typeof t[j]; } print(h());", "undefined"),
    ("eq_in", "var s = \"abc\"; function f(j) { return s[j] === undefined; } print(f(1));", "false"),
    ("eq_oob", "var s = \"abc\"; function f(j) { return s[j] === undefined; } print(f(5));", "true"),
    ("eq_neg", "var s = \"abc\"; function f(j) { return s[j] === undefined; } print(f(-1));", "true"),
    ("eq_ne", "var s = \"abc\"; function f(j) { return s[j] !== undefined; } print(f(1)); print(f(5));", "true false"),
    ("eq_cond", "var s = \"abc\"; function f(j) { if (s[j] === undefined) { return \"u\"; } return \"n\"; } print(f(1)); print(f(5));", "n u"),
    ("len_in", "var s = \"abc\"; function f(j) { return s[j].length; } print(f(1));", "1"),
    ("coded_in", "var s = \"abc\"; function f(j) { return s[j].charCodeAt(0); } print(f(1));", "98"),
    ("val_in", "var s = \"abc\"; function f(j) { return s[j]; } print(f(1));", "b"),
    ("val_oob", "var s = \"abc\"; function f(j) { return s[j]; } print(f(5));", "undefined"),
    ("val_neg", "var s = \"abc\"; function f(j) { return s[j]; } print(f(-1));", "undefined"),
    ("concat_in", "var s = \"abc\"; function f(j) { return \"x\" + s[j]; } print(f(1));", "xb"),
    ("concat_oob", "var s = \"abc\"; function f(j) { return \"x\" + s[j]; } print(f(5));", "xundefined"),
    ("concat_left_oob", "var s = \"abc\"; function f(j) { return s[j] + 1; } print(f(5));", "NaN"),
    ("concat_num_oob", "var s = \"abc\"; function f(j) { return 1 + s[j]; } print(f(5));", "NaN"),
    ("cmp_oob", "var s = \"abc\"; function f(j) { return s[j] < \"b\"; } print(f(99));", "false"),
    ("eq_lit_in", "var s = \"abc\"; function f(j) { return s[j] === \"b\"; } print(f(1)); print(f(5));", "true false"),
    ("float_frac", "var s = \"abc\"; function g(j) { return s[j]; } print(g(1.5));", "undefined"),
    ("float_whole", "var s = \"abc\"; function g(j) { return s[j]; } print(g(1.0));", "b"),
    ("nan_idx", "var s = \"abc\"; function g(j) { return s[j]; } print(g(0 / 0));", "undefined"),
    ("inf_idx", "var s = \"abc\"; function g(j) { return s[j]; } print(g(1 / 0));", "undefined"),
    ("ninf_idx", "var s = \"abc\"; function g(j) { return s[j]; } print(g(-1 / 0));", "undefined"),
    ("big_idx", "var s = \"abc\"; function g(j) { return s[j]; } print(g(4294967296));", "undefined"),
    ("huge_idx", "var s = \"abc\"; function g(j) { return s[j]; } print(g(1e21));", "undefined"),
    ("negzero", "var s = \"abc\"; function g(j) { return s[j]; } print(g(-0));", "a"),
    ("i32_min", "var s = \"abc\"; function f(j) { return typeof s[j]; } print(f(-2147483648));", "undefined"),
    ("i32_max", "var s = \"abc\"; function f(j) { return typeof s[j]; } print(f(2147483647));", "undefined"),
    ("bool_idx", "var s = \"abc\"; function g(j) { return s[j]; } print(g(true));", "undefined"),
    ("strkey_lit", "var s = \"abc\"; print(s[\"1\"]);", "b"),
    ("strkey_var", "var s = \"abc\"; function f(k) { return s[k]; } print(f(\"1\"));", "b"),
    ("strkey_miss", "var s = \"abc\"; function f(k) { return s[k]; } print(f(\"5\"));", "undefined"),
    ("field_receiver", "var o = { s: \"abc\" }; function f(j) { return typeof o.s[j]; } print(f(1)); print(f(5));", "string undefined"),
    ("elem_receiver", "var a = [\"abc\"]; function f(j) { return typeof a[0][j]; } print(f(1)); print(f(5));", "string undefined"),
    ("field_receiver_eq", "var o = { s: \"abc\" }; function f(j) { return o.s[j] === undefined; } print(f(1)); print(f(5));", "false true"),
    ("lit_in", "print(\"xyz\"[1]);", "y"),
    ("lit_oob", "print(\"xyz\"[9]);", "undefined"),
    ("lit_eq", "print(\"abc\"[99] === undefined);", "true"),
    ("param_in", "function at(s, i) { return s[i]; } print(at(\"world\", 2));", "r"),
    ("param_oob", "function at(s, i) { return s[i]; } print(at(\"world\", 9));", "undefined"),
    ("param_typeof", "function at(s, i) { return typeof s[i]; } print(at(\"world\", 2)); print(at(\"world\", 9));", "string undefined"),
    ("param_eq", "function at(s, i) { return s[i] === undefined; } print(at(\"world\", 2)); print(at(\"world\", 9));", "false true"),
    ("loop_walk", "var s = \"abcdef\"; var out = \"\"; for (var i = 0; i < s.length; i = i + 1) { out = out + s[i]; } print(out);", "abcdef"),
    ("loop_count", "var s = \"hello\"; function f() { var c = 0; for (var i = 0; i < s.length; i = i + 1) { if (s[i] === \"l\") { c = c + 1; } } return c; } print(f());", "2"),
    ("loop_truthy", "var s = \"aba\"; function f() { var c = 0; for (var i = 0; i < s.length; i = i + 1) { if (s[i]) { c = c + 1; } } return c; } print(f());", "3"),
    ("field_store", "var s = \"abc\"; function f(j) { var o = { a: s[j] }; return o.a; } print(f(1)); print(f(5));", "b undefined"),
    ("arr_store", "var s = \"abc\"; function f(j) { var a = [s[j]]; return a[0]; } print(f(1)); print(f(5));", "b undefined"),
    ("call_ret", "var s = \"abc\"; function at(j) { return s[j]; } print(at(1)); print(at(5));", "b undefined"),
    ("binding_typeof", "var s = \"abc\"; function f(j) { var c = s[j]; return typeof c; } print(f(1)); print(f(5));", "string undefined"),
    ("binding_eq", "var s = \"abc\"; function f(j) { var c = s[j]; return c === undefined; } print(f(1)); print(f(5));", "false true"),
    // A range-proven index (`j & 1` is 0 or 1) into a known text stays on the
    // native character path, and is exact because the range proves it inside.
    ("ranged_in_bounds", "var s = \"abc\"; function f(j) { var i = j & 1; return s[i]; } print(f(1), f(5));", "b b"),
    ("ranged_typeof", "var s = \"abc\"; function f(j) { var i = j & 1; return typeof s[i]; } print(f(1), f(5));", "string string"),
];

const THROW_CASES: [ThrowCase; 8] = [
    ("len_oob", "var s = \"abc\"; function f(j) { return s[j].length; } print(f(5)); print(\"after\");", "", "TypeError"),
    ("len_neg", "var s = \"abc\"; function f(j) { return s[j].length; } print(f(-1));", "", "TypeError"),
    ("coded_oob", "var s = \"abc\"; function f(j) { return s[j].charCodeAt(0); } print(f(5));", "", "TypeError"),
    ("upper_oob", "var s = \"abc\"; function f(j) { return s[j].toUpperCase(); } print(f(5));", "", "TypeError"),
    ("nested_oob", "var s = \"abc\"; function f(j) { return s[j][0]; } print(f(5));", "", "TypeError"),
    ("strkey_len", "var s = \"abc\"; function f(k) { return s[k].length; } print(f(\"5\"));", "", "TypeError"),
    ("binding_len", "var s = \"abc\"; function f(j) { var c = s[j]; return c.length; } print(f(1)); print(f(5));", "1", "TypeError"),
    ("field_receiver_len", "var o = { s: \"abc\" }; function f(j) { return o.s[j].length; } print(f(5));", "", "TypeError"),
];
