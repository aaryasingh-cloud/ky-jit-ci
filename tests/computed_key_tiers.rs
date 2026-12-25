//! Tier parity for a **computed property key whose value is a runtime value**
//! — `o[K]` with `K` a number held in a variable, a parameter or a call
//! result — plus the string and element-key forms it has to agree with.
//!
//! The bug this pins: on the default (native) tier the computed-key read on a
//! *statically shaped object* dispatched a runtime **integer** key against the
//! shape's integer field names and then answered the merge with the raw
//! register word. So a string-valued field printed its **pointer**
//! (`var K=2; var o={2:"two"}; print(o[K])` printed `128654195437776`), a
//! double-valued field printed its IEEE-754 bits, a miss printed the bare
//! `undefined` sentinel `1`, and `o[K] === "two"` answered `false`. The
//! numeric-key read is now a clean refusal (see
//! `AstLowerer::lower_dynamic_int_field_load`), so `<main>` runs on the
//! bytecode VM, which performs ToPropertyKey, the own-property lookup and the
//! prototype walk exactly.
//!
//! Every expected value below was taken from node v22.24.0 on the identical
//! source (node is never spawned from this suite). The binary is located via
//! `CARGO_TARGET_DIR`; if it is absent every test prints `SKIP` and returns,
//! so `cargo test` never fails merely because the binary was not built.
//!
//! `--tier=legacy-native-only` and `--tier=metal-only` are *declining* tiers:
//! a clean non-zero exit (the lowering refusing the program) is accepted, but a
//! wrong value never is.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(30);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

/// Tiers that must answer the exact node value.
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
    let dir = std::env::temp_dir().join("jx_computed_key_tiers");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "ck_{}_{}_{}.js",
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

/// Every computed-key program in the battery, on every tier.
#[test]
fn computed_keys_match_node_on_every_tier() {
    check_all(CASES);
}

/// The reported shape on its own, so a failure names it directly: a runtime
/// numeric key that hits a string-valued field must print the *value*.
#[test]
fn reported_pointer_for_numeric_key() {
    let Some(jx) = binary() else { return };
    for (src, want) in [
        (
            "var K = 2;\nvar o = {2:\"two\",5:\"five\"};\nprint(o[K]);\nprint(o[K+3]);\n",
            "two five",
        ),
        (
            "var K = 2;\nvar o = {2:\"two\",5:\"five\"};\nprint(o[K]);\n",
            "two",
        ),
        (
            "var K = 9;\nvar o = {2:\"two\",5:\"five\"};\nprint(o[K]);\n",
            "undefined",
        ),
    ] {
        for tier in STRICT_TIERS {
            expect_exact(&jx, tier, "reported", src, want);
        }
        for tier in DECLINE_TIERS {
            expect_exact_or_clean_decline(&jx, tier, "reported", src, want);
        }
    }
}

/// `(name, source, node v22.24.0 output)` — every value below is node's.
const CASES: &[Case] = &[
    (
        "int_hit",
        r##"var K = 2; var o = {2:"two",5:"five"}; print(o[K]);"##,
        "two",
    ),
    (
        "int_hit_second",
        r##"var K = 5; var o = {2:"two",5:"five"}; print(o[K]);"##,
        "five",
    ),
    (
        "int_miss",
        r##"var K = 9; var o = {2:"two",5:"five"}; print(o[K]);"##,
        "undefined",
    ),
    (
        "int_plus3",
        r##"var K = 2; var o = {2:"two",5:"five"}; print(o[K+3]);"##,
        "five",
    ),
    (
        "int_plus3_miss",
        r##"var K = 2; var o = {2:"two",5:"five"}; print(o[K+4]);"##,
        "undefined",
    ),
    (
        "int_zero",
        r##"var K = 0; var o = {0:"zero",1:"one"}; print(o[K]);"##,
        "zero",
    ),
    (
        "int_neg",
        r##"var K = -1; var o = {0:"zero","-1":"minus"}; print(o[K]);"##,
        "minus",
    ),
    (
        "int_neg_miss",
        r##"var K = -2; var o = {0:"zero","-1":"minus"}; print(o[K]);"##,
        "undefined",
    ),
    (
        "int_negzero",
        r##"var K = -0; var o = {0:"zero"}; print(o[K]);"##,
        "zero",
    ),
    (
        "float_int",
        r##"var K = 2.0; var o = {2:"two"}; print(o[K]);"##,
        "two",
    ),
    (
        "float_frac",
        r##"var K = 2.5; var o = {2:"two"}; print(o[K]);"##,
        "undefined",
    ),
    (
        "float_nan",
        r##"var K = 0/0; var o = {0:"zero"}; print(o[K]);"##,
        "undefined",
    ),
    (
        "float_inf",
        r##"var K = 1/0; var o = {0:"zero"}; print(o[K]);"##,
        "undefined",
    ),
    (
        "float_large",
        r##"var K = 4294967296; var o = {0:"zero"}; print(o[K]);"##,
        "undefined",
    ),
    (
        "float_huge",
        r##"var K = 1e21; var o = {0:"zero"}; print(o[K]);"##,
        "undefined",
    ),
    (
        "int_big",
        r##"var K = 2147483647; var o = {0:"zero"}; print(o[K]);"##,
        "undefined",
    ),
    (
        "int_deep_negative",
        r##"var K = -2147483648; var o = {0:"zero"}; print(o[K]);"##,
        "undefined",
    ),
    (
        "int_fields_int",
        r##"var K = 2; var o = {2:7,5:9}; print(o[K]);"##,
        "7",
    ),
    (
        "int_fields_int_miss",
        r##"var K = 3; var o = {2:7,5:9}; print(o[K]);"##,
        "undefined",
    ),
    (
        "int_fields_double",
        r##"var K = 5; var o = {2:1.5,5:2.5}; print(o[K]);"##,
        "2.5",
    ),
    (
        "int_fields_double_miss",
        r##"var K = 6; var o = {2:1.5,5:2.5}; print(o[K]);"##,
        "undefined",
    ),
    (
        "int_nonnumeric_shape",
        r##"var K = 2; var o = {a:1,b:2}; print(o[K]);"##,
        "undefined",
    ),
    (
        "int_padded_name",
        r##"var K = 1; var o = {"01":"padded",1:"one"}; print(o[K]);"##,
        "one",
    ),
    (
        "str_key_lit",
        r##"var o = {2:"two",5:"five"}; print(o["5"]);"##,
        "five",
    ),
    (
        "str_key_var",
        r##"var K = "2"; var o = {2:"two",5:"five"}; print(o[K]);"##,
        "two",
    ),
    (
        "str_key_var_miss",
        r##"var K = "z"; var o = {2:"two",5:"five"}; print(o[K]);"##,
        "undefined",
    ),
    (
        "key_from_call",
        r##"function key() { return 5; } var o = {2:"two",5:"five"}; print(o[key()]);"##,
        "five",
    ),
    (
        "key_from_param",
        r##"function at(o, k) { return o[k]; } var o = {2:"two",5:"five"}; print(at(o, 5));"##,
        "five",
    ),
    (
        "key_from_param_miss",
        r##"function at(o, k) { return o[k]; } var o = {2:"two",5:"five"}; print(at(o, 7));"##,
        "undefined",
    ),
    (
        "loop_all",
        r##"var o = {0:"a",1:"b",2:"c"}; var out = ""; for (var i = 0; i < 3; i++) out = out + o[i]; print(out);"##,
        "abc",
    ),
    (
        "loop_miss",
        r##"var o = {0:"a",1:"b"}; var out = ""; for (var i = 0; i < 4; i++) out = out + o[i]; print(out);"##,
        "abundefinedundefined",
    ),
    (
        "loop_counter",
        r##"var o = {0:1,1:2,2:3}; var s = 0; for (var i = 0; i < 3; i++) s = s + o[i]; print(s);"##,
        "6",
    ),
    (
        "arr_int_var",
        r##"var a = [10,20,30]; var K = 1; print(a[K]);"##,
        "20",
    ),
    (
        "arr_int_oob",
        r##"var a = [10,20,30]; var K = 5; print(a[K]);"##,
        "undefined",
    ),
    (
        "arr_float_var",
        r##"var a = [10,20,30]; var K = 2.0; print(a[K]);"##,
        "30",
    ),
    (
        "arr_float_frac",
        r##"var a = [10,20,30]; var K = 1.5; print(a[K]);"##,
        "undefined",
    ),
    (
        "arr_neg_var",
        r##"var a = [10,20,30]; var K = -1; print(a[K]);"##,
        "undefined",
    ),
    (
        "arr_loop",
        r##"var a = [1,2,3]; var s = 0; for (var i = 0; i < 3; i++) s = s + a[i]; print(s);"##,
        "6",
    ),
    (
        "f64_int_var",
        r##"var t = new Float64Array(3); t[1] = 2.5; var K = 1; print(t[K]);"##,
        "2.5",
    ),
    (
        "f64_oob",
        r##"var t = new Float64Array(3); t[1] = 2.5; var K = 5; print(String(t[K]));"##,
        "undefined",
    ),
    (
        "typeof_hit",
        r##"var K = 2; var o = {2:"two"}; print(typeof o[K]);"##,
        "string",
    ),
    (
        "typeof_miss",
        r##"var K = 9; var o = {2:"two"}; print(typeof o[K]);"##,
        "undefined",
    ),
    (
        "eq_undef_hit",
        r##"var K = 2; var o = {2:"two"}; print(o[K] === undefined);"##,
        "false",
    ),
    (
        "eq_undef_miss",
        r##"var K = 9; var o = {2:"two"}; print(o[K] === undefined);"##,
        "true",
    ),
    (
        "eq_str_hit",
        r##"var K = 2; var o = {2:"two"}; print(o[K] === "two");"##,
        "true",
    ),
    (
        "eq_str_miss",
        r##"var K = 9; var o = {2:"two"}; print(o[K] === "two");"##,
        "false",
    ),
    (
        "bind_hit",
        r##"var K = 5; var o = {2:"two",5:"five"}; var v = o[K]; print(v);"##,
        "five",
    ),
    (
        "bind_miss",
        r##"var K = 6; var o = {2:"two",5:"five"}; var v = o[K]; print(v);"##,
        "undefined",
    ),
    (
        "concat_hit",
        r##"var K = 2; var o = {2:"two"}; print("v=" + o[K]);"##,
        "v=two",
    ),
    (
        "concat_miss",
        r##"var K = 9; var o = {2:"two"}; print("v=" + o[K]);"##,
        "v=undefined",
    ),
    (
        "string_recv_hit",
        r##"var s = "abc"; var K = 1; print(s[K]);"##,
        "b",
    ),
    (
        "string_recv_miss",
        r##"var s = "abc"; var K = 9; print(s[K]);"##,
        "undefined",
    ),
    (
        "string_recv_typeof",
        r##"var s = "abc"; var K = 9; print(typeof s[K]);"##,
        "undefined",
    ),
    (
        "two_keys",
        r##"var o = {2:"two",5:"five"}; var K = 2; print(o[K]); print(o[K+3]);"##,
        "two five",
    ),
    (
        "to_prop_key_int",
        r##"var K = 2; var o = {}; o[K] = "two"; print(o["2"]);"##,
        "two",
    ),
    (
        "to_prop_key_var",
        r##"var K = 2; var o = {2:"two"}; print(o[K]); print(o[String(K)]);"##,
        "two two",
    ),
    (
        "store_int_key",
        r##"var K = 2; var o = {2:"two"}; o[K] = "X"; print(o[2]);"##,
        "X",
    ),
    (
        "store_int_miss",
        r##"var K = 7; var o = {2:"two"}; o[K] = "X"; print(o[7]);"##,
        "X",
    ),
    (
        "nested_read",
        r##"var K = 2; var o = {2:{5:"deep"}}; print(o[K][5]);"##,
        "deep",
    ),
    (
        "loop_inside_fn",
        r##"function sum(o) { var s = 0; for (var i = 0; i < 3; i++) s = s + o[i]; return s; } print(sum({0:4,1:5,2:6}));"##,
        "15",
    ),
    (
        "read_after_write",
        r##"var K = 2; var o = {2:"two"}; print(o[K]); o[K] = "TWO"; print(o[2]);"##,
        "two TWO",
    ),
    (
        "computed_in_cond",
        r##"var K = 2; var o = {2:"two"}; if (o[K] === "two") print("yes"); else print("no");"##,
        "yes",
    ),
];
