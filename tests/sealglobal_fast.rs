//! `Object.seal|freeze|preventExtensions(globalThis)` while the baseline
//! (Tier-1) lane has a frame parked.
//!
//! The baseline lane publishes its register transfer object on the global
//! record for the duration of every parked operation (`HOLDER_KEY` in
//! `src/backend/baseline/mod.rs`). That publication used to be a *guest-visible*
//! property named `baseline-frame`, so a program that hardened its own realm
//! from inside a parked operation — `Object.seal(globalThis)` is the smallest
//! such program — made the transfer slot non-configurable together with every
//! other own property; the post-op delete then refused, the record kept that
//! park's transfer object (a whole register file) for good, every later publish
//! read a stale object, and the identity read-back (the guard that stops another
//! frame's registers from answering a resumed operation) correctly failed —
//! which surfaced as **a valid program refused**:
//!
//! ```text
//! $ jx a13.js            # var s="abc"; Object.seal(globalThis);
//!                        # print(s.length); print(s.toUpperCase());
//! jx: native: … | vm: Tier-1 declined after observable work      (exit 1)
//! $ jx --tier=vm-only a13.js
//! 3
//! ABC
//! ```
//!
//! The slot is now an engine-internal `«baseline-frame»` field: the VM's own-key
//! enumeration and its integrity key walk both skip `«`-prefixed fields, so no
//! guest can observe the slot, take a descriptor snapshot of it, or harden it,
//! and publishing it no longer depends on the record's `[[Extensible]]`. The
//! channel cannot be poisoned by anything the guest does to `globalThis`.
//!
//! Four programs, each hardening the realm once (seal/freeze are irreversible,
//! so they cannot share a process) and then exercising the parked lane. Every
//! expected value is the `node` v22 answer for the identical source and is also
//! what `--tier=vm-only` prints. Each program runs on the default tier, on
//! `--tier=hybrid`, on `--tier=vm-only`, on the default tier with the
//! per-function native lane forced (`JX_GRANULAR_FALLBACK=1`, so the parked path
//! really runs) and on the transfer channel's A/B opt-out
//! (`JX_PARK_SLOT_CACHE=0`). All five must print the same thing and exit 0, with
//! every expected token exactly once — a replay after a committed effect would
//! duplicate output, which is the failure mode this pins against.
//!
//! If the `jx` binary is not present every test prints `SKIP` and returns.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget for a single program. The suite is deliberately a handful
/// of programs: CI runs the *unoptimised* `jx` here, where a parked operation
/// costs an order of magnitude more than in the release artifact these answers
/// were measured on, and the shard wraps each test target in a 300 s cap.
const TIMEOUT: Duration = Duration::from_secs(200);
/// Poll granularity while waiting for a child.
const POLL: Duration = Duration::from_millis(5);

/// `print` in jx, `console.log` in node — without ever *declaring* `print`,
/// which would shadow jx's own global.
const PRELUDE: &str = "\
var OUT; \
if (typeof print === 'function') { OUT = print; } \
else { OUT = function(){ var a=[]; for (var i=0;i<arguments.length;i++) a.push(String(arguments[i])); console.log(a.join(' ')); }; }\n";

/// Forces the per-function native lane, so operations really park.
const FORCE_NATIVE: (&str, &str) = ("JX_GRANULAR_FALLBACK", "1");
/// The transfer channel's A/B opt-out (the historical property path).
const ARM_STOCK: (&str, &str) = ("JX_PARK_SLOT_CACHE", "0");

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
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
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out().replace('\n', " | ")),
            Outcome::Err(c) => format!(
                "exited {c}, printed `{}`, stderr `{}`",
                self.out().replace('\n', " | "),
                self.stderr
                    .lines()
                    .rev()
                    .take(2)
                    .collect::<Vec<_>>()
                    .join(" | ")
            ),
            Outcome::Signal(s) => format!("died with signal {s}, stderr `{}`", self.stderr),
            Outcome::Hang => "timed out".to_string(),
        }
    }

    /// `vm_op_calls=` from the driver's granular stats line, when the build has
    /// a per-function native tier. `None` means "this build cannot park".
    fn vm_op_calls(&self) -> Option<u64> {
        let line = self.stderr.lines().find(|l| l.contains("JX-GRANULAR-STATS"))?;
        line.split_whitespace()
            .find_map(|f| f.strip_prefix("vm_op_calls="))
            .and_then(|v| v.parse().ok())
    }
}

fn binary() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = option_env!("CARGO_BIN_EXE_jx") {
        candidates.push(PathBuf::from(p));
    }
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            candidates.push(PathBuf::from(&dir).join("release").join("jx"));
            candidates.push(PathBuf::from(&dir).join("debug").join("jx"));
        }
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        let base = PathBuf::from(m);
        candidates.push(base.join("target").join("release").join("jx"));
        candidates.push(base.join("target").join("debug").join("jx"));
    }
    candidates.push(PathBuf::from("target/release/jx"));
    candidates.push(PathBuf::from("target/debug/jx"));
    for p in candidates {
        if p.is_file() {
            return Some(p);
        }
    }
    println!("SKIP: jx binary not found");
    None
}

fn scratch(tag: &str, src: &str) -> Option<PathBuf> {
    let dir = std::env::temp_dir().join("jx_sealglobal_fast");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("sg_{}_{}_{}.js", std::process::id(), n, tag));
    std::fs::write(&path, src).ok()?;
    Some(path)
}

/// Run one program under the given tier argument (`None` = the default tier)
/// and environment additions.
fn run_with(jx: &Path, tier: Option<&str>, env: &[(&str, &str)], tag: &str, src: &str) -> Run {
    let Some(path) = scratch(tag, src) else {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    };
    let mut cmd = Command::new(jx);
    if let Some(t) = tier {
        cmd.arg(t);
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.arg(&path).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {e}"),
            };
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                use std::io::Read;
                use std::os::unix::process::ExitStatusExt;
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut stdout);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut stderr);
                }
                let _ = std::fs::remove_file(&path);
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
                    let _ = std::fs::remove_file(&path);
                    return Run {
                        outcome: Outcome::Hang,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                return Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("could not wait for jx: {e}"),
                };
            }
        }
    }
}

/// One program plus the exact output `node`/`--tier=vm-only` produce.
struct Case {
    name: &'static str,
    body: &'static str,
    want: &'static str,
    /// Does this program make the per-function native lane park? (Every program
    /// here does at least one non-inlined operation; the assertion is only made
    /// on builds that report the counter.)
    parks: bool,
}

/// The lanes every case is pushed through: `(label, tier arg, env)`.
fn lanes() -> Vec<(&'static str, Option<&'static str>, Vec<(&'static str, &'static str)>)> {
    vec![
        ("default", None, vec![]),
        ("hybrid", Some("--tier=hybrid"), vec![]),
        ("vm-only", Some("--tier=vm-only"), vec![]),
        ("granular", None, vec![FORCE_NATIVE]),
        ("stock-arm", None, vec![ARM_STOCK]),
    ]
}

fn cases() -> Vec<Case> {
    vec![
        // The reported repro, in one process: reads before the seal, the seal
        // itself (which runs *inside* a parked operation), then reads, an
        // integrity query, the own-key leak check, a long run of parked
        // operations on the now non-extensible record, and array mutation that
        // must apply exactly once.
        //
        // `before 1` / `after 2` is the no-double-apply witness: the increment
        // before the hardening commits once, the increment after it commits
        // once, and each print appears exactly once.
        Case {
            name: "seal_mid_program",
            body: "var s = 'abc';\n\
                   var n = 0;\n\
                   var proxy = new Proxy({ value: 7 }, {});\n\
                   var o = Object.create(proxy);\n\
                   var a = [];\n\
                   function run(o, k) { var t = 0; for (var i = 0; i < k; i++) t += o.value; return t; }\n\
                   OUT('read ' + s.length + ' ' + s.toUpperCase());\n\
                   n = n + 1;\n\
                   OUT('before ' + n);\n\
                   Object.seal(globalThis);\n\
                   n = n + 1;\n\
                   OUT('after ' + n);\n\
                   OUT('pred ' + Object.isSealed(globalThis) + ' ' + Object.isFrozen(globalThis) + ' ' + Object.isExtensible(globalThis));\n\
                   OUT('keys ' + Object.getOwnPropertyNames(globalThis).indexOf('baseline-frame'));\n\
                   OUT('in ' + ('baseline-frame' in globalThis));\n\
                   OUT('parks ' + run(o, 12) + ' ' + run(o, 2));\n\
                   a.push(1);\n\
                   a.push(2);\n\
                   OUT('push ' + a.length + ' ' + a.join(','));\n\
                   OUT('end ' + Object.isSealed(globalThis));\n",
            want: "read 3 ABC\nbefore 1\nafter 2\npred true false false\nkeys -1\nin false\nparks 84 14\npush 2 1,2\nend true",
            parks: true,
        },
        // Hardening from inside a function (a *nested* activation is the one
        // parked), then a Proxy trap that probes the global record **while a
        // frame is parked**: the transfer slot must be invisible, the realm must
        // report what the guest set, and the probe must push its three entries
        // exactly once (a replay would append a second triple).
        Case {
            name: "seal_in_function_then_probe_in_park",
            body: "var s = 'abc';\n\
                   var probe = [];\n\
                   var t = { value: 4 };\n\
                   var p = new Proxy(t, { get: function (tg, k) {\n\
                     probe.push(String('baseline-frame' in globalThis));\n\
                     probe.push(String(Object.isSealed(globalThis)));\n\
                     return tg[k];\n\
                   } });\n\
                   var o = Object.create(p);\n\
                   function run(o) { return o.value; }\n\
                   function harden() { Object.seal(globalThis); return 1; }\n\
                   OUT('call ' + harden());\n\
                   OUT('probe ' + run(o) + ' ' + probe.join(','));\n\
                   OUT('read ' + s.length + ' ' + s.toUpperCase());\n\
                   OUT('keys ' + Object.getOwnPropertyNames(globalThis).indexOf('baseline-frame'));\n\
                   OUT('end ' + Object.isSealed(globalThis));\n",
            want: "call 1\nprobe 4 false,true\nread 3 ABC\nkeys -1\nend true",
            parks: true,
        },
        // `Object.freeze` (also non-writable): `after 1` is node-exact — the
        // frozen global `n` silently rejects the second assignment in sloppy
        // code — and the parked lane must keep working afterwards.
        Case {
            name: "freeze_mid_program",
            body: "var s = 'abc';\n\
                   var n = 0;\n\
                   var proxy = new Proxy({ value: 5 }, {});\n\
                   var o = Object.create(proxy);\n\
                   function run(o, k) { var t = 0; for (var i = 0; i < k; i++) t += o.value; return t; }\n\
                   OUT('read ' + s.length + ' ' + s.toUpperCase());\n\
                   n = n + 1;\n\
                   OUT('before ' + n);\n\
                   Object.freeze(globalThis);\n\
                   OUT('after ' + n);\n\
                   OUT('pred ' + Object.isSealed(globalThis) + ' ' + Object.isFrozen(globalThis) + ' ' + Object.isExtensible(globalThis));\n\
                   OUT('keys ' + Object.getOwnPropertyNames(globalThis).indexOf('baseline-frame'));\n\
                   OUT('in ' + ('baseline-frame' in globalThis));\n\
                   OUT('parks ' + run(o, 6) + ' ' + run(o, 1));\n\
                   OUT('end ' + Object.isFrozen(globalThis));\n",
            want: "read 3 ABC\nbefore 1\nafter 1\npred true true false\nkeys -1\nin false\nparks 30 5\nend true",
            parks: true,
        },
        // `Object.preventExtensions`: no property is rewritten, but the record
        // can no longer take an own property — the case that made the old
        // publish fail outright (`vm_set_prop` refuses the transfer slot).
        Case {
            name: "prevent_extensions_mid_program",
            body: "var s = 'abc';\n\
                   var proxy = new Proxy({ value: 9 }, {});\n\
                   var o = Object.create(proxy);\n\
                   function run(o, k) { var t = 0; for (var i = 0; i < k; i++) t += o.value; return t; }\n\
                   OUT('read ' + s.length + ' ' + s.toUpperCase());\n\
                   Object.preventExtensions(globalThis);\n\
                   OUT('pred ' + Object.isSealed(globalThis) + ' ' + Object.isFrozen(globalThis) + ' ' + Object.isExtensible(globalThis));\n\
                   OUT('keys ' + Object.getOwnPropertyNames(globalThis).indexOf('baseline-frame'));\n\
                   OUT('parks ' + run(o, 5) + ' ' + run(o, 2));\n",
            want: "read 3 ABC\npred false false false\nkeys -1\nparks 45 18",
            parks: true,
        },
    ]
}

#[test]
fn hardening_the_global_record_mid_program_is_answered_exactly() {
    let Some(jx) = binary() else { return };
    let mut failures: Vec<String> = Vec::new();
    for case in cases() {
        let src = format!("{PRELUDE}{}", case.body);
        for (label, tier, env) in lanes() {
            let run = run_with(&jx, tier, &env, &format!("{}_{}", case.name, label), &src);
            if run.outcome != Outcome::Ok || run.out() != case.want {
                failures.push(format!(
                    "{} [{}]: wanted `{}`, got {}",
                    case.name,
                    label,
                    case.want.replace('\n', " | "),
                    run.describe()
                ));
                continue;
            }
            // On the forced-per-function lane the parked path must really have
            // run: a build that silently fell back to the interpreter would
            // otherwise pass this suite without exercising the fix at all.
            if label == "granular" && case.parks {
                if let Some(calls) = run.vm_op_calls() {
                    if calls == 0 {
                        failures.push(format!(
                            "{} [{}]: the operation never parked, so nothing was exercised",
                            case.name, label
                        ));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "sealing/freezing/preventExtensions on the global record must be answered \
         exactly on every lane:\n{}",
        failures.join("\n")
    );
}
