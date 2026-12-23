//! `Object.seal|freeze|preventExtensions(globalThis)` inside a parked operation.
//!
//! The baseline (Tier-1) lane publishes its register transfer object on the
//! global record for the duration of every parked operation (`HOLDER_KEY` in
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
//! $ jx a13.js                 # var s="abc"; Object.seal(globalThis);
//!                             # print(s.length); print(s.toUpperCase());
//! jx: native: legacy native lowering declined before entry: … | vm: Tier-1 declined after observable work
//! $ jx --tier=vm-only a13.js
//! 3
//! ABC
//! ```
//!
//! The slot is now an engine-internal `«baseline-frame»` field: the VM's own-key
//! enumeration and its integrity key walk both skip `«`-prefixed fields, so no
//! guest can observe the slot, take a descriptor snapshot of it, or harden it.
//! The channel cannot be poisoned by anything the guest does to `globalThis`.
//!
//! Every expected value below is the `node` v22 answer for the identical source
//! and is also what `--tier=vm-only` prints. Each program is run on the default
//! tier, on `--tier=hybrid`, on `--tier=vm-only`, and on the default tier with
//! the per-function native lane forced (`JX_GRANULAR_FALLBACK=1`, so the parked
//! path really runs) and with the transfer channel's A/B opt-out
//! (`JX_PARK_SLOT_CACHE=0`) — all of them must print the same thing and exit 0,
//! exactly once per `print` (a replay after a committed effect would duplicate
//! output and is the failure mode this pins against).
//!
//! If the `jx` binary is not present every test prints `SKIP` and returns.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget for a single program.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Poll granularity while waiting for a child.
const POLL: Duration = Duration::from_millis(5);

/// `print` in jx, `console.log` in node — without ever *declaring* `print`,
/// which would shadow jx's own global.
const PRELUDE: &str = "\
var OUT; \
if (typeof print === 'function') { OUT = print; } \
else { OUT = function(){ var a=[]; for (var i=0;i<arguments.length;i++) a.push(String(arguments[i])); console.log(a.join(' ')); }; }\n";

/// Forces the per-function native lane, so a program the granular selector
/// would otherwise interpret really parks its operations.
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
}

/// The matrix every case is pushed through: `(label, tier arg, env)`.
fn lanes() -> Vec<(&'static str, Option<&'static str>, Vec<(&'static str, &'static str)>)> {
    vec![
        ("default", None, vec![]),
        ("hybrid", Some("--tier=hybrid"), vec![]),
        ("vm-only", Some("--tier=vm-only"), vec![]),
        ("granular", None, vec![FORCE_NATIVE]),
        ("stock-arm", None, vec![ARM_STOCK]),
        ("granular-stock", None, vec![FORCE_NATIVE, ARM_STOCK]),
    ]
}

fn cases() -> Vec<Case> {
    vec![
        // The minimal regression: nothing at all happens before the seal, so a
        // refusal cannot be excused as "observable work had already happened".
        Case {
            name: "seal_minimal",
            body: "var s = 'abc';\n\
                   Object.seal(globalThis);\n\
                   OUT(s.length);\n\
                   OUT(s.toUpperCase());\n",
            want: "3\nABC",
        },
        Case {
            name: "freeze_minimal",
            body: "var s = 'abc';\n\
                   Object.freeze(globalThis);\n\
                   OUT(s.length);\n\
                   OUT(s.toUpperCase());\n",
            want: "3\nABC",
        },
        Case {
            name: "prevent_extensions_minimal",
            body: "var s = 'abc';\n\
                   Object.preventExtensions(globalThis);\n\
                   OUT(s.length);\n\
                   OUT(s.toUpperCase());\n",
            want: "3\nABC",
        },
        // Output *before* the hardening: exactly once, then the answer after it.
        // A replay after the committed print would duplicate `first`; a replay
        // after a committed non-print effect would double-apply it.
        Case {
            name: "print_then_seal",
            body: "var n = 0;\n\
                   n = n + 1;\n\
                   OUT('first ' + n);\n\
                   Object.seal(globalThis);\n\
                   n = n + 1;\n\
                   OUT('second ' + n);\n\
                   OUT('n=' + n);\n",
            want: "first 1\nsecond 2\nn=2",
        },
        Case {
            name: "print_then_freeze",
            body: "var n = 0;\n\
                   n = n + 1;\n\
                   OUT('first ' + n);\n\
                   Object.freeze(globalThis);\n\
                   OUT('second ' + n);\n\
                   OUT(n);\n",
            want: "first 1\nsecond 1\n1",
        },
        // The hardening as the *last* statement must stay correct too (this one
        // already worked before the fix; it pins that the fix did not break it).
        Case {
            name: "seal_last",
            body: "var s = 'abc';\n\
                   OUT(s.length);\n\
                   Object.seal(globalThis);\n",
            want: "3",
        },
        // Hardening from inside a function, so the seal runs while a *nested*
        // activation is the one parked.
        Case {
            name: "seal_inside_function",
            body: "function harden() { Object.seal(globalThis); return 1; }\n\
                   var s = 'abc';\n\
                   var h = harden();\n\
                   OUT(s.length + ' ' + h);\n\
                   OUT(s.toUpperCase());\n",
            want: "3 1\nABC",
        },
        Case {
            name: "freeze_inside_function",
            body: "function harden() { Object.freeze(globalThis); return 1; }\n\
                   var s = 'abc';\n\
                   OUT(harden());\n\
                   OUT(s.length);\n\
                   OUT(s.toUpperCase());\n",
            want: "1\n3\nABC",
        },
        // A sealed/frozen realm must still answer the *integrity* predicates
        // correctly, and the transfer slot must not show up in its own key list —
        // neither after the run nor while a frame is parked.
        Case {
            name: "integrity_predicates_after_seal",
            body: "var s = 'abc';\n\
                   var before = String(Object.isSealed(globalThis));\n\
                   Object.seal(globalThis);\n\
                   OUT(before + ' ' + String(Object.isSealed(globalThis)) + ' ' + String(Object.isFrozen(globalThis)));\n\
                   OUT(String(Object.getOwnPropertyNames(globalThis).indexOf('baseline-frame')));\n\
                   OUT(s.length + ' ' + s.toUpperCase());\n\
                   OUT(String(Object.isSealed(globalThis)) + ' ' + String(Object.isExtensible(globalThis)));\n",
            want: "false true false\n-1\n3 ABC\ntrue false",
        },
        Case {
            name: "integrity_predicates_after_freeze",
            body: "var s = 'abc';\n\
                   Object.freeze(globalThis);\n\
                   OUT(String(Object.isSealed(globalThis)) + ' ' + String(Object.isFrozen(globalThis)));\n\
                   OUT(String(Object.getOwnPropertyNames(globalThis).indexOf('baseline-frame')));\n\
                   OUT(s.length + ' ' + s.toUpperCase());\n\
                   OUT(String(Object.isFrozen(globalThis)) + ' ' + String(Object.isExtensible(globalThis)));\n",
            want: "true true\n-1\n3 ABC\ntrue false",
        },
        // A guest probing the record *inside* a parked operation (the Proxy trap
        // runs while the frame is parked): the transfer slot must be invisible
        // and the realm must report the state the guest set.
        Case {
            name: "probe_inside_park",
            body: "var probe = [];\n\
                   var t = { value: 4 };\n\
                   var p = new Proxy(t, { get: function (tg, k) {\n\
                     probe.push(String(Object.getOwnPropertyNames(globalThis).indexOf('baseline-frame')));\n\
                     probe.push(String('baseline-frame' in globalThis));\n\
                     probe.push(String(Object.isSealed(globalThis)));\n\
                     return tg[k];\n\
                   } });\n\
                   var o = Object.create(p);\n\
                   function run(o) { return o.value; }\n\
                   Object.seal(globalThis);\n\
                   OUT(run(o) + ' ' + probe.join(','));\n\
                   OUT(String(Object.isSealed(globalThis)));\n",
            want: "4 -1,false,true\ntrue",
        },
        // A long run of parked operations *after* the seal: every publish has to
        // succeed on a non-extensible record (the case that used to be refused
        // outright) and the answer must stay exact.
        Case {
            name: "many_parks_after_seal",
            body: "var proxy = new Proxy({ value: 7 }, {});\n\
                   var o = Object.create(proxy);\n\
                   function run(o, n) { var s = 0; for (var i = 0; i < n; i++) s += o.value; return s; }\n\
                   Object.seal(globalThis);\n\
                   OUT(run(o, 64));\n\
                   OUT(run(o, 3));\n\
                   OUT(String(Object.isSealed(globalThis)));\n",
            want: "448\n21\ntrue",
        },
        Case {
            name: "many_parks_after_freeze",
            body: "var proxy = new Proxy({ value: 5 }, {});\n\
                   var o = Object.create(proxy);\n\
                   function run(o, n) { var s = 0; for (var i = 0; i < n; i++) s += o.value; return s; }\n\
                   Object.freeze(globalThis);\n\
                   OUT(run(o, 8));\n\
                   OUT(run(o, 2));\n\
                   OUT(String(Object.isFrozen(globalThis)));\n",
            want: "40\n10\ntrue",
        },
        // Sealing *while* a park is in flight and then continuing to park (the
        // exact ordering of the reported repro, with a non-print effect before
        // and after the seal that must apply exactly once each).
        Case {
            name: "mutate_then_seal_then_mutate",
            body: "var a = [];\n\
                   a.push(1);\n\
                   OUT('len ' + a.length);\n\
                   Object.seal(globalThis);\n\
                   a.push(2);\n\
                   OUT('len ' + a.length);\n\
                   OUT(a.join(','));\n",
            want: "len 1\nlen 2\n1,2",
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
            }
        }
    }
    assert!(
        failures.is_empty(),
        "sealing/freezing the global record must be answered exactly on every lane:\n{}",
        failures.join("\n")
    );
}

/// The hardening matrix on the two arms of the transfer channel must also agree
/// on *how many* times the parked lane ran: the fix must not turn a parked
/// program into a replayed one (a replay is the double-apply danger) nor
/// suppress parks the lane used to make.
#[test]
fn park_count_survives_the_hardening() {
    let Some(jx) = binary() else { return };
    let body = "var proxy = new Proxy({ value: 3 }, {});\n\
                var o = Object.create(proxy);\n\
                function run(o, n) { var s = 0; for (var i = 0; i < n; i++) s += o.value; return s; }\n\
                var before = run(o, 32);\n\
                Object.seal(globalThis);\n\
                var after = run(o, 32);\n\
                OUT(before + ' ' + after);\n";
    let src = format!("{PRELUDE}{body}");
    let sealed = run_with(&jx, None, &[FORCE_NATIVE], "count_sealed", &src);
    assert_eq!(sealed.outcome, Outcome::Ok, "count [sealed]: {}", sealed.describe());
    assert_eq!(sealed.out(), "96 96", "count [sealed]: node-exact");
    let unsealed_body = "var proxy = new Proxy({ value: 3 }, {});\n\
                         var o = Object.create(proxy);\n\
                         function run(o, n) { var s = 0; for (var i = 0; i < n; i++) s += o.value; return s; }\n\
                         var before = run(o, 32);\n\
                         var after = run(o, 32);\n\
                         OUT(before + ' ' + after);\n";
    let unsealed = run_with(
        &jx,
        None,
        &[FORCE_NATIVE],
        "count_unsealed",
        &format!("{PRELUDE}{unsealed_body}"),
    );
    assert_eq!(unsealed.outcome, Outcome::Ok, "count [unsealed]: {}", unsealed.describe());
    assert_eq!(unsealed.out(), "96 96", "count [unsealed]: node-exact");
    // Both programs park (the seal changes nothing about what the lane can
    // serve). `None` = a build without the per-function native tier, where
    // nothing parks and the counter is absent.
    if let (Some(a), Some(b)) = (sealed.vm_op_calls(), unsealed.vm_op_calls()) {
        assert!(a > 0, "the sealed program did not park, so nothing was exercised");
        assert!(b > 0, "the unsealed program did not park, so nothing was exercised");
        assert!(
            a >= b,
            "sealing the global record must not *reduce* the operations the parked lane serves \
             ({a} parked with the seal, {b} without)"
        );
    }
}
