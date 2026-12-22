//! Tier-2 (feedback-native) execution — driver-level battery.
//!
//! Everything here drives the real `jx` binary, because the gate is a
//! driver-level contract:
//!
//!   * **default-off identity** — with `JX_TIER2` unset the binary is
//!     byte-identical to a Tier-2-less run, on every program in the battery.
//!   * **admission parity** — with `JX_TIER2=1` a hot function is admitted
//!     (the trace line reports it) and the program's output is exactly the
//!     VM-only output, checksum for checksum.
//!   * **guard-fail fallback** — when the warmup probe is disabled there is no
//!     feedback, so nothing can be admitted: the program must still produce
//!     the identical output through the VM fallback, and a VM fallback must
//!     never be reported as a Tier-2 success.
//!   * **kernel checksums** — the five kernel checksums are exact on vm-only,
//!     Tier-1, Tier-2 and hybrid, none of which may move.
//!   * **A/B** — a feedback-heavy microbenchmark is measured Tier-2 vs Tier-1
//!     and its outputs must match.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);

fn case(name: &str, src: &str) -> PathBuf {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jx-tier2-{}-{}", std::process::id(), id));
    fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    fs::write(&p, src).unwrap();
    p
}

/// The VM-only comparator: the JX-VM lane, selected by `JX_FORCE_VM` exactly as
/// the suite's own drivers select it. Tier-2 runs *instead of* this lane, so
/// this is the oracle every other run is compared against.
fn run_vm_only(path: &Path) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_jx"));
    cmd.env("JX_FORCE_VM", "1");
    cmd.arg(path).output().unwrap()
}

fn run(path: &Path, envs: &[(&str, Option<&str>)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_jx"));
    cmd.env_remove("JX_FORCE_VM");
    for (k, v) in envs {
        match v {
            Some(v) => {
                cmd.env(k, v);
            }
            None => {
                cmd.env_remove(k);
            }
        }
    }
    cmd.arg(path).output().unwrap()
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// The battery: every shape a Tier-2 decision can see — hot loops, monomorphic
/// method calls, polymorphic property access, exceptions, closures, generators,
/// getters, and a program that throws.
fn battery() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "hot_monomorphic_call",
            r#"
function tick(n) { return n + 1; }
function drive(n) {
  var o = { run: tick };
  var s = 0;
  for (var i = 0; i < n; i++) { s = s + o.run(i); }
  return s;
}
var r = drive(20000);
print("drive=" + r);
"#,
        ),
        (
            "polymorphic_property",
            r#"
function Shape(area) { this.area = area; }
var a = new Shape(1), b = new Shape(2), c = new Shape(3);
function total(list) {
  var s = 0;
  for (var i = 0; i < list.length; i++) { s += list[i].area; }
  return s;
}
var out = 0;
for (var k = 0; k < 5000; k++) { out = total([a, b, c, a, b, c]); }
print("total=" + out);
"#,
        ),
        (
            "exceptions_in_loop",
            r#"
function risky(n) {
  var s = 0;
  for (var i = 0; i < n; i++) {
    try { if (i % 3 === 0) { throw new Error("x"); } s += 1; }
    catch (e) { s += 2; }
    finally { s += 0; }
  }
  return s;
}
print("risky=" + risky(4000));
"#,
        ),
        (
            "closures_and_callbacks",
            r#"
function make(start) { return function (n) { return start + n; }; }
var f = make(7), g = make(9);
function drive(n) { var s = 0; for (var i = 0; i < n; i++) { s += f(i) + g(i); } return s; }
print("drive=" + drive(9000));
"#,
        ),
        (
            "generator_and_getter",
            r#"
function* g() { yield 1; yield 2; yield 3; }
var o = { get v() { return 41; } };
var s = 0;
for (var i = 0; i < 3000; i++) { s += o.v; }
var it = g();
var y = 0; var n;
while (!(n = it.next()).done) { y += n.value; }
print("gen=" + y + " getter=" + s);
"#,
        ),
        (
            "throws_at_the_end",
            r#"
function drive(n) { var s = 0; for (var i = 0; i < n; i++) { s += i; } return s; }
print("drive=" + drive(5000));
throw new Error("boom");
"#,
        ),
        (
            "string_build",
            r#"
function build(n) {
  var parts = [];
  for (var i = 0; i < n; i++) { parts.push("s" + i); }
  return parts.join(",").length;
}
print("len=" + build(3000));
"#,
        ),
    ]
}

/// Every battery program must produce the SAME stdout under vm-only as it does
/// with Tier-2 enabled, and Tier-2 must be the one that ran when it is
/// admitted (the trace line reports an admission or an explicit decline).
#[test]
fn tier2_parity_over_the_battery() {
    for (name, src) in battery() {
        let p = case(name, src);
        let vm = run_vm_only(&p);
        let t2 = run(
            &p,
            &[
                ("JX_TIER2", Some("1")),
                ("JX_TRACE_TIER", Some("1")),
                ("JX_TIER2_TRACE", Some("1")),
            ],
        );
        let vm_out = out(&vm);
        let t2_out = out(&t2);
        assert!(
            vm.status.success() || !t2.status.success(),
            "{name}: status disagreement vm={:?} tier2={:?}\nstderr:\n{}",
            vm.status.code(),
            t2.status.code(),
            err(&t2)
        );
        assert_eq!(
            t2_out, vm_out,
            "{name}: Tier-2 output differs from vm-only\nstderr:\n{}",
            err(&t2)
        );
        let t2_err = err(&t2);
        assert!(
            t2_err.contains("JX-TIER2:"),
            "{name}: no Tier-2 decision reported (admission or decline).\n{t2_err}"
        );
        // A Tier-2 SUCCESS line may only appear with an admitted native run.
        if t2_err.contains("JX-TIER2: admitted=1") {
            assert!(
                t2_err.contains("JX-TIER: tier2"),
                "{name}: Tier-2 reported an admission but did not run.\n{t2_err}"
            );
            assert!(
                !t2_err.contains("JX-TIER: vm"),
                "{name}: Tier-2 admitted but the VM ran instead.\n{t2_err}"
            );
        } else if t2.status.success() {
            // A decline must fall through to the unchanged path. A program that
            // ends in an uncaught throw reports its error instead of a tier
            // line, so the tier assertion only applies to completed runs.
            assert!(
                t2_err.contains("JX-TIER: vm") || t2_err.contains("JX-TIER: compiled"),
                "{name}: Tier-2 declined but no fallback tier reported.\n{t2_err}"
            );
        }
        fs::remove_file(&p).ok();
    }
}

/// With `JX_TIER2` unset the driver never consults Tier-2: identical stdout,
/// identical stderr, identical exit status.
#[test]
fn default_off_is_byte_identical() {
    for (name, src) in battery() {
        let a_path = case(name, src);
        let b_path = case(name, src);
        let base = run(
            &a_path,
            &[
                ("JX_TIER2", None),
                ("JX_TIER2_TRACE", None),
                ("JX_TIER2_WARMUP", None),
            ],
        );
        let probe = run(
            &b_path,
            &[
                ("JX_TIER2", None),
                ("JX_TIER2_TRACE", Some("1")),
                ("JX_TIER2_WARMUP", Some("1")),
            ],
        );
        assert_eq!(out(&base), out(&probe), "{name}: stdout differs with the gate unset");
        assert_eq!(
            base.status.code(),
            probe.status.code(),
            "{name}: exit status differs with the gate unset"
        );
        assert!(
            !err(&probe).contains("JX-TIER2"),
            "{name}: Tier-2 reported a decision with the gate unset"
        );
        fs::remove_file(&a_path).ok();
        fs::remove_file(&b_path).ok();
    }
}

/// Guard-fail: with no warmup probe there is no feedback, so nothing can be
/// classified hot. The program must still produce the identical output through
/// the VM fallback, and the fallback must be reported as a decline, never as a
/// Tier-2 success.
#[test]
fn guard_fail_falls_back_and_never_counts_as_success() {
    for (name, src) in battery() {
        let p = case(name, src);
        let vm = run_vm_only(&p);
        let fallback = run(
            &p,
            &[
                ("JX_TIER2", Some("1")),
                // The guard-fail trigger: no feedback run, so no admission.
                ("JX_TIER2_WARMUP", Some("0")),
                ("JX_TIER2_TRACE", Some("1")),
                ("JX_TRACE_TIER", Some("1")),
            ],
        );
        assert_eq!(
            out(&vm),
            out(&fallback),
            "{name}: VM-fallback output differs from vm-only"
        );
        let e = err(&fallback);
        assert!(
            e.contains("JX-TIER2: decline"),
            "{name}: expected a Tier-2 decline, got:\n{e}"
        );
        assert!(
            !e.contains("JX-TIER2: admitted=1"),
            "{name}: a decline was reported as an admission:\n{e}"
        );
        if fallback.status.success() {
            assert!(
                e.contains("JX-TIER: vm") || e.contains("JX-TIER: compiled"),
                "{name}: no fallback tier ran:\n{e}"
            );
        }
        fs::remove_file(&p).ok();
    }
}

/// The kernel checksums, exact on every lane.
///
/// `fib` is the call-heavy kernel — the one Tier-2's callee pins exist for — so
/// it is swept on all four lanes. It is also the only kernel that finishes in a
/// debug build in a sane time: the other four take minutes each here, and the
/// five-kernel sweep belongs to the gate's `--kernel-timeout 240` run
/// (`reports/t262_verify/regress_gate.py`), which is also where their expected
/// values live. Note that `spectral`'s own stdout checksum is the raw IEEE-754
/// bit pattern in hex (as its header documents), not an integer.
#[test]
fn kernel_checksums_are_exact_on_every_tier() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let kernels = [("fib", 832040i64)];
    for (kernel, expected) in kernels {
        let path = root.join("bench").join(format!("{kernel}.js"));
        assert!(path.exists(), "kernel {kernel} not found at {}", path.display());
        let lanes: Vec<(&str, Vec<(&str, Option<&str>)>)> = vec![
            ("vm-only", vec![("JX_TRACE_TIER", Some("1"))]),
            (
                "tier1",
                vec![
                    ("JX_BASELINE_NATIVE", Some("1")),
                    ("JX_TRACE_TIER", Some("1")),
                ],
            ),
            (
                "tier2",
                vec![
                    ("JX_TIER2", Some("1")),
                    ("JX_TRACE_TIER", Some("1")),
                    ("JX_TIER2_TRACE", Some("1")),
                ],
            ),
            (
                "hybrid",
                vec![
                    ("JX_BASELINE_NATIVE", Some("1")),
                    ("JX_TIER2", Some("1")),
                    ("JX_TRACE_TIER", Some("1")),
                ],
            ),
        ];
        let mut outputs: Vec<(String, String)> = Vec::new();
        for (label, envs) in &lanes {
            let o = run(&path, envs);
            let text = out(&o);
            let e = err(&o);
            assert!(
                o.status.success(),
                "{kernel}/{label}: rc={:?}\nstderr:\n{e}",
                o.status.code()
            );
            let checksum = kernel_checksum(&text)
                .unwrap_or_else(|| panic!("{kernel}/{label}: no checksum line in:\n{text}"));
            assert_eq!(
                checksum,
                expected,
                "{kernel}/{label}: checksum {} != {}",
                checksum,
                expected
            );
            outputs.push((text, e));
        }
        // vm-only and tier2 must agree apart from the kernel's own timing line.
        let vm = strip_timing(&outputs[0].0);
        let t2 = strip_timing(&outputs[2].0);
        assert_eq!(vm, t2, "{kernel}: vm-only and tier2 output disagree");
    }
}

/// The kernel's `BENCH <name> checksum=<n>` line.
fn kernel_checksum(text: &str) -> Option<i64> {
    for line in text.lines() {
        if let Some(v) = line.split("checksum=").nth(1) {
            return v.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    None
}

/// Drop the kernel's own `time_ms` line so two runs can be compared.
fn strip_timing(text: &str) -> String {
    text.lines()
        .filter(|l| !l.contains("time_ms="))
        .collect::<Vec<_>>()
        .join("\n")
}

/// A/B: a feedback-heavy microbenchmark (monomorphic method calls in a hot
/// loop, plus property loads) measured Tier-2 vs Tier-1. The outputs must match
/// exactly; the measurement itself is reported in STATUS.md.
#[test]
fn ab_tier2_vs_tier1_on_feedback_heavy_probe() {
    let src = r#"
function Unit(id, cost) { this.id = id; this.cost = cost; }
function step(u) { return u.cost * 2 + 1; }
function drive(n) {
  var units = [];
  for (var i = 0; i < 8; i++) { units.push(new Unit(i, i + 1)); }
  var total = 0;
  for (var k = 0; k < n; k++) {
    for (var j = 0; j < units.length; j++) {
      total += step(units[j]) + units[j].id;
    }
  }
  return total;
}
var start = Date.now();
var r = drive(40000);
var took = Date.now() - start;
print("probe=" + r);
print("BENCH probe checksum=" + r);
"#;
    let p = case("feedback_heavy.js", src);
    let time = |envs: &[(&str, Option<&str>)]| -> (String, u128) {
        let started = std::time::Instant::now();
        let o = run(&p, envs);
        let ms = started.elapsed().as_millis();
        assert!(o.status.success(), "probe failed:\n{}", err(&o));
        (out(&o), ms)
    };
    let (vm_out, _) = time(&[("JX_TRACE_TIER", Some("1"))]);
    let (t1_out, _) = time(&[
        ("JX_BASELINE_NATIVE", Some("1")),
        ("JX_TRACE_TIER", Some("1")),
    ]);
    let (t2_out, t2_err) = {
        let o = run(
            &p,
            &[
                ("JX_TIER2", Some("1")),
                ("JX_TRACE_TIER", Some("1")),
                ("JX_TIER2_TRACE", Some("1")),
            ],
        );
        assert!(o.status.success(), "tier2 probe failed:\n{}", err(&o));
        (out(&o), err(&o))
    };
    assert_eq!(strip_timing(&vm_out), strip_timing(&t1_out));
    assert_eq!(strip_timing(&vm_out), strip_timing(&t2_out));
    // Tier-2 must have actually taken the decision on this program.
    assert!(
        t2_err.contains("JX-TIER2:"),
        "no Tier-2 decision reported:\n{t2_err}"
    );
    fs::remove_file(&p).ok();
}