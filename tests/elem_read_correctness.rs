//! Native-lane correctness for element reads and the string concatenations
//! that consume them.
//!
//! Two live defects on the legacy-native lane (the JX-VM answered node
//! exactly throughout) are pinned here against node so they cannot come back.
//!
//! ## 1. `packed_read_across_element_kinds` — a stale left operand across a
//!    bounds-check split
//!
//! ```js
//! var a=[10,20,30]; var s="";
//! for(var i=0;i<a.length;i++) s += a[i] + ",";
//! print(s);                       // node: 10,20,30,
//! ```
//!
//! `lower_string_concat_exprs` lowered the left operand to a VReg, then
//! lowered the right — whose bounds-checked element read (`a[i]`) splits the
//! block — and finally emitted the concat in the *merge* block. This IR
//! numbers VRegs per block, so the left VReg lowered before the split is
//! invalid in the merge: it read whatever the merge renumbered that slot to
//! (the loop index, or a fault — `s += a[i] + ","` alone SIGSEGV'd). The fix
//! holds the left operand with `lower_held`, exactly as `lower_binary` already
//! does for the non-compound `+`, so the split's rebinding carries it.
//!
//! ## 2. An out-of-bounds element read typed by its element kind
//!
//! ```js
//! function g(b){return b[3];}   print(g([10,20,30]));   // node: undefined
//! function g(b){return b[3]===undefined;} print(g([10,20,30])); // node: true
//! ```
//!
//! `type_of` typed a computed element read by its element kind (`I32` for a
//! packed-smi array, `F64` for a double one), and that type claims "provably
//! non-nullish". The read is bounds-checked, though, and hands back the
//! `undefined` sentinel when the index is outside the array — and a raw
//! `I32`/`F64` slot cannot tell that sentinel from a real element (`1`
//! collides with a smi, the sentinel's bits read as a double are `5e-324`).
//! Every consumer that trusts the claim answered with the sentinel read as a
//! value: `b[3]` answered `1`, `b[3] === undefined` folded to `false`. The
//! fix refuses a scalar element read the proofs place *neither* inside nor
//! outside the array, so the JX-VM — which tags its values — answers. A read
//! the proofs place inside (a constant index, or a loop variable whose range
//! the analysis pins below the length) keeps the fast scalar path, which is
//! what keeps the numeric kernels on the native lane.

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Run {
    code: Option<i32>,
    /// The signal that killed the process, when one did. `code` is `None` for
    /// a signal death, so a crash is invisible to any check that only reads
    /// `code`.
    signal: Option<i32>,
    stdout: String,
    stderr: String,
}

const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

/// The lanes that must answer node's value, or decline cleanly. `metal-only`
/// is excluded: it is a separate scope limit unrelated to these defects.
const TIERS: &[&str] = &["vm-only", "hybrid", "legacy-native-only"];

/// One program: its name, its source, and node v22.24.0's answer.
struct Case {
    name: &'static str,
    src: &'static str,
    node: &'static str,
}

fn jx() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jx"))
}

fn node() -> &'static str {
    "node"
}

fn run(tier: &str, path: &Path) -> Run {
    let mut child = Command::new(jx())
        .arg(format!("--tier={tier}"))
        .arg(path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_TIER2")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn jx");
    let deadline = std::time::Instant::now() + RUN_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                    path.display()
                );
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => panic!("waiting on jx: {e}"),
        }
    }
    let out = child.wait_with_output().expect("collect jx output");
    Run {
        code: out.status.code(),
        signal: out.status.signal(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// The default lane — no `--tier` flag — which is what a bare `jx prog.js`
/// takes.
fn run_default(path: &Path) -> Run {
    let mut child = Command::new(jx())
        .arg(path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_TIER2")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn jx");
    let deadline = std::time::Instant::now() + RUN_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "{} on the default lane did not finish within {RUN_TIMEOUT:?}",
                    path.display()
                );
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => panic!("waiting on jx: {e}"),
        }
    }
    let out = child.wait_with_output().expect("collect jx output");
    Run {
        code: out.status.code(),
        signal: out.status.signal(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// node's answer for `src`, with `print` defined the way the harness does.
fn node_answer(src: &str, tag: u32) -> (String, bool) {
    let dir = std::env::temp_dir().join(format!("jx-elem-read-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path: PathBuf = dir.join(format!("n_{tag}.js"));
    std::fs::write(
        &path,
        format!(
            "globalThis.print = function () {{ console.log.apply(console, arguments); }};\n{src}"
        ),
    )
    .expect("write scratch program");
    let out = Command::new(node())
        .arg(&path)
        .output()
        .expect("run node");
    let _ = std::fs::remove_file(&path);
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        out.status.success(),
    )
}

fn run_src(tier: &str, src: &str, tag: u32) -> Run {
    let dir = std::env::temp_dir().join(format!("jx-elem-read-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path: PathBuf = dir.join(format!("s_{tag}.js"));
    std::fs::write(&path, src).expect("write scratch program");
    let r = if tier == "default" {
        run_default(&path)
    } else {
        run(tier, &path)
    };
    let _ = std::fs::remove_file(&path);
    r
}

/// What a lane may answer: node's value, or a clean decline — and a decline is
/// the answer only when it is clean (a non-zero exit, nothing printed, no
/// signal). A crash is never acceptable, and neither is a wrong value.
fn assert_answers_or_declines(name: &str, tier: &str, r: &Run, node: &str, node_ok: bool) {
    if !node_ok {
        assert_eq!(
            r.stdout, "",
            "{name} on {tier} answered a value where node throws"
        );
        assert!(
            r.code != Some(0) || r.signal.is_some(),
            "{name} on {tier} succeeded where node throws"
        );
        assert!(
            r.signal.is_none(),
            "{name} on {tier} died by signal {:?}",
            r.signal
        );
        return;
    }
    let declined = r.code != Some(0);
    if declined {
        assert!(
            r.signal.is_none(),
            "{name} on {tier} died by signal {:?} (stderr: {})",
            r.signal,
            r.stderr
        );
        assert_eq!(
            r.stdout, "",
            "{name} on {tier} printed output and then declined"
        );
        return;
    }
    assert_eq!(
        r.stdout, node,
        "{name} on {tier} does not answer node's value"
    );
}

fn check_all_lanes(c: &Case, tag: u32) {
    let (node, node_ok) = node_answer(c.src, tag);
    for tier in TIERS {
        let r = run_src(tier, c.src, tag);
        assert_answers_or_declines(c.name, tier, &r, &node, node_ok);
    }
    let r = run_src("default", c.src, tag + 1_000_000);
    assert_answers_or_declines(c.name, "default", &r, &node, node_ok);
}

// ---------------------------------------------------------------------------
// 1. Defect 1 — a packed read across element kinds, concatenated in a loop.
//    The whole program from the arrays agent's finding, plus each loop on its
//    own so a regression names the element kind that broke.
// ---------------------------------------------------------------------------

#[test]
fn packed_read_across_element_kinds() {
    check_all_lanes(
        &Case {
            name: "packed_read_across_element_kinds",
            src: "var a=[10,20,30]; var d=[0.5,1.5,2.25]; var o=[{v:1},{v:2}];\n\
                  var t=[true,false];\n\
                  var n=[null,undefined];\n\
                  var s=\"\";\n\
                  for(var i=0;i<a.length;i++)s+=a[i]+\",\";\n\
                  for(var i=0;i<d.length;i++)s+=d[i]+\",\";\n\
                  for(var i=0;i<o.length;i++)s+=o[i].v+\",\";\n\
                  for(var i=0;i<t.length;i++)s+=t[i]+\",\";\n\
                  s+=n[0]+\",\"+n[1];\n\
                  print(s);\n",
            node: "10,20,30,0.5,1.5,2.25,1,2,true,false,null,undefined\n",
        },
        1,
    );
}

#[test]
fn smi_loop_concat_after_bounds_check() {
    check_all_lanes(
        &Case {
            name: "smi_loop",
            src: "var a=[10,20,30]; var s=\"\";\n\
                  for(var i=0;i<a.length;i++)s+=a[i]+\",\";\n\
                  print(s);\n",
            node: "10,20,30,\n",
        },
        2,
    );
}

#[test]
fn double_loop_concat_after_bounds_check() {
    check_all_lanes(
        &Case {
            name: "double_loop",
            src: "var d=[0.5,1.5,2.25]; var s=\"\";\n\
                  for(var i=0;i<d.length;i++)s+=d[i]+\",\";\n\
                  print(s);\n",
            node: "0.5,1.5,2.25,\n",
        },
        3,
    );
}

#[test]
fn object_loop_concat_after_bounds_check() {
    check_all_lanes(
        &Case {
            name: "object_loop",
            src: "var a=[10,20,30]; var o=[{v:1},{v:2}]; var s=\"\";\n\
                  for(var i=0;i<a.length;i++)s+=a[i]+\",\";\n\
                  for(var i=0;i<o.length;i++)s+=o[i].v+\",\";\n\
                  print(s);\n",
            node: "10,20,30,1,2,\n",
        },
        4,
    );
}

#[test]
fn bool_loop_concat_after_bounds_check() {
    check_all_lanes(
        &Case {
            name: "bool_loop",
            src: "var a=[10,20,30]; var t=[true,false]; var s=\"\";\n\
                  for(var i=0;i<a.length;i++)s+=a[i]+\",\";\n\
                  for(var i=0;i<t.length;i++)s+=t[i]+\",\";\n\
                  print(s);\n",
            node: "10,20,30,true,false,\n",
        },
        5,
    );
}

#[test]
fn constant_index_concat_has_no_spurious_undefined() {
    // The same split with constant indices: the stale left operand prepended
    // a spurious `undefined` (`undefined10,20,30`) before the fix.
    check_all_lanes(
        &Case {
            name: "const_concat",
            src: "var a=[10,20,30]; var s=\"\";\n\
                  s+=a[0]+\",\"+a[1]+\",\"+a[2];\n\
                  print(s);\n",
            node: "10,20,30\n",
        },
        6,
    );
}

#[test]
fn explicit_assignment_concat_is_unaffected() {
    // `s = s + a[i] + ","` never took the compound-assign path, so it was
    // already correct; pinned so the hold fix does not disturb it.
    check_all_lanes(
        &Case {
            name: "explicit_concat",
            src: "var a=[10,20,30]; var s=\"\";\n\
                  for(var i=0;i<a.length;i++) s = s + a[i] + \",\";\n\
                  print(s);\n",
            node: "10,20,30,\n",
        },
        7,
    );
}

// ---------------------------------------------------------------------------
// 2. Defect 2 — an out-of-bounds element read typed by its element kind.
//    The native lane must answer `undefined`/`true`/`NaN` exactly like the VM,
//    never the sentinel read as a value (`1`, `false`, `5e-324`).
// ---------------------------------------------------------------------------

#[test]
fn oob_smi_read_answers_undefined() {
    check_all_lanes(
        &Case {
            name: "oob_smi_ret",
            src: "function g(b){return b[3];}\nprint(g([10,20,30]));\n",
            node: "undefined\n",
        },
        10,
    );
}

#[test]
fn oob_smi_read_strict_eq_undefined_is_true() {
    check_all_lanes(
        &Case {
            name: "oob_smi_eq",
            src: "function g(b){return b[3]===undefined;}\nprint(g([10,20,30]));\n",
            node: "true\n",
        },
        11,
    );
}

#[test]
fn oob_double_read_answers_undefined() {
    check_all_lanes(
        &Case {
            name: "oob_dbl_ret",
            src: "function g(b){return b[5];}\nprint(g([1.5,2.5,3.5]));\n",
            node: "undefined\n",
        },
        12,
    );
}

#[test]
fn oob_double_read_strict_eq_undefined_is_true() {
    check_all_lanes(
        &Case {
            name: "oob_dbl_eq",
            src: "function g(b){return b[5]===undefined;}\nprint(g([1.5,2.5,3.5]));\n",
            node: "true\n",
        },
        13,
    );
}

#[test]
fn oob_smi_read_in_arithmetic_is_nan() {
    check_all_lanes(
        &Case {
            name: "oob_smi_arith",
            src: "function g(b){return b[3]+1;}\nprint(g([10,20,30]));\n",
            node: "NaN\n",
        },
        14,
    );
}

#[test]
fn negative_index_read_answers_undefined() {
    check_all_lanes(
        &Case {
            name: "neg_idx",
            src: "function g(b){return b[-1];}\nprint(g([10,20,30]));\n",
            node: "undefined\n",
        },
        15,
    );
}

#[test]
fn provably_oob_read_in_main_still_answers_undefined() {
    // A read the proofs place *outside* the array is already typed `Undefined`
    // in `<main>` (a statically-known length); the fix must not disturb it.
    check_all_lanes(
        &Case {
            name: "main_oob",
            src: "var b=[10,20,30];\nprint(b[3]);\nprint(b[3]===undefined);\n",
            node: "undefined\ntrue\n",
        },
        16,
    );
}

#[test]
fn in_bounds_smi_read_still_answers_the_value() {
    // The complement: a read the proofs place inside the array keeps the fast
    // scalar path and must not be refused away.
    check_all_lanes(
        &Case {
            name: "inb_smi_ret",
            src: "function g(b){return b[0];}\nprint(g([1,2,3]));\n",
            node: "1\n",
        },
        17,
    );
}

#[test]
fn in_bounds_smi_read_strict_eq_undefined_is_false() {
    check_all_lanes(
        &Case {
            name: "inb_smi_eq",
            src: "function g(b){return b[0]===undefined;}\nprint(g([1,2,3]));\n",
            node: "false\n",
        },
        18,
    );
}

#[test]
fn in_bounds_double_read_still_answers_the_value() {
    check_all_lanes(
        &Case {
            name: "inb_dbl_ret",
            src: "function g(b){return b[0];}\nprint(g([1.5,2.5]));\n",
            node: "1.5\n",
        },
        19,
    );
}

// ---------------------------------------------------------------------------
// 3. Adversarial battery — reads the two fixes must not disturb.
// ---------------------------------------------------------------------------

#[test]
fn holey_array_read_answers_undefined() {
    check_all_lanes(
        &Case {
            name: "hole",
            src: "var a=[1,,3];\nprint(a[1]);\n",
            node: "undefined\n",
        },
        20,
    );
}

#[test]
fn typed_array_reads_in_and_out_of_bounds() {
    check_all_lanes(
        &Case {
            name: "typedarr",
            src: "var ta=new Float64Array([1.5,2.5]);\nprint(ta[0]);\nprint(ta[5]);\n",
            node: "1.5\nundefined\n",
        },
        21,
    );
}

#[test]
fn string_index_reads_in_and_out_of_bounds() {
    check_all_lanes(
        &Case {
            name: "string_idx",
            src: "var s=\"abc\";\nprint(s[1]);\nprint(s[9]);\n",
            node: "b\nundefined\n",
        },
        22,
    );
}

#[test]
fn loop_accumulator_over_a_parameter_array() {
    // The common kernel shape: a sum over a parameter array. The loop guard
    // pins the index below the length, so the read stays on the native path
    // and answers the exact sum.
    check_all_lanes(
        &Case {
            name: "param_sum",
            src: "function sum(a){var s=0; for(var i=0;i<a.length;i++) s=s+a[i]; return s;}\n\
                  print(sum([1,2,3,4,5]));\n",
            node: "15\n",
        },
        24,
    );
}

// ---------------------------------------------------------------------------
// 4. Soundness of the call-site length proof — a parameter whose array is
//    grown, reassigned or stored to must not keep the call-site length.
// ---------------------------------------------------------------------------

#[test]
fn reassigned_parameter_keeps_its_new_length() {
    // `b` is reassigned to a longer array, so `b[3]` is in bounds and answers
    // the new element — the propagation must not type it `Undefined`.
    check_all_lanes(
        &Case {
            name: "reassign",
            src: "function g(b){ b=[1,2,3,4,5]; return b[3]; }\nprint(g([10,20,30]));\n",
            node: "4\n",
        },
        30,
    );
}

#[test]
fn stored_element_read_answers_the_stored_value() {
    // An in-bounds store then read: the value is the stored one, not a
    // sentinel.
    check_all_lanes(
        &Case {
            name: "store_then_read",
            src: "function g(b){ b[3]=99; return b[3]; }\nprint(g([10,20,30,40,50]));\n",
            node: "99\n",
        },
        31,
    );
}

#[test]
fn closure_grown_parameter_answers_the_grown_element() {
    // A closure grows the captured parameter; the read after the call must
    // answer the grown element, not a stale out-of-bounds `undefined`.
    check_all_lanes(
        &Case {
            name: "closure_grow",
            src: "function g(b){ var h=function(){ b.push(4); }; h(); return b[3]; }\n\
                  print(g([10,20,30]));\n",
            node: "4\n",
        },
        32,
    );
}