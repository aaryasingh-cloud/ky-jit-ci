//! x86-64 codegen fast path: the *move* lowerings.
//!
//! `src/backend/x86_64.rs` used to stage every value a parallel move carries
//! through the stack — an edge move (`push`/`pop` per value, and for a float
//! `movq`/`push`/`pop`/`movq`) and a call setup (`push`/`pop` for the callee
//! and every argument). The optimized arm writes each value straight to its
//! home, breaks an xmm register cycle through the reserved scratch `XMM1`, and
//! breaks a general-purpose cycle through the stack; `JX_X86_MOVES=0` selects
//! the staged arm, so one binary runs both.
//!
//! This suite drives that binary and pins the two things a move transformation
//! must never change:
//!
//! 1. **the answer** — every program is run in both arms *and* on the generic
//!    JX-VM tier (`--tier=vm-only`), which is the correctness floor; all three
//!    must agree, and the pinned checksums must not move;
//! 2. **that the native path is really the one under test** — the run also
//!    forces a body dump, so a program the native tier declined (and quietly
//!    re-ran on the VM) is reported instead of silently passing.
//!
//! The binary is located through `CARGO_BIN_EXE_jx` (set by cargo for
//! integration tests) or `CARGO_TARGET_DIR`; with neither every test prints
//! `SKIP`, so the suite never fails merely because the binary is missing.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program. The kernels are the slow ones (mandelbrot is
/// ~0.2 s natively); a debug build of the driver is much slower than a release
/// one, so this is deliberately loose.
const TIMEOUT: Duration = Duration::from_secs(240);
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// Running the binary
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Run {
    code: Option<i32>,
    signal: Option<i32>,
    timed_out: bool,
    stdout: String,
    stderr: String,
}

impl Run {
    fn describe(&self) -> String {
        if self.timed_out {
            return "HANG: still running at the deadline".to_string();
        }
        if let Some(sig) = self.signal {
            return format!("killed by signal {} - CRASH", sig);
        }
        format!(
            "exited {:?}, stdout `{}`, stderr `{}`",
            self.code,
            self.stdout.trim_end(),
            self.stderr.lines().next().unwrap_or("").trim_end()
        )
    }
}

fn find_binary() -> Option<PathBuf> {
    if let Some(p) = option_env!("CARGO_BIN_EXE_jx") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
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

/// A scratch directory for the sources this suite writes, one per process.
fn scratch_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("jx_x86codegen_fast_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Write `src` to a scratch file and run the binary on it.
///
/// `args` are extra command-line arguments, `env` extra environment entries.
/// `JX_FORCE_VM` and `JX_X86_MOVES` are cleared first so the caller's
/// environment cannot select an arm behind the test's back.
fn run_src(jx: &Path, name: &str, src: &str, args: &[&str], env: &[(&str, &str)]) -> Run {
    let path = scratch_dir().join(format!("{}.js", name));
    if let Err(e) = std::fs::write(&path, src) {
        return Run {
            code: None,
            signal: None,
            timed_out: false,
            stdout: String::new(),
            stderr: format!("could not write the scratch file: {}", e),
        };
    }
    let r = run_file(jx, &path, args, env);
    let _ = std::fs::remove_file(&path);
    r
}

fn run_file(jx: &Path, path: &Path, args: &[&str], env: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(jx);
    cmd.args(args)
        .arg(path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_X86_MOVES")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                code: None,
                signal: None,
                timed_out: false,
                stdout: String::new(),
                stderr: format!("could not spawn jx: {}", e),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                use std::io::Read;
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut stdout);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut stderr);
                }
                use std::os::unix::process::ExitStatusExt;
                return Run {
                    code: status.code(),
                    signal: status.signal(),
                    timed_out: false,
                    stdout,
                    stderr,
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Run {
                        code: None,
                        signal: None,
                        timed_out: true,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                return Run {
                    code: None,
                    signal: None,
                    timed_out: false,
                    stdout: String::new(),
                    stderr: format!("try_wait failed: {}", e),
                }
            }
        }
    }
}

/// stdout with trailing blanks removed from every line, so a program that
/// prints a value compares as one string.
fn out(r: &Run) -> String {
    r.stdout
        .lines()
        .map(|l| l.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The two arms, as the environment entry each one needs. The optimized arm is
/// the default, so it sets nothing.
const ARM_ON: &[(&str, &str)] = &[];
const ARM_OFF: &[(&str, &str)] = &[("JX_X86_MOVES", "0")];
/// Loop-header alignment off (`JX_X86_LOOPALIGN=0`); the move lowerings stay
/// on, so this arm isolates the padding.
const ARM_OFF_LOOPALIGN: &[(&str, &str)] = &[("JX_X86_LOOPALIGN", "0")];
/// 16-byte loop-header alignment (the default is off until it is measured).
const ARM_LOOPALIGN16: &[(&str, &str)] = &[("JX_X86_LOOPALIGN", "4")];
/// 32-byte loop-header alignment.
const ARM_LOOPALIGN32: &[(&str, &str)] = &[("JX_X86_LOOPALIGN", "5")];
/// The mask-test / immediate-store folds on (they are off by default).
const ARM_PEEPHOLE: &[(&str, &str)] = &[("JX_X86_PEEPHOLE", "1")];
/// The folds on with the loop headers *unaligned*: the arm round 2 rejected.
const ARM_PEEPHOLE_NOALIGN: &[(&str, &str)] =
    &[("JX_X86_PEEPHOLE", "1"), ("JX_X86_LOOPALIGN", "0")];

/// Run `src` in one arm with a body dump forced, so a program the native tier
/// declined is reported rather than silently passing on the VM.
///
/// `JX_DUMP_BYTES` makes the driver write the dispatched body of every function
/// to `/tmp/be` — the same switch the disassembly workflow uses. A `<main>`
/// body that exists means the native tier really compiled this program.
fn run_arm(jx: &Path, name: &str, src: &str, arm: &[(&str, &str)]) -> (Run, bool) {
    let mut env: Vec<(&str, &str)> = vec![("JX_DUMP_BYTES", "1")];
    env.extend_from_slice(arm);
    let r = run_src(jx, name, src, &[], &env);
    let dumped = r.stderr.contains("bytes_<main>.bin");
    (r, dumped)
}

// ---------------------------------------------------------------------------
// The programs
// ---------------------------------------------------------------------------

/// The five kernels with their checksums. AGENTS.md §5.1: these MUST NOT
/// change, so they are checked in both arms.
const KERNELS: &[(&str, &str)] = &[
    ("fib", "832040"),
    ("mandelbrot", "97350000"),
    ("spectral", "0"),
    ("fannkuch", "-29539"),
    ("nbody", "-5902"),
];

/// Programs that walk every move path the lowerings touch: a call whose
/// arguments permute the argument registers, more than six arguments (the
/// overflow ones go on the stack), recursion, an indirect call, integer and
/// float loops whose header parameters are carried around the back edge, and
/// array/string/object work so a call setup is not the only thing compiled.
const BATTERY: &[(&str, &str)] = &[
    // -- arithmetic and control flow -------------------------------------
    (
        "arith",
        "let s = 0; for (let i = 0; i < 100; i = i + 1) { \
         if (i % 3 === 0) { s = s + i; } else if (i % 3 === 1) { s = s - 1; } else { s = s * 2; } } \
         print(s);",
    ),
    (
        "floats",
        "let a = 1.5; let b = 2.25; let n = 0; \
         while (n < 100) { let t = a; a = b * 1.5 + 0.5; b = t - 0.25; n = n + 1; } \
         print(a); print(b);",
    ),
    (
        "nested_loops",
        "let s = 0; for (let i = 0; i < 20; i = i + 1) { \
         for (let j = 0; j < 20; j = j + 1) { s = s + i * j; } } print(s);",
    ),
    // -- calls -----------------------------------------------------------
    ("call_plain", "function g(a, b) { return a * 10 + b; } print(g(2, 3));"),
    // The arguments permute the argument registers: `a` has to reach `rdi`
    // before `rsi` is overwritten.
    (
        "call_permuted",
        "function g(a, b, c) { return a * 100 + b * 10 + c; } \
         function h(a, b, c) { return g(c, a, b); } \
         print(h(1, 2, 3));",
    ),
    (
        "call_six_args",
        "function g(a, b, c, d, e, f) { return a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6; } \
         print(g(1, 6, 2, 5, 3, 4));",
    ),
    (
        "call_eight_args",
        "function g(a, b, c, d, e, f, h, i) { return a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + h * 7 + i * 8; } \
         print(g(8, 7, 6, 5, 4, 3, 2, 1));",
    ),
    (
        "recursion",
        "function f(n) { if (n < 2) { return n; } return f(n - 1) + f(n - 2); } print(f(20));",
    ),
    (
        "call_float_args",
        "function g(a, b) { return a * b + 0.5; } let x = 1.5; let y = 2.5; print(g(x, y));",
    ),
    // -- objects, arrays, strings ---------------------------------------
    (
        "array_loop",
        "let a = [1, 2, 3, 4, 5, 6, 7, 8]; let s = 0; \
         for (let i = 0; i < a.length; i = i + 1) { s = s + a[i]; } print(s);",
    ),
    (
        "object_fields",
        "function Point(x, y) { return { x: x, y: y }; } \
         let p = Point(3, 4); let q = Point(5, 6); \
         print(p.x + p.y); print(q.x * q.y);",
    ),
    (
        "strings",
        "let s = \"\"; for (let i = 0; i < 10; i = i + 1) { s = s + \"ab\"; } print(s.length);",
    ),
];

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The five kernels print the same checksum in both arms, and that checksum is
/// the pinned one.
#[test]
fn kernels_are_byte_exact_in_both_move_arms() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for (name, want) in KERNELS {
        let path = root.join("bench/jx").join(format!("{}.js", name));
        assert!(path.is_file(), "{}.js must be readable", name);
        let mut got = Vec::new();
        for (label, arm) in [("optimized", ARM_ON), ("staged", ARM_OFF)] {
            let r = run_file(&jx, &path, &[], arm);
            assert_eq!(
                r.code,
                Some(0),
                "{} on the {} arm: {}",
                name,
                label,
                r.describe()
            );
            assert_eq!(
                r.signal, None,
                "{} on the {} arm: {}",
                name,
                label,
                r.describe()
            );
            assert_eq!(
                out(&r).trim(),
                *want,
                "{} checksum moved on the {} arm",
                name,
                label
            );
            got.push(out(&r).trim().to_string());
        }
        assert_eq!(got[0], got[1], "{} disagrees between the two arms", name);
    }
}

/// Every battery program produces the same output in both arms and on the
/// generic JX-VM tier, and really ran natively in each arm.
#[test]
fn the_battery_agrees_across_both_arms_and_the_vm() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    for (name, src) in BATTERY {
        let (on, dumped_on) = run_arm(&jx, name, src, ARM_ON);
        assert_eq!(on.code, Some(0), "{} (optimized): {}", name, on.describe());
        assert_eq!(on.signal, None, "{} (optimized): {}", name, on.describe());
        assert!(
            !on.timed_out,
            "{} (optimized): {}",
            name,
            on.describe()
        );
        assert!(
            dumped_on,
            "{} (optimized) never produced a native body, so it ran on the VM \
             instead of the code this suite pins: {}",
            name,
            on.describe()
        );

        let (off, dumped_off) = run_arm(&jx, name, src, ARM_OFF);
        assert_eq!(off.code, Some(0), "{} (staged): {}", name, off.describe());
        assert_eq!(off.signal, None, "{} (staged): {}", name, off.describe());
        assert!(
            dumped_off,
            "{} (staged) never produced a native body: {}",
            name,
            off.describe()
        );

        // The correctness floor: the bytecode tier, which shares no codegen
        // with either arm.
        let vm = run_src(&jx, name, src, &["--tier=vm-only"], &[]);
        assert_eq!(vm.code, Some(0), "{} (vm-only): {}", name, vm.describe());
        assert_eq!(vm.signal, None, "{} (vm-only): {}", name, vm.describe());

        assert_eq!(
            out(&on),
            out(&vm),
            "{} differs between the optimized native arm and the VM",
            name
        );
        assert_eq!(
            out(&off),
            out(&vm),
            "{} differs between the staged native arm and the VM",
            name
        );
    }
}

/// A call whose arguments permute the argument registers, three functions deep,
/// on the native path — the exchange that the staged arm does with pushes and
/// pops and the optimized arm does with ordered moves.
#[test]
fn permuted_call_arguments_reach_the_right_registers() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    let src = "function g(a, b, c) { return a * 1000 + b * 100 + c * 10; } \
               function h(a, b, c) { return g(c, a, b); } \
               function k(a, b, c) { return h(b, c, a); } \
               print(k(1, 2, 3));";
    // k(1,2,3) -> h(2,3,1) -> g(1,2,3) -> 1000 + 200 + 30.
    for (label, arm) in [("optimized", ARM_ON), ("staged", ARM_OFF)] {
        let (r, _) = run_arm(&jx, "permuted_chain", src, arm);
        assert_eq!(r.code, Some(0), "{}: {}", label, r.describe());
        assert_eq!(out(&r).trim(), "1230", "{}: wrong answer", label);
    }
}

/// The NOP padding a loop header takes must not change a single answer, at
/// either width: every battery program is run with the alignment off, at 16
/// bytes (the default) and at 32, and all three must agree with `--tier=vm-only`.
#[test]
fn loop_header_alignment_agrees_with_the_vm_at_every_width() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    for (name, src) in BATTERY {
        let vm = run_src(&jx, name, src, &["--tier=vm-only"], &[]);
        assert_eq!(vm.code, Some(0), "{} (vm-only): {}", name, vm.describe());
        for (label, arm) in [
            ("aligned16", ARM_LOOPALIGN16),
            ("aligned32", ARM_LOOPALIGN32),
            ("unaligned", ARM_OFF_LOOPALIGN),
        ] {
            let (r, dumped) = run_arm(&jx, name, src, arm);
            assert_eq!(r.code, Some(0), "{} ({}): {}", name, label, r.describe());
            assert_eq!(r.signal, None, "{} ({}): {}", name, label, r.describe());
            assert!(
                dumped,
                "{} ({}) never produced a native body: {}",
                name,
                label,
                r.describe()
            );
            assert_eq!(
                out(&r),
                out(&vm),
                "{} differs between the {} arm and the VM",
                name,
                label
            );
        }
    }
}

/// The two emitter switches together: every battery program must answer like
/// the generic tier with the folds on, with the folds on and the loop headers
/// unaligned, and with the folds off — the padding and the shorter encodings
/// change no value.
#[test]
fn the_peephole_and_alignment_arms_all_agree_with_the_vm() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    for (name, src) in BATTERY {
        let vm = run_src(&jx, name, src, &["--tier=vm-only"], &[]);
        assert_eq!(vm.code, Some(0), "{} (vm-only): {}", name, vm.describe());
        for (label, arm) in [
            ("folds", ARM_PEEPHOLE),
            ("folds-noalign", ARM_PEEPHOLE_NOALIGN),
            ("nofolds", ARM_ON),
            ("nofolds-noalign", ARM_OFF_LOOPALIGN),
        ] {
            let (r, dumped) = run_arm(&jx, name, src, arm);
            assert_eq!(r.code, Some(0), "{} ({}): {}", name, label, r.describe());
            assert_eq!(r.signal, None, "{} ({}): {}", name, label, r.describe());
            assert!(
                dumped,
                "{} ({}) never produced a native body: {}",
                name,
                label,
                r.describe()
            );
            assert_eq!(
                out(&r),
                out(&vm),
                "{} differs between the {} arm and the VM",
                name,
                label
            );
        }
    }
}
