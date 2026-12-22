// JX-IR Tier-2 — the silenced warmup probe (the only source of dynamic feedback)
//
// Feedback has to come from a real execution: the VM's per-function entry and
// backedge counters (`Interpreter::feedback_snapshot`) are the only dynamic
// hotness signal in the engine today, and they are only written by an
// interpreter run. So Tier-2 runs the program once under the JX-VM before it
// decides what to compile — the same order a production tiering system uses
// (interpret, measure, then compile what got hot).
//
// That probe run executes guest code, so its OUTPUT must not escape:
//
//   * fd 1 is redirected to `/dev/null` for the whole probe (with both the Rust
//     and the C stream flushed before the swap and while redirected, so no
//     buffered guest byte can leak into the real run), and restored afterwards.
//   * If the redirect cannot be installed the probe DOES NOT RUN: duplicating a
//     guest program's output would be a correctness bug, and a missing probe
//     only costs the admission (everything declines, the fallback runs).
//
// The probe's own result value is discarded: it is a measurement, never the
// program's answer. Guest errors are ignored for the same reason — the real
// execution reports them, identically, on the driver's own path.

use crate::backend::tier2::plan::MAX_PLAN_FUNCTIONS;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::interpreter::{FeedbackSnapshot, Interpreter};

/// The outcome of one warmup probe.
#[derive(Debug, Clone, Default)]
pub struct ProbeResult {
    /// True when the probe actually ran (and therefore that the snapshots are
    /// real execution feedback rather than all-`None`).
    pub ran: bool,
    /// Wall time of the probe, nanoseconds.
    pub nanos: u64,
    /// Per-function feedback, parallel to the module's function vector.
    pub snapshots: Vec<Option<FeedbackSnapshot>>,
}

impl ProbeResult {
    /// The "no probe ran" result: every snapshot is `None`, so every function
    /// classifies cold and the program declines.
    pub fn not_run() -> Self {
        Self {
            ran: false,
            nanos: 0,
            snapshots: Vec::new(),
        }
    }
}

/// Run the program once under the JX-VM with its output discarded, and read the
/// feedback sidecar it leaves behind.
///
/// Failures are swallowed by design: a guest throw, an internal VM error, a
/// thread spawn failure — all of them leave the real execution to report what
/// it reports. The only thing the probe can cost is the admission.
pub fn warmup(module: &BytecodeModule) -> ProbeResult {
    let Some(saved_stdout) = silence_stdout() else {
        return ProbeResult::not_run();
    };
    let started = std::time::Instant::now();
    let snapshots = probe_snapshots(module);
    let nanos = started.elapsed().as_nanos() as u64;
    restore_stdout(saved_stdout);
    ProbeResult {
        ran: true,
        nanos,
        snapshots,
    }
}

/// The VM run itself, executed with fd 1 already redirected.
fn probe_snapshots(module: &BytecodeModule) -> Vec<Option<FeedbackSnapshot>> {
    let mut vm = Interpreter::new();
    // `admit_native = false`: the probe must be a pure interpreter run, because
    // the native path does not write the feedback sidecar this reads.
    let _ = crate::backend::metal_dispatch::dispatch_verified_bytecode_v2(module, &mut vm, false);
    // Read the sidecar while the owning interpreter is still alive: the table
    // is dropped when the arena changes identity.
    let bound = module.functions.len().min(MAX_PLAN_FUNCTIONS);
    let mut out = Vec::with_capacity(bound);
    for fid in 0..bound {
        out.push(vm.feedback_snapshot(fid as u32));
    }
    out
}

/// Point fd 1 at `/dev/null` and return the saved descriptor. `None` means the
/// redirect could not be installed — the caller must not run the probe.
///
/// Both the Rust stream and the C stream are flushed BEFORE the swap so a
/// caller's earlier output is not erased, and again AFTER it (inside the probe)
/// so nothing the probe buffered survives the restore.
fn silence_stdout() -> Option<i32> {
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    unsafe {
        libc::fflush(std::ptr::null_mut());
    }
    unsafe {
        let saved = libc::dup(libc::STDOUT_FILENO);
        if saved < 0 {
            return None;
        }
        let path = b"/dev/null\0";
        let null = libc::open(path.as_ptr().cast(), libc::O_WRONLY);
        if null < 0 {
            libc::close(saved);
            return None;
        }
        let rc = libc::dup2(null, libc::STDOUT_FILENO);
        libc::close(null);
        if rc < 0 {
            libc::close(saved);
            return None;
        }
        Some(saved)
    }
}

/// Restore fd 1. Flushing while still redirected drops whatever the probe
/// buffered, so a guest `print` can never reach the real run twice.
fn restore_stdout(saved: i32) {
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    unsafe {
        libc::fflush(std::ptr::null_mut());
        libc::dup2(saved, libc::STDOUT_FILENO);
        libc::close(saved);
    }
}