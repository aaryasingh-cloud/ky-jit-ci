//! The semantic heap's *collection schedule* is a tuning decision; its
//! *collection semantics* are not. These tests pin both, by driving the real
//! `jx` binary (vm-only, so the semantic arena — not native code — owns the
//! allocation) and reading the collector's own `JX-GC_STATS` counters.
//!
//! What changed (and what these tests defend):
//!
//! 1. The admission floor under the allocation batch is adaptive. It used to
//!    be the constant `FIRST_COLLECTION_AT` (4096 slots), so a workload whose
//!    live set is ~100 objects paid a full mark + compaction every 4096
//!    allocations even though almost nothing survived. The floor now doubles
//!    per cycle while the live set stays small, bounded by the same
//!    `MAX_COLLECTION_AT` ceiling a large live set already gets, and returns
//!    to the base the moment the live set grows.
//! 2. A small or mostly-live heap sweeps instead of compacting: below the
//!    small-heap floor / the dead-fraction bar, relocation costs more than the
//!    arena slots it wins back. That path now also drops the dead objects'
//!    index-keyed side-table entries (`prune_dead_side_tables`) so skipping a
//!    compaction cannot accumulate them.
//!
//! Neither change may alter an answer, lose a weak reference, skip a
//! finalization callback, leak a handle, or let a pause grow without bound.
//! Every test below therefore asserts an EXACT program result (node-derived
//! where the program is plain ECMAScript) as well as the property it targets.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per run. A collector that stops admitting allocations
/// (the livelock failure mode) must fail the test, not hang the suite.
const TIMEOUT: Duration = Duration::from_secs(180);
const POLL: Duration = Duration::from_millis(20);

struct Run {
    code: Option<i32>,
    signal: Option<i32>,
    stdout: String,
    stderr: String,
    hang: bool,
}

impl Run {
    fn describe(&self) -> String {
        if self.hang {
            return format!("HANG: still running after {}s", TIMEOUT.as_secs());
        }
        if let Some(sig) = self.signal {
            return format!("killed by signal {sig} — CRASH");
        }
        match self.code {
            Some(0) => format!("exited 0, printed `{}`", self.stdout.trim()),
            Some(c) => format!(
                "exited {}: {}",
                c,
                self.stderr.lines().next().unwrap_or("").trim()
            ),
            None => "no exit status".to_string(),
        }
    }

    /// One `KEY=value` field out of the collector's `JX-GC-SUMMARY:` line.
    ///
    /// The summary is printed once per surviving heap (an isolate may own
    /// more than one), so the LAST line is the run's real total.
    fn summary(&self, key: &str) -> Option<u64> {
        let line = self
            .stderr
            .lines()
            .filter(|l| l.starts_with("JX-GC-SUMMARY:"))
            .last()?;
        for field in line.split_whitespace() {
            if let Some(rest) = field.strip_prefix(&format!("{key}=")) {
                return rest.parse().ok();
            }
        }
        None
    }

    /// One `KEY=value` field out of the `JX-GC-RETAINED:` line.
    fn retained(&self, key: &str) -> Option<u64> {
        let line = self
            .stderr
            .lines()
            .filter(|l| l.starts_with("JX-GC-RETAINED:"))
            .last()?;
        for field in line.split_whitespace() {
            if let Some(rest) = field.strip_prefix(&format!("{key}=")) {
                return rest.parse().ok();
            }
        }
        None
    }

    /// One `KEY=value` field out of the `JX-GC-PROCESS:` line.
    fn process(&self, key: &str) -> Option<u64> {
        let line = self
            .stderr
            .lines()
            .filter(|l| l.starts_with("JX-GC-PROCESS:"))
            .last()?;
        for field in line.split_whitespace() {
            if let Some(rest) = field.strip_prefix(&format!("{key}=")) {
                return rest.parse().ok();
            }
        }
        None
    }

    /// Every per-collection pause, in microseconds.
    fn pauses(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for line in self.stderr.lines() {
            if !line.starts_with("JX-GC: #") {
                continue;
            }
            for field in line.split_whitespace() {
                if let Some(rest) = field.strip_prefix("pause=") {
                    if let Ok(v) = rest.parse() {
                        out.push(v);
                    }
                }
            }
        }
        out
    }
}

/// Run `jx --tier=vm-only <scratch>` with the collector's diagnostics on.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_gc_aggressive");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("gcaggr_{}_{}.js", std::process::id(), n));
    if std::fs::write(&path, src).is_err() {
        return Run {
            code: None,
            signal: None,
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
            hang: false,
        };
    }
    let mut child = match Command::new(jx)
        .arg("--tier=vm-only")
        .arg(&path)
        .env("JX_GC_STATS", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return Run {
                code: None,
                signal: None,
                stdout: String::new(),
                stderr: format!("could not spawn jx: {e}"),
                hang: false,
            };
        }
    };
    let start = Instant::now();
    let run = loop {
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
                break Run {
                    code: status.code(),
                    signal: status.signal(),
                    stdout,
                    stderr,
                    hang: false,
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Run {
                        code: None,
                        signal: None,
                        stdout: String::new(),
                        stderr: String::new(),
                        hang: true,
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                break Run {
                    code: None,
                    signal: None,
                    stdout: String::new(),
                    stderr: format!("wait failed: {e}"),
                    hang: false,
                };
            }
        }
    };
    let _ = std::fs::remove_file(&path);
    run
}

fn find_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("debug"));
            dirs.push(d.clone());
            dirs.push(d.join("release"));
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target").join("release"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
    for dir in &dirs {
        let p = dir.join("jx");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Assert the run finished cleanly and print the collector's view of it.
fn finished(run: &Run, what: &str) {
    assert!(!run.hang, "{what}: the workload must finish — {}", run.describe());
    assert_eq!(run.signal, None, "{what}: no crash allowed — {}", run.describe());
    assert_eq!(run.code, Some(0), "{what}: clean exit required — {}", run.describe());
}

// ---------------------------------------------------------------------------
// 1. The adaptive admission floor
// ---------------------------------------------------------------------------

/// 200 000 allocations with a live set of ~100 objects. Under the old
/// constant floor this was one collection per 4096 allocations (~48 of them);
/// the adaptive floor admits a geometrically growing batch, so the same work
/// is done in a handful of cycles. The answer is unchanged either way, which
/// is the point: the schedule is a schedule.
#[test]
fn adaptive_floor_cuts_collections_on_allocation_churn() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
        return;
    };
    let src = r#"
function churn(n) {
  var keep = 0;
  for (var i = 0; i < n; i++) { var o = { a: i, b: 2, c: 3 }; keep = keep + o.a; }
  return keep;
}
print("churn " + churn(200000));
"#;
    let run = run_jx(&jx, src);
    finished(&run, "allocation churn");
    assert!(
        run.stdout.contains("churn 19999900000"),
        "the churn sum must be exact under any collection schedule — {}",
        run.describe()
    );
    let collections = run.summary("collections").expect("collector must report collections");
    let allocations = run.summary("allocations").expect("collector must report allocations");
    assert!(allocations >= 200_000, "the arena must see the churn: {allocations} allocations");
    assert!(collections >= 1, "a churning arena must still collect");
    // One collection per 4096 allocations would be ~48 here. The adaptive
    // floor must do far better; 20 leaves room for the doubling ramp without
    // accepting the old constant-floor schedule.
    assert!(
        collections <= 20,
        "the adaptive floor must not collect once per constant batch: \
         {collections} collections for {allocations} allocations"
    );
    // Retained arena is bounded by the batch ceiling, not by the run length.
    let peak = run.summary("peak_objects").expect("collector must report peak_objects");
    assert!(
        peak <= 200_000,
        "retained arena must stay bounded by the batch, not the run: peak_objects={peak}"
    );
    // Pauses stay bounded: no single cycle may dominate the run.
    let pauses = run.pauses();
    assert_eq!(pauses.len() as u64, collections, "one pause record per collection");
    let max = pauses.iter().copied().max().unwrap_or(0);
    assert!(
        max < 2_000_000,
        "a collection pause must stay bounded, saw {max} us"
    );
}

/// The floor must return to its base when the live set grows, so a program
/// that starts keeping objects is measured again immediately instead of being
/// handed a batch sized for a live set that no longer exists. 40 000 retained
/// objects with a 200 000-allocation churn also pins the livelock guard: the
/// mutator must keep making progress with a live set far above the batch.
#[test]
fn growing_live_set_resets_the_floor_and_still_progresses() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
        return;
    };
    let src = r#"
var keep = [];
for (var i = 0; i < 40000; i++) { keep.push({ id: i, peer: null }); }
for (var i = 0; i < keep.length; i++) { keep[i].peer = keep[(i + 1) % keep.length]; }
var sink = 0;
for (var j = 0; j < 200000; j++) { var o = { x: j, y: j + 1 }; sink = (sink + o.x) | 0; }
var s = 0;
for (var i = 0; i < keep.length; i++) { s = (s + keep[i].id + keep[i].peer.id) | 0; }
print("grow " + keep.length + " " + s + " " + sink);
"#;
    let run = run_jx(&jx, src);
    finished(&run, "growing live set");
    // sum over i of (i + (i+1)%40000) mod 2^32, folded with |0 each step:
    // every term is < 80000 and there are 40000 of them, so the running sum
    // never exceeds 3.2e9 and the fold is exact.
    let mut expect: i64 = 0;
    for i in 0..40_000i64 {
        expect = (expect + i + ((i + 1) % 40_000)) & 0xffff_ffff;
        if expect > i64::from(i32::MAX) {
            expect -= 1i64 << 32;
        }
    }
    let sink = ((0..200_000i64).fold(0i64, |a, j| a + j)) & 0xffff_ffff;
    let sink = if sink > i64::from(i32::MAX) { sink - (1i64 << 32) } else { sink };
    assert!(
        run.stdout.contains(&format!("grow 40000 {expect} {sink}")),
        "every retained edge must survive relocation — {}",
        run.describe()
    );
    let collections = run.summary("collections").expect("collector must report collections");
    assert!(collections >= 1, "a growing live set must still collect");
}

// ---------------------------------------------------------------------------
// 2. Small heaps sweep instead of compacting
// ---------------------------------------------------------------------------

/// A *mostly-live* heap has almost nothing to reclaim, so a collection sweeps
/// and leaves the few dead slots in the arena instead of paying for a
/// relocation (`GC_COMPACT_DEAD_*`: compaction is only worth it when the
/// fragmentation is significant). The answer must stay exact, and the swept
/// path must still release the dead objects' handles and side-table entries.
///
/// A 150 000-object live set with a 100 000-allocation churn reaches this
/// state naturally: the batch (`live * 4`, capped) admits far more
/// allocations than die, so several cycles see `dead < arena / 2`.
#[test]
fn mostly_live_heap_sweeps_instead_of_relocating() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
        return;
    };
    let src = r#"
var keep = [];
for (var i = 0; i < 150000; i++) { keep.push({ id: i }); }
var sink = 0;
for (var j = 0; j < 100000; j++) { var t = { x: j }; sink = (sink + t.x) | 0; }
var s = 0;
for (var i = 0; i < keep.length; i++) { s = (s + keep[i].id) | 0; }
print("mostlylive " + keep.length + " " + s + " " + sink);
"#;
    let run = run_jx(&jx, src);
    finished(&run, "mostly-live heap");
    let mut s: i64 = 0;
    for i in 0..150_000i64 {
        s = (s + i) & 0xffff_ffff;
        if s > i64::from(i32::MAX) {
            s -= 1i64 << 32;
        }
    }
    let mut sink: i64 = 0;
    for j in 0..100_000i64 {
        sink = (sink + j) & 0xffff_ffff;
        if sink > i64::from(i32::MAX) {
            sink -= 1i64 << 32;
        }
    }
    assert!(
        run.stdout.contains(&format!("mostlylive 150000 {s} {sink}")),
        "a swept heap must keep every live object and every answer exact — {}",
        run.describe()
    );
    let collections = run.summary("collections").expect("collector must report collections");
    let compactions = run.summary("compactions").expect("collector must report compactions");
    assert!(collections >= 1, "the arena must have collected: {collections}");
    assert!(
        compactions < collections,
        "a mostly-live heap must not relocate on every cycle \
         ({compactions} compactions over {collections} collections)"
    );
    // Live-set retention is bounded by the arena ceiling, not the run length.
    let peak = run.summary("peak_objects").expect("collector must report peak_objects");
    assert!(
        peak <= 300_000,
        "a swept heap must stay bounded by the batch, not the allocations: peak={peak}"
    );
}

// ---------------------------------------------------------------------------
// 3. Moving GC: every handle is re-resolved after relocation
// ---------------------------------------------------------------------------

/// A live graph that exercises every index-keyed side table the compaction
/// relocates — ordinary fields, a prototype link, an array's named property,
/// an indexed accessor, a typed-array backing store and a boxed primitive —
/// held across many collections. Any missed remap shows up as a wrong value
/// or a released-handle error, so the checksum is the assertion.
#[test]
fn compaction_relocates_every_handle_and_side_table() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
        return;
    };
    let src = r#"
function Node(id) { this.id = id; this.peer = null; }
Node.prototype.tag = function () { return this.id * 2; };
var keep = [];
for (var i = 0; i < 2000; i++) { keep.push(new Node(i)); }
for (var i = 0; i < keep.length; i++) { keep[i].peer = keep[(i * 7 + 1) % keep.length]; }
var named = [];
named.foo = "bar";
var buf = new Float64Array(16);
for (var i = 0; i < 16; i++) { buf[i] = i * 1.5; }
var boxed = new Number(41);
var acc = {};
Object.defineProperty(acc, "v", { get: function () { return 7; }, configurable: true });
// Allocation pressure: many collections over a retained graph.
for (var r = 0; r < 120000; r++) { var junk = { a: r, b: "s" + r }; }
var s = 0;
for (var i = 0; i < keep.length; i++) {
  s = (s + keep[i].tag() + keep[i].peer.id) | 0;
}
var bs = 0;
for (var i = 0; i < 16; i++) { bs = bs + buf[i]; }
print("move " + keep.length + " " + s + " " + named.foo + " " + bs + " " + (boxed.valueOf() + 1) + " " + acc.v);
"#;
    let run = run_jx(&jx, src);
    finished(&run, "relocation stress");
    // s = sum over i of (2i + ((7i+1) mod 2000)), folded with |0 per step.
    let mut expect: i64 = 0;
    for i in 0..2000i64 {
        let term = 2 * i + ((i * 7 + 1) % 2000);
        expect = (expect + term) & 0xffff_ffff;
        if expect > i64::from(i32::MAX) {
            expect -= 1i64 << 32;
        }
    }
    // bs = 1.5 * sum(0..15) = 1.5 * 120 = 180
    assert!(
        run.stdout
            .contains(&format!("move 2000 {expect} bar 180 42 7")),
        "every relocated handle must resolve to its own payload — {}",
        run.describe()
    );
    let compactions = run.summary("compactions").expect("collector must report compactions");
    assert!(
        compactions >= 1,
        "this workload must actually relocate (it is the relocation test): {compactions}"
    );
}

// ---------------------------------------------------------------------------
// 4. Weak references and finalization across the new schedule
// ---------------------------------------------------------------------------

/// A WeakRef target that nothing else references must die, `deref()` must
/// answer undefined, and a target kept by a live strong edge must survive
/// relocation with its payload intact.
#[test]
fn weak_refs_clear_dead_targets_and_keep_live_ones() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
        return;
    };
    let src = r#"
var alive = { id: 99 };
var keptRef = new WeakRef(alive);
var deadRef = new WeakRef({ id: 1 });
for (var i = 0; i < 80000; i++) { var t = { x: i, y: "s" + i }; }
print("weak " + keptRef.deref().id + " " + (deadRef.deref() === undefined));
"#;
    let run = run_jx(&jx, src);
    finished(&run, "weak refs");
    assert!(
        run.stdout.contains("weak 99 true"),
        "a live target must survive relocation and a dead one must clear — {}",
        run.describe()
    );
}

/// A live FinalizationRegistry must run exactly one cleanup callback per dead
/// target, with the registered holdings intact, once the target is gone.
#[test]
fn finalization_callbacks_run_under_the_new_schedule() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
        return;
    };
    let src = r#"
var log = [];
var reg = new FinalizationRegistry(function (held) { log.push(held); });
function make(i) {
  var target = { id: i };
  reg.register(target, "held" + i);
  return i;
}
for (var i = 0; i < 3; i++) { make(i); }
for (var i = 0; i < 120000; i++) { var t = { x: i }; }
var acc = 0;
for (var i = 0; i < log.length; i++) { acc = acc + log[i].length; }
print("final " + log.length + " " + acc);
"#;
    let run = run_jx(&jx, src);
    finished(&run, "finalization");
    assert!(
        run.stdout.contains("final 3 15"),
        "every dead target must produce exactly one cleanup with its holdings — {}",
        run.describe()
    );
}

// ---------------------------------------------------------------------------
// 5. Long-running allocation churn: no leak, no unbounded pause
// ---------------------------------------------------------------------------

/// 300 000 allocations with a live set of ~100 objects. The retained arena is
/// bounded by the batch ceiling and the process footprint must stay flat:
/// this is the regression test for "fewer collections" turning into "retain
/// everything".
#[test]
fn long_running_churn_keeps_footprint_bounded() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
        return;
    };
    let src = r#"
var keep = [];
for (var i = 0; i < 100; i++) { keep.push({ id: i }); }
function churn(n) {
  var t = 0;
  for (var i = 0; i < n; i++) { var o = { a: i, b: 2, c: 3 }; t = (t + o.a) | 0; }
  return t;
}
print("long " + churn(300000));
var s = 0;
for (var i = 0; i < keep.length; i++) { s = s + keep[i].id; }
print("long-kept " + s);
"#;
    let run = run_jx(&jx, src);
    finished(&run, "long-running churn");
    let mut expect: i64 = 0;
    for i in 0..300_000i64 {
        expect = (expect + i) & 0xffff_ffff;
        if expect > i64::from(i32::MAX) {
            expect -= 1i64 << 32;
        }
    }
    assert!(
        run.stdout.contains(&format!("long {expect}")) && run.stdout.contains("long-kept 4950"),
        "the churn sum must be exact over the whole run — {}",
        run.describe()
    );
    let collections = run.summary("collections").expect("collector must report collections");
    let peak = run.summary("peak_objects").expect("collector must report peak_objects");
    assert!(
        collections <= 30,
        "300k allocations must not need 70+ collections: {collections}"
    );
    // The arena ceiling is MAX_COLLECTION_AT (131 072) plus one batch. A
    // schedule that leaked dead slots would blow past it.
    assert!(
        peak <= 300_000,
        "retained arena must not grow with the run: peak_objects={peak}"
    );
    if let Some(rss) = run.process("rss") {
        assert!(
            rss < 400_000,
            "process footprint must stay bounded on a 300k-allocation churn: rss={rss} KiB"
        );
    }
    // Compacted cycles release the dead objects' native handles; a schedule
    // that stopped relocating would leave one handle per allocation behind.
    if let Some(handles) = run.retained("handles") {
        assert!(
            handles < 5_000,
            "a compacting collector must not retain one handle per allocation: handles={handles}"
        );
    }
    let pauses = run.pauses();
    let max = pauses.iter().copied().max().unwrap_or(0);
    assert!(max < 2_000_000, "pauses must stay bounded, saw {max} us");
}
