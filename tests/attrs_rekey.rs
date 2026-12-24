//! The descriptor side table's negative memo across a collection.
//!
//! `runtime::value::AttrTable` is the per-object `(writable, enumerable,
//! configurable)` side table the VM consults on the property write and
//! descriptor paths, with a direct-mapped **negative memo**: "at epoch `E`
//! the table had no attribute entry for `(object, key)`". The memo is exactly
//! invalidated by an epoch that every mutable access bumps.
//!
//! That invalidation rule has one expensive consequence: a collection re-keys
//! the table (object indices move), and re-keying used to go through
//! `mem::take` + `insert`, which bumps the epoch and throws the whole memo
//! away. An allocation-heavy loop collects often, so the memo only ever paid
//! off *between* two collections. `AttrTable::rekey` fixes that: the map and
//! the memo move through the same compaction remap under a single epoch step,
//! so a memoised absence for `(A, k)` becomes one for `(remap[A], k)` — the
//! same object under its new index — and survives the collection.
//!
//! This suite pins that, and pins that it stays *exact*:
//!
//! * **table level** — after any sequence of `rekey` / `retain_live` /
//!   mutation, `AttrTable::get` must answer exactly what the plain
//!   `hashbrown` map it wraps answers, for every `(object, key)` in a large
//!   grid. That is the whole soundness claim: the memo is a pure accelerator.
//! * **the hazard** — a claim about an object that *died* must never be
//!   carried onto the index a *different* live object moves into. That is the
//!   one way a carried negative claim could become false, so it gets its own
//!   case.
//! * **end to end** — a real `Interpreter` heap is driven through a real
//!   compacting collection and a real sweep-only collection, and the memo is
//!   shown to still answer afterwards (via the debug-build hit counter, since
//!   the memo is otherwise semantically invisible).
//! * **behavioural** — descriptor semantics (`defineProperty`, `delete`,
//!   `freeze`, `for-in` enumerability, writes to non-writable properties)
//!   across a loop that forces repeated collections, run through the real
//!   `jx` binary on the bytecode VM **and** through `node`, compared. The same
//!   program is also run with `JX_ATTR_MEMO=0` and must produce byte-identical
//!   output, so the memo is proved neutral as well as correct.
//!
//! The binary is located via `CARGO_TARGET_DIR` (falling back to `target/`);
//! when it is absent every behavioural case prints `SKIP` and passes, so
//! `cargo test` never fails merely because the binary was not built. A
//! missing `node` skips the differential half the same way.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use jx_ir::reference::ObjectRef;
use jx_ir::runtime::value::{attr_memo_hit_count, AttrTable, Value};
use jx_ir::vm::fast_hash::attr_key;
use jx_ir::vm::helpers::collect_vm_heap;
use jx_ir::vm::interpreter::Interpreter;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Is the memo actually running in this process? `JX_ATTR_MEMO=0` is the
/// documented kill switch, and release builds compile the hit counter out, so
/// the "the memo answered" assertions are only meaningful when both hold.
fn memo_observable() -> bool {
    cfg!(debug_assertions) && std::env::var_os("JX_ATTR_MEMO").map_or(true, |v| v != "0")
}

/// The exact answer the underlying map gives, bypassing the memo.
fn map_answer(t: &AttrTable, object: usize, key: &str) -> Option<(bool, bool, bool)> {
    // `&**t` is `&AttrMap`, so this resolves to `HashMap::get`, not to the
    // memoised `AttrTable::get`.
    (&**t).get(&attr_key(object, key)).copied()
}

/// The answer the table gives (memo first).
fn table_answer(t: &AttrTable, object: usize, key: &str) -> Option<(bool, bool, bool)> {
    t.get(&attr_key(object, key)).copied()
}

/// Assert `table == map` over a grid that covers every index either side of
/// the objects the test used, so a claim carried onto the wrong index cannot
/// hide behind an index the grid skips.
fn assert_exact(t: &AttrTable, objects: usize, keys: &[&str]) {
    for object in 0..objects {
        for key in keys {
            assert_eq!(
                table_answer(t, object, key),
                map_answer(t, object, key),
                "memo diverged from the map at object {object} key {key:?}"
            );
        }
    }
}

const KEYS: &[&str] = &["a", "b", "c", "k", "probe", "x", "y", "length", "«m»a"];

// ---------------------------------------------------------------------------
// Table level: rekey rewrites the map and carries the memo
// ---------------------------------------------------------------------------

#[test]
fn rekey_rewrites_entries_through_the_remap() {
    let mut t = AttrTable::default();
    t.insert((2, "a".into()), (false, true, false));
    t.insert((5, "b".into()), (true, false, true));
    t.insert((9, "c".into()), (false, false, false));

    // Old 2 -> new 0, old 5 -> new 1, old 9 is dead.
    let remap = [0usize, usize::MAX, 0, usize::MAX, usize::MAX, 1, usize::MAX, usize::MAX,
        usize::MAX, usize::MAX];
    t.rekey(&remap);

    assert_eq!(table_answer(&t, 0, "a"), Some((false, true, false)));
    assert_eq!(table_answer(&t, 1, "b"), Some((true, false, true)));
    assert_eq!(table_answer(&t, 2, "c"), None, "a dead object's entry is dropped");
    assert_eq!(t.len(), 2);
    assert_exact(&t, 12, KEYS);
}

#[test]
fn rekey_keeps_the_table_identity_and_advances_the_epoch_once() {
    let mut t = AttrTable::default();
    let id = t.table_id();
    let epoch = t.epoch();
    t.insert((1, "a".into()), (true, false, true));
    assert!(t.epoch() > epoch, "a mutation bumps the epoch");

    let before = t.epoch();
    t.rekey(&[0usize, 0]);
    assert_eq!(t.table_id(), id, "the same table, renamed keys");
    assert_eq!(t.epoch(), before + 1, "exactly one epoch step for the whole move");

    // An empty table still advances the epoch (its key space changed) but has
    // nothing to move.
    let mut empty = AttrTable::default();
    let e0 = empty.epoch();
    empty.rekey(&[0usize, 1, 2]);
    assert_eq!(empty.epoch(), e0 + 1);
    assert!(empty.is_empty());
}

#[test]
fn rekey_carries_the_negative_memo() {
    let mut t = AttrTable::default();
    // One real entry, so the table is not empty: an empty table short-circuits
    // every probe with `None` and never fills the memo.
    t.insert((1, "a".into()), (false, false, true));
    assert_eq!(table_answer(&t, 4, "probe"), None);

    if !memo_observable() {
        return;
    }
    let before = attr_memo_hit_count();
    assert_eq!(table_answer(&t, 4, "probe"), None);
    assert!(attr_memo_hit_count() > before, "the absence must be memoised");

    // Old 4 -> new 2. The memo must still answer for the *new* index without
    // a fresh fill, which is only possible if the claim was carried.
    let remap = [0usize, 0, 1, usize::MAX, 2];
    t.rekey(&remap);
    let before = attr_memo_hit_count();
    assert_eq!(table_answer(&t, 2, "probe"), None);
    assert!(
        attr_memo_hit_count() > before,
        "the memoised absence must survive the rekey, not be re-learned"
    );
    // And the old index must not still be serving a claim.
    let before = attr_memo_hit_count();
    assert_eq!(table_answer(&t, 4, "probe"), None);
    assert_eq!(
        attr_memo_hit_count(),
        before,
        "the claim moved to the new index, so the old index must be a real probe"
    );
}

/// The one way a carried claim could become false: object 5 died, and a
/// *different* live object (old index 7) moves into index 5. A naive carry
/// would keep "no attribute for (5, k)" and hide the live object's attribute.
#[test]
fn rekey_does_not_carry_a_dead_claim_onto_a_reused_index() {
    let mut t = AttrTable::default();
    // Object 7 HAS an attribute at "k"; object 5 has none.
    t.insert((7, "k".into()), (false, false, false));
    assert_eq!(table_answer(&t, 5, "k"), None, "object 5 has no attribute");
    assert_eq!(table_answer(&t, 5, "k"), None, "memoised");

    // Compaction: 5 died, 7 moves into slot 5.
    let mut remap = vec![usize::MAX; 8];
    remap[7] = 5;
    let before = attr_memo_hit_count();
    t.rekey(&remap);

    assert_eq!(
        table_answer(&t, 5, "k"),
        Some((false, false, false)),
        "the live object's attribute must not be hidden by a dead object's claim"
    );
    if memo_observable() {
        assert_eq!(
            attr_memo_hit_count(),
            before,
            "that answer must be a real probe, not a carried negative claim"
        );
    }
    assert_exact(&t, 10, KEYS);
}

// ---------------------------------------------------------------------------
// Table level: randomized exactness
// ---------------------------------------------------------------------------

/// A deterministic LCG, so a failure is reproducible without a dependency.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// `rekey`, `retain_live`, inserts and removals interleaved at random; after
/// every step the table must answer exactly like the map it wraps.
#[test]
fn rekey_is_exact_against_the_plain_map_under_random_churn() {
    const OBJECTS: usize = 24;
    let mut rng = Lcg(0x5eed_1234_abcd_0001);
    let mut t = AttrTable::default();
    let values = [
        (true, true, true),
        (false, true, true),
        (true, false, true),
        (false, false, false),
        (true, true, false),
    ];

    for step in 0..600 {
        match rng.below(10) {
            0..=3 => {
                // Insert or overwrite.
                let o = rng.below(OBJECTS);
                let k = KEYS[rng.below(KEYS.len())];
                let v = values[rng.below(values.len())];
                t.insert((o, k.to_string()), v);
            }
            4..=5 => {
                let o = rng.below(OBJECTS);
                let k = KEYS[rng.below(KEYS.len())];
                t.remove(&(o, k.to_string()));
            }
            6..=7 => {
                // A compaction: a random subset survives, renumbered densely
                // from 0 in old-index order — exactly what `compact_live`
                // produces.
                let mut remap = vec![usize::MAX; OBJECTS];
                let mut next = 0usize;
                for slot in remap.iter_mut() {
                    if rng.below(3) != 0 {
                        *slot = next;
                        next += 1;
                    }
                }
                t.rekey(&remap);
            }
            _ => {
                // A sweep-only collection: some objects die, nothing moves.
                let mut live = vec![false; OBJECTS];
                for slot in live.iter_mut() {
                    *slot = rng.below(4) != 0;
                }
                t.retain_live(|i| live.get(i).copied().unwrap_or(false));
            }
        }
        assert_exact(&t, OBJECTS, KEYS);
        if step % 37 == 0 {
            // Probes fill the memo; the next step's mutations must invalidate
            // exactly the right entries.
            assert_exact(&t, OBJECTS, KEYS);
        }
    }
}

// ---------------------------------------------------------------------------
// Table level: retain_live (the sweep-only hook)
// ---------------------------------------------------------------------------

#[test]
fn retain_live_keeps_the_epoch_and_the_memo() {
    let mut t = AttrTable::default();
    t.insert((1, "a".into()), (false, false, true));
    t.insert((3, "b".into()), (false, false, true));
    assert_eq!(table_answer(&t, 6, "probe"), None);

    let epoch = t.epoch();
    let live = [true, true, true, false, false, false, true];
    t.retain_live(|i| live.get(i).copied().unwrap_or(false));

    assert_eq!(t.epoch(), epoch, "removals alone cannot falsify a negative claim");
    assert_eq!(table_answer(&t, 1, "a"), Some((false, false, true)));
    assert_eq!(table_answer(&t, 3, "b"), None, "the dead object's entry is gone");
    assert_eq!(table_answer(&t, 6, "probe"), None);

    if memo_observable() {
        let before = attr_memo_hit_count();
        assert_eq!(table_answer(&t, 6, "probe"), None);
        assert!(
            attr_memo_hit_count() > before,
            "a sweep-only collection must not flush the memo"
        );
    }
    assert_exact(&t, 10, KEYS);
}

/// The sequence that would be unsound if the two hooks disagreed: a claim
/// survives a sweep for an object that then dies, and the compaction moves a
/// different object into that index.
#[test]
fn retain_then_rekey_never_carries_a_dead_claim() {
    let mut t = AttrTable::default();
    // Object 4: no attribute. Object 9: has one at "k".
    t.insert((9, "k".into()), (false, false, true));
    assert_eq!(table_answer(&t, 4, "k"), None);
    assert_eq!(table_answer(&t, 4, "k"), None, "memoised");

    // Sweep-only: 4 dies (its map entry is absent already, so nothing to
    // remove) — the memo claim is deliberately kept.
    let mut live = vec![true; 10];
    live[4] = false;
    t.retain_live(|i| live.get(i).copied().unwrap_or(false));

    // Compaction: 4 stays dead, 9 moves into index 4.
    let mut remap = vec![usize::MAX; 10];
    remap[9] = 4;
    t.rekey(&remap);

    assert_eq!(
        table_answer(&t, 4, "k"),
        Some((false, false, true)),
        "the dead object's claim must not hide the object that moved in"
    );
    assert_exact(&t, 12, KEYS);
}

// ---------------------------------------------------------------------------
// End to end: a real interpreter heap, a real compacting collection
// ---------------------------------------------------------------------------

/// Fill the arena with unreachable objects so the next collection has to
/// compact (it needs >= 50 % dead and >= 256 objects).
fn churn(interp: &mut Interpreter, shape: u32, n: usize) {
    for i in 0..n {
        let r = interp.heap.allocate(shape, 1);
        interp.heap.get_mut(r).fields[0] = Value::Int(i as i32);
    }
}

#[test]
fn memo_survives_a_real_compaction() {
    // The memo is a 1024-slot direct-mapped cache, so 2 * LIVE claims collide
    // occasionally; the assertions below use a floor rather than an exact
    // count. The distinction they measure is not subtle: a carried memo scores
    // ~64 hits, a flushed one scores 0.
    const LIVE: usize = 32;
    const CLAIMS: u64 = (LIVE * 2) as u64;
    let mut interp = Interpreter::new();
    let shape = interp.object_shape();
    churn(&mut interp, shape, 3000);

    // One object with a real attribute, so the table is never empty and every
    // probe goes through the memo path (an empty table short-circuits).
    let kept = interp.heap.allocate(shape, 1);
    interp.heap.get_mut(kept).fields[0] = Value::Int(42);
    interp
        .property_attrs
        .insert((kept.0, "attr".into()), (false, true, false));

    // A chain of LIVE objects with no attribute entries: `CLAIMS` memoised
    // absences, all of which must survive the compaction.
    let head = interp.heap.allocate(shape, 2);
    interp.heap.get_mut(head).fields[1] = Value::Object(kept);
    let mut tail = head;
    for i in 1..LIVE {
        let next = interp.heap.allocate(shape, 2);
        interp.heap.get_mut(tail).fields[0] = Value::Object(next);
        interp.heap.get_mut(next).fields[1] = Value::Int(i as i32);
        tail = next;
    }
    interp.global_env = Some(Value::Object(head));

    let live_chain = |interp: &Interpreter| -> Vec<usize> {
        let mut out = Vec::new();
        let mut cur = match interp.global_env {
            Some(Value::Object(o)) => o,
            ref other => panic!("global env was not remapped: {other:?}"),
        };
        for _ in 0..LIVE {
            out.push(cur.0);
            match interp.heap.get(cur).fields[0] {
                Value::Object(next) => cur = next,
                _ => break,
            }
        }
        out
    };
    let probe_all = |table: &AttrTable, indices: &[usize]| {
        let mut absent = 0u64;
        for &i in indices {
            for key in ["k1", "k2"] {
                if table_answer(table, i, key).is_none() {
                    absent += 1;
                }
            }
        }
        absent
    };

    let before = live_chain(&interp);
    assert_eq!(before.len(), LIVE);
    // Two passes: the first fills the memo, the second hits it.
    assert_eq!(probe_all(&interp.property_attrs, &before), CLAIMS);
    let pre = if memo_observable() {
        let hits = attr_memo_hit_count();
        assert_eq!(probe_all(&interp.property_attrs, &before), CLAIMS);
        attr_memo_hit_count() - hits
    } else {
        CLAIMS
    };
    assert!(
        pre + 8 >= CLAIMS,
        "the memo must be answering before the collection: {pre}/{CLAIMS}"
    );

    let stats = collect_vm_heap(&mut interp, &[]);
    assert!(stats.compacted, "the heap must compact for this test to mean anything");

    let after = live_chain(&interp);
    assert_eq!(after.len(), LIVE);
    assert_ne!(after[0], before[0], "the live objects must have moved");

    // The same answers, from the same objects under new indices...
    assert_eq!(probe_all(&interp.property_attrs, &after), CLAIMS);
    // ...and, in a build where that is observable, still from the memo: this is
    // the measurement the whole change exists for. Before `AttrTable::rekey`
    // every one of these probes was a fresh hashbrown probe (score: 0).
    if memo_observable() {
        let hits = attr_memo_hit_count();
        assert_eq!(probe_all(&interp.property_attrs, &after), CLAIMS);
        let post = attr_memo_hit_count() - hits;
        assert!(
            post + 8 >= pre,
            "the memo must survive the compaction, not be flushed by it: \
             {post}/{CLAIMS} hits after vs {pre}/{CLAIMS} before"
        );
    }
    assert_eq!(
        table_answer(&interp.property_attrs, after[0], "attr"),
        None,
        "the chain head has no attribute entry"
    );
    let kept_now = match interp.heap.get(ObjectRef(after[0])).fields[1] {
        Value::Object(o) => o.0,
        ref other => panic!("kept object was not remapped: {other:?}"),
    };
    assert_eq!(
        table_answer(&interp.property_attrs, kept_now, "attr"),
        Some((false, true, false)),
        "property_attrs must follow its object"
    );
    assert_eq!(interp.heap.get(ObjectRef(kept_now)).fields[0], Value::Int(42));
}

#[test]
fn memo_survives_a_real_sweep_only_collection() {
    let mut interp = Interpreter::new();
    let shape = interp.object_shape();

    // A 300-long reachable chain keeps most of the arena alive, so the
    // collector sweeps instead of compacting.
    let head = interp.heap.allocate(shape, 2);
    let mut tail = head;
    for i in 0..299 {
        let next = interp.heap.allocate(shape, 2);
        interp.heap.get_mut(tail).fields[0] = Value::Object(next);
        interp.heap.get_mut(next).fields[1] = Value::Int(i as i32);
        tail = next;
    }
    interp.global_env = Some(Value::Object(head));

    // A little garbage, well under the 50 % compaction trigger.
    churn(&mut interp, shape, 60);

    interp
        .property_attrs
        .insert((head.0, "attr".into()), (true, false, true));
    let probe = interp.heap.allocate(shape, 1);
    let probe_index = probe.0;
    interp.heap.get_mut(tail).fields[0] = Value::Object(probe);
    assert_eq!(table_answer(&interp.property_attrs, probe_index, "probe"), None);

    let epoch = interp.property_attrs.epoch();
    let stats = collect_vm_heap(&mut interp, &[]);
    assert!(!stats.compacted, "this heap must take the sweep-only path");
    assert_eq!(
        interp.property_attrs.epoch(),
        epoch,
        "a sweep-only collection must not invalidate the memo"
    );

    if memo_observable() {
        let before = attr_memo_hit_count();
        assert_eq!(table_answer(&interp.property_attrs, probe_index, "probe"), None);
        assert!(
            attr_memo_hit_count() > before,
            "a sweep-only collection must not flush the memo"
        );
    }
}

// ---------------------------------------------------------------------------
// Behavioural: descriptor semantics across collections, jx vs node
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Ok,
    Err(i32),
    Signal(i32),
    Hang,
}

struct Run {
    outcome: Outcome,
    stdout: String,
}

impl Run {
    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out()),
            Outcome::Err(c) => format!("exited {} — output `{}`", c, self.out()),
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG".to_string(),
        }
    }

    fn out(&self) -> String {
        self.stdout.trim().to_string()
    }
}

fn find_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("release"));
            dirs.push(d.join("debug"));
            dirs.push(d);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("release"));
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("release"));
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

fn find_node() -> Option<PathBuf> {
    for d in std::env::var("PATH").unwrap_or_default().split(':') {
        if d.is_empty() {
            continue;
        }
        let p = PathBuf::from(d).join("node");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn scratch(tag: &str, src: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx_attrs_rekey");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    dir.join(format!(
        "{}_{}_{}_{}.js",
        tag,
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ))
}

fn run_jx(jx: &Path, src: &str, env: Option<(&str, &str)>) -> Run {
    let path = scratch("j", src);
    if std::fs::write(&path, src).is_err() {
        return Run { outcome: Outcome::Err(-1), stdout: String::new() };
    }
    let run = spawn(jx, &path, true, env);
    let _ = std::fs::remove_file(&path);
    run
}

fn run_node(node: &Path, src: &str) -> Run {
    let path = scratch("n", src);
    let shimmed = format!("var print=console.log;\n{}", src);
    if std::fs::write(&path, shimmed).is_err() {
        return Run { outcome: Outcome::Err(-1), stdout: String::new() };
    }
    let run = spawn(node, &path, false, None);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(bin: &Path, path: &Path, vm_only: bool, env: Option<(&str, &str)>) -> Run {
    let mut cmd = Command::new(bin);
    if vm_only {
        // The side table under test is the bytecode VM's: force that path so a
        // native-tier compile can never mask a divergence.
        cmd.arg("--tier=vm-only");
    }
    if let Some((k, v)) = env {
        cmd.env(k, v);
    }
    cmd.arg(path).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(_) => return Run { outcome: Outcome::Err(-1), stdout: String::new() },
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if start.elapsed() > Duration::from_secs(180) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Run { outcome: Outcome::Hang, stdout: String::new() };
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => return Run { outcome: Outcome::Err(-1), stdout: String::new() },
        }
    }
    let out = child.wait_with_output().ok();
    match out {
        Some(o) => {
            let stdout = String::from_utf8_lossy(&o.stdout).to_string();
            let outcome = match o.status.code() {
                Some(0) => Outcome::Ok,
                Some(c) => Outcome::Err(c),
                None => Outcome::Signal(signal_of(&o.status)),
            };
            Run { outcome, stdout }
        }
        None => Run { outcome: Outcome::Err(-1), stdout: String::new() },
    }
}

fn signal_of(status: &std::process::ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        status.signal().unwrap_or(0)
    }
    #[cfg(not(unix))]
    {
        let _ = status;
        0
    }
}

/// The program below is written to be identical in jx and node, and to force
/// repeated collections between the descriptor operations: tens of thousands
/// of short-lived objects with ordinary property writes churn the attrs side
/// table and its memo while the heap collects repeatedly, and the descriptor
/// answers taken *after* the churn are what the memo could get wrong. (The
/// loop counts are deliberately modest: the integration shard may run this
/// against a debug build of `jx`, which is far slower than the release one.)
const DESCRIPTOR_ACROSS_GC: &str = r#"
var out = [];
function p(x) { out.push(String(x)); }

// 1. defineProperty on an EXISTING field (the one transition that records an
//    attribute without changing the shape), then a churn, then re-check.
var o = {a: 1, b: 2, c: 3};
Object.defineProperty(o, 'a', {writable: false, enumerable: false, configurable: false});
o.a = 99;
p('a1=' + o.a);
p('keys1=' + Object.keys(o).join(','));
var d1 = Object.getOwnPropertyDescriptor(o, 'a');
p('desc1=' + [d1.value, d1.writable, d1.enumerable, d1.configurable].join(','));

var sink = 0;
for (var i = 0; i < 80000; i++) {
  var t = {x: i, y: i + 1};
  t.z = i * 2;
  sink = (sink + t.z) & 0xffff;
  if (i % 3 === 0) delete t.y;
}
p('sink=' + sink);

p('a2=' + o.a);
p('keys2=' + Object.keys(o).join(','));
var d2 = Object.getOwnPropertyDescriptor(o, 'a');
p('desc2=' + [d2.value, d2.writable, d2.enumerable, d2.configurable].join(','));
p('delA=' + (delete o.a));
p('a3=' + o.a);

// 2. freeze across a second churn.
var f = {p: 1, q: 2};
Object.freeze(f);
for (var i = 0; i < 20000; i++) { var u = {m: i}; u.n = i; sink = (sink + u.n) & 0xffff; }
f.p = 7;
f.r = 8;
p('f=' + f.p + ',' + f.r);
p('ffrozen=' + Object.isFrozen(f) + ',' + Object.isSealed(f) + ',' + Object.isExtensible(f));
p('fkeys=' + Object.keys(f).join(','));

// 3. enumerability change, then for-in across a churn.
var e = {one: 1, two: 2, three: 3};
Object.defineProperty(e, 'two', {enumerable: false});
var seen = [];
for (var k in e) seen.push(k);
p('forin1=' + seen.join(','));
for (var i = 0; i < 20000; i++) { var v = {a: i, b: i}; v.c = i; sink = (sink + v.c) & 0xffff; }
var seen2 = [];
for (var k in e) seen2.push(k);
p('forin2=' + seen2.join(','));
p('keysE=' + Object.keys(e).join(','));

// 4. non-configurable delete, and delete + re-add of a configurable one.
var g = {};
g.k = 1;
Object.defineProperty(g, 'k', {configurable: false});
p('delG=' + (delete g.k) + ',k=' + g.k);
var h = {m: 1};
p('delH=' + (delete h.m) + ',m=' + h.m);
h.m = 2;
p('m2=' + h.m);

// 5. writes after the churn to objects created before it.
o.b = 5;
p('b=' + o.b + ',keys3=' + Object.keys(o).join(','));
p('sink2=' + sink);
print(out.join('|'));
"#;

#[test]
fn descriptor_semantics_across_collections_match_node() {
    let jx = match find_binary() {
        Some(p) => p,
        None => {
            println!("SKIP: no jx binary (set CARGO_TARGET_DIR)");
            return;
        }
    };
    let memo_on = run_jx(&jx, DESCRIPTOR_ACROSS_GC, None);
    assert_eq!(memo_on.outcome, Outcome::Ok, "jx: {}", memo_on.describe());

    // The kill switch must be neutral: the memo is an accelerator, so with it
    // off the program must produce byte-identical output.
    let memo_off = run_jx(&jx, DESCRIPTOR_ACROSS_GC, Some(("JX_ATTR_MEMO", "0")));
    assert_eq!(memo_off.outcome, Outcome::Ok, "jx (memo off): {}", memo_off.describe());
    assert_eq!(
        memo_on.out(),
        memo_off.out(),
        "JX_ATTR_MEMO=0 must not change a single answer"
    );

    let node = match find_node() {
        Some(p) => p,
        None => {
            println!("SKIP differential: no node on PATH");
            return;
        }
    };
    let reference = run_node(&node, DESCRIPTOR_ACROSS_GC);
    assert_eq!(reference.outcome, Outcome::Ok, "node: {}", reference.describe());
    assert_eq!(
        memo_on.out(),
        reference.out(),
        "jx (--tier=vm-only) must agree with node across collections\njx:   {}\nnode: {}",
        memo_on.out(),
        reference.out()
    );
}

/// The same churn, but the descriptor answers are taken from objects that are
/// themselves allocated and discarded inside the loop, so the memo is being
/// carried across a compaction while it is hot.
const PER_ITERATION_DESCRIPTORS: &str = r#"
var out = [];
function p(x) { out.push(String(x)); }
var bad = 0;
for (var i = 0; i < 30000; i++) {
  var o = {a: i, b: i + 1, c: i + 2};
  Object.defineProperty(o, 'a', {writable: false});
  if (i % 7 === 0) Object.defineProperty(o, 'b', {enumerable: false});
  o.a = -1;                     // must be ignored
  if (o.a !== i) bad++;
  var d = Object.getOwnPropertyDescriptor(o, 'a');
  if (d.writable !== false || d.value !== i) bad++;
  var keys = Object.keys(o).join(',');
  var want = (i % 7 === 0) ? 'a,c' : 'a,b,c';
  if (keys !== want) bad++;
  if ((delete o.c) !== true) bad++;
  if (Object.keys(o).join(',') !== ((i % 7 === 0) ? 'a' : 'a,b')) bad++;
}
p('bad=' + bad);
p('done');
print(out.join('|'));
"#;

#[test]
fn per_iteration_descriptors_across_collections_match_node() {
    let jx = match find_binary() {
        Some(p) => p,
        None => {
            println!("SKIP: no jx binary (set CARGO_TARGET_DIR)");
            return;
        }
    };
    let memo_on = run_jx(&jx, PER_ITERATION_DESCRIPTORS, None);
    assert_eq!(memo_on.outcome, Outcome::Ok, "jx: {}", memo_on.describe());
    let memo_off = run_jx(&jx, PER_ITERATION_DESCRIPTORS, Some(("JX_ATTR_MEMO", "0")));
    assert_eq!(memo_off.outcome, Outcome::Ok, "jx (memo off): {}", memo_off.describe());
    assert_eq!(memo_on.out(), memo_off.out(), "JX_ATTR_MEMO=0 must be neutral");

    if let Some(node) = find_node() {
        let reference = run_node(&node, PER_ITERATION_DESCRIPTORS);
        assert_eq!(reference.outcome, Outcome::Ok, "node: {}", reference.describe());
        assert_eq!(
            memo_on.out(),
            reference.out(),
            "jx must agree with node on per-iteration descriptors\njx:   {}\nnode: {}",
            memo_on.out(),
            reference.out()
        );
    } else {
        println!("SKIP differential: no node on PATH");
    }
}
