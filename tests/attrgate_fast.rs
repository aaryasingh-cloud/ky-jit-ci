//! The descriptor side table's **row-index gate** in `AttrTable::get`.
//!
//! `runtime::value::AttrTable` is the per-object `(writable, enumerable,
//! configurable)` side table the VM consults on the property write and
//! descriptor paths. `get` used to go straight to the `(object, key)` probe:
//! hash the pair, walk a hashbrown bucket, compare the name. That is the right
//! answer for an object that *has* an attribute row, but the overwhelmingly
//! common case is an ordinary object with **no row at all** — and for such an
//! object the answer is `None` for *every* key, which the table already knows
//! from its epoch-keyed `ROW_INDEX` bitset (`AttrTable::has_rows_for`).
//!
//! The gate makes `get` ask that bitset first: one bit test answers a row-less
//! receiver with `None`, and only a receiver that *does* have a row takes the
//! unchanged memo + probe path.
//!
//! This suite pins that the gate is an accelerator and nothing else:
//!
//! * **table level** — `get` must answer exactly what the plain `hashbrown`
//!   map it wraps answers, over a grid that covers every object id either side
//!   of every row, for rows of every kind (data descriptor, `length` override,
//!   accessor markers, indexed descriptors, empty and over-long keys), and it
//!   must keep doing so across `insert` / `remove` / `rekey` / `retain_live`
//!   (`retain_live` is the one mutation that removes a row *without* moving
//!   the epoch, so it is the one that can leave a stale "has rows").
//! * **the gate actually fires** — the debug-build hit counter shows a
//!   row-less receiver is answered by the gate, while a receiver with a row
//!   (and a *miss* on such a receiver) is never answered by it. Without this,
//!   "the answers are exact" would also hold for a gate that never fired.
//! * **behavioural** — a descriptor/attribute matrix (`defineProperty`
//!   accessor + data, non-writable, non-configurable, non-enumerable,
//!   `Object.freeze` / `Object.seal`, a prototype accessor, array `length`,
//!   an indexed descriptor, `delete`, `for-in`, `JSON.stringify`, spread,
//!   a `Proxy`) runs through the real `jx` binary on the bytecode VM and
//!   through `node`, and the outputs must match. The same program is run with
//!   `JX_ATTR_GATE=0` (the documented kill switch) and must produce
//!   byte-identical output, so the gate is proved neutral as well as correct.
//!
//! The binary is located via `CARGO_TARGET_DIR` (falling back to `target/`);
//! when it is absent the behavioural case prints `SKIP` and passes, so
//! `cargo test` never fails merely because the binary was not built. A missing
//! `node` skips the differential half the same way.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use jx_ir::runtime::value::{attr_gate_hit_count, AttrTable};
use jx_ir::vm::fast_hash::attr_key;

// ---------------------------------------------------------------------------
// Table level: the gate answers exactly what the map answers
// ---------------------------------------------------------------------------

/// Is the gate observable in this process? `JX_ATTR_GATE=0` is the documented
/// kill switch and release builds compile the hit counter out, so the
/// "the gate answered" assertions are only meaningful when both hold.
fn gate_observable() -> bool {
    cfg!(debug_assertions) && std::env::var_os("JX_ATTR_GATE").map_or(true, |v| v != "0")
}

/// The answer the underlying map gives, bypassing the gate *and* the memo.
fn map_answer(t: &AttrTable, object: usize, key: &str) -> Option<(bool, bool, bool)> {
    // `&**t` is `&AttrMap`, so this resolves to `HashMap::get`, not to the
    // gated `AttrTable::get`.
    (&**t).get(&attr_key(object, key)).copied()
}

/// The answer the table gives (gate first).
fn table_answer(t: &AttrTable, object: usize, key: &str) -> Option<(bool, bool, bool)> {
    t.get(&attr_key(object, key)).copied()
}

/// Assert `table == map` over a grid that covers every index either side of
/// the objects the test used, so a gate bit that is wrong for one object
/// cannot hide behind an index the grid skips.
fn assert_exact(t: &AttrTable, objects: usize, keys: &[&str]) {
    for object in 0..objects {
        for key in keys {
            assert_eq!(
                table_answer(t, object, key),
                map_answer(t, object, key),
                "gate diverged from the map at object {object} key {key:?}"
            );
        }
    }
}

/// Rows of every kind the table can hold, plus keys that are not rows.
fn rows_of_every_kind(t: &mut AttrTable) {
    t.insert((3, "value".into()), (false, true, false)); // data descriptor
    t.insert((4, "length".into()), (false, false, false)); // array length override
    t.insert((4, "«get»0".into()), (true, true, false)); // accessor getter marker
    t.insert((5, "«set»1".into()), (false, true, true)); // accessor setter marker
    t.insert((6, "7".into()), (true, false, true)); // indexed descriptor
    t.insert((7, String::new()), (true, true, true)); // empty key
    t.insert((8, "k".repeat(40)), (false, true, true)); // longer than the memo key
}

const KEYS: &[&str] = &[
    "value", "length", "«get»0", "«set»1", "7", "", "probe", "miss", "«get»3", "«set»3",
];

#[test]
fn gate_is_exact_for_rows_of_every_kind() {
    let mut t = AttrTable::default();
    rows_of_every_kind(&mut t);
    assert_exact(&t, 14, KEYS);
    // The positive cases must still be found — a gate that answered `None`
    // for everything would not be a gate, it would be a wrong answer.
    assert_eq!(table_answer(&t, 3, "value"), Some((false, true, false)));
    assert_eq!(table_answer(&t, 4, "length"), Some((false, false, false)));
    assert_eq!(table_answer(&t, 4, "«get»0"), Some((true, true, false)));
    assert_eq!(table_answer(&t, 5, "«set»1"), Some((false, true, true)));
    assert_eq!(table_answer(&t, 6, "7"), Some((true, false, true)));
    assert_eq!(table_answer(&t, 7, ""), Some((true, true, true)));
    let long = "k".repeat(40);
    assert_eq!(table_answer(&t, 8, &long), Some((false, true, true)));
    // A row-less receiver is a miss for every key, including a key that *is* a
    // row of some other object.
    for key in KEYS {
        assert_eq!(table_answer(&t, 9, key), None, "object 9 has no rows");
    }
}

#[test]
fn gate_follows_every_kind_of_mutation() {
    let mut t = AttrTable::default();
    t.insert((2, "a".into()), (false, true, false));
    t.insert((3, "b".into()), (true, false, true));
    assert_exact(&t, 12, KEYS);

    // A new row makes a previously row-less object answer (epoch moves).
    t.insert((5, "probe".into()), (false, false, true));
    assert_eq!(table_answer(&t, 5, "probe"), Some((false, false, true)));
    assert_exact(&t, 12, KEYS);

    // Removing the only row of an object takes it back to "no rows".
    t.remove(&(5, "probe".to_owned()));
    assert_eq!(table_answer(&t, 5, "probe"), None);
    assert_exact(&t, 12, KEYS);

    // A moving collection re-keys every row under a single epoch step.
    let mut remap = vec![usize::MAX; 12];
    remap[2] = 0;
    remap[3] = 1;
    t.rekey(&remap);
    assert_eq!(table_answer(&t, 0, "a"), Some((false, true, false)));
    assert_eq!(table_answer(&t, 1, "b"), Some((true, false, true)));
    assert_exact(&t, 12, KEYS);
}

/// `retain_live` frees dead rows **without** bumping the epoch, so it must
/// invalidate the row index explicitly: the swept object loses its only row
/// (its misses stay misses, but the bitset must stop claiming it *has* rows),
/// and the surviving object keeps answering.
#[test]
fn gate_is_invalidated_by_a_sweep_that_keeps_the_epoch() {
    let mut t = AttrTable::default();
    t.insert((4, "dead".into()), (true, true, true));
    t.insert((5, "live".into()), (true, true, true));
    // Prime the bitset while both objects still have rows.
    assert!(t.has_rows_for(4));
    assert!(t.has_rows_for(5));
    let epoch_before = t.epoch();
    t.retain_live(|idx| idx == 5);
    assert_eq!(t.epoch(), epoch_before, "a sweep does not move the epoch");

    assert!(!t.has_rows_for(4), "the swept object has no rows left");
    assert!(t.has_rows_for(5));
    assert_exact(&t, 12, KEYS);
    // The *specific* hazard: object 4 is swept and object 6 (row-less before
    // the sweep) then gains a row. A stale bitset must not hide it.
    t.insert((6, "after".into()), (false, true, false));
    assert_eq!(table_answer(&t, 6, "after"), Some((false, true, false)));
    assert_exact(&t, 12, KEYS);
}

#[test]
fn gate_fires_only_for_a_receiver_with_no_row() {
    if !gate_observable() {
        println!("SKIP: gate not observable (release build or JX_ATTR_GATE=0)");
        return;
    }
    let mut t = AttrTable::default();
    t.insert((20, "value".into()), (false, true, false));

    let before = attr_gate_hit_count();
    assert_eq!(table_answer(&t, 21, "value"), None);
    assert!(
        attr_gate_hit_count() > before,
        "a row-less receiver must be answered by the gate, not by the map"
    );

    let before = attr_gate_hit_count();
    assert_eq!(table_answer(&t, 20, "value"), Some((false, true, false)));
    assert_eq!(
        attr_gate_hit_count(),
        before,
        "a receiver with a row must take the unchanged probe path"
    );

    let before = attr_gate_hit_count();
    assert_eq!(table_answer(&t, 20, "other"), None);
    assert_eq!(
        attr_gate_hit_count(),
        before,
        "a miss on a receiver that has rows is a real probe, never a gate hit"
    );
}

// ---------------------------------------------------------------------------
// Behavioural: the real binary, against node, with the flag neutral
// ---------------------------------------------------------------------------

/// A descriptor/attribute matrix. Written without `&&` / `||` on purpose (the
/// VM-only logical lowering is being repaired elsewhere) and deterministic in
/// both engines; `print` is shimmed onto `console.log` for node.
const DESC_JS: &str = r#"
var out = [];
function line(k, v) { out[out.length] = k + "=" + v; }

var plain = { a: 1, b: 2 };
line("plain.a", plain.a);
line("plain.miss", plain.zzz);

var acc = {};
var store = 41;
Object.defineProperty(acc, "g", { get: function () { return store + 1; }, enumerable: true, configurable: true });
line("acc.g", acc.g);
store = 100;
line("acc.g2", acc.g);

var ro = {};
Object.defineProperty(ro, "w", { value: 7, writable: false, enumerable: true, configurable: false });
line("ro.w", ro.w);
try { ro.w = 9; } catch (e) {}
line("ro.w.after", ro.w);

var ne = { shown: 1 };
Object.defineProperty(ne, "hidden", { value: 2, enumerable: false, writable: true, configurable: true });
var seen = "";
for (var k in ne) { seen = seen + k + ","; }
line("ne.forin", seen);
line("ne.hidden", ne.hidden);
line("ne.hidden.own", Object.prototype.hasOwnProperty.call(ne, "hidden"));

var fr = { x: 1 };
Object.freeze(fr);
var frChanged = false;
try { fr.x = 2; if (fr.x === 2) frChanged = true; } catch (e) {}
line("fr.x", fr.x);
line("fr.changed", frChanged);
line("fr.frozen", Object.isFrozen(fr));

var sl = { y: 1 };
Object.seal(sl);
sl.y = 5;
try { sl.z = 1; } catch (e) {}
line("sl.y", sl.y);
line("sl.added", sl.z !== undefined);
line("sl.sealed", Object.isSealed(sl));

var protoObj = {};
Object.defineProperty(protoObj, "pg", { get: function () { return "proto-" + this.tag; }, configurable: true });
var child = Object.create(protoObj);
child.tag = "c";
line("child.pg", child.pg);

var arr = [1, 2, 3];
line("arr.len", arr.length);
Object.defineProperty(arr, "1", { value: 42, writable: true, enumerable: false, configurable: true });
line("arr.1", arr[1]);
var asi = "";
for (var ai in arr) { asi = asi + ai + ","; }
line("arr.forin", asi);
arr.length = 2;
line("arr.len2", arr.length);
line("arr.2", arr[2]);

var arr2 = [9, 8];
Object.defineProperty(arr2, "length", { value: 1 });
line("arr2.len", arr2.length);

var dl = { p: 1, q: 2 };
line("dl.del", delete dl.p);
line("dl.p", dl.p);
line("dl.q", dl.q);

var mix = { s: "t", n: 5 };
Object.defineProperty(mix, "hidden2", { value: 99, enumerable: false, writable: true, configurable: true });
line("mix.json", JSON.stringify(mix));
var spread = Object.assign({}, mix);
line("mix.spread.hidden2", spread.hidden2);
line("mix.spread.n", spread.n);

var up = { v: 1 };
Object.defineProperty(up, "v", { get: function () { return 55; }, configurable: true });
line("up.v.accessor", up.v);
Object.defineProperty(up, "v", { value: 66, writable: true, enumerable: true, configurable: true });
line("up.v.data", up.v);

var pair = {};
var held = 0;
Object.defineProperty(pair, "s", {
  get: function () { return held; },
  set: function (v) { held = v * 2; },
  enumerable: true,
  configurable: true
});
pair.s = 21;
line("pair.s", pair.s);

// A row-less object created *after* rows already exist in the table.
var later = { late: 1 };
line("later.late", later.late);
line("later.miss", later.nope);

if (typeof Proxy === "function") {
  var px = new Proxy({ t: 1 }, { get: function (o, key) { return "px-" + String(key); } });
  line("proxy.get", px.t);
}

print(out.join("\n"));
"#;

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

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx_attrgate_fast");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    dir.join(format!("{}_{}_{}.js", tag, std::process::id(), n))
}

struct Run {
    status: Option<i32>,
    timed_out: bool,
    stdout: String,
    stderr: String,
}

impl Run {
    fn ok(&self) -> bool {
        self.status == Some(0) && !self.timed_out
    }
    fn out(&self) -> String {
        self.stdout.trim().to_string()
    }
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
        Err(_) => {
            return Run {
                status: None,
                timed_out: false,
                stdout: String::new(),
                stderr: format!("spawn failed: {bin:?}"),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if start.elapsed() > Duration::from_secs(180) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Run {
                        status: None,
                        timed_out: true,
                        stdout: String::new(),
                        stderr: "timed out".to_string(),
                    };
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                return Run {
                    status: None,
                    timed_out: false,
                    stdout: String::new(),
                    stderr: "wait failed".to_string(),
                }
            }
        }
    }
    match child.wait_with_output() {
        Ok(o) => Run {
            status: o.status.code(),
            timed_out: false,
            stdout: String::from_utf8_lossy(&o.stdout).to_string(),
            stderr: String::from_utf8_lossy(&o.stderr).to_string(),
        },
        // `wait_with_output` answers `Result<Output, io::Error>` — there is no
        // `None` arm (this used to be `None =>`, which does not type-check:
        // E0308 `Option<_>` vs `Result<Output, Error>`).
        Err(e) => Run {
            status: None,
            timed_out: false,
            stdout: String::new(),
            stderr: format!("wait failed: {e}"),
        },
    }
}

fn run_jx(jx: &Path, src: &str, env: Option<(&str, &str)>) -> Run {
    let path = scratch("j");
    if std::fs::write(&path, src).is_err() {
        return Run {
            status: Some(-1),
            timed_out: false,
            stdout: String::new(),
            stderr: "write failed".to_string(),
        };
    }
    let run = spawn(jx, &path, true, env);
    let _ = std::fs::remove_file(&path);
    run
}

fn run_node(node: &Path, src: &str) -> Run {
    let path = scratch("n");
    let shimmed = format!("var print = function () {{ console.log(Array.prototype.slice.call(arguments).join(' ')); }};\n{}", src);
    if std::fs::write(&path, shimmed).is_err() {
        return Run {
            status: Some(-1),
            timed_out: false,
            stdout: String::new(),
            stderr: "write failed".to_string(),
        };
    }
    let run = spawn(node, &path, false, None);
    let _ = std::fs::remove_file(&path);
    run
}

#[test]
fn descriptor_matrix_matches_node_and_the_gate_is_neutral() {
    let jx = match find_binary() {
        Some(p) => p,
        None => {
            println!("SKIP: no jx binary (set CARGO_TARGET_DIR)");
            return;
        }
    };

    // Gate on (the default) and gate off must be byte-identical: the gate only
    // ever replaces a probe with the `None` that probe would have returned.
    let gated = run_jx(&jx, DESC_JS, None);
    assert!(
        gated.ok(),
        "jx --tier=vm-only failed on the descriptor matrix: status {:?} timed_out {} stderr {}",
        gated.status,
        gated.timed_out,
        gated.stderr
    );
    assert!(!gated.out().is_empty(), "the matrix produced no output");

    let ungated = run_jx(&jx, DESC_JS, Some(("JX_ATTR_GATE", "0")));
    assert!(ungated.ok(), "jx with JX_ATTR_GATE=0 failed: {:?}", ungated.status);
    assert_eq!(
        gated.out(),
        ungated.out(),
        "the row gate changed an observable answer (gate on vs JX_ATTR_GATE=0)"
    );

    let no_memo = run_jx(&jx, DESC_JS, Some(("JX_ATTR_MEMO", "0")));
    assert!(no_memo.ok(), "jx with JX_ATTR_MEMO=0 failed: {:?}", no_memo.status);
    assert_eq!(
        gated.out(),
        no_memo.out(),
        "the memo changed an observable answer (memo on vs JX_ATTR_MEMO=0)"
    );

    // Every descriptor line must be present exactly once, so the comparison
    // below cannot pass by both sides being equally empty.
    for needle in [
        "acc.g=42",
        "acc.g2=101",
        "ro.w.after=7",
        "ne.forin=shown,",
        "ne.hidden=2",
        "fr.frozen=true",
        "sl.sealed=true",
        "child.pg=proto-c",
        "arr.1=42",
        "arr.forin=0,2,",
        "arr2.len=1",
        "dl.p=undefined",
        "mix.json={\"s\":\"t\",\"n\":5}",
        "mix.spread.hidden2=undefined",
        "up.v.accessor=55",
        "up.v.data=66",
        "pair.s=42",
        "later.late=1",
        "later.miss=undefined",
    ] {
        assert!(
            gated.out().lines().any(|l| l == needle),
            "missing expected line {needle:?} in\n{}",
            gated.out()
        );
    }

    let node = match find_node() {
        Some(n) => n,
        None => {
            println!("SKIP differential: no node on PATH");
            return;
        }
    };
    let reference = run_node(&node, DESC_JS);
    assert!(reference.ok(), "node failed on the descriptor matrix: {:?}", reference.status);
    assert_eq!(
        gated.out(),
        reference.out(),
        "jx (gate on) diverged from node on the descriptor matrix"
    );
}
