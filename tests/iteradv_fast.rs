// Differential pins for the iterator-advance fast lanes (for-of over packed
// arrays, strings, Map and Set) — see `src/vm/ops_iter.rs` (`iter_fast_on`,
// `ascii_unit_value`) and `Interpreter::iterator_next_builtin` /
// `call_builtin` in `src/vm/ops_async.rs`.
//
// Every case is run twice against the SAME binary: once with the lanes on
// (the default) and once with `JX_ITER_FAST=0`. The two answers must be
// byte-identical, and both must equal the `node` v22.24.0 answer recorded
// here. That makes the A/B switch a semantic no-op by construction, and pins
// the observable iteration protocol the lanes must not disturb:
//
//   * holes yield `undefined`, appended elements are visited (live length),
//     deleted elements are skipped, `length = n` truncates;
//   * the iteration order and the yielded values of Map/Set/string/typed
//     array iterators;
//   * string steps are single code POINTS (a surrogate pair is one step, an
//     unpaired surrogate is its own step) and a one-char step is a real
//     string (`===`, `.length`, `.charCodeAt`);
//   * guest-held iterators keep a FRESH `{value, done}` object per `next()`
//     with keys in `["value","done"]` order (only the loop-private record may
//     recycle one);
//   * early `break`/`throw` close the iterator through `return()`;
//   * a replaced `%ArrayIteratorPrototype%.next`, a replaced
//     `Array.prototype[Symbol.iterator]`, a custom `[Symbol.iterator]`, a
//     generator and a Proxy iterator all keep their own protocol.
//
// The binary is `CARGO_BIN_EXE_jx` (cargo builds it for this package), run
// with `--tier=vm-only` so the bytecode lanes under test are the ones that
// execute; a missing binary prints `SKIP` and returns.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program. Every program here is tiny.
const TIMEOUT: Duration = Duration::from_secs(60);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

#[derive(Debug)]
enum Outcome {
    Ok(String),
    Err(i32, String),
    Signal(i32),
    Hang,
}

fn find_binary() -> Option<PathBuf> {
    // `CARGO_BIN_EXE_jx` is the binary cargo builds for this package, so the
    // test always runs against the tree it was compiled from (69 other
    // integration suites use the same handle). The search below is only a
    // fallback for a hand-run `cargo test` that did not build the bin.
    let built = PathBuf::from(env!("CARGO_BIN_EXE_jx"));
    if built.is_file() {
        return Some(built);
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

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn spawn(jx: &Path, path: &Path, iter_fast: Option<bool>) -> Outcome {
    let mut cmd = Command::new(jx);
    // The lanes under test live in the bytecode VM, so pin the VM lane: a
    // hybrid build would otherwise be free to compile the loop natively and
    // never reach them. `--tier=vm-only` is accepted by every build flavour
    // (`tests/vm_only_tier_isolation.rs` relies on the same flag).
    cmd.arg("--tier=vm-only")
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(on) = iter_fast {
        cmd.env("JX_ITER_FAST", if on { "1" } else { "0" });
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Outcome::Err(-1, format!("could not spawn jx: {e}")),
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                use std::io::Read;
                let mut out = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut out);
                }
                let mut err = String::new();
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut err);
                }
                use std::os::unix::process::ExitStatusExt;
                if let Some(sig) = status.signal() {
                    return Outcome::Signal(sig);
                }
                let joined = out
                    .lines()
                    .map(|l| l.trim_end())
                    .collect::<Vec<_>>()
                    .join(" ");
                return match status.code() {
                    Some(0) => Outcome::Ok(joined),
                    Some(c) => Outcome::Err(c, err.lines().next().unwrap_or("").trim().to_string()),
                    None => Outcome::Err(-1, String::new()),
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Outcome::Hang;
                }
                std::thread::sleep(POLL);
            }
            Err(e) => return Outcome::Err(-1, format!("wait failed: {e}")),
        }
    }
}

/// Run `src` with the lanes on and off; both must equal `expected`.
fn check(name: &str, src: &str, expected: &str) {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: no jx binary at CARGO_BIN_EXE_jx or target/debug");
        return;
    };
    let dir = std::env::temp_dir().join("jx_iteradv_fast");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("ia_{}_{}_{}.js", std::process::id(), n, fnv(src)));
    if std::fs::write(&path, src).is_err() {
        panic!("{name}: could not write scratch file");
    }
    let on = spawn(&jx, &path, Some(true));
    let off = spawn(&jx, &path, Some(false));
    let default = spawn(&jx, &path, None);
    let _ = std::fs::remove_file(&path);

    let text = |o: &Outcome| match o {
        Outcome::Ok(s) => s.clone(),
        Outcome::Err(c, first) => format!("<exited {c}: {first}>"),
        Outcome::Signal(s) => format!("<signal {s}>"),
        Outcome::Hang => "<hang>".to_string(),
    };
    let got_on = text(&on);
    let got_off = text(&off);
    let got_default = text(&default);
    assert_eq!(
        got_on, expected,
        "{name}: JX_ITER_FAST=1 answered `{got_on}`, node says `{expected}`"
    );
    assert_eq!(
        got_off, expected,
        "{name}: JX_ITER_FAST=0 answered `{got_off}`, node says `{expected}`"
    );
    assert_eq!(
        got_default, expected,
        "{name}: default (lane on) answered `{got_default}`, node says `{expected}`"
    );
}

#[test]
fn holes_and_live_length() {
    // Holes yield undefined; elements appended during the loop are visited;
    // `length = n` truncates; a deleted element is skipped.
    check(
        "holes_and_live_length",
        r#"
var a = [, "b", , "d"];
var out = [];
for (var v of a) out.push(v === undefined ? "u" : v);
print(out.join(","));
var g = [1, 2];
var seen = [];
for (var v of g) { seen.push(v); if (v === 1) g.push(3); }
print(seen.join(","));
var t = [1, 2, 3, 4];
var seen2 = [];
for (var v of t) { seen2.push(v); if (v === 1) t.length = 2; }
print(seen2.join(","));
var d = [1, 2, 3];
var seen3 = [];
for (var v of d) { seen3.push(v); if (v === 1) delete d[1]; }
print(seen3.join(","));
"#,
        "u,b,u,d 1,2,3 1,2 1,,3",
    );
}

#[test]
fn string_code_points() {
    // One step per code point; a lone surrogate is its own step; a one-char
    // step is a real one-unit string.
    check(
        "string_code_points",
        r#"
var s = "a\u{1F600}b\uD800c";
var parts = [];
for (var ch of s) parts.push(ch.length + ":" + ch.charCodeAt(0));
print(parts.join(" "));
var shown = "";
for (var ch of "xyz") shown += ch;
print(shown === "xyz");
print(typeof (function(){ for (var c of "q") return c; })());
var empty = 0;
for (var c of "") empty++;
print(empty);
"#,
        "1:97 2:55357 1:98 1:55296 1:99 true string 0",
    );
}

#[test]
fn string_ascii_dense() {
    // Every ASCII byte, in order, as single-unit strings (this is the lane
    // the interned unit table serves).
    check(
        "string_ascii_dense",
        r#"
var text = "";
for (var i = 32; i < 127; i++) text += String.fromCharCode(i);
var joined = "";
var n = 0;
for (var ch of text) { joined += ch; n++; }
print(n);
print(joined === text);
var codes = [];
for (var ch of "AZaz09") codes.push(ch.charCodeAt(0));
print(codes.join(","));
var eq = true;
for (var ch of "abc") { if (ch !== "a" && ch !== "b" && ch !== "c") eq = false; }
print(eq);
"#,
        "95 true 65,90,97,122,48,57 true",
    );
}

#[test]
fn map_set_order() {
    // Insertion order, deletion, and the [key, value] pair identity: a Map
    // entry is a fresh array per step, a Set step yields the element itself.
    check(
        "map_set_order",
        r#"
var m = new Map([["a", 1], ["b", 2], ["c", 3]]);
m.delete("b");
m.set("d", 4);
var out = [];
for (var e of m) out.push(e[0] + "=" + e[1]);
print(out.join(","));
var pairs = [];
for (var e of m) pairs.push(e);
print(pairs[0] === pairs[0]);
print(pairs[0] === pairs[1]);
var s = new Set([3, 1, 3, 2]);
var vals = [];
for (var v of s) vals.push(v);
print(vals.join(","));
var keys = [];
for (var k of m.keys()) keys.push(k);
print(keys.join(","));
var entriesViaMethod = [];
for (var e of m.entries()) entriesViaMethod.push(e[0]);
print(entriesViaMethod.join(","));
"#,
        "a=1,c=3,d=4 true false 3,1,2 a,c,d a,c,d",
    );
}

#[test]
fn guest_held_iterator_results_are_fresh() {
    // Only the loop-private record may recycle its result object.
    check(
        "guest_held_iterator_results_are_fresh",
        r#"
var it = [10, 20][Symbol.iterator]();
var r1 = it.next();
var r2 = it.next();
print(r1 === r2);
print(r1.value + "," + r1.done + " " + r2.value + "," + r2.done);
print(Object.keys(r1).join(","));
var sid = "hi"[Symbol.iterator]();
var s1 = sid.next();
var s2 = sid.next();
print(s1 === s2);
print(s1.value + s2.value + s1.done + s2.done);
var mid = new Map([["k", 1]])[Symbol.iterator]();
var m1 = mid.next();
var m2 = mid.next();
print(m1 === m2);
print(m1.done + " " + m2.done);
"#,
        "false 10,false 20,false value,done false hifalsefalse false false true",
    );
}

#[test]
fn break_and_throw_close_the_iterator() {
    check(
        "break_and_throw_close_the_iterator",
        r#"
function tracked() {
  var log = [];
  var iterable = {};
  iterable[Symbol.iterator] = function () {
    var i = 0;
    return {
      next: function () { return { value: i++, done: false }; },
      return: function (v) { log.push("return:" + v); return { value: v, done: true }; },
    };
  };
  for (var x of iterable) { if (x === 2) break; }
  try { for (var y of iterable) { if (y === 1) throw "boom"; } }
  catch (e) { log.push("caught:" + e); }
  return log.join(",");
}
print(tracked());
var arrLog = [];
var arr = [1, 2, 3];
for (var v of arr) { if (v === 2) break; }
print("done:" + arr.length);
"#,
        "return:undefined,return:undefined,caught:boom done:3",
    );
}

#[test]
fn replaced_protocol_is_observed() {
    // A replaced `%ArrayIteratorPrototype%.next` and a replaced
    // `Array.prototype[Symbol.iterator]` are both observable.
    check(
        "replaced_protocol_is_observed",
        r#"
var proto = Object.getPrototypeOf([][Symbol.iterator]());
var original = proto.next;
var calls = 0;
proto.next = function () { calls++; return original.call(this); };
var acc = [];
for (var v of [7, 8]) acc.push(v);
print(acc.join(",") + " calls:" + calls);
proto.next = original;

var saved = Array.prototype[Symbol.iterator];
Array.prototype[Symbol.iterator] = function () {
  var a = this, i = 0;
  return { next: function () {
    return i < a.length ? { value: a[i++] * 100, done: false } : { value: undefined, done: true };
  } };
};
var acc2 = [];
for (var v of [1, 2]) acc2.push(v);
Array.prototype[Symbol.iterator] = saved;
print(acc2.join(","));
"#,
        "7,8 calls:3 100,200",
    );
}

#[test]
fn generator_proxy_and_typed_array() {
    // Generators and Proxy-wrapped iterables keep the generic path; a typed
    // array shares the array iterator prototype but yields its own elements.
    check(
        "generator_proxy_and_typed_array",
        r#"
function* gen() { yield 1; yield 2; yield 3; }
var g = [];
for (var v of gen()) g.push(v);
print(g.join(","));
var pxy = new Proxy([4, 5], {});
var p = [];
for (var v of pxy) p.push(v);
print(p.join(","));
var ta = [];
for (var v of new Uint8Array([9, 8, 7])) ta.push(v);
print(ta.join(","));
var nested = [];
for (var a of [[1, 2], [3]]) for (var b of a) nested.push(b);
print(nested.join(","));
var typedDone = new Int32Array([1])[Symbol.iterator]();
print(typedDone.next().value + " " + typedDone.next().done);
"#,
        "1,2,3 4,5 9,8,7 1,2,3 1 true",
    );
}

#[test]
fn for_of_after_iterator_exhausted() {
    // A completed array iterator clears its target and stays done (appending
    // to the array afterwards must not resurrect it).
    check(
        "for_of_after_iterator_exhausted",
        r#"
var a = [1];
var it = a[Symbol.iterator]();
print(it.next().value + " " + it.next().done);
a.push(2);
print(it.next().done);
var count = 0;
for (var v of a) count++;
print(count);
var again = 0;
for (var v of a) again++;
print(again);
var total = 0;
for (var r = 0; r < 3; r++) for (var v of a) total += v;
print(total);
"#,
        "1 true true 2 2 9",
    );
}

#[test]
fn iterator_helpers_still_drive_the_lanes() {
    // `Iterator.from` / `Iterator.prototype.*` (the `vm_iterator_drive`
    // continuation) must see the same steps the loop does.
    check(
        "iterator_helpers_still_drive_the_lanes",
        r#"
var src = [1, 2, 3, 4, 5];
print(Array.from(src).join(","));
print([...src].join(","));
print(src.values().toArray().join(","));
print(src.values().map(function (x) { return x * 2; }).toArray().join(","));
print(src.values().filter(function (x) { return x % 2 === 1; }).toArray().join(","));
print(src.values().take(2).toArray().join(","));
print(src.values().reduce(function (a, b) { return a + b; }, 0));
print("abc".length + ":" + Array.from("abc").join("|"));
"#,
        "1,2,3,4,5 1,2,3,4,5 1,2,3,4,5 2,4,6,8,10 1,3,5 1,2 15 3:a|b|c",
    );
}

#[test]
fn nested_and_shadowed_builtin_identities() {
    // Two concurrent loops over the same array, an inner loop that appends to
    // the iterated array, and a `next` obtained before the loop.
    check(
        "nested_and_shadowed_builtin_identities",
        r#"
var a = [1, 2, 3];
var pairs = [];
for (var x of a) for (var y of a) pairs.push(x * 10 + y);
print(pairs.length + ":" + pairs[0] + ":" + pairs[pairs.length - 1]);
var b = [1];
var seen = [];
for (var v of b) { seen.push(v); if (v < 3) b.push(v + 1); }
print(seen.join(","));
var it = [5, 6][Symbol.iterator]();
var next = it.next;
print(next.call(it).value);
print(it.next().value);
var holder = { i: 0 };
holder[Symbol.iterator] = function () {
  var self = this;
  return { next: function () { return self.i < 2 ? { value: self.i++, done: false } : { value: undefined, done: true }; } };
};
var hv = [];
for (var v of holder) hv.push(v);
print(hv.join(",") + ":" + holder.i);
"#,
        "9:11:33 1,2,3 5 6 0,1:2",
    );
}
