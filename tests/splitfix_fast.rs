// Differential pins for the guarded native `@@split` loop and the hoisted
// subject view in the `String.prototype.split` path — see
// `Interpreter::vm_regexp_split_fast` / `regexp_split_scan` /
// `publish_legacy_match` in `src/vm/ops_async.rs` and `Regex::find_view_into`
// in `src/runtime/regexp.rs`.
//
// The reference algorithm calls `exec` once per input position, and
// `Regex::find_utf16_into` rebuilds the whole `u16 -> u32` view of the subject
// on every call. On a rope subject `SharedString::units()` also walks the rope
// per unit, so `split` was quadratic in the subject length: 5.2 s / 22.6 s for
// ~1k / ~2k separators against 210 ms for the same subject as a flat literal.
// The native loop materialises the subject ONCE — its UTF-16 units and the
// engine's code-unit view — and skips the guest-visible `lastIndex` pair on a
// splitter no guest code can reach.
//
// Every case below is pinned to the answer `node` v22.24.0 gives for the same
// program, and the same program is run twice against the SAME binary
// (`--tier=vm-only`, then the default tier) so a tier cannot silently differ.
// The cases cover exactly the traps the fast path must not disturb:
//
//   * captured groups are interleaved into the result, `undefined` captures
//     included, and the capture order is the group order;
//   * `limit` counts everything pushed (separators AND captures), `0` yields
//     `[]` and a huge limit behaves like no limit;
//   * leading/trailing/interior empty segments, an empty subject, and
//     patterns that can match the empty string (which must not loop);
//   * `g`/`y` flags are accepted, the ORIGINAL regexp's `lastIndex` is never
//     written, and a literal is a fresh object per evaluation;
//   * `u` mode splits astral characters as one step, non-`u` mode splits them
//     into surrogate halves;
//   * the legacy `RegExp` statics (`RegExp.lastMatch`, `.input`,
//     `.leftContext`, `.rightContext`, `$1`) end on the LAST successful
//     `exec`, including an empty match skipped at the previous split point;
//   * a rope subject answers exactly like the flat string with the same units;
//   * and the rope cost grows with the subject, not with its square.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program. Every pinned program here is tiny; only the
/// scaling case does real work.
const TIMEOUT: Duration = Duration::from_secs(120);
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
    // test always runs against the tree it was compiled from. The search below
    // is only a fallback for a hand-run `cargo test` that did not build it.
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

fn spawn(jx: &Path, path: &Path, vm_only: bool) -> Outcome {
    let mut cmd = Command::new(jx);
    // The loop under test lives in the bytecode VM. A hybrid build would
    // otherwise be free to compile the program natively; `--tier=vm-only` is
    // accepted by every build flavour.
    if vm_only {
        cmd.arg("--tier=vm-only");
    }
    cmd.arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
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

fn scratch(name: &str, src: &str) -> Option<PathBuf> {
    let dir = std::env::temp_dir().join("jx_splitfix_fast");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("sf_{}_{}_{}.js", std::process::id(), n, fnv(src)));
    std::fs::write(&path, src).ok()?;
    let _ = name;
    Some(path)
}

fn text(o: &Outcome) -> String {
    match o {
        Outcome::Ok(s) => s.clone(),
        Outcome::Err(c, first) => format!("<exited {c}: {first}>"),
        Outcome::Signal(s) => format!("<signal {s}>"),
        Outcome::Hang => "<hang>".to_string(),
    }
}

/// Run `src` on the VM tier and on the default tier; both must equal `expected`.
fn check(name: &str, src: &str, expected: &str) {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: no jx binary at CARGO_BIN_EXE_jx or target/debug");
        return;
    };
    let Some(path) = scratch(name, src) else {
        panic!("{name}: could not write scratch file");
    };
    let vm = spawn(&jx, &path, true);
    let default = spawn(&jx, &path, false);
    let _ = std::fs::remove_file(&path);
    let got_vm = text(&vm);
    let got_default = text(&default);
    assert_eq!(
        got_vm, expected,
        "{name}: --tier=vm-only answered `{got_vm}`, node says `{expected}`"
    );
    assert_eq!(
        got_default, expected,
        "{name}: default tier answered `{got_default}`, node says `{expected}`"
    );
}

#[test]
fn captures_limit_and_empty_segments() {
    // Captures interleave into the result (`undefined` for a group that did not
    // participate), `limit` counts pushes, and the empty-segment rules hold.
    check(
        "captures_limit_and_empty_segments",
        r#"
var a = "a1b2c".split(/(\d)/);
print(a.length + ":" + a.join("|"));
print("a,b,c,d".split(/,/, 2).join("|"));
print("a,b,c,d".split(/,/, 0).length);
print("a,b,c,d".split(/,/, 3).join("|"));
print("a,b,c,d".split(/,/, -1).join("|"));
print(",a,".split(/,/).join("|"));
print("".split(/,/).length + ":" + JSON.stringify("".split(/,/)));
print("abc".split(/(?:)/).join("|"));
print(",;".split(/[,;]/).join("|"));
print("a  b".split(/\s+/).join("|"));
print("test".split(undefined).join("|"));
print("a,b".split(",").join("|"));
print(JSON.stringify("a,b".split(/(-)/)));
print(JSON.stringify("a1b".split(/(\d)|(b)/)));
print(JSON.stringify("a1b2".split(/(\d)/, 3)));
print(JSON.stringify("ab1cd2ef".split(/[0-9]/)));
print(JSON.stringify("x1y22z".split(/\d+/)));
print(JSON.stringify("a1b".split(/(?<d>\d)/)));
print("aaa".split(/a/).length + ":" + "2024-01-02".split(/-0/).join("|"));
print(JSON.stringify("abc".split(/b?/)));
"#,
        r#"5:a|1|b|2|c a|b 0 a|b|c a|b|c|d |a| 1:[""] a|b|c || a|b test a|b ["a,b"] ["a","1",null,"",null,"b",""] ["a","1","b"] ["ab","cd","ef"] ["x","y","z"] ["a","1","b"] 4:2024|1|2 ["a","c"]"#,
    );
}

#[test]
fn flags_lastindex_and_observability() {
    // `g`/`y` are accepted and never written on the ORIGINAL regexp (split uses
    // a fresh splitter), a literal is a fresh object per evaluation, an astral
    // character is one step under `u` and two under no-`u`, and a guest
    // `constructor` getter is consulted exactly once per split.
    check(
        "flags_lastindex_and_observability",
        r#"
var re = /,/g;
re.lastIndex = 2;
var parts = "a,b,c".split(re);
print(parts.join("|") + " lastIndex=" + re.lastIndex);
var re2 = /,/y;
re2.lastIndex = 4;
print("a,b,c".split(re2).join("|") + " li=" + re2.lastIndex);
print("a,b".split(/,/g).join("|") + "|" + "a,b".split(/,/i).join("|"));
print((/,/ === /,/) + " " + (/,/g === /,/) + " " + /,/.source + " " + /,/g.flags);
print("A1b2C".split(/\d/).join("|"));
var origCtor = RegExp.prototype.constructor;
var gets = 0;
Object.defineProperty(RegExp.prototype, "constructor", {
  configurable: true,
  get: function () { gets++; return origCtor; }
});
print("a,b,c".split(/,/).join("|") + " gets=" + gets);
Object.defineProperty(RegExp.prototype, "constructor", {
  configurable: true, writable: true, value: origCtor
});
print("a,b,c".split(/,/).join("|") + " gets=" + gets);
print(JSON.stringify("a\uD83D\uDE00b".split(/(?:)/u)));
print(JSON.stringify("a\uD83D\uDE00b".split(/(?:)/)));
print(JSON.stringify("a\uD83D\uDE00b".split(/\uD83D\uDE00/)));
"#,
        r#"a|b|c lastIndex=2 a|b|c li=4 a|b|a|b false false , g A|b|C a|b|c gets=1 a|b|c gets=1 ["a","😀","b"] ["a","\ud83d","\ude00","b"] ["a","b"]"#,
    );
}

#[test]
fn legacy_regexp_statics_end_on_the_last_match() {
    // The reference algorithm runs `exec` once per position and every
    // successful `exec` overwrites the legacy statics, so the observable end
    // state is the LAST successful match — including an empty match that was
    // skipped because it ended at the previous split point (`"abc".split(/b?/)`
    // ends on the empty match at 2, hence leftContext "ab", rightContext "c").
    check(
        "legacy_regexp_statics_end_on_the_last_match",
        r#"
"a1b2".split(/\d/);
print("s:" + RegExp.lastMatch + ":" + RegExp.input);
var parts = "x7y".split(/(\d)/);
print("t:" + RegExp.lastMatch + ":" + RegExp["$1"] + ":" + JSON.stringify(parts));
print("u:" + JSON.stringify("".split(/(?:)/)) + ":" + RegExp.lastMatch + ":" + RegExp.input);
"abc".split(/b?/);
print("v:" + RegExp.lastMatch + ":" + RegExp.leftContext + ":" + RegExp.rightContext);
"#,
        "s:2:a1b2 t:7:7:[\"x\",\"7\",\"y\"] u:[]:: v::ab:c",
    );
}

#[test]
fn rope_subject_answers_like_the_flat_string() {
    // Same units, two storages: the concat loop builds a rope, `join` a flat
    // string. Both splits must answer identically.
    check(
        "rope_subject_answers_like_the_flat_string",
        r#"
function build(n) {
  var s = "";
  for (var i = 0; i < n; i++) { s = s + ("f" + i + ","); }
  return s;
}
var rope = build(64);
var pieces = [];
for (var i = 0; i < 64; i++) { pieces.push("f" + i); }
var flat = pieces.join(",") + ",";
print(rope.length + " " + flat.length + " " + (rope === flat));
var rp = rope.split(/,/);
var fp = flat.split(/,/);
print(rp.length + " " + fp.length + " " + (rp.join("|") === fp.join("|")));
print(rp[0] + "," + rp[63] + "," + JSON.stringify(rp[64]));
print(JSON.stringify(rope.split(/(f\d)/, 5)));
print(JSON.stringify(rope.split(/\d+/).length));
print(JSON.stringify(rope.split(/,/, 3)));
print(rope.split(/,/).length === fp.length);
"#,
        r#"246 246 true 65 65 true f0,f63,"" ["","f0",",","f1",","] 65 ["f0","f1","f2"] true"#,
    );
}

#[test]
fn rope_split_is_not_quadratic() {
    // The old lane rebuilt the whole subject view per position (and walked the
    // rope per unit), so eight times the separators cost ~64x the time. With
    // one materialised view the growth is with the subject, not its square:
    // allow 24x plus a fixed allowance for process/clock noise, which still
    // rejects a quadratic lane by a wide margin.
    let Some(jx) = find_binary() else {
        println!("SKIP rope_split_is_not_quadratic: no jx binary");
        return;
    };
    let src = r#"
function build(n) {
  var s = "";
  for (var i = 0; i < n; i++) { s = s + "a,"; }
  return s;
}
var small = build(200);
var big = build(1600);
var t0 = Date.now();
var a = small.split(/,/);
var t1 = Date.now();
var t2 = Date.now();
var b = big.split(/,/);
var t3 = Date.now();
print((t1 - t0) + " " + (t3 - t2) + " " + a.length + " " + b.length);
"#;
    let Some(path) = scratch("rope_split_is_not_quadratic", src) else {
        panic!("could not write scratch file");
    };
    let vm = spawn(&jx, &path, true);
    let default = spawn(&jx, &path, false);
    let _ = std::fs::remove_file(&path);
    for (label, out) in [("--tier=vm-only", &vm), ("default tier", &default)] {
        let got = text(out);
        let fields: Vec<u64> = got
            .split_whitespace()
            .filter_map(|f| f.parse::<u64>().ok())
            .collect();
        assert_eq!(
            fields.len(),
            4,
            "{label}: expected `<small_ms> <big_ms> <len> <len>`, got `{got}`"
        );
        assert_eq!(fields[2], 201, "{label}: small split length `{got}`");
        assert_eq!(fields[3], 1601, "{label}: big split length `{got}`");
        let small = fields[0] as f64;
        let big = fields[1] as f64;
        assert!(
            big <= small * 24.0 + 250.0,
            "{label}: 8x the separators cost {big} ms against {small} ms — \
             split is still quadratic in the subject length"
        );
        println!("{label}: n=200 {small} ms, n=1600 {big} ms");
    }
}
