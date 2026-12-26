//! Builtin-method resolution contract for `ops_async::call_builtin`.
//!
//! `call_builtin` routes a method name to its implementation through a chain of
//! prefix/name tests followed by the main dispatch table. A fast guard now
//! skips the `Temporal.*`-only resumable starts (which take ownership of the
//! receiver and argument vector) for every other builtin, so this suite pins
//! both halves of that contract:
//!
//! * ordinary builtins still resolve to the same implementation with the same
//!   `this` and the same arguments (values are the `node`/V8 answers);
//! * `Temporal.*` methods still resolve exactly as before, including the
//!   proxy-option and calendar-name routes that live inside the guarded
//!   region;
//! * names that do not resolve still produce a clean `TypeError`, and a wrong
//!   receiver still throws rather than silently coercing.
//!
//! One test per behaviour, each driving the real `jx` binary through
//! `std::process::Command` with a hard wall-clock budget (a program still
//! running at the deadline is killed and reported as a hang, which fails). A
//! program killed by a signal fails too — a clean non-zero exit is the only
//! acceptable failure mode. The binary is located via `CARGO_TARGET_DIR`; if
//! it is absent every test prints `SKIP` and returns, so `cargo test` never
//! fails merely because the binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(20);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// Running the binary
// ---------------------------------------------------------------------------

#[derive(Debug)]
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
    /// stdout with each line trimmed and the lines joined by one space, so a
    /// multi-`print` program compares as one string.
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out()),
            Outcome::Err(c) => {
                let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG: still running after 20s".to_string(),
        }
    }
}

fn find_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("debug"));
            dirs.push(d.join("release"));
            dirs.push(d);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target").join("release"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
    dirs.push(PathBuf::from("target").join("release"));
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

/// A tiny non-cryptographic hash, only to keep scratch filenames distinct.
fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Run `src` through the engine, writing it to a unique scratch file first.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_call_builtin_fast");
    let _ = std::fs::create_dir_all(&dir);
    // A unique name per *call* keeps concurrent test threads from colliding.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "c_{}_{}_{}.js",
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ));
    if std::fs::write(&path, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(jx: &Path, path: &Path) -> Run {
    let mut child = match Command::new(jx)
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {}", e),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = child
                    .stdout
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
                let stderr = child
                    .stderr
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
                use std::os::unix::process::ExitStatusExt;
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
                    return Run {
                        outcome: Outcome::Hang,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                return Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {}", e),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Assertions
// ---------------------------------------------------------------------------

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
    );
    assert_eq!(run.out(), want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
}

fn expect_err(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
}

// ---------------------------------------------------------------------------
// Ordinary builtin methods still resolve to the same implementation.
// Every expected value is the `node` (V8) answer.
// ---------------------------------------------------------------------------

#[test]
fn ordinary_builtin_methods_resolve() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "char_code_at", "print('abc'.charCodeAt(1));", "98");
    expect_out(&jx, "array_index_of", "print([1,2,3].indexOf(2));", "1");
    expect_out(&jx, "math_floor", "print(Math.floor(3.7));", "3");
    expect_out(&jx, "math_max", "print(Math.max(1,5,3));", "5");
    expect_out(&jx, "object_keys", "print(Object.keys({a:1,b:2}).length);", "2");
    expect_out(&jx, "number_is_integer", "print(Number.isInteger(5));", "true");
    expect_out(&jx, "string_from_char_code", "print(String.fromCharCode(65,66));", "AB");
    expect_out(&jx, "array_join", "print([3,1].join('-'));", "3-1");
    expect_out(&jx, "json_stringify", "print(JSON.stringify({a:[1,2]}));", "{\"a\":[1,2]}");
    expect_out(&jx, "number_to_string_radix", "print((255).toString(16));", "ff");
    expect_out(&jx, "parse_int", "print(parseInt('  42px',10));", "42");
    expect_out(&jx, "array_is_array", "print(Array.isArray([]));", "true");
    expect_out(&jx, "string_concat", "print('x'.concat('y','z'));", "xyz");
    expect_out(&jx, "object_assign", "print(JSON.stringify(Object.assign({a:1},{b:2})));", "{\"a\":1,\"b\":2}");
    expect_out(&jx, "math_round", "print(Math.round(2.5)+Math.abs(-3)+Math.min(4,2));", "8");
}

// ---------------------------------------------------------------------------
// A wrong receiver throws instead of silently coercing, and an unknown method
// still produces a clean error. `node` reports a `TypeError` for each case.
// ---------------------------------------------------------------------------

#[test]
fn wrong_receiver_and_unknown_method_still_throw() {
    let Some(jx) = binary() else { return };
    for (name, src) in [
        ("push_null", "Array.prototype.push.call(null, 1);"),
        ("string_to_string_number", "String.prototype.toString.call(5);"),
        ("to_fixed_string", "Number.prototype.toFixed.call('x', 2);"),
        ("object_keys_null", "Object.keys.call(null);"),
        ("map_get_plain", "Map.prototype.get.call({}, 1);"),
        ("missing_on_object", "({}).nope();"),
        ("missing_on_string", "'x'.nope();"),
        ("missing_on_math", "Math.nope(1);"),
        ("missing_on_array", "[].nope();"),
    ] {
        expect_err(&jx, name, src);
    }
    // The error is a TypeError, not an internal failure.
    let run = run_jx(&jx, "try { ({}).nope(); } catch (e) { print(e.constructor.name); }");
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "unknown_method_constructor: {}",
        run.describe()
    );
    assert_eq!(run.out(), "TypeError", "unknown method must throw a TypeError");
}

// ---------------------------------------------------------------------------
// Subclasses, `Symbol.toStringTag`, bound builtins and spread arguments keep
// their observable behaviour.
// ---------------------------------------------------------------------------

#[test]
fn subclass_tag_bound_and_spread_paths() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "array_subclass_push",
        "class A extends Array {} var a = new A(); a.push(1); print(a.length);",
        "1",
    );
    expect_out(
        &jx,
        "string_subclass_method",
        "class S extends String {} print(new S('hi').toUpperCase());",
        "HI",
    );
    expect_out(
        &jx,
        "symbol_to_string_tag",
        "var o = {}; o[Symbol.toStringTag] = 'X'; print(Object.prototype.toString.call(o));",
        "[object X]",
    );
    expect_out(
        &jx,
        "symbol_to_string_tag_getter",
        "class C { get [Symbol.toStringTag]() { return 'C'; } } print(Object.prototype.toString.call(new C()));",
        "[object C]",
    );
    expect_out(&jx, "bound_static", "var f = Math.max.bind(null,1); print(f(5));", "5");
    expect_out(
        &jx,
        "bound_method",
        "var g = 'abc'.charCodeAt.bind('abc'); print(g(2));",
        "99",
    );
    expect_out(
        &jx,
        "bound_push",
        "var h = Array.prototype.push.bind([1]); print(h(2));",
        "2",
    );
    expect_out(&jx, "spread_static", "print(Math.max(...[1,9,3]));", "9");
    expect_out(
        &jx,
        "spread_method",
        "var a = []; a.push(...[1,2,3]); print(a.join(','));",
        "1,2,3",
    );
}

// ---------------------------------------------------------------------------
// The guarded region: `Temporal.*` resolution is unchanged. Values are the
// `node --harmony-temporal` answers except where marked — the two marked cases
// pin engine behaviour that already deviated from V8 before the guard existed
// (they are included so the guard cannot silently change them).
// ---------------------------------------------------------------------------

#[test]
fn temporal_routes_unchanged() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "plain_date_add",
        "print(Temporal.PlainDate.from('2020-01-01').add({days:1}).toString());",
        "2020-01-02",
    );
    expect_out(
        &jx,
        "plain_date_until_largest_unit",
        "print(Temporal.PlainDate.from('2020-01-31').until('2020-03-01',{largestUnit:'months'}).months);",
        "1",
    );
    expect_out(
        &jx,
        "duration_total_relative_to",
        "print(Temporal.Duration.from('PT1H30M').total({relativeTo:'2020-01-01',unit:'minutes'}));",
        "90",
    );
    expect_out(
        &jx,
        "plain_date_to_string_calendar_name",
        "print(Temporal.PlainDate.from('2020-01-01').toString({calendarName:'always'}));",
        "2020-01-01[u-ca=iso8601]",
    );
    expect_out(
        &jx,
        "instant_from_epoch_milliseconds",
        "print(Temporal.Instant.fromEpochMilliseconds(0).toString());",
        "1970-01-01T00:00:00Z",
    );
    expect_out(
        &jx,
        "plain_year_month_to_plain_date",
        "print(Temporal.PlainYearMonth.from('2020-01').toPlainDate({day:5}).toString());",
        "2020-01-05",
    );
    expect_out(
        &jx,
        "duration_from_string",
        "print(Temporal.Duration.from('P1D').toString());",
        "P1D",
    );
    expect_out(
        &jx,
        "plain_date_to_zoned_date_time",
        "print(Temporal.PlainDate.from('2020-01-01').toZonedDateTime('UTC').toString());",
        "2020-01-01T00:00:00+00:00[UTC]",
    );
    expect_out(
        &jx,
        "plain_date_with",
        "print(Temporal.PlainDate.from('2020-01-01').with({month:2}).toString());",
        "2020-02-01",
    );
    expect_out(
        &jx,
        "plain_date_to_json",
        "print(Temporal.PlainDate.from('2020-01-01').toJSON());",
        "2020-01-01",
    );
    expect_out(
        &jx,
        "plain_date_compare",
        "print(Temporal.PlainDate.compare('2020-01-01','2020-01-02'));",
        "-1",
    );
    expect_out(
        &jx,
        "plain_date_equals",
        "print(Temporal.PlainDate.from('2020-01-01').equals('2020-01-01'));",
        "true",
    );
    expect_out(
        &jx,
        "now_plain_date_length",
        "print(Temporal.Now.plainDateISO().toString().length);",
        "10",
    );
    expect_out(
        &jx,
        "duration_add",
        "print(Temporal.Duration.from({days:1}).add({hours:2}).toString());",
        "P1DT2H",
    );
    expect_out(
        &jx,
        "plain_month_day_to_plain_date",
        "print(Temporal.PlainMonthDay.from('01-05').toPlainDate({year:2020}).toString());",
        "2020-01-05",
    );
    expect_out(
        &jx,
        "plain_date_subtract",
        "print(Temporal.PlainDate.from('2020-01-01').subtract({days:1}).toString());",
        "2019-12-31",
    );
    // Proxy option bags still reach the resumable `Temporal.*` starts.
    expect_out(
        &jx,
        "until_proxy_options",
        "var o = new Proxy({}, {get:function(t,k){return k==='largestUnit'?'days':undefined;}, has:function(){return false;}}); \
         print(Temporal.PlainDate.from('2020-01-01').until('2020-02-01',o).days);",
        "31",
    );
    expect_out(
        &jx,
        "duration_round_proxy_options",
        "var o = new Proxy({}, {get:function(t,k){return k==='smallestUnit'?'hours':undefined;}, has:function(){return false;}}); \
         print(Temporal.Duration.from('PT90M').round(o).toString());",
        "PT2H",
    );
    // Proxy *operand* bags and the `toString` options bag are observed through
    // the resumable `[[Get]]` too (`r57_temporal_bag_start`). These two cases
    // used to be pinned as deviations: the synchronous `vm_get_prop` the frozen
    // adapters read the bag with reports `undefined` for a Proxy, so
    // `add(proxyBag)` ignored `days` and `toString({get calendarName})`
    // dropped the `[u-ca=…]` annotation. Both now answer what V8 answers
    // (node v22.24.0, `--harmony-temporal`): 2020-01-03 and
    // `2020-01-01[u-ca=iso8601]`.
    expect_out(
        &jx,
        "plain_date_add_proxy_bag",
        "var b = new Proxy({}, {get:function(t,k){return k==='days'?2:undefined;}, has:function(){return false;}}); \
         print(Temporal.PlainDate.from('2020-01-01').add(b).toString());",
        "2020-01-03",
    );
    expect_out(
        &jx,
        "plain_date_to_string_proxy",
        "var o = new Proxy({}, {get:function(t,k){return k==='calendarName'?'always':undefined;}, has:function(){return false;}}); \
         print(Temporal.PlainDate.from('2020-01-01').toString(o));",
        "2020-01-01[u-ca=iso8601]",
    );
    // The same bag read through a *getter* (no Proxy involved) must agree.
    expect_out(
        &jx,
        "plain_date_add_accessor_bag",
        "var b = {get days(){return 2;}}; \
         print(Temporal.PlainDate.from('2020-01-01').add(b).toString());",
        "2020-01-03",
    );
    expect_out(
        &jx,
        "plain_date_to_string_accessor_options",
        "var o = {get calendarName(){return 'always';}}; \
         print(Temporal.PlainDate.from('2020-01-01').toString(o));",
        "2020-01-01[u-ca=iso8601]",
    );
    // Temporal errors keep their class and stay clean.
    expect_err(
        &jx,
        "temporal_bad_receiver",
        "Temporal.PlainDate.prototype.toString.call({});",
    );
    expect_err(&jx, "temporal_unknown_method", "Temporal.PlainDate.from('2020-01-01').nope();");
}

// ---------------------------------------------------------------------------
// The guard is stateless: interleaving non-Temporal and Temporal builtin calls
// must not let one influence the other, and a non-Temporal builtin called right
// after a Temporal one still resolves normally.
// ---------------------------------------------------------------------------

#[test]
fn interleaved_temporal_and_ordinary_calls() {
    let Some(jx) = binary() else { return };
    let src = "\
        var out = '';\
        for (var i = 0; i < 3; i++) {\
          out += Math.floor(i + 0.5) + ',';\
          out += Temporal.PlainDate.from('2020-01-01').add({days:i}).toString() + ',';\
          out += [i].indexOf(i) + ',';\
          out += Temporal.Duration.from('PT' + (i + 1) + 'H').toString() + ',';\
          out += Object.keys({a:i}).length + ';';\
        }\
        print(out);";
    expect_out(
        &jx,
        "interleaved",
        src,
        "0,2020-01-01,0,PT1H,1;1,2020-01-02,0,PT2H,1;2,2020-01-03,0,PT3H,1;",
    );
}

// ---------------------------------------------------------------------------
// A repeated hot loop keeps producing identical results (a resolution cache,
// if any, must not go stale or leak across receivers).
// ---------------------------------------------------------------------------

#[test]
fn repeated_resolution_is_stable() {
    let Some(jx) = binary() else { return };
    let src = "\
        var s = 0;\
        for (var i = 0; i < 2000; i++) {\
          s += Math.floor(i / 2);\
          s += 'abcdef'.charCodeAt(i % 6);\
          s += [5, 6, 7].indexOf(6 + (i % 2) * 0);\
        }\
        print(s);";
    // node: sum(floor(i/2), i<2000) = 999000, plus the `abcdef` code units
    // (198996) plus 2000 for `indexOf(6)` = 1199996.
    expect_out(&jx, "repeated", src, "1199996");
}
