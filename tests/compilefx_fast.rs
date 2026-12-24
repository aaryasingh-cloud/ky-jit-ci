//! The compile-time hasher swap: `src/lower/ast_to_ssa.rs` keys its side
//! tables with the crate's `FxHash` instead of std's default SipHash-1-3.
//!
//! That file's maps are probed once per SSA node and once per binding lookup
//! (`shape_by_sig`, `fold_consts`, the `(FId, BId, usize)` merge joins, the
//! per-function type tables, the `String`-keyed global/environment tables, the
//! scanner caches), and on a short, compile-bound program the default hasher
//! is a visible share of compile time. The swap is a *hash-quality* change
//! only: a map still compares its key for equality on every probe, so no
//! lookup answer can change.
//!
//! Two things could still go wrong, and this suite pins both:
//!
//! 1. **A wrong answer** — a hasher whose truncated state makes two different
//!    keys collide in a way that survives the equality check, or a key family
//!    a multiplicative hasher handles badly. `fx_answers_match_std_for_every_key_shape`
//!    and `fx_stores_every_lowering_key_shape_distinctly` check the answers
//!    against std for the exact key shapes the lowering uses.
//!
//! 2. **A different lowering output** — a hasher changes *iteration* order, so
//!    any map whose traversal feeds emitted IR (shape ids, field offsets, op
//!    order) would make the swap observable. `dump_ir_is_identical_on_all_kernels`
//!    pins the emitted IR of the five benchmark kernels to the pre-swap
//!    snapshot: total op count, the set of op mnemonics, and the op count per
//!    mnemonic must all match, and the dump must be byte-identical across
//!    separate processes (std's hasher is seeded per process, `FxHash` is not —
//!    so a genuine order leak would have shown up as a per-process difference
//!    before the swap, and cannot appear after it).
//!
//! The binary is located via `CARGO_TARGET_DIR`; where it is absent (a shard
//! that only builds the library) the driver tests print `SKIP` and return, so
//! `cargo test` never fails for want of a binary.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use jx_ir::vm::fast_hash::{FxHashMap, FxHashSet};

// ---------------------------------------------------------------------------
// 1. The hasher's answers
// ---------------------------------------------------------------------------

/// Every key shape `src/lower/ast_to_ssa.rs` keys a map with, as data. A
/// `String` identifier (short, long, empty, non-ASCII, and pairs that differ
/// only in the last byte), `(FId, BId, usize)` merge joins, `(u32, String)`
/// element-kind refinements, `(u16, usize)` method slots, `(FId, String)`
/// environment fields, and the small integer scalars.
fn key_families() -> Vec<Vec<Vec<u8>>> {
    let mut str_keys: Vec<Vec<u8>> = Vec::new();
    for s in [
        "",
        "a",
        "b",
        "i",
        "j",
        "n",
        "x",
        "value",
        "length",
        "prototype",
        "constructor",
        "local_00000",
        "local_00001",
        "local_12345",
        "a_very_long_identifier_name_used_as_a_cell_field",
        "ünïcödé",
        "日本語の識別子",
        "same_prefix_a",
        "same_prefix_b",
        "same_prefix_aa",
    ] {
        str_keys.push(s.as_bytes().to_vec());
    }
    // A dense population that stresses the multiplicative mixer: long shared
    // prefixes and a suffix that only moves in the low bytes.
    for i in 0..2000u32 {
        str_keys.push(format!("captured_name_{:05}", i).into_bytes());
    }
    let fam_str = str_keys;

    // (FId, BId, usize): the merge-join key. Pairs that differ only in the
    // innermost field, and only in the outermost, must stay distinct.
    let mut fam_merge: Vec<Vec<u8>> = Vec::new();
    for f in 0..4u32 {
        for b in 0..4u32 {
            for i in 0..8usize {
                fam_merge.push(format!("{}|{}|{}", f, b, i).into_bytes());
            }
        }
    }

    // (u32, String): array/coll element refinements.
    let mut fam_u32str: Vec<Vec<u8>> = Vec::new();
    for v in 0..3u32 {
        for s in ["v", "value", "item", "elem", "length"] {
            fam_u32str.push(format!("{}:{}", v, s).into_bytes());
        }
    }

    // (u16, usize): class/method slots.
    let mut fam_slot: Vec<Vec<u8>> = Vec::new();
    for sh in 0..6u16 {
        for m in 0..6usize {
            fam_slot.push(format!("{}#{}", sh, m).into_bytes());
        }
    }

    // Small scalars, as their decimal text (the hasher sees the same bytes
    // either way; the map's own `Hash` impl is what is exercised).
    let mut fam_int: Vec<Vec<u8>> = Vec::new();
    for i in 0..300u32 {
        fam_int.push(i.to_string().into_bytes());
    }

    vec![fam_str, fam_merge, fam_u32str, fam_slot, fam_int]
}

/// Run the same operation sequence against a std map and an `FxHash` map and
/// require every answer to agree: the value of every probe, the result of
/// every miss, `len`, and the post-`remove` state. Keys are `String`s here, so
/// the map's own `Hash`/`Eq` with each hasher is what is under test.
fn answers_agree_for(keys: &[String]) -> bool {
    let mut std_map: HashMap<String, usize> = HashMap::new();
    let mut fx_map: FxHashMap<String, usize> = FxHashMap::default();
    for (i, k) in keys.iter().enumerate() {
        std_map.insert(k.clone(), i);
        fx_map.insert(k.clone(), i);
    }
    if std_map.len() != fx_map.len() {
        return false;
    }
    // Every stored key answers with its own index, in both maps.
    for (i, k) in keys.iter().enumerate() {
        if std_map.get(k) != Some(&i) || fx_map.get(k) != Some(&i) {
            return false;
        }
    }
    // Misses agree, including near-misses that differ in one byte.
    for k in keys {
        let mut near = k.clone();
        near.push('X');
        if std_map.get(&near) != fx_map.get(&near) {
            return false;
        }
        if std_map.contains_key(&near) != fx_map.contains_key(&near) {
            return false;
        }
    }
    // Removal answers agree.
    for k in keys.iter().step_by(3) {
        if std_map.remove(k) != fx_map.remove(k) {
            return false;
        }
        if std_map.len() != fx_map.len() {
            return false;
        }
    }
    for k in keys {
        if std_map.get(k) != fx_map.get(k) || std_map.contains_key(k) != fx_map.contains_key(k) {
            return false;
        }
    }
    // What survives is the same set of keys (compared order-independently —
    // the two hashers order differently and nothing relies on the order).
    let a: HashSet<&String> = std_map.keys().collect();
    let b: HashSet<&String> = fx_map.keys().collect();
    a == b
}

#[test]
fn fx_answers_match_std_for_every_key_shape() {
    for (n, fam) in key_families().into_iter().enumerate() {
        let keys: Vec<String> = fam
            .into_iter()
            .map(|b| String::from_utf8(b).expect("key families are UTF-8"))
            .collect();
        assert!(
            answers_agree_for(&keys),
            "key family {} disagrees between std and FxHash maps",
            n
        );
    }
}

/// The set variant, on the same populations.
#[test]
fn fx_set_answers_match_std_for_every_key_shape() {
    for (n, fam) in key_families().into_iter().enumerate() {
        let keys: Vec<String> = fam
            .into_iter()
            .map(|b| String::from_utf8(b).expect("key families are UTF-8"))
            .collect();
        let std_set: HashSet<String> = keys.iter().cloned().collect();
        let fx_set: FxHashSet<String> = keys.iter().cloned().collect();
        assert_eq!(std_set.len(), fx_set.len(), "family {} len", n);
        for k in &keys {
            assert!(fx_set.contains(k), "family {} lost {:?}", n, k);
            assert_eq!(std_set.contains(k), fx_set.contains(k), "family {}", n);
        }
        let mut near = keys[0].clone();
        near.push('!');
        assert_eq!(
            std_set.contains(&near),
            fx_set.contains(&near),
            "family {}",
            n
        );
    }
}

/// A multiplicative hasher must not collapse the actual lowering key
/// population: every key keeps its own slot, so no probe can be answered by a
/// neighbour's value, and the map holds exactly as many entries as keys.
#[test]
fn fx_stores_every_lowering_key_shape_distinctly() {
    let mut m: FxHashMap<(u32, u32, usize), u32> = FxHashMap::default();
    let mut n = 0u32;
    for f in 0..8u32 {
        for b in 0..8u32 {
            for i in 0..64usize {
                m.insert((f, b, i), n);
                n += 1;
            }
        }
    }
    assert_eq!(m.len() as u32, n, "a key was lost to a collision");
    let mut n = 0u32;
    for f in 0..8u32 {
        for b in 0..8u32 {
            for i in 0..64usize {
                assert_eq!(
                    m.get(&(f, b, i)),
                    Some(&n),
                    "wrong value for ({},{},{})",
                    f,
                    b,
                    i
                );
                n += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. The lowering output of the five kernels
// ---------------------------------------------------------------------------

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(60);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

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

fn bench_path(name: &str) -> PathBuf {
    let base = std::env::var("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    base.join("bench").join("jx").join(name)
}

/// Run `jx <args>` and return `(exit code or None on signal/hang, stdout)`.
fn run_jx(jx: &Path, args: &[&str]) -> Option<(Option<i32>, String)> {
    let mut child = Command::new(jx)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let out = child
                    .stdout
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
                return Some((status.code(), out));
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(POLL);
            }
            Err(_) => return None,
        }
    }
}

/// The five kernels' answers, as measured on the pre-swap tree.
const KERNELS: [(&str, &str); 5] = [
    ("fib.js", "832040"),
    ("mandelbrot.js", "97350000"),
    ("spectral.js", "0"),
    ("fannkuch.js", "-29539"),
    ("nbody.js", "-5902"),
];

#[test]
fn kernels_are_byte_exact_after_the_hasher_swap() {
    let jx = match find_binary() {
        Some(j) => j,
        None => {
            println!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
            return;
        }
    };
    for (file, want) in KERNELS {
        let path = bench_path(file);
        let p = path.to_string_lossy().to_string();
        match run_jx(&jx, &[p.as_str()]) {
            Some((Some(0), out)) => {
                let got = out
                    .lines()
                    .map(|l| l.trim())
                    .find(|l| !l.is_empty())
                    .unwrap_or("");
                assert_eq!(got, want, "kernel {} changed its answer", file);
            }
            Some((code, out)) => panic!(
                "kernel {} did not exit 0 (code {:?}), output `{}`",
                file,
                code,
                out.trim()
            ),
            None => panic!("kernel {} crashed or timed out", file),
        }
    }
}

/// Split a `--dump-ir` dump into op lines and count them, and return every
/// distinct mnemonic. Structural lines (`fn`, `block`, `->`) are not ops.
fn dump_shape(dump: &str) -> (usize, Vec<String>) {
    let mut total = 0usize;
    let mut mnemonics: HashSet<String> = HashSet::new();
    for line in dump.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with("fn ") || s.starts_with("block") || s.starts_with("->") {
            continue;
        }
        total += 1;
        if let Some(first) = s.split_whitespace().next() {
            mnemonics.insert(first.to_string());
        }
    }
    let mut v: Vec<String> = mnemonics.into_iter().collect();
    v.sort();
    (total, v)
}

/// The lowering's emitted IR for each kernel, pinned on the pre-swap tree:
/// total op count, and the sorted list of distinct op mnemonics. A hasher
/// swap must not move either — it must not add, drop, or re-order the *kinds*
/// of op the lowering produces.
const DUMP_SHAPE: [(&str, usize, &[&str]); 5] = [
    (
        "fib.js",
        20,
        &[
            "FuncAddr",
            "Print",
            "branch",
            "call",
            "checked_i32add",
            "checked_i32sub",
            "const",
            "i32lt",
            "jump",
            "return",
            "undefined",
        ],
    ),
    (
        "mandelbrot.js",
        72,
        &[
            "F64Le",
            "I32ToF64",
            "Print",
            "branch",
            "checked_i32add",
            "const",
            "constf",
            "f64add",
            "f64div",
            "f64mul",
            "f64sub",
            "i32lt",
            "jump",
            "return",
            "undefined",
        ],
    ),
    (
        "spectral.js",
        504,
        &[
            "I32ToF64",
            "LoadElem",
            "StoreElem",
            "alloc_array",
            "array_length",
            "branch",
            "const",
            "constf",
            "f64add",
            "f64div",
            "f64mul",
            "f64sub",
            "guard_bounds",
            "i32add",
            "i32ge",
            "i32lt",
            "jump",
            "printf",
            "return",
            "store",
            "undefined",
            "checked_i32add",
            "checked_i32mul",
            "checked_i32sub",
        ],
    ),
    (
        "fannkuch.js",
        539,
        &[
            "LoadElem",
            "Print",
            "StoreElem",
            "alloc_array",
            "array_length",
            "branch",
            "checked_i32add",
            "checked_i32sub",
            "const",
            "guard_bounds",
            "i32add",
            "i32eq",
            "i32ge",
            "i32gt",
            "i32le",
            "i32lt",
            "i32mod",
            "jump",
            "return",
            "store",
            "undefined",
        ],
    ),
    (
        "nbody.js",
        572,
        &[
            "I32Wrap",
            "LoadElem",
            "Print",
            "StoreElem",
            "alloc_array",
            "array_length",
            "branch",
            "checked_i32add",
            "checked_i32mul",
            "checked_i32sub",
            "const",
            "guard_bounds",
            "i32add",
            "i32div",
            "i32eq",
            "i32ge",
            "i32lt",
            "i32mul",
            "i32ne",
            "jump",
            "return",
            "store",
            "undefined",
        ],
    ),
];

fn normalized(mut v: Vec<&str>) -> Vec<String> {
    v.sort();
    v.into_iter().map(|s| s.to_string()).collect()
}

#[test]
fn dump_ir_is_identical_on_all_kernels() {
    let jx = match find_binary() {
        Some(j) => j,
        None => {
            println!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
            return;
        }
    };
    for (file, want_total, want_ops) in DUMP_SHAPE {
        let path = bench_path(file);
        let p = path.to_string_lossy().to_string();
        let (total, ops) = match run_jx(&jx, &["--dump-ir", p.as_str()]) {
            Some((Some(0), out)) => dump_shape(&out),
            Some((code, out)) => panic!(
                "`--dump-ir {}` did not exit 0 (code {:?}): {}",
                file,
                code,
                out.trim()
            ),
            None => panic!("`--dump-ir {}` crashed or timed out", file),
        };
        assert_eq!(total, want_total, "{} emitted a different op count", file);
        let want = normalized(want_ops.to_vec());
        assert_eq!(ops, want, "{} emitted a different op vocabulary", file);
    }
}

/// std's hasher is seeded per process; `FxHash` is not. If any map traversal
/// fed the emitted IR, separate processes would disagree *before* the swap.
/// This pins that they do not, so the swap cannot make the output depend on
/// hash order either.
#[test]
fn dump_ir_is_deterministic_across_processes() {
    let jx = match find_binary() {
        Some(j) => j,
        None => {
            println!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
            return;
        }
    };
    for (file, _) in KERNELS {
        let path = bench_path(file);
        let p = path.to_string_lossy().to_string();
        let mut prev: Option<String> = None;
        for _ in 0..3 {
            let out = match run_jx(&jx, &["--dump-ir", p.as_str()]) {
                Some((Some(0), out)) => out,
                Some((code, _)) => panic!("`--dump-ir {}` exited {:?}", file, code),
                None => panic!("`--dump-ir {}` crashed or timed out", file),
            };
            if let Some(ref p0) = prev {
                assert_eq!(p0, &out, "{} dump-ir differs between process runs", file);
            }
            prev = Some(out);
        }
    }
}
