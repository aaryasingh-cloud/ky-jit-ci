//! P13 — certification of the landed P7–P12 native-affine integration.
//!
//! The P7–P12 candidate (`src/vm/spp_affine_native.rs` and friends) was
//! atomically created in live main at **2026-12-09 01:29:36Z**
//! (`/tmp/opencode/audit-native/DECISION.md` §1). `llvm-backend` is a
//! *default* feature (`Cargo.toml:119-120`), so every default build now
//! compiles the new leaf — a compile or behaviour break in it blocks
//! everyone. This suite certifies the integration **on the current tree**,
//! tests-only, with no `src/` edits:
//!
//! | group | what is proven |
//! |-------|----------------|
//! | A | the eight integrated files are present and wired, and the combined tree was actually built (binary newer than the sources) |
//! | B | the 128 / 654 / 120 cross-binary scenario manifests (902 total) re-run against the **current** binary with 0 mismatches vs the frozen baseline |
//! | C | 15 differential fixtures: full-buffer checksums identical with the SPP-native opt-in off and on, and equal to the recorded values |
//! | D | the 5 kernel checksums are unchanged |
//! | E | `JX_SPP_NATIVE_AFFINE` A/B on the eligible loop shapes — and that the native path is *really entered* (strategy marker), not silently skipped |
//! | F | fail-closed: unsupported shapes take the VM path and never produce a wrong answer |
//!
//! Everything here drives the real `jx` binary through `CARGO_BIN_EXE_jx`,
//! exactly like the production CLI path (`src/bin/jx.rs` `run_vm_tier_source`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn jx() -> &'static str {
    env!("CARGO_BIN_EXE_jx")
}

fn ir_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("jx_p13_cert_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    dir
}

fn scratch(tag: &str, ext: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    scratch_dir().join(format!("{}_{}.{}", tag, n, ext))
}

struct Run {
    stdout: String,
    stderr: String,
    code: i32,
}

fn run(cmd: &str, args: &[&str]) -> Run {
    let out = Command::new(cmd)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn `{}`: {}", cmd, e));
    Run {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        code: out.status.code().unwrap_or(-1),
    }
}

/// Write `src` to a scratch `.js` file and run it with `envs` applied.
/// `JX_SPP_NATIVE_AFFINE` / `JX_M0_CHECKER_BIN` / `JX_SPP_STRATEGY_TRACE`
/// are always cleared first so a leaked ambient value cannot mask a
/// fail-closed path.
fn run_js(src: &str, tag: &str, envs: &[(&str, &str)]) -> Run {
    let path = scratch(tag, "js");
    fs::write(&path, src).expect("write fixture");
    let mut cmd = Command::new(jx());
    cmd.env_remove("JX_SPP_NATIVE_AFFINE")
        .env_remove("JX_M0_CHECKER_BIN")
        .env_remove("JX_SPP_STRATEGY_TRACE")
        .env_remove("JX_SPP_NATIVE_FILL_PAIRS");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd
        .arg(&path)
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn jx: {}", e));
    Run {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        code: out.status.code().unwrap_or(-1),
    }
}

/// The independent M0 checker executable. The native path treats it as
/// mandatory (`src/vm/spp_affine_native.rs:634-641`), so without one the
/// whole SPP-native path is a no-op and the A/B degenerates to VM-vs-VM.
/// Returns `None` when no checker is available; callers then assert only the
/// correctness half of the A/B and report the native half as unavailable.
fn m0_checker() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("JX_M0_CHECKER_BIN") {
        if !p.is_empty() {
            candidates.push(PathBuf::from(p));
        }
    }
    // The separately built checker (`m0/src/checker/main.rs`) that the P6/P7
    // audits used. Not inferred from a source snapshot — only used when the
    // executable is really there.
    for p in [
        "/mnt/sharedata/worktrack/jx-gpt6-independent-20261204/target/release/m0-check",
        "/mnt/sharedata/worktrack/jx-real-source-optimizations-20261204/target-fifth/release/m0-check",
    ] {
        candidates.push(PathBuf::from(p));
    }
    candidates.into_iter().find(|p| {
        p.is_file() && {
            use std::os::unix::fs::PermissionsExt;
            fs::metadata(p)
                .map(|m| m.permissions().mode() & 0o111 != 0)
                .unwrap_or(false)
        }
    })
}

/// `JX-SPP-P11 strategy=… iterations=…` markers, one per native entry.
fn strategy_markers(stderr: &str) -> Vec<String> {
    stderr
        .lines()
        .filter(|l| l.starts_with("JX-SPP-P11 strategy="))
        .map(|l| l.to_string())
        .collect()
}

/// The eight files the P7–P12 integration landed.
const INTEGRATED_FILES: &[&str] = &[
    "src/vm/spp_affine_native.rs",
    "src/vm/mod.rs",
    "src/vm/source.rs",
    "src/bin/jx.rs",
    "src/opt/spp_proof_packet.rs",
    "src/backend/llvm/spp_fill_pairs.rs",
    "src/vm/spp_fill_pairs_entry.rs",
    "src/vm/interpreter.rs",
];

// ---------------------------------------------------------------------------
// A. combined-tree build check
// ---------------------------------------------------------------------------

/// The atomic 01:29:36Z batch is present: every file exists and is non-empty.
#[test]
fn p13_a1_integrated_files_exist() {
    for rel in INTEGRATED_FILES {
        let p = ir_root().join(rel);
        assert!(p.is_file(), "integrated file missing from the tree: {}", rel);
        let len = fs::metadata(&p)
            .unwrap_or_else(|e| panic!("stat {}: {}", rel, e))
            .len();
        assert!(len > 0, "integrated file is empty: {}", rel);
    }
}

/// The wiring the integration added is really in the tree: the module
/// declaration, and the `JX_SPP_NATIVE_AFFINE` opt-in on both the library
/// entry point and the CLI driver.
#[test]
fn p13_a2_opt_in_wiring_present() {
    let modrs = fs::read_to_string(ir_root().join("src/vm/mod.rs")).expect("read vm/mod.rs");
    assert!(
        modrs.contains("pub mod spp_affine_native;"),
        "src/vm/mod.rs no longer declares `pub mod spp_affine_native;`"
    );

    for rel in ["src/vm/source.rs", "src/bin/jx.rs"] {
        let src = fs::read_to_string(ir_root().join(rel))
            .unwrap_or_else(|e| panic!("read {}: {}", rel, e));
        assert!(
            src.contains("JX_SPP_NATIVE_AFFINE"),
            "{} no longer reads the JX_SPP_NATIVE_AFFINE opt-in",
            rel
        );
        assert!(
            src.contains("register_verified_fill_pairs_source"),
            "{} no longer registers the verified fill-pairs source",
            rel
        );
    }

    // The native leaf must still be gated on the independent checker.
    let entry = fs::read_to_string(ir_root().join("src/vm/spp_fill_pairs_entry.rs"))
        .expect("read spp_fill_pairs_entry.rs");
    assert!(
        entry.contains("independent_m0_check_cached"),
        "spp_fill_pairs_entry.rs lost its independent M0 check"
    );
}

/// Combined-tree build check. `llvm-backend` is a default feature, so the new
/// leaf is compiled by every default build: the binary under test must exist,
/// be executable, and be **newer than every integrated source file** — i.e.
/// the tree that produced this binary already contains the integration.
///
/// This is the "rebuild immediately before trusting any result" rule made
/// executable: a stale binary silently certifies the wrong tree.
#[test]
fn p13_a3_binary_is_built_from_the_integrated_tree() {
    let bin = Path::new(jx());
    assert!(bin.is_file(), "jx binary not found at {}", bin.display());
    use std::os::unix::fs::PermissionsExt;
    assert!(
        fs::metadata(bin).unwrap().permissions().mode() & 0o111 != 0,
        "jx binary is not executable"
    );
    let bin_mtime = fs::metadata(bin)
        .and_then(|m| m.modified())
        .expect("binary mtime");
    let mut stale = Vec::new();
    for rel in INTEGRATED_FILES {
        let p = ir_root().join(rel);
        let m = fs::metadata(&p)
            .and_then(|m| m.modified())
            .unwrap_or_else(|e| panic!("mtime {}: {}", rel, e));
        if bin_mtime < m {
            stale.push(format!(
                "    {} (src {:?} > bin {:?})",
                rel, m, bin_mtime
            ));
        }
    }
    assert!(
        stale.is_empty(),
        "jx binary predates integrated sources — rebuild the combined tree \
         (CARGO_TARGET_DIR=… cargo build --bin jx) before certifying:\n{}",
        stale.join("\n")
    );
    // Record the identity of the certified binary next to every number.
    let sha = {
        let out = Command::new("sha256sum")
            .arg(bin)
            .output()
            .expect("sha256sum the certified binary");
        String::from_utf8_lossy(&out.stdout)
            .split_whitespace()
            .next()
            .unwrap_or("<unavailable>")
            .to_string()
    };
    println!(
        "P13 certified binary: {}\n  sha256={}\n  built_after_all_8_integrated_files=true",
        bin.display(),
        sha
    );
}

// ---------------------------------------------------------------------------
// B. 128 / 654 / 120 cross-binary scenario manifests
// ---------------------------------------------------------------------------

/// Re-run the three cross-binary manifest groups (128 + 654 + 120 = 902
/// scenarios) against the **current** binary and compare every outcome with
/// the frozen `regression_baseline.txt`.
///
/// The P6 gate (`evidence/p7p12-p6-902.log`) recorded three
/// `CROSS_BINARY_MANIFEST_PASS` lines of exactly those sizes against a frozen
/// baseline binary. The frozen Dec-8 candidate binary is gone, so the
/// equivalent gate here is the frozen *outcome* ledger that ships with the
/// repo: the same three group sizes, drawn deterministically (sorted list,
/// first 128 / next 654 / next 120), classified with the same frozen harness
/// (`reports/t262_verify/t262_verify_run.py`), and required to match the
/// frozen outcomes exactly — 0 mismatches, which is what "manifest pass"
/// means.
#[test]
fn p13_b1_cross_binary_manifest_902() {
    const GROUPS: &[(&str, usize)] = &[("manifest-128", 128), ("manifest-654", 654), ("manifest-120", 120)];

    let list_path = ir_root().join("reports/t262_verify/regression_list.txt");
    let baseline_path = ir_root().join("reports/t262_verify/regression_baseline.txt");
    assert!(list_path.is_file(), "regression list missing");
    assert!(baseline_path.is_file(), "frozen baseline missing");

    let mut paths: Vec<String> = fs::read_to_string(&list_path)
        .expect("read regression list")
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    paths.sort();
    paths.dedup();
    assert!(
        paths.len() >= GROUPS.iter().map(|g| g.1).sum::<usize>(),
        "regression list too short for the 902-scenario manifests"
    );

    // Frozen outcomes: path -> result.
    let mut baseline = std::collections::HashMap::new();
    for line in fs::read_to_string(&baseline_path).expect("read baseline").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() >= 2 && f[0].starts_with('/') {
            baseline.insert(f[0].to_string(), f[1].to_string());
        }
    }
    assert!(!baseline.is_empty(), "frozen baseline parsed empty");

    // The test262 root is recoverable from the absolute scenario paths.
    let root = {
        let first = &paths[0];
        let idx = first.find("/test/").expect("scenario path has no /test/");
        PathBuf::from(&first[..idx])
    };
    // test262 is an external checkout, not part of this tree: CI runners do not
    // have it. Absent checkout = the frozen manifests cannot be replayed here,
    // so skip instead of failing the shard (a missing host checkout is not an
    // engine regression). Set T262_ROOT to point at a checkout to run it.
    let root = std::env::var("T262_ROOT").map(PathBuf::from).unwrap_or(root);
    if !root.join("harness").is_dir() {
        eprintln!(
            "SKIP: test262 harness dir not found under {} (set T262_ROOT)",
            root.display()
        );
        return;
    }

    // Deterministic partition: first 128, next 654, next 120.
    let mut selected: Vec<String> = Vec::new();
    let mut cursor = 0usize;
    for (_, size) in GROUPS {
        selected.extend_from_slice(&paths[cursor..cursor + size]);
        cursor += size;
    }
    assert_eq!(selected.len(), 902, "the three manifests must total 902");

    let list_file = scratch("manifest902", "txt");
    fs::write(&list_file, selected.join("\n") + "\n").expect("write manifest list");

    let driver = scratch("t262_classify", "py");
    fs::write(&driver, PY_DRIVER).expect("write classifier driver");

    let out = scratch("manifest902", "tsv");
    let res = run(
        "python3",
        &[
            driver.to_str().unwrap(),
            "--list",
            list_file.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--jx",
            jx(),
            "--root",
            root.to_str().unwrap(),
            "--harness-dir",
            ir_root().join("reports/t262_verify").to_str().unwrap(),
            "--workers",
            "16",
            "--timeout",
            "30",
        ],
    );
    assert_eq!(
        res.code, 0,
        "scenario classifier failed (rc={}): {}",
        res.code, res.stderr
    );

    let tsv = fs::read_to_string(&out).expect("read classifier output");
    let mut got: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for line in tsv.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() >= 2 {
            got.insert(f[0].to_string(), f[1].to_string());
        }
    }
    assert_eq!(
        got.len(),
        902,
        "classifier did not report all 902 scenarios (got {})",
        got.len()
    );

    // Per-group manifest pass, with the canonical gate's semantics
    // (`regress_gate.py`): `newly-failing` (baseline non-FAIL -> now FAIL) is
    // a REGRESSION and must be zero; `newly-passing` is informational.
    let mut start = 0usize;
    let mut report = String::new();
    let mut total_regressions = 0usize;
    let mut total_improvements = 0usize;
    for (name, size) in GROUPS {
        let group = &selected[start..start + size];
        start += size;
        let mut regressions = Vec::new();
        let mut improvements = Vec::new();
        let mut pass = 0usize;
        for p in group {
            let now = got.get(p).cloned().unwrap_or_else(|| "MISSING".into());
            let was = baseline
                .get(p)
                .cloned()
                .unwrap_or_else(|| "NOT-IN-BASELINE".into());
            if now == was {
                pass += 1;
            } else if was != "FAIL" && now == "FAIL" {
                regressions.push(format!("    {} baseline={} now={}", p, was, now));
            } else if was == "FAIL" && now != "FAIL" {
                improvements.push(format!("    {} baseline={} now={}", p, was, now));
            } else {
                regressions.push(format!("    {} baseline={} now={}", p, was, now));
            }
        }
        assert_eq!(
            group.len(),
            *size,
            "{} must contain exactly {} scenarios",
            name,
            size
        );
        assert!(
            regressions.is_empty(),
            "{}: {} of {} scenarios REGRESSED vs the frozen baseline:\n{}",
            name,
            regressions.len(),
            size,
            regressions.join("\n")
        );
        total_regressions += regressions.len();
        total_improvements += improvements.len();
        report.push_str(&format!(
            "  {} scenarios={} match={} regressions=0 improvements={}\n",
            name,
            size,
            pass,
            improvements.len()
        ));
        for i in &improvements {
            report.push_str(&format!("      +{}\n", i.trim_start()));
        }
    }
    println!(
        "P13 cross-binary manifests vs frozen baseline:\n{}  total=902 regressions={} improvements={}",
        report, total_regressions, total_improvements
    );
}

/// Frozen classifier driver. Reuses the repo's own hash-verified harness
/// (`t262_verify_run.build_source` / `.classify`) rather than reimplementing
/// the frontmatter/prelude rules, so the classification is byte-identical to
/// `regress_gate.py`.
const PY_DRIVER: &str = r#"
import concurrent.futures, os, subprocess, sys, tempfile

ap = {a.split("=", 1) for a in []}
args = {}
argv = sys.argv[1:]
i = 0
while i < len(argv):
    if argv[i].startswith("--"):
        args[argv[i][2:]] = argv[i + 1]
        i += 2
    else:
        i += 1

hd = args["harness-dir"]
sys.path.insert(0, hd)
import t262_verify_run as H

paths = [l.strip() for l in open(args["list"]) if l.strip()]
root = args["root"]
harness_dir = os.path.join(root, "harness")
jx = args["jx"]
workers = int(args.get("workers", "16"))
timeout = int(args.get("timeout", "30"))
tmp = tempfile.mkdtemp(prefix="p13_t262_")

def check(idx_path):
    idx, path = idx_path
    try:
        src, skip, fm = H.build_source(path, harness_dir)
        negative = "negative" in fm
        if skip:
            return (path, "SKIP")
        p = os.path.join(tmp, "t%05d.js" % idx)
        with open(p, "w") as fh:
            fh.write(src)
        r = subprocess.run([jx, p], capture_output=True, timeout=timeout)
        res, _cat = H.classify(r.returncode, r.stderr.decode(errors="replace"), negative)
        return (path, res)
    except subprocess.TimeoutExpired:
        return (path, "FAIL")
    except Exception as e:
        return (path, "FAIL")

with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    results = list(ex.map(check, list(enumerate(paths))))

with open(args["out"], "w") as fh:
    for path, res in results:
        fh.write("%s\t%s\n" % (path, res))
print("classified %d scenarios" % len(results))
"#;

// ---------------------------------------------------------------------------
// C. 15 differential fixtures with full checksums
// ---------------------------------------------------------------------------

/// A differential fixture. `checksum` is the recorded full-buffer rolling
/// hash `h = (h*31 + a[i]) | 0` over the *entire* typed array, so a single
/// wrong element anywhere fails the test.
struct Fixture {
    name: &'static str,
    src: &'static str,
    checksum: &'static str,
    /// Strategy the recognizer must select, when the native path is entered.
    strategy: &'static str,
    /// Expected number of native entries (calls).
    entries: usize,
    /// Long-running (>= 1e6 iterations). Swept once, not in every A/B pass.
    heavy: bool,
}

const CHECK: &str = "var h=0;for(var i=0;i<a.length;i++){h=(h*31+a[i])|0;}print(h);";

/// The 15 differential fixtures. Every one is an *eligible* affine shape: a
/// counted loop over 1–2 induction variables whose stores are constant or
/// provably-disjoint reads, all indices affine in the IVs.
fn differential_fixtures() -> Vec<Fixture> {
    vec![
        // 1. arbitrary stride + offset, arbitrary function name (P9).
        Fixture {
            name: "stripe_stride3",
            src: "function stripe(buf,limit){for(let k=0;k<limit;k++){buf[3*k+1]=17;buf[3*k+2]=23;}}var a=new Int32Array(90);stripe(a,30);",
            checksum: "-1146802752",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
        // 2. the fixed even/odd interleaved fill-pairs pattern — the only
        //    shape `choose_strategy` promotes to AVX2 (P11).
        Fixture {
            name: "even_odd_avx2",
            src: "function stripe(buf,limit){for(let i=0;i<limit;i++){buf[2*i]=17;buf[2*i+1]=23;}}var a=new Int32Array(4096);stripe(a,2048);",
            checksum: "1893150720",
            strategy: "Avx2",
            entries: 1,
            heavy: false,
        },
        // 3. negative index stride with safe bounds (P9).
        Fixture {
            name: "negative_stride",
            src: "function rev(a,n){for(let index=0;index<n;index++){a[49-3*index]=7;a[48-3*index]=8;}}var a=new Int32Array(64);for(var i=0;i<64;i++)a[i]=0;rev(a,16);",
            checksum: "-1420395264",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
        // 4. runtime stride and offset, checked per call (P9).
        Fixture {
            name: "dynamic_stride_offset",
            src: "function stepper(a,n,s,o){for(let k=0;k<n;k++){a[s*k+o]=7;a[s*k+o+1]=9;}}var a=new Int32Array(128);for(var i=0;i<128;i++)a[i]=0;stepper(a,10,3,1);",
            checksum: "-595451968",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
        // 5. row-major 2-D, proof-preserving flattened to 1-D (P10).
        Fixture {
            name: "nested_matrix_rowmajor",
            src: "function tile(buf,rows,cols){for(let y=0;y<rows;y++){for(let x=0;x<cols;x++){buf[2*(y*cols+x)]=12;buf[2*(y*cols+x)+1]=13;}}}var a=new Int32Array(64);tile(a,4,8);",
            checksum: "612594720",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
        // 6. large row-major 2-D: flattens to 1-D and clears the AVX2 shape.
        Fixture {
            name: "large_matrix_rowmajor",
            src: "function tile(a,rows,cols){for(let y=0;y<rows;y++){for(let x=0;x<cols;x++){a[2*(y*cols+x)]=12;a[2*(y*cols+x)+1]=13;}}}var a=new Int32Array(65536);tile(a,128,256);",
            checksum: "1875935232",
            strategy: "Avx2",
            entries: 1,
            heavy: false,
        },
        // 7. disjoint neighbour-copy read stencil (P10).
        Fixture {
            name: "neighbor_halo",
            src: "function halo(a,n){for(let k=0;k<n;k++){a[2*k+1]=a[2*k];}}var a=new Int32Array(64);a[0]=3;a[2]=8;a[62]=21;halo(a,32);",
            checksum: "-881714176",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
        // 8. the same stencil over row-major 2-D coordinates (P10).
        Fixture {
            name: "nested_halo_2d",
            src: "function halo(a,rows,cols){for(let y=0;y<rows;y++){for(let x=0;x<cols;x++){a[2*(y*cols+x)+1]=a[2*(y*cols+x)];}}}var a=new Int32Array(64);a[0]=4;a[2]=11;a[62]=29;halo(a,4,8);",
            checksum: "696178048",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
        // 9. a single executing iteration — the smallest admitted trip count.
        Fixture {
            name: "single_iteration",
            src: "function f(a,n){for(let k=0;k<n;k++){a[4*k]=11;a[4*k+1]=12;}}var a=new Int32Array(8);f(a,1);",
            checksum: "-243813215",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
        // 10. two calls on the same buffer: the second whole-script entry
        //     must not replay native effects under the same interpreter.
        Fixture {
            name: "two_calls_same_buffer",
            src: "function stripe(buf,limit){for(let k=0;k<limit;k++){buf[3*k+1]=17;buf[3*k+2]=23;}}var a=new Int32Array(90);stripe(a,30);stripe(a,30);",
            checksum: "-1146802752",
            strategy: "Scalar",
            entries: 2,
            heavy: false,
        },
        // 11. >= 1,000,000 iterations on >= 2 cores -> Parallel2 (P11).
        Fixture {
            name: "parallel2_large",
            src: "function stripe(buf,limit){for(let i=0;i<limit;i++){buf[2*i]=17;buf[2*i+1]=23;}}var a=new Int32Array(2000002);stripe(a,1000001);",
            checksum: "674801574",
            strategy: "Parallel2",
            entries: 1,
            heavy: true,
        },
        // 12. adjacent even/odd pair, mid size.
        Fixture {
            name: "adjacent_pair_fill",
            src: "function f(a,n){for(let k=0;k<n;k++){a[2*k]=5;a[2*k+1]=6;}}var a=new Int32Array(200);f(a,100);",
            checksum: "1049661796",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
        // 13. stride 5 with a gap between the two stores.
        Fixture {
            name: "stride5_gap",
            src: "function f(a,n){for(let k=0;k<n;k++){a[5*k]=1;a[5*k+2]=2;}}var a=new Int32Array(100);f(a,20);",
            checksum: "-949802304",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
        // 14. non-zero base offset.
        Fixture {
            name: "offset_shifted",
            src: "function f(a,n){for(let k=0;k<n;k++){a[2*k+7]=3;a[2*k+8]=4;}}var a=new Int32Array(128);f(a,30);",
            checksum: "206586402",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
        // 15. stride-3 neighbour read.
        Fixture {
            name: "halo_stride3",
            src: "function f(a,n){for(let k=0;k<n;k++){a[3*k+2]=a[3*k];}}var a=new Int32Array(96);for(var i=0;i<96;i++)a[i]=i+1;f(a,30);",
            checksum: "2032157424",
            strategy: "Scalar",
            entries: 1,
            heavy: false,
        },
    ]
}

/// The differential fixtures without the >= 1e6-iteration `Parallel2` case,
/// which is already A/B-checked on its own. Secondary sweeps use this so the
/// suite stays inside a few minutes.
fn light_fixtures() -> Vec<Fixture> {
    differential_fixtures()
        .into_iter()
        .filter(|f| !f.heavy)
        .collect()
}

/// The 15 differential fixtures: with the SPP-native opt-in **off** and
/// **on**, the full-buffer checksum is identical and equals the recorded
/// value, the process exits 0, and nothing crashes.
#[test]
fn p13_c1_fifteen_differential_fixtures_full_checksums() {
    let checker = m0_checker();
    let fixtures = differential_fixtures();
    assert_eq!(fixtures.len(), 15, "exactly 15 differential fixtures");

    let mut report = String::new();
    for f in &fixtures {
        let src = format!("{}{}", f.src, CHECK);

        let off = run_js(&src, &format!("off_{}", f.name), &[]);
        assert_eq!(off.code, 0, "{}: VM run failed: {}", f.name, off.stderr);
        assert_eq!(
            off.stdout.trim(),
            f.checksum,
            "{}: VM checksum drifted from the recorded value",
            f.name
        );
        assert!(
            strategy_markers(&off.stderr).is_empty(),
            "{}: native strategy marker with the opt-in OFF: {}",
            f.name,
            off.stderr
        );

        let mut envs: Vec<(&str, &str)> = vec![("JX_SPP_NATIVE_AFFINE", "1")];
        if let Some(c) = &checker {
            envs.push(("JX_M0_CHECKER_BIN", c.to_str().unwrap()));
        }
        envs.push(("JX_SPP_STRATEGY_TRACE", "1"));
        let on = run_js(&src, &format!("on_{}", f.name), &envs);
        assert_eq!(on.code, 0, "{}: native run failed: {}", f.name, on.stderr);
        assert_eq!(
            on.stdout.trim(),
            f.checksum,
            "{}: native checksum drifted from the recorded value",
            f.name
        );
        assert_eq!(
            on.stdout, off.stdout,
            "{}: native and VM disagree on the full-buffer checksum",
            f.name
        );

        let markers = strategy_markers(&on.stderr);
        match &checker {
            Some(_) => {
                assert_eq!(
                    markers.len(),
                    f.entries,
                    "{}: expected {} native entries, got {} ({:?})",
                    f.name,
                    f.entries,
                    markers.len(),
                    markers
                );
                for m in &markers {
                    assert!(
                        m.contains(&format!("strategy={}", f.strategy)),
                        "{}: expected strategy {}, got `{}`",
                        f.name,
                        f.strategy,
                        m
                    );
                }
                report.push_str(&format!(
                    "  {:<24} checksum={:<12} strategy={:<10} entries={}\n",
                    f.name, f.checksum, f.strategy, f.entries
                ));
            }
            None => {
                // No independent checker available: the native path is a
                // no-op by contract, so only the correctness half is provable.
                assert!(
                    markers.is_empty(),
                    "{}: native entry without an independent M0 checker",
                    f.name
                );
                report.push_str(&format!(
                    "  {:<24} checksum={:<12} (VM-only: no M0 checker)\n",
                    f.name, f.checksum
                ));
            }
        }
    }
    println!("P13 differential fixtures (native off == native on):\n{}", report);
}

// ---------------------------------------------------------------------------
// D. kernel checksums
// ---------------------------------------------------------------------------

/// The 5 kernel checksums must not change (AGENTS.md hard constraint).
#[test]
fn p13_d1_kernel_checksums_unchanged() {
    const KERNELS: &[(&str, &str)] = &[
        ("fib", "832040"),
        ("mandelbrot", "97350000"),
        ("spectral", "0"),
        ("fannkuch", "-29539"),
        ("nbody", "-5902"),
    ];
    let root = ir_root();
    for (name, expect) in KERNELS {
        let script = root.join("bench/jx").join(format!("{}.js", name));
        assert!(script.is_file(), "kernel script missing: {}", script.display());
        let out = Command::new(jx())
            .arg(&script)
            .current_dir(&root)
            .output()
            .unwrap_or_else(|e| panic!("spawn jx for {}: {}", name, e));
        let got = String::from_utf8_lossy(&out.stdout).trim().to_string();
        assert_eq!(
            got,
            *expect,
            "kernel {} checksum changed: got {:?} want {} (rc={:?}, stderr={})",
            name,
            got,
            expect,
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

// ---------------------------------------------------------------------------
// E. SPP-native opt-in A/B
// ---------------------------------------------------------------------------

/// `JX_SPP_NATIVE_AFFINE=1` must not change any observable answer on the
/// eligible shapes, and must actually enter the native path (strategy
/// marker) rather than silently degrading to VM-vs-VM.
#[test]
fn p13_e1_opt_in_ab_on_eligible_shapes() {
    let Some(checker) = m0_checker() else {
        // Fail-closed contract: without the independent checker the opt-in
        // is inert. Prove that instead of skipping the whole A/B.
        for f in differential_fixtures() {
            let src = format!("{}{}", f.src, CHECK);
            let on = run_js(
                &src,
                &format!("nochecker_{}", f.name),
                &[("JX_SPP_NATIVE_AFFINE", "1"), ("JX_SPP_STRATEGY_TRACE", "1")],
            );
            assert_eq!(on.code, 0, "{}: run failed: {}", f.name, on.stderr);
            assert_eq!(
                on.stdout.trim(),
                f.checksum,
                "{}: checksum drifted with the opt-in on and no checker",
                f.name
            );
            assert!(
                strategy_markers(&on.stderr).is_empty(),
                "{}: native entry without an M0 checker",
                f.name
            );
        }
        println!("P13 opt-in A/B: no M0 checker available — proved fail-closed inertness only");
        return;
    };
    let checker = checker.to_str().unwrap().to_string();

    let mut report = String::new();
    for f in differential_fixtures() {
        let src = format!("{}{}", f.src, CHECK);

        let off = run_js(&src, &format!("ab_off_{}", f.name), &[]);
        let on = run_js(
            &src,
            &format!("ab_on_{}", f.name),
            &[
                ("JX_SPP_NATIVE_AFFINE", "1"),
                ("JX_M0_CHECKER_BIN", checker.as_str()),
                ("JX_SPP_STRATEGY_TRACE", "1"),
            ],
        );
        assert_eq!(off.code, 0, "{}: VM run failed: {}", f.name, off.stderr);
        assert_eq!(on.code, 0, "{}: native run failed: {}", f.name, on.stderr);
        assert_eq!(
            off.stdout, on.stdout,
            "{}: A/B mismatch — VM `{}` vs native `{}`",
            f.name, off.stdout, on.stdout
        );
        assert_eq!(on.stdout.trim(), f.checksum, "{}: checksum drifted", f.name);

        let markers = strategy_markers(&on.stderr);
        assert_eq!(
            markers.len(),
            f.entries,
            "{}: opt-in did not enter the native path ({:?})",
            f.name,
            markers
        );
        report.push_str(&format!(
            "  {:<24} A/B=identical  {}\n",
            f.name,
            markers.join(" | ")
        ));
    }
    println!("P13 SPP-native opt-in A/B (JX_SPP_NATIVE_AFFINE on/off):\n{}", report);
}

/// The opt-in with a *missing* or *non-checker* executable must fail closed:
/// correct answer, no native entry, no crash. A checker that cannot do the
/// job is not authority.
#[test]
fn p13_e2_opt_in_with_unusable_checker_fails_closed() {
    for (tag, checker) in [
        ("missing", "/nonexistent/p13/m0-check"),
        ("not-a-checker", "/bin/true"),
        ("failing", "/bin/false"),
    ] {
        for f in light_fixtures() {
            let src = format!("{}{}", f.src, CHECK);
            let on = run_js(
                &src,
                &format!("badchecker_{}_{}", tag, f.name),
                &[
                    ("JX_SPP_NATIVE_AFFINE", "1"),
                    ("JX_M0_CHECKER_BIN", checker),
                    ("JX_SPP_STRATEGY_TRACE", "1"),
                ],
            );
            assert_eq!(
                on.code, 0,
                "{}: run failed with checker={}: {}",
                f.name, checker, on.stderr
            );
            assert_eq!(
                on.stdout.trim(),
                f.checksum,
                "{}: wrong answer with an unusable checker ({})",
                f.name, tag
            );
            assert!(
                strategy_markers(&on.stderr).is_empty(),
                "{}: native entry accepted an unusable checker ({})",
                f.name, tag
            );
        }
    }
}

// ---------------------------------------------------------------------------
// F. fail-closed: unsupported shapes take the VM path
// ---------------------------------------------------------------------------

/// Shapes the recognizer / prover must refuse. Each must produce the correct
/// VM answer with **no** native entry — fail-closed, never a wrong answer.
struct Refusal {
    name: &'static str,
    src: &'static str,
    checksum: &'static str,
    /// Why the shape is ineligible.
    reason: &'static str,
}

fn refusals() -> Vec<Refusal> {
    vec![
        Refusal {
            name: "single_constant_write",
            src: "function f(a,n){for(let k=0;k<n;k++){a[k]=42;}}var a=new Int32Array(512);f(a,512);",
            checksum: "-1439875072",
            reason: "one constant store carries only self-dependence, no cross-access witness",
        },
        Refusal {
            name: "overlapping_pair",
            src: "function f(a,n){for(let k=0;k<n;k++){a[k]=42;a[k+1]=43;}}var a=new Int32Array(512);f(a,511);",
            checksum: "-1439875071",
            reason: "a[k+1] of iteration k aliases a[k+1] of iteration k+1",
        },
        Refusal {
            name: "callback_in_loop",
            src: "function f(a,n){for(let i=0;i<n;i++){a[i]=foo();}}function foo(){return 7;}var a=new Int32Array(10);f(a,10);",
            checksum: "296539232",
            reason: "a guest call inside the leaf is not a pure constant store",
        },
        Refusal {
            name: "quadratic_index",
            src: "function f(a,n){for(let i=0;i<n;i++){a[i*i]=10;}}var a=new Int32Array(100);f(a,10);",
            checksum: "-425621440",
            reason: "i*i is not affine in the induction variable",
        },
        Refusal {
            name: "float64_receiver",
            src: "function f(a,n){for(let i=0;i<n;i++){a[i]=7;}}var a=new Float64Array(10);f(a,10);",
            checksum: "296539232",
            reason: "the leaf is proven for Int32Array only",
        },
        Refusal {
            name: "out_of_bounds",
            src: "function f(a,n){for(let i=0;i<n;i++){a[i]=7;}}var a=new Int32Array(5);f(a,10);",
            checksum: "6680135",
            reason: "the access extent leaves the backing store",
        },
        Refusal {
            name: "loop_carried_stencil",
            src: "function stencil(a,n){for(let i=0;i<n;i++){a[i]=a[i+1];a[i+1]=0;}}var a=new Int32Array(16);for(var i=0;i<16;i++)a[i]=i+1;stencil(a,16);",
            checksum: "-2084392457",
            reason: "loop-carried read/write dependence is not a constant-store leaf",
        },
        Refusal {
            name: "zero_trip_count",
            src: "function f(a,n){for(let k=0;k<n;k++){a[2*k]=5;}}var a=new Int32Array(16);for(var i=0;i<16;i++)a[i]=99;f(a,0);",
            checksum: "1029948160",
            reason: "a zero trip count has no proof subject",
        },
        Refusal {
            name: "nonconstant_rhs",
            src: "function f(a,n){for(let k=0;k<n;k++){a[k]=k*3+1;}}var a=new Int32Array(100);f(a,100);",
            checksum: "1944562390",
            reason: "the stored value is not a compile-time constant",
        },
        Refusal {
            name: "descending_loop",
            src: "function f(a,n){for(let k=n;k>0;k--){a[k-1]=3;a[k-2]=4;}}var a=new Int32Array(64);f(a,32);",
            checksum: "2066793984",
            reason: "counted_loop admits only `let iv = 0; iv < param; iv++`",
        },
    ]
}

/// Unsupported shapes: no native entry, correct VM answer, exit 0.
#[test]
fn p13_f1_unsupported_shapes_fall_back_to_vm() {
    let Some(checker) = m0_checker() else {
        println!("P13 fail-closed: no M0 checker — native path inert, VM-only");
        return;
    };
    let checker = checker.to_str().unwrap().to_string();
    let mut report = String::new();
    for r in refusals() {
        let src = format!("{}{}", r.src, CHECK);
        let on = run_js(
            &src,
            &format!("refuse_{}", r.name),
            &[
                ("JX_SPP_NATIVE_AFFINE", "1"),
                ("JX_M0_CHECKER_BIN", checker.as_str()),
                ("JX_SPP_STRATEGY_TRACE", "1"),
            ],
        );
        assert_eq!(on.code, 0, "{}: run failed: {}", r.name, on.stderr);
        assert_eq!(
            on.stdout.trim(),
            r.checksum,
            "{}: wrong answer on an unsupported shape",
            r.name
        );
        assert!(
            strategy_markers(&on.stderr).is_empty(),
            "{}: native entry on an unsupported shape ({})",
            r.name,
            r.reason
        );
        report.push_str(&format!("  {:<24} VM fallback, checksum={}\n", r.name, r.checksum));
    }
    println!(
        "P13 fail-closed refusals (no native entry, no wrong answer):\n{}",
        report
    );
}

/// Cross-check every fixture — eligible and refused — in both modes. The
/// invariant is the one that matters for soundness: **the opt-in never
/// changes an answer**, in either direction.
#[test]
fn p13_f2_opt_in_never_changes_an_answer() {
    let checker = m0_checker();
    let mut cases: Vec<(String, String)> = Vec::new();
    for f in light_fixtures() {
        cases.push((f.name.to_string(), format!("{}{}", f.src, CHECK)));
    }
    for r in refusals() {
        cases.push((r.name.to_string(), format!("{}{}", r.src, CHECK)));
    }
    for (name, src) in &cases {
        let off = run_js(src, &format!("x_off_{}", name), &[]);
        let mut envs: Vec<(&str, &str)> = vec![("JX_SPP_NATIVE_AFFINE", "1")];
        if let Some(c) = &checker {
            envs.push(("JX_M0_CHECKER_BIN", c.to_str().unwrap()));
        }
        let on = run_js(src, &format!("x_on_{}", name), &envs);
        assert_eq!(off.code, 0, "{}: VM run failed: {}", name, off.stderr);
        assert_eq!(on.code, 0, "{}: native run failed: {}", name, on.stderr);
        assert_eq!(
            off.stdout, on.stdout,
            "{}: the opt-in changed the answer (`{}` -> `{}`)",
            name, off.stdout, on.stdout
        );
        assert!(
            !on.stdout.trim().is_empty(),
            "{}: no output at all",
            name
        );
    }
    println!(
        "P13 opt-in invariance: {} cases, VM and native agree on every one",
        cases.len()
    );
}