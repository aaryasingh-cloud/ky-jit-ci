//! Adversarial regression suite for the shared property-guard vocabulary
//! (BASELINE C2, finding F3) — `src/ic/guard_recipes.rs`.
//!
//! The unit tests in `ic::guard_recipes` and `verify::property_guards` check
//! the vocabulary in isolation. This suite checks the thing the vocabulary
//! exists to guarantee: a specialized property access that was correct when
//! it was learned stays correct after the world moves underneath it.
//!
//! Every case is a program the `jx` binary runs end to end. Each one warms a
//! property site with one shape, then mutates the world in a way that must
//! retract the specialization, then reads the same site again. A stale
//! specialization returns the old answer — which is a wrong answer, not a
//! slow path — so these are correctness tests, not performance tests.
//!
//! Covered invalidations:
//!   * prototype mutation (`Object.setPrototypeOf`, a prototype field write)
//!   * shape transition (adding a field to one instance of a warmed shape)
//!   * property deletion (`delete o.k`)
//!   * descriptor reconfiguration (`Object.defineProperty` data → accessor)
//!   * prototype-chain reordering (two objects, one site, swapped chains)
//!   * megamorphic fallback (more shapes at one site than the bound)
//!
//! The real `jx` binary is driven through `std::process::Command` with a hard
//! wall-clock budget; a program killed by a signal (SIGILL from a failed
//! `GuardShape`, SIGSEGV from dereferencing a mis-loaded field) always fails.
//! A missing binary skips.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, Debug)]
enum Expect {
    /// `print(...)` output, lines joined by one space.
    Out(&'static str),
}

impl Expect {
    fn describe(&self) -> String {
        match self {
            Expect::Out(s) => format!("output {:?}", s),
        }
    }
}

struct Case {
    name: &'static str,
    src: &'static str,
    expect: Expect,
}

fn find_binary() -> Option<PathBuf> {
    let names = ["jx", "jx.exe"];
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            dirs.push(PathBuf::from(&dir).join("debug"));
            dirs.push(PathBuf::from(dir));
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
    for dir in &dirs {
        for name in &names {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

struct Run {
    signal: Option<i32>,
    panicked: bool,
    stdout: String,
}

fn run_jx(bin: &Path, src: &str, name: &str) -> Run {
    let dir = std::env::temp_dir();
    let js = dir.join(format!("jx_icguard_{}.js", sanitize(name)));
    let outp = dir.join(format!("jx_icguard_{}.out", sanitize(name)));
    let errp = dir.join(format!("jx_icguard_{}.err", sanitize(name)));
    let _ = fs::write(&js, src);

    let child = Command::new(bin)
        .arg(&js)
        .stdout(Stdio::from(fs::File::create(&outp).unwrap()))
        .stderr(Stdio::from(fs::File::create(&errp).unwrap()))
        .spawn();

    let mut child = match child {
        Ok(c) => c,
        Err(_) => {
            let _ = fs::remove_file(&js);
            let _ = fs::remove_file(&outp);
            let _ = fs::remove_file(&errp);
            return Run {
                signal: None,
                panicked: true,
                stdout: String::new(),
            };
        }
    };

    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {
                if start.elapsed() >= TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(POLL);
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let stdout = fs::read_to_string(&outp).unwrap_or_default();
    let stderr = fs::read_to_string(&errp).unwrap_or_default();
    let _ = fs::remove_file(&js);
    let _ = fs::remove_file(&outp);
    let _ = fs::remove_file(&errp);

    let panicked = stderr.lines().any(|l| {
        let l = l.trim();
        l.contains("panicked") || l.contains("fatal runtime error")
    });
    let signal = {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            status.and_then(|s| s.signal())
        }
        #[cfg(not(unix))]
        {
            let _ = status;
            None::<i32>
        }
    };
    Run {
        signal,
        panicked,
        stdout,
    }
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn normalize(s: &str) -> String {
    s.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn run_group(group: &str, bin: &Path, cases: &[Case]) {
    let mut failures: Vec<String> = Vec::new();
    for c in cases {
        let run = run_jx(bin, c.src, c.name);
        let got = normalize(&run.stdout);
        let ok = if run.panicked {
            false
        } else if run.signal.is_some() {
            false
        } else {
            match c.expect {
                Expect::Out(s) => got == s,
            }
        };
        if !ok {
            let why = if run.panicked {
                "compiler panicked".to_string()
            } else if let Some(sig) = run.signal {
                format!("killed by signal {}", sig)
            } else {
                format!("stdout {:?}", got)
            };
            failures.push(format!(
                "[{}] {} — expected {}, {}",
                group,
                c.name,
                c.expect.describe(),
                why
            ));
        }
    }
    if !failures.is_empty() {
        panic!(
            "group `{}`: {}/{} FAILED\n{}",
            group,
            failures.len(),
            cases.len(),
            failures.join("\n")
        );
    }
}

fn with_binary<F: FnOnce(&Path)>(group: &str, f: F) {
    match find_binary() {
        Some(bin) => f(&bin),
        None => eprintln!("SKIP: jx binary not found (group `{}`)", group),
    }
}

// ---------------------------------------------------------------------------
// Prototype mutation
// ---------------------------------------------------------------------------

#[test]
fn ic_guard_proto_field_write_invalidates() {
    with_binary("ic_guard_proto_field_write_invalidates", |bin| {
        run_group(
            "ic_guard_proto_field_write_invalidates",
            bin,
            &[Case {
                name: "proto_field_write",
                // The site is warmed on a prototype-chain load; writing the
                // prototype's own field must retract it.
                src: "let proto={b:1};\n\
                      function O(){this.a=1;}\n\
                      let o1=new O(); Object.setPrototypeOf(o1,proto);\n\
                      let o2=new O(); Object.setPrototypeOf(o2,proto);\n\
                      function load(x){return x.b;}\n\
                      print(load(o1)); print(load(o2));\n\
                      proto.b=7;\n\
                      print(load(o1)); print(load(o2));",
                expect: Expect::Out("1 1 7 7"),
            }],
        );
    });
}

#[test]
fn ic_guard_set_prototype_of_invalidates() {
    with_binary("ic_guard_set_prototype_of_invalidates", |bin| {
        run_group(
            "ic_guard_set_prototype_of_invalidates",
            bin,
            &[
                Case {
                    name: "set_proto_after_warm",
                    src: "function O(){this.a=1;}\n\
                          let o1=new O();\n\
                          let o2=new O();\n\
                          function load(x){return x.a;}\n\
                          print(load(o1)); print(load(o2));\n\
                          let proto={a:99};\n\
                          Object.setPrototypeOf(o2,proto);\n\
                          print(load(o2));",
                    // `a` is an own data property on o2, so it still shadows
                    // the prototype — the point is that the chain dependency
                    // moved without corrupting the own-property load.
                    expect: Expect::Out("1 1 1"),
                },
                Case {
                    name: "set_proto_replaces_the_lookup",
                    src: "function O(){}\n\
                          let o1=new O();\n\
                          let o2=new O();\n\
                          function load(x){return x.a;}\n\
                          print(load(o1)); print(load(o2));\n\
                          Object.setPrototypeOf(o1,{a:5});\n\
                          Object.setPrototypeOf(o2,{a:6});\n\
                          print(load(o1)); print(load(o2));",
                    expect: Expect::Out("undefined undefined 5 6"),
                },
            ],
        );
    });
}

#[test]
fn ic_guard_proto_chain_swap_invalidates() {
    with_binary("ic_guard_proto_chain_swap_invalidates", |bin| {
        run_group(
            "ic_guard_proto_chain_swap_invalidates",
            bin,
            &[Case {
                name: "two_objects_one_site_swapped_chains",
                // One site, two receivers, two different chains. Swapping
                // them must not leave the site answering for the old chain.
                src: "let a={x:1};\n\
                      let b={x:2};\n\
                      function O(){}\n\
                      let o1=new O(); Object.setPrototypeOf(o1,a);\n\
                      let o2=new O(); Object.setPrototypeOf(o2,b);\n\
                      function load(x){return x.x;}\n\
                      print(load(o1)); print(load(o2));\n\
                      Object.setPrototypeOf(o2,a);\n\
                      print(load(o2));\n\
                      Object.setPrototypeOf(o1,b);\n\
                      print(load(o1));",
                expect: Expect::Out("1 2 1 2"),
            }],
        );
    });
}

// ---------------------------------------------------------------------------
// Shape transition
// ---------------------------------------------------------------------------

#[test]
fn ic_guard_shape_transition_invalidates() {
    with_binary("ic_guard_shape_transition_invalidates", |bin| {
        run_group(
            "ic_guard_shape_transition_invalidates",
            bin,
            &[
                Case {
                    name: "add_field_to_one_instance",
                    src: "function P(){this.a=1;}\n\
                          let o1=new P();\n\
                          let o2=new P();\n\
                          function load(x){return x.a;}\n\
                          print(load(o1)); print(load(o2));\n\
                          o2.b=2;\n\
                          print(load(o2)); print(o2.b);",
                    expect: Expect::Out("1 1 1 2"),
                },
                Case {
                    name: "add_field_then_read_the_new_one",
                    src: "function P(){this.a=1;}\n\
                          let o1=new P();\n\
                          let o2=new P();\n\
                          function load(x){return x.a;}\n\
                          print(load(o1)); print(load(o2));\n\
                          o2.a=10; o2.b=20;\n\
                          print(load(o2)); print(o2.a); print(o2.b);",
                    expect: Expect::Out("1 1 10 10 20"),
                },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Property deletion
// ---------------------------------------------------------------------------

#[test]
fn ic_guard_delete_invalidates() {
    with_binary("ic_guard_delete_invalidates", |bin| {
        run_group(
            "ic_guard_delete_invalidates",
            bin,
            &[
                Case {
                    name: "delete_own_property",
                    src: "function P(){this.a=1; this.b=2;}\n\
                          let o1=new P();\n\
                          let o2=new P();\n\
                          function load(x){return x.b;}\n\
                          print(load(o1)); print(load(o2));\n\
                          delete o2.b;\n\
                          print(load(o2)); print(load(o1));",
                    expect: Expect::Out("2 2 undefined 2"),
                },
                Case {
                    name: "delete_then_readd",
                    src: "function P(){this.a=1;}\n\
                          let o1=new P();\n\
                          let o2=new P();\n\
                          function load(x){return x.a;}\n\
                          print(load(o1)); print(load(o2));\n\
                          delete o2.a;\n\
                          print(load(o2));\n\
                          o2.a=42;\n\
                          print(load(o2));",
                    expect: Expect::Out("1 1 undefined 42"),
                },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Descriptor reconfiguration (F3: an observable getter must not be skipped)
// ---------------------------------------------------------------------------

#[test]
fn ic_guard_descriptor_change_invalidates() {
    with_binary("ic_guard_descriptor_change_invalidates", |bin| {
        run_group(
            "ic_guard_descriptor_change_invalidates",
            bin,
            &[
                Case {
                    name: "data_property_becomes_a_getter",
                    // The F3 case in one program: the site is warmed on an
                    // own *data* property, the descriptor is reconfigured to
                    // an accessor, and the load must call the getter. A stale
                    // direct-offset fast path would return the old slot.
                    src: "function P(){this.a=1;}\n\
                          let o1=new P();\n\
                          let o2=new P();\n\
                          function load(x){return x.a;}\n\
                          print(load(o1)); print(load(o2));\n\
                          Object.defineProperty(o2,\"a\",{get:function(){return 55;},configurable:true});\n\
                          print(load(o1)); print(load(o2));",
                    expect: Expect::Out("1 1 1 55"),
                },
                Case {
                    name: "deleted_own_property_falls_through_to_a_proto_getter",
                    // The own data property is deleted, so the lookup must
                    // fall through the prototype chain to the getter that
                    // was installed afterwards. `proto` has to actually be
                    // on the chain — without `setPrototypeOf` the answer is
                    // `undefined`, which is correct but tests nothing.
                    src: "let proto={};\n\
                          function O(v){this.a=v;}\n\
                          let o1=new O(1);\n\
                          let o2=new O(2);\n\
                          Object.setPrototypeOf(o1,proto);\n\
                          Object.setPrototypeOf(o2,proto);\n\
                          function load(x){return x.a;}\n\
                          print(load(o1)); print(load(o2));\n\
                          delete o1.a; delete o2.a;\n\
                          Object.defineProperty(proto,\"a\",{get:function(){return 77;},configurable:true});\n\
                          print(load(o1)); print(load(o2));",
                    // node v22.23.3 oracle: "1 2 77 77".
                    expect: Expect::Out("1 2 77 77"),
                },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Megamorphic fallback
// ---------------------------------------------------------------------------

#[test]
fn ic_guard_megamorphic_fallback_is_correct() {
    with_binary("ic_guard_megamorphic_fallback_is_correct", |bin| {
        run_group(
            "ic_guard_megamorphic_fallback_is_correct",
            bin,
            &[
                Case {
                    name: "more_shapes_than_the_poly_bound",
                    // Eight distinct shapes at one site: past the bounded
                    // polymorphic ladder (`ic::vm_ic::POLY_MAX_ENTRIES` is
                    // 4), so the site must run the generic helper. The
                    // shapes are built from object literals with distinct
                    // literal keys, which keeps the case about the IC
                    // ladder rather than about member-store lowering.
                    src: "function load(x){return x.tag;}\n\
                          let a={tag:1},b={tag:2,p:1},c={tag:3,q:1},d={tag:4,r:1};\n\
                          let e={tag:5,s:1},f={tag:6,t:1},g={tag:7,u:1},h={tag:8,v:1};\n\
                          print(load(a)); print(load(b)); print(load(c)); print(load(d));\n\
                          print(load(e)); print(load(f)); print(load(g)); print(load(h));",
                    // node v22.23.3 oracle: "1 2 3 4 5 6 7 8".
                    expect: Expect::Out("1 2 3 4 5 6 7 8"),
                },
                Case {
                    name: "megamorphic_then_a_new_shape_still_works",
                    // The same site, one more shape after it has already gone
                    // megamorphic: the generic helper must answer for it.
                    src: "function load(x){return x.tag;}\n\
                          let a={tag:1},b={tag:2,p:1},c={tag:3,q:1},d={tag:4,r:1};\n\
                          let e={tag:5,s:1},f={tag:6,t:1},g={tag:7,u:1},h={tag:8,v:1};\n\
                          print(load(a)); print(load(b)); print(load(c)); print(load(d));\n\
                          print(load(e)); print(load(f)); print(load(g)); print(load(h));\n\
                          let late={tag:100, extra:1};\n\
                          print(load(late));",
                    // node v22.23.3 oracle: "1 2 3 4 5 6 7 8 100".
                    expect: Expect::Out("1 2 3 4 5 6 7 8 100"),
                },
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Cross-feature: the same site sees every invalidation in sequence
// ---------------------------------------------------------------------------

#[test]
fn ic_guard_sequential_invalidations_stay_correct() {
    with_binary("ic_guard_sequential_invalidations_stay_correct", |bin| {
        run_group(
            "ic_guard_sequential_invalidations_stay_correct",
            bin,
            &[Case {
                name: "proto_then_delete_then_transition_then_getter",
                src: "function P(){this.a=1; this.b=2;}\n\
                      let proto={c:3};\n\
                      let o1=new P(); Object.setPrototypeOf(o1,proto);\n\
                      let o2=new P(); Object.setPrototypeOf(o2,proto);\n\
                      function load(x){return x.a;}\n\
                      print(load(o1)); print(load(o2));\n\
                      proto.c=30;\n\
                      print(o1.c); print(o2.c);\n\
                      delete o2.b;\n\
                      print(o2.b);\n\
                      o2.d=4;\n\
                      print(load(o2)); print(o2.d);\n\
                      Object.defineProperty(o1,\"a\",{get:function(){return 9;},configurable:true});\n\
                      print(load(o1)); print(load(o2));",
                expect: Expect::Out("1 1 30 30 undefined 1 4 9 1"),
            }],
        );
    });
}

// ---------------------------------------------------------------------------
// Pre-existing engine defects found while building this suite
// ---------------------------------------------------------------------------
//
// Both repros below are minimal, both were found on 2026-11-29 while writing
// the cases above, and neither is caused by this work: `src/ic/guard_recipes.rs`
// is a standalone vocabulary that nothing in the compile pipeline references
// (the only reference outside the module itself is the `pub mod` line in
// `src/lib.rs`), so it cannot change the codegen of the paths that crash.
//
// Both were fixed on 2026-11-29 by the owning agents (`src/lower/**` and
// `src/tiers/**` / `src/backend/x86_64.rs`) and are now live regression tests.
// Neither is a guard-recipe defect: the guard vocabulary in
// `src/ic/guard_recipes.rs` and the checks in `src/verify/property_guards.rs`
// are unit-tested and green.

/// A computed member **store** whose key is a concatenation expression
/// (`o["f"+n]=n`) used to trap. A literal computed key (`o["f0"]=0`) and a plain
/// variable key (`o[k]=0`) both work, so the defect was in lowering a
/// non-literal, non-simple computed store key.
///
/// Owner: `src/lower/**` (member-store lowering).
#[test]
fn computed_store_with_concatenated_key_falls_back_cleanly() {
    with_binary("computed_store_concatenated_key", |bin| {
        run_group(
            "computed_store_concatenated_key",
            bin,
            &[Case {
                name: "concatenated_key_store",
                src: "let n=1; let o={tag:n}; o[\"f\"+n]=n; print(o.tag); print(o.f1);",
                expect: Expect::Out("1 1"),
            }],
        );
    });
}

/// A property-load site warmed with **two shapes inside a loop** and then
/// given a **third shape after the loop** used to segfault. One shape in the
/// loop plus a late shape is fine, and two shapes plus a third with no loop is
/// fine — so the defect was the loop-warmed polymorphic site taking an IC
/// miss after the loop.
///
/// Owner: `src/tiers/**` / `src/backend/x86_64.rs` (loop OSR + IC miss path).
#[test]
fn loop_warmed_poly_site_miss_does_not_segfault() {
    with_binary("loop_warmed_poly_site_miss", |bin| {
        run_group(
            "loop_warmed_poly_site_miss",
            bin,
            &[Case {
                name: "two_shapes_in_a_loop_then_a_third",
                src: "function mk(n){ let o={tag:n}; if(n>=1) o.p1=1; return o; }\n\
                      function load(x){return x.tag;}\n\
                      let acc=0;\n\
                      for (let i=0;i<2;i++){ acc+=load(mk(i)); }\n\
                      print(acc);\n\
                      let late={tag:100, extra:1};\n\
                      print(load(late));",
                expect: Expect::Out("1 100"),
            }],
        );
    });
}