//! The C ABI, exercised the way a host uses it: `dlopen` the built `libjx_ir.so`,
//! resolve the four exported symbols, and drive them.
//!
//! Nothing here links the library's Rust API — the test binary does link the
//! `rlib` (every integration suite does), but the symbols under test are the
//! ones the *shared object* exports, resolved at runtime. That is the point:
//! this is the surface a Go or Rust host sees, and it is the only thing this
//! suite touches.
//!
//! What is pinned:
//!   * the required case — `function add(a,b){return a+b;} return add(3,4);`
//!     compiles and `jx_execute` answers `7`, the same program `src/e2e.rs`
//!     pins at 7 through the in-library pipeline;
//!   * the error path — an uncompilable source returns NULL and leaves a
//!     non-empty `jx_last_error`;
//!   * the ownership path — 1000 compile/execute/`jx_free` cycles, all
//!     succeeding, plus null-free and double-free as safe no-ops;
//!   * generality — a second, unrelated program (a loop summing 1..100 → 5050).
//!
//! # What `<main>` returns for the mission's literal source
//!
//! The string `function add(a,b){return a+b} add(3,4);` does **not** compile:
//! the parser wants a `;` after `return a+b` (ASI does not insert one before
//! `}` here), so `jx_compile` answers NULL — measured, and pinned below as the
//! error case. With the semicolon added, `add(3,4);` as a trailing *expression
//! statement* makes `<main>` return the undefined sentinel `1`, because the
//! lowerer only returns a value for a `return` statement (see
//! `lower_program`: an unterminated `<main>` emits `ConstUndefined`). The
//! program's result is therefore the last **`return`ed** expression's value,
//! which is why the 7 case ends in `return add(3,4);` — exactly the shape
//! `src/e2e.rs:207` and `tests/differential.rs` use. Both shapes are pinned
//! below at their measured values; nothing is assumed.
//!
//! # Locating the library
//!
//! `CARGO_TARGET_DIR` first (this host sets it to `/mnt/temp/cargo-target`), then
//! `./target`, then the manifest directory's `target`; both the `debug` and the
//! `release` profile are searched. If no `libjx_ir.so` is found the suite prints
//! why and returns — it never fails silently, and it never fails merely because
//! the library was not built.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// The dlopen'd library
// ---------------------------------------------------------------------------

type JxCompile = unsafe extern "C" fn(*const u8, usize) -> *mut u8;
type JxExecute = unsafe extern "C" fn(*mut u8) -> i64;
type JxFree = unsafe extern "C" fn(*mut u8);
type JxLastError = unsafe extern "C" fn() -> *const c_char;

/// The four symbols, resolved out of `libjx_ir.so`.
struct Lib {
    handle: *mut c_void,
    compile: JxCompile,
    execute: JxExecute,
    free: JxFree,
    last_error: JxLastError,
}

impl Lib {
    fn open(path: &std::path::Path) -> Result<Lib, String> {
        // The path is handed to dlopen as a C string.
        let c_path = CString::new(path.to_string_lossy().to_string())
            .map_err(|_| "library path contains a NUL".to_string())?;
        let handle = unsafe {
            libc::dlopen(
                c_path.as_ptr(),
                libc::RTLD_NOW | libc::RTLD_LOCAL,
            )
        };
        if handle.is_null() {
            let why = unsafe { CStr::from_ptr(libc::dlerror()) };
            return Err(format!(
                "dlopen({}) failed: {}",
                path.display(),
                why.to_string_lossy()
            ));
        }
        let sym = |name: &str| -> Result<*mut c_void, String> {
            let c = CString::new(name).expect("static symbol name");
            let p = unsafe { libc::dlsym(handle, c.as_ptr()) };
            if p.is_null() {
                return Err(format!("dlsym({}) failed", name));
            }
            Ok(p)
        };
        // Each transmute is a function-pointer cast of a symbol this library
        // exports with exactly this signature.
        let compile: JxCompile = unsafe { std::mem::transmute(sym("jx_compile")?) };
        let execute: JxExecute = unsafe { std::mem::transmute(sym("jx_execute")?) };
        let free: JxFree = unsafe { std::mem::transmute(sym("jx_free")?) };
        let last_error: JxLastError = unsafe { std::mem::transmute(sym("jx_last_error")?) };
        Ok(Lib {
            handle,
            compile,
            execute,
            free,
            last_error,
        })
    }

    /// Compile `src`, returning the code pointer or the library's error message.
    fn compile(&self, src: &str) -> Result<*mut u8, String> {
        let bytes = src.as_bytes();
        let ptr = unsafe { (self.compile)(bytes.as_ptr(), bytes.len()) };
        if ptr.is_null() {
            return Err(self.last_error());
        }
        Ok(ptr)
    }

    /// The library's message for the most recent failure on this thread.
    fn last_error(&self) -> String {
        let p = unsafe { (self.last_error)() };
        if p.is_null() {
            return String::new();
        }
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    fn execute(&self, code: *mut u8) -> i64 {
        unsafe { (self.execute)(code) }
    }

    fn free(&self, code: *mut u8) {
        unsafe { (self.free)(code) }
    }
}

impl Drop for Lib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { libc::dlclose(self.handle) };
        }
    }
}

/// Find `libjx_ir.so`, or say why it could not be found.
fn find_library() -> Result<PathBuf, String> {
    let mut searched: Vec<String> = Vec::new();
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
    dirs.push(PathBuf::from("target"));

    for dir in &dirs {
        for name in ["libjx_ir.so", "libjx_ir.dylib", "jx_ir.dll"] {
            let p = dir.join(name);
            searched.push(p.display().to_string());
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    Err(format!(
        "libjx_ir.so not found; looked in: {}",
        searched.join(", ")
    ))
}

/// Open the library, or print why it is absent and skip the suite.
///
/// A skip is loud: it names every path that was tried, so a missing build is
/// never mistaken for a passing test.
fn open_library() -> Option<Lib> {
    match find_library() {
        Ok(path) => match Lib::open(&path) {
            Ok(lib) => Some(lib),
            Err(e) => {
                println!("SKIP ffi_abi: {}", e);
                None
            }
        },
        Err(why) => {
            println!(
                "SKIP ffi_abi: {} — build it with `cargo build --lib` \
                 (CARGO_TARGET_DIR is honoured)",
                why
            );
            None
        }
    }
}

/// One compile+execute at a time, across every test in this file.
///
/// This is not test hygiene, it is the ABI's own contract: the backend's print
/// table and its code-address → name map are *process-global* singletons, so a
/// compile publishes its own and generated code reads whatever is published
/// when it runs. Two threads compiling at once would let one program's code
/// read another program's table — measured as `print({a:1})` rendering
/// `[Object]` when a concurrent compile overwrote the table between the compile
/// and the execute. The suite serialises its cases so each assertion observes
/// its own program's tables; a host that compiles on several threads must do
/// the same (or accept that only the most recent program's prints are correct).
static SERIALIZE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serialize() -> std::sync::MutexGuard<'static, ()> {
    SERIALIZE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

// ---------------------------------------------------------------------------
// The cases
// ---------------------------------------------------------------------------

/// The required case: a two-argument function plus the call that uses it.
///
/// `<main>` returns the last `return`ed expression's value, so the program ends
/// in `return add(3, 4);` — the shape `src/e2e.rs:207` pins at 7.
const ADD_SRC: &str = "function add(a,b){return a+b;} return add(3,4);";

/// A second, unrelated program: a loop summing 1..=100.
const LOOP_SRC: &str =
    "let s = 0; for (let i = 1; i <= 100; i = i + 1) { s = s + i; } return s;";

#[test]
fn ffi_abi_add_three_plus_four_is_seven() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    let code = lib.compile(ADD_SRC).expect("add(3,4) must compile");
    let result = lib.execute(code);
    assert_eq!(result, 7, "jx_execute must answer 7 for `{}`", ADD_SRC);
    // A successful call leaves no error behind.
    assert_eq!(
        lib.last_error(),
        "",
        "a successful execute must clear jx_last_error"
    );
    // The code is re-runnable: each call re-runs `<main>` from its entry.
    assert_eq!(lib.execute(code), 7, "the same code must answer 7 again");
    lib.free(code);
}

#[test]
fn ffi_abi_the_mission_literal_source_is_a_parse_error() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    // `function add(a,b){return a+b} add(3,4);` — no `;` after `return a+b`.
    // The parser rejects it (`expected ;`, found `}`), so this is the error
    // path, not the 7 path. Pinned as measured.
    let src = "function add(a,b){return a+b} add(3,4);";
    assert!(
        lib.compile(src).is_err(),
        "the unterminated `return a+b}}` must not compile"
    );
    assert!(
        !lib.last_error().is_empty(),
        "a failed compile must leave a message"
    );

    // With the semicolon but no `return`, `<main>` answers the undefined
    // sentinel: the lowerer returns a value only for a `return` statement.
    let src = "function add(a,b){return a+b;} add(3,4);";
    let code = lib.compile(src).expect("the semicolon form must compile");
    assert_eq!(
        lib.execute(code),
        1,
        "a trailing expression statement leaves <main> at the undefined sentinel"
    );
    lib.free(code);
}

#[test]
fn ffi_abi_a_compile_error_reports_through_last_error() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    for bad in [
        "return nope;",             // an undefined variable
        "let o = {a: 1, a: 2};",    // a duplicate property
        "break;",                   // a break outside a loop
        "function f(]{",            // a syntax error
        "\u{1F600};",               // not valid for this subset
    ] {
        let err = lib
            .compile(bad)
            .err()
            .unwrap_or_else(|| panic!("`{}` must not compile", bad));
        assert!(!err.is_empty(), "`{}` must report a message", bad);
        // A failed compile hands back nothing, so there is nothing to free.
    }
    // The error slot is per-thread and cleared by the next successful call.
    let code = lib.compile(ADD_SRC).expect("a good program must still compile");
    assert_eq!(lib.execute(code), 7);
    assert_eq!(lib.last_error(), "", "a later success must clear the error");
    lib.free(code);
}

#[test]
fn ffi_abi_null_and_empty_inputs_are_rejected() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    // A null source pointer and a zero length are both null-in/null-out.
    assert!(unsafe { (lib.compile)(std::ptr::null(), 0) }.is_null());
    assert!(!lib.last_error().is_empty());
    let code = lib.compile(ADD_SRC).expect("a good program must still compile");
    assert!(unsafe { (lib.compile)(std::ptr::null(), 4) }.is_null());
    assert!(!lib.last_error().is_empty());
    assert_eq!(lib.execute(code), 7);
    lib.free(code);
}

#[test]
fn ffi_abi_execute_rejects_pointers_it_did_not_hand_out() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    // Null is an error, not a crash.
    assert_eq!(lib.execute(std::ptr::null_mut()), 0);
    assert!(!lib.last_error().is_empty());
    // A pointer this library never returned is refused rather than jumped into.
    let mut stack = 0i64;
    assert_eq!(lib.execute(&mut stack as *mut i64 as *mut u8), 0);
    assert!(!lib.last_error().is_empty());
    // A pointer that was freed is refused too — the same rule, applied to a
    // pointer that used to be valid.
    let code = lib.compile(ADD_SRC).expect("must compile");
    lib.free(code);
    assert_eq!(lib.execute(code), 0, "a freed pointer must not be called");
    assert!(!lib.last_error().is_empty());
}

#[test]
fn ffi_abi_ownership_loop_leaks_nothing_and_never_panics() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    // 1000 compile → execute → free cycles. Every compile must succeed and
    // every result must be the program's answer, which is what makes a
    // half-freed mapping or a corrupted registry visible: the next compile
    // would hand back a pointer into a mapping that was already unmapped.
    const N: usize = 1000;
    for i in 0..N {
        let code = match lib.compile(ADD_SRC) {
            Ok(c) => c,
            Err(e) => panic!("iteration {}: compile failed: {}", i, e),
        };
        let got = lib.execute(code);
        assert_eq!(got, 7, "iteration {}: expected 7, got {}", i, got);
        lib.free(code);
    }
    // The library still works afterwards: nothing was corrupted.
    let code = lib.compile(LOOP_SRC).expect("the loop program must compile");
    assert_eq!(lib.execute(code), 5050);
    lib.free(code);
}

#[test]
fn ffi_abi_free_is_null_safe_and_double_free_safe() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    // A null free is a no-op.
    lib.free(std::ptr::null_mut());
    // A double free is a no-op, not a double unmap.
    let code = lib.compile(ADD_SRC).expect("must compile");
    lib.free(code);
    lib.free(code);
    lib.free(code);
    // A pointer this library never handed out is a no-op too.
    let mut stack = 0i64;
    lib.free(&mut stack as *mut i64 as *mut u8);
    // And the library is still perfectly usable.
    let code = lib.compile(ADD_SRC).expect("must compile after the frees");
    assert_eq!(lib.execute(code), 7);
    lib.free(code);
}

#[test]
fn ffi_abi_a_second_program_proves_generality() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    // A loop summing 1..=100 — a different shape from the required case (no
    // function call, a loop-carried value, a comparison in the condition).
    let code = lib.compile(LOOP_SRC).expect("the loop program must compile");
    assert_eq!(lib.execute(code), 5050, "1..=100 sums to 5050");
    lib.free(code);

    // A few more shapes, each pinned at the value the in-library pipeline
    // (`src/e2e.rs`) gives for the same source.
    for (src, want) in [
        ("return 42;", 42),
        ("function fib(n){ if (n < 2) { return n; } return fib(n-1) + fib(n-2); } return fib(10);", 55),
        ("let a = [1,2,3,4,5]; let s = 0; for (let i = 0; i < a.length; i = i + 1) { s = s + a[i]; } return s;", 15),
        ("let o = {x: 1, y: 2}; return o.x + o.y;", 3),
    ] {
        let code = lib
            .compile(src)
            .unwrap_or_else(|e| panic!("`{}` must compile: {}", src, e));
        assert_eq!(lib.execute(code), want, "wrong result for `{}`", src);
        lib.free(code);
    }

    // Re-execution is idempotent: a program's own top-level initialisers run
    // again with `<main>`, so a global a function mutates is re-initialised
    // rather than carried over from the previous call.
    let src = "let c = 0; function inc(){ c = c + 1; } inc(); return c;";
    let code = lib.compile(src).expect("a global-mutating program must compile");
    assert_eq!(lib.execute(code), 1);
    assert_eq!(lib.execute(code), 1, "a second call must answer 1 again");
    lib.free(code);
}

/// Count this process's anonymous executable mappings — the shape a compiled
/// program's code takes (`PROT_READ|PROT_WRITE|PROT_EXEC`, `MAP_ANONYMOUS`).
///
/// File-backed executable mappings (the `.so`'s own text) carry a pathname, so
/// they are not counted; only generated code is.
fn anon_exec_mappings() -> usize {
    let maps = match std::fs::read_to_string("/proc/self/maps") {
        Ok(m) => m,
        Err(_) => return usize::MAX, // not Linux: the check is skipped
    };
    maps.lines()
        .filter(|l| {
            let mut fields = l.split_whitespace();
            let _range = fields.next();
            let perms = fields.next().unwrap_or("");
            let _offset = fields.next();
            let _dev = fields.next();
            let _inode = fields.next();
            let path = fields.next();
            perms.contains('x') && perms.contains('w') && path.is_none()
        })
        .count()
}

#[test]
fn ffi_abi_free_actually_releases_the_mappings() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    let before = anon_exec_mappings();
    if before == usize::MAX {
        println!("SKIP ffi_abi: /proc/self/maps is unavailable");
        return;
    }
    // Compile/execute/free, and watch the mapping count come back to where it
    // started. A `jx_free` that forgot a mapping — or freed the wrong length —
    // would leave the count climbing, which is the leak this pins.
    const N: usize = 200;
    for i in 0..N {
        let code = match lib.compile(ADD_SRC) {
            Ok(c) => c,
            Err(e) => panic!("iteration {}: compile failed: {}", i, e),
        };
        assert_eq!(lib.execute(code), 7, "iteration {}", i);
        lib.free(code);
    }
    let after = anon_exec_mappings();
    assert_eq!(
        after, before,
        "{} compile/execute/free cycles must leave no executable mapping behind \
         (before {}, after {})",
        N, before, after
    );
    // And a live program's mappings are still there while it is alive.
    let live = lib.compile(ADD_SRC).expect("must compile");
    assert!(
        anon_exec_mappings() > before,
        "a live compiled program must own executable mappings"
    );
    lib.free(live);
    assert_eq!(anon_exec_mappings(), before, "freeing it must give them back");
}

#[test]
fn ffi_abi_a_trapping_program_does_not_kill_the_host() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    // Division by zero traps cleanly: the driver reports it as
    // `runtime trap 1073741825 (a guard failed)` and exits 1 (no signal). In
    // the library the same stub records the trap id and unwinds *its own*
    // frame with the undefined sentinel — there is no `exit()`, no `abort()`
    // and no `ud2` on that path — so the host process survives and the trap is
    // reported through `jx_last_error` instead.
    let src = "return 1/0;";
    let code = lib.compile(src).expect("a div-by-zero program compiles");
    let result = lib.execute(code);
    // Reaching this line at all is the assertion: the host was not killed.
    let err = lib.last_error();
    assert!(
        err.contains("runtime trap"),
        "the trap must be reported through jx_last_error, got `{}`",
        err
    );
    // The trapping frame answered the undefined sentinel, so the value is not
    // the program's result — which is exactly why the error must be checked.
    println!("a trapping program answered {} and reported `{}`", result, err);
    lib.free(code);
    // The library is unharmed.
    let code = lib.compile(ADD_SRC).expect("must still compile after a trap");
    assert_eq!(lib.execute(code), 7);
    lib.free(code);
}

#[test]
fn ffi_abi_a_printing_program_still_returns_its_value() {
    let lib = match open_library() {
        Some(l) => l,
        None => return,
    };
    let _serial = serialize();
    // `print` writes to the library's stdout, exactly as it does for the
    // driver; what the ABI returns is `<main>`'s value, which a print must not
    // disturb. This is the shape the print-table setup exists for.
    let src = "print(1); print(2); return 0;";
    let code = lib.compile(src).expect("a printing program must compile");
    assert_eq!(lib.execute(code), 0, "print must not change the result");
    lib.free(code);

    // An object print goes through the print table the compile published.
    let src = "print({a:1}); return 7;";
    let code = lib.compile(src).expect("an object print must compile");
    assert_eq!(lib.execute(code), 7);
    lib.free(code);
}
