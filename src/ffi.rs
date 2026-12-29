// JX-IR C ABI — compile and run JavaScript inside the host's process.
//
// This module is the whole of the `cdylib` surface (`Cargo.toml`'s `[lib]
// crate-type`). It exports exactly four `#[no_mangle] pub extern "C"`
// functions, and everything else in it is private:
//
// ```c
// void        *jx_compile(const uint8_t *src, size_t len); // NULL on error
// int64_t      jx_execute(void *code);                     // the program's result
// void         jx_free(void *code);                        // releases `code`
// const char  *jx_last_error(void);                        // this thread's error
// ```
//
// The pipeline mirrors `src/bin/jx.rs`'s `run()` step for step — parse, lower,
// the Bool/Null print rewriting, the print-table build plus object-print
// retyping, the three-tier compile, the cross-function and globals fixups —
// with two deliberate differences, both documented at their site: the
// pinned-set report is off unless `JX_FFI_PINS` is set (a library never writes
// to stderr uninvited), and the compiled code is handed to the caller instead
// of being executed here.
//
// ---------------------------------------------------------------------------
// OWNERSHIP CONTRACT
// ---------------------------------------------------------------------------
//
// **What `jx_compile` returns.** An opaque pointer to the compiled program's
// entry point — `<main>`'s machine code, at its entry, inside an anonymous
// `PROT_READ|PROT_WRITE|PROT_EXEC` mapping. It is *not* a Rust allocation, not
// a `Box`, and not a pointer into any structure the library keeps alive: it is
// the base of a page-aligned mapping plus an offset.
//
// **Who owns it.** The CALLER owns the pointer from the moment `jx_compile`
// returns it. The library keeps a private registry entry (mapping base, mapped
// length, byte length, and the program's globals area) keyed by that pointer,
// and that is the *only* thing it keeps: nothing in the library dereferences
// the pointer after handing it over except `jx_execute`.
//
// **What the host may do with it.**
//   * pass it to `jx_execute`, any number of times — each call re-runs
//     `<main>` from its entry, and a program's own top-level initialisers run
//     again with it. The shared globals area is *not* cleared between calls, so
//     a global a program leaves mutated and never re-initialises would carry
//     its value into the next call; in practice every top-level `let`
//     re-initialises its slot, so re-execution is idempotent for well-formed
//     programs (measured: `let c = 0; function inc(){ c = c + 1; } inc();
//     return c;` answers `1` on every call);
//   * pass it to `jx_free`, exactly once;
//   * read it as an opaque handle (compare it, store it, move it).
//
// **What the host may NOT do with it.**
//   * free it with `free()`, `delete`, `munmap`, or any allocator of its own —
//     no allocator handed the pointer out, and the mapping's length is
//     page-rounded and tracked privately, so a host-side release is undefined
//     behaviour (and a host-side `munmap` would in any case use the wrong
//     length);
//   * write to it, or copy bytes out of it and call them from somewhere else
//     (the code is position-dependent: it holds absolute addresses of its
//     sibling functions, of the globals area, and of this library's runtime
//     helpers);
//   * free it while another thread may still be executing it — the same rule
//     every C ABI has;
//   * call `jx_execute` with a pointer that `jx_compile` did not return, or
//     with one it already freed (`jx_execute` rejects both with an error
//     rather than jumping into unmapped memory).
//
// **What crosses the boundary.** Only the executable mapping. Every
// intermediate allocation the pipeline makes — the AST, the SSA, the region
// arena, the `CompiledCode` byte copies, the patch vectors — is released
// inside `jx_compile` before it returns. `jx_free` releases the executable
// mappings of *every* function of the program (not just `<main>`'s, which the
// host never sees) and the program's globals area. So a compile/execute/free
// cycle leaves nothing behind.
//
// **What is retained, and why.** Two process-global singletons the *backend*
// owns — the print table (`set_print_table`) and the code-address → name map
// (`set_print_func_names`) — are `&'static` by their API and have no release
// entry point, so one small allocation per compile stays reachable from the
// backend's atomics for the life of the process. Only the most recent compile's
// tables are reachable; the rest are unreachable but not reclaimable without
// editing the backend. This is the one thing `jx_free` cannot give back, and
// it is bounded by the number of compiles, not by the number of executions.
//
// **Errors.** `jx_compile` returns NULL and records a message; `jx_last_error`
// returns it. The message is per-thread (thread-local storage), NUL-terminated,
// and valid until the next `jx_*` call on that same thread — copy it if you
// need it longer. It is NULL when the last `jx_*` call on this thread
// succeeded.
//
// ---------------------------------------------------------------------------
// TRAPS
// ---------------------------------------------------------------------------
//
// A failed guard in compiled code does **not** kill the host. The backend's
// trap stub (`emit_trap_stubs`) calls `jx_trap_report`, which records the trap
// id in a process-global atomic, and then unwinds *its own* frame by returning
// the undefined sentinel — there is no `exit()`, no `abort()`, no `ud2`, and no
// signal anywhere on that path. So a trapping program leaves the host process
// alive and `jx_execute` returns; the trap is reported through
// `jx_last_error()` exactly as the driver reports it as a clean `Err`.
//
// Two consequences the host must know:
//   * the value `jx_execute` returns after a trap is **not** the program's
//     result — the trapping frame answered `1` (the undefined sentinel) and
//     the frames above it kept running. Check `jx_last_error()`; a non-NULL
//     answer means the result is meaningless.
//   * `JX_TRAP` and `JX_STACK_LIMIT` (which `reset_trap` re-derives for the
//     calling thread) are process-globals, so two threads executing compiled
//     code at the same time would overwrite each other's trap id and stack
//     bound. `jx_execute` therefore serialises execution behind a lock. That
//     costs nothing for a single-threaded host and keeps a multi-threaded one
//     correct; it does mean two `jx_execute` calls never overlap.
// ---------------------------------------------------------------------------

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;
use std::os::raw::c_char;

use crate::backend::x86_64;
use crate::frontend;
use crate::lower::AstLowerer;
use crate::region::Region;
use crate::ssa::braun::{Module, Op};

// ===========================================================================
// 1. The thread-local error slot
// ===========================================================================

thread_local! {
    /// The most recent failure on this thread, NUL-terminated for the host.
    /// `None` means the last `jx_*` call on this thread succeeded.
    static LAST_ERROR: RefCell<Option<CString>> = RefCell::new(None);
}

/// Record `msg` as this thread's error. A message carrying an interior NUL
/// cannot be handed to C, so it is replaced rather than truncated — the host
/// must never read a string that ends early.
fn set_error(msg: String) {
    let c = CString::new(msg).unwrap_or_else(|_| {
        CString::new("jx: (error message contained a NUL byte)").expect("static message is valid")
    });
    LAST_ERROR.with(|e| *e.borrow_mut() = Some(c));
}

/// Clear this thread's error: the call it belongs to succeeded.
fn clear_error() {
    LAST_ERROR.with(|e| *e.borrow_mut() = None);
}

// ===========================================================================
// 2. The ownership registry
// ===========================================================================

/// One executable mapping the library handed out as part of a compiled program.
struct Mapping {
    /// Base of the mapping: what `x86_64::make_executable` returned.
    base: *mut u8,
    /// Length that was mapped (page-rounded, at least one page).
    map_len: usize,
    /// Length of the code inside it. Equal to `map_len` only by coincidence;
    /// it is what distinguishes the mmap path from `make_executable`'s
    /// mmap-failed fallback, which leaks a `Box<[u8]>` instead.
    code_len: usize,
}

/// Everything one `jx_compile` call owns on the program's behalf.
///
/// The registry key is the pointer handed to the host — `<main>`'s entry, which
/// points into `mappings[0]`.
struct ProgramCode {
    /// One mapping per compiled function.
    mappings: Vec<Mapping>,
    /// The shared globals area: `(base, slot count)`. Leaked by the pipeline
    /// because generated code holds its address; reclaimed here.
    globals: Option<(*mut u8, usize)>,
    #[cfg(feature = "test262-audit")]
    completion_type: Option<crate::Type>,
}

// The registry holds raw pointers, which are `Send` but not `Sync` by type.
// Every access is under the mutex below and no pointer is ever dereferenced
// here, so sharing the map across threads is sound.
unsafe impl Send for ProgramCode {}

/// `(entry pointer, program)`, in insertion order. A `Vec` rather than a map
/// because `Vec::new` is a `const fn` and a `static` initialiser may only call
/// const functions; the list holds one entry per live compiled program, so a
/// linear scan is the right trade.
static REGISTRY: std::sync::Mutex<Vec<(usize, ProgramCode)>> = std::sync::Mutex::new(Vec::new());

/// Serialises execution of compiled code. See the TRAPS section: the trap id
/// and the per-thread stack limit are process-globals, so overlapping
/// executions would corrupt each other's bookkeeping.
static EXECUTE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Lock a mutex, taking the guard even if a previous holder panicked. A
/// library must not become permanently unusable because one compile panicked.
fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The mapped length `x86_64::make_executable` chose for `code_len` bytes.
///
/// A verbatim copy of that function's arithmetic, which is the only seam
/// available: the mapping's length is not recorded anywhere the caller can
/// read, and `munmap` needs it. If the backend's rounding ever changes, this
/// must change with it.
fn map_len_for(code_len: usize) -> usize {
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page = if page > 0 { page as usize } else { 4096 };
    let map_len = (code_len + page - 1) / page * page;
    map_len.max(page)
}

/// Is `ptr` a pointer this library handed out and that has not been freed?
fn is_known(ptr: *mut u8) -> bool {
    if ptr.is_null() {
        return false;
    }
    let key = ptr as usize;
    lock(&REGISTRY).iter().any(|(k, _)| *k == key)
}

/// Take `ptr`'s program out of the registry, if it is still there.
fn take_program(ptr: *mut u8) -> Option<ProgramCode> {
    if ptr.is_null() {
        return None;
    }
    let key = ptr as usize;
    let mut reg = lock(&REGISTRY);
    let at = reg.iter().position(|(k, _)| *k == key)?;
    Some(reg.swap_remove(at).1)
}

// ===========================================================================
// 3. The pipeline (a mirror of `src/bin/jx.rs`'s `run`)
// ===========================================================================

/// Environment variable that turns the pinned-set report back on. A library
/// does not write to stderr uninvited, so the report the driver prints after
/// every compile is opt-in here.
const PINS_ENV: &str = "JX_FFI_PINS";

/// Compile `source` and return `<main>`'s entry pointer, registering the
/// program's mappings for `jx_free`.
///
/// Every step is `run()`'s, in `run()`'s order. The two differences are the
/// gated pinned-set report and the fact that the code is returned rather than
/// called.
fn compile_program(source: &str) -> Result<*mut u8, String> {
    // 1. Parse.
    let program = frontend::parse(source)?;

    // 2. Lower to SSA. The region must outlive the generated code, so it lives
    //    for the whole of this call — exactly as in `run`.
    let mut region = Region::new();
    let mut lowered = AstLowerer::new(&mut region).lower_program(&program)?;

    // 2b. Rewrite Bool/Null/Undefined-typed `print` arguments so they render as
    //     `true`/`false`/`null` (matching node) instead of `1`/`0`/`0`.
    rewrite_bool_null_prints(&mut lowered.functions, &lowered.shapes, &mut region);

    // 2c. Publish the print table the object/array/function print helper reads,
    //     and retype the `Load`/`LoadElem` that defines an object-typed `print`
    //     argument so the backend can recognise it.
    let var_names = inferred_var_names(&program, lowered.functions.as_slice());
    let print_table = build_print_table(&lowered.functions, &lowered.shapes, &var_names);
    retype_object_prints(&mut lowered.functions, &lowered.shapes, &print_table.rets);
    let print_table: &'static x86_64::JxPrintTable = Box::leak(Box::new(print_table));
    x86_64::set_print_table(print_table);

    // 3. Compile every function through the three-tier ship. With no PGO
    //    profile attached — a library compile never attaches one — every
    //    function lands on the T2 correctness floor, which is what keeps this
    //    byte-identical to the driver's profile-free compile.
    let global_slots = lowered.global_slots;
    #[cfg(feature = "test262-audit")]
    let completion_type = lowered.main_completion_type.clone();
    let shapes = std::mem::take(&mut lowered.shapes);
    let functions = std::mem::take(&mut lowered.functions);
    let mut module = Module {
        globals: Vec::new(),
        shapes: Vec::new(),
        functions: {
            let mut av = crate::region::ArenaVec::new(&mut region);
            for f in functions {
                av.push(f);
            }
            av
        },
        transitions: Default::default(),
        trap_table: Default::default(),
        gc_map: Default::default(),
        pic_tables: Vec::new(),
        pgo: None,
        perf_map: Default::default(),
    };
    crate::tiers::dispatch::compile_with_tiers(&mut region, &mut module, None)?;

    // 3a. Pinned-set metric (AGENTS.md §0.2, CI gate P6). The driver prints one
    //     line per function to stderr after every compile; a library stays
    //     silent unless asked, so the report is behind `JX_FFI_PINS`.
    if std::env::var(PINS_ENV).is_ok() {
        for f in module.functions.as_slice() {
            let r = crate::tiers::t1_speculative::compute_pinned_set(f, None);
            eprintln!("{}: hot_path_pins = {} ({})", f.name, r.pins, fmt_weighted(r.weighted));
        }
    }

    // 3b. Resolve cross-function calls. `Op::FuncAddr` left a hole in each
    //     referring function; the target's entry address is only known now that
    //     every function has been compiled. `<main>` is `FId(1)` and sits at
    //     index 0, so a function's index is `fid - 1`.
    let entries: Vec<*const u8> = module
        .functions
        .as_slice()
        .iter()
        .map(|f| {
            crate::tiers::dispatch::dispatched_body(f)
                .map(|c| c.entry_ptr() as *const u8)
                .unwrap_or(std::ptr::null())
        })
        .collect();
    // Publish the code-address → name map the function print helper reads, with
    // node's name inference for anonymous function expressions/arrows and
    // object-field functions.
    {
        let var_names = inferred_var_names(&program, module.functions.as_slice());
        let mut map: HashMap<usize, String> = HashMap::new();
        for (i, &addr) in entries.iter().enumerate() {
            if let Some(f) = module.functions.as_slice().get(i) {
                let mut name = f.name.clone();
                if name.is_empty() || name == "<anonymous>" {
                    if let Some(inferred) = var_names.get(&f.id.0).cloned() {
                        name = inferred;
                    } else if let Some(inferred) =
                        inferred_field_name(module.functions.as_slice(), &shapes, f.id)
                    {
                        name = inferred;
                    }
                }
                map.insert(addr as usize, name);
            }
        }
        let map: &'static HashMap<usize, String> = Box::leak(Box::new(map));
        x86_64::set_print_func_names(map);
    }
    for f in module.functions.as_mut_slice() {
        if let Some(code) = crate::tiers::dispatch::dispatched_body_mut(f) {
            let patches = std::mem::take(&mut code.func_patches);
            for (offset, fid) in patches {
                let idx = (fid as usize).saturating_sub(1);
                if let Some(&target) = entries.get(idx) {
                    code.patch_func_addr(offset, target);
                }
            }
        }
    }

    // 3c. Resolve the globals area: one shared area per compiled program, its
    //     address written into every `Op::GlobalBase` hole. Leaked by the
    //     pipeline (generated code outlives the compile and holds raw pointers
    //     into it — AGENTS.md rule 11); reclaimed by `jx_free`.
    let n_slots = global_slots.max(1);
    let globals: Vec<i64> = vec![0; n_slots];
    let globals = globals.into_boxed_slice();
    let globals_base = Box::leak(globals).as_ptr() as *const u8;
    for f in module.functions.as_mut_slice() {
        if let Some(code) = crate::tiers::dispatch::dispatched_body_mut(f) {
            let patches = std::mem::take(&mut code.global_patches);
            for offset in patches {
                code.patch_global_addr(offset, globals_base);
            }
        }
    }

    // 4. Take stock of what has to outlive this call: one executable mapping per
    //    compiled function, plus `<main>`'s entry — the pointer the host gets.
    //    The mapping is anonymous and never unmapped by the pipeline, so it
    //    survives the region and the module being dropped at the end of this
    //    function; only the registry entry (and `jx_free`) can end it.
    let main = crate::tiers::dispatch::dispatched_body(&module.functions[0])
        .ok_or_else(|| "no dispatched body for <main>".to_string())?;
    let entry = main.entry_ptr();
    let mut mappings: Vec<Mapping> = Vec::with_capacity(module.functions.as_slice().len());
    for f in module.functions.as_slice() {
        if let Some(code) = crate::tiers::dispatch::dispatched_body(f) {
            let code_len = code.code_size;
            mappings.push(Mapping {
                base: code.code_ptr,
                map_len: map_len_for(code_len),
                code_len,
            });
        }
    }
    // The authoritative byte copies are dead weight now: the mapping is what
    // executes, and the region that would have owned them never runs their
    // destructors (`ArenaVec`'s `Drop` is a no-op). Freeing them here is what
    // makes a compile/execute/free cycle leave nothing behind.
    for f in module.functions.as_mut_slice() {
        if let Some(code) = crate::tiers::dispatch::dispatched_body_mut(f) {
            code.code = Vec::new();
        }
    }

    lock(&REGISTRY).push((
        entry as usize,
        ProgramCode {
            mappings,
            globals: Some((globals_base as *mut u8, n_slots)),
            #[cfg(feature = "test262-audit")]
            completion_type,
        },
    ));
    Ok(entry)
}

/// The weighted pin count, printed without a trailing `.0` when it is integral
/// (every static weight is) — the driver's `fmt_weighted`.
fn fmt_weighted(w: f64) -> String {
    if w.is_finite() && w.fract() == 0.0 && w.abs() < 1e15 {
        format!("{}", w as i64)
    } else {
        format!("{}", w)
    }
}

// ===========================================================================
// 4. The exported surface
// ===========================================================================

/// Compile `length` bytes of JavaScript source at `source_ptr`.
///
/// Returns an opaque pointer to the compiled program's entry point, which the
/// caller owns and releases with `jx_free` (see the ownership contract above),
/// or NULL on any failure — a null or empty buffer, invalid UTF-8, or a
/// compile error, whose message `jx_last_error` then returns.
///
/// Nothing is printed, no file is written, and no global state the host can
/// observe is changed except the backend's print tables, which the next
/// compile overwrites.
#[no_mangle]
pub extern "C" fn jx_compile(source_ptr: *const u8, length: usize) -> *mut u8 {
    clear_error();
    if source_ptr.is_null() || length == 0 {
        set_error("jx_compile: null source pointer or zero length".to_string());
        return std::ptr::null_mut();
    }
    // SAFETY: the host guarantees `length` readable bytes at `source_ptr`.
    let bytes = unsafe { std::slice::from_raw_parts(source_ptr, length) };
    let source = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => {
            set_error(format!("jx_compile: source is not valid UTF-8: {}", e));
            return std::ptr::null_mut();
        }
    };
    // A compile must never take the host down with it. The pipeline is
    // panic-free by rule (§4 rule 6), but this is the boundary where a panic
    // would otherwise unwind into C.
    let compiled = std::panic::catch_unwind(|| compile_program(source));
    match compiled {
        Ok(Ok(entry)) => entry,
        Ok(Err(e)) => {
            set_error(e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_error("jx_compile: the compiler panicked".to_string());
            std::ptr::null_mut()
        }
    }
}

/// Execute a compiled program and return `<main>`'s integer result.
///
/// The pointer must be one `jx_compile` returned and `jx_free` has not taken
/// yet; anything else is an error (0 returned, message in `jx_last_error`)
/// rather than a jump into unmapped memory.
///
/// A program that traps mid-execution does **not** kill this process: the trap
/// stub records the trap and unwinds its own frame, so this returns — but the
/// value is then meaningless and `jx_last_error` reports
/// `runtime trap N (a guard failed)`. Check it before trusting the result.
#[no_mangle]
pub extern "C" fn jx_execute(code_ptr: *mut u8) -> i64 {
    clear_error();
    if code_ptr.is_null() {
        set_error("jx_execute: null code pointer".to_string());
        return 0;
    }
    if !is_known(code_ptr) {
        set_error(
            "jx_execute: pointer was not returned by jx_compile, or was already freed"
                .to_string(),
        );
        return 0;
    }
    // One execution at a time: `reset_trap` re-derives the stack limit for the
    // calling thread into a process-global, and the trap id is a
    // process-global too. See the TRAPS section.
    let _guard = lock(&EXECUTE_LOCK);
    x86_64::reset_trap();
    // The driver's own calling convention (`CompiledCode::call_i64`): the entry
    // point is a sysv64 `fn() -> i64`.
    let f: extern "sysv64" fn() -> i64 = unsafe { std::mem::transmute(code_ptr) };
    let result = f();
    if let Some(trap) = x86_64::last_trap() {
        set_error(format!("runtime trap {} (a guard failed)", trap));
    }
    result
}

/// Audit-only representation proof from the exact registered compiled program.
/// Not a new C ABI export, and never guesses from a raw machine word.
/// The caller must separately check the execution trap status and raw bits.
#[cfg(feature = "test262-audit")]
pub fn audit_completion_type(code_ptr: *mut u8) -> Option<crate::Type> {
    lock(&REGISTRY).iter().find(|(key, _)| *key == code_ptr as usize)
        .and_then(|(_, program)| program.completion_type.clone())
}

/// Release a compiled program.
///
/// Frees the executable mapping of every function of the program and its
/// globals area, and forgets the registry entry. Null-safe, double-free-safe
/// (a second call, or a pointer this library never handed out, is a no-op), and
/// it is the *only* correct way to release a `jx_compile` pointer — see the
/// ownership contract.
#[no_mangle]
pub extern "C" fn jx_free(code_ptr: *mut u8) {
    if code_ptr.is_null() {
        return;
    }
    let program = take_program(code_ptr);
    let program = match program {
        Some(p) => p,
        // Already freed, or never ours: a no-op, never a double unmap.
        None => return,
    };
    for m in &program.mappings {
        let rc = unsafe { libc::munmap(m.base as *mut libc::c_void, m.map_len) };
        if rc == 0 {
            continue;
        }
        // `munmap` fails with EINVAL when the range is not a mapping, which for
        // a pointer `make_executable` produced means its mmap failed and it
        // fell back to leaking a `Box<[u8]>` of exactly `code_len` bytes.
        // Reclaim that instead of leaking it. ENOMEM (a range that is not fully
        // mapped) cannot happen for a length this library computed, and is left
        // alone rather than guessed at.
        let err = unsafe { *libc::__errno_location() };
        if err == libc::EINVAL && m.code_len > 0 {
            let boxed: Box<[u8]> =
                unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(m.base, m.code_len)) };
            drop(boxed);
        }
    }
    if let Some((base, n_slots)) = program.globals {
        if !base.is_null() && n_slots > 0 {
            let boxed: Box<[i64]> =
                unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(base as *mut i64, n_slots)) };
            drop(boxed);
        }
    }
}

/// The message for the most recent failure on THIS thread, or NULL when the
/// last `jx_*` call on this thread succeeded.
///
/// The returned pointer is valid until the next `jx_*` call on this thread;
/// copy it if you need it longer. It is never freed by the host.
#[no_mangle]
pub extern "C" fn jx_last_error() -> *const c_char {
    LAST_ERROR.with(|e| match &*e.borrow() {
        Some(c) => c.as_ptr(),
        None => std::ptr::null(),
    })
}

// ---------------------------------------------------------------------------
// The print-table / func-names setup, mirrored from `src/bin/jx.rs`.
//
// Everything below is a faithful copy of the driver's private helpers, which
// live in the binary crate and so cannot be called from here. It is the setup
// `run()` performs between lowering and compiling: the Bool/Null/Undefined
// print rewriting, the print table the backend's object/array/function print
// helpers read, the object-print retyping, and node's function-name inference.
// The two copies must stay in step — if the driver's version changes, this one
// has to change with it.
// ---------------------------------------------------------------------------

/// Faithful copy of the backend's op→result-type table (its own copy is
/// private). Used to type threaded block parameters and to recognise a
/// Bool/Null-typed print argument. VRegs are block-local.
fn op_result_type(op: &Op) -> Option<crate::Type> {
    use crate::Op::*;
    Some(match op {
        ConstInt { ty, .. } | ConstFloat { ty, .. } => ty.clone(),
        ConstBool { .. } => crate::Type::Bool,
        ConstNull => crate::Type::Null,
        ConstUndefined => crate::Type::Undefined,
        ConstString { .. } => crate::Type::Latin1String,
        I32Add { ty, .. } | I32Sub { ty, .. } | I32Mul { ty, .. } => ty.clone(),
        I32And { .. } | I32Or { .. } | I32Xor { .. }
        | I32Div { .. } | I32Mod { .. } => crate::Type::I32 { range: None },
        CheckedI32Add { .. } | CheckedI32Sub { .. } | CheckedI32Mul { .. } => {
            crate::Type::I32 { range: None }
        }
        F64Add { .. } | F64Sub { .. } | F64Mul { .. } | F64Div { .. } | F64Mod { .. } => {
            crate::Type::F64
        }
        I32ToF64 { .. } => crate::Type::F64,
        F64ToI32 { .. } | I32Wrap { .. }
        | I32ShlImm { .. } | I32SarImm { .. } | I32ShrUImm { .. } => crate::Type::I32 { range: None },
        I32Eq { .. } | I32Ne { .. } | I32Lt { .. } | I32Le { .. } | I32Gt { .. } | I32Ge { .. }
        | F64Eq { .. } | F64Lt { .. } | F64Le { .. } => crate::Type::Bool,
        Load { ty, .. } => ty.clone(),
        LoadElem { ty, .. } => ty.clone(),
        Print { .. } | PrintF64 { .. } | PrintStr { .. } => crate::Type::Undefined,
        FuncAddr { .. } => crate::Type::I64 { range: None },
        GlobalBase => crate::Type::I64 { range: None },
        AllocObject { shape, .. } => crate::Type::ShapeObject(shape.0),
        AllocArray { elem_kind, .. } => crate::Type::ArrayObject(*elem_kind),
        ArrayLength { .. } => crate::Type::U32 { range: None },
        Call { .. } | TailCall { .. } => crate::Type::JxValue,
        _ => return None,
    })
}

/// The static type of `v` as seen inside block `block_idx`: a block parameter,
/// or the result of the op that defines it. VRegs are block-local.
fn vreg_type(func: &crate::Function, block_idx: usize, v: crate::VReg) -> Option<crate::Type> {
    let b = &func.blocks[block_idx];
    let np = b.params.len();
    let idx = v.0 as usize;
    if idx < np {
        Some(b.params[idx].1.clone())
    } else {
        b.ops.as_slice().get(idx - np).and_then(op_result_type)
    }
}

/// The blocks that branch or jump to `bi`, derived from `successors`: the
/// lowerer leaves `predecessors` empty (the backend fills it in from its own
/// RPO), and a bool/null print rewrite needs the edge a block parameter
/// arrived along.
fn preds_of(func: &crate::Function, bi: usize) -> Vec<usize> {
    let id = func.blocks[bi].id;
    func.blocks
        .as_slice()
        .iter()
        .enumerate()
        .filter(|(_, b)| b.successors.contains(&id))
        .map(|(i, _)| i)
        .collect()
}

/// The argument a predecessor's terminator feeds into block `bi`'s parameter
/// `slot`. A `Jump` feeds every slot; a `Branch` feeds the slots of the edge it
/// actually takes.
fn edge_arg(func: &crate::Function, pred: usize, bi: usize, slot: usize) -> Option<crate::VReg> {
    let term = func.blocks[pred].ops.as_slice().last()?;
    match term {
        crate::Op::Jump { target, args } if *target == func.blocks[bi].id => args.get(slot).copied(),
        crate::Op::Branch {
            then,
            then_args,
            else_,
            else_args,
            ..
        } => {
            if *then == func.blocks[bi].id {
                then_args.get(slot).copied()
            } else if *else_ == func.blocks[bi].id {
                else_args.get(slot).copied()
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Resolve `v` as seen in block `bi` to the op that defines it, following
/// predecessor edges when `v` is a block parameter. VRegs are block-local, so a
/// value that reached this block as a parameter has no defining op *in* it —
/// only along the edge that fed it, which is where the definition is found.
/// Returns the defining block's index alongside the op, so a caller that also
/// needs the block's view (a field load's object type) can re-read it there.
fn resolve_def<'a>(
    func: &'a crate::Function,
    bi: usize,
    v: crate::VReg,
    depth: usize,
) -> Option<(usize, &'a crate::Op)> {
    if depth > 16 {
        return None;
    }
    let b = &func.blocks[bi];
    let np = b.params.len();
    let idx = v.0 as usize;
    if idx >= np {
        return b.ops.as_slice().get(idx - np).map(|op| (bi, op));
    }
    for pred in preds_of(func, bi) {
        if let Some(arg) = edge_arg(func, pred, bi, idx) {
            if let Some(found) = resolve_def(func, pred, arg, depth + 1) {
                return Some(found);
            }
        }
    }
    None
}

/// `resolve_def`'s trace, returning the *position* of the defining op rather
/// than a reference to it, so a caller that rewrites the op can index it.
/// VRegs are block-local, so a value that reached this block as a parameter is
/// defined along the edge that fed it.
fn resolve_def_at(
    func: &crate::Function,
    bi: usize,
    v: crate::VReg,
    depth: usize,
) -> Option<(usize, usize)> {
    if depth > 16 {
        return None;
    }
    let b = &func.blocks[bi];
    let np = b.params.len();
    let idx = v.0 as usize;
    if idx >= np {
        return Some((bi, idx - np));
    }
    for pred in preds_of(func, bi) {
        if let Some(arg) = edge_arg(func, pred, bi, idx) {
            if let Some(found) = resolve_def_at(func, pred, arg, depth + 1) {
                return Some(found);
            }
        }
    }
    None
}

/// Apply `f` to every VReg operand of `op` (its uses, not the implicit result).
/// Unlike the backend's private `visit_op_operands`, this also visits a
/// `Branch`'s condition, which that helper's duplicate match arm drops.
fn map_op_vregs(op: &mut crate::Op, f: &mut dyn FnMut(&mut crate::VReg)) {
    use crate::Op::*;
    match op {
        ConstInt { .. } | ConstFloat { .. } | ConstBool { .. } | ConstNull | ConstUndefined
        | ConstString { .. } | AllocObject { .. } | Deopt { .. } | Trap { .. } | WithScopeExit
        | FuncAddr { .. } | GlobalBase => {}
        LoadElem { object, index, .. } => {
            f(object);
            f(index);
        }
        StoreElem { object, index, value, .. } => {
            f(object);
            f(index);
            f(value);
        }
        Print { value } | PrintF64 { value } | PrintStr { value } => f(value),
        Jump { args, .. } => {
            for a in args.iter_mut() {
                f(a);
            }
        }
        Branch { cond, then_args, else_args, .. } => {
            f(cond);
            for a in then_args.iter_mut() {
                f(a);
            }
            for a in else_args.iter_mut() {
                f(a);
            }
        }
        I32Add { left, right, .. } | I32Sub { left, right, .. } | I32Mul { left, right, .. }
        | I32And { left, right } | I32Or { left, right } | I32Xor { left, right }
        | I32Div { left, right } | I32Mod { left, right } | CheckedI32Add { left, right, .. }
        | CheckedI32Sub { left, right, .. } | CheckedI32Mul { left, right, .. }
        | F64Add { left, right } | F64Sub { left, right } | F64Mul { left, right }
        | F64Div { left, right } | F64Mod { left, right } | I32Eq { left, right }
        | I32Ne { left, right }
        | I32Lt { left, right } | I32Le { left, right } | I32Gt { left, right }
        | I32Ge { left, right } | F64Eq { left, right } | F64Lt { left, right }
        | F64Le { left, right } => {
            f(left);
            f(right);
        }
        GuardType { value, .. } | GuardShape { value, .. } | GuardElemKind { value, .. }
        | GuardNotNull { value, .. } | GuardNotUndefined { value, .. } | I32ToF64 { value }
        | F64ToI32 { value } | I32Wrap { value }
        | I32ShlImm { value, .. } | I32SarImm { value, .. } | I32ShrUImm { value, .. } => f(value),
        GuardBounds { index, length, .. } => {
            f(index);
            f(length);
        }
        Load { object, .. } | ArrayLength { array: object } | WithScopeEnter { object }
        | ProtoMutate { object } => f(object),
        Store { object, value, .. } | WithScopeSet { name: object, value } => {
            f(object);
            f(value);
        }
        AllocArray { length, .. } => f(length),
        Return { value } => f(value),
        OsrEntry { frame } | OsrExit { frame } => f(frame),
        WithScopeGet { name } => f(name),
        Call { callee, args } | TailCall { callee, args } => {
            f(callee);
            for a in args.iter_mut() {
                f(a);
            }
        }
        ProxyCreate { target, handler } => {
            f(target);
            f(handler);
        }
        ProxyGet { proxy, key, receiver } => {
            f(proxy);
            f(key);
            f(receiver);
        }
        ProxySet { proxy, key, value, receiver } => {
            f(proxy);
            f(key);
            f(value);
            f(receiver);
        }
        ProxyHas { proxy, key } | ProxyDelete { proxy, key } => {
            f(proxy);
            f(key);
        }
        ProxyOwnKeys { proxy } | ProxyGetPrototypeOf { proxy } | ProxyIsExtensible { proxy }
        | ProxyPreventExtensions { proxy } => f(proxy),
        ProxySetPrototypeOf { proxy, proto } => {
            f(proxy);
            f(proto);
        }
        ProxyApply { proxy, this_arg, args } => {
            f(proxy);
            f(this_arg);
            f(args);
        }
        ProxyConstruct { proxy, args, new_target } => {
            f(proxy);
            f(args);
            f(new_target);
        }
    }
}

/// Build a block in `region` with the given params, ops and successors.
fn make_block(
    bid: crate::BId,
    region: &mut crate::Region,
    params: Vec<(crate::VReg, crate::Type)>,
    ops: Vec<crate::Op>,
    successors: Vec<crate::BId>,
    loop_depth: u32,
    loop_header: Option<crate::BId>,
) -> crate::Block {
    let mut b = crate::Block::new(bid, region);
    b.params = params;
    for op in ops {
        b.ops.push(op);
    }
    b.successors = successors;
    b.loop_depth = loop_depth;
    b.loop_header = loop_header;
    b
}

/// The scalar a `print` argument denotes when the lowering routed it through
/// the integer path but node renders a literal: a `Bool` prints `true`/`false`,
/// a `Null` prints `null`, an `Undefined` prints `undefined`. The lowerer emits
/// the literal itself for the direct, field, element, parameter and
/// call-return forms; only the forms it cannot type (a global captured through
/// a function) reach this rewrite.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalarKind {
    Bool,
    Null,
    Undefined,
}

/// True when `object` (a VReg in `func`'s block `bi`) is, or traces through
/// predecessor edges to, the `Op::GlobalBase` that addresses the shared
/// globals area. A `Load`/`Store` off such a base is a global slot access.
fn is_global_base(func: &crate::Function, bi: usize, object: crate::VReg) -> bool {
    matches!(
        resolve_def(func, bi, object, 0).map(|(_, o)| o),
        Some(crate::Op::GlobalBase)
    )
}

/// The scalar kind stored into the global slot at byte `offset`, traced from
/// the `Store` ops that write it. A global's slot is typed `JxValue` (the
/// lowerer's `slot_type` collapses Bool/Null/Undefined to it), so the `Load` a
/// function reads carries no scalar type — but the initialising store's *value*
/// does. Every store to the slot must agree on one kind; a conflicting or
/// untraceable store makes the global genuinely dynamic, so the answer is
/// `None` and the print keeps the integer path (never a wrong literal).
fn global_store_kind(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    offset: u32,
    depth: usize,
) -> Option<ScalarKind> {
    let mut joined: Option<ScalarKind> = None;
    let mut any = false;
    for f in functions {
        for (bi, b) in f.blocks.as_slice().iter().enumerate() {
            for op in b.ops.as_slice() {
                let (object, off, value) = match op {
                    crate::Op::Store {
                        object,
                        offset,
                        value,
                        ..
                    } => (*object, *offset, *value),
                    _ => continue,
                };
                if off != offset || !is_global_base(f, bi, object) {
                    continue;
                }
                any = true;
                let k = static_kind(functions, shapes, f, bi, value, depth)?;
                joined = Some(match joined {
                    None => k,
                    Some(prev) if prev == k => prev,
                    Some(_) => return None,
                });
            }
        }
    }
    if any {
        joined
    } else {
        None
    }
}

/// Rewrite every Bool-, Null- and Undefined-typed `print` across `functions` to
/// print the node-style literal. One print is transformed per iteration and the
/// function is re-scanned, so each transform is independent of the others.
///
/// The *last* matching print is transformed first. A transform splits its block
/// and moves every op after the print into a fresh continuation, renumbering
/// them; transforming the last print first means each later transform still
/// sees the ops that defined its argument exactly as the lowerer emitted them,
/// so `print_arg_kind`'s traces (a field load's shape, a call's `FuncAddr`)
/// keep working for every print in the block. Transforming the first print
/// first would leave the second one in the continuation, where its argument's
/// defining op is a block parameter and the trace bails.
fn rewrite_bool_null_prints(
    functions: &mut [crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    region: &mut crate::Region,
) {
    for i in 0..functions.len() {
        while let Some((bi, p, kind)) = find_bool_null_print(functions, shapes, i) {
            transform_bool_null_print(&mut functions[i], region, bi, p, kind);
        }
    }
}

/// The last `Op::Print` in function `i` whose argument is statically a Bool,
/// Null or Undefined, as `(block index, op index, kind)`.
fn find_bool_null_print(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    i: usize,
) -> Option<(usize, usize, ScalarKind)> {
    let func = &functions[i];
    let mut found: Option<(usize, usize, ScalarKind)> = None;
    for (bi, block) in func.blocks.as_slice().iter().enumerate() {
        for (oi, op) in block.ops.as_slice().iter().enumerate() {
            if let crate::Op::Print { value } = op {
                if let Some(kind) = print_arg_kind(functions, shapes, func, bi, *value) {
                    found = Some((bi, oi, kind));
                }
            }
        }
    }
    found
}

/// Is the print argument `value` (a VReg in `func`'s block `bi`) statically a
/// Bool, Null or Undefined? A direct Bool/Null/Undefined type is recognised
/// immediately. A value the lowering typed `JxValue` is resolved by tracing
/// its defining op: an object field load reads the shape's recorded field type
/// (the lowering collapses non-float fields to `JxValue` but still records the
/// real type), an array *element* load reads the element's own type and then
/// the same shape table, a global read traces what was stored into its slot
/// (the slot is `JxValue`), and a call reads the callee's return type —
/// recursively, so a bool that crosses two call levels is still recognised.
/// The receiver's shape is itself traced (`static_shape_of`), because an
/// element load reaches a following `.f` through the bounds-check merge block,
/// whose parameter is typed `JxValue`.
fn print_arg_kind(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    func: &crate::Function,
    bi: usize,
    value: crate::VReg,
) -> Option<ScalarKind> {
    static_kind(functions, shapes, func, bi, value, 0)
}

/// The recursion bound for the cross-function traces below. A bool that
/// crosses a call boundary is traced once per level; the bound only stops a
/// cycle (mutual recursion) from tracing forever.
const KIND_DEPTH: usize = 8;

/// `print_arg_kind`'s trace, shared by `return_kind` so a call's return value
/// is resolved by exactly the same rules as a direct print argument.
#[allow(clippy::too_many_arguments)]
fn static_kind(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    func: &crate::Function,
    bi: usize,
    value: crate::VReg,
    depth: usize,
) -> Option<ScalarKind> {
    if depth > KIND_DEPTH {
        return None;
    }
    match vreg_type(func, bi, value) {
        Some(crate::Type::Bool) => return Some(ScalarKind::Bool),
        Some(crate::Type::Null) => return Some(ScalarKind::Null),
        Some(crate::Type::Undefined) => return Some(ScalarKind::Undefined),
        _ => {}
    }
    // The op that defined the argument, followed through predecessor edges
    // when it reached this block as a parameter (a merge, or a continuation
    // the rewrite itself built).
    let (dbi, def) = resolve_def(func, bi, value, 0)?;
    match def {
        // A field load: the receiver's shape records the field's real type.
        crate::Op::Load { object, offset, .. } => {
            // A global read: the slot is typed `JxValue`, so the load carries
            // no scalar type — trace what was stored into the slot instead.
            if is_global_base(func, dbi, *object) {
                return global_store_kind(functions, shapes, *offset, depth + 1);
            }
            let sid = static_shape_of(functions, shapes, func, dbi, *object, depth)?;
            let slot = (offset / 8).saturating_sub(1) as usize;
            let shape = shapes.iter().find(|s| s.id.0 == sid)?;
            match shape.field_tys.get(slot).cloned().flatten()? {
                crate::Type::Bool => Some(ScalarKind::Bool),
                crate::Type::Null => Some(ScalarKind::Null),
                crate::Type::Undefined => Some(ScalarKind::Undefined),
                _ => None,
            }
        }
        // An element load: the element's own type, when the lowering carried
        // it (an object element carries its shape, and the field trace above
        // then applies to a following `.f`).
        crate::Op::LoadElem { ty, .. } => match ty {
            crate::Type::Bool => Some(ScalarKind::Bool),
            crate::Type::Null => Some(ScalarKind::Null),
            crate::Type::Undefined => Some(ScalarKind::Undefined),
            _ => None,
        },
        // A call: the callee's return type. The callee is a `FuncAddr` result
        // or the code loaded out of a closure cell (`load <cell>+8`), which may
        // be a block parameter here.
        crate::Op::Call { callee, .. } | crate::Op::TailCall { callee, .. } => {
            let fid = match resolve_callee_fid_driver(functions, func, dbi, *callee, depth) {
                Some(f) => f,
                None => return None,
            };
            return_kind(functions, shapes, fid, depth + 1)
        }
        _ => None,
    }
}

/// The shape id of the object `value` denotes, traced through the ops that
/// produced it: a direct `ShapeObject` type, an array element load carrying
/// the element's shape, a field load reading the receiver shape's recorded
/// field shape, an object allocation, or a call whose callee returns a shaped
/// object. `None` when nothing in the IR proves a shape.
#[allow(clippy::too_many_arguments)]
fn static_shape_of(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    func: &crate::Function,
    bi: usize,
    value: crate::VReg,
    depth: usize,
) -> Option<u16> {
    if depth > KIND_DEPTH {
        return None;
    }
    if let Some(crate::Type::ShapeObject(sid)) = vreg_type(func, bi, value) {
        return Some(sid);
    }
    let (dbi, def) = resolve_def(func, bi, value, 0)?;
    match def {
        crate::Op::LoadElem { ty, .. } => match ty {
            crate::Type::ShapeObject(sid) => Some(*sid),
            _ => None,
        },
        crate::Op::AllocObject { shape, .. } => Some(shape.0),
        // A field holding an object: the receiver's shape records which.
        crate::Op::Load { object, offset, .. } => {
            let sid = static_shape_of(functions, shapes, func, dbi, *object, depth + 1)?;
            let slot = (offset / 8).saturating_sub(1) as usize;
            shapes
                .iter()
                .find(|s| s.id.0 == sid)?
                .field_shapes
                .get(slot)
                .cloned()
                .flatten()
                .map(|s| s.0)
        }
        crate::Op::Call { callee, .. } | crate::Op::TailCall { callee, .. } => {
            let fid = match resolve_def(func, dbi, *callee, 0) {
                Some((_, crate::Op::FuncAddr { fid })) => *fid,
                _ => return None,
            };
            match simple_return_type(functions, fid) {
                Some(crate::Type::ShapeObject(sid)) => Some(sid),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The Bool/Null kind every `Return` in function `fid` yields, when they all
/// agree on one. `None` when any return yields something else — a function
/// that answers a bool on one path and a number on another must keep the
/// integer print — or when a return's kind cannot be traced.
fn return_kind(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    fid: crate::FId,
    depth: usize,
) -> Option<ScalarKind> {
    let idx = (fid.0 as usize).checked_sub(1)?;
    let f = functions.get(idx)?;
    let mut joined: Option<ScalarKind> = None;
    let mut any = false;
    for (bi, block) in f.blocks.as_slice().iter().enumerate() {
        for op in block.ops.as_slice() {
            if let crate::Op::Return { value } = op {
                any = true;
                let k = static_kind(functions, shapes, f, bi, *value, depth)?;
                joined = Some(match joined {
                    None => k,
                    Some(prev) if prev == k => prev,
                    Some(_) => return None,
                });
            }
        }
    }
    if any {
        joined
    } else {
        None
    }
}

/// The join of every `Return` value's static type in function `fid`. `<main>` is
/// `FId(1)` at index 0, so a function's index is `fid - 1`.
fn simple_return_type(functions: &[crate::Function], fid: crate::FId) -> Option<crate::Type> {
    let idx = (fid.0 as usize).checked_sub(1)?;
    let f = functions.get(idx)?;
    let mut joined: Option<crate::Type> = None;
    for (bi, block) in f.blocks.as_slice().iter().enumerate() {
        for op in block.ops.as_slice() {
            if let crate::Op::Return { value } = op {
                let ty = vreg_type(f, bi, *value).unwrap_or(crate::Type::JxValue);
                joined = Some(match joined {
                    None => ty,
                    Some(j) => j.join(&ty),
                });
            }
        }
    }
    joined
}

/// Split block `bi` at the Bool/Null/Undefined `Op::Print` in op slot `p`:
///   * the block keeps its ops before the print and ends in a `Branch` (bool)
///     or `Jump` (null/undefined);
///   * fresh arm block(s) print the literal `true`/`false`, `null` or
///     `undefined` and rejoin;
///   * a fresh continuation block holds the ops that followed the print, with
///     their VReg references renumbered and any pre-print values they still use
///     threaded through as block parameters.
fn transform_bool_null_print(
    func: &mut crate::Function,
    region: &mut crate::Region,
    bi: usize,
    p: usize,
    kind: ScalarKind,
) {
    let np = func.blocks[bi].params.len();
    let b_params: Vec<(crate::VReg, crate::Type)> = func.blocks[bi].params.clone();
    let b_succ: Vec<crate::BId> = func.blocks[bi].successors.clone();
    let b_loop_depth = func.blocks[bi].loop_depth;
    let b_loop_header = func.blocks[bi].loop_header;
    let ops: Vec<crate::Op> = func.blocks[bi].ops.as_slice().to_vec();

    let print_val = match &ops[p] {
        crate::Op::Print { value } => *value,
        _ => return,
    };

    // The ops that followed the print (its terminator is the last of them).
    let mut tail_ops: Vec<crate::Op> = ops[p + 1..].to_vec();

    // Which pre-print results the tail still references (threaded through the
    // new blocks), and whether it references the print's own Undefined result.
    let mut live_pre: Vec<u32> = Vec::new();
    let mut has_undef = false;
    for op in &mut tail_ops {
        map_op_vregs(op, &mut |v: &mut crate::VReg| {
            let vv = v.0 as usize;
            if (np..np + p).contains(&vv) {
                if !live_pre.contains(&(vv as u32)) {
                    live_pre.push(vv as u32);
                }
            } else if vv == np + p {
                has_undef = true;
            }
        });
    }
    live_pre.sort_unstable();
    let l = live_pre.len();

    // Continuation params: the block's own params, then the threaded values.
    // A threaded value keeps its *index* in the continuation's parameter list
    // but must be renumbered to that index: the arms clone `cont_params`, so a
    // stale VReg here would collide with the arm's own first op result (the
    // `ConstString` at `np2`) and leave the real parameter undefined.
    let mut cont_params: Vec<(crate::VReg, crate::Type)> = b_params.clone();
    for (j, &v) in live_pre.iter().enumerate() {
        let def_op = &ops[v as usize - np];
        // A threaded function keeps a function type: `op_result_type` types a
        // `FuncAddr` as `I64` (a bare code address), which the backend's print
        // path would render as a raw pointer. Typing it `FunctionObject` lets a
        // `print` that follows the rewritten scalar print name the function,
        // while a call still resolves it through the defining op (the call path
        // never consults this type).
        let ty = if matches!(def_op, crate::Op::FuncAddr { .. }) {
            crate::Type::FunctionObject(crate::FunctionTarget::Unknown)
        } else {
            op_result_type(def_op).unwrap_or(crate::Type::JxValue)
        };
        cont_params.push((crate::VReg((np + j) as u32), ty));
    }
    let np2 = cont_params.len();

    // Renumber the tail's VRegs into the continuation's numbering.
    let shift_tail: i64 = if has_undef {
        l as i64 - p as i64
    } else {
        l as i64 - p as i64 - 1
    };
    let undef_vreg = (np + l) as u32;
    for op in &mut tail_ops {
        map_op_vregs(op, &mut |v: &mut crate::VReg| {
            let vv = v.0 as usize;
            if vv < np {
                // block parameter: same index in the continuation
            } else if vv < np + p {
                let pos = live_pre.iter().position(|&x| x as usize == vv).unwrap();
                *v = crate::VReg((np + pos) as u32);
            } else if vv == np + p {
                *v = crate::VReg(undef_vreg);
            } else {
                *v = crate::VReg((vv as i64 + shift_tail) as u32);
            }
        });
    }

    // Fresh block ids (the backend derives its own RPO from `entry`+successors,
    // so only id uniqueness matters here).
    let max_bid = func
        .blocks
        .as_slice()
        .iter()
        .map(|b| b.id.0)
        .max()
        .unwrap_or(0);
    let cont_bid = crate::BId(max_bid + 1);
    let arm1_bid = crate::BId(max_bid + 2);
    let arm2_bid = crate::BId(max_bid + 3);

    // Args feeding the continuation's params from the split block, and the
    // pass-through args an arm forwards to the continuation.
    let feed_args: Vec<crate::VReg> = (0..np as u32)
        .map(crate::VReg)
        .chain(live_pre.iter().map(|&v| crate::VReg(v)))
        .collect();
    let pass_args: Vec<crate::VReg> = (0..np2 as u32).map(crate::VReg).collect();

    // Continuation block: an Undefined prefix if the print result is used, then
    // the renumbered tail.
    let mut cont_ops: Vec<crate::Op> = Vec::new();
    if has_undef {
        cont_ops.push(crate::Op::ConstUndefined);
    }
    cont_ops.extend(tail_ops);
    let cont = make_block(
        cont_bid,
        region,
        cont_params.clone(),
        cont_ops,
        b_succ.clone(),
        b_loop_depth,
        b_loop_header,
    );

    // Arm block(s): print the literal string, then rejoin the continuation.
    let str_vreg = crate::VReg(np2 as u32);
    let (b_term, arms): (crate::Op, Vec<crate::Block>) = match kind {
        ScalarKind::Bool => {
            let t = make_block(
                arm1_bid,
                region,
                cont_params.clone(),
                vec![
                    crate::Op::ConstString { value: "true".to_string() },
                    crate::Op::PrintStr { value: str_vreg },
                    crate::Op::Jump { target: cont_bid, args: pass_args.clone() },
                ],
                vec![cont_bid],
                b_loop_depth,
                b_loop_header,
            );
            let e = make_block(
                arm2_bid,
                region,
                cont_params.clone(),
                vec![
                    crate::Op::ConstString { value: "false".to_string() },
                    crate::Op::PrintStr { value: str_vreg },
                    crate::Op::Jump { target: cont_bid, args: pass_args.clone() },
                ],
                vec![cont_bid],
                b_loop_depth,
                b_loop_header,
            );
            (
                crate::Op::Branch {
                    cond: print_val,
                    then: arm1_bid,
                    then_args: feed_args.clone(),
                    else_: arm2_bid,
                    else_args: feed_args,
                },
                vec![t, e],
            )
        }
        // Null and undefined are unconditional: a single arm prints the literal
        // and rejoins. They differ only in the string.
        ScalarKind::Null | ScalarKind::Undefined => {
            let lit = if kind == ScalarKind::Null {
                "null"
            } else {
                "undefined"
            };
            let n = make_block(
                arm1_bid,
                region,
                cont_params.clone(),
                vec![
                    crate::Op::ConstString { value: lit.to_string() },
                    crate::Op::PrintStr { value: str_vreg },
                    crate::Op::Jump { target: cont_bid, args: pass_args.clone() },
                ],
                vec![cont_bid],
                b_loop_depth,
                b_loop_header,
            );
            (
                crate::Op::Jump { target: arm1_bid, args: feed_args },
                vec![n],
            )
        }
    };

    // Rewrite the split block: keep its ops before the print, end in the new
    // terminator.
    let mut b_new_ops: Vec<crate::Op> = ops[0..p].to_vec();
    b_new_ops.push(b_term);
    let b_new_succ: Vec<crate::BId> = if kind == ScalarKind::Bool {
        vec![arm1_bid, arm2_bid]
    } else {
        vec![arm1_bid]
    };

    {
        let b = &mut func.blocks[bi];
        let mut new_arena = crate::ArenaVec::new(region);
        for op in b_new_ops {
            new_arena.push(op);
        }
        b.ops = new_arena;
        b.successors = b_new_succ;
    }
    func.blocks.push(cont);
    for arm in arms {
        func.blocks.push(arm);
    }
}

/// Build the print table from the lowered program.
///
/// The field *names* and each shape's class-instance prefix (`Point { x: 1 }`,
/// see `shape_ctor_names`) come from here: how a field or element is rendered
/// is per-allocation, because two literals with the same field names share one
/// shape whatever they hold (`{a:1}` and `{a:"s"}` are both shape 1), so the
/// backend derives the codes from each allocation's own stores instead.
fn build_print_table(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    var_names: &std::collections::HashMap<u32, String>,
) -> x86_64::JxPrintTable {
    use x86_64::JxPrintShape;

    let max_shape = shapes.iter().map(|s| s.id.0).max().unwrap_or(0) as usize;
    let mut names: Vec<Vec<String>> = vec![Vec::new(); max_shape + 1];
    for s in shapes {
        let i = s.id.0 as usize;
        if i < names.len() {
            names[i] = s.field_names.clone();
        }
    }
    // The class-instance prefix each shape prints with (node's `Point { x: 1 }`).
    let ctors = shape_ctor_names(functions, shapes, var_names);

    let max_fid = functions.iter().map(|f| f.id.0).max().unwrap_or(1) as usize;
    let mut funcs: Vec<String> = vec![String::new(); max_fid.max(1)];
    for f in functions {
        let idx = (f.id.0 as usize).saturating_sub(1);
        if idx < funcs.len() {
            funcs[idx] = f.name.clone();
        }
    }

    // Each function's return rendering code. A `Call`'s own result type is
    // `JxValue`, so the backend reads it from here; the fixed point lets a
    // return that is itself a call be traced one level further per iteration.
    // `PK_FUNC` marks a function that hands back a function (a closure), and
    // `ret_fids` records which one, so a call whose callee is itself a call
    // result can be resolved.
    let mut rets: Vec<u8> = vec![x86_64::PK_UNKNOWN; max_fid.max(1)];
    let mut ret_fids: Vec<i64> = vec![-1; max_fid.max(1)];
    for _ in 0..4 {
        let mut changed = false;
        for f in functions {
            let idx = (f.id.0 as usize).saturating_sub(1);
            if idx >= rets.len() {
                continue;
            }
            let mut joined: Option<u8> = None;
            let mut any = false;
            // The single `fid` every `FuncAddr` return denotes, when they all
            // agree — the closure's inner function.
            let mut ret_fid: Option<i64> = None;
            let mut ret_fid_conflict = false;
            for (bi, b) in f.blocks.as_slice().iter().enumerate() {
                for op in b.ops.as_slice() {
                    if let crate::Op::Return { value } = op {
                        any = true;
                        let k = return_kind_code(functions, shapes, &rets, f, bi, *value, 0);
                        joined = Some(join_ret(joined, k));
                        // A bare `FuncAddr` return, or a closure *cell* return
                        // (the factory hands back `[code, env]`): either names
                        // the function this one returns, so a call whose callee
                        // is this call's result can be resolved.
                        let rf = returned_func_fid(f, bi, *value)
                            .or_else(|| returned_closure_fid(f, bi, *value));
                        if let Some(fid) = rf {
                            match ret_fid {
                                None => ret_fid = Some(fid),
                                Some(p) if p == fid => {}
                                Some(_) => ret_fid_conflict = true,
                            }
                        }
                    }
                }
            }
            let k = if any {
                joined.unwrap_or(x86_64::PK_UNKNOWN)
            } else {
                x86_64::PK_UNKNOWN
            };
            if rets[idx] != k {
                rets[idx] = k;
                changed = true;
            }
            let rf = if ret_fid_conflict { -1 } else { ret_fid.unwrap_or(-1) };
            if ret_fids[idx] != rf {
                ret_fids[idx] = rf;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let shapes_out: Vec<JxPrintShape> = (0..names.len())
        .map(|i| JxPrintShape {
            names: names[i].clone(),
            ctor: ctors.get(i).cloned().flatten(),
        })
        .collect();
    x86_64::JxPrintTable {
        shapes: shapes_out,
        funcs,
        rets,
        ret_fids,
    }
}

/// The constructor name node's printer puts before a class instance's brace.
///
/// The lowering already knows it: `ShapeInfo::name` is the class's own name for
/// an instance shape, `"Object"` for an object literal, `$…` for an engine
/// shape (`$closure`, `$proxy`, `$descriptor`). A class *expression* that is
/// anonymous in the source (`const A = class { w = 2 }`) is the one gap: the
/// lowering binds it under a synthetic `$class<N>` and records no name, so
/// `ShapeInfo::name` is empty there. node answers that case by inference
/// (`SetFunctionName`: an anonymous class expression takes the name of the
/// variable it initialises), which `inferred_var_names` already computes for
/// the *function* print helper — the same traversal, the same `fid` space.
///
/// The shape reaches its constructor through the receiver parameter the class
/// lowering types with the shape (`("this", ShapeObject(sid))`, set from
/// `PendingFn::recv_shape`), so the name is looked up rather than guessed.
///
/// Every case that is not exactly attributable answers `None`, which the
/// renderer prints as the plain `{ … }` form: an engine or literal shape, a
/// shape with more than one anonymous receiver function, and a class
/// expression nothing names. A name is never inferred from the IR body — a
/// class constructor and an object-literal method are indistinguishable there
/// (`queue_method` serves both), and guessing would print `m { m: … }` for a
/// plain `{ m() {} }`.
fn shape_ctor_names(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    var_names: &std::collections::HashMap<u32, String>,
) -> Vec<Option<String>> {
    let max_shape = shapes.iter().map(|s| s.id.0).max().unwrap_or(0) as usize;
    let mut ctors: Vec<Option<String>> = vec![None; max_shape + 1];

    // `sid -> the one anonymous function whose receiver is `sid``, or `None`
    // when there is more than one (an ambiguous shape never names itself).
    let mut anon_ctor: std::collections::HashMap<u16, Option<u32>> =
        std::collections::HashMap::new();
    for f in functions {
        let Some((pname, crate::Type::ShapeObject(sid))) = f.params.first() else {
            continue;
        };
        if pname.as_str() != "this" || !(f.name.is_empty() || f.name == "<anonymous>") {
            continue;
        }
        let slot = anon_ctor.entry(*sid).or_insert(Some(f.id.0));
        if *slot != Some(f.id.0) {
            *slot = None;
        }
    }

    for s in shapes {
        let i = s.id.0 as usize;
        if i >= ctors.len() {
            continue;
        }
        ctors[i] = match s.name.as_str() {
            // An anonymous class expression: node's own inference, when the
            // traversal recovered it.
            "" => anon_ctor
                .get(&s.id.0)
                .copied()
                .flatten()
                .and_then(|fid| var_names.get(&fid).cloned())
                .filter(|n| !n.is_empty()),
            // The lowering's marker for an object literal, and every engine
            // shape. Neither is a class instance.
            "Object" => None,
            n if n.starts_with('$') => None,
            n => Some(n.to_string()),
        };
    }
    ctors
}

/// The `fid` a `Return` value denotes when it is a `FuncAddr`, else `None`.
fn returned_func_fid(f: &crate::Function, bi: usize, value: crate::VReg) -> Option<i64> {
    match resolve_def(f, bi, value, 0).map(|(_, o)| o) {
        Some(crate::Op::FuncAddr { fid }) => Some(fid.0 as i64),
        _ => None,
    }
}

/// The `fid` of the function a closure *cell* wraps, when `value` is the cell a
/// function returns. A cell is `[code, env]`; the `FuncAddr` stored at its
/// offset 8 is the wrapped function's code, so its `fid` is the answer. This is
/// what lets a call whose callee is a factory's *result* (`let f = mk(…); f()`)
/// be resolved: the cell is allocated inside the factory, so no `FuncAddr` is
/// visible at the call site — only the return table knows which function the
/// factory handed back.
fn returned_closure_fid(f: &crate::Function, bi: usize, value: crate::VReg) -> Option<i64> {
    // The return value must be the cell allocation itself, defined in this
    // block (the common shape: `return <the AllocObject>`).
    let (dbi, def) = resolve_def(f, bi, value, 0)?;
    if !matches!(def, crate::Op::AllocObject { .. }) || dbi != bi {
        return None;
    }
    for op in f.blocks[bi].ops.as_slice() {
        if let crate::Op::Store {
            object,
            offset: 8,
            value: sv,
            ..
        } = op
        {
            if *object == value {
                if let Some((_, crate::Op::FuncAddr { fid })) = resolve_def(f, bi, *sv, 0) {
                    return Some(fid.0 as i64);
                }
            }
        }
    }
    None
}

/// Resolve a call's callee `VReg` to the `FId` it denotes, following the shapes
/// a callee takes when the target is a closure. A direct `FuncAddr` answers
/// immediately; a closure is called through the code loaded out of its cell
/// (`load <cell>+8`), and the cell is either allocated inline (its `FuncAddr`
/// store is visible) or is itself a call result (the factory's return, resolved
/// through `returned_closure_fid`). This mirrors the backend's
/// `resolve_callee_fid` so the driver's Bool/Null rewrite sees a closure return
/// exactly as the backend's object/function routing does.
fn resolve_callee_fid_driver(
    functions: &[crate::Function],
    func: &crate::Function,
    bi: usize,
    callee: crate::VReg,
    depth: usize,
) -> Option<crate::FId> {
    if depth > KIND_DEPTH {
        return None;
    }
    if let Some((_, crate::Op::FuncAddr { fid })) = resolve_def(func, bi, callee, 0) {
        return Some(*fid);
    }
    let (dbi, def) = resolve_def(func, bi, callee, 0)?;
    match def {
        // The callee is the code loaded out of a closure cell (`load <cell>+8`).
        crate::Op::Load {
            object,
            offset: 8,
            ..
        } => {
            let (cbi, cdef) = resolve_def(func, dbi, *object, 0)?;
            match cdef {
                // An inline cell: the `FuncAddr` stored at its offset 8.
                crate::Op::AllocObject { .. } => {
                    for op in func.blocks[cbi].ops.as_slice() {
                        if let crate::Op::Store {
                            object: so,
                            offset: 8,
                            value,
                            ..
                        } = op
                        {
                            if *so == *object {
                                if let Some((_, crate::Op::FuncAddr { fid })) =
                                    resolve_def(func, cbi, *value, 0)
                                {
                                    return Some(*fid);
                                }
                            }
                        }
                    }
                    None
                }
                // A cell that is itself a call result — the value a factory
                // handed back (`let f = mk(…); f()`).
                crate::Op::Call { callee: inner, .. }
                | crate::Op::TailCall { callee: inner, .. } => {
                    returned_func_of_call(functions, func, cbi, *inner, depth)
                }
                _ => None,
            }
        }
        // The callee is itself a call result — the function a factory handed
        // back directly (`outer()()` where `outer` returns a bare function,
        // e.g. one that captures only a global and so needs no env cell). The
        // backend resolves this same shape through `ret_fids`.
        crate::Op::Call { callee: inner, .. } | crate::Op::TailCall { callee: inner, .. } => {
            returned_func_of_call(functions, func, dbi, *inner, depth)
        }
        _ => None,
    }
}

/// The `FId` of the function a call returns, for a callee that is itself a call
/// result. Resolves the producing call's callee, then the function that call
/// hands back — a bare `FuncAddr` (a function capturing only globals) or a
/// closure cell (`returned_closure_fid`). Mirrors how `build_print_table` fills
/// `ret_fids`, so the driver's Bool/Null/Undefined trace sees a
/// factory-returned closure exactly as the backend's object routing does.
fn returned_func_of_call(
    functions: &[crate::Function],
    func: &crate::Function,
    bi: usize,
    inner: crate::VReg,
    depth: usize,
) -> Option<crate::FId> {
    let inner_fid = resolve_callee_fid_driver(functions, func, bi, inner, depth + 1)?;
    let inner_fn = functions.get((inner_fid.0 as usize).checked_sub(1)?)?;
    for (rbi, rb) in inner_fn.blocks.as_slice().iter().enumerate() {
        for op in rb.ops.as_slice() {
            if let crate::Op::Return { value } = op {
                let rf = returned_func_fid(inner_fn, rbi, *value)
                    .or_else(|| returned_closure_fid(inner_fn, rbi, *value));
                if let Some(fid) = rf {
                    return Some(crate::FId(fid as u32));
                }
            }
        }
    }
    None
}

/// The rendering code a function's `Return` value denotes, for the return table.
/// A `FuncAddr` return is a function (`PK_FUNC`); otherwise the normal trace
/// applies, and a value that is a *parameter* is resolved from the function's
/// call sites (an identity function returns whatever it was handed).
#[allow(clippy::too_many_arguments)]
fn return_kind_code(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    rets: &[u8],
    f: &crate::Function,
    bi: usize,
    value: crate::VReg,
    depth: usize,
) -> u8 {
    if depth > KIND_DEPTH {
        return x86_64::PK_UNKNOWN;
    }
    // A function value returned directly.
    if returned_func_fid(f, bi, value).is_some() {
        return x86_64::PK_FUNC;
    }
    if let Some((k, _)) = traced_print(functions, shapes, rets, f, bi, value, depth) {
        return k;
    }
    // A parameter return: join the kinds of the matching argument at every call
    // site, so `function f(p){return p;}` called with objects reads as one.
    let b = &f.blocks[bi];
    if (value.0 as usize) < b.params.len() {
        let pi = value.0 as usize;
        let fid = f.id;
        let mut joined: Option<u8> = None;
        for cf in functions.iter() {
            for (cbi, cb) in cf.blocks.as_slice().iter().enumerate() {
                for op in cb.ops.as_slice() {
                    let (callee, args) = match op {
                        crate::Op::Call { callee, args } | crate::Op::TailCall { callee, args } => {
                            (*callee, args)
                        }
                        _ => continue,
                    };
                    let cfid = match resolve_def(cf, cbi, callee, 0).map(|(_, o)| o) {
                        Some(crate::Op::FuncAddr { fid }) => *fid,
                        _ => continue,
                    };
                    if cfid != fid {
                        continue;
                    }
                    if let Some(arg) = args.get(pi) {
                        let k = return_kind_code(functions, shapes, rets, cf, cbi, *arg, depth + 1);
                        joined = Some(join_ret(joined, k));
                    }
                }
            }
        }
        if joined.is_some() {
            return joined.unwrap_or(x86_64::PK_UNKNOWN);
        }
    }
    x86_64::PK_UNKNOWN
}

/// Join two return rendering codes the way the return table needs: an unknown
/// (untraceable) code is compatible with anything, and an object code absorbs
/// the small-integer-like scalars, whose runtime value the alignment check in
/// `jx_print_obj` already sorts out. Two genuinely different representations
/// (an object and a float, say) join to unknown.
fn join_ret(a: Option<u8>, k: u8) -> u8 {
    use x86_64::{PK_BOOL, PK_INT, PK_NULL, PK_OBJ, PK_UNDEF, PK_UNKNOWN};
    let small = |x: u8| matches!(x, PK_INT | PK_BOOL | PK_NULL | PK_UNDEF);
    match a {
        None => k,
        Some(p) if p == k => p,
        Some(PK_UNKNOWN) => k,
        Some(p) if k == PK_UNKNOWN => p,
        Some(PK_OBJ) if small(k) => PK_OBJ,
        Some(p) if small(p) && k == PK_OBJ => PK_OBJ,
        Some(_) => PK_UNKNOWN,
    }
}

/// The name node infers for an anonymous function expression stored in an
/// object field: the field's own name (`{f: function(){}}` names it `f`).
/// `None` for a function that is not stored in an object field — a variable
/// binding, an array element, or a function that already carries a name.
fn inferred_field_name(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    fid: crate::FId,
) -> Option<String> {
    for f in functions {
        for (bi, b) in f.blocks.as_slice().iter().enumerate() {
            for op in b.ops.as_slice() {
                let (object, offset, value) = match op {
                    crate::Op::Store {
                        object,
                        offset,
                        value,
                        ..
                    } => (*object, *offset, *value),
                    _ => continue,
                };
                let stored_fid = match resolve_def(f, bi, value, 0).map(|(_, o)| o) {
                    Some(crate::Op::FuncAddr { fid }) => *fid,
                    _ => continue,
                };
                if stored_fid != fid {
                    continue;
                }
                // Only an object field names its function; an array element
                // does not, and `static_shape_of` answers `None` for an array.
                let sid = match static_shape_of(functions, shapes, f, bi, object, 0) {
                    Some(s) => s,
                    None => continue,
                };
                let slot = (offset / 8).saturating_sub(1) as usize;
                let s = match shapes.iter().find(|s| s.id.0 == sid) {
                    Some(s) => s,
                    None => continue,
                };
                if let Some(name) = s.field_names.get(slot) {
                    return Some(name.clone());
                }
            }
        }
    }
    None
}

/// node names a function expression after the variable it initialises
/// (`let g = function(){}` prints `[Function: g]`; an arrow likewise), which
/// the lowering does not record — it names every expression `<anonymous>`.
/// Recover that name from the AST by replaying the lowerer's function-queue
/// order: within every scope (a function body or a block) `function`
/// declarations are hoisted first, then the statements are lowered in source
/// order, and each function's body is a fresh scope processed breadth-first.
/// The result maps the anonymous function's `FId` to its variable name.
///
/// A recorded name is only ever the *direct* initialiser of a `let`/`const`/
/// `var` declarator (the one syntactic position node infers a name from), so a
/// function passed as an argument or stored in a field stays anonymous. The
/// replay is reconciled against the SSA before use: if the anonymous-function
/// count or any recorded id disagrees with the compiled functions, the map is
/// emptied, so a function keeps its anonymous name rather than risk a wrong
/// one. `FId(1)` is `<main>`, so ids start at 2.
fn inferred_var_names(
    program: &frontend::Program,
    functions: &[crate::Function],
) -> HashMap<u32, String> {
    let mut fid: u32 = 2;
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut anon_count: u32 = 0;
    let mut queue: std::collections::VecDeque<Vec<frontend::Stmt>> =
        std::collections::VecDeque::new();
    queue.push_back(program.body.clone());
    while let Some(scope) = queue.pop_front() {
        walk_scope_for_funcs(&scope, &mut fid, &mut names, &mut anon_count, &mut queue);
    }
    // Reconcile with the SSA. The anonymous-function count must match exactly,
    // and every recorded id must name an anonymous function; a mismatch means
    // the replay diverged from the lowering, so no name is safe to apply.
    let is_anon = |f: &crate::Function| f.name.is_empty() || f.name == "<anonymous>";
    let ssa_anon = functions.iter().filter(|f| is_anon(f)).count() as u32;
    if anon_count != ssa_anon {
        return HashMap::new();
    }
    for &id in names.keys() {
        let ok = functions
            .get((id as usize).checked_sub(1).unwrap_or(usize::MAX))
            .map(is_anon)
            .unwrap_or(false);
        if !ok {
            return HashMap::new();
        }
    }
    names
}

/// Hoist-then-lower one scope (a function body or a block), matching the
/// lowerer: top-level `function` declarations are queued first, then the
/// statements are walked in source order (skipping the already-hoisted
/// declarations).
fn walk_scope_for_funcs(
    stmts: &[frontend::Stmt],
    fid: &mut u32,
    names: &mut HashMap<u32, String>,
    anon_count: &mut u32,
    queue: &mut std::collections::VecDeque<Vec<frontend::Stmt>>,
) {
    for s in stmts {
        if let frontend::Stmt::Function(f) = s {
            *fid += 1;
            queue.push_back(f.body.clone());
        }
    }
    for s in stmts {
        if matches!(s, frontend::Stmt::Function(_)) {
            continue; // counted in the hoist pass above
        }
        walk_stmt_for_funcs(s, fid, names, anon_count, queue);
    }
}

/// Walk one statement, counting every function expression/arrow in lowering
/// order and recording the variable name of a direct-initialiser anonymous
/// function. Function *bodies* are not descended into here — each is queued as
/// its own breadth-first scope.
#[allow(clippy::too_many_arguments)]
fn walk_stmt_for_funcs(
    s: &frontend::Stmt,
    fid: &mut u32,
    names: &mut HashMap<u32, String>,
    anon_count: &mut u32,
    queue: &mut std::collections::VecDeque<Vec<frontend::Stmt>>,
) {
    use frontend::{Expr, Stmt};
    match s {
        // A declaration nested in a branch (not a scope's top level) is queued
        // in place, exactly as the lowerer's `lower_stmt` does.
        Stmt::Function(f) => {
            *fid += 1;
            queue.push_back(f.body.clone());
        }
        Stmt::Block(stmts) => walk_scope_for_funcs(stmts, fid, names, anon_count, queue),
        Stmt::Expr(e) => walk_expr_for_funcs(e, None, fid, names, anon_count, queue),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                match &d.init {
                    Some(Expr::Function(fe)) => {
                        count_func_for_names(fe, Some(d.name.clone()), fid, names, anon_count, queue)
                    }
                    Some(e) => walk_expr_for_funcs(e, None, fid, names, anon_count, queue),
                    None => {}
                }
            }
        }
        Stmt::Return(Some(e)) => walk_expr_for_funcs(e, None, fid, names, anon_count, queue),
        Stmt::If { cond, then, else_ } => {
            walk_expr_for_funcs(cond, None, fid, names, anon_count, queue);
            walk_stmt_for_funcs(then, fid, names, anon_count, queue);
            if let Some(e) = else_ {
                walk_stmt_for_funcs(e, fid, names, anon_count, queue);
            }
        }
        Stmt::While { cond, body } => {
            walk_expr_for_funcs(cond, None, fid, names, anon_count, queue);
            walk_stmt_for_funcs(body, fid, names, anon_count, queue);
        }
        Stmt::DoWhile { body, cond } => {
            walk_stmt_for_funcs(body, fid, names, anon_count, queue);
            walk_expr_for_funcs(cond, None, fid, names, anon_count, queue);
        }
        Stmt::For { init, cond, update, body } => {
            walk_for_init_for_funcs(init, fid, names, anon_count, queue);
            if let Some(c) = cond {
                walk_expr_for_funcs(c, None, fid, names, anon_count, queue);
            }
            if let Some(u) = update {
                walk_expr_for_funcs(u, None, fid, names, anon_count, queue);
            }
            walk_stmt_for_funcs(body, fid, names, anon_count, queue);
        }
        Stmt::ForOf { iterable, body, .. } => {
            walk_expr_for_funcs(iterable, None, fid, names, anon_count, queue);
            walk_stmt_for_funcs(body, fid, names, anon_count, queue);
        }
        Stmt::ForIn { object, body, .. } => {
            walk_expr_for_funcs(object, None, fid, names, anon_count, queue);
            walk_stmt_for_funcs(body, fid, names, anon_count, queue);
        }
        Stmt::Switch { disc, cases } => {
            walk_expr_for_funcs(disc, None, fid, names, anon_count, queue);
            for c in cases {
                if let Some(t) = &c.test {
                    walk_expr_for_funcs(t, None, fid, names, anon_count, queue);
                }
                for st in &c.body {
                    walk_stmt_for_funcs(st, fid, names, anon_count, queue);
                }
            }
        }
        _ => {} // Break, Continue, Empty, Class, With, Return(None)
    }
}

/// Walk a C-style `for` init clause.
fn walk_for_init_for_funcs(
    init: &frontend::ForInit,
    fid: &mut u32,
    names: &mut HashMap<u32, String>,
    anon_count: &mut u32,
    queue: &mut std::collections::VecDeque<Vec<frontend::Stmt>>,
) {
    use frontend::{Expr, ForInit};
    match init {
        ForInit::None => {}
        ForInit::Expr(e) => walk_expr_for_funcs(e, None, fid, names, anon_count, queue),
        ForInit::Var { decls, .. } => {
            for d in decls {
                match &d.init {
                    Some(Expr::Function(fe)) => {
                        count_func_for_names(fe, None, fid, names, anon_count, queue)
                    }
                    Some(e) => walk_expr_for_funcs(e, None, fid, names, anon_count, queue),
                    None => {}
                }
            }
        }
    }
}

/// Walk one expression, counting every function expression/arrow it contains
/// (but not descending into a function's own body — that is a separate scope).
/// `var_name` is `Some` only for a function that is a declarator's direct
/// initialiser, the one position node infers a name from.
#[allow(clippy::too_many_arguments)]
fn walk_expr_for_funcs(
    e: &frontend::Expr,
    var_name: Option<String>,
    fid: &mut u32,
    names: &mut HashMap<u32, String>,
    anon_count: &mut u32,
    queue: &mut std::collections::VecDeque<Vec<frontend::Stmt>>,
) {
    use frontend::Expr;
    let none = || None;
    match e {
        Expr::Function(fe) => count_func_for_names(fe, var_name, fid, names, anon_count, queue),
        Expr::Binary { left, right, .. } => {
            walk_expr_for_funcs(left, none(), fid, names, anon_count, queue);
            walk_expr_for_funcs(right, none(), fid, names, anon_count, queue);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => {
            walk_expr_for_funcs(arg, none(), fid, names, anon_count, queue);
        }
        Expr::Assign { target, value, .. } => {
            walk_expr_for_funcs(target, none(), fid, names, anon_count, queue);
            walk_expr_for_funcs(value, none(), fid, names, anon_count, queue);
        }
        Expr::Ternary { cond, then, else_ } => {
            walk_expr_for_funcs(cond, none(), fid, names, anon_count, queue);
            walk_expr_for_funcs(then, none(), fid, names, anon_count, queue);
            walk_expr_for_funcs(else_, none(), fid, names, anon_count, queue);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            walk_expr_for_funcs(callee, none(), fid, names, anon_count, queue);
            for a in args {
                walk_expr_for_funcs(a, none(), fid, names, anon_count, queue);
            }
        }
        Expr::Member { obj, prop, computed } => {
            walk_expr_for_funcs(obj, none(), fid, names, anon_count, queue);
            if *computed {
                walk_expr_for_funcs(prop, none(), fid, names, anon_count, queue);
            }
        }
        Expr::Array(elems) => {
            for a in elems {
                walk_expr_for_funcs(a, none(), fid, names, anon_count, queue);
            }
        }
        Expr::Object(props) => {
            for p in props {
                if p.computed {
                    walk_expr_for_funcs(&p.key, none(), fid, names, anon_count, queue);
                }
                // A function-valued property is lowered as a *method* named
                // after the property (or the function's own name), so it is
                // never anonymous — count its id and queue its body, but record
                // no variable name and do not tally it as anonymous.
                if let Expr::Function(fe) = &p.value {
                    *fid += 1;
                    if let frontend::FunctionBody::Block(stmts) = &fe.body {
                        queue.push_back(stmts.clone());
                    }
                } else {
                    walk_expr_for_funcs(&p.value, none(), fid, names, anon_count, queue);
                }
            }
        }
        Expr::Lit(_) | Expr::Var(_) => {}
    }
}

/// Account for one function expression/arrow: assign it the next `FId`, record
/// its variable name when it is anonymous and bound directly to one, count it
/// as anonymous when it carries no name, and queue its body as a breadth-first
/// scope.
fn count_func_for_names(
    fe: &frontend::FunctionExpr,
    var_name: Option<String>,
    fid: &mut u32,
    names: &mut HashMap<u32, String>,
    anon_count: &mut u32,
    queue: &mut std::collections::VecDeque<Vec<frontend::Stmt>>,
) {
    let this_fid = *fid;
    *fid += 1;
    if fe.name.is_none() {
        *anon_count += 1;
        if let Some(name) = var_name {
            names.insert(this_fid, name);
        }
    }
    match &fe.body {
        frontend::FunctionBody::Block(stmts) => queue.push_back(stmts.clone()),
        frontend::FunctionBody::Expr(_) => {}
    }
}

/// The rendering code the print argument `value` denotes, traced through the
/// ops that produced it, plus — when the defining op is a `Load`/`LoadElem` the
/// lowering typed `JxValue` — the precise type to retype it with, so the
/// backend can see what the shape table already records.
///
/// A non-float field load and every `PackedObject` element load are typed
/// `JxValue` because one slot has to serve every representation; the shape
/// table (for a field) or the literal's element stores (for an element) still
/// carry the real type.
#[allow(clippy::too_many_arguments)]
fn traced_print(
    functions: &[crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    rets: &[u8],
    func: &crate::Function,
    bi: usize,
    value: crate::VReg,
    depth: usize,
) -> Option<(u8, Option<crate::Type>)> {
    use x86_64::{print_kind_of, PK_OBJ, PK_UNKNOWN};
    if depth > KIND_DEPTH {
        return None;
    }
    if let Some(t) = vreg_type(func, bi, value) {
        let k = print_kind_of(&t);
        if k != PK_UNKNOWN {
            return Some((k, None));
        }
    }
    let (dbi, def) = resolve_def(func, bi, value, 0)?;
    match def {
        crate::Op::Load { object, offset, .. } => {
            let sid = static_shape_of(functions, shapes, func, dbi, *object, depth)?;
            let slot = (offset / 8).saturating_sub(1) as usize;
            let s = shapes.iter().find(|s| s.id.0 == sid)?;
            // A field holding an object records the inner shape, which
            // `field_tys` cannot: the outer literal is typed before the inner
            // one is lowered, so `type_of` sees no shape with those names yet.
            if let Some(inner) = s.field_shapes.get(slot).cloned().flatten() {
                return Some((PK_OBJ, Some(crate::Type::ShapeObject(inner.0))));
            }
            let t = s.field_tys.get(slot).cloned().flatten()?;
            let k = print_kind_of(&t);
            if k == PK_UNKNOWN {
                None
            } else {
                Some((k, Some(t)))
            }
        }
        crate::Op::LoadElem { object, .. } => {
            let t = elem_ty_of_stores(func, dbi, *object)?;
            let k = print_kind_of(&t);
            if k == PK_UNKNOWN {
                None
            } else {
                Some((k, Some(t)))
            }
        }
        crate::Op::Call { callee, .. } | crate::Op::TailCall { callee, .. } => {
            let fid = match resolve_def(func, dbi, *callee, 0) {
                Some((_, crate::Op::FuncAddr { fid })) => fid.0 as usize,
                _ => return None,
            };
            let k = *rets.get(fid.saturating_sub(1))?;
            if k == PK_UNKNOWN {
                None
            } else {
                Some((k, None))
            }
        }
        crate::Op::AllocObject { .. } | crate::Op::AllocArray { .. } => Some((PK_OBJ, None)),
        _ => None,
    }
}

/// The type every element store into the array `object` denotes holds, when
/// they all agree on one object or array type. The element-kind word cannot
/// say — a string, a bool, `null`, an object and an integer all share
/// `PackedObject` — and a `LoadElem`'s own type is `JxValue` for one.
fn elem_ty_of_stores(
    func: &crate::Function,
    bi: usize,
    object: crate::VReg,
) -> Option<crate::Type> {
    let target = resolve_def(func, bi, object, 0)?;
    let mut joined: Option<crate::Type> = None;
    for (bj, block) in func.blocks.as_slice().iter().enumerate() {
        for op in block.ops.as_slice() {
            let (o, offset, value) = match op {
                crate::Op::Store {
                    object: o,
                    offset,
                    value,
                    ..
                } => (*o, *offset, *value),
                _ => continue,
            };
            if offset < 8 {
                continue;
            }
            let d = match resolve_def(func, bj, o, 0) {
                Some(d) => d,
                None => continue,
            };
            if d.0 != target.0 || !std::ptr::eq(d.1, target.1) {
                continue;
            }
            let t = vreg_type(func, bj, value)?;
            joined = Some(match joined {
                None => t,
                Some(p) => p.join(&t),
            });
        }
    }
    match joined {
        Some(crate::Type::ShapeObject(_)) | Some(crate::Type::ArrayObject(_)) => joined,
        _ => None,
    }
}

/// Retype the `Load`/`LoadElem` that defines an object- or array-typed `print`
/// argument, so the backend's static-type test recognises it. Only a
/// `JxValue`-typed load is touched, and only with a type the shape table or the
/// literal's element stores actually prove.
fn retype_object_prints(
    functions: &mut [crate::Function],
    shapes: &[crate::lower::ShapeInfo],
    rets: &[u8],
) {
    for i in 0..functions.len() {
        let mut edits: Vec<(usize, usize, crate::Type)> = Vec::new();
        for (bi, block) in functions[i].blocks.as_slice().iter().enumerate() {
            for (oi, op) in block.ops.as_slice().iter().enumerate() {
                if let crate::Op::Print { value } = op {
                    if let Some((x86_64::PK_OBJ, Some(t))) =
                        traced_print(functions, shapes, rets, &functions[i], bi, *value, 0)
                    {
                        edits.push((bi, oi, t));
                    }
                }
            }
        }
        for (bi, oi, t) in edits {
            let v = {
                let b = &functions[i].blocks[bi];
                match b.ops.as_slice().get(oi) {
                    Some(crate::Op::Print { value }) => Some(*value),
                    _ => None,
                }
            };
            let v = match v {
                Some(v) => v,
                None => continue,
            };
            // The defining op is not necessarily in this block: a bounds check
            // or a merge hands the value over as a block parameter, and the
            // `Load`/`LoadElem` that produced it lives wherever that came from.
            let (dbi, doi) = match resolve_def_at(&functions[i], bi, v, 0) {
                Some(x) => x,
                None => continue,
            };
            if let Some(op) = functions[i].blocks[dbi].ops.as_mut_slice().get_mut(doi) {
                match op {
                    crate::Op::Load { ty, .. } | crate::Op::LoadElem { ty, .. } => {
                        if *ty == crate::Type::JxValue {
                            *ty = t;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}
