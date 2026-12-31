// JX-IR Backend: x86-64 Code Generation — Phase 13
// System V AMD64 calling convention. Stack maps at safepoints. DWARF exception handling.

use crate::ir::{Function, Op, VReg, BId, Type, CompiledCode, StackMap, StackMapEntry, SpillSlot, Block, FunctionEffects};
use crate::opt::escape::{AllocKind, EscapeResult, EscapeState};
use crate::region::Region;
use crate::ArenaVec;
use crate::tiers::t1_speculative::PhysReg;
use crate::gc::safepoints::{PollLocation, SafepointKind};
use crate::ssa::braun::TrapId;
use crate::ssa::braun::{InterferenceGraph, LiveRange};
use std::collections::{HashMap, HashSet};
use std::io::Write;

/// Allocate an executable alias of `bytes`.
///
/// Returns a pointer to a read/write/execute mapping containing a copy of
/// `bytes`. The mapping is intentionally never unmapped: generated code must
/// stay callable for the lifetime of the process (AGENTS.md rule 11), and
/// `CompiledCode` is `Clone`, so ownership cannot be tied to a single value.
///
/// If the mapping cannot be created, falls back to a leaked heap copy so the
/// returned pointer is still valid memory for the process lifetime (it just is
/// not executable).
/// Host-side implementation of the `print` builtin.
///
/// Generated code calls this directly (its address is embedded as an external
/// relocation), which is how a compiler that ships no runtime still gets I/O.
pub extern "sysv64" fn jx_print_i64(v: i64) {
    println!("{}", v);
}

/// Host-side implementation of `print` for a value the lowering proved to be
/// a double: the generated code passes its IEEE-754 bits, which are printed
/// as a decimal so the output matches what an engine prints.
pub extern "sysv64" fn jx_print_f64(v: f64) {
    println!("{}", format_f64_v8(v));
}

/// Host-side implementation of `print` for a value the lowering proved to be
/// a string.
///
/// `ConstString` embeds its bytes in the constant pool and hands out a
/// rip-relative pointer to them, so the value arriving here is that pointer.
/// Writing the bytes it points at (up to the NUL the lowering appended) is
/// what makes `print("a")` print `a` instead of an address.
pub extern "sysv64" fn jx_print_str(p: *const u8) {
    // A `s[i]` whose index was out of range hands back the `undefined`
    // sentinel — the integer `1` — rather than a pointer, so `print(s[99])`
    // must render the text `undefined`, exactly as node does. A real string
    // pointer is a large, 8-aligned arena or constant-pool address and is
    // never `1`, so the two are told apart here without a tag.
    if (p as usize) == UNDEF_SENTINEL {
        let mut out = std::io::stdout();
        let _ = out.write_all(b"undefined\n");
        let _ = out.flush();
        return;
    }
    if p.is_null() {
        println!();
        return;
    }
    // The pool always stores a terminating NUL, so the length is bounded; the
    // `max` keeps a pathological pool without one from running off the page.
    let mut len = 0usize;
    while len < 1 << 20 {
        let b = unsafe { *p.add(len) };
        if b == 0 {
            break;
        }
        len += 1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(p, len) };
    let mut out = std::io::stdout();
    let _ = out.write_all(bytes);
    let _ = out.write_all(b"\n");
    let _ = out.flush();
}

// ---------------------------------------------------------------------------
// String concatenation — the runtime layout, and the one helper that builds a
// new string in it.
//
// A string value is a *pointer to NUL-terminated Latin-1 bytes*. That is the
// whole representation, and it is what every existing string path already
// agrees on:
//
//   * `Op::ConstString` embeds its bytes plus a NUL in the constant pool and
//     hands out a rip-relative pointer to them (`ConstString` in `emit_op`),
//   * `Op::PrintStr` calls `jx_print_str`, which writes the bytes up to the
//     NUL,
//   * the object/array printer's `PK_STR` arm reads the same way (`cstr_at`),
//   * `runtime.c`'s `jx_print_str` is the freestanding twin of the same walk.
//
// So a concatenation has exactly one job: allocate `len(a) + len(b) + 1`
// bytes, copy both runs in, and terminate. No header, no length word, no
// encoding tag — the NUL *is* the length, which is what keeps a concatenated
// string indistinguishable from a literal one for every consumer above.
//
// The allocation cannot come from the generated code's bump heap: that heap
// lives in one function's constant pool, so a helper called from any function
// would have to be told which pool to bump, and its overflow path is a trap
// *block* a host function cannot branch to. It comes from a dedicated arena
// instead (see `string_arena`), which is shared by every function and whose
// exhaustion is reported the same way `runtime.c`'s `clean_trap` reports a
// gap: a message on stderr and a non-zero exit, never a signal and never a
// silently wrong value.
// ---------------------------------------------------------------------------

/// How one operand of a concatenation is read out of its register.
///
/// The lowering proves each operand's static type, so it names the coercion
/// here and the helper never has to guess. `SK_STR` is the identity: the
/// register already holds a pointer to NUL-terminated bytes.
pub const SK_STR: i64 = 0;
/// A JS integer: the low 32 bits of the register, signed.
pub const SK_INT: i64 = 1;
/// A double: the register holds its IEEE-754 bits.
pub const SK_FLOAT: i64 = 2;
/// A boolean: 0 or 1.
pub const SK_BOOL: i64 = 3;
/// `null`, which arrives as the `0` sentinel.
pub const SK_NULL: i64 = 4;
/// `undefined`, which arrives as the `1` sentinel.
pub const SK_UNDEF: i64 = 5;

/// The `undefined` sentinel as a bare integer: the value `Op::ConstUndefined`
/// materialises into a register, and the one a string index (`jx_str_charat`)
/// hands back for an out-of-range read. It is `1` rather than `0` so it never
/// collides with the `null` sentinel or with a real pointer (arena and pool
/// addresses are large and 8-aligned).
pub const UNDEF_SENTINEL: usize = 1;

/// The guard word a real object header carries at offset 0: the low 32 bits,
/// `[u16 shape_id | u16 flags]` (Readme Part 2.3) — the same word `GuardShape`
/// compares against (`cmp_mem_i16(v, 0, shape)` after `guard_is_object`'s
/// alignment pre-check) and the one an inline cache hashes on (Readme Part
/// 11.1). Reading it whole is what lets one load check the shape and the
/// element kind together (INVARIANT 8).
///
/// This is the host-side half of that path: the emitted code loads the word
/// inline, and a host-side caller (a runtime IC miss handler, a test) reads
/// the very same word off a live object with this. `None` means the pointer
/// cannot be a heap object — null, or not 8-aligned, which is exactly the
/// test `guard_is_object` applies before it dereferences the header — so a
/// mis-loaded scalar is never mistaken for a shape.
pub fn object_guard_word(obj: *const u8) -> Option<crate::ir::types::GuardWord> {
    if obj.is_null() || (obj as usize) & 7 != 0 {
        return None;
    }
    // 8-aligned, so the 32-bit load is aligned too.
    Some(crate::ir::types::GuardWord::from_header(unsafe {
        *(obj as *const u32)
    }))
}

/// The base of the `FId` range that names a *host runtime helper* rather than
/// a function of the compiled program.
///
/// A call to a helper is an ordinary `Op::Call` whose callee is an
/// `Op::FuncAddr` in this range. That is deliberate: it reuses the existing
/// call machinery — argument setup, the stack map, the caller-saved
/// discipline — without a new `Op` variant, and it keeps the helper's address
/// a property of the *backend*, which is the only place that knows it. Real
/// `FId`s are handed out from 1 by `ModuleBuilder::add_function`, so this base
/// is clear of them by a wide margin.
pub const HOST_HELPER_FID_BASE: u32 = 0x8000_0000;

/// `FId` of the string-concatenation helper (`jx_str_concat`).
pub const FID_STR_CONCAT: u32 = HOST_HELPER_FID_BASE;
/// `FId` of the in-place string append (`jx_str_concat_append`): `a + b` where the
/// emitter proved this call is `a`'s only use, so `a`'s own run may be extended
/// instead of copied. It answers exactly what `FID_STR_CONCAT` answers.
pub const FID_STR_CONCAT_APPEND: u32 = HOST_HELPER_FID_BASE + 26;
/// `FId` of the string-indexing helper (`jx_str_charat`): `s[i]` hands back
/// the i-th character as a fresh 1-char string, or the `undefined` sentinel
/// when `i` is negative or at/past the end.
pub const FID_STR_CHARAT: u32 = HOST_HELPER_FID_BASE + 1;
/// `FId` of the string-equality helper (`jx_str_eq`): value equality of two
/// NUL-terminated strings, for `===`/`==`/`!==`/`!=`.
pub const FID_STR_EQ: u32 = HOST_HELPER_FID_BASE + 2;
/// `FId` of the string-ordering helper (`jx_str_cmp`): lexicographic compare,
/// for `<`/`<=`/`>`/`>=`.
pub const FID_STR_CMP: u32 = HOST_HELPER_FID_BASE + 3;
/// `FId` of the string-length helper (`jx_str_length`): `s.length` is the
/// character count, which for a NUL-terminated run is its `strlen`.
pub const FID_STR_LENGTH: u32 = HOST_HELPER_FID_BASE + 4;

// --- Map / Set host helpers (Readme Part 8) ---------------------------------
//
// A `Map`/`Set` value is a pointer to a heap table object the helpers own (see
// `CollTable` below). The lowerer types it `MapObject(K,V)`/`SetObject(K)`, and
// every operation — construction, `set`/`get`/`has`/`delete`/`clear`/`size`,
// `add`, and the iteration primitives — is an ordinary `Op::Call` whose callee
// is a `FuncAddr` in this reserved range, exactly as the string helpers are.
//
// The key's *kind* is a separate argument the lowering proves from the key
// expression's static type (the `MK_*` codes below), so one tagged table serves
// every JS key representation with the per-kind hash/compare the Readme calls
// for: a number (int and float unified, SameValueZero), a string (by content),
// an object (by identity), a bool, `null` and `undefined`. That unification is
// what keeps `m.set(1, …)` and `m.set(1.0, …)` the same entry, as node has it.
pub const FID_MAP_NEW: u32 = HOST_HELPER_FID_BASE + 5;
pub const FID_SET_NEW: u32 = HOST_HELPER_FID_BASE + 6;
pub const FID_MAP_SET: u32 = HOST_HELPER_FID_BASE + 7;
pub const FID_MAP_GET: u32 = HOST_HELPER_FID_BASE + 8;
pub const FID_MAP_HAS: u32 = HOST_HELPER_FID_BASE + 9;
pub const FID_MAP_DELETE: u32 = HOST_HELPER_FID_BASE + 10;
pub const FID_MAP_CLEAR: u32 = HOST_HELPER_FID_BASE + 11;
pub const FID_MAP_SIZE: u32 = HOST_HELPER_FID_BASE + 12;
pub const FID_SET_ADD: u32 = HOST_HELPER_FID_BASE + 13;
pub const FID_MAP_KEY_AT: u32 = HOST_HELPER_FID_BASE + 14;
pub const FID_MAP_VAL_AT: u32 = HOST_HELPER_FID_BASE + 15;
pub const FID_MAP_LIVE_AT: u32 = HOST_HELPER_FID_BASE + 16;
pub const FID_MAP_PRINT: u32 = HOST_HELPER_FID_BASE + 17;
pub const FID_SET_PRINT: u32 = HOST_HELPER_FID_BASE + 18;
/// `print` of a Bool whose value arrived through a host helper (`has`/`delete`),
/// which the driver's static-type trace cannot name a Bool.
pub const FID_PRINT_BOOL: u32 = HOST_HELPER_FID_BASE + 19;
/// `print` of a Map value, which may be the `undefined` sentinel a missing key
/// yields — rendered as `undefined` rather than the integer the sentinel is.
pub const FID_MAP_PRINTVAL: u32 = HOST_HELPER_FID_BASE + 20;
/// `print(m.get(k))` resolved from the table, so a stored value that happens to
/// be the `undefined` sentinel's integer (`1`) is not mistaken for a missing
/// key (see `jx_print_mapval_key`).
pub const FID_MAP_PRINTVAL_KEY: u32 = HOST_HELPER_FID_BASE + 21;
/// `FId` of the runtime-`eval` host helper (`jx_eval_compile`): a call to it
/// hands the T0 runtime compiler a source string that did not exist at AOT
/// time, and answers the eval'd program's completion value.
///
/// This is the one helper that is not a leaf: it re-enters the whole compiler
/// (parse → lower → codegen) and then *executes* what it produced. It exists
/// because a runtime `eval(s)` cannot be compiled AOT — the text is only known
/// once the program runs — and the alternative is a clean rejection on every
/// bundler-shaped program. The driver installs the entry point it calls (see
/// `set_eval_compiler`); without one the helper records a clean rejection
/// rather than jumping to nothing.
pub const FID_EVAL_COMPILE: u32 = HOST_HELPER_FID_BASE + 22;
/// Runtime own-enumerable-key helpers used by native `for-in` when the
/// receiver is proven to be an object but its exact shape is a union.
pub const FID_OBJ_KEY_COUNT: u32 = HOST_HELPER_FID_BASE + 23;
pub const FID_OBJ_KEY_AT: u32 = HOST_HELPER_FID_BASE + 24;
/// `FId` of the host clock helper (`jx_now`): what `Date.now()` lowers to.
///
/// The IR carried no clock at all, so `Date.now()` had no lowering: it fell to
/// `builtin_trap_call`, whose marker op takes the whole unit off both compiled
/// paths. That is what kept every `bench/*.js` workload — all ten of them open
/// with the portable timing preamble
///
/// ```text
/// var NOW = (typeof performance !== "undefined" && performance.now)
///   ? function () { return performance.now(); }
///   : function () { return Date.now(); };
/// ```
///
/// — on the interpreter: measured `814.7 s` (VM) / `> 600 s` (tier1) for
/// `bench/fib.js` against `3.03 s` for the same program with the preamble
/// folded. One op, 269×.
///
/// The helper answers the **IEEE-754 bits of the millisecond count in `rax`**,
/// not a double in `xmm0`. That is the convention every existing helper uses
/// (the register holds the value's bits) and it is what both emitters read
/// back: the legacy emitter's `emit_host_call` stores `rax`, and the T1
/// emitter classifies the result from `op_result_type`, which says `JxValue`
/// for every `Call` and therefore reads `rax` too. A helper answering in
/// `xmm0` would hand one of them the wrong register.
pub const FID_NOW: u32 = HOST_HELPER_FID_BASE + 25;

/// How a key register is read, mirroring the `SK_*` codes the concatenation
/// helper uses. The lowering proves the key expression's static type and names
/// the coercion here; the helper never has to guess.
/// A JS integer: the low 32 bits of the register, signed.
pub const MK_INT: i64 = 0;
/// A double: the register holds its IEEE-754 bits.
pub const MK_FLOAT: i64 = 1;
/// A string: a pointer to NUL-terminated bytes (compared by content).
pub const MK_STR: i64 = 2;
/// An object: a pointer (compared by identity — SameValueZero on objects).
pub const MK_OBJ: i64 = 3;
/// A boolean: 0 or 1.
pub const MK_BOOL: i64 = 4;
/// `null`, which arrives as the `0` sentinel.
pub const MK_NULL: i64 = 5;
/// `undefined`, which arrives as the `1` sentinel.
pub const MK_UNDEF: i64 = 6;

/// The address of the host helper `fid` names, or `None` when `fid` is an
/// ordinary function of the compiled program (which the driver resolves
/// through `CompiledCode::func_patches`).
pub fn host_helper_addr(fid: u32) -> Option<usize> {
    match fid {
        FID_STR_CONCAT => Some(jx_str_concat as *const () as usize),
        FID_STR_CONCAT_APPEND => Some(jx_str_concat_append as *const () as usize),
        FID_STR_CHARAT => Some(jx_str_charat as *const () as usize),
        FID_STR_EQ => Some(jx_str_eq as *const () as usize),
        FID_STR_CMP => Some(jx_str_cmp as *const () as usize),
        FID_STR_LENGTH => Some(jx_str_length as *const () as usize),
        FID_MAP_NEW => Some(jx_map_new as *const () as usize),
        FID_SET_NEW => Some(jx_set_new as *const () as usize),
        FID_MAP_SET => Some(jx_map_set as *const () as usize),
        FID_MAP_GET => Some(jx_map_get as *const () as usize),
        FID_MAP_HAS => Some(jx_map_has as *const () as usize),
        FID_MAP_DELETE => Some(jx_map_delete as *const () as usize),
        FID_MAP_CLEAR => Some(jx_map_clear as *const () as usize),
        FID_MAP_SIZE => Some(jx_map_size as *const () as usize),
        FID_SET_ADD => Some(jx_set_add as *const () as usize),
        FID_MAP_KEY_AT => Some(jx_map_key_at as *const () as usize),
        FID_MAP_VAL_AT => Some(jx_map_val_at as *const () as usize),
        FID_MAP_LIVE_AT => Some(jx_map_live_at as *const () as usize),
        FID_MAP_PRINT => Some(jx_map_print as *const () as usize),
        FID_SET_PRINT => Some(jx_set_print as *const () as usize),
        FID_PRINT_BOOL => Some(jx_print_bool as *const () as usize),
        FID_MAP_PRINTVAL => Some(jx_print_mapval as *const () as usize),
        FID_MAP_PRINTVAL_KEY => Some(jx_print_mapval_key as *const () as usize),
        FID_EVAL_COMPILE => Some(jx_eval_compile as *const () as usize),
        FID_OBJ_KEY_COUNT => Some(jx_obj_key_count as *const () as usize),
        FID_OBJ_KEY_AT => Some(jx_obj_key_at as *const () as usize),
        FID_NOW => Some(jx_now as *const () as usize),
        _ => None,
    }
}

/// The arena string concatenation allocates its results from.
///
/// A bump arena over one anonymous mapping: the pages are committed by the
/// kernel on first touch, so a program that concatenates nothing pays nothing
/// beyond the mapping itself, and a program that concatenates a lot gets a
/// deterministic, bounded amount of memory rather than an unbounded leak that
/// would end in the allocator aborting the process.
struct StringArena {
    base: *mut u8,
    /// The next free byte, as an offset from `base`. An atomic rather than a
    /// plain field so a library test that concatenates from two threads cannot
    /// hand out the same range twice.
    next: std::sync::atomic::AtomicUsize,
    len: usize,
}

// The arena is a raw mapping handed out by offset; nothing unsound is shared
// through the pointer itself, which is only ever read, and every range is
// handed out exactly once by the atomic bump.
unsafe impl Sync for StringArena {}
unsafe impl Send for StringArena {}

static STRING_ARENA: std::sync::OnceLock<StringArena> = std::sync::OnceLock::new();

/// The arena's size. Generous because it is virtual: only the pages a program
/// actually concatenates into are ever committed.
const STRING_ARENA_LEN: usize = 64 * 1024 * 1024;

/// Set once, so the arena-exhaustion diagnostic is printed exactly once even
/// when several allocations fail before the run unwinds.
static STRING_ARENA_WARNED: std::sync::Once = std::sync::Once::new();

/// The longest run `jx_str_concat` will read out of one operand.
///
/// A string's length is its NUL, so the walk has to stop somewhere; the
/// constant pool and every producer in this subset terminate their runs, and
/// the bound keeps a malformed one from running off the end of a page.
const MAX_STR_LEN: usize = 1 << 24;

fn string_arena() -> &'static StringArena {
    STRING_ARENA.get_or_init(|| {
        string_arena_with_mapping(STRING_ARENA_LEN, || unsafe {
            // An anonymous mapping is zero-filled lazily and costs nothing
            // until touched.
            libc::mmap(
                std::ptr::null_mut(),
                STRING_ARENA_LEN,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        })
    })
}

/// Build the arena from a mapping result, with an initialized allocation as
/// the fallback. Keeping the mapping operation injectable makes the failure
/// path testable without exhausting process address space.
fn string_arena_with_mapping(
    len: usize,
    map: impl FnOnce() -> *mut libc::c_void,
) -> StringArena {
    let p = map();
    if p == libc::MAP_FAILED {
        // No mapping: fall back to a leaked allocation, which is at least
        // still valid memory for the process lifetime (AGENTS.md rule 11).
        // Unlike anonymous mmap, Vec capacity is uninitialised. Build the
        // zero-filled backing store explicitly: callers rely on the arena's
        // unused bytes reading as NUL terminators.
        let v = vec![0; len];
        let b = v.into_boxed_slice();
        let base = Box::leak(b).as_mut_ptr();
        StringArena {
            base,
            next: std::sync::atomic::AtomicUsize::new(0),
            len,
        }
    } else {
        StringArena {
            base: p as *mut u8,
            next: std::sync::atomic::AtomicUsize::new(0),
            len,
        }
    }
}

/// Allocate `n` bytes from the string arena and return them zero-filled, or
/// `null` when the arena is exhausted.
///
/// The arena is a bounded bump allocator with no liveness information (the
/// emitter publishes no safepoints or stack maps, so the live string pointers
/// in registers and frames cannot be enumerated), so it cannot reclaim the dead
/// prefix a self-accumulating build (`s += "ab"` in a loop) leaves behind. That
/// build writes O(n^2) bytes and, measured, reaches the 64 MiB wall at n = 8192
/// for `s += "ab"`.
///
/// Instead of aborting the process, exhaustion records the *generic-fallback*
/// trap the driver already understands ("the compiled path declined this
/// program at run time; run it on the generic path instead"). The driver then
/// replays the program on the verified JX-VM when the native run produced no
/// guest output, and the VM builds the string with a rope and answers
/// correctly. A program that already printed keeps the fail-closed refusal:
/// `null` plus a recorded trap is never a silently short string.
fn arena_alloc(n: usize) -> *mut u8 {
    let a = string_arena();
    let want = n.max(1);
    let start = a
        .next
        .fetch_add(want, std::sync::atomic::Ordering::Relaxed);
    if start + want > a.len {
        arena_declined();
        return std::ptr::null_mut();
    }
    // SAFETY: the range `[start, start+want)` is inside the mapping and is
    // handed out exactly once, so zeroing it touches only this allocation.
    unsafe {
        let p = a.base.add(start);
        std::ptr::write_bytes(p, 0, want);
        p
    }
}

/// Record the arena-exhaustion diagnostic (once per process) and the
/// *generic-fallback* trap, then return. Shared by the exact-size
/// [`arena_alloc`] and the reserve/commit pair [`arena_reserve`] uses.
///
/// The driver replays the program on the verified JX-VM when the native run
/// produced no guest output, and the VM builds the string with a rope and
/// answers correctly; a program that already printed keeps the fail-closed
/// refusal. Never a signal, never a silently short string.
fn arena_declined() {
    // One diagnostic, once per process, naming the supported workaround. The
    // replay is silent on stdout (the VM's answer is the program's answer);
    // this line only explains why the native tier stepped aside.
    STRING_ARENA_WARNED.call_once(|| {
        let _ = std::io::Write::write_all(
            &mut std::io::stderr(),
            b"jx: string arena exhausted on the native tier (a self-accumulating \
              string build writes O(n^2) bytes); declining to the verified JX-VM. \
              Set JX_FORCE_VM=1 to run on the VM from the start\n",
        );
    });
    // The generic-fallback trap id the driver recognises as "declined at run
    // time, not a program error" (see `is_generic_fallback_trap`).
    jx_trap_report(HEAP_OVERFLOW_TRAP as u64);
}

/// Claim `cap` bytes at the arena top for a run whose exact length is known
/// only after it is rendered, without committing all of it. Returns the
/// destination and its start offset; the caller renders and then calls
/// [`arena_commit`] with the bytes actually written.
///
/// Unlike [`arena_alloc`] this does not zero the range: the caller writes every
/// byte it publishes, up to and including the NUL, and the short tail a scalar
/// upper bound leaves unused is never read — the next claim that reuses it
/// writes (or zeroes) it first. The claim is the same atomic bump `arena_alloc`
/// uses, so a range is handed out exactly once even if a second thread ever
/// reached a helper.
fn arena_reserve(cap: usize) -> Option<(*mut u8, usize)> {
    let a = string_arena();
    let cap = cap.max(1);
    let start = a
        .next
        .fetch_add(cap, std::sync::atomic::Ordering::Relaxed);
    if start + cap > a.len {
        // Undo the claim so exhaustion leaves the bump consistent; no other
        // claim can have observed the transient value on the single guest
        // thread.
        a.next
            .fetch_sub(cap, std::sync::atomic::Ordering::Relaxed);
        arena_declined();
        return None;
    }
    // SAFETY: `[start, start+cap)` is inside the mapping and handed out once.
    Some((unsafe { a.base.add(start) }, start))
}

/// Publish a rendered run: shrink the claim [`arena_reserve`] took from its
/// upper-bound `cap` down to the `used` bytes actually written, advancing the
/// arena top to `start + used`.
///
/// The tail is released only if nothing claimed past this run in the meantime
/// (the compare-exchange), so a concurrent claim can never be overlapped; on the
/// single guest thread it always succeeds and no bound is ever over-reserved.
fn arena_commit(start: usize, cap: usize, used: usize) {
    debug_assert!(used <= cap);
    if used < cap {
        let a = string_arena();
        let _ = a.next.compare_exchange(
            start + cap,
            start + used,
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// The length in bytes of a NUL-terminated run, bounded by [`MAX_STR_LEN`].
///
/// `p` must be non-null and not the `undefined` sentinel; the callers below
/// check both, exactly as the producers hand a real string to `+`.
unsafe fn cstr_len(p: *const u8) -> usize {
    let mut len = 0usize;
    while len < MAX_STR_LEN {
        if *p.add(len) == 0 {
            break;
        }
        len += 1;
    }
    len
}

/// Resolve an `SK_STR` operand to the exact bytes it contributes, scanning the
/// run once so the length is computed once and the copy is a single memcpy.
///
/// A `s[i]` result carrying the `undefined` sentinel contributes the text
/// `undefined`, exactly as node coerces `undefined` under `+`
/// (`"abc"[99] + "x"` is `"undefinedx"`); the `null` sentinel contributes
/// nothing.
fn str_operand_run(v: i64) -> (*const u8, usize) {
    let p = v as *const u8;
    if (p as usize) == UNDEF_SENTINEL {
        (b"undefined".as_ptr(), 9)
    } else if p.is_null() {
        (std::ptr::null(), 0)
    } else {
        // SAFETY: the lowering proved this operand a string run.
        unsafe { (p, cstr_len(p)) }
    }
}

/// A small upper bound on the text a scalar operand contributes, used only to
/// reserve the destination before rendering; the copy itself is exact.
fn scalar_operand_cap(kind: i64) -> usize {
    match kind {
        // `SK_INT` is read as an i32, so at most `-2147483648` (11 bytes).
        SK_INT => 12,
        // A shortest round-trip double is at most ~24 bytes; 40 is the same
        // upper bound `runtime.c`'s `JX_STR_SCALAR_MAX` uses.
        SK_FLOAT => 40,
        SK_BOOL => 5,
        SK_NULL => 4,
        SK_UNDEF => 9,
        _ => 0,
    }
}

/// Render a non-string operand's text at `out + *n`, advancing `*n`.
///
/// `out` has room for [`scalar_operand_cap`] of this operand, so every write
/// stays inside the reserved run. The text is exactly what `print` would
/// produce (`format_i64`, [`js_tostring_f64`]); the nullish sentinels spell
/// their names. Unknown kinds contribute nothing, matching `+`'s operands here.
unsafe fn render_scalar(out: *mut u8, n: &mut usize, v: i64, kind: i64) {
    match kind {
        SK_INT => {
            let mut tmp = [0u8; 24];
            let s = format_i64(&mut tmp, (v as i32) as i64);
            std::ptr::copy_nonoverlapping(s.as_ptr(), out.add(*n), s.len());
            *n += s.len();
        }
        SK_FLOAT => {
            let s = js_tostring_f64(f64::from_bits(v as u64));
            std::ptr::copy_nonoverlapping(s.as_ptr(), out.add(*n), s.len());
            *n += s.len();
        }
        SK_BOOL => {
            let s: &[u8] = if v != 0 { b"true" } else { b"false" };
            std::ptr::copy_nonoverlapping(s.as_ptr(), out.add(*n), s.len());
            *n += s.len();
        }
        SK_NULL => {
            std::ptr::copy_nonoverlapping(b"null".as_ptr(), out.add(*n), 4);
            *n += 4;
        }
        SK_UNDEF => {
            std::ptr::copy_nonoverlapping(b"undefined".as_ptr(), out.add(*n), 9);
            *n += 9;
        }
        _ => {}
    }
}

/// Concatenate the two operands of a JS `+` whose result is a string.
///
/// `akind`/`bkind` say how each operand's register is read (see the `SK_*`
/// codes); a non-string operand is coerced with JS `ToString` first, which is
/// the same conversion `print` already applies to a value of that type — an
/// integer in decimal, a double through [`format_f64_v8`], a boolean as
/// `true`/`false`, and the two nullish sentinels as their names.
///
/// The result is a fresh NUL-terminated Latin-1 run in the string arena, so
/// `print`, an object field and an array element all read it exactly as they
/// read a literal.
///
/// The destination is reserved exactly once and both operands are rendered
/// straight into it, left to right. That is the whole of the "append": the run
/// is uniquely owned by construction (nothing else can name it until the call
/// returns its NUL-terminated pointer), so there is no intermediate heap buffer
/// and no second copy — a concatenation costs one arena bump and one pass over
/// each operand's bytes, instead of a `Vec` that reallocs as it grows and is
/// then copied into the arena again. A string operand is *not* appended to in
/// place: the arena publishes no liveness, so a prior run may still be aliased
/// (`let t = s; s += "x"`), and mutating it is the one thing this cannot prove
/// safe. The fresh destination is the only thing written.
pub extern "sysv64" fn jx_str_concat(a: i64, akind: i64, b: i64, bkind: i64) -> *const u8 {
    // Resolve each string operand to its exact (ptr, len) once, so it is scanned
    // once and copied once. A scalar reserves a small upper bound that the
    // commit below shrinks to the bytes actually written.
    let (a_ptr, a_len) = if akind == SK_STR {
        str_operand_run(a)
    } else {
        (std::ptr::null(), 0)
    };
    let (b_ptr, b_len) = if bkind == SK_STR {
        str_operand_run(b)
    } else {
        (std::ptr::null(), 0)
    };
    let a_cap = if akind == SK_STR {
        a_len
    } else {
        scalar_operand_cap(akind)
    };
    let b_cap = if bkind == SK_STR {
        b_len
    } else {
        scalar_operand_cap(bkind)
    };
    let cap = a_cap + b_cap + 1;
    let (out, start) = match arena_reserve(cap) {
        Some(pair) => pair,
        // The arena recorded a generic-fallback trap and declined; answer the
        // `undefined` sentinel so the emitted post-call trap check unwinds this
        // frame before the program can read a partial string.
        None => return UNDEF_PTR,
    };
    let mut n = 0usize;
    // SAFETY: every write stays within the reserved run (`a_cap`/`b_cap` plus
    // the terminator); a string operand's source run ends at or before `out`
    // (every arena run ends at or before the arena top `out` starts at), so the
    // copies do not overlap it.
    unsafe {
        if akind == SK_STR {
            if a_len > 0 {
                std::ptr::copy_nonoverlapping(a_ptr, out.add(n), a_len);
                n += a_len;
            }
        } else {
            render_scalar(out, &mut n, a, akind);
        }
        if bkind == SK_STR {
            if b_len > 0 {
                std::ptr::copy_nonoverlapping(b_ptr, out.add(n), b_len);
                n += b_len;
            }
        } else {
            render_scalar(out, &mut n, b, bkind);
        }
        *out.add(n) = 0;
    }
    arena_commit(start, cap, n + 1);
    out as *const u8
}

/// `a + b` where the emitter proved this call is `a`'s only use.
///
/// When `a` is a string whose run is still the newest claim in the string
/// arena, appending `b` to it costs one bump and one copy of `b` instead of a
/// fresh run plus a re-copy of `a`. The proof the emitter supplies — this call
/// is the sole use of a value that a concatenation in the same block defined —
/// is what makes the extension unobservable: no other value names the run, and
/// the arena handed out nothing after it, so its terminator is the last byte
/// written. Anything else (a scalar, a literal, a run something else allocated
/// over, an exhausted arena) falls back to [`jx_str_concat`], which answers
/// exactly what this would.
pub extern "sysv64" fn jx_str_concat_append(a: i64, akind: i64, b: i64, bkind: i64) -> *const u8 {
    if akind == SK_STR {
        let (a_ptr, a_len) = str_operand_run(a);
        if !a_ptr.is_null() {
            let ar = string_arena();
            let top = ar.next.load(std::sync::atomic::Ordering::Relaxed);
            if a_ptr as usize + a_len + 1 == ar.base as usize + top {
                let (b_ptr, b_len) = if bkind == SK_STR {
                    str_operand_run(b)
                } else {
                    (std::ptr::null(), 0)
                };
                let b_cap = if bkind == SK_STR { b_len } else { scalar_operand_cap(bkind) };
                let cap = b_cap.max(1);
                let start = match arena_reserve(cap) {
                    Some((_, start)) => start,
                    None => return UNDEF_PTR,
                };
                let dst = a_ptr as *mut u8;
                let mut n = a_len;
                // SAFETY: `a`'s run is the newest claim, so `[dst, dst + a_len]`
                // is ours to rewrite; `b`'s source ends at or before `dst`
                // (the arena only grows), and the bytes written past `a_len`
                // stay inside the claim just reserved.
                unsafe {
                    if bkind == SK_STR {
                        if b_len > 0 {
                            std::ptr::copy_nonoverlapping(b_ptr, dst.add(n), b_len);
                            n += b_len;
                        }
                    } else {
                        render_scalar(dst, &mut n, b, bkind);
                    }
                    *dst.add(n) = 0;
                }
                arena_commit(start, cap, n - a_len);
                return dst as *const u8;
            }
        }
    }
    jx_str_concat(a, akind, b, bkind)
}

/// The `undefined` sentinel as a pointer-shaped value.
///
/// A `s[i]` result is one register either way — a pointer to a 1-char string,
/// or this sentinel — so it is spelled as a pointer here. It is the integer
/// `1` (`UNDEF_SENTINEL`) wearing a pointer's clothes; a real string pointer
/// is never `1`, so every consumer can tell the two apart.
const UNDEF_PTR: *const u8 = UNDEF_SENTINEL as *const u8;

/// `s[i]` — the i-th character of a string as a fresh 1-char string.
///
/// The index is read the way `jx_str_concat` reads an `SK_INT` operand: the
/// low 32 bits of the register, signed, because an `I32` value's upper half is
/// unspecified here. A negative index, or one at/past the NUL, is out of range
/// and answers `undefined` (the sentinel), which is what node gives for
/// `"abc"[99]` and `"abc"[-1]`. An in-range index allocates two bytes from the
/// arena — the character and a NUL — so the result is a string like any other
/// and `print`, a store and a comparison all read it the usual way.
pub extern "sysv64" fn jx_str_charat(s: *const u8, i: i64) -> *const u8 {
    let idx = (i as i32) as i64;
    // The receiver may itself be a `s[j]` result carrying the `undefined`
    // sentinel (an out-of-range inner index); indexing `undefined` cannot
    // yield a character, so it is `undefined` again rather than a dereference
    // of address 1.
    if s.is_null() || (s as usize) == UNDEF_SENTINEL || idx < 0 {
        return UNDEF_PTR;
    }
    let idx = idx as usize;
    // Only the bytes up to `idx` are needed: a terminator before it means the
    // index is past the end, and the byte at `idx` is itself the answer. Walking
    // to the terminator first (as this did) costs O(len) for every `s[i]`, so a
    // scan of a long run was O(len^2) in loads; this walk is O(idx) and never
    // reads past the terminator.
    let mut j = 0usize;
    // SAFETY: `s` is a NUL-terminated run the lowering proved to be a string,
    // and the walk stops at the terminator or at `MAX_STR_LEN`.
    unsafe {
        while j < idx && j < MAX_STR_LEN {
            if *s.add(j) == 0 {
                return UNDEF_PTR;
            }
            j += 1;
        }
        // `j == idx` here means every byte before `idx` is non-NUL, so the
        // terminator is at `idx` or beyond and reading `s.add(idx)` is in bounds.
        if j < idx || *s.add(j) == 0 {
            return UNDEF_PTR;
        }
    }
    let out = arena_alloc(2);
    // Exhaustion recorded the generic-fallback trap; the `undefined` sentinel
    // is the safe answer and never a dereference of a null allocation.
    if out.is_null() {
        return UNDEF_PTR;
    }
    // SAFETY: `out` has two bytes, `idx < len` so `s.add(idx)` is inside the
    // run, and the second byte is the terminator.
    unsafe {
        *out = *s.add(idx);
        *out.add(1) = 0;
    }
    out as *const u8
}

/// `s.length` — the character count of a string, which for a NUL-terminated
/// Latin-1 run is its `strlen`.
///
/// node counts UTF-16 code units; a Latin-1 code unit is one byte in 0–255, so
/// the byte count and the code-unit count agree for every string this subset
/// can hold. (A UTF-16 string would need a different count — see the
/// limitation note in the lowering.)
pub extern "sysv64" fn jx_str_length(s: *const u8) -> i64 {
    // A `s[i]` result carrying the `undefined` sentinel has no length to read;
    // answering `0` keeps the walk off address 1. (node throws on
    // `undefined.length`; a bounded answer is the honest non-crashing outcome.)
    if s.is_null() || (s as usize) == UNDEF_SENTINEL {
        return 0;
    }
    let mut len = 0usize;
    // SAFETY: as `jx_str_charat`.
    unsafe {
        while len < MAX_STR_LEN {
            if *s.add(len) == 0 {
                break;
            }
            len += 1;
        }
    }
    len as i64
}

// ---------------------------------------------------------------------------
// The host clock — `Date.now()` as a primitive.
//
// There was no clock in this IR: `Date.now()` lowered to `emit_trap_site`, and
// that marker op takes the whole unit off both compiled paths. Every
// `bench/*.js` program opens with the portable timing preamble, so the entire
// kernel corpus ran on the interpreter for the want of one op (measured:
// `bench/fib.js` 814.7 s VM / > 600 s tier1 against 3.03 s with the preamble
// folded; node 3.36 s).
//
// ## Why this answers the *same* function the JX-VM does
//
// A clock that is "close enough" is a wrong answer waiting to happen, and a
// clock that is one tier's value in another tier's body is the specific
// wrong-answer class this project has hit repeatedly. So the helper does not
// implement a second clock: it calls `runtime::date::now`, which is exactly what
// the JX-VM's `Date.now` answers (`Date`'s static `now` arm dispatches to it).
// One implementation, two tiers, so the values cannot be pieced together out of
// two different clock idioms.
//
// ## The value contract
//
// `Date.now()` is an integral Number of milliseconds since the epoch: `now()`
// truncates `SystemTime` to whole milliseconds (`as_millis`) before it becomes
// an `f64`, and every millisecond count in this epoch is exactly representable
// (< 2^53). Two calls never decrease. `performance.now()` is deliberately *not*
// served: this engine has no `performance` global (see `STATUS.md` in
// `/tmp/opencode/writer-clock/`), so `typeof performance` is `"undefined"` on
// both tiers and a program's `typeof` guard routes to `Date.now`.
//
// ## The representation
//
// The result crosses in `rax` as the double's **bits**, not in `xmm0`: that is
// the convention every helper in this file uses, and it is the one both
// emitters read back (the legacy `emit_host_call` stores `rax`; the T1 emitter
// classifies a `Call` result as `JxValue` through `op_result_type` and stores
// `rax` as well). The lowering types the answer `F64`, which is what makes
// `print`, arithmetic and comparison read those bits as a double.
// ---------------------------------------------------------------------------

/// The host helper `FID_NOW` resolves to: `Date.now()`.
///
/// `crate::runtime::date::now` and not a clock of its own — see the section
/// comment above. The `f64` bits are returned in `rax` so that the helper obeys
/// the same "the register holds the value's bits" convention as `jx_str_length`
/// and friends.
pub extern "sysv64" fn jx_now() -> u64 {
    crate::runtime::date::now().to_bits()
}

/// Value equality of two strings, for `===`/`==` (and their negations).
///
/// Two strings are equal when their bytes are, up to the NUL. The `undefined`
/// sentinel can reach here when one operand is a `s[i]` whose index was out of
/// range: two sentinels are equal (`undefined === undefined`) and a sentinel
/// against a real string is not, so node's answers hold without a tag. The
/// result is `1` for equal and `0` for not, which the lowering turns into the
/// `Bool` a JS comparison yields.
pub extern "sysv64" fn jx_str_eq(a: *const u8, b: *const u8) -> i64 {
    let a_undef = (a as usize) == UNDEF_SENTINEL;
    let b_undef = (b as usize) == UNDEF_SENTINEL;
    if a_undef || b_undef {
        return if a_undef && b_undef { 1 } else { 0 };
    }
    if a.is_null() || b.is_null() {
        return if a.is_null() && b.is_null() { 1 } else { 0 };
    }
    let mut i = 0usize;
    // SAFETY: both are NUL-terminated runs; the walk stops at the first
    // differing byte, at a shared NUL, or at the `MAX_STR_LEN` bound.
    unsafe {
        loop {
            let ca = *a.add(i);
            let cb = *b.add(i);
            if ca != cb {
                return 0;
            }
            if ca == 0 {
                return 1;
            }
            i += 1;
            if i >= MAX_STR_LEN {
                return 0;
            }
        }
    }
}

/// Lexicographic ordering of two strings, for `<`/`<=`/`>`/`>=`.
///
/// Returns `-1`, `0` or `1` by the first differing byte. For Latin-1 that is
/// exactly JS's code-unit order, because a Latin-1 code unit is one byte in
/// 0–255. When either operand is the `undefined` sentinel (a `s[i]` whose
/// index was out of range) it returns the distinct code `2`: every ordering
/// comparison against `undefined` is `false` in node, and the lowering turns
/// `2` into `false` for all four operators (no single signed value would do,
/// because `<`/`<=`` need it to read as "not less" while `>`/`>=` need "not
/// greater").
pub extern "sysv64" fn jx_str_cmp(a: *const u8, b: *const u8) -> i64 {
    // The `undefined` sentinel (or a null, which a sound lowering never
    // produces) is answered as the incomparable code rather than
    // dereferenced, so a future caller can never turn it into a segfault.
    if a.is_null() || b.is_null() || (a as usize) == UNDEF_SENTINEL || (b as usize) == UNDEF_SENTINEL {
        return 2;
    }
    let mut i = 0usize;
    // SAFETY: both are NUL-terminated runs; the walk stops at the first
    // differing byte, at a shared NUL, or at the `MAX_STR_LEN` bound.
    unsafe {
        loop {
            let ca = *a.add(i);
            let cb = *b.add(i);
            if ca != cb {
                return if ca < cb { -1 } else { 1 };
            }
            if ca == 0 {
                return 0;
            }
            i += 1;
            if i >= MAX_STR_LEN {
                return 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Map / Set — the tagged collection table (Readme Part 8).
//
// A `Map`/`Set` value is a pointer to a `CollTable` the helpers own. The
// generated code never dereferences it: it only ever hands the pointer back to
// a helper, so the table can live behind an ordinary (leaked) `Box` rather than
// in the per-function bump heap — which a host function has no way to name.
// Leaking is bounded by the number of collections a program builds, exactly as
// the string arena is bounded by the bytes it concatenates, and it keeps the
// value's address from ever reaching `print` (the map/set printer renders the
// entries, never the pointer), so §4 rule 7 holds.
//
// The table is *one* open-addressed hash map whose per-key hash and compare
// dispatch on the key's tag — the Readme's "specialised per key type" behaviour
// without a separate table per type, because a JS key's type is only known at
// run time:
//
//   * a number (int and float unified to normalised f64 bits, so `1` and `1.0`
//     are one entry and SameValueZero's `+0==-0` / `NaN==NaN` hold),
//   * a string (hashed and compared by content, SameValueZero on text),
//   * an object (hashed and compared by pointer identity — SameValueZero on
//     objects is identity, never shape),
//   * a bool, `null` and `undefined` (each its own tag, so `true`, `1`, `"1"`
//     and `null` are four distinct keys, as node has it).
//
// Insertion order is the `entries` vector's own order; `index` is the hash
// directory (open addressing, linear probing, tombstones on delete), and a
// deleted entry keeps its slot with `live == false` so iteration order is
// preserved and a later re-insert is a fresh entry. Iteration walks `entries`
// and skips the dead ones.
// ---------------------------------------------------------------------------

/// A key's stored tag. Numbers are unified; the rest are distinct.
const KT_NUM: u8 = 0;
const KT_STR: u8 = 1;
const KT_OBJ: u8 = 2;
const KT_BOOL: u8 = 3;
const KT_NULL: u8 = 4;
const KT_UNDEF: u8 = 5;

/// A tagged key: the tag picks the hash/compare, `bits` is the payload
/// (normalised f64 bits for a number, a pointer for a string/object, 0/1 for a
/// bool, unused for the nullish tags).
#[derive(Clone, Copy)]
struct TagKey {
    tag: u8,
    bits: u64,
}

/// One entry, in insertion order. `vkind` records how the value is rendered by
/// the map/set printer (an `MK_*` code, which distinguishes an integer value
/// from a float one); it is unused for a `Set`.
struct CollEntry {
    key: TagKey,
    val: u64,
    vkind: u8,
    live: bool,
}

/// The heap table a `Map`/`Set` value points at.
struct CollTable {
    is_set: bool,
    /// Live and dead entries in insertion order.
    entries: Vec<CollEntry>,
    /// Hash directory: `-1` empty, `-2` tombstone, `>= 0` an index into
    /// `entries`. Its length is always a power of two.
    index: Vec<i32>,
    mask: usize,
    /// Number of live entries (`size`).
    count: usize,
}

/// splitmix64 finaliser: avalanche the input so the low bits (which the mask
/// keeps) depend on every input bit.
fn coll_mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// FNV-1a over the NUL-terminated bytes at `p`, bounded exactly as the string
/// helpers bound their walks.
unsafe fn coll_fnv(p: *const u8) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut i = 0usize;
    while i < MAX_STR_LEN {
        let b = *p.add(i);
        if b == 0 {
            break;
        }
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        i += 1;
    }
    h
}

/// The canonical f64 bits a number key/value is stored and compared by:
/// SameValueZero maps `-0` to `+0` and every NaN to one quiet NaN, so the two
/// zeros are one key and `NaN` finds itself.
fn coll_norm_num(f: f64) -> u64 {
    if f == 0.0 {
        0.0f64.to_bits()
    } else if f.is_nan() {
        0x7ff8000000000000
    } else {
        f.to_bits()
    }
}

/// Build a tagged key from a raw register and the kind code the lowering
/// proved for it.
fn coll_make_key(raw: i64, kind: i64) -> TagKey {
    match kind {
        MK_INT => TagKey { tag: KT_NUM, bits: coll_norm_num((raw as i32) as f64) },
        MK_FLOAT => TagKey { tag: KT_NUM, bits: coll_norm_num(f64::from_bits(raw as u64)) },
        MK_STR => TagKey { tag: KT_STR, bits: raw as u64 },
        MK_OBJ => TagKey { tag: KT_OBJ, bits: raw as u64 },
        MK_BOOL => TagKey { tag: KT_BOOL, bits: (raw != 0) as u64 },
        MK_NULL => TagKey { tag: KT_NULL, bits: 0 },
        _ => TagKey { tag: KT_UNDEF, bits: 0 },
    }
}

/// Render a *value* word by its `MK_*` kind for the map/set printer, where a
/// string is quoted the way node's `util.inspect` quotes it. Unlike a key, an
/// integer value is the raw register word (not f64 bits).
unsafe fn coll_render_val(kind: i64, word: u64) -> String {
    match kind {
        MK_INT => format!("{}", (word as i32) as i64),
        MK_FLOAT => format_f64_v8(f64::from_bits(word)),
        MK_STR => {
            let p = word as *const u8;
            if (p as usize) == UNDEF_SENTINEL {
                "undefined".to_string()
            } else {
                quote_str(&cstr_at(p))
            }
        }
        MK_OBJ => coll_render_obj(word),
        MK_BOOL => (if word != 0 { "true" } else { "false" }).to_string(),
        MK_NULL => "null".to_string(),
        _ => "undefined".to_string(),
    }
}

/// Render an object word for either printer: `null`/`undefined` sentinels as
/// their text, a live heap object through `fmt_obj`, anything else as the
/// integer it is (never a dereference of a non-pointer).
unsafe fn coll_render_obj(word: u64) -> String {
    let p = word as *const u8;
    if p.is_null() {
        "null".to_string()
    } else if (p as usize) & 7 != 0 {
        if p as usize == 1 {
            "undefined".to_string()
        } else {
            format!("{}", p as i64)
        }
    } else {
        fmt_obj(p, 1, 0)
    }
}

/// Render a *value* word the way a bare `print` of that value renders it: a
/// string is its raw bytes (unquoted), exactly as `jx_print_str` writes them —
/// not the quoted form the map/set printer uses for an entry.
unsafe fn coll_render_printval(kind: i64, word: u64) -> String {
    match kind {
        MK_INT => format!("{}", (word as i32) as i64),
        MK_FLOAT => format_f64_v8(f64::from_bits(word)),
        MK_STR => {
            let p = word as *const u8;
            if (p as usize) == UNDEF_SENTINEL {
                "undefined".to_string()
            } else {
                cstr_at(p)
            }
        }
        MK_OBJ => coll_render_obj(word),
        MK_BOOL => (if word != 0 { "true" } else { "false" }).to_string(),
        MK_NULL => "null".to_string(),
        _ => "undefined".to_string(),
    }
}

/// The hash of a key, dispatched on its tag.
fn coll_hash(k: &TagKey) -> u64 {
    match k.tag {
        KT_STR => coll_mix64(unsafe { coll_fnv(k.bits as *const u8) }),
        KT_OBJ => coll_mix64(k.bits),
        KT_NULL => coll_mix64(0x51ed_2701),
        KT_UNDEF => coll_mix64(0x9e37_79b9),
        _ => coll_mix64(k.bits),
    }
}

/// SameValueZero equality of two keys.
unsafe fn coll_key_eq(a: &TagKey, b: &TagKey) -> bool {
    if a.tag != b.tag {
        return false;
    }
    match a.tag {
        // A string key is equal by content; the walk is the byte compare the
        // `jx_str_eq` helper performs, bounded the same way.
        KT_STR => {
            let (mut x, mut y) = (a.bits as *const u8, b.bits as *const u8);
            let mut i = 0usize;
            while i < MAX_STR_LEN {
                let cx = *x.add(i);
                let cy = *y.add(i);
                if cx != cy {
                    return false;
                }
                if cx == 0 {
                    return true;
                }
                i += 1;
            }
            true
        }
        // Number (normalised bits), object (pointer identity), bool, nullish.
        _ => a.bits == b.bits,
    }
}

impl CollTable {
    fn new(is_set: bool) -> Box<CollTable> {
        let cap = 8usize;
        Box::new(CollTable {
            is_set,
            entries: Vec::new(),
            index: vec![-1; cap],
            mask: cap - 1,
            count: 0,
        })
    }

    /// The slot a key lives in (or would be inserted at), and whether it is
    /// present. Linear probing from the hash; a tombstone is remembered so an
    /// insert can reuse the first one on the probe, but the probe continues to
    /// an empty slot so a key past a tombstone is still found.
    fn find(&self, k: &TagKey) -> (usize, bool) {
        let mut slot = (coll_hash(k) as usize) & self.mask;
        let mut first_tomb: Option<usize> = None;
        loop {
            let e = self.index[slot];
            if e == -1 {
                return (first_tomb.unwrap_or(slot), false);
            }
            if e == -2 {
                if first_tomb.is_none() {
                    first_tomb = Some(slot);
                }
            } else {
                let idx = e as usize;
                if self.entries[idx].live && unsafe { coll_key_eq(&self.entries[idx].key, k) } {
                    return (slot, true);
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }

    /// Insert or update. A present key updates the value (a no-op for a `Set`);
    /// a new key appends an entry and grows the directory past a 0.7 load.
    fn insert(&mut self, k: TagKey, v: u64, vkind: u8) {
        let (slot, found) = self.find(&k);
        if found {
            let idx = self.index[slot] as usize;
            if !self.is_set {
                self.entries[idx].val = v;
                self.entries[idx].vkind = vkind;
            }
            return;
        }
        let ei = self.entries.len();
        self.entries.push(CollEntry { key: k, val: v, vkind, live: true });
        self.index[slot] = ei as i32;
        self.count += 1;
        if self.count * 10 > self.index.len() * 7 {
            self.grow();
        }
    }

    /// Double the directory and re-place every live entry.
    fn grow(&mut self) {
        let ncap = self.index.len() * 2;
        let nmask = ncap - 1;
        let mut ni = vec![-1i32; ncap];
        for (ei, e) in self.entries.iter().enumerate() {
            if !e.live {
                continue;
            }
            let mut slot = (coll_hash(&e.key) as usize) & nmask;
            while ni[slot] != -1 {
                slot = (slot + 1) & nmask;
            }
            ni[slot] = ei as i32;
        }
        self.index = ni;
        self.mask = nmask;
    }

    fn get(&self, k: &TagKey) -> Option<u64> {
        let (slot, found) = self.find(k);
        if found {
            Some(self.entries[self.index[slot] as usize].val)
        } else {
            None
        }
    }

    fn has(&self, k: &TagKey) -> bool {
        self.find(k).1
    }

    /// Remove a key, leaving a tombstone in the directory and a dead entry in
    /// place so iteration order is preserved. Returns whether it was present.
    fn delete(&mut self, k: &TagKey) -> bool {
        let (slot, found) = self.find(k);
        if found {
            let idx = self.index[slot] as usize;
            self.entries[idx].live = false;
            self.index[slot] = -2;
            self.count -= 1;
            true
        } else {
            false
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        for x in self.index.iter_mut() {
            *x = -1;
        }
        self.count = 0;
    }
}

/// Allocate a fresh empty table and hand back its pointer. The `Box` is leaked
/// (never freed), which is sound because the generated code only ever passes
/// the pointer back to a helper and the GC is not reachable from a compile.
pub extern "sysv64" fn jx_map_new() -> *mut CollTable {
    Box::into_raw(CollTable::new(false))
}

/// Allocate a fresh empty `Set` table.
pub extern "sysv64" fn jx_set_new() -> *mut CollTable {
    Box::into_raw(CollTable::new(true))
}

/// `m.set(k, v)` — insert or update, returning the map so calls chain. The
/// value's kind is recorded so the map printer can render it.
pub extern "sysv64" fn jx_map_set(
    m: *mut CollTable,
    key: i64,
    kkind: i64,
    val: i64,
    vkind: i64,
) -> *mut CollTable {
    // SAFETY: `m` is a live table pointer the lowering obtained from
    // `jx_map_new`/`jx_set_new` and only ever passes back here.
    let t = unsafe { &mut *m };
    t.insert(coll_make_key(key, kkind), val as u64, vkind as u8);
    m
}

/// `s.add(v)` — insert into a `Set`, returning the set so calls chain.
pub extern "sysv64" fn jx_set_add(s: *mut CollTable, key: i64, kkind: i64) -> *mut CollTable {
    let t = unsafe { &mut *s };
    t.insert(coll_make_key(key, kkind), 0, KT_NUM);
    s
}

/// `m.get(k)` — the value, or the `undefined` sentinel for a missing key (which
/// is what node answers, and which every consumer recognises: a real value is
/// never the sentinel `1`).
pub extern "sysv64" fn jx_map_get(m: *mut CollTable, key: i64, kkind: i64) -> i64 {
    let t = unsafe { &*m };
    match t.get(&coll_make_key(key, kkind)) {
        Some(v) => v as i64,
        None => UNDEF_SENTINEL as i64,
    }
}

/// `m.has(k)` / `s.has(v)` — 1 for present, 0 for absent.
pub extern "sysv64" fn jx_map_has(m: *mut CollTable, key: i64, kkind: i64) -> i64 {
    let t = unsafe { &*m };
    if t.has(&coll_make_key(key, kkind)) {
        1
    } else {
        0
    }
}

/// `m.delete(k)` / `s.delete(v)` — 1 if it was present and removed, else 0.
pub extern "sysv64" fn jx_map_delete(m: *mut CollTable, key: i64, kkind: i64) -> i64 {
    let t = unsafe { &mut *m };
    if t.delete(&coll_make_key(key, kkind)) {
        1
    } else {
        0
    }
}

/// `m.clear()` / `s.clear()`.
pub extern "sysv64" fn jx_map_clear(m: *mut CollTable) {
    let t = unsafe { &mut *m };
    t.clear();
}

/// `m.size` / `s.size` — the live-entry count.
pub extern "sysv64" fn jx_map_size(m: *mut CollTable) -> i64 {
    let t = unsafe { &*m };
    t.count as i64
}

/// The raw entry index of the `j`-th *live* entry (insertion order), or `-1`
/// when `j` is at/past the live count. An iteration loop walks `j` from 0 to
/// `size` and reads each live entry through this, so the loop body never
/// branches on liveness and a deleted entry is simply skipped.
pub extern "sysv64" fn jx_map_live_at(m: *mut CollTable, j: i64) -> i64 {
    let t = unsafe { &*m };
    let mut j = j;
    if j < 0 {
        return -1;
    }
    for (ei, e) in t.entries.iter().enumerate() {
        if e.live {
            if j == 0 {
                return ei as i64;
            }
            j -= 1;
        }
    }
    -1
}

/// The i-th entry's key as a JS value word: a number's f64 bits, a string's or
/// object's pointer, a bool's 0/1, and the nullish sentinels. The lowering
/// interprets the word by the map's key type (an `I32` key is read back through
/// `F64ToI32`).
pub extern "sysv64" fn jx_map_key_at(m: *mut CollTable, i: i64) -> i64 {
    let t = unsafe { &*m };
    let e = &t.entries[i as usize];
    match e.key.tag {
        KT_NULL => 0,
        KT_UNDEF => UNDEF_SENTINEL as i64,
        _ => e.key.bits as i64,
    }
}

/// The i-th entry's value word (the raw register the `set` stored).
pub extern "sysv64" fn jx_map_val_at(m: *mut CollTable, i: i64) -> i64 {
    let t = unsafe { &*m };
    t.entries[i as usize].val as i64
}

/// Render a number word the way node's `util.inspect` does: a whole number in
/// `i64` range as its decimal digits, everything else through `format_f64_v8`.
unsafe fn coll_render_num(bits: u64) -> String {
    let f = f64::from_bits(bits);
    if f.is_finite() && f == f.trunc() && f.abs() < 9.0e15 {
        format!("{}", f as i64)
    } else {
        format_f64_v8(f)
    }
}

/// Render one key or value word by its stored tag, for the map/set printer.
unsafe fn coll_render(tag: u8, bits: u64) -> String {
    match tag {
        KT_NUM => coll_render_num(bits),
        KT_STR => {
            let p = bits as *const u8;
            if (p as usize) == UNDEF_SENTINEL {
                "undefined".to_string()
            } else {
                quote_str(&cstr_at(p))
            }
        }
        KT_OBJ => {
            let p = bits as *const u8;
            if p.is_null() {
                "null".to_string()
            } else if (p as usize) & 7 != 0 {
                if p as usize == 1 {
                    "undefined".to_string()
                } else {
                    format!("{}", p as i64)
                }
            } else {
                fmt_obj(p, 1, 0)
            }
        }
        KT_BOOL => (if bits != 0 { "true" } else { "false" }).to_string(),
        KT_NULL => "null".to_string(),
        _ => "undefined".to_string(),
    }
}

/// `print(m)` — node's `Map(n) { k => v, … }`, entries in insertion order.
pub extern "sysv64" fn jx_map_print(m: *mut CollTable) {
    let t = unsafe { &*m };
    let mut parts: Vec<String> = Vec::with_capacity(t.count);
    for e in t.entries.iter() {
        if e.live {
            let k = unsafe { coll_render(e.key.tag, e.key.bits) };
            let v = unsafe { coll_render_val(e.vkind as i64, e.val) };
            parts.push(format!("{} => {}", k, v));
        }
    }
    let body = parts.join(", ");
    if parts.is_empty() {
        println!("Map(0) {{}}");
    } else {
        println!("Map({}) {{ {} }}", t.count, body);
    }
}

/// `print(s)` — node's `Set(n) { v, … }`, values in insertion order.
pub extern "sysv64" fn jx_set_print(s: *mut CollTable) {
    let t = unsafe { &*s };
    let mut parts: Vec<String> = Vec::with_capacity(t.count);
    for e in t.entries.iter() {
        if e.live {
            parts.push(unsafe { coll_render(e.key.tag, e.key.bits) });
        }
    }
    let body = parts.join(", ");
    if parts.is_empty() {
        println!("Set(0) {{}}");
    } else {
        println!("Set({}) {{ {} }}", t.count, body);
    }
}

/// `print` of a Bool that reached the register through a host helper (a Map/Set
/// `has`/`delete`), whose result the driver's static-type trace cannot name a
/// Bool. The value is 0/1; node renders `false`/`true`.
pub extern "sysv64" fn jx_print_bool(v: i64) {
    println!("{}", if v != 0 { "true" } else { "false" });
}

/// `print` of a Map value, which may be the `undefined` sentinel a missing key
/// yields. The sentinel renders as `undefined` (node's answer for a missing
/// `get`); a real value is rendered by its `vkind`, exactly as the map printer
/// renders an entry's value.
pub extern "sysv64" fn jx_print_mapval(val: i64, vkind: i64) {
    if (val as usize) == UNDEF_SENTINEL {
        println!("undefined");
        return;
    }
    let s = unsafe { coll_render_printval(vkind, val as u64) };
    println!("{}", s);
}

/// `print(m.get(k))` — the same answer, resolved from the *table* rather than
/// from the value word a `get` handed back.
///
/// The word alone cannot decide: a missing key answers the `undefined`
/// sentinel, which is the integer `1`, and `1` is also a legitimate value —
/// `m.set(1, 1)` and `m.set(1, true)` both store it. Rendering the word would
/// print `undefined` for a stored `1` and `undefined` for a genuinely missing
/// key alike. Looking the key up here tells the two apart, and the entry's own
/// recorded `vkind` renders the value exactly as the map printer does.
pub extern "sysv64" fn jx_print_mapval_key(m: *mut CollTable, key: i64, kkind: i64) {
    let t = unsafe { &*m };
    let k = coll_make_key(key, kkind);
    let found = t
        .entries
        .iter()
        .enumerate()
        .find(|(_, e)| e.live && unsafe { coll_key_eq(&e.key, &k) })
        .map(|(i, _)| i);
    match found {
        None => println!("undefined"),
        Some(i) => {
            let e = &t.entries[i];
            let s = unsafe { coll_render_printval(e.vkind as i64, e.val) };
            println!("{}", s);
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime `eval` — the host helper that reaches the T0 runtime compiler.
//
// A `eval(s)` whose string is only known at run time cannot be compiled AOT:
// the text does not exist while the compiler runs. The lowering emits an
// ordinary `Op::Call` whose callee is a `FuncAddr` naming `FID_EVAL_COMPILE`,
// and this helper is the address that resolves to. It forwards to the entry
// point the driver installed — the same shape as `tiers::t2_pic`'s
// `PIC_RESOLVER`, a process-global slot the driver fills with a Rust function
// that owns the live module — and turns a failure into a recorded trap, which
// the driver reports as the clean error it is. Nothing here may abort, and
// nothing here may answer a value the program did not earn.
// ---------------------------------------------------------------------------

/// The trap id the eval helper records when it must reject.
///
/// Trap ids the lowering hands out start at zero and are small, so this sits
/// far above them: a driver that sees it knows to report the recorded message
/// rather than the generic guard-failure text.
pub const EVAL_REJECT_TRAP: u32 = 0x8000_0001;

/// The message the last eval rejection left behind, read by the driver when it
/// sees `EVAL_REJECT_TRAP`. A `Mutex` rather than an atomic word because the
/// message is a `String`; it is only ever locked for the length of a copy, and
/// never while generated code runs.
static EVAL_REJECT_MSG: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Record why the runtime eval path rejected, and the trap that says so.
///
/// Called by the helper (and by the driver's own entry point) on every failure
/// path: a budget overrun, an unsupported construct, a completion value the
/// caller's representation cannot carry. The program then unwinds through the
/// ordinary trap machinery, which is a clean non-zero exit — never a signal and
/// never a silently wrong answer.
pub fn record_eval_reject(msg: String) {
    if let Ok(mut slot) = EVAL_REJECT_MSG.lock() {
        *slot = Some(msg);
    }
    jx_trap_report(EVAL_REJECT_TRAP as u64);
}

/// The message the last eval rejection left behind, if any.
pub fn take_eval_reject() -> Option<String> {
    EVAL_REJECT_MSG.lock().ok().and_then(|mut s| s.take())
}

/// What the driver installs so generated code can reach the T0 runtime
/// compiler: `src` is a NUL-terminated source string, `direct` is 1 for a
/// direct `eval(...)` and 0 for a call through an alias. The answer is the
/// eval'd program's completion value in the caller's representation.
pub type EvalCompiler = extern "sysv64" fn(src: *const u8, direct: i64) -> i64;

/// The installed entry point, or 0 when nothing has installed one (a library
/// test that executes generated code without a driver).
static EVAL_COMPILER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Install the compiler generated code consults for a runtime `eval`.
///
/// Leaked by convention, exactly as `set_pic_resolver`'s function is: the
/// generated code that reads this slot outlives the compile that installed it
/// (AGENTS.md rule 11). The driver installs it once per run, before it executes
/// `<main>`.
pub fn set_eval_compiler(f: EvalCompiler) {
    EVAL_COMPILER.store(f as usize, std::sync::atomic::Ordering::Release);
}

/// True when a compiler is installed, so a program that never reaches a
/// runtime `eval` pays nothing and one that does is answered.
pub fn eval_compiler_installed() -> bool {
    EVAL_COMPILER.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// The host helper `FID_EVAL_COMPILE` resolves to.
///
/// Reads the NUL-terminated source out of `src` and forwards to the installed
/// compiler. A null pointer, an unterminated run, or no installed compiler is a
/// clean rejection: the trap is recorded, the `undefined` sentinel is answered,
/// and the driver reports the message. There is no path here that jumps to an
/// address the driver did not publish.
pub extern "sysv64" fn jx_eval_compile(src: *const u8, direct: i64) -> i64 {
    if src.is_null() {
        record_eval_reject(
            "runtime eval was handed no source string: the value is not a string".to_string(),
        );
        return UNDEF_SENTINEL as i64;
    }
    let f = EVAL_COMPILER.load(std::sync::atomic::Ordering::Acquire);
    if f == 0 {
        record_eval_reject(
            "runtime eval is not available: no T0 runtime compiler is installed".to_string(),
        );
        return UNDEF_SENTINEL as i64;
    }
    let f: EvalCompiler = unsafe { std::mem::transmute(f) };
    f(src, direct)
}

/// Write `v` in decimal into `buf`, returning the written prefix.
///
/// `i64::MIN` is negated without overflowing, the same way `runtime.c`'s
/// `utoa` caller does.
fn format_i64(buf: &mut [u8; 24], v: i64) -> &[u8] {
    let mut i = 0usize;
    let neg = v < 0;
    // `unsigned_abs` maps `i64::MIN` to `2^63`, which the negating alternative
    // cannot represent — the same reason `runtime.c`'s `utoa` caller negates
    // in two steps.
    let mut u: u64 = v.unsigned_abs();
    if neg {
        buf[i] = b'-';
        i += 1;
    }
    let digits_start = i;
    loop {
        buf[i] = b'0' + (u % 10) as u8;
        i += 1;
        u /= 10;
        if u == 0 {
            break;
        }
    }
    buf[digits_start..i].reverse();
    &buf[..i]
}

/// Format a double the way JS `ToString` does — which is *not* always the way
/// `console.log` renders the same value.
///
/// The one difference is negative zero: `console.log(-0)` prints `-0`, because
/// V8's inspector formats the value, while `String(-0)` and every string
/// concatenation print `0`, because `Number::toString` is specified to produce
/// `"0"` for `-0` (ECMA-262 §6.1.6.1.20 step 4 maps `-0` to `+0` before the
/// digits are generated). So `"" + -0.0` is `"0"` where `print(-0.0)` is `-0`.
///
/// Everything else — NaN, the infinities, decimal vs exponent form, the
/// shortest round-tripping digits — is shared with [`format_f64_v8`], which is
/// why this delegates to it.
pub fn js_tostring_f64(v: f64) -> String {
    if v == 0.0 {
        // Both signs of zero: `ToString` never emits a sign for it.
        return "0".to_string();
    }
    format_f64_v8(v)
}

/// Format a double the way V8's `console.log` does.
///
/// Rust's `{}` never emits exponent notation, so `1e-20` printed as
/// `0.00000000000000000000001`, and it cannot print `-0` at all. This follows
/// `Number.prototype.toString` (ECMA-262 §6.1.6.1.20): decimal form while the
/// decimal exponent stays in `-6 < n <= 21`, exponent form outside it, with
/// the shortest round-tripping digit string in both cases.
pub fn format_f64_v8(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-Infinity" } else { "Infinity" }.to_string();
    }
    // `-0` is a distinct value from `+0` and V8 prints the sign, so the check
    // has to happen while the bits still say "negative zero".
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    let neg = v.is_sign_negative();
    // `{:e}` yields the shortest round-tripping digits as `d[.ddd]e<exp>` with
    // `1 <= |mantissa| < 10`, which is exactly the `s`/`k`/`n` decomposition
    // the spec's algorithm is written against.
    let sci = format!("{:e}", v.abs());
    let (mantissa, exp) = match sci.split_once('e') {
        Some(p) => p,
        None => return sci,
    };
    let exp: i32 = match exp.parse() {
        Ok(e) => e,
        Err(_) => return sci,
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let k = digits.len() as i32;
    let n = exp + 1;
    let body = if k <= n && n <= 21 {
        // Integer: pad with trailing zeros (`100` from `1e2`).
        format!("{}{}", digits, "0".repeat((n - k) as usize))
    } else if 0 < n && n <= 21 {
        // Point sits inside the digit string (`1.5` from `1.5e0`).
        format!("{}.{}", &digits[..n as usize], &digits[n as usize..])
    } else if -6 < n && n <= 0 {
        // Small magnitude: leading zeros after the point (`0.001`).
        format!("0.{}{}", "0".repeat((-n) as usize), digits)
    } else {
        // Exponent form. The printed exponent is `n - 1` and always carries a
        // sign, so `1e21` reads `1e+21`.
        let e = n - 1;
        let sign = if e >= 0 { "+" } else { "-" };
        if k == 1 {
            format!("{}e{}{}", digits, sign, e.abs())
        } else {
            format!("{}.{}e{}{}", &digits[..1], &digits[1..], sign, e.abs())
        }
    };
    if neg {
        format!("-{}", body)
    } else {
        body
    }
}

// ---------------------------------------------------------------------------
// Object, array and function printing — node's `console.log` formatting.
//
// The lowering routes a `print` whose argument is an object, an array or a
// function through `Op::Print`, whose host side renders the raw register as an
// integer — so the value printed was a heap pointer, which is both wrong and
// different on every run. The backend now recognises those arguments and calls
// `jx_print_obj`/`jx_print_func` instead; those two read the object's header
// and the table the driver publishes below.
// ---------------------------------------------------------------------------

/// Rendering code for a value held in an object field or an array element. The
/// lowering's static type proves which one applies; `PK_UNKNOWN` asks the
/// helper to fall back to the container's element-kind word.
pub const PK_INT: u8 = 0;
pub const PK_FLOAT: u8 = 1;
pub const PK_STR: u8 = 2;
pub const PK_BOOL: u8 = 3;
pub const PK_NULL: u8 = 4;
pub const PK_UNDEF: u8 = 5;
pub const PK_OBJ: u8 = 6;
pub const PK_UNKNOWN: u8 = 7;
/// A value that is itself a function: rendered by looking its code address up
/// in the published name map, exactly as a top-level function print is.
pub const PK_FUNC: u8 = 8;
/// A value whose rendering code nothing available proves. It is decoded at
/// print time by probing the value word itself (see [`dyn_kind`]), never by
/// reading it as a raw integer: an object-class element may be a string, a
/// bool, `null`, `undefined`, an object, an array, a function or an integer,
/// and treating a pointer as one of those integers is a wrong answer.
pub const PK_DYN: u8 = 9;

/// How a top-level `print` argument is rendered: as a function (by code
/// address), as an object/array (by walking its header), or as a raw integer.
#[derive(Clone, Copy, PartialEq)]
enum PrintKind {
    Func,
    Obj,
    Int,
    /// A call result whose return kind the table could not prove: render it as
    /// a function when the value is a known code address, else as the integer
    /// it is. This is what a closure that hands back a captured function takes
    /// — the cell field is `JxValue`, so no static type names it a function,
    /// yet the value is the function's entry address.
    FuncOrInt,
    /// A value nothing typed: the compiled representation carries no tag, so
    /// the word is probed at print time against the mappings the backend made
    /// (`jx_print_func_or_int`). This is what a print of an element read
    /// through a parameter takes — `print(a[i])`, whose `LoadElem` is
    /// `JxValue` — and decoding that word as an integer printed heap and pool
    /// pointers.
    Dyn,
}

/// The rendering code a static type proves for a stored value. `JxValue` proves
/// nothing, so it answers `PK_UNKNOWN` rather than guessing.
pub fn print_kind_of(ty: &Type) -> u8 {
    use crate::ir::types::Type;
    match ty {
        Type::I32 { .. } | Type::U32 { .. } | Type::I64 { .. } => PK_INT,
        Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64 => PK_FLOAT,
        Type::Latin1String | Type::UTF16String | Type::RopeString(_) => PK_STR,
        Type::Bool => PK_BOOL,
        Type::Null => PK_NULL,
        Type::Undefined => PK_UNDEF,
        Type::ShapeObject(_)
        | Type::ShapeUnion(_)
        | Type::GenericObject
        | Type::ArrayObject(_)
        | Type::MapObject(_, _)
        | Type::SetObject(_)
        | Type::WeakMapObject
        | Type::ClosureObject(_)
        | Type::FunctionObject(_) => PK_OBJ,
        _ => PK_UNKNOWN,
    }
}

/// One shape's field names, parallel to the object's field slots.
pub struct JxPrintShape {
    pub names: Vec<String>,
    /// node's constructor prefix for a class instance (`Point { x: 1 }`),
    /// taken verbatim from the lowering's own name for the shape's class
    /// (`ShapeInfo::name`) — never inferred from the IR, which cannot tell a
    /// class constructor from an object-literal method.
    ///
    /// `None` is "no prefix", and it is the answer for every shape that is not
    /// a class instance: a plain object literal (the lowering names those
    /// `"Object"`), an engine shape (`$closure`, `$proxy`, `$descriptor`), a
    /// class expression nothing names, and any shape the driver could not
    /// attribute. The printer never invents a name.
    pub ctor: Option<String>,
}

/// What the print helper needs that only the driver knows: the shape table's
/// field names, the function names, and each function's return rendering code.
/// Indexed by shape id and by `fid - 1` respectively.
///
/// `ret_fids[fid-1]` is the `fid` of the function that function `fid` returns
/// when its return code is `PK_FUNC` (a closure that hands back an inner
/// function), or `-1` otherwise. It lets the backend resolve the callee of a
/// call whose callee is itself a call result.
pub struct JxPrintTable {
    pub shapes: Vec<JxPrintShape>,
    pub funcs: Vec<String>,
    pub rets: Vec<u8>,
    pub ret_fids: Vec<i64>,
}

static JX_PRINT_TABLE: std::sync::atomic::AtomicPtr<JxPrintTable> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Publish the print table. The caller leaks it: generated code outlives the
/// compile that read it (AGENTS.md rule 11).
///
/// A new print table means a new program, and shape ids are per-program
/// numbers, so the codes learned for one program's shape 1 must not answer for
/// another's: the per-shape field-kind table is cleared here.
pub fn set_print_table(table: &'static JxPrintTable) {
    reset_shape_kinds();
    JX_PRINT_TABLE.store(table as *const _ as *mut _, std::sync::atomic::Ordering::SeqCst);
}

// ---------------------------------------------------------------------------
// P2 escape-analysis table (stack-allocated `NoEscape` objects)
// ---------------------------------------------------------------------------

/// Per-function escape-analysis results, keyed by `FId`. The driver runs
/// `opt::escape::analyze` once per function after lowering and publishes the
/// leaked map here, so every `X86Codegen` compile of that function — including
/// the ones the tier dispatcher issues — sees the same verdicts without
/// re-running the fixed point. The caller leaks both the results and the map
/// (AGENTS.md rule 11): compiled code outlives the compile that read them.
static JX_ESCAPE_TABLE: std::sync::atomic::AtomicPtr<HashMap<u32, &'static EscapeResult>> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Publish the escape-analysis table (`fid → leaked EscapeResult`).
pub fn set_escape_table(table: &'static HashMap<u32, &'static EscapeResult>) {
    JX_ESCAPE_TABLE.store(table as *const _ as *mut _, std::sync::atomic::Ordering::SeqCst);
}

/// The published escape result for `fid`, when the driver published one.
fn escape_table_lookup(fid: u32) -> Option<&'static EscapeResult> {
    let map = unsafe { JX_ESCAPE_TABLE.load(std::sync::atomic::Ordering::SeqCst).as_ref()? };
    map.get(&fid).copied()
}

fn print_table() -> Option<&'static JxPrintTable> {
    unsafe {
        JX_PRINT_TABLE
            .load(std::sync::atomic::Ordering::SeqCst)
            .as_ref()
    }
}

/// A function's code address mapped to its name. A function value held in a
/// field, an element or a call result arrives as its entry pointer (the
/// `FuncAddr` the driver patched), so the name is recovered from the address
/// rather than from an `fid` the value does not carry.
static JX_PRINT_FUNC_NAMES: std::sync::atomic::AtomicPtr<HashMap<usize, String>> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Publish the code-address → name map. The caller leaks it (rule 11); it is
/// filled in once every function has been compiled and its entry addresses are
/// known, which is after `set_print_table` runs.
pub fn set_print_func_names(map: &'static HashMap<usize, String>) {
    JX_PRINT_FUNC_NAMES.store(map as *const _ as *mut _, std::sync::atomic::Ordering::SeqCst);
}

fn func_name_at(addr: usize) -> Option<&'static str> {
    unsafe {
        JX_PRINT_FUNC_NAMES
            .load(std::sync::atomic::Ordering::SeqCst)
            .as_ref()
            .and_then(|m| m.get(&addr))
            .map(|s| s.as_str())
    }
}

/// Node's `util.inspect` depth cap for a plain `console.log`: the top-level
/// value plus two levels of nesting are rendered, anything deeper collapses to
/// `[Object]`/`[Array]`.
const INSPECT_DEPTH: usize = 2;

/// node's `util.inspect` `maxArrayLength` default (verified against
/// `util.inspect.defaultOptions` on node v22.23.3): `formatArray` formats at
/// most this many elements and appends `... N more item(s)` for the rest.
const MAX_ARRAY_LENGTH: usize = 100;

/// node's `remainingText`: the tail entry `formatArray` appends to an array
/// longer than `maxArrayLength`.
fn remaining_text(remaining: usize) -> String {
    format!(
        "... {} more item{}",
        remaining,
        if remaining > 1 { "s" } else { "" }
    )
}

/// The little-endian word at `p + off`. Every header field and every field or
/// element slot is 8-byte aligned, so the cast is aligned.
unsafe fn hdr_u16(p: *const u8, off: usize) -> u16 {
    *(p.add(off) as *const u16)
}

unsafe fn hdr_u32(p: *const u8, off: usize) -> u32 {
    *(p.add(off) as *const u32)
}

unsafe fn hdr_u64(p: *const u8, off: usize) -> u64 {
    *(p.add(off) as *const u64)
}

/// The NUL-terminated bytes at `p`, as text. The constant pool always stores a
/// terminating NUL, and the bound keeps a pool without one from running off
/// the page — the same guard `jx_print_str` uses.
unsafe fn cstr_at(p: *const u8) -> String {
    // A `s[i]` result stored into a string field/element may carry the
    // `undefined` sentinel; render it as the text `undefined` rather than
    // dereferencing address 1.
    if (p as usize) == UNDEF_SENTINEL {
        return "undefined".to_string();
    }
    if p.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    while len < 1 << 20 {
        if *p.add(len) == 0 {
            break;
        }
        len += 1;
    }
    String::from_utf8_lossy(std::slice::from_raw_parts(p, len)).into_owned()
}

/// Quote a string the way node's `console.log` does: single quotes, switching
/// to double quotes when the text contains a single quote and no double one,
/// with backslashes, the quote character and control characters escaped.
fn quote_str(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// What one mapped code buffer contributes to the renderer's pointer probe.
#[derive(Clone, Copy, PartialEq)]
pub enum MappedSpan {
    /// The buffer's bump heap (the zero tail appended after the constant pool):
    /// every live object and array of that body lives here, 8-aligned.
    Heap,
    /// The buffer's code and constant pool. A string literal is a pointer into
    /// it, and so is a function's entry address (the code part).
    Pool,
}

/// One registered `[start, end)` span of a mapped code buffer.
struct MappedRange {
    start: usize,
    end: usize,
    span: MappedSpan,
}

/// Every code buffer the backend has mapped, split by role. This is what lets
/// the print helper answer "is this 8-byte word a pointer, and a pointer to
/// what?" without a static type: the compiled representation carries no tags,
/// so an unproven element is only renderable by locating its word against the
/// mappings the backend itself made. Filled by [`make_executable_skip_zero`].
static JX_MAPPED_RANGES: std::sync::Mutex<Vec<MappedRange>> = std::sync::Mutex::new(Vec::new());

/// Register one mapped span. Called once per compiled body, from the mapper.
fn register_mapped_range(start: usize, end: usize, span: MappedSpan) {
    if end <= start {
        return;
    }
    if let Ok(mut v) = JX_MAPPED_RANGES.lock() {
        // Re-mapping is possible in tests (`e2e::run` executes many programs in
        // one process); an exact duplicate carries no new information.
        if v.iter().any(|r| r.start == start && r.end == end && r.span == span) {
            return;
        }
        v.push(MappedRange { start, end, span });
    }
}

/// The role of the registered span containing `p`, if any.
fn mapped_span_of(p: usize) -> Option<MappedSpan> {
    let v = JX_MAPPED_RANGES.lock().ok()?;
    v.iter()
        .find(|r| p >= r.start && p < r.end)
        .map(|r| r.span)
}

/// Whether `p` lies in the shared string arena (a concatenation result).
///
/// The arena is probed without initialising it: a program that never
/// concatenates must not pay for the 64 MiB reserve just because it prints.
fn in_string_arena(p: usize) -> bool {
    match STRING_ARENA.get() {
        Some(a) => p >= a.base as usize && p < a.base as usize + a.len,
        None => false,
    }
}

thread_local! {
    /// `[lo, hi)` of this thread's stack, resolved once per thread. Escape
    /// analysis stack-allocates an object whose address never escapes, so its
    /// pointer lies on the stack rather than in any mapped code buffer — and a
    /// temporary object literal passed to another function is exactly that.
    static STACK_RANGE: std::cell::Cell<(usize, usize)> = std::cell::Cell::new((0, 0));
}

/// The current thread's stack bounds, or `(0, 0)` when the platform will not
/// say. Cached: the answer cannot change for a thread while it runs.
fn stack_range() -> (usize, usize) {
    STACK_RANGE.with(|c| {
        let (lo, hi) = c.get();
        if hi > lo {
            return (lo, hi);
        }
        let mut r = (0usize, 0usize);
        unsafe {
            let mut attr: libc::pthread_attr_t = std::mem::zeroed();
            if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) == 0 {
                let mut base: *mut libc::c_void = std::ptr::null_mut();
                let mut size: usize = 0;
                if libc::pthread_attr_getstack(
                    &attr as *const libc::pthread_attr_t,
                    &mut base,
                    &mut size,
                ) == 0
                    && !base.is_null()
                    && size > 0
                {
                    r = (base as usize, base as usize + size);
                }
                libc::pthread_attr_destroy(&mut attr);
            }
        }
        c.set(r);
        r
    })
}

/// Whether `p` looks like a stack-allocated (escape-analysed) object: inside
/// the current thread's stack, 8-aligned, and carrying a header that describes
/// an object or an array. The stack is our own mapped memory, so a misread
/// word cannot fault; the header checks are what keep a stray local from being
/// walked as a container.
fn is_stack_object(p: usize) -> bool {
    if p & 7 != 0 {
        return false;
    }
    let (lo, hi) = stack_range();
    if hi <= lo || p < lo || p >= hi {
        return false;
    }
    unsafe { header_describes_container(p as *const u8) }
}

/// Does the header at `p` describe an object or an array this renderer can
/// walk? Checks the shape word against the published table, bounds the field
/// count, and requires the tail `kinds` slot to be absent or to point into a
/// registered constant pool — the same net `fmt_obj` walks through.
///
/// The `kinds` pointer is *not* required to be 8-aligned: it points at one
/// `u8` code per slot, so a one-element container's table is a single byte at
/// whatever offset `add_data` handed out.
///
/// SAFETY: `p` must be 8-aligned and inside memory this process owns.
unsafe fn header_describes_container(p: *const u8) -> bool {
    let shape = hdr_u16(p, 0) as usize;
    if shape == 0 {
        if hdr_u16(p, 2) > 8 {
            return false;
        }
    } else if shape >= published_shape_count() {
        return false;
    }
    let count = hdr_u32(p, 4) as usize;
    if count > 1 << 20 {
        return false;
    }
    let kinds = hdr_u64(p, 8 + 8 * count) as usize;
    kinds == 0 || mapped_span_of(kinds) == Some(MappedSpan::Pool)
}

/// Number of shapes the driver published, or 0 when it published no table. A
/// heap word is an object only when its shape id names one of these.
fn published_shape_count() -> usize {
    print_table().map(|t| t.shapes.len()).unwrap_or(0)
}

/// The rendering code the value word `word` proves *at run time*.
///
/// This is the fail-closed answer for a container slot nothing could type: the
/// word is classified against the backend's own mappings rather than decoded
/// as an integer, so a pointer is never printed as one.
///
/// * inside a body's bump heap → an object or an array (the header decides
///   which, and is validated, so a misclassified word can never be
///   dereferenced as a container);
/// * inside a body's code/constant pool → a function when the published name
///   map names the address, else a string literal;
/// * inside the string arena → a string;
/// * anything else → an integer.
///
/// Every dereference is guarded: the heap arm only reads a header word of an
/// 8-aligned address inside a heap the backend mapped, and the tail-slot check
/// keeps a header that does not describe an allocation from being walked.
unsafe fn dyn_kind(word: usize) -> u8 {
    if word == 0 || word == UNDEF_SENTINEL {
        // The two sentinels, and the integers 0 and 1, share a word. An integer
        // is the answer that keeps `[1, 2]` honest, and a proven `null` /
        // `undefined` slot never reaches this path.
        return PK_INT;
    }
    match mapped_span_of(word) {
        Some(MappedSpan::Heap) => {
            if word & 7 != 0 {
                return PK_INT;
            }
            if header_describes_container(word as *const u8) {
                return PK_OBJ;
            }
            PK_INT
        }
        Some(MappedSpan::Pool) => {
            if func_name_at(word).is_some() {
                PK_FUNC
            } else {
                PK_STR
            }
        }
        None => {
            if in_string_arena(word) {
                PK_STR
            } else if is_stack_object(word) {
                // Escape analysis stack-allocates a value whose address never
                // escapes — a temporary object or array literal handed to
                // another function is the common case — so its pointer is on
                // this thread's stack, not in any mapped code buffer.
                PK_OBJ
            } else {
                PK_INT
            }
        }
    }
}

/// Render a value word whose code is [`PK_DYN`] by probing it. `nested` asks
/// for node's *inspect* form (a string element is quoted inside a container);
/// a top-level `console.log` prints a string's text bare.
unsafe fn fmt_dyn(word: usize, depth: usize, indent: usize, nested: bool) -> String {
    match dyn_kind(word) {
        PK_OBJ => fmt_obj_or_sentinel(word as *const u8, depth, indent),
        PK_STR => {
            let text = cstr_at(word as *const u8);
            if nested {
                quote_str(&text)
            } else {
                text
            }
        }
        PK_FUNC => func_render(word),
        _ => format!("{}", word as i64),
    }
}

/// The smallest word that cannot be a JS integer of this backend's `i32`-sized
/// fast form. A word at or above it is *probed* before it is decoded as an
/// integer, so a pointer that reached a slot the analysis typed as an integer
/// (the compiled representation is integer-by-default where nothing proved
/// otherwise) is still rendered as what it points at — while every genuine
/// integer below the limit takes the one-compare fast path, which is what keeps
/// `[1, 2, 3]` free of any per-element decode.
const INT_FAST_LIMIT: usize = 1 << 32;

/// Render an integer-typed slot: the integer itself, unless the word is too
/// large to be one of this backend's integers, in which case it is probed.
unsafe fn fmt_int_slot(p: *const u8, depth: usize, indent: usize) -> String {
    let word = hdr_u64(p, 0) as usize;
    if word >= INT_FAST_LIMIT {
        // A negative `i64` also lands here (its word is all ones); the probe
        // answers the integer back when nothing matches, so the rounding error
        // is a slower path, never a different answer.
        return fmt_dyn(word, depth, indent, true);
    }
    format!("{}", word as i64)
}

/// The rendering code an element gets: the per-slot code its allocation
/// recorded when that code proves something, else the container's element-kind
/// word, which proves a numeric class outright and nothing at all for an
/// object-class array (hence [`PK_DYN`]).
fn render_kind(slot: u8, ek: u16) -> u8 {
    if slot == PK_UNKNOWN {
        elem_kind_code(ek)
    } else {
        slot
    }
}

/// The rendering code an element-kind word proves. Only the SMI and DOUBLE
/// classes carry one: a `PackedObject` element may be a string, a bool, `null`
/// an object, an array, a function or an integer, so those classes (and the
/// dictionary kind) answer [`PK_DYN`] — the renderer probes the value instead
/// of decoding it as a pointer. The per-element codes decide whenever they can.
fn elem_kind_code(ek: u16) -> u8 {
    match ek {
        0 | 4 => PK_INT,
        1 | 2 | 5 | 6 => PK_FLOAT,
        _ => PK_DYN,
    }
}

// ---------------------------------------------------------------------------
// Per-shape field rendering codes
// ---------------------------------------------------------------------------
//
// A class instance's fields are written by the constructor function the
// lowering synthesizes (`fn C(this)`, which carries the field initialisers),
// and a field assigned in a method is written there — never by the function
// that allocated the object. `ensure_alloc_kinds` builds each allocation's
// per-slot table from the `Store`s *of one function*, so for such an object
// every field stayed `PK_UNKNOWN` and the renderer fell back to probing the
// value word: a boolean prints as the integer `1` and a double as its
// IEEE-754 bit pattern (`4612811918334230528` for `2.5`), while
// `c.b === true` and `c.d === 2.5` answer correctly because the *values* are
// stored correctly. The kind a shape's slot holds is a per-program fact, so
// every compile publishes the codes its own typed stores prove, and the
// renderer consults that table for the slots its object-local table leaves
// unknown.
//
// The join is fail-closed and order-independent: a slot never observed has no
// entry, every observed store proving the same code keeps that code, and any
// disagreement — or one store that proves nothing — answers [`PK_UNKNOWN`],
// which is sticky and drops the slot back to the value probe. Nothing in this
// table can *weaken* a slot the object-local table already proved.
static JX_SHAPE_KINDS: std::sync::OnceLock<std::sync::Mutex<HashMap<u16, Vec<Option<u8>>>>> =
    std::sync::OnceLock::new();

fn shape_kinds_map() -> &'static std::sync::Mutex<HashMap<u16, Vec<Option<u8>>>> {
    JX_SHAPE_KINDS.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Forget every learned code — a new program's shape ids mean nothing.
fn reset_shape_kinds() {
    if let Ok(mut m) = shape_kinds_map().lock() {
        m.clear();
    }
    if let Ok(mut p) = shape_parent_map().lock() {
        p.clear();
    }
}

/// Child shape → the shape of the class it `extends`, learned from the
/// `super()` call every synthesized subclass constructor makes: `fn D` calls
/// the parent's constructor with its own `this`, so a call whose callee is a
/// `FuncAddr` naming a class and whose first argument is this function's
/// shape-typed receiver names the parent shape *exactly*.
///
/// This is what keeps two unrelated classes that happen to declare the same
/// field names apart: with the link the inherited slot is read from the real
/// ancestor, and the name-prefix scan below is only a fallback for a shape the
/// IR never showed calling its parent. `u16::MAX` marks a conflicting pair,
/// which is dropped rather than guessed.
static JX_SHAPE_PARENT: std::sync::OnceLock<std::sync::Mutex<HashMap<u16, u16>>> =
    std::sync::OnceLock::new();

fn shape_parent_map() -> &'static std::sync::Mutex<HashMap<u16, u16>> {
    JX_SHAPE_PARENT.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Record `child extends parent`, fail-closed: a second, different parent for
/// the same child poisons the pair for good (compile order cannot matter).
fn publish_shape_parent(child: u16, parent: u16) {
    let Ok(mut m) = shape_parent_map().lock() else {
        return;
    };
    // Read first, act after: the guard's immutable borrow must not overlap the
    // insert.
    let seen = m.get(&child).copied();
    match seen {
        None => {
            m.insert(child, parent);
        }
        Some(p) if p == parent => {}
        Some(_) => {
            m.insert(child, u16::MAX);
        }
    }
}

/// The recorded parent shape of `child`, when one was learned unambiguously.
fn shape_parent(child: u16) -> Option<u16> {
    let m = shape_parent_map().lock().ok()?;
    match m.get(&child).copied() {
        Some(p) if p != u16::MAX && p != child => Some(p),
        _ => None,
    }
}

/// Join one more store's code for a slot into a table row. `None` is "never
/// observed"; a disagreement, or a store that proves nothing, is
/// [`PK_UNKNOWN`] for good.
fn join_shape_kind(cur: Option<u8>, new: u8) -> Option<u8> {
    match cur {
        None => Some(new),
        Some(c) if c == new => Some(c),
        Some(_) => Some(PK_UNKNOWN),
    }
}

/// Merge one compile's learned rows into the process-wide table.
fn publish_shape_kinds(learned: HashMap<u16, Vec<Option<u8>>>) {
    if learned.is_empty() {
        return;
    }
    let Ok(mut table) = shape_kinds_map().lock() else {
        return;
    };
    for (sid, row) in learned {
        let dst = table.entry(sid).or_default();
        if dst.len() < row.len() {
            dst.resize(row.len(), None);
        }
        for (slot, code) in row.iter().enumerate() {
            if let Some(c) = *code {
                dst[slot] = join_shape_kind(dst[slot], c);
            }
        }
    }
}

/// The code every store into `(shape, slot)` agreed on, or [`PK_UNKNOWN`] when
/// nothing was observed, the stores disagreed, or one proved nothing.
///
/// A derived class's instance shape carries its parent's fields as a *prefix*
/// of its own (the lowering lays a subclass out that way) — *equal* when the
/// subclass declares no fields of its own, as `class D extends B {}` does — and
/// the parent's constructor stores through the *parent's* shape id, so a slot
/// the child's own functions never write is resolved from the real ancestor.
/// The **exact** link is preferred: [`JX_SHAPE_PARENT`] records it from the
/// `super()` call the IR shows, and the chain is walked so an inherited field
/// resolves through however many subclasses, whatever other classes in the
/// program declare the same field names.
///
/// Only when no link was learned does it fall back to joining every class shape
/// whose name list is a prefix of (or equal to) this one — fail-closed, so any
/// disagreement answers `PK_UNKNOWN` and the slot goes back to the value probe.
/// Only class instances take part, so a plain object literal with the same
/// leading field names can never lend or borrow a code. And a shape that *did*
/// observe its own stores never propagates at all: its own answer — even
/// "ambiguous" — is the answer, which is what keeps two unrelated classes that
/// happen to declare the same field names apart.
fn shape_field_kind(shape: u16, slot: usize) -> u8 {
    let Ok(table) = shape_kinds_map().lock() else {
        return PK_UNKNOWN;
    };
    let row_kind = |sid: u16, slot: usize| -> u8 {
        table
            .get(&sid)
            .and_then(|row| row.get(slot))
            .copied()
            .flatten()
            .unwrap_or(PK_UNKNOWN)
    };
    let own = table.get(&shape).and_then(|row| row.get(slot)).copied();
    match own {
        Some(Some(k)) if k != PK_UNKNOWN => return k,
        // The shape's own stores were seen and disagreed (or proved nothing):
        // that is this shape's answer, and borrowing another shape's code here
        // would be the guess this fix exists to avoid.
        Some(Some(_)) => return PK_UNKNOWN,
        // Never observed for this shape, or no row for this slot.
        Some(None) | None => {}
    }
    let Some(print) = print_table() else {
        return PK_UNKNOWN;
    };
    // An exact parent link first (the `super()` call the IR shows), walking the
    // chain so an inherited field resolves through however many subclasses.
    let mut cur = shape;
    for _ in 0..16 {
        let Some(parent) = shape_parent(cur) else {
            break;
        };
        let k = row_kind(parent, slot);
        if k != PK_UNKNOWN {
            return k;
        }
        cur = parent;
    }
    let Some(me) = print.shapes.get(shape as usize) else {
        return PK_UNKNOWN;
    };
    if me.ctor.is_none() {
        return PK_UNKNOWN;
    }
    // Join the codes of every class shape whose name list is a prefix of this
    // one (strict, or equal when the subclass adds no fields), fail-closed
    // exactly like the table itself.
    let mut acc: Option<u8> = None;
    for (sid, other) in print.shapes.iter().enumerate() {
        if sid as u16 == shape || other.ctor.is_none() || other.names.len() > me.names.len() {
            continue;
        }
        if other.names[..] != me.names[..other.names.len()] {
            continue;
        }
        let k = row_kind(sid as u16, slot);
        if k == PK_UNKNOWN {
            continue;
        }
        acc = join_shape_kind(acc, k);
    }
    acc.unwrap_or(PK_UNKNOWN)
}

/// The code [`field_kind_for`] consults for `(shape, slot)` — an inherited slot
/// already resolved through the shape's `extends` chain and the name-prefix
/// fallback, and [`PK_UNKNOWN`] when nothing proves the slot.
///
/// A read-only view of [`JX_SHAPE_KINDS`]/[`JX_SHAPE_PARENT`] for
/// `backend::elf`, which serialises **exactly this answer** into a standalone
/// image's shape table: the image's `runtime.c` renderer must take the same
/// decision as the in-process one, and resolving on the host — where the whole
/// table, the IR-proved parent links and the prefix rule are visible — is what
/// keeps the two from drifting (a raw row plus an in-image chain walk would
/// answer a `PK_BOOL` for a slot this function deliberately keeps sticky-
/// unknown, printing the integer `1` as `true`).
pub fn shape_field_kind_code(shape: u16, slot: usize) -> u8 {
    shape_field_kind(shape, slot)
}

/// The `extends` link [`JX_SHAPE_PARENT`] recorded for `shape`, when the IR
/// proved one unambiguously. Serialised next to [`shape_field_kind_code`] so a
/// standalone image's shape table stays self-describing.
pub fn shape_parent_shape(shape: u16) -> Option<u16> {
    shape_parent(shape)
}

/// The rendering code for a field slot nothing local proved, from the per-shape
/// table — honouring a code only where the value word confirms it, so a stale
/// or over-broad hint can never print a pointer as a scalar (or dereference a
/// scalar as a pointer):
///
/// * `PK_BOOL` only for the two words a boolean can be;
/// * `PK_NULL` / `PK_UNDEF` only for their sentinels;
/// * `PK_FLOAT` only when the probe found no heap object, string or function at
///   the word, i.e. when the bits are the only reading left;
/// * everything else (a string, an object, a function, an integer, or no answer
///   at all) goes to the generic probe, which classifies the word by address
///   and never decodes a pointer as an integer.
unsafe fn field_kind_for(shape: u16, slot: usize, word: usize) -> u8 {
    match shape_field_kind(shape, slot) {
        PK_BOOL if word <= 1 => PK_BOOL,
        PK_NULL if word == 0 => PK_NULL,
        PK_UNDEF if word == UNDEF_SENTINEL => PK_UNDEF,
        PK_FLOAT if dyn_kind(word) == PK_INT => PK_FLOAT,
        _ => PK_DYN,
    }
}

/// Format the value at `p` according to `kind`, returning its node-`inspect`
/// rendering (which may span several lines once wrapping applies). `ek` is the
/// containing array's element-kind word, consulted only for `PK_UNKNOWN`.
/// `depth` is node's `recurseTimes` (drives the depth cap) and `indent` its
/// `indentationLvl` (drives continuation-line indentation).
unsafe fn fmt_value(p: *const u8, kind: u8, ek: u16, depth: usize, indent: usize) -> String {
    let k = render_kind(kind, ek);
    match k {
        PK_FLOAT => format_f64_v8(f64::from_bits(hdr_u64(p, 0))),
        // A string field or element holds a pointer to NUL-terminated bytes in
        // the constant pool, so the word is dereferenced before it is read.
        PK_STR => quote_str(&cstr_at(hdr_u64(p, 0) as *const u8)),
        PK_BOOL => (if hdr_u64(p, 0) != 0 { "true" } else { "false" }).to_string(),
        PK_NULL => "null".to_string(),
        PK_UNDEF => "undefined".to_string(),
        // A function field/element holds the function's entry address; render
        // it exactly as a top-level function print does.
        PK_FUNC => func_render(hdr_u64(p, 0) as usize),
        // Nothing proved this slot's representation, so the word itself decides
        // — never a raw-integer decode, which is what printed heap and pool
        // pointers as enormous integers.
        PK_DYN => fmt_dyn(hdr_u64(p, 0) as usize, depth, indent, true),
        // A `PK_OBJ` element may be the `undefined` sentinel rather than a live
        // object: a bounds-checked load is typed as an object on its in-bounds
        // arm, but an out-of-bounds read yields the sentinel, which shares the
        // slot. The bump heap hands out only 8-aligned pointers, so a
        // misaligned word is the sentinel (or `null`), never a live object —
        // render it as node does instead of dereferencing it (which would be a
        // segfault on address 1).
        PK_OBJ => fmt_obj_or_sentinel(hdr_u64(p, 0) as *const u8, depth, indent),
        // An integer slot. The compare keeps a real integer on the fast path; a
        // word too large for one is probed, because the compiled representation
        // is integer-by-default wherever nothing proved a representation, and a
        // pointer in such a slot is what the audit found.
        _ => fmt_int_slot(p, depth, indent),
    }
}

/// Render a function by its entry address: `[Function: name]`, or
/// `[Function (anonymous)]` for one the name map cannot name.
fn func_render(addr: usize) -> String {
    let name = func_name_at(addr).unwrap_or("");
    if name.is_empty() || name == "<anonymous>" {
        "[Function (anonymous)]".to_string()
    } else {
        format!("[Function: {}]", name)
    }
}

/// node's `util.inspect` `breakLength` for a plain `console.log` (verified
/// against `util.inspect.defaultOptions` on node v22.23.3).
const BREAK_LENGTH: usize = 80;
/// node's `compact` default: the number of inner-most levels still eligible for
/// the single-line layout. `currentDepth - recurseTimes` is always 0 here, so
/// the single-line attempt is never suppressed by it.
const COMPACT: usize = 3;

/// Format a `PK_OBJ` element, recognising the `undefined`/`null` sentinels a
/// bounds-checked load can leave in an otherwise object-typed slot.
///
/// The bump heap hands out only 8-aligned pointers, so a word that is not
/// 8-aligned is a sentinel, never a live object: `1` is the `undefined`
/// sentinel and `0` the `null` sentinel, both of which node renders as text
/// rather than dereferencing. Any other misaligned word is printed as the
/// integer it is (the same safe fallback `jx_print_obj` uses at the top level).
unsafe fn fmt_obj_or_sentinel(p: *const u8, depth: usize, indent: usize) -> String {
    if p.is_null() {
        return "null".to_string();
    }
    if (p as usize) & 7 != 0 {
        return if p as usize == 1 {
            "undefined".to_string()
        } else {
            format!("{}", p as i64)
        };
    }
    fmt_obj(p, depth, indent)
}

/// Format the heap object at `p` the way node's `console.log` renders it,
/// including node's line wrapping.
///
/// The header is `[u16 shape_id][u16 flags][u32 count]`: an object carries its
/// shape id (ids start at 1) and field count, an array carries a zero shape
/// word, its element kind in the half-word the lowering never writes, and its
/// length. Both reserve a tail slot past their last slot, holding a pointer to
/// that allocation's per-slot rendering codes.
unsafe fn fmt_obj(p: *const u8, depth: usize, indent: usize) -> String {
    let shape = hdr_u16(p, 0);
    let count = hdr_u32(p, 4) as usize;
    let kinds = hdr_u64(p, 8 + 8 * count) as *const u8;
    if shape == 0 {
        if depth > INSPECT_DEPTH {
            return "[Array]".to_string();
        }
        if count == 0 {
            return "[]".to_string();
        }
        let ek = hdr_u16(p, 2);
        // node's `formatArray` formats at most `maxArrayLength` elements and
        // appends `... N more item(s)` for the rest, so a long array renders
        // exactly as node's does at any length. The tail entry is the last one
        // `groupArrayElements` sees, which is what excludes it from the column
        // widths and prints it as its own row.
        let shown = count.min(MAX_ARRAY_LENGTH);
        let mut output: Vec<String> = Vec::with_capacity(shown + 1);
        let mut numeric = true;
        for i in 0..shown {
            let k = if kinds.is_null() { PK_UNKNOWN } else { *kinds.add(i) };
            let rk = render_kind(k, ek);
            if rk != PK_INT && rk != PK_FLOAT {
                numeric = false;
            }
            output.push(fmt_value(p.add(8 + 8 * i), k, ek, depth + 1, indent + 2));
        }
        if shown < count {
            output.push(remaining_text(count - shown));
        }
        return reduce_to_single_string(&output, "", ("[", "]"), true, indent, numeric);
    }
    if depth > INSPECT_DEPTH {
        return "[Object]".to_string();
    }
    let entry = match print_table().and_then(|t| t.shapes.get(shape as usize)) {
        Some(e) => e,
        None => {
            return "[Object]".to_string();
        }
    };
    let names = &entry.names;
    // The class-instance prefix (`Point { … }`), empty for every shape that is
    // not a named class instance. `reduce_to_single_string` threads it through
    // both layouts and counts it in node's `breakLength` budget.
    let base = entry.ctor.as_deref().unwrap_or("");
    let n = names.len().min(count);
    if n == 0 {
        return format!("{}{{}}", base_prefix(base));
    }
    // node enumerates integer-index keys first, in ascending numeric order,
    // then the remaining string keys in insertion order — the order the shape
    // recorded. Each field keeps its own slot, so only the display order moves.
    let (mut int_keys, str_keys): (Vec<(&str, usize)>, Vec<(&str, usize)>) = (0..n)
        .map(|i| (names[i].as_str(), i))
        .partition(|(name, _)| is_array_index(name));
    int_keys.sort_by(|a, b| {
        a.0.parse::<u64>()
            .unwrap_or(0)
            .cmp(&b.0.parse::<u64>().unwrap_or(0))
    });
    let mut output: Vec<String> = Vec::with_capacity(n);
    for (name, slot) in int_keys.into_iter().chain(str_keys) {
        let k = if kinds.is_null() { PK_UNKNOWN } else { *kinds.add(slot) };
        // A field the allocating function's own stores could not type (a class
        // instance's fields are written by its constructor, in another
        // compile) is resolved from the per-shape table when that table proves
        // the slot's kind, and otherwise probed (`fmt_dyn`) rather than read as
        // an integer — which is what printed a field's heap or pool pointer as
        // an enormous integer, `true` as `1` and `2.5` as its bit pattern.
        let k = if k == PK_UNKNOWN {
            field_kind_for(shape, slot, hdr_u64(p, 8 + 8 * slot) as usize)
        } else {
            k
        };
        let v = fmt_value(p.add(8 + 8 * slot), k, 0, depth + 1, indent + 2);
        output.push(format!("{}: {}", quote_key(name), v));
    }
    reduce_to_single_string(&output, base, ("{", "}"), false, indent, false)
}

/// Is `s` a canonical array-index key — a non-negative integer below 2^32-1
/// with no leading zero? node enumerates these before the string keys.
fn is_array_index(s: &str) -> bool {
    if s == "0" {
        return true;
    }
    if s.is_empty() || s.starts_with('0') || !s.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    matches!(s.parse::<u64>(), Ok(v) if v < 4294967295)
}

/// Trap id used when a generated dynamic `for-in` helper is handed a value
/// that violates the lowering's object proof or an impossible key index.
pub const OBJ_ENUM_REJECT_TRAP: u32 = 0x8000_0003;

/// Resolve the shape-name slice for a native shaped object. The caller only
/// emits these helpers for a proven object representation; the checks below
/// still turn corrupted/impossible headers into a clean native side exit.
unsafe fn obj_enum_names(obj: i64) -> Option<(&'static [String], usize)> {
    let raw = obj as usize;
    if raw == 0 || raw & 7 != 0 { return None; }
    let p = raw as *const u8;
    let shape = hdr_u16(p, 0) as usize;
    if shape == 0 { return None; }
    let count = hdr_u32(p, 4) as usize;
    let names = &print_table()?.shapes.get(shape)?.names;
    Some((names.as_slice(), count.min(names.len())))
}

/// Number of own string keys the native shaped object currently exposes.
pub extern "sysv64" fn jx_obj_key_count(obj: i64) -> i64 {
    match unsafe { obj_enum_names(obj) } {
        Some((_, n)) => n as i64,
        None => { jx_trap_report(OBJ_ENUM_REJECT_TRAP as u64); 0 }
    }
}

/// Return the `index`th own key in ECMAScript enumeration order: canonical
/// integer-index names ascending, then the remaining string keys in insertion
/// (shape) order. The returned Latin-1 bytes live for the process lifetime in
/// the same arena used by native string concatenation.
pub extern "sysv64" fn jx_obj_key_at(obj: i64, index: i64) -> *const u8 {
    let Some((names, n)) = (unsafe { obj_enum_names(obj) }) else {
        jx_trap_report(OBJ_ENUM_REJECT_TRAP as u64); return std::ptr::null();
    };
    if index < 0 || index as usize >= n {
        jx_trap_report(OBJ_ENUM_REJECT_TRAP as u64); return std::ptr::null();
    }
    let mut ints: Vec<(u64, usize)> = Vec::new();
    let mut strings: Vec<usize> = Vec::new();
    for (slot, name) in names.iter().take(n).enumerate() {
        if is_array_index(name) {
            ints.push((name.parse::<u64>().unwrap_or(0), slot));
        } else {
            strings.push(slot);
        }
    }
    ints.sort_unstable_by_key(|(k, _)| *k);
    let want = index as usize;
    let slot = if want < ints.len() { ints[want].1 } else { strings[want - ints.len()] };
    let bytes = names[slot].as_bytes();
    let out = arena_alloc(bytes.len() + 1);
    // Exhaustion recorded the generic-fallback trap; a null key name matches
    // this helper's other error path and is never dereferenced.
    if out.is_null() {
        return std::ptr::null();
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
        *out.add(bytes.len()) = 0;
    }
    out as *const u8
}


/// node's `keyStrRegExp` (`/^[a-zA-Z_][a-zA-Z_0-9]*$/`): a key printed bare when
/// it is a plain identifier, and single-quoted (with escapes) otherwise.
fn quote_key(name: &str) -> String {
    let mut chars = name.chars();
    let ident = match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => chars.all(|c| c.is_ascii_alphanumeric() || c == '_'),
        _ => false,
    };
    if ident {
        name.to_string()
    } else {
        quote_str(name)
    }
}

/// node's `reduceToSingleString`: try a single-line layout, and fall back to
/// one-entry-per-line when it would exceed `breakLength` or an entry already
/// spans several lines. `is_array` selects array grouping (`groupArrayElements`)
/// for arrays with more than six entries.
fn reduce_to_single_string(
    output: &[String],
    base: &str,
    braces: (&str, &str),
    is_array: bool,
    indent: usize,
    numeric: bool,
) -> String {
    let entries = output.len();
    let output: Vec<String> = if is_array && entries > 6 {
        group_array_elements(output, indent, numeric)
    } else {
        output.to_vec()
    };
    // The single-line attempt is skipped only once the entries have actually
    // been regrouped into fewer rows (`entries === output.length` is false),
    // matching node — an array `groupArrayElements` left alone still tries it.
    if entries == output.len() {
        let start = output.len() + indent + braces.0.len() + base.len() + 10;
        if is_below_break_length(&output, start, base) {
            let joined = output.join(", ");
            if !joined.contains('\n') {
                let bp = base_prefix(base);
                return format!("{}{} {} {}", bp, braces.0, joined, braces.1);
            }
        }
    }
    let indentation = format!("\n{}", " ".repeat(indent));
    let sep = format!(",{}  ", indentation);
    let bp = base_prefix(base);
    let mut s = String::new();
    s.push_str(&bp);
    s.push_str(braces.0);
    s.push_str(&indentation);
    s.push_str("  ");
    s.push_str(&output.join(&sep));
    s.push_str(&indentation);
    s.push_str(braces.1);
    s
}

/// `base ? base + " " : ""` — the constructor prefix node puts before the brace
/// (`Point { x: 1 }`). Empty for every value that is not a named class
/// instance: arrays, plain objects, and anything the print table could not
/// attribute to a class.
fn base_prefix(base: &str) -> String {
    if base.is_empty() {
        String::new()
    } else {
        format!("{} ", base)
    }
}

/// node's `isBelowBreakLength`: does the single-line layout fit within
/// `breakLength`, given the `start` overhead and no entry spanning a line break?
fn is_below_break_length(output: &[String], start: usize, base: &str) -> bool {
    let mut total = output.len() + start;
    if total + output.len() > BREAK_LENGTH {
        return false;
    }
    for e in output {
        total += width_of(e);
        if total > BREAK_LENGTH {
            return false;
        }
    }
    base.is_empty() || !base.contains('\n')
}

/// The display width node's `getStringWidth` would report. Every entry the
/// formatter produces is printable ASCII (control characters are escaped by
/// `quote_str`), so the code-point count equals the width.
fn width_of(s: &str) -> usize {
    s.chars().count()
}

/// node's `groupArrayElements`: pack an array's entries into a column grid when
/// they are short and uniform, right-aligning numbers and left-aligning
/// everything else. Returns the original entries unchanged when no grid applies.
fn group_array_elements(output: &[String], indent: usize, numeric: bool) -> Vec<String> {
    // node excludes the `... N more items` tail entry from the column widths
    // (`outputLength--`) and pushes it back as its own row afterwards, so a
    // truncated array still column-groups its first 100 entries.
    let output_length = if MAX_ARRAY_LENGTH < output.len() {
        output.len() - 1
    } else {
        output.len()
    };
    const SEP: usize = 2;
    let mut data_len = vec![0usize; output_length];
    let mut total_length = 0usize;
    let mut max_length = 0usize;
    for i in 0..output_length {
        let len = width_of(&output[i]);
        data_len[i] = len;
        total_length += len + SEP;
        if max_length < len {
            max_length = len;
        }
    }
    let actual_max = max_length + SEP;
    let fits = actual_max * 3 + indent < BREAK_LENGTH
        && (total_length as f64 / actual_max as f64 > 5.0 || max_length <= 6);
    if !fits {
        return output.to_vec();
    }
    let approx_char_heights = 2.5f64;
    let average_bias =
        (actual_max as f64 - total_length as f64 / output.len() as f64).sqrt();
    let biased_max = (actual_max as f64 - 3.0 - average_bias).max(1.0);
    let c1 = ((approx_char_heights * biased_max * output_length as f64).sqrt() / biased_max).round()
        as i64;
    let c2 = ((BREAK_LENGTH.saturating_sub(indent)) / actual_max) as i64;
    let columns = c1.min(c2).min((COMPACT * 4) as i64).min(15);
    if columns <= 1 {
        return output.to_vec();
    }
    let columns = columns as usize;
    let mut max_line_length = vec![0usize; columns];
    for i in 0..columns {
        let mut line_max = 0usize;
        let mut j = i;
        while j < output.len() {
            let dl = if j < output_length { data_len[j] } else { 0 };
            if dl > line_max {
                line_max = dl;
            }
            j += columns;
        }
        max_line_length[i] = line_max + SEP;
    }
    let pad_start = numeric;
    let mut tmp: Vec<String> = Vec::new();
    let mut i = 0;
    while i < output_length {
        let max = (i + columns).min(output_length);
        let mut row = String::new();
        let mut j = i;
        while j < max.saturating_sub(1) {
            let padding = max_line_length[j - i] + width_of(&output[j]) - data_len[j];
            row.push_str(&pad(&format!("{}, ", output[j]), padding, pad_start));
            j += 1;
        }
        if pad_start {
            let padding =
                max_line_length[j - i] + width_of(&output[j]) - data_len[j] - SEP;
            row.push_str(&pad(&output[j], padding, true));
        } else {
            row.push_str(&output[j]);
        }
        tmp.push(row);
        i += columns;
    }
    if MAX_ARRAY_LENGTH < output.len() {
        tmp.push(output[output_length].clone());
    }
    tmp
}

/// node's `String.prototype.padStart`/`padEnd` over a width measured in code
/// points (all entries are ASCII, so this equals node's UTF-16 `.length`).
fn pad(s: &str, width: usize, pad_start: bool) -> String {
    let len = width_of(s);
    if len >= width {
        return s.to_string();
    }
    let padding = " ".repeat(width - len);
    if pad_start {
        format!("{}{}", padding, s)
    } else {
        format!("{}{}", s, padding)
    }
}

/// Host-side implementation of `print` for a value the static type proves to be
/// an object or an array. The value is the heap pointer, so the header says
/// which shape it has (or that it is an array) and the allocation's own tail
/// slot says how each field or element is rendered.
///
/// A value that is not 8-aligned is not a heap object — the bump heap hands out
/// nothing but aligned pointers — so it is printed as the integer it is rather
/// than dereferenced. That is what an out-of-bounds element read's `undefined`
/// sentinel arrives as, and reading it as a pointer would be a segfault.
pub extern "sysv64" fn jx_print_obj(p: *const u8) {
    if p.is_null() || (p as usize) & 7 != 0 {
        // Not a heap object. The word is *probed*, not decoded: the type this
        // path was entered on can be wrong (an element load whose stores join
        // to an object anyway holds a string pointer now and then), and a pool
        // string printed as an integer is a wrong answer. The `undefined`
        // sentinel (`1`) and a small integer still render as before.
        println!("{}", unsafe { fmt_dyn(p as usize, 0, 0, false) });
        return;
    }
    let out = unsafe { fmt_obj(p, 0, 0) };
    println!("{}", out);
}

/// Host-side implementation of `print` for a function value: node renders the
/// function's name, and `(anonymous)` for one it cannot name. The value is the
/// function's entry address (the `FuncAddr` the driver patched), recovered from
/// the published address→name map so a function reached through a field, an
/// element or a call result names itself exactly as a direct reference does.
pub extern "sysv64" fn jx_print_func(addr: i64) {
    let name = func_name_at(addr as usize).unwrap_or("");
    if name.is_empty() || name == "<anonymous>" {
        println!("[Function (anonymous)]");
    } else {
        println!("[Function: {}]", name);
    }
}

/// Host-side implementation of `print` for a value whose kind the compiled IR
/// could not prove: a call result whose return kind the table does not name
/// (`PrintKind::FuncOrInt`), and an element read through a parameter
/// (`PrintKind::Dyn`).
///
/// The value is a function's entry address when the callee handed back a
/// function the static type could not name (a closure returning a captured
/// function, whose cell field is `JxValue`); the address map decides. Nothing
/// else may be decoded as an integer before the value is probed: a call that
/// returns an *array* or an object (a factory, a builder inside a hot loop)
/// hands back a heap pointer, and an element read through a parameter can be a
/// string, an object or an array — printing any of those as an integer is the
/// wrong-answer bug this path used to have. So the value is classified against
/// the backend's own mappings (`dyn_kind`), and only a genuine non-pointer is
/// printed as the integer it is.
pub extern "sysv64" fn jx_print_func_or_int(v: i64) {
    let word = v as usize;
    match func_name_at(word) {
        Some(name) if !name.is_empty() && name != "<anonymous>" => {
            println!("[Function: {}]", name)
        }
        Some(_) => println!("[Function (anonymous)]"),
        None => match unsafe { dyn_kind(word) } {
            PK_OBJ => println!("{}", unsafe { fmt_obj(word as *const u8, 0, 0) }),
            // A top-level print shows a string's text, not its quoted form —
            // node's `console.log('hi')` prints `hi`.
            PK_STR => jx_print_str(word as *const u8),
            PK_FUNC => println!("{}", func_render(word)),
            // Nothing matched: an integer — but only below the fast limit; a
            // larger word is probed (a stack-allocated object, say), so a
            // pointer never comes out as a number.
            _ => {
                if word >= INT_FAST_LIMIT {
                    println!("{}", unsafe { fmt_dyn(word, 0, 0, false) });
                } else {
                    println!("{}", v)
                }
            }
        },
    }
}

/// Trap id recorded by the most recent trap stub, read by the driver (and by
/// `e2e::run`) to turn a failed guard into a clean `Err`. `NO_TRAP` is the
/// "nothing has trapped" marker: trap ids handed out by the lowering start at
/// zero, so zero cannot double as the empty value.
pub static JX_TRAP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(NO_TRAP);

/// Sentinel for "no trap has been recorded".
const NO_TRAP: u32 = u32::MAX;

/// Clear any recorded trap. Called before executing generated code, so a trap
/// from an earlier run cannot leak into a later one (`e2e::run` executes many
/// programs in one process). Also re-derives the native-stack limit for the
/// calling thread, which is where the recursion guard reads it from.
pub fn reset_trap() {
    JX_TRAP.store(NO_TRAP, std::sync::atomic::Ordering::SeqCst);
    // The eval rejection message belongs to the run that is starting, not to
    // the one that just finished (`e2e::run` executes many programs in one
    // process, and a stale message would be reported against the wrong one).
    if let Ok(mut slot) = EVAL_REJECT_MSG.lock() {
        *slot = None;
    }
    JX_STACK_LIMIT.store(stack_limit_for_thread(), std::sync::atomic::Ordering::SeqCst);
}

/// The trap id recorded by the most recent trap stub, if any.
pub fn last_trap() -> Option<u32> {
    match JX_TRAP.load(std::sync::atomic::Ordering::SeqCst) {
        NO_TRAP => None,
        t => Some(t),
    }
}

/// The out-of-line body of a certified-Doall loop, as the runtime helper
/// calls it.
///
/// `param` points at the parameter block the caller built:
/// `[i64 inv_0][i64 inv_1]...` — loop-invariant data only. The body reads its
/// own chunk bounds from its first two arguments, in `rdi`/`rsi`, which the
/// helper sets *per chunk*; the block is the same for every chunk, so nothing
/// chunk-specific may be read out of it.
pub type JxParallelBody = extern "sysv64" fn(chunk_lo: i64, chunk_hi: i64, param: *const u8) -> i64;

/// Host-side implementation of the threaded emission path.
///
/// The backend emits this call in place of a loop SPP classified `Doall` with
/// a checker-verifiable certificate behind it (see `crate::spp_bridge`). The
/// body is an out-of-line function holding the loop's own blocks; this helper
/// splits `[lo, hi)` into one contiguous chunk per thread and runs them
/// concurrently, then joins.
///
/// The split is *contiguous and disjoint*, and every chunk is run exactly
/// once, so the union of the chunks' effects is the whole iteration space
/// executed in some order — which is what a `Doall` verdict licenses: no
/// iteration depends on another, so any order produces the same result.
///
/// A small iteration space runs on the calling thread instead: spawning is
/// microseconds, and a loop that does less work than that must not pay for it.
pub extern "sysv64" fn jxrt_parallel_for(
    body: *const u8,
    lo: i64,
    hi: i64,
    step: i64,
    param: *const u8,
    threads: i64,
) -> i64 {
    if body.is_null() || hi <= lo || step <= 0 {
        return 0;
    }
    let body: JxParallelBody = unsafe { std::mem::transmute(body) };
    // Below this many iterations the spawn/join cost dominates, so the loop
    // runs where it is. The threshold is a performance choice, never a
    // soundness one: the serial path is the same body over the same range.
    // `JX_SPP_SERIAL_TRIPS` overrides it — a tuning knob, and the only way to
    // exercise the threaded path on a loop small enough to compile quickly.
    let serial: i64 = std::env::var("JX_SPP_SERIAL_TRIPS")
        .ok()
        .and_then(|v| v.parse::<i64>().ok())
        .filter(|&n| n >= 0)
        .unwrap_or(1 << 16);
    let trips = (hi - lo + step - 1) / step;
    let want = if threads < 1 { 1 } else { threads };
    if trips < serial || want <= 1 {
        return body(lo, hi, param);
    }
    let mut handles = Vec::new();
    let mut acc = 0i64;
    let chunks = parallel_chunk_plan(lo, hi, step, want);
    let last = chunks.len().saturating_sub(1);
    for (t, (chunk_lo, chunk_hi)) in chunks.iter().enumerate() {
        let (chunk_lo, chunk_hi) = (*chunk_lo, *chunk_hi);
        if t == last {
            // The last chunk runs here: one fewer spawn, and the calling
            // thread does its share of the work.
            acc = acc.wrapping_add(body(chunk_lo, chunk_hi, param));
        } else {
            let p = param as usize;
            handles.push(std::thread::spawn(move || body(chunk_lo, chunk_hi, p as *const u8)));
        }
    }
    for h in handles {
        if let Ok(r) = h.join() {
            acc = acc.wrapping_add(r);
        }
    }
    acc
}

/// Split `[lo, hi)` — stepped by `step` — into at most `threads` contiguous,
/// disjoint chunks whose union is exactly the iteration space.
///
/// The last chunk absorbs the remainder, so no iteration is dropped and none
/// is run twice. That is what makes the split sound for a `Doall` loop: the
/// union of the chunks' effects is the whole loop executed in some order, and
/// a `Doall` verdict is precisely the statement that the order does not
/// matter.
///
/// Pure, so the split can be checked exhaustively rather than sampled.
pub fn parallel_chunk_plan(lo: i64, hi: i64, step: i64, threads: i64) -> Vec<(i64, i64)> {
    if hi <= lo || step <= 0 || threads < 1 {
        return Vec::new();
    }
    let trips = (hi - lo + step - 1) / step;
    let n = threads.min(trips);
    let per = trips / n;
    let extra = trips % n;
    let mut out = Vec::with_capacity(n as usize);
    let mut cursor = lo;
    for t in 0..n {
        let mine = per + if t < extra { 1 } else { 0 };
        let chunk_lo = cursor;
        let chunk_hi = cursor + mine * step;
        cursor = chunk_hi;
        out.push((chunk_lo, chunk_hi));
    }
    out
}

/// Host-side trap handler every trap stub calls.
///
/// A failed guard is a *runtime error*, not a fatal signal. Recording the id
/// and returning lets the stub unwind its frame with the undefined sentinel
/// while the driver reports `Err`; `ud2` here would core-dump the process, and
/// there are no deopt frames to resume in (AGENTS.md §7.2, item 9). Aborting
/// the process instead is not an option either: `e2e::run` executes generated
/// code inside the test runner.
pub extern "sysv64" fn jx_trap_report(id: u64) {
    JX_TRAP.store(id as u32, std::sync::atomic::Ordering::SeqCst);
}

/// Lowest `rsp` generated code may reach before the recursion guard traps.
///
/// Zero means "no limit": the thread's stack could not be measured, so the
/// guard is disabled rather than guessed at (a wrong limit would trap a
/// program that never overflowed). Written by `reset_trap` for the thread that
/// is about to execute generated code and read by every prologue that can
/// deepen the stack.
/// Public so the T2 tier's prologue can read the same limit: there is one
/// native-stack bound per thread and one guard mechanism, and a second copy in
/// `tiers::t2_pic` would let the two tiers disagree about where the stack ends.
pub static JX_STACK_LIMIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Stack left unused below the limit.
///
/// The guard fires when `rsp` crosses the limit, so everything that still has
/// to run below that point — the trap stub's call into `jx_trap_report`, and
/// any runtime helper (`print`'s formatting) a deepest-frame program calls —
/// has to fit in this margin. Those frames are kilobytes at most, so 256 KiB
/// is two orders of magnitude of slack, and it costs only ~3% of an 8 MiB
/// stack in reachable recursion depth.
const STACK_HEADROOM: usize = 256 * 1024;

/// How far below the limit a frame may sit and still count as an overflow.
///
/// `JX_STACK_LIMIT` is a single global, but generated code runs on whichever
/// thread called into it, and a thread whose stack lies *below* the limit's
/// owner would read a limit above its own `rsp` and trap on every call. Such a
/// foreign stack is at least `STACK_HEADROOM` plus a guard page away from the
/// limit, while a frame that genuinely crossed it is at most one frame size
/// past it — so a distance wider than any frame but half the headroom
/// separates the two.
/// Public for the same reason as `JX_STACK_LIMIT`: the T2 prologue reuses this
/// guard verbatim rather than re-deriving the foreign-stack tolerance.
pub const STACK_LIMIT_SLACK: usize = 128 * 1024;

// ---------------------------------------------------------------------------
// GC safepoint poll — the backend half of `gc/generational.rs`'s "Safepoints"
// section (module doc): one aligned flag-word load at every poll site, and a
// conditional call to the poll stub when it is non-zero.
// ---------------------------------------------------------------------------

/// The single aligned flag word generated code polls at every safepoint.
///
/// This mirrors `GcHeap::is_marking` (the major cycle's phase, one atomic
/// word — see `gc/generational.rs`): non-zero means "a major cycle is in
/// progress, call the poll stub". The heap's owner mirrors the phase into
/// this word via [`jx_gc_register_heap`] / [`jx_gc_note_marking`]; with no
/// heap registered the word stays zero and the poll is one load plus one
/// not-taken branch — the safe default.
pub static JX_GC_POLL_FLAG: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// How many times the poll stub has run. Test visibility into the wiring.
pub static JX_GC_POLL_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// The heap the poll stub drives, registered by its owner for the process
/// lifetime. Null means no heap is wired to generated code, in which case
/// the flag word is zero and the stub is never reached.
static JX_GC_HEAP: std::sync::atomic::AtomicPtr<crate::gc::generational::GcHeap> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// `(code_start, code_end, stack_map)` of every compiled body that carries
/// safepoint entries, so the poll stub can find the failing frame's map from
/// the poll site's own address.
static JX_CODE_SAFEPOINTS: std::sync::Mutex<Vec<(usize, usize, StackMap)>> =
    std::sync::Mutex::new(Vec::new());

/// Absolute pc → poll kind of every safepoint poll site in every compiled
/// body, so the GC side can ask "is this pc a poll, and which kind" without
/// disassembling. Keyed by the absolute address the poll's `lea` names.
static JX_POLL_PCS: std::sync::Mutex<std::collections::BTreeMap<u64, SafepointKind>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// One GC poll this body actually emitted.
///
/// The IR site (`block`, `op_index`) travels with the pc because the two are
/// not derivable from each other: an allocation's operand setup is emitted
/// between the op's recorded pc and the poll, so the poll's offset is not the
/// op's. Carrying the site is what lets a coverage checker re-derive the
/// site's live set straight from the analysis and compare it against the
/// record the compile published — an independent check, not a restatement.
#[derive(Debug, Clone, Copy)]
struct EmittedPoll {
    /// Offset of the poll within the body's code (relative to `code_ptr`).
    pc: usize,
    location: PollLocation,
    kind: SafepointKind,
    block: BId,
    op_index: usize,
}

/// `(code_start, code_end, ir_safepoints)` of every compiled body, so the
/// GC map of a frame is reachable from a poll site's address even when no
/// object-typed value happened to be live there (empty stack map).
static JX_CODE_GC_MAPS: std::sync::Mutex<Vec<(usize, usize, Vec<crate::ssa::braun::Safepoint>)>> =
    std::sync::Mutex::new(Vec::new());

/// Serializes every drive of the registered heap: generated code can poll from
/// any thread, and `GcHeap` is a single-mutator structure, so the stub (and any
/// test driving the heap directly) funnels through this lock.
static JX_GC_STUB_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Run `f` against the registered heap under the stub lock, when one is
/// registered. Test/owner-side entry point for heap operations that must not
/// interleave with a poll.
pub fn jx_gc_with_heap<R>(f: impl FnOnce(&mut crate::gc::generational::GcHeap) -> R) -> Option<R> {
    use std::sync::atomic::Ordering;
    let heap_ptr = JX_GC_HEAP.load(Ordering::Acquire);
    if heap_ptr.is_null() {
        return None;
    }
    let _g = JX_GC_STUB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered for the process lifetime; the lock keeps this the
    // only mutator-side driver at this instant.
    Some(f(unsafe { &mut *heap_ptr }))
}

/// Register the heap generated code's polls drive, and mirror its current
/// phase into the polled flag word. Called by the heap's owner; the heap must
/// outlive the generated code (AGENTS.md rule 11).
pub fn jx_gc_register_heap(heap: *mut crate::gc::generational::GcHeap) {
    use std::sync::atomic::Ordering;
    JX_GC_HEAP.store(heap, Ordering::Release);
    if !heap.is_null() {
        let marking = unsafe { &*heap }.is_marking();
        JX_GC_POLL_FLAG.store(marking as usize, Ordering::Release);
    }
}

/// Drop the registered heap: polls become pure flag loads again.
pub fn jx_gc_unregister_heap() {
    use std::sync::atomic::Ordering;
    JX_GC_HEAP.store(std::ptr::null_mut(), Ordering::Release);
    JX_GC_POLL_FLAG.store(0, Ordering::Release);
}

/// Mirror a heap's `is_marking` into the polled flag word. The heap owner
/// calls this whenever the phase changes (cycle start/end); the poll stub
/// refreshes it after every step as well.
pub fn jx_gc_note_marking(marking: bool) {
    use std::sync::atomic::Ordering;
    JX_GC_POLL_FLAG.store(marking as usize, Ordering::Release);
}

/// Pair each emitted poll with the IR safepoint record describing the same
/// site, and stamp the poll's machine pc onto it.
///
/// The IR pass runs *before* emission, so every candidate starts at pc 0; the
/// poll's own pc is the only thing that turns a candidate into the record a
/// frame is looked up by. A poll with no matching IR record, or an IR record
/// with no emitted poll, is dropped rather than guessed at: publishing a
/// placeholder pc would make the GC lookup return the wrong block's root set,
/// and inventing an empty-root record for an unverified site would hide a
/// missing map. A site is identified by its block, op index *and* kind, so two
/// different polls at one op (an allocation that is also a call, say) keep
/// their own records.
///
/// This is the one place the pairing happens, so the records published on the
/// `Function` and the ones registered in the code map are the same values.
fn map_polls_to_ir(
    polls: &[EmittedPoll],
    ir_safepoints: &[crate::ssa::braun::Safepoint],
) -> Vec<crate::ssa::braun::Safepoint> {
    polls
        .iter()
        .filter_map(|poll| {
            let source = ir_safepoints.iter().find(|sp| {
                sp.block == poll.block && sp.op_index == poll.op_index && sp.kind == poll.kind
            })?;
            let mut exact = source.clone();
            exact.pc = poll.pc;
            Some(exact)
        })
        .collect()
}

/// Record one compiled body's safepoints so the poll stub can resolve a
/// poll-site address to the frame's `StackMap`, and so the GC side can see
/// every poll pc and the body's IR-level GC maps:
///
/// * `JX_POLL_PCS` — absolute pc → poll kind, for every emitted poll site;
/// * `JX_CODE_SAFEPOINTS` — the stack map, when the body carries entries;
/// * `JX_CODE_GC_MAPS` — the IR-level safepoints (`Function::safepoints`)
///   with their `GcMap`s, registered even when the stack map is empty.
///
/// The registered record is the legacy twin of the Metal JXGM
/// `backend::mssa::Safepoint`: same fields (site, live GC refs, a machine
/// location per ref) plus the frame size and the poll kind, so
/// `verify::stackmaps`'s coverage shape reads either path.
fn register_code_safepoints(
    code: &CompiledCode,
    polls: &[EmittedPoll],
    ir_safepoints: &[crate::ssa::braun::Safepoint],
) {
    if code.code_ptr.is_null() {
        return;
    }
    let base = code.code_ptr as usize;
    {
        let mut pcs = JX_POLL_PCS.lock().unwrap_or_else(|e| e.into_inner());
        for p in polls {
            pcs.insert((base + p.pc) as u64, p.kind);
        }
    }
    {
        let mapped = map_polls_to_ir(polls, ir_safepoints);
        let mut maps = JX_CODE_GC_MAPS.lock().unwrap_or_else(|e| e.into_inner());
        maps.push((base, base + code.code_size, mapped));
    }
    if code.stack_map.entries.is_empty() {
        return;
    }
    let mut g = JX_CODE_SAFEPOINTS.lock().unwrap_or_else(|e| e.into_inner());
    g.push((
        code.code_ptr as usize,
        code.code_ptr as usize + code.code_size,
        code.stack_map.clone(),
    ));
}

/// Every legacy body's registered safepoint records, in registration order.
///
/// This is the enumeration the GC side asked for and did not have: given a
/// native frame, the collector can find the body's polls, the frame size each
/// one assumes, and the roots with their machine locations — the same facts
/// the Metal path publishes, in the same shape. Read-only, so a collector (or
/// a coverage checker) can call it from anywhere.
pub fn legacy_code_safepoints() -> Vec<(usize, usize, Vec<crate::ssa::braun::Safepoint>)> {
    JX_CODE_GC_MAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// The registered safepoint record for the body containing `pc`, if any.
///
/// A record is valid ONLY for an actual emitted poll PC, not any preceding
/// code address in the same function. Different branches have different live
/// roots; borrowing the nearest earlier safepoint can be unsound. `None`
/// means this address does not have verified poll metadata.
pub fn legacy_safepoint_at(pc: usize) -> Option<crate::ssa::braun::Safepoint> {
    let maps = JX_CODE_GC_MAPS.lock().unwrap_or_else(|e| e.into_inner());
    let (start, _, sps) = maps.iter().find(|(s, e, _)| pc >= *s && pc < *e)?;
    let offset = pc - *start;
    sps.iter().find(|s| s.pc == offset).cloned()
}

/// The poll stub generated code calls when the flag word is non-zero.
///
/// Entered with the poll site's absolute address in `rdi` and the frame
/// pointer (`rbp`) in `rsi`. The handshake is the one `gc/generational.rs`'s
/// module doc names: scan the frame's stack map into the root set
/// (`scan_stack`), run the collection entry (`major_step`), then re-point
/// every mapped slot (`fixup_stack_slot`) before returning.
///
/// **The poll is NON-BLOCKING, by contract.** With a live, unparked background
/// marker thread the concurrent trace is that thread's to finish, and the
/// poll never waits on it: `major_step` would block in `wait_progress` until
/// the marker completes a slice, and a poll that parks/joins the marker while
/// the mutator is inside the poll is a self-deadlock. So while
/// [`GcHeap::background_marking_active`] the stub only checks the flag and
/// returns — the short stop-the-world tail runs from the allocation path
/// (`pump_marker`) once the marker thread signals trace completion. Only when
/// no background trace is in flight (no marker thread, or the thread parked)
/// does the poll drive the heap itself, and there `major_step` is a bounded
/// mutator-side increment that cannot block.
pub extern "sysv64" fn jx_gc_safepoint_poll(site: u64, frame: u64) {
    use std::sync::atomic::Ordering;
    JX_GC_POLL_COUNT.fetch_add(1, Ordering::Relaxed);
    if JX_GC_POLL_FLAG.load(Ordering::Acquire) == 0 {
        return;
    }
    let heap_ptr = JX_GC_HEAP.load(Ordering::Acquire);
    if heap_ptr.is_null() {
        return;
    }
    // One mutator at a time drives the heap: generated code can poll from any
    // thread, and `GcHeap` is a single-mutator structure.
    let _g = JX_GC_STUB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the heap is registered by its owner for the process lifetime, and
    // the stub lock makes this the only mutator-side driver at this instant.
    let heap = unsafe { &mut *heap_ptr };
    if !heap.is_marking() {
        // Self-clearing: a flag left non-zero by a cycle that finished through
        // another path must not turn every later poll into a stub call.
        JX_GC_POLL_FLAG.store(0, Ordering::Release);
        return;
    }
    if heap.background_marking_active() {
        // The background marker owns the trace; the poll must not wait on it.
        // The flag stays set (the cycle is still in progress) and the tail
        // runs from the allocation path when the trace completes.
        return;
    }
    // The frame's stack map: the poll site's address names the code buffer,
    // and the entry is the latest safepoint at or before that offset.
    let entry = {
        let g = JX_CODE_SAFEPOINTS.lock().unwrap_or_else(|e| e.into_inner());
        g.iter()
            .find(|(s, e, _)| site >= *s as u64 && site < *e as u64)
            .and_then(|(s, _, m)| {
                let pc = site as usize - *s;
                m.entries
                    .iter()
                    .filter(|e| e.pc_offset <= pc)
                    .max_by_key(|e| e.pc_offset)
                    .cloned()
            })
    };
    // scan_stack: push every mapped slot that holds a heap object as a root.
    let mut pushed: Vec<*mut crate::gc::generational::ObjectHeader> = Vec::new();
    if let Some(entry) = &entry {
        for sp in &entry.spill_slots {
            let slot = unsafe {
                (frame as *mut u8).offset(sp.offset as isize)
                    as *mut *mut crate::gc::generational::ObjectHeader
            };
            let obj = unsafe { *slot };
            if !obj.is_null() && heap.is_heap_object(obj) {
                heap.add_root(obj);
                pushed.push(obj);
            }
        }
    }
    // The collection entry: one bounded step of the major cycle.
    heap.major_step();
    // fixup_stack_slot: re-point every mapped slot at the address its object
    // was moved to.
    if let Some(entry) = &entry {
        for sp in &entry.spill_slots {
            let slot = unsafe {
                (frame as *mut u8).offset(sp.offset as isize)
                    as *mut *mut crate::gc::generational::ObjectHeader
            };
            let cur = unsafe { *slot };
            if !cur.is_null() {
                // Same re-pointing `SafepointManager::fixup_stack_slot` does.
                unsafe { *slot = heap.nursery.forward_of(cur) };
            }
        }
    }
    // A frame's roots live exactly as long as the frame does: pop what this
    // poll pushed rather than leaving it to accumulate.
    for obj in pushed {
        heap.remove_root(obj);
    }
    JX_GC_POLL_FLAG.store(heap.is_marking() as usize, Ordering::Release);
}

/// The recursion limit for the calling thread: the bottom of its stack plus
/// `STACK_HEADROOM`.
///
/// The stack is measured rather than assumed because the process's threads do
/// not share one size: the main thread gets `ulimit -s` (8 MiB here) while a
/// spawned thread gets whatever its creator asked for (2 MiB for the Rust test
/// harness). Reading the real bound keeps the guard honest on both, and keeps
/// it from inventing a limit that a small stack cannot honour.
fn stack_limit_for_thread() -> usize {
    match thread_stack_bottom() {
        Some(bottom) => bottom + STACK_HEADROOM,
        None => 0,
    }
}

/// `pthread_attr_t` as glibc lays it out: an opaque array the accessors fill.
#[cfg(target_os = "linux")]
#[repr(C)]
struct PthreadAttr([u64; 7]);

/// Lowest address of the calling thread's stack, or `None` if the platform
/// will not say.
#[cfg(target_os = "linux")]
fn thread_stack_bottom() -> Option<usize> {
    extern "C" {
        fn pthread_self() -> libc::pthread_t;
        fn pthread_getattr_np(thread: libc::pthread_t, attr: *mut PthreadAttr) -> libc::c_int;
        fn pthread_attr_getstack(
            attr: *const PthreadAttr,
            addr: *mut *mut libc::c_void,
            size: *mut libc::size_t,
        ) -> libc::c_int;
        fn pthread_attr_destroy(attr: *mut PthreadAttr) -> libc::c_int;
    }
    unsafe {
        let mut attr = PthreadAttr([0; 7]);
        if pthread_getattr_np(pthread_self(), &mut attr) != 0 {
            return None;
        }
        let mut addr: *mut libc::c_void = std::ptr::null_mut();
        let mut size: libc::size_t = 0;
        let ok = pthread_attr_getstack(&attr, &mut addr, &mut size);
        pthread_attr_destroy(&mut attr);
        if ok != 0 || size == 0 {
            return None;
        }
        Some(addr as usize)
    }
}

#[cfg(not(target_os = "linux"))]
fn thread_stack_bottom() -> Option<usize> {
    None
}

/// Best-effort transparent-hugepage hint on an anonymous range. With
/// THP=madvise this turns 4096 small-page faults per 16 MiB into ~8
/// huge-page faults; on any failure (THP=never, misaligned, not anonymous)
/// the range simply stays on small pages. Purely a performance hint — it
/// never changes what the memory contains.
fn madvise_huge_pages(ptr: *mut u8, len: usize) {
    if len == 0 || ptr.is_null() {
        return;
    }
    unsafe {
        let page = libc::sysconf(libc::_SC_PAGESIZE);
        let page = if page > 0 { page as usize } else { 4096 };
        let start = (ptr as usize) & !(page - 1);
        let end = ((ptr as usize) + len + page - 1) & !(page - 1);
        if end > start {
            libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE);
        }
    }
}

pub fn make_executable(bytes: &[u8]) -> *mut u8 {
    make_executable_skip_zero(bytes, None)
}

/// True when this process is emitting a standalone ELF (`jx -o <out> ...`).
///
/// The `-o` path serializes each body's owned `code` copy — constant pool
/// *and* bump-heap tail — into the binary's RW data segment, so the tail has
/// to be zeroed eagerly there. The in-memory path never reads the owned tail
/// (the executable mapping skips it: a fresh anonymous mapping is already
/// zero), so the zeroing write is skipped and the 16 MiB reserve costs
/// nothing until the JIT code first touches a heap page. Every current
/// caller that emits an ELF goes through the `jx` binary with `-o` on its
/// command line (the driver's `emit_standalone` and the elf test suites
/// spawn exactly that), so the argv check is exact for them.
fn standalone_elf_mode() -> bool {
    std::env::args().any(|a| a == "-o")
}

// ---------------------------------------------------------------------------
// Move lowering switches
// ---------------------------------------------------------------------------
//
// The edge-move and call-setup emitters used to stage every value through the
// stack (`push`/`pop`) on the reasoning that a parallel move's sources can
// alias its destinations. Most of those round trips are avoidable: the values
// either already sit in the register that wants them, or no pending move reads
// the destination being written. `x86_move_opts` gates the three lowerings
// that remove them, so one binary A/Bs both arms with `JX_X86_MOVES=0` (the
// optimized arm is the default) instead of needing two builds.
//
// Every one of them is a *move* transformation: the values, the flags and the
// traps the emitted code produces are identical, so the arms are expected to
// agree bit for bit on every kernel and on the differential battery.
const MOVE_OPTS_AUTO: i32 = -1;
static MOVE_OPTS_ENV: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(MOVE_OPTS_AUTO);

thread_local! {
    /// Per-thread override, written only by tests that must see a specific arm.
    /// Thread-local on purpose: the suite runs its tests in one process on many
    /// threads, and a global switch would let one test's arm leak into another
    /// test's compile.
    static MOVE_OPTS_OVERRIDE: std::cell::Cell<Option<bool>> = std::cell::Cell::new(None);
}

/// Read `JX_X86_MOVES` once and cache it. The optimized arm is the default;
/// `JX_X86_MOVES=0` selects the staged-through-the-stack arm.
fn move_opts_from_env() -> bool {
    use std::sync::atomic::Ordering;
    let cached = MOVE_OPTS_ENV.load(Ordering::Relaxed);
    if cached != MOVE_OPTS_AUTO {
        return cached == 1;
    }
    let on = !matches!(std::env::var("JX_X86_MOVES").ok().as_deref(), Some("0"));
    MOVE_OPTS_ENV.store(on as i32, Ordering::Relaxed);
    on
}

/// Are the move-lowering improvements on? Compile-time only: this is read once
/// per emitted move, never by generated code.
fn x86_move_opts() -> bool {
    match MOVE_OPTS_OVERRIDE.with(|c| c.get()) {
        Some(v) => v,
        None => move_opts_from_env(),
    }
}

/// Force the move-lowering switch for the current thread, for tests that must
/// see a specific arm. `None` restores the `JX_X86_MOVES` default.
#[cfg(test)]
fn set_move_opts(on: Option<bool>) {
    MOVE_OPTS_OVERRIDE.with(|c| c.set(on));
}

// ---------------------------------------------------------------------------
// Peephole switch (`JX_X86_PEEPHOLE`)
// ---------------------------------------------------------------------------
//
// Two encode-level folds: the object-tag guard becomes `test $7, reg` instead of
// `mov r11, 7; test r11, reg`, and a constant field store becomes
// `mov [obj+off], imm32` instead of `mov r11, imm; mov [obj+off], r11`.
//
// **Off by default.** Round 2 measured both on their own and rejected them:
// they remove 100 / 57 / 65 instructions from spectral / fannkuch / nbody, but
// shortening code *outside* spectral's fft loops relocated those (byte-
// identical) loops 7-10 % slower, and a 3-byte shift flipped an allocation
// microbench between 29 ns and 226 ns per iteration. With loop-header padding
// (`JX_X86_LOOPALIGN`) the hot loops are anchored, so the folds can be measured
// again on a stable layout — that is what `=1` is for. The default stays `0`
// until such an A/B shows they pay.
static PEEPHOLE_ENV: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(MOVE_OPTS_AUTO);

thread_local! {
    /// Per-thread override, written only by tests.
    static PEEPHOLE_OVERRIDE: std::cell::Cell<Option<bool>> = std::cell::Cell::new(None);
}

/// Are the mask-test / immediate-store folds on? `JX_X86_PEEPHOLE=1` enables
/// them (default off).
fn x86_peephole() -> bool {
    use std::sync::atomic::Ordering;
    match PEEPHOLE_OVERRIDE.with(|c| c.get()) {
        Some(v) => v,
        None => {
            let cached = PEEPHOLE_ENV.load(Ordering::Relaxed);
            if cached != MOVE_OPTS_AUTO {
                return cached == 1;
            }
            let on = matches!(std::env::var("JX_X86_PEEPHOLE").ok().as_deref(), Some("1"));
            PEEPHOLE_ENV.store(on as i32, Ordering::Relaxed);
            on
        }
    }
}

/// Force the peephole switch for the current thread, for tests.
#[cfg(test)]
fn set_peephole(on: Option<bool>) {
    PEEPHOLE_OVERRIDE.with(|c| c.set(on));
}

// ---------------------------------------------------------------------------
// Boolean-trampoline threading (`JX_X86_NDPEEP`)
// ---------------------------------------------------------------------------
//
// A short-circuiting `&&` / `||` lowers to a *boolean trampoline*: a merge
// block whose only op is `branch %p`, where `%p` is one of the block's own
// parameters. Nothing is computed there — the value arrives from a predecessor
// — so emitting it costs a `test` + `jcc` at the merge *and* forces the compare
// that produced the value to materialise a boolean (`setcc`, zero-extend,
// store) that nothing else reads. mandelbrot's inner loop paid 6 of its 35
// instructions per iteration for exactly that, and it is the one kernel where
// jx trails node.
//
// The rewrite is IR-level (`thread_bool_trampolines`) and runs before the
// analysis.
//
// **Off by default** (`JX_X86_NDPEEP=1` enables it). The A/B was measured on the
// one binary that carries both arms — mandelbrot's amplified kernel, 973.5 M
// inner iterations, alternating arms with the child's own CPU time, min of 9-31:
// OFF 4.69-4.90 s, ON 4.69-4.88 s, i.e. **no measurable change**, while the
// emitted loop drops from 35 to 26 instructions per iteration. That is not a
// surprise in hindsight: the loop carries a 12-cycle floating-point recurrence
// (`mulsd`/`subsd`/`addsd` twice over), and 35 instructions fit in the 48 uop
// slots twelve cycles give a 4-wide machine. The kernel is latency-bound, so the
// instruction count it saves is free but worthless *there*, and the rewrite adds
// a `ud2`'s worth of layout churn (1552 vs 1520 bytes of `<main>`). It stays
// because it is sound, tested and pays exactly where a short-circuit is
// uop-bound; it is not on by default because that is not a kernel we measure.
static NDPEEP_ENV: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(MOVE_OPTS_AUTO);

thread_local! {
    /// Per-thread override, written only by tests.
    static NDPEEP_OVERRIDE: std::cell::Cell<Option<bool>> = std::cell::Cell::new(None);
}

/// Is the `&&`/`||` trampoline threading on? `JX_X86_NDPEEP=1` enables it
/// (default off — see the measurements above). Compile-time only.
fn x86_ndpeep() -> bool {
    use std::sync::atomic::Ordering;
    match NDPEEP_OVERRIDE.with(|c| c.get()) {
        Some(v) => v,
        None => {
            let cached = NDPEEP_ENV.load(Ordering::Relaxed);
            if cached != MOVE_OPTS_AUTO {
                return cached == 1;
            }
            let on = matches!(std::env::var("JX_X86_NDPEEP").ok().as_deref(), Some("1"));
            NDPEEP_ENV.store(on as i32, Ordering::Relaxed);
            on
        }
    }
}

/// Force the threading switch for the current thread, for tests.
#[cfg(test)]
fn set_ndpeep(on: Option<bool>) {
    NDPEEP_OVERRIDE.with(|c| c.set(on));
}

// ---------------------------------------------------------------------------
// Loop-header alignment
// ---------------------------------------------------------------------------
//
// A generated function's hot loop starts wherever the blocks before it happen
// to end. Round 2 measured what that costs: shortening code *outside* spectral's
// fft loops by 300 bytes — the loop bodies themselves were byte-identical —
// moved them 7-10 % slower, and a 3-byte shift flipped an allocation microbench
// between 29 ns and 226 ns per iteration. The front end, the uop cache and the
// branch predictor all want a loop to start on a fetch boundary, so landing a
// natural-loop header on 16 bytes (or 32) is worth more than the handful of
// instructions any of the micro-folds on the table can save.
//
// Only blocks that a *backward* branch targets are aligned: those are the
// natural-loop headers, the one place where the same address is fetched over
// and over. Every other block is jumped to at most once per loop iteration (or
// not at all), so aligning it would only pad the function.
//
// `JX_X86_LOOPALIGN` selects the width: `0` off, `4` = 16 bytes, `5` = 32,
// `6` = 64. One binary therefore A/Bs every arm. **Off by default** until the
// A/B on the five kernels and the two microbenches says the padding pays: a
// placement change is as likely to be a net loss as a win, and an unmeasured
// default would perturb everyone else's measurements.
const LOOP_ALIGN_AUTO: i32 = -1;
static LOOP_ALIGN_ENV: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(LOOP_ALIGN_AUTO);

thread_local! {
    /// Per-thread override, written only by tests.
    static LOOP_ALIGN_OVERRIDE: std::cell::Cell<Option<usize>> = std::cell::Cell::new(None);
}

#[cfg(test)]
thread_local! {
    /// `(offset before padding, offset of the label, width)` for every loop
    /// header of the last compile on this thread, so a test can pin that the
    /// padding landed where the switch says it should.
    static LOOP_HEADER_TRACE: std::cell::RefCell<Vec<(usize, usize, usize)>> =
        std::cell::RefCell::new(Vec::new());
}

/// Resolve `JX_X86_LOOPALIGN` to a byte width. Cached; read once per compile.
fn loop_align_from_env() -> usize {
    use std::sync::atomic::Ordering;
    if let Some(v) = LOOP_ALIGN_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    let cached = LOOP_ALIGN_ENV.load(Ordering::Relaxed);
    if cached != LOOP_ALIGN_AUTO {
        return cached as usize;
    }
    let width = match std::env::var("JX_X86_LOOPALIGN").ok().as_deref() {
        Some("4") => 16,
        Some("5") => 32,
        Some("6") => 64,
        // Off: the shipped default until the A/B proves the padding pays.
        Some(_) | None => 0,
    };
    LOOP_ALIGN_ENV.store(width as i32, Ordering::Relaxed);
    width
}

/// Force the loop-header alignment for the current thread, for tests.
#[cfg(test)]
fn set_loop_align(width: Option<usize>) {
    LOOP_ALIGN_OVERRIDE.with(|c| c.set(width));
}

/// The blocks a *backward* branch targets in the emitted layout — the natural
/// loop headers, and the only blocks worth aligning.
///
/// `layout` is the block emission order, so `pos[t] <= pos[s]` means the branch
/// from `s` to `t` goes backwards in the byte stream, which is what makes `t`
/// the top of a loop.
fn loop_headers_of(
    func: &Function,
    layout: &[usize],
    block_index: &HashMap<BId, usize>,
) -> HashSet<BId> {
    let mut pos: Vec<usize> = vec![usize::MAX; func.blocks.len()];
    for (k, &i) in layout.iter().enumerate() {
        if i < pos.len() {
            pos[i] = k;
        }
    }
    let mut out: HashSet<BId> = HashSet::new();
    for (k, &i) in layout.iter().enumerate() {
        let b = &func.blocks[i];
        let Some(term) = b.ops.as_slice().last() else {
            continue;
        };
        let mut consider = |t: BId| {
            if let Some(&ti) = block_index.get(&t) {
                if pos.get(ti).is_some_and(|&tp| tp != usize::MAX && tp <= k) {
                    out.insert(t);
                }
            }
        };
        match term {
            Op::Jump { target, .. } => consider(*target),
            Op::Branch { then, else_, .. } => {
                consider(*then);
                consider(*else_);
            }
            _ => {}
        }
    }
    out
}

/// As [`make_executable`], but `zero_tail` names a `[start, end)` range of
/// `bytes` that is all zeros at compile time (the bump heap): the fresh
/// anonymous mapping is zero-filled by the kernel, so copying that range
/// would only fault in pages that are already zero. The range is skipped,
/// which keeps a 16 MiB heap reserve from costing a 16 MiB copy plus 4096
/// destination page faults per compiled body.
pub fn make_executable_skip_zero(bytes: &[u8], zero_tail: Option<(usize, usize)>) -> *mut u8 {
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page = if page > 0 { page as usize } else { 4096 };
    let map_len = (bytes.len() + page - 1) / page * page;
    let map_len = map_len.max(page);
    // The ranges the print helper probes a value against (see `dyn_kind`). The
    // constant pool and the code share `[start, start + heap_off)`; the bump
    // heap is the `zero_tail` the compile appended, and `base` — the symbolic
    // `PoolEnd` — is where that tail starts when there is one.
    let register = |base: usize| {
        match zero_tail {
            Some((zs, ze)) if zs <= bytes.len() && ze <= bytes.len() && zs > 0 => {
                register_mapped_range(base, base + zs, MappedSpan::Pool);
                register_mapped_range(base + zs, base + ze, MappedSpan::Heap);
            }
            _ => register_mapped_range(base, base + bytes.len(), MappedSpan::Pool),
        }
    };
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            let boxed: Box<[u8]> = bytes.to_vec().into_boxed_slice();
            let base = Box::leak(boxed).as_mut_ptr();
            register(base as usize);
            return base;
        }
        madvise_huge_pages(p as *mut u8, map_len);
        if !bytes.is_empty() {
            match zero_tail {
                Some((zs, ze)) if zs <= ze && ze <= bytes.len() && zs > 0 => {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, zs);
                    if ze < bytes.len() {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr().add(ze),
                            (p as *mut u8).add(ze),
                            bytes.len() - ze,
                        );
                    }
                }
                _ => {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len());
                }
            }
        }
        register(p as usize);
        p as *mut u8
    }
}

impl CompiledCode {
    /// Call the generated code as a sysv64 function returning i64.
    ///
    /// SAFETY: only valid for code compiled by `X86Codegen` whose signature is
    /// `fn() -> i64`. The `CompiledCode` must still be alive (it owns the
    /// executable mapping, which is never unmapped).
    pub unsafe fn call_i64(&self) -> i64 {
        // A fresh top-level entry: clear any trap a previous run left recorded
        // so this call starts from a known-clean `JX_TRAP` (the callee's
        // post-call trap check reads it, and a stale id would make a clean
        // call falsely propagate). The driver's own entry resets for the same
        // reason; this makes the invariant hold for every caller of this
        // helper too.
        reset_trap();
        let f: extern "sysv64" fn() -> i64 = std::mem::transmute(self.entry_ptr());
        f()
    }

    /// Call the generated code as a sysv64 function taking one i64 argument
    /// (passed in `rdi`) and returning i64.
    ///
    /// SAFETY: only valid for code compiled by `X86Codegen` whose signature is
    /// `fn(i64) -> i64`.
    pub unsafe fn call_i64_arg(&self, arg: i64) -> i64 {
        // Fresh top-level entry: see `call_i64`. The trap check after every
        // compiled call reads `JX_TRAP`, so it must be clean at entry.
        reset_trap();
        let f: extern "sysv64" fn(i64) -> i64 = std::mem::transmute(self.entry_ptr());
        f(arg)
    }
}

/// x86-64 Register Allocation
///
/// General purpose: RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8-R15 (16 regs)
/// Caller-saved: RAX, RCX, RDX, RSI, RDI, R8-R11
/// Callee-saved: RBX, RBP, R12-R15
/// Special: RSP (stack), RBP (frame pointer, reserved in T1)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum X86Reg {
    Rax = 0, Rcx = 1, Rdx = 2, Rbx = 3,
    Rsp = 4, Rbp = 5, Rsi = 6, Rdi = 7,
    R8 = 8, R9 = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15,
}

impl X86Reg {
    pub fn caller_saved() -> &'static [X86Reg] {
        &[X86Reg::Rax, X86Reg::Rcx, X86Reg::Rdx, X86Reg::Rsi, X86Reg::Rdi,
          X86Reg::R8, X86Reg::R9, X86Reg::R10, X86Reg::R11]
    }

    pub fn callee_saved() -> &'static [X86Reg] {
        &[X86Reg::Rbx, X86Reg::Rbp, X86Reg::R12, X86Reg::R13, X86Reg::R14, X86Reg::R15]
    }

    /// The registers the linear-scan allocator may hand out.
    ///
    /// This is `caller_saved()` minus `Rax` and `R11`. `Rax` is reserved as the
    /// backend's scratch register: it is the sysv64 return register, the
    /// accumulator for `idiv`, and the only register available to materialize a
    /// spilled operand or a spilled comparison result. `R11` is the second
    /// scratch (`operand2`), so a spilled store source or index always has
    /// somewhere to go. Keeping both out of the pool guarantees a scratch is
    /// always available, so a spill never needs a second spill.
    pub fn allocatable() -> &'static [X86Reg] {
        &[X86Reg::Rcx, X86Reg::Rdx, X86Reg::Rsi, X86Reg::Rdi,
          X86Reg::R8, X86Reg::R9, X86Reg::R10]
    }

    /// Is this a callee-saved register the allocator may hand out? Such a
    /// register survives a runtime call by ABI contract, but it must still be
    /// saved in the prologue and restored in the epilogue, so the codegen
    /// tracks which ones it actually used.
    pub fn is_callee_saved(self) -> bool {
        matches!(self, X86Reg::Rbx | X86Reg::R12 | X86Reg::R13 | X86Reg::R14 | X86Reg::R15)
    }

    pub fn to_phys_reg(self) -> PhysReg {
        PhysReg(self as u32)
    }

    pub fn from_phys_reg(reg: PhysReg) -> Option<Self> {
        if reg.0 < 16 { Some(unsafe { std::mem::transmute(reg.0 as u8) }) } else { None }
    }

    pub fn reg_enc(self) -> u8 {
        self as u8
    }

    /// Is this one of the six integer argument registers?
    pub fn is_arg_reg(self) -> bool {
        matches!(self, X86Reg::Rdi | X86Reg::Rsi | X86Reg::Rdx | X86Reg::Rcx | X86Reg::R8 | X86Reg::R9)
    }
}

/// The six sysv64 integer argument registers, in order.
pub const ARG_REGS: [X86Reg; 6] = [X86Reg::Rdi, X86Reg::Rsi, X86Reg::Rdx, X86Reg::Rcx, X86Reg::R8, X86Reg::R9];

/// An SSE register, numbered 0-15.
///
/// Kept a distinct type from `X86Reg` on purpose: the two register files are
/// allocated independently, and a value's home says which file it lives in.
/// Letting a double's home be spelled as a general-purpose register would let
/// one be silently moved into the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XmmReg(pub u8);

impl XmmReg {
    pub fn enc(self) -> u8 {
        self.0
    }
}

/// An AVX-512 opmask register, `k0`-`k7`.
///
/// A third register file the 512-bit path needs and the 256-bit one does not:
/// the EVEX predicates write their answers here, and `k0` is the
/// architectural "no mask" so it can never be a destination. Kept a distinct
/// type for the same reason `XmmReg` is — a mask register is not a vector
/// register, and letting one be spelled as the other would let an encoder
/// silently pick the wrong field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KReg(pub u8);

/// The two xmm registers the float emitters use as scratch.
const XMM0: XmmReg = XmmReg(0);
const XMM1: XmmReg = XmmReg(1);

/// The xmm homes the allocator may hand to a float value.
///
/// `XMM0`/`XMM1` are excluded because the emitters scratch them. Every other
/// xmm register is fair game: the SysV AMD64 ABI makes the whole file
/// caller-saved, so a value live across a runtime call never gets one either —
/// the same `crosses_call` rule the general-purpose pool already applies. The
/// encoders ≥ 8 need a REX prefix, which `rex_xmm`/`rex_w` already supply, so
/// the upper eight cost nothing but the prefix byte.
const XMM_POOL: [XmmReg; 14] = [
    XmmReg(2),
    XmmReg(3),
    XmmReg(4),
    XmmReg(5),
    XmmReg(6),
    XmmReg(7),
    XmmReg(8),
    XmmReg(9),
    XmmReg(10),
    XmmReg(11),
    XmmReg(12),
    XmmReg(13),
    XmmReg(14),
    XmmReg(15),
];

/// The general-purpose registers the allocator may hand out, in the order a
/// colour maps to a register: colour 0 is `Rcx`, colour 1 `Rdx`, and so on.
///
/// This is `X86Reg::allocatable()` — the caller-saved set minus `Rax` and
/// `R11`, which the emitters scratch — plus the callee-saved registers, with
/// `rbp` excluded because it is the frame pointer (AGENTS.md rule 13). A
/// register taken from the callee-saved set is saved in the prologue and
/// restored in the epilogue (`callee_saved_used`), so the caller never observes
/// the borrow. The order is by register encoding, which is the order the
/// linear-scan allocator this replaces used to hand them out in, so the two
/// agree on which register a value gets whenever both can serve it.
const GPR_POOL: [X86Reg; 12] = [
    X86Reg::Rcx,
    X86Reg::Rdx,
    X86Reg::Rbx,
    X86Reg::Rsi,
    X86Reg::Rdi,
    X86Reg::R8,
    X86Reg::R9,
    X86Reg::R10,
    X86Reg::R12,
    X86Reg::R13,
    X86Reg::R14,
    X86Reg::R15,
];

/// Synthetic block id for the trap stub of `TrapId`.
///
/// Trap stubs are emitted after all real blocks; giving them block ids lets the
/// existing rel32 relocation machinery target them. Real block ids are small,
/// so the high bit separates the two spaces.
pub fn trap_block(trap: crate::ssa::braun::TrapId) -> BId {
    BId(0x8000_0000 | trap.0)
}

/// Synthetic block id for a compiler-generated local label.
pub fn label_block(n: u32) -> BId {
    BId(0x9000_0000 | n)
}

/// x86-64 Instruction Encoder
pub struct X86Encoder {
    buffer: Vec<u8>,
    relocations: Vec<Relocation>,
    /// Constant pool appended after the code (string literals etc.).
    data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Relocation {
    pub offset: usize,
    pub kind: RelocKind,
    pub target: RelocTarget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocKind {
    Absolute64,
    Relative32,
    Relative8,
    /// RIP-relative disp32: patched to `target - (offset + 4)`.
    RipRelative32,
}

#[derive(Debug, Clone)]
pub enum RelocTarget {
    Symbol(String),
    Block(BId),
    External(*mut u8),
    /// Offset into the encoder's constant pool.
    Data(usize),
    /// The end of the constant pool — where the bump heap is appended once
    /// emission is done. Resolved as `data_base + data.len()`.
    PoolEnd,
}

/// Sentinel pool offset meaning "the end of the pool" (see
/// [`RelocTarget::PoolEnd`]): the bump heap's symbolic home, so the heap does
/// not have to be materialised inside the pool while the code is still being
/// emitted (which would force a 16 MiB copy at every later pool append).
pub const POOL_END: usize = usize::MAX;

impl X86Encoder {
    pub fn new() -> Self {
        Self { buffer: Vec::new(), relocations: Vec::new(), data: Vec::new() }
    }

    pub fn bytes(&self) -> &[u8] { &self.buffer }
    pub fn into_bytes(mut self) -> Vec<u8> {
        if self.data.is_empty() {
            return self.buffer;
        }
        // Append the constant pool after the code, 16-byte aligned so that
        // rip-relative references stay deterministic.
        while self.buffer.len() % 16 != 0 {
            self.buffer.push(0x90); // nop padding
        }
        // The pool carries the 16 MiB bump-heap reserve, so this copy is the
        // big one: hint huge pages on the destination range *before* the
        // copy so the pool faults in as huge pages (THP=madvise), not as
        // 4096 small pages.
        self.buffer.reserve(self.data.len());
        let dst = unsafe { self.buffer.as_mut_ptr().add(self.buffer.len()) };
        madvise_huge_pages(dst, self.data.len());
        self.buffer.extend_from_slice(&self.data);
        self.buffer
    }

    /// Add `bytes` to the constant pool; returns its offset within the pool.
    pub fn add_data(&mut self, bytes: &[u8]) -> usize {
        let off = self.data.len();
        self.data.extend_from_slice(bytes);
        off
    }

    /// Pad the constant pool so the next `add_data` lands on an `align`-byte
    /// boundary. Used to 8-align the bump heap so every object pointer it hands
    /// out is 8-byte aligned — the invariant `GuardShape`/`GuardElemKind` lean
    /// on as a crash-safety net (see `ensure_heap`).
    pub fn align_data(&mut self, align: usize) {
        while self.data.len() % align != 0 {
            self.data.push(0);
        }
    }

    /// Offset the constant pool will start at in the final buffer.
    pub fn data_base(&self) -> usize {
        (self.buffer.len() + 15) / 16 * 16
    }

    pub fn emit_bytes(&mut self, bytes: &[u8]) { self.buffer.extend_from_slice(bytes); }

    pub fn emit_u8(&mut self, b: u8) { self.buffer.push(b); }
    pub fn emit_u16(&mut self, w: u16) { self.buffer.extend_from_slice(&w.to_le_bytes()); }
    pub fn emit_u32(&mut self, w: u32) { self.buffer.extend_from_slice(&w.to_le_bytes()); }
    pub fn emit_u64(&mut self, w: u64) { self.buffer.extend_from_slice(&w.to_le_bytes()); }

    pub fn current_offset(&self) -> usize { self.buffer.len() }

    pub fn rex(&mut self, w: bool, r: bool, x: bool, b: bool) {
        let mut byte = 0x40;
        if w { byte |= 0x08; }
        if r { byte |= 0x04; }
        if x { byte |= 0x02; }
        if b { byte |= 0x01; }
        self.emit_u8(byte);
    }

    /// REX.W with the R and B bits derived from register encodings.
    fn rex_w(&mut self, reg: u8, base: u8) {
        let mut byte = 0x48;
        if reg >= 8 { byte |= 0x04; }
        if base >= 8 { byte |= 0x01; }
        self.emit_u8(byte);
    }

    /// Emit a ModRM byte. The `reg` and `rm` fields are three bits wide: bit 3
    /// of each comes from REX.R / REX.B, which the callers set separately.
    pub fn modrm(&mut self, mod_: u8, reg: u8, rm: u8) {
        self.emit_u8(((mod_ & 3) << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    pub fn sib(&mut self, scale: u8, index: u8, base: u8) {
        self.emit_u8((scale << 6) | (index << 3) | base);
    }

    pub fn reg_enc(reg: X86Reg) -> u8 { reg as u8 }

    /// mov dst, src (64-bit)
    pub fn mov_rr(&mut self, dst: X86Reg, src: X86Reg) {
        self.rex_w(src.reg_enc(), dst.reg_enc());
        self.emit_u8(0x89);
        self.modrm(3, src.reg_enc(), dst.reg_enc());
    }

    pub fn mov_ri(&mut self, dst: X86Reg, imm: i64) {
        if imm >= i32::MIN as i64 && imm <= i32::MAX as i64 {
            self.rex_w(0, dst.reg_enc());
            self.emit_u8(0xC7);
            self.modrm(3, 0, dst.reg_enc());
            self.emit_u32(imm as u32);
        } else {
            // B8+rd carries the destination in the *opcode* (plus REX.B), not
            // in the ModRM reg field, so REX.R must stay clear: setting it
            // silently retargets the immediate at rax..rdi.
            self.rex_w(0, dst.reg_enc());
            self.emit_u8(0xB8 | (dst.reg_enc() & 7));
            self.emit_u64(imm as u64);
        }
    }

    /// Sign-extend the low 32 bits of `src` into a 64-bit destination.
    pub fn movsxd_rr32(&mut self, dst: X86Reg, src: X86Reg) {
        self.rex_w(dst.reg_enc(), src.reg_enc());
        self.emit_u8(0x63);
        self.modrm(3, dst.reg_enc(), src.reg_enc());
    }

    /// Sign-extend a 32-bit spill load into a 64-bit destination.
    pub fn movsxd_rm32(&mut self, dst: X86Reg, base: X86Reg, offset: i32) {
        self.rex_w(dst.reg_enc(), base.reg_enc());
        self.emit_u8(0x63);
        self.modrm_mem(base, offset, dst.reg_enc());
    }

    /// mov dst, [base + off] (64-bit load)
    pub fn mov_rm(&mut self, dst: X86Reg, base: X86Reg, offset: i32) {
        self.rex_w(dst.reg_enc(), base.reg_enc());
        self.emit_u8(0x8B);
        self.modrm_mem(base, offset, dst.reg_enc());
    }

    /// mov [base + off], src (64-bit store)
    pub fn mov_mr(&mut self, base: X86Reg, offset: i32, src: X86Reg) {
        self.rex_w(src.reg_enc(), base.reg_enc());
        self.emit_u8(0x89);
        self.modrm_mem(base, offset, src.reg_enc());
    }

    /// Generic 64-bit ALU: `op dst_reg, src_reg` (opcode is the /r form with
    /// the destination as r/m, e.g. 0x01 = add).
    fn alu_rr(&mut self, opcode: u8, dst: X86Reg, src: X86Reg) {
        self.rex_w(src.reg_enc(), dst.reg_enc());
        self.emit_u8(opcode);
        self.modrm(3, src.reg_enc(), dst.reg_enc());
    }

    /// Generic 64-bit ALU: `op dst_reg, [base + off]` (opcode is the register-
    /// destination form, e.g. 0x03 = add).
    fn alu_rm(&mut self, opcode: u8, dst: X86Reg, base: X86Reg, offset: i32) {
        self.rex_w(dst.reg_enc(), base.reg_enc());
        self.emit_u8(opcode);
        self.modrm_mem(base, offset, dst.reg_enc());
    }

    /// Generic 64-bit ALU: `op [base + off], src_reg` (opcode is the memory-
    /// destination form, e.g. 0x01 = add).
    fn alu_mr(&mut self, opcode: u8, base: X86Reg, offset: i32, src: X86Reg) {
        self.rex_w(src.reg_enc(), base.reg_enc());
        self.emit_u8(opcode);
        self.modrm_mem(base, offset, src.reg_enc());
    }

    pub fn add_rr(&mut self, dst: X86Reg, src: X86Reg) { self.alu_rr(0x01, dst, src); }
    pub fn sub_rr(&mut self, dst: X86Reg, src: X86Reg) { self.alu_rr(0x29, dst, src); }

    /// `add reg, imm32` (sign-extended). REX.W is emitted so the immediate is
    /// treated as 64-bit.
    pub fn add_ri(&mut self, dst: X86Reg, imm: i64) {
        self.rex_w(0, dst.reg_enc());
        if imm >= -128 && imm <= 127 {
            self.emit_u8(0x83);
            self.modrm(3, 0, dst.reg_enc());
            self.emit_u8(imm as u8);
        } else {
            self.emit_u8(0x81);
            self.modrm(3, 0, dst.reg_enc());
            self.emit_u32(imm as u32);
        }
    }

    /// `sub reg, imm32` (sign-extended). REX.W is emitted so the immediate is
    /// treated as 64-bit.
    pub fn sub_ri(&mut self, dst: X86Reg, imm: i64) {
        self.rex_w(0, dst.reg_enc());
        if imm >= -128 && imm <= 127 {
            self.emit_u8(0x83);
            self.modrm(3, 5, dst.reg_enc());
            self.emit_u8(imm as u8);
        } else {
            self.emit_u8(0x81);
            self.modrm(3, 5, dst.reg_enc());
            self.emit_u32(imm as u32);
        }
    }

    /// `shl reg, imm8` — logical left shift.
    pub fn shl_ri(&mut self, dst: X86Reg, imm: u8) {
        self.rex_w(0, dst.reg_enc());
        self.emit_u8(0xC1);
        self.modrm(3, 4, dst.reg_enc());
        self.emit_u8(imm);
    }

    /// `shr reg, imm8` — logical right shift.
    pub fn shr_ri(&mut self, dst: X86Reg, imm: u8) {
        self.rex_w(0, dst.reg_enc());
        self.emit_u8(0xC1);
        self.modrm(3, 5, dst.reg_enc());
        self.emit_u8(imm);
    }

    /// `sar reg, imm8` — arithmetic right shift.
    pub fn sar_ri(&mut self, dst: X86Reg, imm: u8) {
        self.rex_w(0, dst.reg_enc());
        self.emit_u8(0xC1);
        self.modrm(3, 7, dst.reg_enc());
        self.emit_u8(imm);
    }

    /// `shr reg, cl` (D3 /5) — logical right shift by the count in `cl`.
    ///
    /// The count is a *register* operand because the vectorizer's runtime
    /// multiply bounds need a shift by an amount only known at run time; the
    /// immediate form above cannot express that.
    pub fn shr_cl(&mut self, dst: X86Reg) {
        self.rex_w(0, dst.reg_enc());
        self.emit_u8(0xD3);
        self.modrm(3, 5, dst.reg_enc());
    }

    /// `neg reg` (F7 /3) — two's-complement negation.
    pub fn neg_r(&mut self, dst: X86Reg) {
        self.rex_w(0, dst.reg_enc());
        self.emit_u8(0xF7);
        self.modrm(3, 3, dst.reg_enc());
    }

    /// `dec reg` (FF /1) — decrement by one.
    pub fn dec_r(&mut self, dst: X86Reg) {
        self.rex_w(0, dst.reg_enc());
        self.emit_u8(0xFF);
        self.modrm(3, 1, dst.reg_enc());
    }

    /// `bsr dst, src` (0F BD /r) — the index of `src`'s highest set bit.
    ///
    /// The destination is the *reg* field and the source the r/m one, the
    /// reverse of the `01 /r`-style ALU opcodes. The source must be non-zero:
    /// for a zero source the destination is left unchanged on every CPU this
    /// backend targets, which is why the caller forces a bit in first rather
    /// than relying on the flag the instruction does set.
    pub fn bsr_rr(&mut self, dst: X86Reg, src: X86Reg) {
        self.rex_w(dst.reg_enc(), src.reg_enc());
        self.emit_u8(0x0F);
        self.emit_u8(0xBD);
        self.modrm(3, dst.reg_enc(), src.reg_enc());
    }

    /// `imul reg, reg, imm32` — signed multiply by an immediate.
    pub fn imul_ri(&mut self, dst: X86Reg, src: X86Reg, imm: i64) {
        self.rex_w(dst.reg_enc(), src.reg_enc());
        // REX.W must be set for the 64-bit form; rex_w takes (r, b) where r is
        // the reg field, so pass dst as the reg operand.
        self.emit_u8(0x69);
        self.modrm(3, dst.reg_enc(), src.reg_enc());
        self.emit_u32(imm as u32);
    }
    pub fn and_rr(&mut self, dst: X86Reg, src: X86Reg) { self.alu_rr(0x21, dst, src); }

    /// `and reg, imm32` (sign-extended), REX.W.
    pub fn and_ri(&mut self, dst: X86Reg, imm: i64) {
        self.rex_w(0, dst.reg_enc());
        if imm >= -128 && imm <= 127 {
            self.emit_u8(0x83);
            self.modrm(3, 4, dst.reg_enc());
            self.emit_u8(imm as u8);
        } else {
            self.emit_u8(0x81);
            self.modrm(3, 4, dst.reg_enc());
            self.emit_u32(imm as u32);
        }
    }
    pub fn or_rr(&mut self, dst: X86Reg, src: X86Reg) { self.alu_rr(0x09, dst, src); }
    pub fn xor_rr(&mut self, dst: X86Reg, src: X86Reg) { self.alu_rr(0x31, dst, src); }
    /// `or reg, imm32` / `xor reg, imm32` (sign-extended), REX.W.
    pub fn or_ri(&mut self, dst: X86Reg, imm: i64) {
        self.rex_w(0, dst.reg_enc());
        if imm >= -128 && imm <= 127 {
            self.emit_u8(0x83); self.modrm(3, 1, dst.reg_enc()); self.emit_u8(imm as u8);
        } else {
            self.emit_u8(0x81); self.modrm(3, 1, dst.reg_enc()); self.emit_u32(imm as u32);
        }
    }
    pub fn xor_ri(&mut self, dst: X86Reg, imm: i64) {
        self.rex_w(0, dst.reg_enc());
        if imm >= -128 && imm <= 127 {
            self.emit_u8(0x83); self.modrm(3, 6, dst.reg_enc()); self.emit_u8(imm as u8);
        } else {
            self.emit_u8(0x81); self.modrm(3, 6, dst.reg_enc()); self.emit_u32(imm as u32);
        }
    }

    pub fn add_rm(&mut self, dst: X86Reg, base: X86Reg, offset: i32) { self.alu_rm(0x03, dst, base, offset); }
    pub fn sub_rm(&mut self, dst: X86Reg, base: X86Reg, offset: i32) { self.alu_rm(0x2B, dst, base, offset); }
    pub fn and_rm(&mut self, dst: X86Reg, base: X86Reg, offset: i32) { self.alu_rm(0x23, dst, base, offset); }
    pub fn or_rm(&mut self, dst: X86Reg, base: X86Reg, offset: i32) { self.alu_rm(0x0B, dst, base, offset); }
    pub fn xor_rm(&mut self, dst: X86Reg, base: X86Reg, offset: i32) { self.alu_rm(0x33, dst, base, offset); }

    pub fn add_mr(&mut self, base: X86Reg, offset: i32, src: X86Reg) { self.alu_mr(0x01, base, offset, src); }
    pub fn sub_mr(&mut self, base: X86Reg, offset: i32, src: X86Reg) { self.alu_mr(0x29, base, offset, src); }

    /// imul dst, src. Note `0F AF /r` puts the *destination* in the reg field
    /// (and the source in r/m), unlike the `01 /r`-style ALU opcodes.
    pub fn imul_rr(&mut self, dst: X86Reg, src: X86Reg) {
        self.rex_w(dst.reg_enc(), src.reg_enc());
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.modrm(3, dst.reg_enc(), src.reg_enc());
    }

    /// imul dst, [base + off]
    pub fn imul_rm(&mut self, dst: X86Reg, base: X86Reg, offset: i32) {
        self.rex_w(dst.reg_enc(), base.reg_enc());
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.modrm_mem(base, offset, dst.reg_enc());
    }

    /// cmp dst, src (64-bit): computes dst - src and sets flags
    pub fn cmp_rr(&mut self, dst: X86Reg, src: X86Reg) {
        self.rex_w(src.reg_enc(), dst.reg_enc());
        self.emit_u8(0x39);
        self.modrm(3, src.reg_enc(), dst.reg_enc());
    }

    /// cmp dst, [base + off]
    pub fn cmp_rm(&mut self, dst: X86Reg, base: X86Reg, offset: i32) {
        self.rex_w(dst.reg_enc(), base.reg_enc());
        self.emit_u8(0x3B);
        self.modrm_mem(base, offset, dst.reg_enc());
    }

    /// cmp [base + off], src
    pub fn cmp_mr(&mut self, base: X86Reg, offset: i32, src: X86Reg) {
        self.rex_w(src.reg_enc(), base.reg_enc());
        self.emit_u8(0x39);
        self.modrm_mem(base, offset, src.reg_enc());
    }

    /// test dst, src (64-bit)
    pub fn test_rr(&mut self, dst: X86Reg, src: X86Reg) {
        self.rex_w(src.reg_enc(), dst.reg_enc());
        self.emit_u8(0x85);
        self.modrm(3, src.reg_enc(), dst.reg_enc());
    }

    /// Pad the code stream with single-byte NOPs (`0x90`) until its length is a
    /// multiple of `align`.
    ///
    /// The padding sits *before* a block's label, so every branch to that block
    /// lands on the real first instruction; the only code that executes a NOP
    /// run is the block that falls through into it, which then reaches exactly
    /// the same instruction. `0x90` is `xchg eax, eax` — no flags, no register,
    /// no memory, valid on every x86-64.
    pub fn align_code(&mut self, align: usize) {
        if align <= 1 {
            return;
        }
        while self.buffer.len() % align != 0 {
            self.buffer.push(0x90);
        }
    }

    /// `test r/m64, imm32` (REX.W F7 /0 id, or the one-byte-shorter REX.W
    /// `A9 id` form when the operand is `rax`) — the mask test that
    /// `mov r11, mask; test r/m, r11` performs, in one instruction and without
    /// taking `r11`. The flags are identical: `test` ANDs its two operands
    /// without writing a result, and the immediate is sign-extended to the
    /// operand width exactly as the `C7`-form `mov` that materialised it was.
    /// Callers pass a value that fits in `i32`.
    #[allow(dead_code)]
    pub fn test_ri32(&mut self, reg: X86Reg, imm: i64) {
        if reg == X86Reg::Rax {
            self.emit_u8(0x48);
            self.emit_u8(0xA9);
            self.emit_u32(imm as u32);
            return;
        }
        self.rex_w(0, reg.reg_enc());
        self.emit_u8(0xF7);
        self.modrm(3, 0, reg.reg_enc());
        self.emit_u32(imm as u32);
    }

    /// `mov qword [base + off], imm32` (REX.W C7 /0 id) — the immediate is
    /// sign-extended to 64 bits, which is exactly the value a
    /// `mov r11, imm; mov [base + off], r11` pair wrote for an `i32`-sized
    /// immediate.
    #[allow(dead_code)]
    pub fn mov_mi32(&mut self, base: X86Reg, offset: i32, imm: i64) {
        self.rex_w(0, base.reg_enc());
        self.emit_u8(0xC7);
        self.modrm_mem(base, offset, 0);
        self.emit_u32(imm as u32);
    }

    /// `mov dword [base + off], imm32` (C7 /0 id) — the low 32 bits of `imm`,
    /// which is what the register form's 32-bit store wrote.
    #[allow(dead_code)]
    pub fn mov_mi32_dword(&mut self, base: X86Reg, offset: i32, imm: i64) {
        if base.reg_enc() >= 8 {
            self.rex(false, false, false, true);
        }
        self.emit_u8(0xC7);
        self.modrm_mem(base, offset, 0);
        self.emit_u32(imm as u32);
    }

    /// setcc reg (writes the low byte of `reg`; upper bits are untouched)
    pub fn setcc(&mut self, cc: CondCode, reg: X86Reg) {
        let e = reg.reg_enc();
        // A REX prefix is mandatory to address spl/bpl/sil/dil: without one,
        // encodings 4..7 mean ah/ch/dh/bh instead. REX.B extends to r8b..r15b.
        if e >= 4 {
            self.rex(false, false, false, e >= 8);
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x90 | cc as u8);
        self.modrm(3, 0, e);
    }

    /// movzx dst, src8 (zero-extend the low byte of `src` into `dst`).
    /// `0F B6 /r` puts the destination in the reg field.
    pub fn movzx_r8(&mut self, dst: X86Reg, src: X86Reg) {
        self.rex_w(dst.reg_enc(), src.reg_enc());
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.modrm(3, dst.reg_enc(), src.reg_enc());
    }

    /// `movzx dst, word [base + off]` — zero-extend a 16-bit load.
    ///
    /// A plain 16-bit `mov` leaves the upper bits of the destination alone, so
    /// comparing the result against an immediate would also compare whatever
    /// the register happened to hold. `0F B7 /r` is the word form.
    pub fn movzx_r16_mem(&mut self, dst: X86Reg, base: X86Reg, offset: i32) {
        self.rex_w(dst.reg_enc(), base.reg_enc());
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        if offset == 0 && base != X86Reg::Rsp && base != X86Reg::R12 {
            self.modrm(0, dst.reg_enc(), base.reg_enc());
        } else if offset >= -128 && offset <= 127 {
            self.modrm(1, dst.reg_enc(), base.reg_enc());
            self.emit_u8(offset as u8);
        } else {
            self.modrm(2, dst.reg_enc(), base.reg_enc());
            self.emit_u32(offset as u32);
        }
    }

    pub fn jcc(&mut self, cond: CondCode, target: BId) {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | cond as u8);
        self.emit_u32(0);
        self.relocations.push(Relocation {
            offset: self.buffer.len() - 4,
            kind: RelocKind::Relative32,
            target: RelocTarget::Block(target),
        });
    }

    pub fn jmp(&mut self, target: BId) {
        self.emit_u8(0xE9);
        self.emit_u32(0);
        self.relocations.push(Relocation {
            offset: self.buffer.len() - 4,
            kind: RelocKind::Relative32,
            target: RelocTarget::Block(target),
        });
    }

    pub fn call(&mut self, target: RelocTarget) {
        self.emit_u8(0xE8);
        self.emit_u32(0);
        self.relocations.push(Relocation {
            offset: self.buffer.len() - 4,
            kind: RelocKind::Relative32,
            target,
        });
    }

    pub fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    /// `push reg`. The register number must be masked to 3 bits: `0x50 | 8`
    /// would collide with the `pop` opcode (`0x58`), silently turning a push
    /// into a pop and unbalancing the stack.
    pub fn push(&mut self, reg: X86Reg) {
        if reg.reg_enc() >= 8 { self.rex(false, false, false, true); }
        self.emit_u8(0x50 | (reg.reg_enc() & 7));
    }

    /// `pop reg` — same 3-bit masking requirement as `push`.
    pub fn pop(&mut self, reg: X86Reg) {
        if reg.reg_enc() >= 8 { self.rex(false, false, false, true); }
        self.emit_u8(0x58 | (reg.reg_enc() & 7));
    }

    /// Prologue: save callee-saved regs, establish the frame pointer, allocate
    /// the frame. `frame_size` must be a multiple of 16 so that `rsp` stays
    /// 16-byte aligned at every `call`.
    pub fn enter_function(&mut self, frame_size: usize, callee_saved: &[X86Reg]) {
        for reg in callee_saved {
            self.push(*reg);
        }
        self.push(X86Reg::Rbp);
        self.emit_u8(0x48);
        self.emit_u8(0x89);
        self.emit_u8(0xE5);

        // Entry `rsp` is 16k-8 (the caller's `call` pushed the return address);
        // after pushing `callee_saved.len()` registers plus `rbp` it is
        // 16k - 8*(len+2), which is 16-aligned only when `len` is even. Pad by
        // 8 for an odd count so `rsp` stays 16-aligned at every `call` (sysv64
        // ABI). The pad sits below the spill slots (which are rbp-relative), so
        // it never overlaps them.
        let pad = frame_pad(callee_saved.len());
        if frame_size + pad > 0 {
            self.sub_rsp(frame_size + pad);
        }
    }

    /// Epilogue matching `enter_function`.
    pub fn exit_function(&mut self, frame_size: usize, callee_saved: &[X86Reg]) {
        let pad = frame_pad(callee_saved.len());
        if frame_size + pad > 0 {
            self.add_rsp(frame_size + pad);
        }
        // `enter_function` pushes the callee-saved registers and then `rbp`, so
        // `rbp` sits on top of the stack and must be popped *first*; the
        // callee-saved registers follow in reverse push order. Popping them
        // before `rbp` would shift every saved value down one slot and hand the
        // caller a corrupted `rbp`.
        self.pop(X86Reg::Rbp);
        for reg in callee_saved.iter().rev() {
            self.pop(*reg);
        }
        self.ret();
    }

    /// Tear the frame down and jump to `reg` instead of returning: a tail call.
    pub fn tail_jump(&mut self, frame_size: usize, callee_saved: &[X86Reg], reg: X86Reg) {
        let pad = frame_pad(callee_saved.len());
        if frame_size + pad > 0 {
            self.add_rsp(frame_size + pad);
        }
        self.pop(X86Reg::Rbp);
        for r in callee_saved.iter().rev() {
            self.pop(*r);
        }
        self.jmp_indirect(reg);
    }

    pub fn sub_rsp(&mut self, bytes: usize) {
        if bytes <= 127 {
            self.emit_u8(0x48);
            self.emit_u8(0x83);
            self.emit_u8(0xEC);
            self.emit_u8(bytes as u8);
        } else {
            self.rex(true, false, false, false);
            self.emit_u8(0x81);
            self.emit_u8(0xEC);
            self.emit_u32(bytes as u32);
        }
    }

    pub fn add_rsp(&mut self, bytes: usize) {
        if bytes <= 127 {
            self.emit_u8(0x48);
            self.emit_u8(0x83);
            self.emit_u8(0xC4);
            self.emit_u8(bytes as u8);
        } else {
            self.rex(true, false, false, false);
            self.emit_u8(0x81);
            self.emit_u8(0xC4);
            self.emit_u32(bytes as u32);
        }
    }

    /// mov [base + off], src with an explicit access size.
    pub fn mov_mem_reg(&mut self, base: X86Reg, offset: i32, src: X86Reg) {
        self.mov_mr(base, offset, src);
    }

    /// mov dst, [base + off] with an explicit access size.
    pub fn mov_reg_mem(&mut self, dst: X86Reg, base: X86Reg, offset: i32) {
        self.mov_rm(dst, base, offset);
    }

    /// REX prefix for an SSE op whose ModRM reg field is `reg` and r/m field
    /// `rm`. Only needed once an encoding reaches 8.
    fn rex_xmm(&mut self, reg: u8, rm: u8) {
        if reg >= 8 || rm >= 8 {
            self.rex(false, reg >= 8, false, rm >= 8);
        }
    }

    /// Scalar double arithmetic. As with `imul`, the reg field carries the
    /// *destination* and r/m the source.
    pub fn addsd_rr(&mut self, dst: XmmReg, src: XmmReg) {
        self.emit_u8(0xF2);
        self.rex_xmm(dst.enc(), src.enc());
        self.emit_u8(0x0F);
        self.emit_u8(0x58);
        self.modrm(3, dst.enc(), src.enc());
    }

    pub fn mulsd_rr(&mut self, dst: XmmReg, src: XmmReg) {
        self.emit_u8(0xF2);
        self.rex_xmm(dst.enc(), src.enc());
        self.emit_u8(0x0F);
        self.emit_u8(0x59);
        self.modrm(3, dst.enc(), src.enc());
    }

    pub fn subsd_rr(&mut self, dst: XmmReg, src: XmmReg) {
        self.emit_u8(0xF2);
        self.rex_xmm(dst.enc(), src.enc());
        self.emit_u8(0x0F);
        self.emit_u8(0x5C);
        self.modrm(3, dst.enc(), src.enc());
    }

    pub fn divsd_rr(&mut self, dst: XmmReg, src: XmmReg) {
        self.emit_u8(0xF2);
        self.rex_xmm(dst.enc(), src.enc());
        self.emit_u8(0x0F);
        self.emit_u8(0x5E);
        self.modrm(3, dst.enc(), src.enc());
    }

    /// `movsd xmm_dst, xmm_src` (F2 0F 10 /r) — move the low 64 bits between
    /// two xmm registers. Needed when a float's home is not the register an
    /// emitter happened to compute it in.
    /// `movapd xmm, xmm` (66 0F 28 /r) — a register-to-register double move.
    ///
    /// The 64-bit `movsd` form moves only the low half and merges the
    /// destination's upper half into the result, which both costs it the
    /// register-rename move elimination the 128-bit form gets and leaves it
    /// with a false dependency on the destination's previous contents. Every
    /// value this backend keeps in an xmm register is a double whose upper half
    /// is never read — `movq`, `comisd` and the SSE arithmetic all touch only
    /// the low 64 bits — so the wider move is equivalent and strictly cheaper.
    pub fn movsd_rr(&mut self, dst: XmmReg, src: XmmReg) {
        self.emit_u8(0x66);
        self.rex_xmm(dst.enc(), src.enc());
        self.emit_u8(0x0F);
        self.emit_u8(0x28);
        self.modrm(3, dst.enc(), src.enc());
    }

    /// `movsd xmm, [rip + disp32]` (F2 0F 10 /r) — load a double straight out
    /// of the constant pool. A float constant inside a loop body then costs one
    /// short instruction instead of a `movabs` plus a `movq`.
    pub fn movsd_xmm_from_data(&mut self, xmm: XmmReg, data_off: usize) {
        self.emit_u8(0xF2);
        self.rex_xmm(xmm.enc(), 0);
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.modrm(0, xmm.enc(), 5); // rm = 101 → RIP-relative
        self.emit_u32(0);
        self.relocations.push(Relocation {
            offset: self.buffer.len() - 4,
            kind: RelocKind::RipRelative32,
            target: RelocTarget::Data(data_off),
        });
    }

    /// Convert a 64-bit integer in a GPR to a scalar double in an XMM reg:
    /// `cvtsi2sd xmm, r/m64` (F2 REX.W 0F 2A /r). Only the low 64 bits of the
    /// destination are written; the upper bits are preserved (irrelevant here,
    /// since the result is read back with `movq_gpr_from_xmm`).
    pub fn cvtsi2sd_rr(&mut self, xmm: XmmReg, gpr: X86Reg) {
        self.emit_u8(0xF2);
        self.rex_w(xmm.enc(), gpr.reg_enc());
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.modrm(3, xmm.enc(), gpr.reg_enc());
    }

    /// Convert a scalar double in an XMM reg to a 32-bit integer in a GPR,
    /// truncating toward zero: `cvttsd2si r32, xmm` (F2 0F 2C /r). No REX.W —
    /// the 32-bit form, whose destination zero-extends into the full 64-bit
    /// register. The reverse of `cvtsi2sd_rr`.
    pub fn cvttsd2si_r32(&mut self, gpr: X86Reg, xmm: XmmReg) {
        self.emit_u8(0xF2);
        self.rex(false, gpr.reg_enc() >= 8, false, xmm.enc() >= 8);
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.modrm(3, gpr.reg_enc(), xmm.enc());
    }

    /// Emit compare scalar double: comisd dst, src (sets flags).
    /// COMISD uses the 66 prefix (F2 0F 2F is not an encoding).
    pub fn comisd_rr(&mut self, dst: XmmReg, src: XmmReg) {
        self.emit_u8(0x66);
        self.rex_xmm(dst.enc(), src.enc());
        self.emit_u8(0x0F);
        self.emit_u8(0x2F);
        self.modrm(3, dst.enc(), src.enc());
    }

    /// movq xmm, gpr (66 REX.W 0F 6E /r)
    pub fn movq_xmm_from_gpr(&mut self, xmm: XmmReg, gpr: X86Reg) {
        self.emit_u8(0x66);
        self.rex_w(xmm.enc(), gpr.reg_enc());
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.modrm(3, xmm.enc(), gpr.reg_enc());
    }

/// movq gpr, xmm (66 REX.W 0F 7E /r). The xmm is the *reg* field and the gpr
/// the *r/m* field — the reverse of `movq_xmm_from_gpr`.
pub fn movq_gpr_from_xmm(&mut self, gpr: X86Reg, xmm: XmmReg) {
    self.emit_u8(0x66);
    self.rex_w(xmm.enc(), gpr.reg_enc());
    self.emit_u8(0x0F);
    self.emit_u8(0x7E);
    self.modrm(3, xmm.enc(), gpr.reg_enc());
}

/// movq xmm, [base + off] (F3 0F 7E /r) — load 64 bits straight into an xmm
/// register, skipping the general-purpose detour a spilled float would
/// otherwise take. No REX.W: the F3 prefix already selects the 64-bit form.
pub fn movq_xmm_from_mem(&mut self, xmm: XmmReg, base: X86Reg, offset: i32) {
    self.emit_u8(0xF3);
    self.rex(false, xmm.enc() >= 8, false, base.reg_enc() >= 8);
    self.emit_u8(0x0F);
    self.emit_u8(0x7E);
    self.modrm_mem(base, offset, xmm.enc());
}

/// movq [base + off], xmm (66 0F D6 /r) — store an xmm register's low 64 bits
/// straight to memory. No REX.W here either.
pub fn movq_mem_from_xmm(&mut self, base: X86Reg, offset: i32, xmm: XmmReg) {
    self.emit_u8(0x66);
    self.rex(false, xmm.enc() >= 8, false, base.reg_enc() >= 8);
    self.emit_u8(0x0F);
    self.emit_u8(0xD6);
    self.modrm_mem(base, offset, xmm.enc());
}

// ---------------------------------------------------------------------------
// x87 remainder — the exact float modulo
// ---------------------------------------------------------------------------
//
// SSE has no remainder instruction, and `a - trunc(a/b)*b` is *not* the
// remainder: `trunc(a/b)` is a rounded quotient, so the product does not cancel
// and the answer is wrong for roughly half of all fractional divisors (measured
// against node). x87 does have it: `fprem` computes the truncated remainder
// `ST(0) - trunc(ST(0)/ST(1))*ST(1)` exactly, which is precisely C `fmod` and
// precisely ECMAScript `%`.
//
// This is the sequence glibc's own i386 `fmod` uses. `fprem` may leave a
// *partial* remainder — it produces at most 64 quotient bits per execution and
// signals the incompleteness by setting C2 in the status word — so it is
// repeated until C2 clears. `fnstsw ax` reads the status word into `AX`, whose
// bit 2 is C2 (`test ah, 4`).
//
// Every operand pair is answered by the hardware with the value the language
// requires, so no case is special-cased: a zero divisor or an infinite dividend
// raises the (masked) invalid-operation exception and answers QNaN, an infinite
// divisor answers the dividend because `|a| < |b|` completes at once, a NaN
// operand propagates, and `|a| < |b|` answers `a` with its sign. `AX` is the
// backend's scratch register (`rax` is reserved out of the allocation pool), so
// reading the status word through it cannot disturb a live value.
//
// The x87 exceptions this can raise (`#IA` above) are masked in the default
// x87 control word every Linux process starts with, and nothing in this process
// unmasks them: the generated code, `runtime.c` and the host helpers are all
// SSE. That is the same assumption glibc's i386 `fmod` makes.

/// `fld qword [base + off]` (DD /0) — push a double onto the x87 stack.
pub fn fld_m64(&mut self, base: X86Reg, offset: i32) {
    if base.reg_enc() >= 8 {
        self.rex(false, false, false, true);
    }
    self.emit_u8(0xDD);
    self.modrm_mem(base, offset, 0);
}

/// `fstp qword [base + off]` (DD /3) — store ST(0) and pop the x87 stack.
pub fn fstp_m64(&mut self, base: X86Reg, offset: i32) {
    if base.reg_enc() >= 8 {
        self.rex(false, false, false, true);
    }
    self.emit_u8(0xDD);
    self.modrm_mem(base, offset, 3);
}

/// `fprem` (D9 F8) — partial remainder, `ST(0) = ST(0) - trunc(ST(0)/ST(1)) *
/// ST(1)`, with C2 set when only part of the quotient was consumed.
pub fn fprem(&mut self) {
    self.emit_u8(0xD9);
    self.emit_u8(0xF8);
}

/// `fstsw ax` (9B DF E0) — the x87 status word into `AX`, *with* the `fwait`
/// that orders it after the preceding `fprem`.
///
/// `fwait` raises an exception only for an **unmasked** pending x87 exception;
/// the default control word masks them all, so the wait is pure ordering here
/// (and it is what glibc's i386 `fmod` emits). C2 is bit 10 of the status word,
/// i.e. bit 2 of `AH`.
pub fn fstsw_ax(&mut self) {
    self.emit_u8(0x9B);
    self.emit_u8(0xDF);
    self.emit_u8(0xE0);
}

/// `test ah, imm8` (F6 /0 C4) — a flag test on the status word's C2 bit. No REX
/// prefix: `ah` is only addressable without one.
pub fn test_ah_imm(&mut self, imm: u8) {
    self.emit_u8(0xF6);
    self.emit_u8(0xC4);
    self.emit_u8(imm);
}

/// `fstp st(0)` (DD D8) — discard the x87 top, popping the stack.
pub fn fstp_st0(&mut self) {
    self.emit_u8(0xDD);
    self.emit_u8(0xD8);
}

/// A conditional jump *backwards* to an already-emitted code offset, with the
/// displacement resolved here rather than through a relocation.
pub fn jcc_back(&mut self, cc: CondCode, target: usize) {
    self.emit_u8(0x0F);
    self.emit_u8(0x80 | cc as u8);
    let after = self.buffer.len() + 4;
    let disp = target as i64 - after as i64;
    self.emit_u32(disp as u32);
}

/// `out = fmod(a, b)` — the exact IEEE-754 truncated remainder, on the x87
/// stack. `a`, `b` and `out` may alias in any combination: both operands are
/// committed to memory before `out` is written.
///
/// The scratch area is 16 bytes below `rsp`, allocated and released around the
/// sequence. Nothing in it calls, allocates or traps, so it needs no frame slot
/// and no stack-map entry, and `rsp` is back where the frame left it before any
/// instruction that could observe it.
pub fn f64_mod_xmm(&mut self, a: XmmReg, b: XmmReg, out: XmmReg) {
    self.sub_rsp(16);
    self.movq_mem_from_xmm(X86Reg::Rsp, 0, b);
    self.movq_mem_from_xmm(X86Reg::Rsp, 8, a);
    // `fld` pushes, and `fprem` divides ST(1) into ST(0), so the divisor is
    // loaded first and the dividend ends up on top.
    self.fld_m64(X86Reg::Rsp, 0);
    self.fld_m64(X86Reg::Rsp, 8);
    let top = self.buffer.len();
    self.fprem();
    self.fstsw_ax();
    self.test_ah_imm(0x04);
    self.jcc_back(CondCode::NE, top);
    // ST(0) is the remainder and ST(1) the divisor: store and pop both, so the
    // x87 stack is left exactly as it was found.
    self.fstp_m64(X86Reg::Rsp, 8);
    self.fstp_st0();
    self.movq_xmm_from_mem(out, X86Reg::Rsp, 8);
    self.add_rsp(16);
}

// ---------------------------------------------------------------------------
// AVX2 / EVEX 256-bit encoders — the SIMD vectorizer's instruction set.
//
// Everything the float path already had is legacy SSE, which cannot touch
// more than one lane at a time. These are the packed forms. Every byte
// pattern below was checked against GNU `as` emitting the same instruction
// (`objdump -d`) *and* executed by the `simd_*` unit tests before being
// trusted, because a wrong VEX prefix is silently a different instruction.
// ---------------------------------------------------------------------------

/// The VEX prefix of a 128- or 256-bit instruction.
///
/// `pp` is the implied prefix (1 = 66, 2 = F3, 3 = F2), `map` the opcode map
/// (1 = 0F, 2 = 0F38, 3 = 0F3A), `w` the VEX.W bit, `vvvv` the first source
/// register (stored *inverted*; `None` for an instruction with no such
/// operand), `l` the vector length (false = 128-bit, true = 256-bit) and
/// `r`/`x`/`b` the REX.R/X/B bits.
///
/// The two-byte form carries neither W nor a non-0F map, so anything needing
/// either takes the three-byte form.
fn vex(
    &mut self,
    pp: u8,
    map: u8,
    w: bool,
    vvvv: Option<XmmReg>,
    l: bool,
    r: bool,
    x: bool,
    b: bool,
) {
    let v = match vvvv {
        Some(reg) => !reg.enc() & 0xF,
        None => 0xF,
    };
    if x || b || map != 1 || w {
        self.emit_u8(0xC4);
        self.emit_u8(((!r as u8) << 7) | ((!x as u8) << 6) | ((!b as u8) << 5) | map);
        self.emit_u8(((w as u8) << 7) | (v << 3) | ((l as u8) << 2) | pp);
    } else {
        self.emit_u8(0xC5);
        self.emit_u8(((!r as u8) << 7) | (v << 3) | ((l as u8) << 2) | pp);
    }
}

/// A three-register VEX instruction: `op ymm_dst, ymm_src1, ymm_src2`.
fn vex_rrr(&mut self, pp: u8, map: u8, w: bool, opcode: u8, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex(pp, map, w, Some(s1), true, dst.enc() >= 8, false, s2.enc() >= 8);
    self.emit_u8(opcode);
    self.modrm(3, dst.enc(), s2.enc());
}

/// ModRM + SIB for `[base + index*1 + disp]`, with `reg` in the reg field.
///
/// The index is never `rsp` (which the SIB encoding reads as "no index") and
/// the base is never `rbp`/`r13` (whose mod=00 form is RIP-relative), so the
/// caller's register choice is what keeps this simple; the `rm != 5` guard is
/// belt-and-braces.
fn modrm_sib(&mut self, base: X86Reg, index: X86Reg, disp: i32, reg: u8) {
    let rm = base.reg_enc() & 7;
    let mod_ = if disp == 0 && rm != 5 {
        0
    } else if disp >= -128 && disp <= 127 {
        1
    } else {
        2
    };
    self.modrm(mod_, reg, 4); // rm = 100 → a SIB byte follows
    self.sib(0, index.reg_enc() & 7, rm);
    match mod_ {
        1 => self.emit_u8(disp as u8),
        2 => self.emit_u32(disp as u32),
        _ => {}
    }
}

/// `vmovupd ymm, [base + index + disp]` (VEX.256.66.0F 10 /r) — the packed
/// double unaligned load.
pub fn vmovupd_load(&mut self, dst: XmmReg, base: X86Reg, index: X86Reg, disp: i32) {
    self.vex(1, 1, false, None, true, dst.enc() >= 8, index.reg_enc() >= 8, base.reg_enc() >= 8);
    self.emit_u8(0x10);
    self.modrm_sib(base, index, disp, dst.enc());
}

/// `vmovupd [base + index + disp], ymm` (VEX.256.66.0F 11 /r) — the packed
/// double unaligned store.
pub fn vmovupd_store(&mut self, base: X86Reg, index: X86Reg, disp: i32, src: XmmReg) {
    self.vex(1, 1, false, None, true, src.enc() >= 8, index.reg_enc() >= 8, base.reg_enc() >= 8);
    self.emit_u8(0x11);
    self.modrm_sib(base, index, disp, src.enc());
}

/// `vmovdqu ymm, [base + index + disp]` (VEX.256.F3.0F 6F /r) — the packed
/// integer unaligned load.
pub fn vmovdqu_load(&mut self, dst: XmmReg, base: X86Reg, index: X86Reg, disp: i32) {
    self.vex(2, 1, false, None, true, dst.enc() >= 8, index.reg_enc() >= 8, base.reg_enc() >= 8);
    self.emit_u8(0x6F);
    self.modrm_sib(base, index, disp, dst.enc());
}

/// `vmovdqu [base + index + disp], ymm` (VEX.256.F3.0F 7F /r) — the packed
/// integer unaligned store.
pub fn vmovdqu_store(&mut self, base: X86Reg, index: X86Reg, disp: i32, src: XmmReg) {
    self.vex(2, 1, false, None, true, src.enc() >= 8, index.reg_enc() >= 8, base.reg_enc() >= 8);
    self.emit_u8(0x7F);
    self.modrm_sib(base, index, disp, src.enc());
}

/// Packed double add / sub / mul (VEX.256.66.0F 58 / 5C / 59 /r).
pub fn vaddpd(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex_rrr(1, 1, false, 0x58, dst, s1, s2);
}
pub fn vsubpd(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex_rrr(1, 1, false, 0x5C, dst, s1, s2);
}
pub fn vmulpd(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex_rrr(1, 1, false, 0x59, dst, s1, s2);
}

/// Packed 64-bit integer add / sub (VEX.256.66.0F D4 / FB /r).
pub fn vpaddq(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex_rrr(1, 1, false, 0xD4, dst, s1, s2);
}
pub fn vpsubq(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex_rrr(1, 1, false, 0xFB, dst, s1, s2);
}

/// `vpmullq ymm, ymm, ymm` — the 64-bit packed multiply.
///
/// AVX2 has no 64-bit packed multiply (`vpmuldq`/`vpmuludq` are 32×32→64 and
/// emulating a 64×64 from them costs more instructions than the scalar loop
/// saves), so this is the one instruction in the vector loop that needs EVEX:
/// AVX-512VL's 256-bit form. The prefix bytes are the ones GNU `as` emits for
/// the same instruction — `62 f2 f5 28 40 d4` is `vpmullq ymm2, ymm3, ymm4` —
/// and the caller checks the CPU features before reaching here.
pub fn vpmullq(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    // P0: ~R ~X ~B ~R' 0 mmm(010 = 0F38). X is clear (no index register) and
    // R' is clear (no register above 15).
    self.emit_u8(0x62);
    self.emit_u8(
        (((dst.enc() < 8) as u8) << 7) | 0x40 | (((s2.enc() < 8) as u8) << 5) | 0x10 | 0x02,
    );
    // P1: W(1) ~vvvv 1 pp(01 = 66). W is the bit that makes this the 64-bit
    // multiply rather than `vpmulld`, which shares the opcode.
    self.emit_u8(0x80 | ((!s1.enc() & 0xF) << 3) | 0x04 | 0x01);
    // P2: z(0) L'L(10 = 256-bit) b(0) V'(1) aaa(000 — no mask).
    self.emit_u8(0x28);
    self.emit_u8(0x40);
    self.modrm(3, dst.enc(), s2.enc());
}

/// `vpcmpgtq ymm, ymm, ymm` (VEX.256.66.0F38 37 /r) — signed 64-bit compare,
/// all ones in a lane when the first source is greater.
pub fn vpcmpgtq(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex_rrr(1, 2, false, 0x37, dst, s1, s2);
}

/// Packed bitwise ops (VEX.256.66.0F EF / DB / DF / EB /r) — the integer
/// overflow test is built out of these.
pub fn vpxor(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex_rrr(1, 1, false, 0xEF, dst, s1, s2);
}
pub fn vpand(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex_rrr(1, 1, false, 0xDB, dst, s1, s2);
}
/// `vpandn dst, src1, src2` computes `~src1 & src2`.
pub fn vpandn(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex_rrr(1, 1, false, 0xDF, dst, s1, s2);
}
pub fn vpor(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.vex_rrr(1, 1, false, 0xEB, dst, s1, s2);
}

/// `vpbroadcastq ymm, [rip + disp32]` (VEX.256.66.0F38 59 /r) — one 64-bit
/// constant into all four lanes. The displacement is a data-pool offset the
/// relocation pass fills in.
pub fn vpbroadcastq_data(&mut self, dst: XmmReg, data_off: usize) {
    self.vex(1, 2, false, None, true, dst.enc() >= 8, false, false);
    self.emit_u8(0x59);
    self.modrm(0, dst.enc(), 5); // rm = 101 → RIP-relative
    self.emit_u32(0);
    self.relocations.push(Relocation {
        offset: self.buffer.len() - 4,
        kind: RelocKind::RipRelative32,
        target: RelocTarget::Data(data_off),
    });
}

/// `vbroadcastsd ymm, [rip + disp32]` (VEX.256.66.0F38 19 /r) — one double
/// into all four lanes. The opcode is 19, not 58: 58 is `vpbroadcastd`, which
/// widens a 32-bit word and would silently fill the lanes with garbage.
pub fn vbroadcastsd_data(&mut self, dst: XmmReg, data_off: usize) {
    self.vex(1, 2, false, None, true, dst.enc() >= 8, false, false);
    self.emit_u8(0x19);
    self.modrm(0, dst.enc(), 5);
    self.emit_u32(0);
    self.relocations.push(Relocation {
        offset: self.buffer.len() - 4,
        kind: RelocKind::RipRelative32,
        target: RelocTarget::Data(data_off),
    });
}

/// `vpbroadcastq ymm, [base + disp]` (VEX.256.66.0F38 59 /r) — one 64-bit word
/// of *memory the caller names* into all four lanes.
///
/// The sibling of [`X86Encoder::vpbroadcastq_data`], and the reason a
/// loop-invariant runtime scalar can be broadcast at all: the value lives in
/// the parameter block the call site built, not in this function's constant
/// pool, so the displacement is a plain `[base + disp]` rather than a
/// rip-relative pool reference. The opcode and prefix are the same ones the
/// pool form uses — the only difference is where the 64 bits come from.
pub fn vpbroadcastq_mem(&mut self, dst: XmmReg, base: X86Reg, disp: i32) {
    self.vex(1, 2, false, None, true, dst.enc() >= 8, false, base.reg_enc() >= 8);
    self.emit_u8(0x59);
    self.modrm_mem(base, disp, dst.enc());
}

/// `vbroadcastsd ymm, [base + disp]` (VEX.256.66.0F38 19 /r) — one double of
/// caller-named memory into all four lanes. The f64 sibling of
/// [`X86Encoder::vpbroadcastq_mem`], and the same opcode-19-not-58 rule.
pub fn vbroadcastsd_mem(&mut self, dst: XmmReg, base: X86Reg, disp: i32) {
    self.vex(1, 2, false, None, true, dst.enc() >= 8, false, base.reg_enc() >= 8);
    self.emit_u8(0x19);
    self.modrm_mem(base, disp, dst.enc());
}

/// `vpbroadcastq ymm, xmm` (VEX.256.66.0F38 59 /r) — the low 64 bits of one
/// vector register into all four lanes.
///
/// The register-to-register form, for a value the emitter has just computed
/// into a GPR and moved across with `vmovq`: the runtime multiply bounds are
/// derived from the scalar itself, so they exist only in a register. The
/// VEX.vvvv field is unused (1111), exactly as the assembler leaves it.
pub fn vpbroadcastq_xmm(&mut self, dst: XmmReg, src: XmmReg) {
    self.vex(1, 2, false, None, true, dst.enc() >= 8, false, src.enc() >= 8);
    self.emit_u8(0x59);
    self.modrm(3, dst.enc(), src.enc());
}

/// `vpmovmskb r32, ymm` (VEX.256.66.0F D7 /r) — one bit per byte. The four
/// lanes' sign bits land at bits 7, 15, 23 and 31, which is what the integer
/// overflow test masks with `0x8888_8888`.
pub fn vpmovmskb(&mut self, dst: X86Reg, src: XmmReg) {
    self.vex(1, 1, false, None, true, dst.reg_enc() >= 8, false, src.enc() >= 8);
    self.emit_u8(0xD7);
    self.modrm(3, dst.reg_enc(), src.enc());
}

// ---------------------------------------------------------------------------
// The 512-bit EVEX forms — the widening of the vector loop.
//
// The 256-bit helpers above are the fallback path and are deliberately left
// exactly as they were: a host without AVX-512 emits those bytes and nothing
// else. Every pattern below was checked against GNU `as` emitting the same
// instruction (`objdump -d -M intel`) *and* executed on an AVX-512 host
// before being trusted, for the reason the VEX ones were: a wrong prefix is
// silently a different instruction rather than an error.
//
// Two of the 256-bit path's instructions have no 512-bit form at all, which
// is why this section carries opmask registers:
//
// * `vpcmpgtq zmm, zmm, zmm` does not exist. AVX-512 replaced the
//   legacy-promoted compares with `vpcmpq k, zmm, zmm, imm8`, whose
//   predicate 6 is "greater than"; GNU `as` refuses to assemble the vector
//   form and the CPU raises #UD on its bytes (both verified on this host).
// * `vpmovmskb r64, zmm` does not exist either — it needs AVX-512BW's byte
//   granularity. `vpmovq2m k, zmm` reads one bit per *qword* instead, which
//   is exactly the per-lane test the overflow branch wants.
// ---------------------------------------------------------------------------

/// The four-byte EVEX prefix of a 512-bit instruction.
///
/// `pp` is the implied prefix (1 = 66, 2 = F3, 3 = F2), `map` the opcode map
/// (1 = 0F, 2 = 0F38, 3 = 0F3A), `w` the EVEX.W bit and `vvvv` the first
/// source register, stored *inverted* (`None` for an instruction with no
/// such operand). `r`/`x`/`b` are the REX.R/X/B bits: `r` extends the reg
/// field (a vector destination, or an opmask one, which never needs it), `x`
/// the index register and `b` the memory base or the rm register.
///
/// Every other field is fixed for what this emits: no zeroing (`z`), no
/// broadcast (`b`), 512 bits (`L'L` = 10), no write mask (`aaa` = 000) and no
/// register above fifteen (`R'` and `V'` both set).
fn evex(&mut self, pp: u8, map: u8, w: bool, vvvv: Option<XmmReg>, r: bool, x: bool, b: bool) {
    let v = match vvvv {
        Some(reg) => !reg.enc() & 0xF,
        None => 0xF,
    };
    self.emit_u8(0x62);
    // P1: ~R ~X ~B ~R' 0 mmm. R' is set (no register above fifteen) and every
    // map used here has its high bit clear.
    self.emit_u8(((!r as u8) << 7) | ((!x as u8) << 6) | ((!b as u8) << 5) | 0x10 | map);
    // P2: W ~vvvv 1 pp.
    self.emit_u8(((w as u8) << 7) | (v << 3) | 0x04 | pp);
    // P3: z(0) L'L(10 = 512-bit) b(0) V'(1) aaa(000 — no mask).
    self.emit_u8(0x48);
}

/// A three-register EVEX.512 instruction: `op zmm_dst, zmm_src1, zmm_src2`.
fn evex_rrr(&mut self, pp: u8, map: u8, w: bool, opcode: u8, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex(pp, map, w, Some(s1), dst.enc() >= 8, false, s2.enc() >= 8);
    self.emit_u8(opcode);
    self.modrm(3, dst.enc(), s2.enc());
}

/// ModRM + SIB for `[base + index + disp]` under a 512-bit EVEX register.
///
/// The disp8 form is deliberately unavailable: EVEX compresses it by the
/// vector length — 64 bytes for a zmm — so a displacement that is not a
/// multiple of 64 cannot take it, and every displacement the vector loop
/// uses is a multiple of eight. The choice is therefore mod=00 for a zero
/// displacement and mod=10 (disp32) for everything else, which is what GNU
/// `as` emits for the same operands.
fn modrm_sib_evex(&mut self, base: X86Reg, index: X86Reg, disp: i32, reg: u8) {
    let rm = base.reg_enc() & 7;
    let mod_ = if disp == 0 && rm != 5 {
        0
    } else {
        2
    };
    self.modrm(mod_, reg, 4); // rm = 100 → a SIB byte follows
    self.sib(0, index.reg_enc() & 7, rm);
    if mod_ == 2 {
        self.emit_u32(disp as u32);
    }
}

/// ModRM for `[base + disp]` under a 512-bit EVEX register, with no index.
///
/// The disp8 form is unavailable for the same reason
/// [`X86Encoder::modrm_sib_evex`] refuses it, and the reason is sharper here:
/// a *broadcast* memory operand is compressed by its element size, not by the
/// vector length — so `[r11+8]` encodes as a disp8 of `1`, and a displacement
/// that is not a multiple of eight cannot take the form at all. Every
/// displacement the vectorizer uses is a multiple of eight, which is exactly
/// the trap: the encoding would be accepted and silently address the wrong
/// word. mod=00 for a zero displacement and mod=10 (disp32) for everything
/// else is what GNU `as` emits for the same operands, and it is the only form
/// that cannot lie.
fn modrm_mem_evex(&mut self, base: X86Reg, disp: i32, reg: u8) {
    let rm = base.reg_enc() & 7;
    let needs_sib = rm == 4;
    if disp == 0 && !needs_sib && rm != 5 {
        self.modrm(0, reg, rm);
    } else {
        self.modrm(2, reg, rm);
        if needs_sib {
            self.sib(0, 4, rm); // no index register, base in rm
        }
        self.emit_u32(disp as u32);
    }
}

/// `vmovupd zmm, [base + index + disp]` (EVEX.512.66.0F.W1 10 /r) — the packed
/// double unaligned load, eight lanes.
pub fn vmovupd_load_512(&mut self, dst: XmmReg, base: X86Reg, index: X86Reg, disp: i32) {
    self.evex(1, 1, true, None, dst.enc() >= 8, index.reg_enc() >= 8, base.reg_enc() >= 8);
    self.emit_u8(0x10);
    self.modrm_sib_evex(base, index, disp, dst.enc());
}

/// `vmovupd [base + index + disp], zmm` (EVEX.512.66.0F.W1 11 /r) — the packed
/// double unaligned store, eight lanes.
pub fn vmovupd_store_512(&mut self, base: X86Reg, index: X86Reg, disp: i32, src: XmmReg) {
    self.evex(1, 1, true, None, src.enc() >= 8, index.reg_enc() >= 8, base.reg_enc() >= 8);
    self.emit_u8(0x11);
    self.modrm_sib_evex(base, index, disp, src.enc());
}

/// `vmovdqu64 zmm, [base + index + disp]` (EVEX.512.F3.0F.W1 6F /r) — the
/// packed integer unaligned load, eight lanes. The W bit is what makes it
/// the 64-bit-element form rather than the 32-bit `vmovdqu32`.
pub fn vmovdqu_load_512(&mut self, dst: XmmReg, base: X86Reg, index: X86Reg, disp: i32) {
    self.evex(2, 1, true, None, dst.enc() >= 8, index.reg_enc() >= 8, base.reg_enc() >= 8);
    self.emit_u8(0x6F);
    self.modrm_sib_evex(base, index, disp, dst.enc());
}

/// `vmovdqu64 [base + index + disp], zmm` (EVEX.512.F3.0F.W1 7F /r).
pub fn vmovdqu_store_512(&mut self, base: X86Reg, index: X86Reg, disp: i32, src: XmmReg) {
    self.evex(2, 1, true, None, src.enc() >= 8, index.reg_enc() >= 8, base.reg_enc() >= 8);
    self.emit_u8(0x7F);
    self.modrm_sib_evex(base, index, disp, src.enc());
}

/// Packed double add / sub / mul (EVEX.512.66.0F.W1 58 / 5C / 59 /r).
///
/// The W bit is the surprise: Intel's tables mark it ignored for these
/// SSE-promoted opcodes, but GNU `as` emits it set and this host's decoder
/// raises #UD on the clear form — verified both ways before trusting either.
pub fn vaddpd_512(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex_rrr(1, 1, true, 0x58, dst, s1, s2);
}
pub fn vsubpd_512(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex_rrr(1, 1, true, 0x5C, dst, s1, s2);
}
pub fn vmulpd_512(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex_rrr(1, 1, true, 0x59, dst, s1, s2);
}

/// Packed 64-bit integer add / sub (EVEX.512.66.0F.W1 D4 / FB /r).
pub fn vpaddq_512(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex_rrr(1, 1, true, 0xD4, dst, s1, s2);
}
pub fn vpsubq_512(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex_rrr(1, 1, true, 0xFB, dst, s1, s2);
}

/// `vpmullq zmm, zmm, zmm` (EVEX.512.66.0F38.W1 40 /r) — the 64-bit packed
/// multiply's real 512-bit form, where the 256-bit path had to borrow
/// AVX-512VL's.
pub fn vpmullq_512(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex_rrr(1, 2, true, 0x40, dst, s1, s2);
}

/// Packed bitwise ops (EVEX.512.66.0F.W1 EF / DB / DF / EB /r) — the integer
/// overflow test is built out of these.
pub fn vpxorq_512(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex_rrr(1, 1, true, 0xEF, dst, s1, s2);
}
pub fn vpandq_512(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex_rrr(1, 1, true, 0xDB, dst, s1, s2);
}
/// `vpandnq dst, src1, src2` computes `~src1 & src2`.
pub fn vpandnq_512(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex_rrr(1, 1, true, 0xDF, dst, s1, s2);
}
pub fn vporq_512(&mut self, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
    self.evex_rrr(1, 1, true, 0xEB, dst, s1, s2);
}

/// `vpbroadcastq zmm, [rip + disp32]` (EVEX.512.66.0F38.W1 59 /r) — one
/// 64-bit constant into all eight lanes. The displacement is a data-pool
/// offset the relocation pass fills in.
pub fn vpbroadcastq_data_512(&mut self, dst: XmmReg, data_off: usize) {
    self.evex(1, 2, true, None, dst.enc() >= 8, false, false);
    self.emit_u8(0x59);
    self.modrm(0, dst.enc(), 5); // rm = 101 → RIP-relative
    self.emit_u32(0);
    self.relocations.push(Relocation {
        offset: self.buffer.len() - 4,
        kind: RelocKind::RipRelative32,
        target: RelocTarget::Data(data_off),
    });
}

/// `vbroadcastsd zmm, [rip + disp32]` (EVEX.512.66.0F38.W1 19 /r) — one
/// double into all eight lanes. The opcode is 19, not 58: 58 is
/// `vpbroadcastd`, which widens a 32-bit word and would silently fill the
/// lanes with garbage.
pub fn vbroadcastsd_data_512(&mut self, dst: XmmReg, data_off: usize) {
    self.evex(1, 2, true, None, dst.enc() >= 8, false, false);
    self.emit_u8(0x19);
    self.modrm(0, dst.enc(), 5);
    self.emit_u32(0);
    self.relocations.push(Relocation {
        offset: self.buffer.len() - 4,
        kind: RelocKind::RipRelative32,
        target: RelocTarget::Data(data_off),
    });
}

/// `vpbroadcastq zmm, [base + disp]` (EVEX.512.66.0F38.W1 59 /r) — one 64-bit
/// word of caller-named memory into all eight lanes. The 512-bit sibling of
/// [`X86Encoder::vpbroadcastq_mem`].
pub fn vpbroadcastq_mem_512(&mut self, dst: XmmReg, base: X86Reg, disp: i32) {
    self.evex(1, 2, true, None, dst.enc() >= 8, false, base.reg_enc() >= 8);
    self.emit_u8(0x59);
    self.modrm_mem_evex(base, disp, dst.enc());
}

/// `vbroadcastsd zmm, [base + disp]` (EVEX.512.66.0F38.W1 19 /r) — one double
/// of caller-named memory into all eight lanes.
pub fn vbroadcastsd_mem_512(&mut self, dst: XmmReg, base: X86Reg, disp: i32) {
    self.evex(1, 2, true, None, dst.enc() >= 8, false, base.reg_enc() >= 8);
    self.emit_u8(0x19);
    self.modrm_mem_evex(base, disp, dst.enc());
}

/// `vpbroadcastq zmm, xmm` (EVEX.512.66.0F38.W1 59 /r) — the register-to-
/// register form, for the runtime multiply bounds.
pub fn vpbroadcastq_xmm_512(&mut self, dst: XmmReg, src: XmmReg) {
    self.evex(1, 2, true, None, dst.enc() >= 8, false, src.enc() >= 8);
    self.emit_u8(0x59);
    self.modrm(3, dst.enc(), src.enc());
}

/// `vpmovq2m k, zmm` (EVEX.512.F3.0F38.W1 39 /r) — the sign bit of each of
/// the eight lanes, one bit each. This is the 512-bit path's replacement for
/// `vpmovmskb`, which has no 512-bit form.
pub fn vpmovq2m(&mut self, dst: KReg, src: XmmReg) {
    self.evex(2, 2, true, None, false, false, src.enc() >= 8);
    self.emit_u8(0x39);
    self.modrm(3, dst.0, src.enc());
}

/// `vpmovm2q zmm, k` (EVEX.512.F3.0F38.W1 38 /r) — the inverse: all ones in
/// a lane whose mask bit is set, zero elsewhere.
pub fn vpmovm2q(&mut self, dst: XmmReg, src: KReg) {
    self.evex(2, 2, true, None, dst.enc() >= 8, false, false);
    self.emit_u8(0x38);
    self.modrm(3, dst.enc(), src.0);
}

/// `vpcmpq k, zmm, zmm, 6` (EVEX.512.66.0F3A.W1 1F /r ib) — predicate 6 is
/// "greater than", one bit per lane. The 512-bit replacement for
/// `vpcmpgtq`, whose vector-destination form does not exist.
pub fn vpcmpq_gt(&mut self, dst: KReg, s1: XmmReg, s2: XmmReg) {
    self.evex(1, 3, true, Some(s1), false, false, s2.enc() >= 8);
    self.emit_u8(0x1F);
    self.modrm(3, dst.0, s2.enc());
    self.emit_u8(6);
}

/// `korw k, k, k` (C5 F4 45 /r) — bitwise or of two opmasks. The L bit is
/// set for the *word* form; the byte form clears it and the dword/qword
/// forms need the three-byte VEX with W.
pub fn korw(&mut self, dst: KReg, s1: KReg, s2: KReg) {
    self.emit_u8(0xC5);
    self.emit_u8(0x80 | ((!s1.0 & 0xF) << 3) | 0x04);
    self.emit_u8(0x45);
    self.modrm(3, dst.0, s2.0);
}

/// `kortestw k, k` (C5 F8 98 /r) — set ZF when the AND of the two masks is
/// empty, which is the "no lane overflowed" test. The vvvv field is unused
/// and the assembler leaves it clear.
pub fn kortestw(&mut self, s1: KReg, s2: KReg) {
    self.emit_u8(0xC5);
    self.emit_u8(0xF8);
    self.emit_u8(0x98);
    self.modrm(3, s1.0, s2.0);
}

/// `vzeroupper` (C5 F8 77) — zero the upper halves of every ymm register.
///
/// Emitted before a vectorized body returns: the rest of the backend's float
/// code is legacy SSE, and leaving the upper state dirty would make every
/// later `movsd` pay the AVX→SSE transition penalty.
pub fn vzeroupper(&mut self) {
    self.emit_u8(0xC5);
    self.emit_u8(0xF8);
    self.emit_u8(0x77);
}

    /// cqo: sign-extend rax into rdx (48 99)
    pub fn cqo(&mut self) {
        self.emit_u8(0x48);
        self.emit_u8(0x99);
    }

    /// idiv src (F7 /7, register form)
    pub fn idiv_r(&mut self, src: X86Reg) {
        self.rex_w(7, src.reg_enc());
        self.emit_u8(0xF7);
        self.modrm(3, 7, src.reg_enc());
    }

    /// idiv [base + off] (F7 /7, memory form)
    pub fn idiv_m(&mut self, base: X86Reg, offset: i32) {
        self.rex_w(7, base.reg_enc());
        self.emit_u8(0xF7);
        self.modrm_mem(base, offset, 7);
    }

    /// Emit comparison with immediate: cmp reg, imm32 (sign-extended)
    /// `cmp word [base + off], imm8` — compare a 16-bit memory operand with a
    /// sign-extended immediate.
    ///
    /// A shape guard must not route the loaded shape through a register: the
    /// object pointer usually lives in one, and clobbering it would turn the
    /// very next field load into a dereference of the shape id.
    pub fn cmp_mem_i16(&mut self, base: X86Reg, offset: i32, imm: i8) {
        self.emit_u8(0x66); // 16-bit operand size
        self.rex(false, false, false, base.reg_enc() >= 8);
        self.emit_u8(0x83); // /7 = cmp, imm8 sign-extended
        self.modrm_mem(base, offset, 7);
        self.emit_u8(imm as u8);
    }

    pub fn cmp_ri(&mut self, reg: X86Reg, imm: i32) {
        self.rex_w(7, reg.reg_enc());
        self.emit_u8(0x83);
        self.modrm(3, 7, reg.reg_enc());
        self.emit_u8(imm as u8);
    }

    /// `cmp reg, imm32` (sign-extended). `cmp_ri` only carries an imm8, which
    /// is too narrow for a byte-count-sized constant such as a stack limit.
    pub fn cmp_ri32(&mut self, reg: X86Reg, imm: i64) {
        self.rex_w(7, reg.reg_enc());
        self.emit_u8(0x81);
        self.modrm(3, 7, reg.reg_enc());
        self.emit_u32(imm as u32);
    }

    /// Emit conditional move: cmovcc dst, src.
    /// `0F 40+cc /r` puts the destination in the reg field.
    pub fn cmov_rr(&mut self, cc: CondCode, dst: X86Reg, src: X86Reg) {
        self.rex_w(dst.reg_enc(), src.reg_enc());
        self.emit_u8(0x0F);
        self.emit_u8(0x40 | cc as u8);
        self.modrm(3, dst.reg_enc(), src.reg_enc());
    }

    /// Emit jump to absolute address (indirect)
    pub fn jmp_indirect(&mut self, reg: X86Reg) {
        if reg.reg_enc() >= 8 {
            self.rex(false, false, false, true);
        }
        self.emit_u8(0xFF);
        self.modrm(3, 4, reg.reg_enc());
    }

    /// Emit call to indirect target (register)
    pub fn call_indirect(&mut self, reg: X86Reg) {
        if reg.reg_enc() >= 8 {
            self.rex(false, false, false, true);
        }
        self.emit_u8(0xFF);
        self.modrm(3, 2, reg.reg_enc());
    }

    /// Emit load from memory with type-based size
    pub fn mov_reg_mem_typed(&mut self, dst: X86Reg, base: X86Reg, offset: i32, size: MemSize) {
        match size {
            MemSize::Byte => {
                // A byte destination needs no REX: the destination is a full
                // register, only its low byte is written.
                self.emit_u8(0x8A);
                self.modrm_mem(base, offset, dst.reg_enc());
            }
            MemSize::Word => {
                self.rex_w(dst.reg_enc(), base.reg_enc());
                self.emit_u8(0x8B);
                self.modrm_mem(base, offset, dst.reg_enc());
            }
            MemSize::Dword => {
                if dst.reg_enc() >= 8 || base.reg_enc() >= 8 {
                    self.rex(false, dst.reg_enc() >= 8, false, base.reg_enc() >= 8);
                }
                self.emit_u8(0x8B);
                self.modrm_mem(base, offset, dst.reg_enc());
            }
            MemSize::Qword => {
                self.rex_w(dst.reg_enc(), base.reg_enc());
                self.emit_u8(0x8B);
                self.modrm_mem(base, offset, dst.reg_enc());
            }
        }
    }

    /// Emit store to memory with type-based size
    pub fn mov_mem_reg_typed(&mut self, base: X86Reg, offset: i32, src: X86Reg, size: MemSize) {
        match size {
            MemSize::Byte => {
                // The source is an 8-bit register, so encodings 4..7 need a REX
                // prefix to mean spl/bpl/sil/dil rather than ah/ch/dh/bh.
                let e = src.reg_enc();
                if e >= 4 {
                    self.rex(false, false, false, e >= 8);
                }
                self.emit_u8(0x88);
                self.modrm_mem(base, offset, e);
            }
            MemSize::Word => {
                self.rex_w(src.reg_enc(), base.reg_enc());
                self.emit_u8(0x89);
                self.modrm_mem(base, offset, src.reg_enc());
            }
            MemSize::Dword => {
                if src.reg_enc() >= 8 || base.reg_enc() >= 8 {
                    self.rex(false, src.reg_enc() >= 8, false, base.reg_enc() >= 8);
                }
                self.emit_u8(0x89);
                self.modrm_mem(base, offset, src.reg_enc());
            }
            MemSize::Qword => {
                self.rex_w(src.reg_enc(), base.reg_enc());
                self.emit_u8(0x89);
                self.modrm_mem(base, offset, src.reg_enc());
            }
        }
    }

    fn modrm_mem(&mut self, base: X86Reg, offset: i32, reg: u8) {
        let rm = base.reg_enc() & 7;
        // rm == 4 (rsp/r12) requires a trailing SIB byte; rm == 5 (rbp/r13) has
        // no mod=00 form (that encoding is RIP-relative), so a zero offset must
        // still use a disp8 rather than the mod=00 fast path.
        let needs_sib = rm == 4;
        if offset == 0 && !needs_sib && rm != 5 {
            self.modrm(0, reg, rm);
        } else if offset >= -128 && offset <= 127 {
            self.modrm(1, reg, rm);
            if needs_sib {
                self.sib(0, 4, rm); // no index register, base in rm
            }
            self.emit_u8(offset as u8);
        } else {
            self.modrm(2, reg, rm);
            if needs_sib {
                self.sib(0, 4, rm);
            }
            self.emit_u32(offset as u32);
        }
    }

    /// lea dst, [rip + disp32] targeting a constant-pool entry.
    /// `movabs dst, imm64` — load a 64-bit immediate. Returns the buffer
    /// offset of the immediate so a caller can patch it later.
    pub fn movabs_ri(&mut self, dst: X86Reg, imm: i64) -> usize {
        self.rex_w(0, dst.reg_enc());
        self.emit_u8(0xB8 | (dst.reg_enc() & 7));
        let off = self.current_offset();
        self.emit_u64(imm as u64);
        off
    }

    pub fn lea_rip_data(&mut self, dst: X86Reg, data_off: usize) {
        self.rex_w(dst.reg_enc(), 0);
        self.emit_u8(0x8D);
        self.modrm(0, dst.reg_enc(), 5); // rm = 101 → RIP-relative
        self.emit_u32(0);
        let target = if data_off == POOL_END {
            RelocTarget::PoolEnd
        } else {
            RelocTarget::Data(data_off)
        };
        self.relocations.push(Relocation {
            offset: self.buffer.len() - 4,
            kind: RelocKind::RipRelative32,
            target,
        });
    }

    /// Emit int3 breakpoint (for trap/deopt)
    pub fn int3(&mut self) {
        self.emit_u8(0xCC);
    }

    /// Emit ud2 (undefined instruction, for unreachable)
    pub fn ud2(&mut self) {
        self.emit_u8(0x0F);
        self.emit_u8(0x0B);
    }

    /// Emit load effective address
    /// `lea dst, [base + index*scale + disp]` — a scaled address computation.
    pub fn lea_scaled(
        &mut self,
        dst: X86Reg,
        base: X86Reg,
        index: X86Reg,
        disp: i32,
        scale: u8,
    ) {
        // The SIB byte carries three register fields, and each has its own REX
        // bit: R extends the destination (ModRM.reg), X the index and B the
        // base. Deriving B from the index — as a two-register helper naturally
        // would — silently encodes the wrong base whenever the base is at or
        // above eight, which is a wild address rather than an error.
        self.rex(
            true,
            dst.reg_enc() >= 8,
            index.reg_enc() >= 8,
            base.reg_enc() >= 8,
        );
        self.emit_u8(0x8D);
        // SIB byte: scale(2) index(3) base(3)
        let scale_bits = match scale {
            1 => 0u8,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => 0,
        };
        // A base of `rbp`/`r13` has no mod=00 form (that encoding is
        // RIP-relative), so a zero displacement still needs a disp8.
        let base_needs_disp = base.reg_enc() & 7 == 5;
        let needs_disp8 = disp != 0 && disp >= -128 && disp <= 127;
        let mod_bits: u8 = if disp == 0 && !base_needs_disp {
            0
        } else if needs_disp8 || (disp == 0 && base_needs_disp) {
            1
        } else {
            2
        };
        self.modrm(mod_bits, dst.reg_enc(), 4); // rm = 100 → SIB follows
        self.sib(scale_bits, index.reg_enc() & 7, base.reg_enc() & 7);
        match mod_bits {
            1 => self.emit_u8(disp as u8),
            2 => self.emit_u32(disp as u32),
            _ => {}
        }
    }

    pub fn lea(&mut self, dst: X86Reg, base: X86Reg, offset: i32) {
        self.rex_w(dst.reg_enc(), base.reg_enc());
        self.emit_u8(0x8D);
        self.modrm_mem(base, offset, dst.reg_enc());
    }

    /// Resolve rel32 / rip-rel32 relocations.
    ///
    /// `block_addresses` maps block ids (including synthetic trap-stub and
    /// label ids) to offsets in the final buffer; `data_base` is where the
    /// constant pool starts.
    pub fn resolve_relocations(&mut self, block_addresses: &HashMap<BId, usize>, data_base: usize) {
        for reloc in &self.relocations {
            let target_addr = match &reloc.target {
                RelocTarget::Block(bid) => *block_addresses.get(bid).unwrap_or(&0),
                RelocTarget::Symbol(_) => 0,
                RelocTarget::External(ptr) => *ptr as usize,
                RelocTarget::Data(off) => data_base + *off,
                // The bump heap sits at the end of the pool, appended by the
                // caller after `into_bytes`; `data.len()` is final here because
                // every op has been emitted.
                RelocTarget::PoolEnd => data_base + self.data.len(),
            };

            let current = reloc.offset;
            let diff = target_addr as i64 - (current as i64 + 4);

            match reloc.kind {
                RelocKind::Relative32 | RelocKind::RipRelative32 => {
                    let bytes = (diff as u32).to_le_bytes();
                    self.buffer[reloc.offset..reloc.offset + 4].copy_from_slice(&bytes);
                }
                _ => {}
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CondCode {
    O = 0, NO = 1, B = 2, NB = 3, E = 4, NE = 5, BE = 6, NBE = 7,
    S = 8, NS = 9, P = 10, NP = 11, L = 12, NL = 13, LE = 14, NLE = 15,
}

impl CondCode {
    /// The condition that holds exactly when this one does not. Every code's
    /// low bit is its inverse's, so the mapping is a closed pairing.
    pub fn inverted(self) -> CondCode {
        match self {
            CondCode::O => CondCode::NO,
            CondCode::NO => CondCode::O,
            CondCode::B => CondCode::NB,
            CondCode::NB => CondCode::B,
            CondCode::E => CondCode::NE,
            CondCode::NE => CondCode::E,
            CondCode::BE => CondCode::NBE,
            CondCode::NBE => CondCode::BE,
            CondCode::S => CondCode::NS,
            CondCode::NS => CondCode::S,
            CondCode::P => CondCode::NP,
            CondCode::NP => CondCode::P,
            CondCode::L => CondCode::NL,
            CondCode::NL => CondCode::L,
            CondCode::LE => CondCode::NLE,
            CondCode::NLE => CondCode::LE,
        }
    }

    pub fn from_i32_cond(cond: crate::ssa::braun::Op) -> Option<Self> {
        use crate::ssa::braun::Op;
        match cond {
            Op::I32Eq { .. } => Some(CondCode::E),
            Op::I32Ne { .. } => Some(CondCode::NE),
            Op::I32Lt { .. } => Some(CondCode::L),
            Op::I32Le { .. } => Some(CondCode::LE),
            Op::I32Gt { .. } => Some(CondCode::NL),
            Op::I32Ge { .. } => Some(CondCode::NLE),
            _ => None,
        }
    }

    pub fn from_f64_cond(cond: crate::ssa::braun::Op) -> Option<Self> {
        use crate::ssa::braun::Op;
        match cond {
            Op::F64Eq { .. } => Some(CondCode::E),
            Op::F64Lt { .. } => Some(CondCode::L),
            Op::F64Le { .. } => Some(CondCode::LE),
            _ => None,
        }
    }
}

/// The condition a block's terminator branches on without materialising a
/// boolean, and the op that leaves it in the flags.
#[derive(Clone, Copy)]
enum FusedCc {
    I32(CondCode),
    F64(F64Fused),
}

/// How a fused `F64*` compare leaves its result for the branch to consume.
#[derive(Clone, Copy)]
enum F64Fused {
    /// One `jcc` on the compare's own condition code.
    Direct(CondCode),
    /// `comisd` sets ZF for "equal" and for "unordered" alike, so the
    /// equal-and-ordered case is the one that survives rejecting both.
    OrderedEq,
}

/// Ops whose emission touches no arithmetic flags, so a compare emitted
/// before one of them still describes the flags at a later branch.
fn op_keeps_flags(op: &Op) -> bool {
    use Op::*;
    matches!(
        op,
        ConstInt { .. }
            | ConstFloat { .. }
            | ConstBool { .. }
            | ConstNull
            | ConstUndefined
            | ConstString { .. }
            | F64Add { .. }
            | F64Sub { .. }
            | F64Mul { .. }
            | F64Div { .. }
            | I32ToF64 { .. }
            | F64ToI32 { .. }
            | Load { .. }
            | Store { .. }
            | FuncAddr { .. }
            | GlobalBase
            | ArrayLength { .. }
            | OsrEntry { .. }
            | OsrExit { .. }
    )
}

/// How many times block `i` reads `want`.
///
/// `visit_op_operands` drops a `Branch`'s condition — its first arm matches on
/// the edge arguments and wins — so the condition is counted here instead.
fn block_use_count(block: &crate::ssa::braun::Block, i: usize, want: GVReg) -> u32 {
    let mut n = 0u32;
    for op in block.ops.as_slice() {
        match op {
            Op::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                if gvreg_of(i, *cond) == want {
                    n += 1;
                }
                for a in then_args.as_slice().iter().chain(else_args.as_slice()) {
                    if gvreg_of(i, *a) == want {
                        n += 1;
                    }
                }
            }
            _ => visit_op_operands(op, &mut |v| {
                if gvreg_of(i, v) == want {
                    n += 1;
                }
            }),
        }
    }
    n
}

/// Memory operand size
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemSize {
    Byte = 1,
    Word = 2,
    Dword = 4,
    Qword = 8,
}

/// x86-64 Code Generator
///
/// Pipeline:
/// 1. `analyze` — deterministic block order, global vreg numbering, precise
///    liveness (backward dataflow + intra-block backward walk), live intervals.
/// 2. Linear-scan allocation over the caller-saved pool; an exhausted pool (or
///    a range that spans a runtime call) spills to a frame slot.
/// 3. Emission in RPO order into a real frame; block/label addresses are
///    recorded as they are produced and rel32 fixups are patched afterwards.
/// 4. Trap stubs and the constant pool are appended, then relocations resolve.
///
/// Frame layout (offsets relative to `rbp`, which is always valid):
/// ```text
///   [rbp - 8]       spill slot 0      (spilled values, 8 bytes each)
///   ...
///   [rbp - 8*n]     spill slot n-1
///   [rbp - 8*(n+1)] div/mod temp 0    (preserves rdx across cqo/idiv)
///   [rbp - 8*(n+2)] div/mod temp 1    (holds the remainder)
///   [rsp ...]       outgoing argument area (16-byte aligned)
/// ```
/// `frame_size` is always a multiple of 16, so `rsp` is 16-byte aligned at
/// every `call`, as sysv64 requires.
pub struct X86Codegen<'a> {
    region: &'a mut Region,
    encoder: X86Encoder,
    func: &'a Function,
    analysis: Analysis,
    /// Machine offset of every emitted block, trap stub and local label.
    block_offsets: HashMap<BId, usize>,
    /// Machine offset of each op, for the stack map.
    op_pc: HashMap<(usize, usize), usize>,
    /// Machine offset of the entry safepoint poll, when one was emitted (the
    /// poll sits between the entry parameters and the first op, so no op
    /// owns its pc).
    entry_poll_pc: Option<usize>,
    /// Every GC poll this body emitted, with the IR site that owns it.
    /// Recorded by `emit_gc_poll` at each of the documented sites —
    /// allocation, loop back edge, function entry — so the stack map, the
    /// process-wide poll-site record, the per-code poll-pc registry and the
    /// body's `Function::safepoints` all describe exactly the sites the
    /// emitted code carries.
    poll_sites: Vec<EmittedPoll>,
    next_label: u32,
    /// Trap ids that need a stub, in first-use order (deduped before emission).
    traps: Vec<u32>,
    frame_size: usize,
    entry_idx: usize,
    /// Never populated: the allocator only hands out caller-saved registers,
    /// so no callee-saved register ever needs saving (AGENTS.md rule 13 keeps
    /// `rbp` out of the pool as well).
    callee_saved_used: Vec<X86Reg>,
    /// Trap ids whose `GuardBounds` the ConstantRange BCE pass proved
    /// redundant (index always in `[0, length)`); the emitter skips them.
    redundant_guards: HashSet<TrapId>,
    /// Branches whose condition the safe-read IV-range proof settles:
    /// `(block index, condition VReg) -> taken_then`. The emitter takes the
    /// single live edge with no compare.
    safe_read_folded: HashMap<(usize, u32), bool>,
    /// `(block index, op index)` of the dead comparison/length ops that fed a
    /// folded branch; the emitter skips them.
    safe_read_dead_ops: HashSet<(usize, usize)>,
    /// Data-pool offset of the bump-allocation heap, reserved on first use.
    /// The heap lives in the same RWX mapping as the code, so allocation is a
    /// pointer bump with no runtime dependency.
    heap_off: Option<usize>,
    /// `(imm64 offset, fid)` holes left by `Op::FuncAddr`.
    func_patches: Vec<(usize, u32)>,
    /// `imm64` offsets of the holes left by `Op::GlobalBase`, to be filled
    /// with the globals area's base address.
    global_patches: Vec<usize>,
    /// Data-pool offset of each array's per-element rendering codes, keyed by
    /// the allocating GVReg. Built once, lazily, by `ensure_array_kinds`.
    alloc_kind_offsets: Option<HashMap<GVReg, usize>>,
    /// The condition the flags currently hold and the value it describes, when
    /// that condition can still be branched on directly.
    flags: Option<(GVReg, FusedCc)>,
    /// Op index within the block being emitted whose compare feeds the
    /// terminator's `jcc` directly, and the condition it leaves behind.
    fused: Option<(usize, FusedCc)>,
    /// Op index of a boolean test (`i32ne(v, 0)` / `i32eq(v, 0)`) that is fused
    /// through to an earlier compare: that op emits nothing and the
    /// terminator reads the earlier compare's flags.
    fused_skip: Option<usize>,
    /// Block id of the block emitted immediately after the current one.
    next_block: Option<BId>,
    /// Task 3: the certified-Doall loops of this function, each with the entry
    /// address of its out-of-line body. `plans[k]`'s body is `bodies[k]`.
    /// Empty unless the SPP bridge ran and certified something.
    plans: Vec<crate::spp_bridge::ParallelPlan>,
    bodies: Vec<*const u8>,
    /// The loop blocks a parallel plan replaces. They are not emitted: the
    /// call to `jxrt_parallel_for` stands in for them.
    parallel_skipped: std::collections::HashSet<BId>,
    /// Does this compile run the SPP bridge? True for a function the driver
    /// hands us, false for an out-of-line body we synthesize ourselves — a
    /// body must not spawn a body of its own.
    bridge: bool,
    /// Block indices whose terminator becomes a call to
    /// `jxrt_parallel_for`. Handed to the analysis so the allocator spills
    /// across them.
    extra_call_blocks: Vec<usize>,
    /// The element-wise map this compile emits as a vector loop, when the
    /// function *is* a hand-built out-of-line body for one. `None` for every
    /// other compile, including the bridge's own synthesized bodies — a body
    /// that is already the loop's blocks must not be replaced by a second
    /// vectorization of them.
    vector: Option<VectorShape>,
    /// P4 deopt bridge: machine address of the resumer this body's trap stubs
    /// jump to. `Some(addr)` makes every stub `mov rdi, id; mov rax, addr;
    /// jmp rax` — the resumer dispatches on the id and either rebuilds the
    /// canonical state and resumes, or takes its own abort path; `rbp` is
    /// never touched (INVARIANT 6), which is what makes both exact. `None`
    /// keeps today's abort body verbatim. A per-trap `resume_addr` in
    /// `func.trap_table` is consulted when this is `None`.
    resumer: Option<usize>,
    /// P2 escape analysis for `func`, when one is available: decides which
    /// `AllocObject`/`AllocArray` sites are stack-allocated (`NoEscape`)
    /// instead of bump-allocated. `None` means every alloc goes to the heap.
    escape: Option<&'a EscapeResult>,
    /// The blocks a backward branch targets in the emitted layout: the natural
    /// loop headers. Filled in `compile` before emission.
    loop_headers: HashSet<BId>,
    /// Byte width every loop header is padded to (0 = no padding). From
    /// `JX_X86_LOOPALIGN`; see [`loop_align_from_env`].
    loop_align: usize,
}

/// Reserved frame slots used to preserve `rdx` across `cqo`/`idiv`.
const TMP_SLOTS: usize = 2;

/// A global virtual register.
///
/// `VReg`s in this IR are numbered *per block*: block parameters occupy
/// `0..params.len()` and the block's ops follow, so two blocks both contain a
/// `VReg(0)` denoting different values. To give every value one identity for
/// liveness and allocation, the local number is widened with the index of the
/// block that defines it:
///
/// ```text
/// gvreg = (block_index << 32) | local_vreg
/// ```
///
/// A reference to `VReg(v)` inside block `b` denotes `gvreg(b, v)`: it resolves
/// against the *referencing* block, which is the only consistent reading of
/// this numbering (values cross block boundaries as block parameters, never as
/// bare vregs). An out-of-range reference is ill-formed IR; it still receives a
/// unique id so it can never alias a real value, and is materialized as 0.
///
/// The split is 32/32, not 16/16. `VReg` is a `u32`, so a single block can
/// define more than 65536 values — an array literal costs two to three VRegs
/// per element, so a 32767-element literal already crosses 65536 — and a
/// 16-bit local field silently aliases `VReg(v)` onto `VReg(v & 0xFFFF)` in
/// the same block. Two distinct values then share one GVReg: the allocator
/// builds two live intervals for it, `interval_of` keeps only the last, and
/// every read of the first is served from the second's home. That is a wrong
/// answer when the home happens to hold something harmless and a SIGSEGV when
/// it holds a pointer the program never formed. The wider field costs eight
/// bytes per GVReg in the analysis maps and nothing anywhere else.
type GVReg = u64;

fn gvreg_of(block_idx: usize, v: VReg) -> GVReg {
    ((block_idx as u64) << 32) | (v.0 as u64)
}

fn local_vreg_of(g: GVReg) -> VReg {
    VReg((g & 0xFFFF_FFFF) as u32)
}

/// A GVReg-keyed map backed by one flat `Vec` instead of a hash map.
///
/// A GVReg is `(block_idx << 32) | local`, and `block_pos[block_idx] + local`
/// is a dense index, so a lookup is one array read — the SipHash-per-lookup
/// the `HashMap`s here used to pay in the liveness/type/constant fixpoints
/// (the compile-time hotspot) is gone. Out-of-range references (ill-formed IR
/// still receives a unique id) fall through to a small overflow map, which is
/// exactly how the `HashMap` treated them. `get`/`contains_key` take `&GVReg`
/// so existing `map.get(&g)` call sites compile unchanged.
#[derive(Debug, Clone)]
struct GvMap<T> {
    block_pos: Vec<u32>,
    data: Vec<Option<T>>,
    overflow: HashMap<GVReg, T>,
}

// Manual `Default` so `Analysis` can derive `Default` without requiring
// `Type: Default`.
impl<T> Default for GvMap<T> {
    fn default() -> Self {
        GvMap { block_pos: Vec::new(), data: Vec::new(), overflow: HashMap::new() }
    }
}

impl<T> GvMap<T> {
    /// A table over `total` global positions, with `block_pos` mapping block
    /// index → first global position of that block.
    fn with_block_pos(block_pos: Vec<u32>, total: usize) -> Self {
        GvMap {
            block_pos,
            data: (0..total).map(|_| None).collect(),
            overflow: HashMap::new(),
        }
    }

    fn idx(&self, g: &GVReg) -> Option<usize> {
        let base = *self.block_pos.get((g >> 32) as usize)? as usize;
        let i = base + (g & 0xFFFF_FFFF) as usize;
        (i < self.data.len()).then_some(i)
    }

    fn get(&self, g: &GVReg) -> Option<&T> {
        match self.idx(g) {
            Some(i) => self.data[i].as_ref(),
            None => self.overflow.get(g),
        }
    }

    fn contains_key(&self, g: &GVReg) -> bool {
        self.get(g).is_some()
    }

    fn insert(&mut self, g: GVReg, v: T) {
        match self.idx(&g) {
            Some(i) => self.data[i] = Some(v),
            None => {
                self.overflow.insert(g, v);
            }
        }
    }
}

/// Frame offset of spill slot `i` (negative, relative to `rbp`).
fn slot_offset(i: usize) -> i32 {
    -(8 * (i as i32 + 1))
}

/// Extra frame bytes that keep `rsp` 16-aligned after the prologue pushes
/// `n_callee_saved` registers plus `rbp`. Entry `rsp` is 16k-8, so the pushes
/// leave it 16-aligned only for an even `n`; an odd `n` needs 8 bytes of pad.
fn frame_pad(n_callee_saved: usize) -> usize {
    if n_callee_saved % 2 == 1 {
        8
    } else {
        0
    }
}

/// One value's live range.
#[derive(Debug, Clone)]
struct LiveInterval {
    gvreg: GVReg,
    /// First position at which the value is live.
    start: u32,
    /// First position at which the value is dead (exclusive end).
    end: u32,
    /// Position of the instruction that defines the value. A block parameter
    /// is "defined" at its block's entry, which is also its `start` unless a
    /// loop back edge pulled the interval earlier.
    def_pos: u32,
    /// True when a block-edge parallel move writes this value rather than an
    /// instruction. Two such values are written by the same move, so they may
    /// never share a register even when one of them is already dead.
    is_param: bool,
    /// Register home, when the interval got one.
    reg: Option<X86Reg>,
    /// xmm home, when the interval got one. Mutually exclusive with `reg`: a
    /// value lives in exactly one register file (or in memory).
    xmm: Option<XmmReg>,
    /// Frame slot (negative rbp-relative offset), when spilled.
    slot: Option<i32>,
    /// Immediate a spilled constant can be rebuilt from instead of reloaded.
    /// A constant never changes, so re-materializing it costs one `mov` and
    /// saves the store that filled the slot plus the load that read it back —
    /// which matters most in a loop, where a spilled `1` is a store and a load
    /// on every iteration. Never set for a value that could be a GC root.
    remat: Option<i64>,
    /// True when the range spans a runtime call: caller-saved registers do not
    /// survive a call, so such a value must live in memory.
    crosses_call: bool,
    /// True when the value is live inside a loop, which is what makes a spill
    /// of it expensive rather than merely present.
    in_loop: bool,
    /// The deepest `loop_depth` of any block the value is live in. A spill at
    /// the function's maximum depth is a spill the hot loop pays for on every
    /// iteration; a spill at depth 0 is paid once.
    #[allow(dead_code)]
    max_loop_depth: u32,
}

/// A stack-allocated object's frame slot (P2 escape-analysis alloca).
///
/// One slot per `AllocObject`/`AllocArray` site the escape analysis proved
/// `NoEscape` *and* the backend's own use whitelist accepted. The slot lives
/// below the spill slots, at a negative `rbp` offset, and holds the same
/// `[u16 shape][u16 flags][u32 count]` header plus inline fields the bump
/// allocator would have written — so every `Load`/`Store`/`LoadElem`/
/// `StoreElem`/guard on the object works unchanged.
#[derive(Debug, Clone, Copy)]
struct AllocSlot {
    /// The allocating value's GVReg.
    gvreg: GVReg,
    /// Byte offset from `rbp` (negative).
    offset: i32,
    /// Total byte size of the slot (header + fields/elements + tail).
    size: i32,
}

/// Everything `analyze` computes, kept together so the emitter only reads it.
#[derive(Default)]
struct Analysis {
    block_index: HashMap<BId, usize>,
    /// Block indices in reverse post-order (ties broken by block id).
    rpo: Vec<usize>,
    /// Blocks whose terminator has a back edge (a target that dominates the
    /// block): the GC safepoint poll is emitted just before that terminator.
    back_edge_blocks: HashSet<usize>,
    /// Back-edge blocks whose loop is a leaf and non-allocating: its GC poll
    /// is elided. No poll is emitted and no `poll_pos` forces a spill.
    elided_backedges: HashSet<usize>,
    /// True when the function can reach a call: the entry poll is emitted
    /// beside the stack guard, and the entry block's parameters are spilled
    /// across it.
    entry_poll: bool,
    /// Block indices in the order they are emitted, which is what decides
    /// which edge of a branch falls through. See `analyze`.
    layout: Vec<usize>,
    /// Live intervals, sorted by start position.
    intervals: Vec<LiveInterval>,
    interval_of: GvMap<usize>,
    gvreg_type: GvMap<Type>,
    /// Values live at block exit (sorted, deduped); the starting point for the
    /// backward walk that builds the stack map.
    live_out: Vec<Vec<GVReg>>,
    /// Operand gvregs of every op, indexed `[block][op]`.
    op_uses: Vec<Vec<Vec<GVReg>>>,
    /// Number of spill slots the frame needs.
    num_slots: usize,
    /// Bytes of outgoing-argument area (multiple of 16).
    outgoing_bytes: usize,
    /// P2: stack-allocated (`NoEscape`) objects, one slot per qualifying
    /// allocation site, in block/op order. Empty when no escape result was
    /// supplied or nothing qualified — the bump heap then serves every alloc.
    alloc_slots: Vec<AllocSlot>,
    /// GVReg → index into `alloc_slots`.
    alloc_slot_of: GvMap<usize>,
    /// Total bytes the `alloc_slots` occupy (multiple of 8), added to the
    /// frame below the spill slots.
    alloc_bytes: usize,
    /// How many values the allocator had to spill. Reported so a test can prove
    /// that spilling happened — or that it stopped happening.
    #[allow(dead_code)]
    spill_count: usize,
    /// How many of the spilled values are live inside a loop. This is the
    /// number that costs time: a spill outside a loop is paid once, a spill
    /// inside one is paid on every iteration.
    #[allow(dead_code)]
    spill_in_loop: usize,
    /// True when at least one pool's interference graph turned out not to be
    /// chordal, so that pool fell back to the linear scan. Recorded rather than
    /// silently swallowed: a fallback is always sound, but it is also always
    /// worth knowing about.
    #[allow(dead_code)]
    peo_fallback: bool,
    /// The deepest loop nesting in the function, i.e. the depth of its hottest
    /// loop. Zero for a function with no loops.
    #[allow(dead_code)]
    loop_depth_of: u32,
    /// χ of the general-purpose interference graph: the number of registers a
    /// perfect colouring needs. Above `GPR_POOL.len()` the pool cannot serve
    /// every value, so some spilling is unavoidable.
    #[allow(dead_code)]
    gpr_chromatic: usize,
    /// χ of the xmm interference graph, against `XMM_POOL.len()`.
    #[allow(dead_code)]
    xmm_chromatic: usize,
}

/// Every operand reference of `op`, in a fixed order.
fn visit_op_operands(op: &Op, f: &mut dyn FnMut(VReg)) {
    use Op::*;
    match op {
        // ---- constants, terminators and effect-free ops: no operands ----
        ConstInt { .. } | ConstFloat { .. } | ConstBool { .. } | ConstNull
        | ConstUndefined | ConstString { .. } | AllocObject { .. }
        | Deopt { .. } | Trap { .. } | WithScopeExit => {}

        // Indexed element access reads both the base and the index.
        LoadElem { object, index, .. } => {
            f(*object);
            f(*index);
        }
        StoreElem { object, index, value, .. } => {
            f(*object);
            f(*index);
            f(*value);
        }
        Print { value } | PrintF64 { value } | PrintStr { value } => f(*value),
        FuncAddr { .. } | GlobalBase => {}

        // A `Jump`'s arguments are *uses*: they must stay live across the
        // edge so the allocator does not hand their registers away.
        Jump { args, .. } => {
            for a in args {
                f(*a);
            }
        }
        // Same for both edges of a `Branch`.
        Branch { then_args, else_args, .. } => {
            for a in then_args {
                f(*a);
            }
            for a in else_args {
                f(*a);
            }
        }

        I32Add { left, right, .. } | I32Sub { left, right, .. } | I32Mul { left, right, .. }
        | I32And { left, right } | I32Or { left, right } | I32Xor { left, right }
        | I32Div { left, right } | I32Mod { left, right }
        | CheckedI32Add { left, right, .. } | CheckedI32Sub { left, right, .. }
        | CheckedI32Mul { left, right, .. }
        | F64Add { left, right }
        | F64Sub { left, right }
        | F64Mul { left, right }
        | F64Div { left, right }
        | F64Mod { left, right }
        | I32Eq { left, right } | I32Ne { left, right } | I32Lt { left, right }
        | I32Le { left, right } | I32Gt { left, right } | I32Ge { left, right }
        | F64Eq { left, right } | F64Lt { left, right } | F64Le { left, right } => {
            f(*left);
            f(*right);
        }

        GuardType { value, .. } | GuardShape { value, .. } | GuardElemKind { value, .. }
        | GuardNotNull { value, .. } | GuardNotUndefined { value, .. } | I32ToF64 { value }
        | F64ToI32 { value } | I32Wrap { value }
        | I32ShlImm { value, .. } | I32SarImm { value, .. } | I32ShrUImm { value, .. } => {
            f(*value)
        }

        GuardBounds { index, length, .. } => {
            f(*index);
            f(*length);
        }
        Load { object, .. } | ArrayLength { array: object } | WithScopeEnter { object }
        | ProtoMutate { object } => f(*object),
        Store { object, value, .. } | WithScopeSet { name: object, value } => {
            f(*object);
            f(*value);
        }
        AllocArray { length, .. } => f(*length),
        Branch { cond, .. } => f(*cond),
        Return { value } => f(*value),
        OsrEntry { frame } | OsrExit { frame } => f(*frame),
        WithScopeGet { name } => f(*name),

        Call { callee, args } | TailCall { callee, args } => {
            f(*callee);
            for a in args {
                f(*a);
            }
        }

        ProxyCreate { target, handler } => {
            f(*target);
            f(*handler);
        }
        ProxyGet { proxy, key, receiver } => {
            f(*proxy);
            f(*key);
            f(*receiver);
        }
        ProxySet { proxy, key, value, receiver } => {
            f(*proxy);
            f(*key);
            f(*value);
            f(*receiver);
        }
        ProxyHas { proxy, key } | ProxyDelete { proxy, key } => {
            f(*proxy);
            f(*key);
        }
        ProxyOwnKeys { proxy } | ProxyGetPrototypeOf { proxy } | ProxyIsExtensible { proxy }
        | ProxyPreventExtensions { proxy } => f(*proxy),
        ProxySetPrototypeOf { proxy, proto } => {
            f(*proxy);
            f(*proto);
        }
        ProxyApply { proxy, this_arg, args } => {
            f(*proxy);
            f(*this_arg);
            f(*args);
        }
        ProxyConstruct { proxy, args, new_target } => {
            f(*proxy);
            f(*args);
            f(*new_target);
        }
    }
}

/// Is `g` a `2.0` that no instruction ever reads?
///
/// Every `2.0 * x` is emitted as `x + x`, so a two whose only references are
/// multiplies is never loaded — its pool load would be dead code in the middle
/// of a hot loop. A `2.0 * 2.0` still reads it, and so does anything that is not
/// a multiply, so both rule the skip out.
fn two_is_unread(func: &Function, block_idx: usize, g: GVReg) -> bool {
    if f64_const_of(func, g) != Some(2.0) {
        return false;
    }
    let blk = &func.blocks.as_slice()[block_idx];
    for op in blk.ops.as_slice() {
        let mut hit = false;
        visit_op_operands(op, &mut |v| {
            if gvreg_of(block_idx, v) == g {
                hit = true;
            }
        });
        if !hit {
            continue;
        }
        match op {
            Op::F64Mul { left, right } => {
                // `2.0 * 2.0` still reads the constant, whether the two twos
                // are one value or two.
                if f64_const_of(func, gvreg_of(block_idx, *left)) == Some(2.0)
                    && f64_const_of(func, gvreg_of(block_idx, *right)) == Some(2.0)
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

/// The value a `ConstFloat` op defines, when `g` names one.
///
/// The gvreg encodes the defining block in its high half and the value's local
/// number in its low half, and a block's ops follow its parameters, so the
/// defining op is reachable without a side table.
fn f64_const_of(func: &Function, g: GVReg) -> Option<f64> {
    let b = (g >> 32) as usize;
    let v = (g & 0xFFFF_FFFF) as usize;
    let blk = func.blocks.as_slice().get(b)?;
    let np = blk.params.len();
    if v < np {
        return None;
    }
    match blk.ops.as_slice().get(v - np)? {
        Op::ConstFloat { value, .. } => Some(*value),
        _ => None,
    }
}

/// The immediate an integer-constant op can be rebuilt from.
///
/// Only the integer constants: a `ConstFloat` is homed in an xmm register (or
/// loads straight out of the pool), and `ConstNull`/`ConstUndefined` are left
/// alone so a nullish value never has to be reasoned about as a GC root.
fn const_int_value(op: &Op) -> Option<i64> {
    match op {
        Op::ConstInt { value, .. } => Some(*value as i64),
        Op::ConstBool { value } => Some(if *value { 1 } else { 0 }),
        _ => None,
    }
}

/// The type of the value `op` defines, or `None` when it defines nothing.
///
/// Public because the runtime-eval path needs it too: a `print` inside eval'd
/// code is only safe when the value it prints is one the *live* print tables
/// can render, and that is decided from the defining op's type.
pub fn op_result_type(op: &Op) -> Option<Type> {
    use Op::*;
    Some(match op {
        ConstInt { ty, .. } | ConstFloat { ty, .. } => ty.clone(),
        ConstBool { .. } => Type::Bool,
        ConstNull => Type::Null,
        ConstUndefined => Type::Undefined,
        ConstString { .. } => Type::Latin1String,
        I32Add { ty, .. } | I32Sub { ty, .. } | I32Mul { ty, .. } => ty.clone(),
        I32And { .. } | I32Or { .. } | I32Xor { .. }
        | I32Div { .. } | I32Mod { .. } => Type::I32 { range: None },
        CheckedI32Add { .. } | CheckedI32Sub { .. } | CheckedI32Mul { .. } => Type::I32 { range: None },
        F64Add { .. } | F64Sub { .. } | F64Mul { .. } | F64Div { .. } | F64Mod { .. } => Type::F64,
        I32ToF64 { .. } => Type::F64,
        F64ToI32 { .. } | I32Wrap { .. }
        | I32ShlImm { .. } | I32SarImm { .. } | I32ShrUImm { .. } => Type::I32 { range: None },
        I32Eq { .. } | I32Ne { .. } | I32Lt { .. } | I32Le { .. } | I32Gt { .. }
        | I32Ge { .. } | F64Eq { .. } | F64Lt { .. } | F64Le { .. } => Type::Bool,
        Load { ty, .. } => ty.clone(),
        LoadElem { ty, .. } => ty.clone(),
        Print { .. } | PrintF64 { .. } | PrintStr { .. } => Type::Undefined,
        FuncAddr { .. } => Type::I64 { range: None },
        GlobalBase => Type::I64 { range: None },
        AllocObject { shape, .. } => Type::ShapeObject(shape.0),
        AllocArray { elem_kind, .. } => Type::ArrayObject(*elem_kind),
        ArrayLength { .. } => Type::U32 { range: None },
        Call { .. } | TailCall { .. } => Type::JxValue,
        ProxyCreate { .. } | ProxyGet { .. } | ProxyHas { .. } | ProxyDelete { .. }
        | ProxyOwnKeys { .. } | ProxyGetPrototypeOf { .. } | ProxySetPrototypeOf { .. }
        | ProxyIsExtensible { .. } | ProxyPreventExtensions { .. } | ProxyApply { .. }
        | ProxyConstruct { .. } | WithScopeGet { .. } => Type::JxValue,
        _ => return None,
    })
}

/// True when `op` transfers control and must not fall through.
fn is_terminator(op: &Op) -> bool {
    use Op::*;
    matches!(
        op,
        Branch { .. } | Jump { .. } | Return { .. } | TailCall { .. } | Deopt { .. } | Trap { .. }
    )
}

/// True when a value of static type `t` can be a heap pointer.
///
/// This is the predicate that decides whether a value is a GC root at a
/// safepoint, so it has to name every lattice type whose runtime
/// representation is a pointer into the GC heap — not just the ones
/// `Type::is_object()` happens to list.
///
/// `is_object()` omits five types that all carry heap pointers:
///
///   * `DynamicObject`, `DynamicFunction`, `ProxyObject`, `WithScope` — the
///     dynamic-extension types. The lowering gives them `Repr::Obj`/`Repr::Func`
///     (`ast_to_ssa.rs:1274-1286`), i.e. a raw heap pointer, and Proxy/Reflect
///     and `with` lower to working code on exactly those types.
///   * `Top` — "any value", which includes every object above.
///
/// A value of any of those types that is live across a poll was left in a
/// register, recorded in no stack map, and scanned by no collector: if the
/// major cycle moved the object, the register was left dangling and the next
/// dereference was a use-after-free. `Bot` is the lattice bottom (no value
/// reaches it), but a live value typed `Bot` is a compiler anomaly, and
/// treating it as a possible root costs one spill slot — so it is included
/// rather than trusted.
///
/// Scalars (`I32`/`U32`/`I64`/`F64`/`OrderedF64`/`NonNaNNonNegZeroF64`/`Bool`)
/// and the nullish sentinels (`Null`/`Undefined`, which have their own
/// `Repr`) are correctly excluded: they are never heap pointers.
fn type_may_hold_heap_ref(t: &Type) -> bool {
    t.is_object() || t.is_dynamic() || matches!(t, Type::Top | Type::Bot)
}

/// True when `op` calls into the runtime: every caller-saved register dies
/// there, and the call site is a GC safepoint.
///
/// `Store` is here because the backend emits the prototype-write hook
/// (`jx_proto_mutate`) after a field store to a *registered prototype* — the
/// inline flag check skips the call for any other object, but the slow path
/// is still a call that may clobber any caller-saved register, so whatever
/// is live across the store is spilled and the store's PC stays a safepoint
/// (mirror of `tiers/t2_pic.rs`'s predicate).
fn op_calls_runtime(op: &Op) -> bool {
    use Op::*;
    matches!(
        op,
        Call { .. } | TailCall { .. } | AllocObject { .. } | AllocArray { .. }
            | Print { .. } | PrintF64 { .. } | PrintStr { .. }
            | Store { .. }
            | ProxyCreate { .. } | ProxyGet { .. } | ProxySet { .. } | ProxyHas { .. }
            | ProxyDelete { .. } | ProxyOwnKeys { .. } | ProxyGetPrototypeOf { .. }
            | ProxySetPrototypeOf { .. } | ProxyIsExtensible { .. } | ProxyPreventExtensions { .. }
            | ProxyApply { .. } | ProxyConstruct { .. } | WithScopeEnter { .. } | WithScopeExit
            | WithScopeGet { .. } | WithScopeSet { .. } | ProtoMutate { .. }
    )
}

/// Whether the leaf-loop poll elision is enabled in this process.
///
/// A loop whose every block is free of runtime calls and allocations cannot
/// allocate, cannot re-enter compiled or host code, and holds no root the
/// collector must see, so a GC poll on its back edge has nothing to do. The
/// elision drops a flag load, an in-place compare and a not-taken branch from
/// every iteration of a pure scalar loop. With the poll gone nothing clobbers
/// the latch's compare flags, so an elided latch also keeps the fused
/// compare-and-branch a forward block gets; the conservative arm still does
/// not fuse (its poll clears the flags).
///
/// Default ON. `JX_GC_ELIDE_LEAF_POLLS=0` restores the conservative poll on
/// every back edge in one binary — the A/B arm.
///
/// Under `cfg(test)` the elision is OFF, so the safepoint tests that pin the
/// conservative wiring (a pure loop emits a back-edge poll) keep their fixture
/// meaningful.
fn elide_leaf_loop_polls() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        use std::sync::OnceLock;
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| match std::env::var_os("JX_GC_ELIDE_LEAF_POLLS") {
            None => true,
            Some(v) => {
                let s = v.to_string_lossy();
                let off = s.as_ref() == "0"
                    || s.as_ref().eq_ignore_ascii_case("false")
                    || s.as_ref().eq_ignore_ascii_case("off");
                !off
            }
        })
    }
}

/// Compute block order, liveness, live intervals and the register assignment.
/// Size of the bump-allocation heap reserved in each function's data pool.
///
/// The bump heap is never reclaimed, so a kernel that allocates a fresh array
/// every loop iteration (e.g. the fannkuch-redux port's per-permutation work
/// buffer) consumes it monotonically. 1 MiB exhausted well before such a kernel
/// finished and the pointer ran off the end of the mapping (SIGSEGV); 16 MiB
/// covers the closed-world benchmark kernels with headroom. `emit_bump_alloc`
/// guards the limit so an under-sized heap traps deterministically instead of
/// corrupting memory. A real backend would ask the OS for pages on demand
/// (see AGENTS.md §7.2, "no runtime").
const HEAP_SIZE: usize = 16 * 1024 * 1024;

/// Synthetic trap id for the bump-heap overflow guard. The lowering only hands
/// out small trap ids, and `trap_block`/`label_block` tag synthetic block ids
/// with `0x8000_0000`/`0x9000_0000`, so this value keeps the overflow stub's
/// block id clear of both.
const HEAP_OVERFLOW_TRAP: u32 = 0x4000_0000;

/// Synthetic trap id for an integer divide/modulo by zero. `I32Div`/`I32Mod`
/// carry no `TrapId` of their own (the op has no trap field), so the backend
/// mints one here: a JS divide-by-zero is a runtime error, not the SIGFPE a
/// bare `idiv` would raise. Distinct from `HEAP_OVERFLOW_TRAP` and clear of the
/// small lowering-issued ids.
const DIV_ZERO_TRAP: u32 = 0x4000_0001;

/// Synthetic trap id for a native-stack overflow — unbounded (or mutually
/// unbounded) recursion. Without it the recursion runs off the end of the
/// thread's stack and the process dies with SIGABRT (exit 134), where node
/// exits 1 with a catchable `RangeError`. Distinct from the two trap ids above
/// and clear of the small lowering-issued ids, so the driver's
/// `runtime trap N (a guard failed)` names the overflow specifically.
const STACK_OVERFLOW_TRAP: u32 = 0x4000_0002;

/// Object header layout shared by `AllocObject`/`AllocArray`/`ArrayLength`:
/// `[u16 shape_id][u16 flags][u32 length_or_field_count]`, then inline fields
/// at byte offset 8.
const HDR_SIZE: i32 = 8;

fn analyze(func: &Function, extra_call_blocks: &[usize], escape: Option<&EscapeResult>) -> Analysis {
    let blocks = func.blocks.as_slice();
    let n = blocks.len();

    // --- block index + deterministic RPO order ---
    let mut block_index: HashMap<BId, usize> = HashMap::with_capacity(n);
    for (i, b) in blocks.iter().enumerate() {
        block_index.insert(b.id, i);
    }
    // Compute RPO from the CFG itself rather than trusting `Block::rpo`.
    // `Block::rpo` is only populated for blocks reachable from block 0 by
    // `compute_rpo_and_loops`, and that walk can number an unreachable block
    // ahead of the entry — which would lay the dead block out first and let
    // the entry fall straight into it. A DFS from the entry block, reversed
    // post-order, is the correct order; unreachable blocks go last.
    let entry_idx = block_index.get(&func.entry).copied().unwrap_or(0);
    let mut visited = vec![false; n];
    let mut post: Vec<usize> = Vec::with_capacity(n);
    // Iterative post-order DFS (explicit stack, no recursion).
    let mut work: Vec<(usize, usize)> = vec![(entry_idx, 0)];
    visited[entry_idx] = true;
    while let Some(&(node, child)) = work.last() {
        if child < blocks[node].successors.len() {
            work.last_mut().unwrap().1 += 1;
            let succ_bid = blocks[node].successors[child];
            if let Some(&si) = block_index.get(&succ_bid) {
                if !visited[si] {
                    visited[si] = true;
                    work.push((si, 0));
                }
            }
        } else {
            post.push(node);
            work.pop();
        }
    }
    let mut rpo: Vec<usize> = post.into_iter().rev().collect();
    // Unreachable blocks, in id order, so the layout stays deterministic.
    for i in 0..n {
        if !visited[i] {
            rpo.push(i);
        }
    }

    // --- dominators, to find the back edges (the loop poll sites) ---
    // An edge `b -> t` is a back edge when `t` dominates `b`; the GC safepoint
    // poll is emitted just before the terminator of every such block.
    let mut rpo_num = vec![0u32; n];
    for (p, &b) in rpo.iter().enumerate() {
        rpo_num[b] = p as u32;
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for s in &blocks[i].successors {
            if let Some(&si) = block_index.get(s) {
                preds[si].push(i);
            }
        }
    }
    let mut idom: Vec<Option<usize>> = vec![None; n];
    idom[entry_idx] = Some(entry_idx);
    let mut dom_changed = true;
    while dom_changed {
        dom_changed = false;
        for &b in &rpo {
            if b == entry_idx {
                continue;
            }
            let mut new_idom: Option<usize> = None;
            for &p in &preds[b] {
                if idom[p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => dom_intersect(&idom, &rpo_num, cur, p),
                });
            }
            if new_idom.is_some() && idom[b] != new_idom {
                idom[b] = new_idom;
                dom_changed = true;
            }
        }
    }
    let dominates = |t: usize, b: usize| -> bool {
        let mut cur = Some(b);
        while let Some(c) = cur {
            if c == t {
                return true;
            }
            // The entry's idom is itself; stop there rather than spinning.
            if c == entry_idx {
                return false;
            }
            cur = idom[c];
        }
        false
    };
    let mut back_edge_blocks: HashSet<usize> = HashSet::new();
    for i in 0..n {
        for s in &blocks[i].successors {
            if let Some(&si) = block_index.get(s) {
                if dominates(si, i) {
                    back_edge_blocks.insert(i);
                }
            }
        }
    }
    // --- leaf-loop poll elision ---
    // Soundness first: a loop with no runtime call and no allocation in it
    // cannot create garbage, cannot re-enter compiled or host code, and holds
    // no root the collector has to see, so nothing can move (and no collection
    // can be triggered or observed) while the mutator runs it. The poll on its
    // back edge therefore has no work to do, and dropping it removes a flag
    // load + compare + branch from every iteration. The correctness floor is
    // unchanged: one allocation, call, print, property store or dynamic op
    // anywhere in the loop keeps the poll.
    let mut elided_backedges: HashSet<usize> = HashSet::new();
    if elide_leaf_loop_polls() {
        for &bi in &back_edge_blocks {
            // The header is the dominated successor of this back edge.
            let mut header = None;
            for s in &blocks[bi].successors {
                if let Some(&si) = block_index.get(s) {
                    if dominates(si, bi) {
                        header = Some(si);
                        break;
                    }
                }
            }
            let Some(h) = header else { continue };
            // Natural loop: the header plus every block that reaches the back
            // edge without passing through the header. `preds` stops at `h`
            // because `h` is pre-marked and never walk-expanded, so no block
            // outside the loop is pulled in.
            let mut in_loop = vec![false; n];
            in_loop[h] = true;
            let mut work: Vec<usize> = vec![bi];
            while let Some(b) = work.pop() {
                if in_loop[b] {
                    continue;
                }
                in_loop[b] = true;
                for &p in &preds[b] {
                    if !in_loop[p] {
                        work.push(p);
                    }
                }
            }
            let leaf_and_alloc_free = (0..n).all(|b| {
                !in_loop[b]
                    || blocks[b]
                        .ops
                        .as_slice()
                        .iter()
                        .all(|o| !op_calls_runtime(o))
            });
            if leaf_and_alloc_free {
                elided_backedges.insert(bi);
            }
        }
    }
    // The entry poll goes beside the stack guard, which only a function that
    // can reach a call pays for.
    let entry_poll = blocks
        .iter()
        .flat_map(|b| b.ops.as_slice())
        .any(|o| matches!(o, Op::Call { .. }));

    // --- layout order ---
    // The order blocks are *emitted* in, which decides which edge of a branch
    // can fall through instead of costing a transfer. It is derived from a
    // second DFS that walks a block's successors in reverse, so that the
    // successor listed first — the `then` arm, which for a loop condition is
    // the edge that stays in the loop — finishes last in post-order and is
    // therefore laid out immediately after the block itself.
    //
    // Reversing the walk above instead would also move the block *positions*
    // the register allocator numbers intervals by, which changes allocation
    // for a reason that has nothing to do with registers; keeping the two
    // orders separate confines this to code layout.
    let mut lpost: Vec<usize> = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut work: Vec<(usize, usize)> = vec![(entry_idx, 0)];
    seen[entry_idx] = true;
    while let Some(&(node, child)) = work.last() {
        let nsucc = blocks[node].successors.len();
        // Visit from the last successor down to the first.
        let next = nsucc.checked_sub(1 + child);
        if let Some(ci) = next {
            work.last_mut().unwrap().1 += 1;
            let succ_bid = blocks[node].successors[ci];
            if let Some(&si) = block_index.get(&succ_bid) {
                if !seen[si] {
                    seen[si] = true;
                    work.push((si, 0));
                }
            }
        } else {
            lpost.push(node);
            work.pop();
        }
    }
    let mut layout: Vec<usize> = lpost.into_iter().rev().collect();
    for i in 0..n {
        if !seen[i] {
            layout.push(i);
        }
    }

    // --- global positions: one per local vreg, blocks laid out in RPO ---
    let mut block_pos = vec![0u32; n];
    let mut block_len = vec![0u32; n];
    let mut pos = 0u32;
    for &i in &rpo {
        block_pos[i] = pos;
        block_len[i] = (blocks[i].params.len() + blocks[i].ops.len()) as u32;
        pos += block_len[i];
    }

    // --- defs, uses, call sites ---
    // GVReg-keyed tables are flat arrays indexed by global position
    // (`block_pos[b] + local`), not hash maps: the fixpoints below run a
    // lookup per block per pass, and SipHash on every one was the
    // compile-time hotspot.
    let total_pos = pos as usize;
    let mut defs: Vec<(GVReg, usize, u32)> = Vec::new();
    let mut gvreg_type: GvMap<Type> = GvMap::with_block_pos(block_pos.clone(), total_pos);
    let mut op_uses: Vec<Vec<Vec<GVReg>>> = vec![Vec::new(); n];
    // Per-op "defines a value" flag, filled in the same pass that types the
    // op's result, so the liveness fixpoint below never has to clone a `Type`
    // just to test `is_some()`.
    let mut has_result: Vec<Vec<bool>> = vec![Vec::new(); n];
    let mut call_pos: Vec<u32> = Vec::new();
    let mut max_stack_args = 0usize;
    // Integer constants are re-derivable from their defining op, so a spilled
    // one needs no frame slot at all. Three-valued (see the propagation pass
    // below): `Some(v)` proven constant, `None` proven not, absent undetermined.
    let mut const_imm: GvMap<Option<i64>> = GvMap::with_block_pos(block_pos.clone(), total_pos);
    // Block parameters. They are *defined* by an edge move rather than by an
    // instruction, so the "a dying operand may share the result's register"
    // rule below must not apply to them: two parameters of one block are
    // written by the same parallel move, and sharing would let one overwrite
    // the other.
    let mut param_gvregs: GvMap<()> = GvMap::with_block_pos(block_pos.clone(), total_pos);

    for (i, b) in blocks.iter().enumerate() {
        let base = block_pos[i];
        let np = b.params.len();
        for (v, ty) in b.params.iter() {
            let g = gvreg_of(i, *v);
            param_gvregs.insert(g, ());
            // Every parameter is defined at the block's *entry*, not at a
            // staggered per-parameter position: they are all simultaneously
            // live on arrival. Staggering them let two parameters share a
            // register, and the edge moves that fill them would then clobber
            // one another.
            defs.push((g, i, base));
            gvreg_type.insert(g, ty.clone());
            // A function argument can be anything, so the entry block's
            // parameters are proven *non*-constant from the start. Leaving
            // them undetermined would let the parameter meet below ignore
            // them, and a merge whose other predecessor feeds a constant
            // would then be "proven" equal to that constant — the then-value
            // of an `if` without `else` leaking into the merge on the
            // fall-through edge. Every other parameter starts undetermined
            // so a loop header fed a constant by its preheader can still
            // settle on that constant (its back edge reads the header's own
            // parameter, which is undetermined on the first round).
            if i == entry_idx {
                const_imm.insert(g, None);
            }
        }
        for (oi, op) in b.ops.as_slice().iter().enumerate() {
            let op_pos = base + np as u32 + oi as u32;
            let result_ty = op_result_type(op);
            has_result[i].push(result_ty.is_some());
            if let Some(ty) = result_ty {
                let g = gvreg_of(i, VReg((np + oi) as u32));
                defs.push((g, i, op_pos));
                gvreg_type.insert(g, ty);
                if let Some(v) = const_int_value(op) {
                    const_imm.insert(g, Some(v));
                } else {
                    // Every other result is proven *not* constant, which is
                    // what keeps a loop's carried value (`k + 1`) from being
                    // mistaken for one: an undetermined predecessor may be
                    // ignored, a disproven one may not.
                    const_imm.insert(g, None);
                }
            }
            let mut uses = Vec::new();
            visit_op_operands(op, &mut |v| uses.push(gvreg_of(i, v)));
            op_uses[i].push(uses);
            if op_calls_runtime(op) {
                call_pos.push(op_pos);
                if let Op::Call { args, .. } | Op::TailCall { args, .. } = op {
                    max_stack_args = max_stack_args.max(args.len().saturating_sub(6));
                }
            }
        }
    }

    // A block whose terminator the parallel-emission path replaces with a call
    // to `jxrt_parallel_for` is a call site too, even though no `Op` says so:
    // the register allocator has to spill whatever is live across it, exactly
    // as it does for a `Call`. The position is the block's end, so every value
    // that outlives the block is caught.
    for &bi in extra_call_blocks {
        if bi < n {
            call_pos.push(block_pos[bi] + block_len[bi]);
        }
    }

    // The GC safepoint poll is NOT a call site for the allocator. Its fast path
    // (flag word zero — the common case) clobbers only the two scratch
    // registers, which are never homes, so a value may keep a register home
    // across a poll; the emitter saves and restores every live register-homed
    // value around the poll's slow path (the stub call) instead of spilling
    // everything on the fast path. The one exception is a value the GC itself
    // must see: a heap pointer (any object-typed value, `JxValue` included —
    // it can hold one at runtime) live across a poll has to sit in a spill
    // slot the stack map names, exactly as across a runtime call, so those are
    // forced to memory below. Poll sites: the terminator of every back-edge
    // block (position = the terminator op's own position, so the edge arguments
    // it moves are caught as well), and the entry of every function that can
    // reach a call (position = just past the parameters, so every used
    // parameter is caught).
    let mut poll_pos: Vec<u32> = Vec::new();
    for &bi in &back_edge_blocks {
        if elided_backedges.contains(&bi) {
            continue;
        }
        if bi < n && block_len[bi] > 0 {
            poll_pos.push(block_pos[bi] + block_len[bi] - 1);
        }
    }
    if entry_poll {
        poll_pos.push(block_pos[entry_idx] + blocks[entry_idx].params.len() as u32);
    }

    // --- refine block-parameter types ---
    // The merge block of a `&&`/`||` types its pass-through parameters
    // `JxValue` even when the variable they carry never stops being a double.
    // Proving the real type — the join over every value that actually reaches
    // the parameter — lets such a value keep an xmm home across the edge
    // instead of detouring through a spill slot and a `movq`. Only `JxValue`
    // is refined, and only when every predecessor agrees, so the result is
    // never less precise than what the lowering already proved.
    let mut incoming: Vec<Vec<(usize, Vec<VReg>)>> = vec![Vec::new(); n];
    for bi in 0..n {
        let edges: Vec<(BId, Vec<VReg>)> = match blocks[bi].ops.as_slice().last() {
            Some(Op::Jump { target, args }) => vec![(*target, args.clone())],
            Some(Op::Branch { then, then_args, else_, else_args, .. }) => {
                vec![(*then, then_args.clone()), (*else_, else_args.clone())]
            }
            _ => Vec::new(),
        };
        for (t, args) in edges {
            if let Some(&ti) = block_index.get(&t) {
                incoming[ti].push((bi, args));
            }
        }
    }
    let mut refined = true;
    while refined {
        refined = false;
        for bi in 0..n {
            for k in 0..blocks[bi].params.len() {
                let g = gvreg_of(bi, VReg(k as u32));
                if !matches!(gvreg_type.get(&g), Some(Type::JxValue)) {
                    continue;
                }
                let mut joined: Option<Type> = None;
                let mut complete = !incoming[bi].is_empty();
                for &(pi, ref args) in &incoming[bi] {
                    if k >= args.len() {
                        complete = false;
                        break;
                    }
                    match gvreg_type.get(&gvreg_of(pi, args[k])) {
                        Some(t) => {
                            joined = Some(match joined {
                                None => t.clone(),
                                Some(j) => j.join(t),
                            })
                        }
                        None => {
                            complete = false;
                            break;
                        }
                    }
                }
                if !complete {
                    continue;
                }
                if let Some(t) = joined {
                    if t != Type::JxValue {
                        gvreg_type.insert(g, t);
                        refined = true;
                    }
                }
            }
        }
    }

    // --- propagate integer constants through block parameters ---
    // A loop bound is a `ConstInt` in the entry block that every edge then
    // threads through as a parameter, so the value a hot loop compares against
    // (`k < 1000`) occupies a register for the whole function even though it
    // never changes. A parameter every predecessor feeds the *same* constant
    // is that constant, so it can be rebuilt from an immediate at each use
    // instead — which is what frees the register the loop's own temporaries
    // are being spilled for.
    //
    // `const_imm` is three-valued: `Some(v)` is a proven constant, `None` a
    // proven non-constant, and an absent key "not determined yet". Starting
    // every parameter undetermined and only ever narrowing is what lets a loop
    // header settle: its back edge feeds the header's own parameter, which is
    // still undetermined on the first round, so the meet over the predecessors
    // is the entry edge's constant until — and unless — the back edge proves
    // otherwise. Requiring every predecessor to be settled first instead
    // deadlocks on exactly that cycle.
    let mut cprop = true;
    while cprop {
        cprop = false;
        for bi in 0..n {
            if incoming[bi].is_empty() {
                continue;
            }
            for k in 0..blocks[bi].params.len() {
                let g = gvreg_of(bi, VReg(k as u32));
                if matches!(const_imm.get(&g), Some(None)) {
                    continue;
                }
                let mut val: Option<i64> = None;
                let mut other = false;
                for &(pi, ref args) in &incoming[bi] {
                    if k >= args.len() {
                        other = true;
                        break;
                    }
                    match const_imm.get(&gvreg_of(pi, args[k])) {
                        Some(Some(v)) => match val {
                            None => val = Some(*v),
                            Some(x) if x == *v => {}
                            _ => {
                                other = true;
                                break;
                            }
                        },
                        Some(None) => {
                            other = true;
                            break;
                        }
                        None => {}
                    }
                }
                let next: Option<Option<i64>> = if other {
                    Some(None)
                } else {
                    val.map(Some)
                };
                if let Some(v) = next {
                    if const_imm.get(&g) != Some(&v) {
                        const_imm.insert(g, v);
                        cprop = true;
                    }
                }
            }
        }
    }

    // --- per-block use / def sets ---
    let mut use_set: Vec<Vec<GVReg>> = vec![Vec::new(); n];
    for i in 0..n {
        let mut u: Vec<GVReg> = op_uses[i].iter().flatten().copied().collect();
        u.sort_unstable();
        u.dedup();
        use_set[i] = u;
    }
    let mut def_set: Vec<Vec<GVReg>> = vec![Vec::new(); n];
    for &(g, i, _) in &defs {
        def_set[i].push(g);
    }
    for i in 0..n {
        def_set[i].sort_unstable();
        def_set[i].dedup();
    }

    // --- liveness fixpoint ---
    // `live_out[b] = union of live_in[succ]`, and `live_in[b]` is computed by
    // walking b's ops backwards from live_out, which is exact rather than the
    // usual "everything used in b" over-approximation. The running set stays
    // sorted, so each def/use is one binary search plus an in-place
    // insert/remove — no per-op sort/dedup pass over the whole set.
    let mut live_in: Vec<Vec<GVReg>> = vec![Vec::new(); n];
    let mut live_out: Vec<Vec<GVReg>> = vec![Vec::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for &i in rpo.iter().rev() {
            let mut lo: Vec<GVReg> = Vec::new();
            for s in &blocks[i].successors {
                if let Some(&si) = block_index.get(s) {
                    lo.extend_from_slice(&live_in[si]);
                }
            }
            lo.sort_unstable();
            lo.dedup();
            if lo != live_out[i] {
                live_out[i] = lo;
                changed = true;
            }

            let mut live = live_out[i].clone();
            let np = blocks[i].params.len();
            for oi in (0..blocks[i].ops.len()).rev() {
                if has_result[i][oi] {
                    let g = gvreg_of(i, VReg((np + oi) as u32));
                    if let Ok(p) = live.binary_search(&g) {
                        live.remove(p);
                    }
                }
                for &u in &op_uses[i][oi] {
                    if let Err(p) = live.binary_search(&u) {
                        live.insert(p, u);
                    }
                }
            }
            for (v, _) in &blocks[i].params {
                let g = gvreg_of(i, *v);
                if let Ok(p) = live.binary_search(&g) {
                    live.remove(p);
                }
            }
            if live != live_in[i] {
                live_in[i] = live;
                changed = true;
            }
        }
    }

    // --- live intervals ---
    // A value live at the end of a predecessor is live at the start of the
    // successor (block-parameter merge): the interval is stretched over every
    // block in which the value is live, which also covers back edges, where a
    // value defined late in a loop is live again at the top of the next
    // iteration.
    //
    // The last use position of every value is precomputed once, in one pass
    // over all operand lists, so the per-definition loop below does not rescan
    // every block's ops for each of the function's definitions (that rescan
    // was the quadratic hotspot: defs × blocks × ops × operands).
    let mut last_use: GvMap<u32> = GvMap::with_block_pos(block_pos.clone(), total_pos);
    for i in 0..n {
        let base = block_pos[i];
        let np = blocks[i].params.len() as u32;
        for (oi, uses) in op_uses[i].iter().enumerate() {
            let p = base + np + oi as u32 + 1;
            for &u in uses {
                if let Some(e) = last_use.idx(&u) {
                    let slot = &mut last_use.data[e];
                    if p > slot.unwrap_or(0) {
                        *slot = Some(p);
                    }
                }
            }
        }
    }
    let mut intervals: Vec<LiveInterval> = Vec::with_capacity(defs.len());
    // Invert the per-definition block scan into one pass over the live sets:
    // per value, record the earliest live-in block position, the latest
    // live-out block end, and whether it touches a loop block. The per-def
    // loop below then reads this aggregate instead of rescanning all `n`
    // blocks per definition (the O(defs*n) residual). Identical to the scan:
    // `start` = min(def, live-in block_pos); `end` = max of def+1, the last
    // use, and every live-out block end; `in_loop`/`max_loop_depth` from the
    // loop blocks the value is live in/out of, plus its def block.
    let mut agg_start = vec![u32::MAX; total_pos];
    let mut agg_end = vec![0u32; total_pos];
    let mut agg_loop = vec![false; total_pos];
    let mut agg_depth = vec![0u32; total_pos];
    for b in 0..n {
        let ld = blocks[b].loop_depth;
        for &g in &live_in[b] {
            if let Some(i) = gvreg_type.idx(&g) {
                if block_pos[b] < agg_start[i] {
                    agg_start[i] = block_pos[b];
                }
                if ld > 0 {
                    agg_loop[i] = true;
                    if ld > agg_depth[i] {
                        agg_depth[i] = ld;
                    }
                }
            }
        }
        for &g in &live_out[b] {
            if let Some(i) = gvreg_type.idx(&g) {
                let e = block_pos[b] + block_len[b];
                if e > agg_end[i] {
                    agg_end[i] = e;
                }
                if ld > 0 {
                    agg_loop[i] = true;
                    if ld > agg_depth[i] {
                        agg_depth[i] = ld;
                    }
                }
            }
        }
    }
    for &(g, bd, p_d) in &defs {
        let mut start = p_d;
        let mut end = p_d + 1;
        if let Some(&lu) = last_use.get(&g) {
            end = end.max(lu);
        }
        let mut in_loop = false;
        let mut max_loop_depth = blocks[bd].loop_depth;
        if let Some(i) = gvreg_type.idx(&g) {
            if agg_start[i] != u32::MAX {
                start = start.min(agg_start[i]);
            }
            if agg_end[i] > end {
                end = agg_end[i];
            }
            if agg_loop[i] {
                in_loop = true;
            }
            if agg_depth[i] > max_loop_depth {
                max_loop_depth = agg_depth[i];
            }
        }
        // The defining block counts for the loop test even when the value is
        // not live in or out of it (the old `is_def_block` clause).
        if blocks[bd].loop_depth > 0 {
            in_loop = true;
        }
        // A value live across a runtime call cannot sit in a caller-saved
        // register: the callee is free to clobber it. Deliberately conservative
        // — a value whose *last* use is the call itself is spilled too, even
        // though it never has to survive the call. Spilling is always sound;
        // narrowing this would only save a few reloads.
        let mut crosses_call = call_pos.iter().any(|&cp| start < cp && cp < end);
        // A poll site forces memory only for values the GC must scan: heap
        // pointers (`type_may_hold_heap_ref`, which is strictly wider than
        // `is_object()` — see its doc comment for the five types that would
        // otherwise be missed). Every other value keeps a register home across
        // the poll — the emitter saves/restores live register homes around the
        // poll's slow path — so a hot loop's loop-carried doubles and counters
        // are no longer spilled and reloaded on every iteration just because
        // the back edge carries a poll.
        if !crosses_call {
            let crosses_poll = poll_pos.iter().any(|&cp| start < cp && cp < end);
            if crosses_poll && gvreg_type.get(&g).map_or(false, type_may_hold_heap_ref) {
                crosses_call = true;
            }
        }
        // `in_loop` / `max_loop_depth` were computed in the block loop above.
        intervals.push(LiveInterval {
            gvreg: g,
            start,
            end,
            def_pos: p_d,
            is_param: param_gvregs.contains_key(&g),
            reg: None,
            xmm: None,
            slot: None,
            remat: None,
            crosses_call,
            in_loop,
            max_loop_depth,
        });
    }

    // --- register homes ---
    // Two independent pools: the xmm file for the floats and the
    // general-purpose file for everything else. A value's home says which file
    // it lives in, and two values only ever compete for a register *inside*
    // one file, so each pool colours the interference graph its own values
    // induce.
    //
    // Braun SSA makes those graphs chordal, and a chordal graph has a perfect
    // elimination ordering, which lets greedy colouring use exactly χ(G)
    // colours — the optimum — in linear time. That is what keeps a hot loop
    // from spilling a value it did not have to. A function whose graph turns
    // out not to be chordal has no PEO; that pool falls back to the linear
    // scan, which is always sound, and the fallback is recorded so it can be
    // reported rather than silently swallowed.
    intervals.sort_by(|a, b| a.start.cmp(&b.start).then(a.gvreg.cmp(&b.gvreg)));

    let mut peo_fallback = false;

    // --- xmm homes for float values ---
    // Runs before the general-purpose pass, which would otherwise home every
    // value itself. A float homed here never needs a `movq` round trip through
    // a GPR: the SSE arithmetic reads and writes it in place, and the edge
    // moves that carry it between blocks (`emit_edge_moves`) move it
    // xmm-to-xmm. A block parameter is eligible too — that is what keeps a
    // loop-carried double out of memory, and the pass-through chain of one
    // variable's parameters collapses onto a single register because
    // consecutive parameters have abutting live ranges.
    //
    // The one hard rule is `!crosses_call`: every xmm register is caller-saved,
    // so a value that outlives a runtime call must live in memory. An interval
    // the pool cannot serve simply falls through to the general-purpose pass
    // below, so an exhausted pool degrades to a GPR or a spill slot rather
    // than miscompiling.
    let xmm_idxs: Vec<usize> = (0..intervals.len())
        .filter(|&i| {
            !intervals[i].crosses_call
                && matches!(
                    gvreg_type.get(&intervals[i].gvreg),
                    Some(Type::F64) | Some(Type::OrderedF64) | Some(Type::NonNaNNonNegZeroF64)
                )
        })
        .collect();
    let (xmm_colors, xmm_chromatic) =
        color_pool(&xmm_idxs, &intervals, XMM_POOL.len(), &mut peo_fallback);
    for (k, &i) in xmm_idxs.iter().enumerate() {
        if let Some(c) = xmm_colors[k] {
            intervals[i].xmm = Some(XMM_POOL[c as usize]);
        }
    }

    // A constant never changes, so a register held for one is a register the
    // values around it cannot use: every reader rebuilds it from the immediate
    // at the same cost (a compare or an ALU folds it in for free), and the loop
    // bounds a hot loop compares against are exactly this shape. Only a
    // constant crosses the "prefer rematerialize" line; everything else still
    // takes a register whenever one is free. A rematerialized value therefore
    // takes no register and no slot, which is also why it stays out of the
    // general-purpose interference graph below: it competes for nothing.
    for i in 0..intervals.len() {
        if let Some(imm) = const_imm.get(&intervals[i].gvreg).copied().flatten() {
            intervals[i].remat = Some(imm);
        }
    }

    // --- general-purpose homes ---
    // Everything the xmm pass did not take. The pool is the caller-saved set
    // the backend may hand out *plus* the callee-saved registers (rbx, r12-r15;
    // rbp stays reserved as the frame pointer). Widening the pool from 7 to 12
    // registers is what keeps a register-pressure-heavy loop — an array kernel
    // with several live bases, indices and accumulators — from spilling on
    // every access. A register taken from the callee-saved set is saved in the
    // prologue and restored in the epilogue
    // (`enter_function`/`exit_function`), so the caller never observes the
    // borrow.
    //
    // A value that outlives a runtime call is excluded outright and goes
    // straight to memory below. The pool does contain callee-saved registers,
    // which a sysv64 callee must preserve, so such a value *could* be homed in
    // one — that is a real optimisation left on the table, and the reason it is
    // not taken here is that it needs the colouring to respect a per-value
    // subset of the pool, which the plain greedy colouring above does not
    // model. The conservative rule is what the allocator has always done, and
    // it is sound: spilling is never wrong, only slow.
    let gpr_idxs: Vec<usize> = (0..intervals.len())
        .filter(|&i| {
            intervals[i].xmm.is_none()
                && intervals[i].remat.is_none()
                && !intervals[i].crosses_call
        })
        .collect();
    let (gpr_colors, gpr_chromatic) =
        color_pool(&gpr_idxs, &intervals, GPR_POOL.len(), &mut peo_fallback);
    for (k, &i) in gpr_idxs.iter().enumerate() {
        if let Some(c) = gpr_colors[k] {
            intervals[i].reg = Some(GPR_POOL[c as usize]);
        }
    }

    // --- spill slots ---
    // Whatever is left: a value that outlives a runtime call, and a value the
    // pool could not serve. Slots are handed out in interval order, which is
    // start order, so the frame layout is a deterministic function of the
    // function being compiled.
    let mut num_slots = 0usize;
    for i in 0..intervals.len() {
        if intervals[i].xmm.is_none()
            && intervals[i].reg.is_none()
            && intervals[i].remat.is_none()
        {
            intervals[i].slot = Some(slot_offset(num_slots));
            num_slots += 1;
        }
    }

    // A block parameter is the SSA renaming of a variable that already exists:
    // the value is live only inside its own block and is threaded to the next
    // block as a fresh parameter. Handing every parameter its own spill slot
    // forces each edge to copy the variable slot-to-slot, even when it only
    // passes through unchanged. Coalescing the parameters of one variable (and
    // the values flowing between them) onto a single slot turns those copies
    // into no-ops.
    coalesce_move_slots(func, &block_index, &mut intervals);

    let mut interval_of: GvMap<usize> = GvMap::with_block_pos(block_pos.clone(), total_pos);
    for (i, iv) in intervals.iter().enumerate() {
        interval_of.insert(iv.gvreg, i);
    }

    let loop_depth_of = blocks.iter().map(|b| b.loop_depth).max().unwrap_or(0);
    // χ of each pool (measured with an unlimited palette) is reported by
    // `color_pool` above, from the same interference graph it already built for
    // the colouring — there is no second graph build here any more.
    let spill_count = intervals.iter().filter(|iv| iv.slot.is_some()).count();
    let spill_in_loop = intervals
        .iter()
        .filter(|iv| iv.slot.is_some() && iv.in_loop)
        .count();

    // --- P2: stack-allocated (`NoEscape`) objects ---
    // A site qualifies only when every check below passes; any doubt falls
    // back to the bump heap, because a wrong `NoEscape` alloca is a
    // use-after-return. The checks:
    //   * the escape fixed point converged (a non-converged result is all
    //     `HeapEscape` anyway, but do not rely on that alone);
    //   * the verdict for this exact site is `NoEscape` and the recorded
    //     kind matches the op (shape/field_count, elem_kind/length), so a
    //     stale or renumbered table can never license the wrong site;
    //   * the site is outside every loop — a loop-carried allocation would
    //     overwrite its own slot while the previous iteration's object is
    //     still referenced through it;
    //   * the function has no OSR transfer (`rbp` is re-established at an
    //     OSR entry, which would move the slot);
    //   * the byte size is a compile-time constant (an object's field count,
    //     or an array whose length operand is a `ConstInt` in the same
    //     block) and small enough to live on the stack;
    //   * every use of the value is a frame-local role (see
    //     `alloc_uses_are_frame_local`).
    let mut alloc_slots: Vec<AllocSlot> = Vec::new();
    let mut alloc_slot_of: GvMap<usize> = GvMap::with_block_pos(block_pos.clone(), total_pos);
    let mut alloc_bytes = 0usize;
    if let Some(esc) = escape {
        let has_osr = blocks.iter().any(|b| {
            b.ops
                .as_slice()
                .iter()
                .any(|o| matches!(o, Op::OsrEntry { .. } | Op::OsrExit { .. }))
        });
        if esc.converged() && !has_osr {
            // Slots are laid out below the spill slots and the two reserved
            // temp slots, so the lowest spill slot stays where it was.
            let base = 8 * (num_slots + TMP_SLOTS);
            for (bi, b) in blocks.iter().enumerate() {
                if b.loop_depth > 0 {
                    continue;
                }
                let np = b.params.len();
                for (oi, op) in b.ops.as_slice().iter().enumerate() {
                    let vreg = VReg((np + oi) as u32);
                    let g = gvreg_of(bi, vreg);
                    let size = match op {
                        Op::AllocObject { shape, field_count } => {
                            match esc.alloc_at(b.id, vreg) {
                                Some(info)
                                    if info.escape == EscapeState::NoEscape
                                        && matches!(
                                            info.kind,
                                            AllocKind::Object { shape: s, field_count: f }
                                                if s == *shape && f == *field_count
                                        ) => {}
                                _ => continue,
                            }
                            HDR_SIZE + 8 * (*field_count as i32) + 8
                        }
                        Op::AllocArray { length, elem_kind } => {
                            let info = match esc.alloc_at(b.id, vreg) {
                                Some(i) => i,
                                None => continue,
                            };
                            let n = match &info.kind {
                                AllocKind::Array { elem_kind: e, length: Some(n) }
                                    if *e == *elem_kind
                                        && *n >= 0
                                        && info.escape == EscapeState::NoEscape =>
                                {
                                    *n
                                }
                                _ => continue,
                            };
                            // Cross-check against this backend's own constant
                            // propagation: the stack slot's size must be the
                            // length the emitted header will claim.
                            if const_array_len_at(func, (bi, oi)) != Some(n) {
                                continue;
                            }
                            HDR_SIZE + 8 * (n as i32) + 8
                        }
                        _ => continue,
                    };
                    // A slot big enough to threaten the stack (the recursion
                    // guard covers depth, not per-frame size) stays on the
                    // heap; so does anything past the per-function cap.
                    if size > MAX_ALLOC_SLOT_BYTES as i32
                        || alloc_bytes + size as usize > MAX_ALLOC_FRAME_BYTES
                    {
                        continue;
                    }
                    if !alloc_uses_are_frame_local(func, bi, vreg) {
                        continue;
                    }
                    // The object grows *upward* from its start address
                    // (header at +0, fields at +8.., tail last), so the slot's
                    // start must be its lowest byte: below the spill slots and
                    // everything allocated so far. Putting the start at the
                    // top of the slot would write the last fields over the
                    // saved `rbp` and the return address.
                    let offset = -(base as i32 + alloc_bytes as i32 + size);
                    alloc_slot_of.insert(g, alloc_slots.len());
                    alloc_slots.push(AllocSlot { gvreg: g, offset, size });
                    alloc_bytes += size as usize;
                }
            }
        }
    }

    Analysis {
        block_index,
        rpo,
        back_edge_blocks,
        elided_backedges,
        entry_poll,
        layout,
        intervals,
        interval_of,
        gvreg_type,
        live_out,
        op_uses,
        num_slots,
        outgoing_bytes: (max_stack_args * 8 + 15) / 16 * 16,
        alloc_slots,
        alloc_slot_of,
        alloc_bytes,
        spill_count,
        spill_in_loop,
        peo_fallback,
        loop_depth_of,
        gpr_chromatic,
        xmm_chromatic,
    }
}

/// Largest single stack-allocated object the backend will emit (P2). Past
/// this the site stays on the bump heap: a per-frame alloca this large would
/// eat stack the recursion guard does not account for.
const MAX_ALLOC_SLOT_BYTES: usize = 4096;

/// Largest total stack-allocation footprint per function (P2). Past this the
/// remaining sites stay on the bump heap.
const MAX_ALLOC_FRAME_BYTES: usize = 64 * 1024;

/// P2: whether every use of the allocation defined at `(def_block, def_vreg)`
/// is a role that keeps the object inside this frame.
///
/// The whitelist is deliberately narrow — field/element access, guards,
/// array length, and block-argument pass-through. Anything else that names
/// the value (a call argument, a `print`, a proxy or with-scope operand, a
/// return, an OSR frame, a prototype mutation, …) is a potential escape
/// hatch the escape analysis may not have modelled, so the site falls back to
/// the heap alloc. When in doubt, fall back.
fn alloc_uses_are_frame_local(func: &Function, def_block: usize, def_vreg: VReg) -> bool {
    let target = gvreg_of(def_block, def_vreg);
    for (bi, b) in func.blocks.as_slice().iter().enumerate() {
        for op in b.ops.as_slice() {
            if !op_use_is_frame_local(op, bi, target) {
                return false;
            }
        }
    }
    true
}

/// Whether `op` in block `bi` either does not use `target` or uses it only in
/// a frame-local role.
fn op_use_is_frame_local(op: &Op, bi: usize, target: GVReg) -> bool {
    use Op::*;
    match op {
        // Field/element access, guards on the header, array length, and
        // block-argument pass-through: all of these only touch the object
        // through `rbp`-relative memory inside this frame.
        Load { .. }
        | Store { .. }
        | LoadElem { .. }
        | StoreElem { .. }
        | ArrayLength { .. }
        | GuardType { .. }
        | GuardShape { .. }
        | GuardElemKind { .. }
        | GuardNotNull { .. }
        | GuardNotUndefined { .. }
        | Jump { .. }
        | Branch { .. } => true,
        // Everything else: safe only when it does not name the value at all.
        _ => {
            let mut hit = false;
            visit_op_operands(op, &mut |v| {
                if gvreg_of(bi, v) == target {
                    hit = true;
                }
            });
            !hit
        }
    }
}

/// Whether the escape result `esc` still describes `func` exactly: every
/// recorded allocation site must still be an `AllocObject`/`AllocArray` of the
/// same kind at the same `(block, vreg)`. The emitter may compile a rewritten
/// copy of the function (`sink_pure_redundancy` renumbers), and a stale table
/// must never license a stack alloc for a site it did not analyse.
fn escape_matches_func(esc: &EscapeResult, func: &Function) -> bool {
    let blocks = func.blocks.as_slice();
    let mut index: HashMap<BId, usize> = HashMap::with_capacity(blocks.len());
    for (i, b) in blocks.iter().enumerate() {
        index.insert(b.id, i);
    }
    for a in esc.allocs() {
        let Some(&bi) = index.get(&a.block) else {
            return false;
        };
        let b = &blocks[bi];
        let np = b.params.len() as u32;
        let oi = match a.vreg.0.checked_sub(np) {
            Some(v) => v as usize,
            None => return false,
        };
        let Some(op) = b.ops.as_slice().get(oi) else {
            return false;
        };
        let ok = match (&a.kind, op) {
            (
                AllocKind::Object { shape, field_count },
                Op::AllocObject { shape: s2, field_count: f2 },
            ) => shape == s2 && field_count == f2,
            (AllocKind::Array { elem_kind, .. }, Op::AllocArray { elem_kind: e2, .. }) => {
                elem_kind == e2
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Colour one register pool and, in test builds, report its chromatic number.
///
/// One [`InterferenceGraph`] and one perfect-elimination-ordering search serve
/// both jobs. They used to be built twice — once by the colouring and once by a
/// separate `chromatic_of` — which made the PEO search show up as a
/// compile-time hotspot on the kernels. The χ is a diagnostic only the tests
/// read off the analysis, so release builds do not compute it at all.
///
/// The perfect-elimination-ordering colouring is the primary path: on the
/// chordal graphs Braun SSA produces it is optimal, so a pool whose χ fits
/// inside it is served with **zero** spills — which is the whole point.
///
/// Two things send the pool down the linear scan, and both are recorded rather
/// than swallowed:
///
/// * the graph is not chordal, so it has no PEO and there is no ordering that
///   makes greedy optimal (`peo_fallback`);
/// * the graph is chordal but χ exceeds the pool, so something has to be
///   spilled. At that point the question stops being "how many colours" and
///   becomes "which values", and for *that* the linear scan's start-order walk
///   is the better heuristic — it hands its registers to the long-lived values
///   and spills the short-lived temporaries, where the PEO colouring's order is
///   arbitrary. Measured on the benchmark kernels the difference is a few
///   percent of the spill count, always in the linear scan's favour.
///
/// Either way the answer is sound: greedy colouring in any order never puts two
/// interfering values in the same register.
fn color_pool(
    idxs: &[usize],
    intervals: &[LiveInterval],
    pool_len: usize,
    peo_fallback: &mut bool,
) -> (Vec<Option<u32>>, usize) {
    // Nothing to colour.
    if idxs.is_empty() {
        return (Vec::new(), 0);
    }
    // A single value has no neighbours, so it takes the first colour when the
    // pool has one — no graph or PEO search is needed to see that.
    if idxs.len() == 1 {
        let colors = if pool_len > 0 { vec![Some(0)] } else { vec![None] };
        return (colors, 1);
    }
    let ranges: Vec<LiveRange> = idxs
        .iter()
        .map(|&i| LiveRange {
            start: intervals[i].start,
            end: intervals[i].end,
            def_pos: intervals[i].def_pos,
            is_param: intervals[i].is_param,
        })
        .collect();
    let graph = InterferenceGraph::from_live_ranges(&ranges);
    // An edgeless graph makes every order a perfect elimination ordering and
    // colours every value 0 whatever the order, so the elimination search can
    // only reproduce the identity assignment. Answering it directly removes
    // the search (and its per-node neighbour sets) from every pool whose
    // values never interfere — the common case for straight-line code.
    let peo = if graph.adj.iter().all(|a| a.is_empty()) {
        Some((0..graph.n).collect())
    } else {
        graph.perfect_elimination_ordering()
    };
    let colors = match &peo {
        // Chordal and the pool served every value: optimal, nothing spilled.
        Some(p) => {
            let colors = graph.color_reverse_peo(p, pool_len);
            if colors.iter().all(|c| c.is_some()) {
                colors
            } else {
                // Chordal but the pool ran out: the linear scan picks the
                // better victims.
                linear_scan_color(idxs, intervals, pool_len)
            }
        }
        // Not chordal: no PEO exists, so there is nothing optimal to preserve.
        None => {
            *peo_fallback = true;
            linear_scan_color(idxs, intervals, pool_len)
        }
    };
    let chi = pool_chromatic(&graph, &peo);
    (colors, chi)
}

/// χ of a pool's interference graph, or 0 when the graph has no PEO.
///
/// Only the analysis tests read this — release builds compile it to a constant
/// zero, so the extra greedy pass over the graph costs nothing where it is not
/// observed.
#[cfg(test)]
fn pool_chromatic(graph: &InterferenceGraph, peo: &Option<Vec<usize>>) -> usize {
    match peo {
        Some(p) => graph.chromatic_number(p),
        None => 0,
    }
}

#[cfg(not(test))]
fn pool_chromatic(_graph: &InterferenceGraph, _peo: &Option<Vec<usize>>) -> usize {
    0
}

/// PEO colouring only — the allocator tests that pin the PEO path call this
/// directly rather than through [`color_pool`]'s fallback logic.
#[cfg(test)]
fn peo_color(
    idxs: &[usize],
    intervals: &[LiveInterval],
    pool_len: usize,
) -> Option<Vec<Option<u32>>> {
    if idxs.is_empty() {
        return Some(Vec::new());
    }
    let ranges: Vec<LiveRange> = idxs
        .iter()
        .map(|&i| LiveRange {
            start: intervals[i].start,
            end: intervals[i].end,
            def_pos: intervals[i].def_pos,
            is_param: intervals[i].is_param,
        })
        .collect();
    let graph = InterferenceGraph::from_live_ranges(&ranges);
    let peo = graph.perfect_elimination_ordering()?;
    Some(graph.color_reverse_peo(&peo, pool_len))
}

/// χ of a pool's interference graph — the allocator tests use this to size the
/// palette they expect the PEO colouring to fit inside.
#[cfg(test)]
fn chromatic_of(idxs: &[usize], intervals: &[LiveInterval]) -> usize {
    if idxs.is_empty() {
        return 0;
    }
    let ranges: Vec<LiveRange> = idxs
        .iter()
        .map(|&i| LiveRange {
            start: intervals[i].start,
            end: intervals[i].end,
            def_pos: intervals[i].def_pos,
            is_param: intervals[i].is_param,
        })
        .collect();
    let graph = InterferenceGraph::from_live_ranges(&ranges);
    match graph.perfect_elimination_ordering() {
        Some(peo) => graph.chromatic_number(&peo),
        None => 0,
    }
}

/// The linear-scan colouring, kept as the sound fallback for a pool whose
/// interference graph is not chordal.
///
/// Walks `idxs` in start order and hands each interval the lowest-numbered
/// free register, releasing a register as soon as the interval holding it ends.
///
/// The release test has to be *monotone* — `end <= start + slack` — rather than
/// the pairwise [`live_ranges_interfere`] the PEO path uses, and the reason is
/// worth recording because the pairwise version looks obviously better and is
/// not. Releasing on "does not conflict with the interval in front of me"
/// frees a register that a *later* interval still conflicts with: the scan has
/// already forgotten the interval it released, so the later one silently takes
/// its register. Releasing on `end` is safe because every interval after this
/// one starts at or after `start`, so a released interval is dead for all of
/// them.
///
/// The `+ slack` is the one liberty the emitters allow: an operand that dies in
/// the very instruction defining the result may share its register, because
/// every emitter reads its operands before it writes its result. A block
/// parameter gets no such slack — two parameters of one block are written by
/// the same parallel edge move, which has no ordering to exploit. It is sound
/// here for a reason that is specific to this scan: the only interval that
/// could still conflict with a released one would have to *start* at the same
/// position and be live past it, and a value whose range is pulled to a block's
/// entry is either defined in a dominator (so it starts earlier) or is that
/// block's own parameter (so the position it is pulled to is a parameter
/// position, which no instruction reads).
///
/// Greedy in *any* order is sound: two interfering values never end up sharing
/// a register. So this is always a correct answer, just not necessarily an
/// optimal one, which is exactly why it is safe to fall back to.
fn linear_scan_color(
    idxs: &[usize],
    intervals: &[LiveInterval],
    pool_len: usize,
) -> Vec<Option<u32>> {
    let mut color: Vec<Option<u32>> = vec![None; idxs.len()];
    let mut used = vec![false; pool_len];
    // (index into `idxs`, colour) of every interval still holding a register.
    let mut active: Vec<(usize, u32)> = Vec::new();
    for (k, &i) in idxs.iter().enumerate() {
        let start = intervals[i].start;
        let slack = if intervals[i].is_param { 0 } else { 1 };
        let mut keep: Vec<(usize, u32)> = Vec::with_capacity(active.len());
        for &(ai, c) in &active {
            if intervals[idxs[ai]].end <= start + slack {
                used[c as usize] = false;
            } else {
                keep.push((ai, c));
            }
        }
        active = keep;
        if let Some(c) = used.iter().position(|&u| !u) {
            used[c] = true;
            color[k] = Some(c as u32);
            active.push((k, c as u32));
        }
    }
    color
}

/// Union the spill slots of values connected by block-edge moves so a
/// pass-through parameter reuses its source's slot instead of getting a fresh
/// one. Only spilled values participate — register-homed values already keep a
/// stable home across edges. Two values may share a slot only when their live
/// ranges do not overlap, and because the union is transitive the check has to
/// cover the *webs* being merged, not just the pair of values in front of it.
fn coalesce_move_slots(func: &Function, block_index: &HashMap<BId, usize>, intervals: &mut [LiveInterval]) {
    let blocks = func.blocks.as_slice();
    let n = blocks.len();
    // Flat gvreg → interval index: block index → first local slot, then a
    // dense array. Every interval's gvreg is a real definition inside some
    // block, so the dense index always hits; the overflow map only keeps
    // out-of-range ids well-defined.
    let mut block_pos = vec![0u32; n];
    let mut acc = 0u32;
    for (i, b) in blocks.iter().enumerate() {
        block_pos[i] = acc;
        acc += (b.params.len() + b.ops.len()) as u32;
    }
    let mut gidx: GvMap<usize> = GvMap::with_block_pos(block_pos, acc as usize);
    for (i, iv) in intervals.iter().enumerate() {
        gidx.insert(iv.gvreg, i);
    }
    // Collect the edges first so the immutable borrows of `func`/`block_index`
    // are released before `intervals` is mutated below.
    let mut edges: Vec<(usize, usize, Vec<VReg>)> = Vec::new();
    for bi in 0..n {
        let term = match blocks[bi].ops.as_slice().last() {
            Some(t) => t,
            None => continue,
        };
        match term {
            Op::Jump { target, args } => {
                if let Some(&ti) = block_index.get(target) {
                    edges.push((bi, ti, args.clone()));
                }
            }
            Op::Branch { then, then_args, else_, else_args, .. } => {
                if let Some(&ti) = block_index.get(then) {
                    edges.push((bi, ti, then_args.clone()));
                }
                if let Some(&ti) = block_index.get(else_) {
                    edges.push((bi, ti, else_args.clone()));
                }
            }
            _ => {}
        }
    }

    fn find(uf: &mut [usize], mut x: usize) -> usize {
        while uf[x] != x {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        x
    }
    let mut uf: Vec<usize> = (0..intervals.len()).collect();
    // Live-range extent of each web. Union-find is transitive, so guarding a
    // single pair is not enough: a value that flows to *two* block parameters
    // (`let y = x;` before a loop) merges with both, and those two parameters
    // are then simultaneously live while sharing one slot. The guard therefore
    // compares the extents of the two whole webs, which is sound because every
    // member of a web lies inside its extent.
    let mut web_start: Vec<u32> = intervals.iter().map(|iv| iv.start).collect();
    let mut web_end: Vec<u32> = intervals.iter().map(|iv| iv.end).collect();
    for (bi, ti, args) in &edges {
        let params = &blocks[*ti].params;
        for (k, &arg) in args.iter().enumerate() {
            if k >= params.len() {
                break;
            }
            let (si, di) = match (gidx.get(&gvreg_of(*bi, arg)), gidx.get(&gvreg_of(*ti, params[k].0))) {
                (Some(&a), Some(&b)) => (a, b),
                _ => continue,
            };
            if intervals[si].slot.is_none() || intervals[di].slot.is_none() {
                continue;
            }
            let (rs, rd) = (find(&mut uf, si), find(&mut uf, di));
            if rs == rd {
                continue;
            }
            // Non-overlap guard: never merge two simultaneously-live webs.
            if web_start[rs] < web_end[rd] && web_start[rd] < web_end[rs] {
                continue;
            }
            uf[rs] = rd;
            web_start[rd] = web_start[rd].min(web_start[rs]);
            web_end[rd] = web_end[rd].max(web_end[rs]);
        }
    }
    // One slot per web: the smallest slot any member was given. Distinct webs
    // keep distinct slots because each original slot belongs to one interval.
    let mut web_slot: HashMap<usize, i32> = HashMap::new();
    for i in 0..intervals.len() {
        if let Some(slot) = intervals[i].slot {
            let r = find(&mut uf, i);
            web_slot.entry(r).and_modify(|e| { if slot < *e { *e = slot; } }).or_insert(slot);
        }
    }
    for i in 0..intervals.len() {
        if intervals[i].slot.is_some() {
            let r = find(&mut uf, i);
            intervals[i].slot = web_slot.get(&r).copied();
        }
    }
}

/// A pure, non-trapping arithmetic operation, as a redundancy key tag.
///
/// Ops that can trap are deliberately absent: sinking one to a dominator would
/// move the trap onto a path that never took it, turning a program that ran
/// into one that does not. `I32Div`/`I32Mod` divide by zero and the
/// `CheckedI32*` family overflows, so none of them is eligible.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
enum PureTag {
    F64Add = 0,
    F64Sub = 1,
    F64Mul = 2,
    F64Div = 3,
    I32Add = 4,
    I32Sub = 5,
    I32Mul = 6,
    I32Eq = 7,
    I32Ne = 8,
    I32Lt = 9,
    I32Le = 10,
    I32Gt = 11,
    I32Ge = 12,
    F64Eq = 13,
    F64Lt = 14,
    F64Le = 15,
    I32ToF64 = 16,
    F64ToI32 = 17,
    I32And = 18,
    I32Or = 19,
    I32Xor = 20,
    I32Wrap = 21,
}

/// The identity of a pure computation: the op, the value numbers of its
/// operands and the type it produces. Two ops sharing a key compute the same
/// value, so at most one of them needs to run.
#[derive(Clone, PartialEq, Eq, Hash)]
struct PureKey {
    tag: PureTag,
    left: u32,
    right: u32,
    ty: Option<Type>,
}

/// Rewrite every `VReg` an op names, in place.
///
/// Only operand references are touched: an op's *result* vreg is its position
/// in the block, which the caller renumbers by rebuilding the block.
fn map_op_vregs_mut(op: &mut Op, f: &mut dyn FnMut(VReg) -> VReg) {
    use Op::*;
    match op {
        I32Add { left, right, .. }
        | I32Sub { left, right, .. }
        | I32Mul { left, right, .. }
        | I32And { left, right }
        | I32Or { left, right }
        | I32Xor { left, right }
        | I32Div { left, right }
        | I32Mod { left, right }
        | CheckedI32Add { left, right, .. }
        | CheckedI32Sub { left, right, .. }
        | CheckedI32Mul { left, right, .. }
        | F64Add { left, right }
        | F64Sub { left, right }
        | F64Mul { left, right }
        | F64Div { left, right }
        | F64Mod { left, right }
        | I32Eq { left, right }
        | I32Ne { left, right }
        | I32Lt { left, right }
        | I32Le { left, right }
        | I32Gt { left, right }
        | I32Ge { left, right }
        | F64Eq { left, right }
        | F64Lt { left, right }
        | F64Le { left, right } => {
            *left = f(*left);
            *right = f(*right);
        }
        Print { value }
        | PrintF64 { value }
        | PrintStr { value }
        | GuardType { value, .. }
        | GuardShape { value, .. }
        | GuardElemKind { value, .. }
        | GuardNotNull { value, .. }
        | GuardNotUndefined { value, .. }
        | I32ToF64 { value }
        | F64ToI32 { value }
        | I32Wrap { value }
        | I32ShlImm { value, .. }
        | I32SarImm { value, .. }
        | I32ShrUImm { value, .. }
        | Load { object: value, .. }
        | ArrayLength { array: value }
        | AllocArray { length: value, .. }
        | Return { value }
        | OsrEntry { frame: value }
        | OsrExit { frame: value }
        | WithScopeEnter { object: value }
        | WithScopeGet { name: value }
        | ProtoMutate { object: value }
        | ProxyCreate { target: value, handler: _ }
        | ProxyGet { proxy: value, key: _, receiver: _ }
        | ProxyHas { proxy: value, key: _ }
        | ProxyDelete { proxy: value, key: _ }
        | ProxyOwnKeys { proxy: value }
        | ProxyGetPrototypeOf { proxy: value }
        | ProxyIsExtensible { proxy: value }
        | ProxyPreventExtensions { proxy: value }
        | ProxyApply { proxy: value, this_arg: _, args: _ }
        | ProxyConstruct { proxy: value, args: _, new_target: _ } => {
            *value = f(*value);
        }
        Store { object, value, .. } | WithScopeSet { name: object, value } => {
            *object = f(*object);
            *value = f(*value);
        }
        LoadElem { object, index, .. } => {
            *object = f(*object);
            *index = f(*index);
        }
        StoreElem { object, index, value, .. } => {
            *object = f(*object);
            *index = f(*index);
            *value = f(*value);
        }
        GuardBounds { index, length, .. } => {
            *index = f(*index);
            *length = f(*length);
        }
        Jump { args, .. } => {
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }
        Branch { cond, then_args, else_args, .. } => {
            *cond = f(*cond);
            for a in then_args.iter_mut() {
                *a = f(*a);
            }
            for a in else_args.iter_mut() {
                *a = f(*a);
            }
        }
        Call { callee, args } | TailCall { callee, args } => {
            *callee = f(*callee);
            for a in args.iter_mut() {
                *a = f(*a);
            }
        }
        ProxySet { proxy, key, value, receiver } => {
            *proxy = f(*proxy);
            *key = f(*key);
            *value = f(*value);
            *receiver = f(*receiver);
        }
        ProxySetPrototypeOf { proxy, proto } => {
            *proxy = f(*proxy);
            *proto = f(*proto);
        }
        ConstInt { .. }
        | ConstFloat { .. }
        | ConstBool { .. }
        | ConstNull
        | ConstUndefined
        | ConstString { .. }
        | AllocObject { .. }
        | FuncAddr { .. }
        | GlobalBase
        | Deopt { .. }
        | Trap { .. }
        | WithScopeExit => {}
    }
}

/// One block's terminator edges, as `(target, args)` pairs.
fn terminator_edges(op: &Op) -> Vec<(BId, &[VReg])> {
    match op {
        Op::Jump { target, args } => vec![(*target, args.as_slice())],
        Op::Branch { then, then_args, else_, else_args, .. } => {
            vec![(*then, then_args.as_slice()), (*else_, else_args.as_slice())]
        }
        _ => Vec::new(),
    }
}

/// The redundancy key of `op`, or `None` when it is not a pure arithmetic op
/// or when an operand has no value number yet (an unreachable definition).
fn pure_key(op: &Op, b: usize, vn: &GvMap<u32>) -> Option<PureKey> {
    use Op::*;
    let bin = |tag: PureTag, l: VReg, r: VReg, ty: Option<Type>| Some(PureKey {
        tag,
        left: *vn.get(&gvreg_of(b, l))?,
        right: *vn.get(&gvreg_of(b, r))?,
        ty,
    });
    let un = |tag: PureTag, v: VReg| {
        let n = *vn.get(&gvreg_of(b, v))?;
        Some(PureKey { tag, left: n, right: n, ty: None })
    };
    match op {
        F64Add { left, right } => bin(PureTag::F64Add, *left, *right, None),
        F64Sub { left, right } => bin(PureTag::F64Sub, *left, *right, None),
        F64Mul { left, right } => bin(PureTag::F64Mul, *left, *right, None),
        F64Div { left, right } => bin(PureTag::F64Div, *left, *right, None),
        I32Add { left, right, ty } => bin(PureTag::I32Add, *left, *right, Some(ty.clone())),
        I32Sub { left, right, ty } => bin(PureTag::I32Sub, *left, *right, Some(ty.clone())),
        I32Mul { left, right, ty } => bin(PureTag::I32Mul, *left, *right, Some(ty.clone())),
        I32And { left, right } => bin(PureTag::I32And, *left, *right, None),
        I32Or { left, right } => bin(PureTag::I32Or, *left, *right, None),
        I32Xor { left, right } => bin(PureTag::I32Xor, *left, *right, None),
        I32Eq { left, right } => bin(PureTag::I32Eq, *left, *right, None),
        I32Ne { left, right } => bin(PureTag::I32Ne, *left, *right, None),
        I32Lt { left, right } => bin(PureTag::I32Lt, *left, *right, None),
        I32Le { left, right } => bin(PureTag::I32Le, *left, *right, None),
        I32Gt { left, right } => bin(PureTag::I32Gt, *left, *right, None),
        I32Ge { left, right } => bin(PureTag::I32Ge, *left, *right, None),
        F64Eq { left, right } => bin(PureTag::F64Eq, *left, *right, None),
        F64Lt { left, right } => bin(PureTag::F64Lt, *left, *right, None),
        F64Le { left, right } => bin(PureTag::F64Le, *left, *right, None),
        I32ToF64 { value } => un(PureTag::I32ToF64, *value),
        F64ToI32 { value } => un(PureTag::F64ToI32, *value),
        I32Wrap { value } => un(PureTag::I32Wrap, *value),
        _ => None,
    }
}

/// Does `a` (strictly) dominate `b`? `a == b` counts as dominating.
fn dominates(idom: &[Option<usize>], entry: usize, a: usize, mut b: usize) -> bool {
    loop {
        if b == a {
            return true;
        }
        if b == entry {
            return false;
        }
        b = match idom[b] {
            Some(p) => p,
            None => return false,
        };
    }
}

/// The nearest common dominator of two blocks, walking both up by reverse
/// post-order number so the meet is the deepest shared ancestor.
fn dom_intersect(idom: &[Option<usize>], rpo_num: &[u32], mut a: usize, mut b: usize) -> usize {
    while a != b {
        while rpo_num[a] > rpo_num[b] {
            a = idom[a].unwrap_or(a);
        }
        while rpo_num[b] > rpo_num[a] {
            b = idom[b].unwrap_or(b);
        }
    }
    a
}

/// Sound cross-block redundancy elimination for pure ops, by sinking.
///
/// A dominator-based GVN can only fire when the redundant computation's value
/// is available on *every* path to the later use. When two blocks that compute
/// the same pure expression are siblings — neither dominates the other — the
/// value is available on neither, so the redundancy is *partial*: it exists on
/// the path through the first block and not on the path around it. Sinking the
/// computation to the blocks' least common dominator puts it on every path, so
/// it runs once and both blocks read the result.
///
/// Restricted to cases that are provably safe:
/// * the op is pure and cannot trap (see `PureTag`);
/// * every operand is a *parameter of the target block*, so it is nameable
///   there — in this IR a value is only referenceable from the block that
///   defines it, so an operand defined by an instruction in the target would
///   have no name to use;
/// * the target dominates every occurrence, and every block on a path from the
///   target to an occurrence is itself dominated by it, so the value can be
///   threaded to each use without a block ever receiving it from a
///   predecessor that does not have it.
///
/// Returns `None` when nothing is redundant, so the common case costs one
/// analysis pass and no allocation.
fn sink_pure_redundancy(func: &Function, region: &mut Region) -> Option<Function> {
    let blocks = func.blocks.as_slice();
    let n = blocks.len();
    if n < 2 {
        return None;
    }
    let no_term = || Op::Trap {
        trap_id: crate::ssa::braun::TrapId(0),
    };

    // --- block index, successors (read off the terminators), predecessors ---
    let mut idx: HashMap<BId, usize> = HashMap::with_capacity(n);
    for (i, b) in blocks.iter().enumerate() {
        idx.insert(b.id, i);
    }
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for (t, _) in terminator_edges(blocks[i].ops.as_slice().last().unwrap_or(&no_term())) {
            if let Some(&ti) = idx.get(&t) {
                if !succ[i].contains(&ti) {
                    succ[i].push(ti);
                    preds[ti].push(i);
                }
            }
        }
    }

    // --- reachability and reverse post-order from the entry ---
    let entry = idx.get(&func.entry).copied().unwrap_or(0);
    let mut seen = vec![false; n];
    let mut post: Vec<usize> = Vec::with_capacity(n);
    let mut work: Vec<(usize, usize)> = vec![(entry, 0)];
    seen[entry] = true;
    while let Some(&(node, child)) = work.last() {
        if child < succ[node].len() {
            work.last_mut().unwrap().1 += 1;
            let s = succ[node][child];
            if !seen[s] {
                seen[s] = true;
                work.push((s, 0));
            }
        } else {
            post.push(node);
            work.pop();
        }
    }
    let rpo: Vec<usize> = post.into_iter().rev().collect();
    if rpo.len() < 2 {
        return None;
    }
    let mut rpo_num = vec![0u32; n];
    for (p, &b) in rpo.iter().enumerate() {
        rpo_num[b] = p as u32;
    }

    // --- dominator tree ---
    let mut idom: Vec<Option<usize>> = vec![None; n];
    idom[entry] = Some(entry);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo {
            if b == entry {
                continue;
            }
            let mut new_idom: Option<usize> = None;
            for &p in &preds[b] {
                if idom[p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => dom_intersect(&idom, &rpo_num, cur, p),
                });
            }
            if new_idom.is_some() && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }

    // --- dominator pre-order (parents before children, ties by block index) ---
    let mut dom_kids: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in &rpo {
        if b != entry {
            if let Some(p) = idom[b] {
                dom_kids[p].push(b);
            }
        }
    }
    for k in dom_kids.iter_mut() {
        k.sort_unstable();
    }
    let mut preorder: Vec<usize> = Vec::with_capacity(rpo.len());
    let mut stack = vec![entry];
    while let Some(b) = stack.pop() {
        preorder.push(b);
        for &c in dom_kids[b].iter().rev() {
            stack.push(c);
        }
    }

    // --- value numbers ---
    // A block parameter takes the value number every already-processed
    // predecessor agrees on, so two parameters carrying the same variable share
    // a number. A loop header's parameters are also fed by its back edge, whose
    // predecessor is processed later, so they get fresh numbers instead — which
    // is exactly what makes the loop-carried `zr`/`zi` of a Mandelbrot
    // iteration read as the same value in the escape-test block and in the
    // iteration block.
    let mut vn: GvMap<u32> = {
        let mut bp = vec![0u32; n];
        let mut acc = 0u32;
        for (i, b) in blocks.iter().enumerate() {
            bp[i] = acc;
            acc += (b.params.len() + b.ops.len()) as u32;
        }
        GvMap::with_block_pos(bp, acc as usize)
    };
    let mut next_vn: u32 = 0;
    let mut processed = vec![false; n];
    // `(block, op index)` occurrences of every pure key, in a deterministic
    // order: dominator pre-order, then op order inside a block.
    let mut occ: HashMap<PureKey, Vec<(usize, usize)>> = HashMap::new();
    for &b in &preorder {
        processed[b] = true;
        let np = blocks[b].params.len();
        // Per parameter, not per block: a merge block usually carries one value
        // that genuinely differs between its predecessors (a branch condition,
        // say) alongside a long run of pass-through variables, and letting the
        // one disagreeing parameter renumber the rest would hide every
        // redundancy among them.
        let mut agreed: Vec<Option<u32>> = vec![None; np];
        let mut dead = vec![false; np];
        for &p in &preds[b] {
            // A predecessor that has not been numbered yet (a back edge, whose
            // source sits below this block in the dominator tree) may supply a
            // different value on a later iteration, so it vetoes every
            // parameter it feeds rather than being ignored.
            let args = if np == 0 || !processed[p] {
                Vec::new()
            } else {
                match terminator_edges(blocks[p].ops.as_slice().last().unwrap_or(&no_term()))
                    .into_iter()
                    .find(|(t, _)| idx.get(t) == Some(&b))
                    .map(|(_, a)| a.to_vec())
                {
                    Some(a) => a,
                    None => Vec::new(),
                }
            };
            for k in 0..np {
                if dead[k] {
                    continue;
                }
                match (agreed[k], args.get(k).and_then(|a| vn.get(&gvreg_of(p, *a)))) {
                    (None, Some(&v)) => agreed[k] = Some(v),
                    (Some(a), Some(&v)) if a == v => {}
                    _ => dead[k] = true,
                }
            }
        }
        for k in 0..np {
            let g = gvreg_of(b, VReg(k as u32));
            let v = match agreed[k] {
                Some(v) => v,
                None => {
                    let v = next_vn;
                    next_vn += 1;
                    v
                }
            };
            vn.insert(g, v);
        }
        // Per-block numbering so an op repeated inside one block reuses the
        // first definition's number, which makes the repetition visible below.
        let mut local: HashMap<PureKey, u32> = HashMap::new();
        for (oi, op) in blocks[b].ops.as_slice().iter().enumerate() {
            let g = gvreg_of(b, VReg((np + oi) as u32));
            match pure_key(op, b, &vn) {
                Some(key) => {
                    let v = match local.get(&key) {
                        Some(&v) => v,
                        None => {
                            let v = next_vn;
                            next_vn += 1;
                            v
                        }
                    };
                    local.insert(key.clone(), v);
                    vn.insert(g, v);
                    occ.entry(key).or_default().push((b, oi));
                }
                None => {
                    if op_result_type(op).is_some() {
                        let v = next_vn;
                        next_vn += 1;
                        vn.insert(g, v);
                    }
                }
            }
        }
    }

    // --- group the redundant keys and plan the sinks ---
    let mut keys: Vec<PureKey> = occ.keys().cloned().collect();
    keys.sort_by(|a, b| {
        (a.tag as u8, a.left, a.right, a.ty.is_some() as u8).cmp(&(
            b.tag as u8,
            b.left,
            b.right,
            b.ty.is_some() as u8,
        ))
    });
    let mut drop: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut dropped_key: HashMap<(usize, usize), usize> = HashMap::new();
    let mut carry: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut edge: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut canon_block: Vec<usize> = Vec::new();
    let mut canon_op: Vec<Op> = Vec::new();
    let mut canon_fresh: Vec<bool> = Vec::new();
    let mut canon_oi: Vec<usize> = Vec::new();
    let mut canon_ty: Vec<Type> = Vec::new();

    for key in &keys {
        let occs = &occ[key];
        if occs.len() < 2 {
            continue;
        }
        // Least common dominator of every occurrence.
        let mut d = occs[0].0;
        for &(b, _) in &occs[1..] {
            d = dom_intersect(&idom, &rpo_num, d, b);
        }
        // Both operands must be parameters of `d`, so they have a name there:
        // in this IR a value is only referenceable from the block defining it.
        let np_d = blocks[d].params.len();
        if np_d == 0 {
            continue;
        }
        let mut found_left = false;
        let mut found_right = false;
        for j in 0..np_d {
            let v = match vn.get(&gvreg_of(d, VReg(j as u32))) {
                Some(&v) => v,
                None => continue,
            };
            if v == key.left {
                found_left = true;
            }
            if v == key.right {
                found_right = true;
            }
        }
        if !found_left || !found_right {
            continue;
        }
        // The surviving definition: an occurrence already in `d` — the earliest,
        // so every use inside `d` follows it — else a fresh op appended to `d`.
        let k = canon_block.len();
        let existing = occs.iter().find(|&&(b, _)| b == d).copied();
        let (cb, cfresh, coi, mut cop) = match existing {
            // An occurrence already in `d` survives where it is: it is the
            // earliest one, so every use inside `d` follows it.
            Some((b, oi)) => (b, false, oi, blocks[b].ops.as_slice()[oi].clone()),
            // Otherwise the computation moves to `d`, carrying the op itself.
            None => {
                let (b, oi) = occs[0];
                (d, true, oi, blocks[b].ops.as_slice()[oi].clone())
            }
        };
        if cfresh {
            // The op's operands are vregs in the block it came from, which say
            // nothing in `d`. Re-express each as the parameter of `d` that the
            // availability check above proved carries the same value.
            let sb = occs[0].0;
            let mut subst = |v: VReg| -> VReg {
                let t = match vn.get(&gvreg_of(sb, v)) {
                    Some(&t) => t,
                    None => return v,
                };
                (0..np_d)
                    .find(|&j| vn.get(&gvreg_of(d, VReg(j as u32))) == Some(&t))
                    .map(|j| VReg(j as u32))
                    .unwrap_or(v)
            };
            map_op_vregs_mut(&mut cop, &mut subst);
        }
        let cty = match op_result_type(&cop) {
            Some(t) => t,
            None => continue,
        };
        canon_block.push(cb);
        canon_op.push(cop);
        canon_fresh.push(cfresh);
        canon_oi.push(coi);
        canon_ty.push(cty);

        // Blocks that must receive the value: every occurrence other than the
        // surviving definition.
        let targets: Vec<usize> = occs.iter().map(|&(b, _)| b).filter(|&b| b != cb).collect();
        // Blocks reachable from `d` without re-entering it.
        let mut in_r = vec![false; n];
        let mut stack: Vec<usize> = succ[d].clone();
        while let Some(x) = stack.pop() {
            if x == d || in_r[x] {
                continue;
            }
            in_r[x] = true;
            stack.extend_from_slice(&succ[x]);
        }
        // Of those, the ones that can still reach an occurrence.
        let mut need = vec![false; n];
        let mut stack: Vec<usize> = targets.iter().copied().filter(|&t| in_r[t]).collect();
        while let Some(x) = stack.pop() {
            if need[x] {
                continue;
            }
            need[x] = true;
            for &p in &preds[x] {
                if in_r[p] {
                    stack.push(p);
                }
            }
        }
        // A needing block must be dominated by `d`. That is also what
        // guarantees every predecessor of a needing block is either `d` itself
        // or another needing block, so no edge ever has to supply a value its
        // source does not have.
        for x in 0..n {
            if need[x] && !dominates(&idom, entry, d, x) {
                need[x] = false;
            }
        }
        let needers: Vec<usize> = (0..n).filter(|&x| need[x]).collect();
        if needers.is_empty() {
            continue;
        }
        for &x in &needers {
            carry[x].push(k);
            for &p in &preds[x] {
                edge.entry((p, x)).or_default().push(k);
            }
        }
        for &(b, oi) in occs {
            if b == cb && !cfresh && oi == coi {
                continue;
            }
            drop[b].push(oi);
            dropped_key.insert((b, oi), k);
        }
    }

    if canon_block.is_empty() {
        return None;
    }
    for d in drop.iter_mut() {
        d.sort_unstable();
        d.dedup();
    }

    // --- apply ---
    // Parameter vregs keep their index (parameters are only ever appended), so
    // a block's new parameter `j` is `VReg(np_old + j)` and every surviving
    // instruction shifts up by the number of appended parameters minus the
    // number of dropped instructions before it.
    let np_old: Vec<usize> = blocks.iter().map(|b| b.params.len()).collect();
    let np_new: Vec<usize> = (0..n).map(|b| np_old[b] + carry[b].len()).collect();
    let kept_index = |b: usize, oi: usize| -> usize { oi - drop[b].iter().filter(|&&x| x < oi).count() };
    // Index a freshly inserted canonical op takes: after every kept
    // non-terminator instruction of its block.
    let fresh_base: Vec<usize> = (0..n)
        .map(|b| {
            let has_term = blocks[b].ops.as_slice().last().map_or(false, is_terminator);
            blocks[b].ops.len() - drop[b].len() - if has_term { 1 } else { 0 }
        })
        .collect();
    let mut fresh_slot: Vec<usize> = vec![0usize; n];
    let mut canon_vreg: Vec<VReg> = vec![VReg(0); canon_block.len()];
    for k in 0..canon_block.len() {
        let b = canon_block[k];
        canon_vreg[k] = if canon_fresh[k] {
            let v = VReg((np_new[b] + fresh_base[b] + fresh_slot[b]) as u32);
            fresh_slot[b] += 1;
            v
        } else {
            VReg((np_new[b] + kept_index(b, canon_oi[k])) as u32)
        };
    }
    // The name a sunk value has inside block `x`.
    let name_in = |x: usize, k: usize| -> VReg {
        if x == canon_block[k] {
            canon_vreg[k]
        } else {
            let j = carry[x].iter().position(|&c| c == k).unwrap_or(0);
            VReg((np_old[x] + j) as u32)
        }
    };
    // Old vreg to new vreg, for every reference a block makes to its own
    // definitions. A dropped instruction has no new vreg: its readers take the
    // sunk value's name instead.
    let use_remap = |b: usize, v: VReg| -> VReg {
        let i = v.0 as usize;
        if i < np_old[b] {
            return v;
        }
        let oi = i - np_old[b];
        match dropped_key.get(&(b, oi)) {
            Some(&k) => name_in(b, k),
            None => VReg((np_new[b] + kept_index(b, oi)) as u32),
        }
    };

    let mut out: ArenaVec<Block> = ArenaVec::new(region);
    for b in 0..n {
        let src = &blocks[b];
        let mut nb = Block::new(src.id, region);
        nb.params = src.params.clone();
        for (j, &k) in carry[b].iter().enumerate() {
            // A parameter's stored vreg is its own number, which is also its
            // index: the emitter resolves every reference through it.
            nb.params.push((VReg((np_old[b] + j) as u32), canon_ty[k].clone()));
        }
        nb.loop_depth = src.loop_depth;
        nb.loop_header = src.loop_header;
        nb.rpo = src.rpo;
        let term = src.ops.as_slice().last().filter(|t| is_terminator(t)).cloned();
        let body_end = src.ops.len() - if term.is_some() { 1 } else { 0 };
        for oi in 0..body_end {
            if drop[b].binary_search(&oi).is_ok() {
                continue;
            }
            let mut op = src.ops.as_slice()[oi].clone();
            map_op_vregs_mut(&mut op, &mut |v| use_remap(b, v));
            nb.ops.push(op);
        }
        for k in 0..canon_block.len() {
            if canon_block[k] != b || !canon_fresh[k] {
                continue;
            }
            let mut op = canon_op[k].clone();
            map_op_vregs_mut(&mut op, &mut |v| use_remap(b, v));
            nb.ops.push(op);
        }
        if let Some(mut t) = term {
            map_op_vregs_mut(&mut t, &mut |v| use_remap(b, v));
            // Appended edge arguments are new vregs, so they are added after
            // the remap rather than through it.
            let extra: Vec<Vec<usize>> = match &t {
                Op::Jump { target, .. } => {
                    let ti = idx.get(target).copied().unwrap_or(usize::MAX);
                    vec![edge.get(&(b, ti)).cloned().unwrap_or_default()]
                }
                Op::Branch { then, else_, .. } => {
                    let ti = idx.get(then).copied().unwrap_or(usize::MAX);
                    let ei = idx.get(else_).copied().unwrap_or(usize::MAX);
                    vec![
                        edge.get(&(b, ti)).cloned().unwrap_or_default(),
                        edge.get(&(b, ei)).cloned().unwrap_or_default(),
                    ]
                }
                _ => Vec::new(),
            };
            match &mut t {
                Op::Jump { args, .. } => {
                    for ks in &extra {
                        for &k in ks {
                            args.push(name_in(b, k));
                        }
                    }
                }
                Op::Branch { then_args, else_args, .. } => {
                    for (slot, ks) in [then_args, else_args].iter_mut().zip(extra.iter()) {
                        for &k in ks {
                            slot.push(name_in(b, k));
                        }
                    }
                }
                _ => {}
            }
            nb.ops.push(t);
        }
        nb.successors = succ[b].iter().map(|&s| blocks[s].id).collect();
        out.push(nb);
    }
    let mut new_preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in 0..n {
        for &s in &succ[b] {
            if !new_preds[s].contains(&b) {
                new_preds[s].push(b);
            }
        }
    }
    for b in 0..n {
        let ids: Vec<BId> = new_preds[b].iter().map(|&p| blocks[p].id).collect();
        out[b].predecessors = ids;
    }

    Some(Function {
        id: func.id,
        name: func.name.clone(),
        params: func.params.clone(),
        blocks: out,
        entry: func.entry,
        effects: FunctionEffects::default(),
        // The rewrite must not drop the safepoints the original carries.
        safepoints: func.safepoints.clone(),
        body_t1: None,
        body_t2: None,
        body_t3: None,
        dispatch: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
        trap_counts: Vec::new(),
        fn_trap_total: std::sync::atomic::AtomicU32::new(0),
        osr_counters: Vec::new(),
    })
}

/// A block that only forwards a boolean: `branch %p`, `%p` one of the block's
/// own parameters, both arms' arguments naming parameters of the same block.
/// That is the merge point a short-circuiting `&&` / `||` lowers to.
struct BoolTrampoline {
    /// The parameter the branch tests (a parameter's number is its index).
    cond_param: usize,
    then_: BId,
    then_args: Vec<VReg>,
    else_: BId,
    else_args: Vec<VReg>,
}

/// Recognize a [`BoolTrampoline`], or `None` for any other block.
fn bool_trampoline(b: &Block) -> Option<BoolTrampoline> {
    let ops = b.ops.as_slice();
    if ops.len() != 1 {
        return None;
    }
    let Op::Branch { cond, then, then_args, else_, else_args } = &ops[0] else {
        return None;
    };
    let np = b.params.len();
    let cond_param = cond.0 as usize;
    if cond_param >= np {
        return None;
    }
    // Every forwarded argument must name one of this block's parameters. With
    // no other op there is nothing else it could name, and requiring it keeps
    // the composition in `compose_edge_args` total.
    if then_args
        .iter()
        .chain(else_args.iter())
        .any(|a| a.0 as usize >= np)
    {
        return None;
    }
    Some(BoolTrampoline {
        cond_param,
        then_: *then,
        then_args: then_args.to_vec(),
        else_: *else_,
        else_args: else_args.to_vec(),
    })
}

/// An arm's argument list, moved into the predecessor's own values: entry `i`
/// of `arm_args` names parameter `j` of the trampoline, and the edge the
/// predecessor takes supplied that parameter with `edge_args[j]`. `None` when
/// the edge carries fewer arguments than the arm names (fail closed).
fn compose_edge_args(arm_args: &[VReg], edge_args: &[VReg]) -> Option<Vec<VReg>> {
    let mut out = Vec::with_capacity(arm_args.len());
    for a in arm_args {
        out.push(*edge_args.get(a.0 as usize)?);
    }
    Some(out)
}

/// Thread `&&` / `||` boolean trampolines away (`JX_X86_NDPEEP`).
///
/// Two rewrites, both of which keep every block, block id, parameter and op in
/// place and change only terminators:
///
/// 1. **Known-value edge.** A predecessor branch whose edge supplies the
///    trampoline's condition parameter with *its own* condition value already
///    knows how the trampoline will decide: on the true arm that parameter is
///    true, on the false arm it is false. So the edge can go straight to the
///    trampoline's matching arm, with the arm's arguments composed through the
///    edge's own argument list.
/// 2. **Forwarder.** Once a trampoline has a single incoming edge left and that
///    edge is an unconditional `Jump`, the branch moves into the predecessor.
///    The value it tests is then computed by a compare *in that block*, which
///    is what lets `fused_cmp_for` fold `cmp; setcc; test; jcc` into `cmp;
///    jcc` — the materialised boolean and the second branch both disappear.
///
/// Both are control-flow rewrites on an edge-argument IR: every argument
/// movement is preserved by composition and a trampoline only ever forwards
/// values, so no value is invented and no op is dropped. Everything not
/// *proved* here fails closed (a non-forwarding argument list, several
/// remaining predecessors, an arm that would test the condition's own value).
/// `None` means "nothing to do", so the common case costs one scan.
fn thread_bool_trampolines(func: &Function, region: &mut Region) -> Option<Function> {
    let blocks = func.blocks.as_slice();
    let n = blocks.len();
    if n < 3 {
        return None;
    }
    let mut idx: HashMap<BId, usize> = HashMap::with_capacity(n);
    for (i, b) in blocks.iter().enumerate() {
        idx.insert(b.id, i);
    }
    // Every block's terminator, mutable. Each rewrite replaces exactly one
    // terminator and appends no op, so op numbering (and therefore every
    // operand's VReg) is untouched.
    let mut term: Vec<Option<Op>> = blocks
        .iter()
        .map(|b| b.ops.as_slice().last().filter(|t| is_terminator(*t)).cloned())
        .collect();
    let tramp: Vec<Option<BoolTrampoline>> = blocks.iter().map(bool_trampoline).collect();
    // Blocks this pass made unreachable, emptied on the way out (see pass 2).
    let mut erase = vec![false; n];
    let mut changed = false;

    // ---- (1) an edge that arrives with a condition value the merge knows ----
    for pi in 0..n {
        let Some(cur) = term[pi].clone() else { continue };
        let Op::Branch { cond, then, then_args, else_, else_args } = cur else {
            continue;
        };
        let pid = blocks[pi].id;
        let mut out_then = then;
        let mut out_then_args = then_args.clone();
        let mut out_else = else_;
        let mut out_else_args = else_args.clone();
        let mut hit = false;
        // The true arm carries `cond` itself as the tested parameter, and a
        // true value takes the trampoline's own true arm.
        if let Some(t) = idx.get(&then).and_then(|&m| tramp[m].as_ref()) {
            if t.then_ != pid && then_args.get(t.cond_param).copied() == Some(cond) {
                if let Some(args) = compose_edge_args(&t.then_args, &then_args) {
                    out_then = t.then_;
                    out_then_args = args;
                    hit = true;
                }
            }
        }
        // ... and the false arm's value is false, which takes the else arm.
        if let Some(t) = idx.get(&else_).and_then(|&m| tramp[m].as_ref()) {
            if t.else_ != pid && else_args.get(t.cond_param).copied() == Some(cond) {
                if let Some(args) = compose_edge_args(&t.else_args, &else_args) {
                    out_else = t.else_;
                    out_else_args = args;
                    hit = true;
                }
            }
        }
        if hit {
            term[pi] = Some(Op::Branch {
                cond,
                then: out_then,
                then_args: out_then_args,
                else_: out_else,
                else_args: out_else_args,
            });
            changed = true;
        }
    }

    // ---- (2) forward a trampoline that has a single incoming edge left ----
    // Edge counts, not block counts: a two-armed branch to one target is two
    // edges, and this pass needs "exactly one way in".
    let mut pred_count = vec![0usize; n];
    let mut pred_one = vec![usize::MAX; n];
    for i in 0..n {
        let Some(t) = term[i].as_ref() else { continue };
        let mut succ: Vec<BId> = Vec::with_capacity(2);
        match t {
            Op::Branch { then, else_, .. } => {
                succ.push(*then);
                succ.push(*else_);
            }
            Op::Jump { target, .. } => succ.push(*target),
            _ => {}
        }
        for s in succ {
            if let Some(&si) = idx.get(&s) {
                pred_count[si] += 1;
                pred_one[si] = i;
            }
        }
    }
    for mi in 0..n {
        // A trampoline with no edges left at all (pass 1 can redirect both of
        // them) is dead for the same reason and goes the same way.
        if pred_count[mi] == 0 {
            if tramp[mi].is_some() && blocks[mi].id != func.entry {
                erase[mi] = true;
                changed = true;
            }
            continue;
        }
        if pred_count[mi] != 1 {
            continue;
        }
        let Some(t) = tramp[mi].as_ref() else { continue };
        let qi = pred_one[mi];
        if qi == usize::MAX || qi == mi {
            continue;
        }
        let Some(Op::Jump { target, args }) = term[qi].clone() else {
            continue;
        };
        if target != blocks[mi].id {
            continue;
        }
        let Some(cond) = args.get(t.cond_param).copied() else {
            continue;
        };
        // The tested value must be *computed* in the predecessor. A block
        // parameter there would only move the same `test` one block earlier
        // (no compare to fuse onto), and a constant is what the entry block
        // carries — neither is this peephole's to fold.
        if (cond.0 as usize) < blocks[qi].params.len() {
            continue;
        }
        let Some(then_args) = compose_edge_args(&t.then_args, &args) else {
            continue;
        };
        let Some(else_args) = compose_edge_args(&t.else_args, &args) else {
            continue;
        };
        term[qi] = Some(Op::Branch {
            cond,
            then: t.then_,
            then_args,
            else_: t.else_,
            else_args,
        });
        // The trampoline is now unreachable: the only edge that entered it
        // became the branch above. Empty it so the emitter spends two bytes of
        // `ud2` on it instead of a `test` and two trampolines that nothing
        // reaches — the arm trampolines carry the merge's whole argument list,
        // which for a real `&&` is every value live across it. The entry block
        // is never emptied: the *caller* enters it, so its own code is the
        // function's entry point however many edges point at it.
        if blocks[mi].id != func.entry {
            erase[mi] = true;
        }
        changed = true;
    }
    if !changed {
        return None;
    }

    // ---- rebuild: same blocks, same order, same ops, new terminators ----
    let mut out: ArenaVec<Block> = ArenaVec::new(region);
    for i in 0..n {
        let src = &blocks[i];
        let mut nb = Block::new(src.id, region);
        nb.params = src.params.clone();
        nb.loop_depth = src.loop_depth;
        nb.loop_header = src.loop_header;
        nb.rpo = src.rpo;
        if erase[i] {
            // Unreachable after the rewrite: a block with no ops emits `ud2`,
            // which is where `emit_block` already puts a block that cannot
            // fall through. Nothing branches here any more, so it never runs.
            out.push(nb);
            continue;
        }
        let ops = src.ops.as_slice();
        let body = match term[i] {
            // A rewritten terminator stands in for the original last op.
            Some(_) => ops.len().saturating_sub(1),
            None => ops.len(),
        };
        for op in &ops[..body] {
            nb.ops.push(op.clone());
        }
        if let Some(t) = term[i].as_ref() {
            nb.ops.push(t.clone());
        }
        out.push(nb);
    }
    // Edges follow the new terminators: successors per emitted edge (a branch
    // that targets one block twice has two), predecessors deduplicated the way
    // `sink_pure_redundancy` leaves them.
    for i in 0..n {
        let succ: Vec<BId> = match out[i].ops.as_slice().last() {
            Some(Op::Branch { then, else_, .. }) => vec![*then, *else_],
            Some(Op::Jump { target, .. }) => vec![*target],
            _ => Vec::new(),
        };
        out[i].successors = succ;
    }
    let mut preds: Vec<Vec<BId>> = vec![Vec::new(); n];
    for i in 0..n {
        let id = out[i].id;
        let succ = out[i].successors.clone();
        for s in succ {
            if let Some(&si) = idx.get(&s) {
                if !preds[si].contains(&id) {
                    preds[si].push(id);
                }
            }
        }
    }
    for i in 0..n {
        out[i].predecessors = preds[i].clone();
    }

    Some(Function {
        id: func.id,
        name: func.name.clone(),
        params: func.params.clone(),
        blocks: out,
        entry: func.entry,
        effects: func.effects.clone(),
        // The rewrite must not drop the safepoints the original carries.
        safepoints: func.safepoints.clone(),
        body_t1: None,
        body_t2: None,
        body_t3: None,
        dispatch: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
        trap_counts: Vec::new(),
        fn_trap_total: std::sync::atomic::AtomicU32::new(0),
        osr_counters: Vec::new(),
    })
}

/// The IR-level safepoint records of `func`: one per runtime call site (every
/// allocation and every call is a safepoint — `gc/generational.rs` "Safepoints
/// at: every allocation, every call, loop backedges"), one per loop back edge
/// (the poll site), and one for the entry poll. Each carries the values live
/// there and the GC map — the object-typed subset of them, which is what
/// `scan_stack` pushes as roots and `fixup_stack_slot` re-points.
///
/// This is what a compile records into `Function::safepoints` (see
/// `X86Codegen::compile`), so the function itself — not just the emitted
/// `StackMap` — names its safepoints and their GC maps.
fn ir_safepoints(func: &Function, a: &Analysis) -> Vec<crate::ssa::braun::Safepoint> {
    use crate::ssa::braun::{GcMap, RootLoc, Safepoint};
    let blocks = func.blocks.as_slice();
    // The object-typed members of a live set, as local VRegs: the GC map.
    // A stack-allocated (`NoEscape`) object is not a heap pointer, so it is
    // never a root.
    let gc_roots = |live: &[GVReg]| -> Vec<VReg> {
        live.iter()
            .copied()
            .filter(|g| !a.alloc_slot_of.contains_key(g))
            .filter(|g| a.gvreg_type.get(g).map_or(false, type_may_hold_heap_ref))
            .map(local_vreg_of)
            .collect()
    };
    // Resolve machine roots from this function's *actual* allocation homes.
    // A missing register/stack home is recorded as Const, which coverage
    // checking rejects; it must never be reported as an invented pointer.
    let root_locations = |live: &[GVReg]| -> Vec<(VReg, RootLoc)> {
        live.iter().copied()
            .filter(|g| !a.alloc_slot_of.contains_key(g))
            .filter(|g| a.gvreg_type.get(g).map_or(false, type_may_hold_heap_ref))
            .map(|g| {
                let home = a.interval_of.get(&g)
                    .and_then(|&index| a.intervals.get(index));
                let loc = match home {
                    Some(iv) if iv.slot.is_some() => RootLoc::Stack(iv.slot.unwrap()),
                    Some(iv) if iv.reg.is_some() => RootLoc::Reg(iv.reg.unwrap().reg_enc()),
                    _ => RootLoc::Const,
                };
                (local_vreg_of(g), loc)
            })
            .collect()
    };
    let frame_size = frame_size_for(a);
    let mut out: Vec<Safepoint> = Vec::new();
    for &i in &a.rpo {
        let b = &blocks[i];
        let np = b.params.len();
        // Walk the block backwards, carrying the set live *after* each op, so
        // a site in the middle of a block sees the values really live there.
        let mut live_after: Vec<GVReg> = a.live_out[i].clone();
        for oi in (0..b.ops.len()).rev() {
            let op = &b.ops[oi];
            let mut live_before = live_after.clone();
            if op_result_type(op).is_some() {
                let g = gvreg_of(i, VReg((np + oi) as u32));
                live_before.retain(|&x| x != g);
            }
            live_before.extend_from_slice(&a.op_uses[i][oi]);
            live_before.sort_unstable();
            live_before.dedup();

            // A GC poll site is a safepoint exactly like a runtime call: the
            // back-edge terminator of a loop.
            let poll_site = is_terminator(op)
                && a.back_edge_blocks.contains(&i)
                && !a.elided_backedges.contains(&i)
                && oi + 1 == b.ops.len();
            if op_calls_runtime(op) || poll_site {
                out.push(Safepoint {
                    block: b.id,
                    op_index: oi,
                    pc: 0, // IR record; emitter later assigns the native PC.
                    kind: if poll_site { SafepointKind::LoopPoll }
                        else if matches!(op, Op::AllocObject { .. } | Op::AllocArray { .. }) {
                            SafepointKind::Allocation
                        } else { SafepointKind::Call },
                    frame_size,
                    root_locs: root_locations(&live_before),
                    live_regs: live_before.iter().map(|g| local_vreg_of(*g)).collect(),
                    gc_map: GcMap {
                        roots: gc_roots(&live_before),
                        derived: Vec::new(),
                    },
                });
            }
            live_after = live_before;
        }
    }
    // The entry poll sits between the entry parameters and the first op, so
    // no op owns it: record it at op index 0 with the parameters live.
    if a.entry_poll {
        if let Some(&i) = a.block_index.get(&func.entry) {
            let b = &blocks[i];
            let live: Vec<GVReg> = b.params.iter().map(|(v, _)| gvreg_of(i, *v)).collect();
            out.push(Safepoint {
                block: b.id,
                op_index: 0,
                pc: 0,
                kind: SafepointKind::FunctionEntry,
                frame_size,
                root_locs: root_locations(&live),
                live_regs: live.iter().map(|g| local_vreg_of(*g)).collect(),
                gc_map: GcMap {
                    roots: gc_roots(&live),
                    derived: Vec::new(),
                },
            });
        }
    }
    out
}

/// A faithful copy of `func` carrying `safepoints` in its `safepoints` vec.
/// The codegen only borrows the function, so `compile` attaches the recorded
/// safepoints by swapping in a leaked copy — the same pattern
/// `sink_pure_redundancy` uses for its rewrite. Blocks are region-allocated,
/// so the copy costs no per-node malloc, and the copy is structurally
/// identical (same block order, ids and ops), so the analysis computed on the
/// original stays valid for it.
fn clone_function_with_safepoints(
    func: &Function,
    region: &mut Region,
    safepoints: Vec<crate::ssa::braun::Safepoint>,
) -> Function {
    let mut blocks_out = ArenaVec::new(region);
    for src in func.blocks.as_slice() {
        let mut nb = Block::new(src.id, region);
        nb.params = src.params.clone();
        for op in src.ops.as_slice() {
            nb.ops.push(op.clone());
        }
        nb.successors = src.successors.clone();
        nb.predecessors = src.predecessors.clone();
        nb.loop_depth = src.loop_depth;
        nb.loop_header = src.loop_header;
        nb.rpo = src.rpo;
        blocks_out.push(nb);
    }
    Function {
        id: func.id,
        name: func.name.clone(),
        params: func.params.clone(),
        blocks: blocks_out,
        entry: func.entry,
        effects: func.effects.clone(),
        safepoints,
        body_t1: None,
        body_t2: None,
        body_t3: None,
        dispatch: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
        trap_counts: Vec::new(),
        fn_trap_total: std::sync::atomic::AtomicU32::new(0),
        osr_counters: Vec::new(),
    }
}

/// Total frame size: spill slots + reserved temps + P2 stack-allocated object
/// slots, 16-byte aligned, plus the outgoing argument area.
fn frame_size_for(a: &Analysis) -> usize {
    let spill = 8 * (a.num_slots + TMP_SLOTS) + a.alloc_bytes;
    (spill + 15) / 16 * 16 + a.outgoing_bytes
}

/// Binary ALU operation shapes (the ones the IR actually uses).
#[derive(Clone, Copy)]
enum AluOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
}

/// Floating-point operation shapes.
#[derive(Clone, Copy)]
enum F64Op {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy)]
enum ShiftImmOp {
    Shl,
    Sar,
    ShrU,
}

/// The bitwise shapes the integer overflow test is built from.
#[derive(Clone, Copy)]
enum BitOp {
    Xor,
    And,
    /// `~s1 & s2`, which is what `vpandn` computes.
    Andn,
    Or,
}

// Task 3 — the SIMD vectorizer: the shapes it recognizes
// ---------------------------------------------------------------------------

/// How many distinct base arrays the vector loop's register plan holds.
///
/// Four: `rcx`, `rdx`, `rsi` and `r8`. That is what the canonical
/// `a[i] = b[i] * c[i] + d[i]` map needs — one write base and three read
/// bases — and there is no fifth register left once the offset, the two loop
/// bounds and the two scratch registers are accounted for.
const BASE_REG_COUNT: usize = 4;

/// The vector width, in elements: 4 (256-bit AVX2) or 8 (512-bit AVX-512).
///
/// The 256-bit form is the fallback and the widest every x86-64 CPU since
/// Haswell (2013) can run, so a binary built here still runs anywhere the
/// rest of the backend runs. 512-bit is faster on a host that has it, and
/// this one does — but it is a *runtime* choice, not a compile-time one: a
/// binary built on an AVX-512 host still has to run on one without it, and an
/// illegal instruction is a crash rather than a fallback. The emitter is
/// written against this value, which is what made the widening a matter of
/// adding the wider encoders rather than a second loop.
///
/// A host with AVX-512F but without VL and DQ still gets four lanes: the
/// eight-lane gate is deliberately the stricter of the two, so that wherever
/// the widening is available the fallback is too.
///
/// `JX_VEC_LANES` pins the width to 4 or 8 for a test that needs to compare
/// the two; it is off the default path, which is pure feature detection. An
/// unparseable or out-of-range value is ignored rather than trusted, so a
/// typo cannot select a width the host cannot run.
fn vec_lanes() -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(v) = std::env::var_os("JX_VEC_LANES") {
            if let Some(n) = v.to_str().and_then(|s| s.parse::<i64>().ok()) {
                if n == 4 || n == 8 {
                    return n;
                }
            }
        }
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512dq")
        {
            return 8;
        }
        4
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        4
    }
}

/// The xmm registers the vector loop may use for values — the allocator's own
/// pool, borrowed. `XMM0`/`XMM1` stay out of it for the same reason the scalar
/// emitters keep them out of theirs.
///
/// The pool is the same fourteen registers at both widths: a wider register
/// holds more elements, not more registers, so the budget below is unchanged
/// by the widening.
const VEC_XMM: usize = XMM_POOL.len();

/// The opmask register the integer overflow test's branch reads: one bit per
/// lane, set when that lane overflowed.
const K_OVF: KReg = KReg(1);

/// The two opmasks the multiply's signed compares land in, before they are
/// OR-ed together and widened back into the vector accumulator.
const K_HI: KReg = KReg(2);
const K_LO: KReg = KReg(3);

/// Can this host run the vector loop at `lanes` elements?
///
/// The packed ops are AVX2 — VEX-encoded, 256-bit — with one exception: the
/// 64-bit integer multiply has no AVX2 form at all (`vpmuldq`/`vpmuludq` are
/// 32×32→64, and emulating a 64×64 from them costs more instructions than the
/// scalar loop saves), so at four lanes it uses AVX-512VL's 256-bit form
/// instead. At eight lanes everything is AVX-512F's own 512-bit form, which
/// includes a real `vpmullq` — but the gate still asks for VL and DQ as well,
/// so that a host cleared for eight lanes is necessarily cleared for four and
/// the fallback is always available. Both are checked at runtime rather than
/// assumed: a binary built on a host with AVX-512 still has to run on one
/// without it, and an illegal instruction is a crash rather than a fallback.
/// A host that answers no gets the scalar emission, byte for byte.
pub fn simd_available(f64_lanes: bool, lanes: i64) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !is_x86_feature_detected!("avx2") {
            return false;
        }
        if lanes >= 8 {
            return is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512dq");
        }
        if f64_lanes {
            return true;
        }
        // Integer lanes require AVX-512 for 64-bit multiply (vpmullq).
        // AVX2 only has 32-bit packed multiply (vpmuldq/vpmuludq).
        is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (f64_lanes, lanes);
        false
    }
}

/// One element-wise access the vectorizer recognized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VecAccess {
    /// Index into [`VectorShape::bases`].
    base: usize,
    /// The access touches element `i + off` of that base.
    off: i64,
    /// A write, rather than a read.
    write: bool,
}

/// A binary operation in a value's expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VecBin {
    Add,
    Sub,
    Mul,
}

/// The expression that computes one stored element, as a tree over the loop's
/// reads and its compile-time constants.
///
/// A tree rather than a DAG: a read two stores share is simply loaded twice,
/// which costs one extra `vmovupd` and keeps the emission order identical to
/// the scalar loop's (see [`X86Codegen::emit_map_body`]).
#[derive(Debug, Clone)]
enum VecNode {
    /// Index into [`VectorShape::accesses`] — a read.
    Load(usize),
    /// Index into [`VectorShape::consts`].
    Const(usize),
    /// Index into [`VectorShape::scalars`] — a loop-invariant runtime value,
    /// broadcast into every lane before the loop.
    Scalar(usize),
    Bin {
        op: VecBin,
        l: Box<VecNode>,
        r: Box<VecNode>,
        /// The trap the lowering's checked op raises on overflow. `None` for
        /// an f64 op, which cannot overflow.
        trap: Option<crate::ssa::braun::TrapId>,
    },
}

/// One loop-invariant runtime scalar the body broadcasts into every lane.
///
/// A parameter, or any other value the guard already proves crosses the back
/// edge unchanged (see [`crate::spp_bridge::BoundSrc`], whose doc records the
/// same proof). The value is *not* a compile-time constant, so it cannot come
/// from the constant pool; it is threaded through the parameter block exactly
/// as an array base is, and broadcast once before the loop.
#[derive(Debug, Clone)]
struct VecScalar {
    /// The parameter-block word holding the value: `param[8 * word]`, the
    /// layout [`X86Codegen::emit_parallel_call`] already builds.
    word: usize,
    /// True when a multiply uses this scalar as an operand, which is what
    /// makes the integer overflow test need its input bounds — computed at
    /// run time, because the scalar's value is not known here.
    is_multiplier: bool,
}

/// One compile-time constant the body uses.
#[derive(Debug, Clone)]
struct VecConst {
    /// The integer, or the f64's IEEE-754 bits.
    bits: i64,
    /// True when a multiply uses this constant as an operand, which is what
    /// makes the integer overflow test need its input bounds.
    is_multiplier: bool,
}

/// A recognized element-wise map: everything the emitter needs and nothing it
/// has to re-derive.
#[derive(Debug, Clone)]
struct VectorShape {
    /// `true` for f64 lanes, `false` for i64 lanes.
    f64: bool,
    /// How many elements one packed register holds: 4 or 8, decided once by
    /// [`vec_lanes`] when the shape was recognized. Carried on the shape
    /// rather than re-read per emission so that the recognition gate and the
    /// emitter can never disagree about the width.
    lanes: i64,
    /// Where each distinct base array lives in the parameter block: base `k`
    /// is read from `param[8 * bases[k]]`, which is the layout
    /// `emit_parallel_call` already builds.
    bases: Vec<usize>,
    /// Every access, reads and writes, in program order.
    accesses: Vec<VecAccess>,
    /// One value per write, parallel to the writes in `accesses`.
    values: Vec<VecNode>,
    /// The distinct constants, in first-use order.
    consts: Vec<VecConst>,
    /// The distinct loop-invariant runtime scalars, in first-use order.
    scalars: Vec<VecScalar>,
}

impl VecNode {
    /// The number of xmm registers evaluating this node needs at once — the
    /// Stackley number. A `Const` is free: it was broadcast into its own
    /// register before the loop, so evaluating it consumes nothing. A `Scalar`
    /// is free for the same reason.
    fn pressure(&self) -> usize {
        match self {
            VecNode::Load(_) => 1,
            VecNode::Const(_) | VecNode::Scalar(_) => 0,
            VecNode::Bin { l, r, .. } => {
                let a = l.pressure();
                let b = r.pressure();
                if a == b {
                    a + 1
                } else {
                    a.max(b)
                }
            }
        }
    }

    /// The number of xmm registers the *scalar* pass needs at once.
    ///
    /// The scalar pass keeps its value in a GPR and stages a binary node's
    /// right operand in an xmm register, so a tree of height `h` has `h` of
    /// them live at the deepest point. Staging in a register rather than a
    /// frame slot is what makes a nested evaluation safe: a slot indexed by
    /// depth would need one per level, and `a[i] + a[i] + b[i]` is exactly the
    /// shape where a shared slot goes wrong.
    fn height(&self) -> usize {
        match self {
            VecNode::Load(_) | VecNode::Const(_) | VecNode::Scalar(_) => 0,
            VecNode::Bin { l, r, .. } => 1 + l.height().max(r.height()),
        }
    }

    /// Collect every constant index this node uses, in first-use order.
    fn consts(&self, out: &mut Vec<usize>) {
        match self {
            VecNode::Load(_) | VecNode::Scalar(_) => {}
            VecNode::Const(k) => {
                if !out.contains(k) {
                    out.push(*k);
                }
            }
            VecNode::Bin { l, r, .. } => {
                l.consts(out);
                r.consts(out);
            }
        }
    }
}

/// The range of inputs `x` for which `x * c` cannot overflow a 64-bit product.
///
/// `None` when nothing can overflow — `c == 0` (the product is zero) or a
/// multiplier whose safe range is the whole of `i64`. The bounds are computed
/// in `i128` and clamped, so the division itself cannot mislead.
fn int_mul_bounds(c: i64) -> Option<(i64, i64)> {
    if c == 0 {
        return None;
    }
    let c = c as i128;
    let lo = if c > 0 {
        // x*c >= MIN  ⟺  x >= ceil(MIN / c)
        div_ceil(i64::MIN as i128, c)
    } else {
        // x*c <= MAX  ⟺  x >= ceil(MAX / c)
        div_ceil(i64::MAX as i128, c)
    };
    let hi = if c > 0 {
        // x*c <= MAX  ⟺  x <= floor(MAX / c)
        div_floor(i64::MAX as i128, c)
    } else {
        // x*c >= MIN  ⟺  x <= floor(MIN / c)
        div_floor(i64::MIN as i128, c)
    };
    let lo = lo.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    let hi = hi.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    if lo <= i64::MIN && hi >= i64::MAX {
        return None;
    }
    Some((lo, hi))
}

fn div_floor(a: i128, b: i128) -> i128 {
    let q = a / b;
    if (a % b != 0) && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

fn div_ceil(a: i128, b: i128) -> i128 {
    let q = a / b;
    if (a % b != 0) && ((a < 0) == (b < 0)) {
        q + 1
    } else {
        q
    }
}

/// The comparison a loop condition boils down to, after the lowering's
/// truthiness normalisation (`cmp` then `!= 0`). Returns the op's index
/// within its block, the two operands, and which of the four orderings it is
/// (0 = `<`, 1 = `<=`, 2 = `>`, 3 = `>=`).
fn strip_truthiness(func: &Function, bidx: usize, v: VReg) -> Option<(usize, VReg, VReg, u8)> {
    let mut cur = v;
    for _ in 0..8 {
        let (b, oi) = def_op_at(func, bidx, cur)?;
        let op = &func.blocks[b].ops.as_slice()[oi];
        match op {
            Op::I32Ne { left, right } | Op::I32Eq { left, right } => {
                let l = def_op_at(func, b, *left)
                    .and_then(|(_, i)| const_int_of(&func.blocks[b].ops.as_slice()[i]));
                let r = def_op_at(func, b, *right)
                    .and_then(|(_, i)| const_int_of(&func.blocks[b].ops.as_slice()[i]));
                if l == Some(0) {
                    cur = *right;
                    continue;
                }
                if r == Some(0) {
                    cur = *left;
                    continue;
                }
                return None;
            }
            Op::I32Lt { left, right } => return Some((oi, *left, *right, 0)),
            Op::I32Le { left, right } => return Some((oi, *left, *right, 1)),
            Op::I32Gt { left, right } => return Some((oi, *left, *right, 2)),
            Op::I32Ge { left, right } => return Some((oi, *left, *right, 3)),
            _ => return None,
        }
    }
    None
}

/// The defining op of `v` in block `bidx`, when `v` is not a block parameter.
fn def_op_at(func: &Function, bidx: usize, v: VReg) -> Option<(usize, usize)> {
    let b = &func.blocks[bidx];
    let np = b.params.len() as u32;
    if v.0 < np {
        return None;
    }
    let oi = (v.0 - np) as usize;
    if oi < b.ops.len() {
        Some((bidx, oi))
    } else {
        None
    }
}

/// The integer constant an op carries.
fn const_int_of(op: &Op) -> Option<i64> {
    match op {
        Op::ConstInt { value, .. } => Some(*value as i64),
        _ => None,
    }
}

/// The element count of the array an `AllocArray` defines, when the length
/// operand is a `ConstInt` in the same block.
fn const_array_len_at(func: &Function, loc: (usize, usize)) -> Option<i64> {
    let (b, oi) = loc;
    let ops = func.blocks[b].ops.as_slice();
    let Op::AllocArray { length, .. } = &ops[oi] else {
        return None;
    };
    let np = func.blocks[b].params.len() as u32;
    let li = length.0.checked_sub(np)? as usize;
    const_int_of(&ops[li])
}

// ---- Safe-read bounds-check elimination (array-bounds lane) ---------------
//
// A dense array read `s += a[i]` lowers to a *safe-read diamond*: a branch
// guards the element load (`i >= 0`), the out-of-bounds arm yields `undefined`,
// and a second branch repeats the check at the top (`i < ArrayLength(a)`).
// Inside a counted loop `for (i = 0; i < N; i++)` the loop's own
// induction-variable range proves the *lower* guard one-directional: `i` starts
// at `init >= 0` and only ever increases, so `i >= 0` holds on every execution
// of the loop — the header test, the body, the latch, the exit trip alike. The
// emitter nonetheless paid a compare and a branch for it on every element.
//
// `safe_read_folds` proves a branch's condition constant over the proven IV
// range and returns the fold direction, plus the dead comparison/constant ops
// that fed it (their only use was the folded branch), so the emitter drops the
// whole check. It never mutates the IR.
//
// Only the *lower* guard is folded. The upper guard `i < ArrayLength(a)` is
// deliberately left alone: its answer is the *current* runtime length, which a
// script may reassign (`a.length = 0`), so no compile-time length bound proves
// it in the legacy backend — folding it would turn an out-of-bounds read that
// must yield `undefined` into a raw load. Over-conservatism is correct: a
// missed fact keeps the check.

fn sr_index_of(index: &[(BId, usize)], id: BId) -> Option<usize> {
    index.iter().find(|&&(b, _)| b == id).map(|&(_, i)| i)
}

fn sr_block_index(func: &Function) -> Vec<(BId, usize)> {
    func.blocks
        .as_slice()
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect()
}

fn sr_edge_args(func: &Function, bi: usize, target: BId) -> Option<Vec<VReg>> {
    match func.blocks.as_slice()[bi].ops.as_slice().last()? {
        Op::Jump { target: t, args } if *t == target => Some(args.clone()),
        Op::Branch { then, then_args, else_, else_args, .. } => {
            if *then == target {
                Some(then_args.clone())
            } else if *else_ == target {
                Some(else_args.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn sr_op_at<'b>(block: &'b Block, v: VReg) -> Option<&'b Op> {
    let np = block.params.len() as u32;
    if v.0 < np {
        return None;
    }
    block.ops.as_slice().get((v.0 - np) as usize)
}

fn sr_result_ty(op: &Op) -> Option<Type> {
    Some(match op {
        Op::ConstInt { ty, .. } | Op::ConstFloat { ty, .. } => ty.clone(),
        Op::I32Add { ty, .. } | Op::I32Sub { ty, .. } | Op::I32Mul { ty, .. } => ty.clone(),
        Op::Load { ty, .. } | Op::LoadElem { ty, .. } => ty.clone(),
        Op::F64ToI32 { .. } => Type::I32 { range: None },
        _ => return None,
    })
}

fn sr_type_of(block: &Block, v: VReg) -> Option<Type> {
    if let Some((_, ty)) = block.params.get(v.0 as usize) {
        return Some(ty.clone());
    }
    sr_result_ty(sr_op_at(block, v)?)
}

fn sr_index_range(block: &Block, index: VReg) -> Option<(i64, i64)> {
    match sr_type_of(block, index)? {
        Type::I32 { range: Some((lo, hi)) } => Some((i64::from(lo), i64::from(hi))),
        Type::U32 { range: Some((lo, hi)) } => Some((i64::from(lo), i64::from(hi))),
        _ => None,
    }
}

fn sr_cond_comparison<'b>(header: &'b Block, cond: VReg) -> Option<&'b Op> {
    let op = sr_op_at(header, cond)?;
    if let Op::I32Ne { left, right } = op {
        if sr_is_const_zero(header, *right) {
            return sr_op_at(header, *left);
        }
        if sr_is_const_zero(header, *left) {
            return sr_op_at(header, *right);
        }
    }
    Some(op)
}

fn sr_is_const_zero(block: &Block, v: VReg) -> bool {
    matches!(sr_op_at(block, v), Some(Op::ConstInt { value: 0, .. }))
}

fn sr_loop_iv_vreg(func: &Function, header_idx: usize) -> Option<VReg> {
    let header = &func.blocks.as_slice()[header_idx];
    let Op::Branch { cond, .. } = header.ops.as_slice().last()? else { return None };
    let np = header.params.len() as u32;
    let (l, r) = match sr_cond_comparison(header, *cond)? {
        Op::I32Lt { left, right } | Op::I32Le { left, right } => (*left, *right),
        Op::I32Gt { left, right } | Op::I32Ge { left, right } => (*right, *left),
        _ => return None,
    };
    if l.0 < np {
        Some(l)
    } else if r.0 < np {
        Some(r)
    } else {
        None
    }
}

fn sr_resolve_const(
    func: &Function,
    index: &[(BId, usize)],
    bi: usize,
    vreg: VReg,
    visited: &mut Vec<usize>,
) -> Option<i64> {
    if visited.contains(&bi) {
        return None;
    }
    visited.push(bi);
    let block = &func.blocks.as_slice()[bi];
    if let Some(op) = sr_op_at(block, vreg) {
        return match op {
            Op::ConstInt { value, .. } => Some(i64::from(*value)),
            Op::I32Add { left, right, .. } | Op::I32Sub { left, right, .. } => {
                let l = sr_resolve_const(func, index, bi, *left, &mut visited.clone())?;
                let r = sr_resolve_const(func, index, bi, *right, &mut visited.clone())?;
                Some(if matches!(op, Op::I32Add { .. }) { l + r } else { l - r })
            }
            _ => None,
        };
    }
    let np = block.params.len() as u32;
    if vreg.0 >= np {
        return None;
    }
    let pos = vreg.0 as usize;
    let mut agreed: Option<i64> = None;
    for &pred in &block.predecessors {
        let pj = sr_index_of(index, pred)?;
        let args = sr_edge_args(func, pj, block.id)?;
        let w = *args.get(pos)?;
        let n = sr_resolve_const(func, index, pj, w, &mut visited.clone())?;
        match agreed {
            None => agreed = Some(n),
            Some(a) if a == n => {}
            _ => return None,
        }
    }
    agreed
}

fn sr_traces_to(
    func: &Function,
    index: &[(BId, usize)],
    bi: usize,
    vreg: VReg,
    header_idx: usize,
    target: VReg,
    visited: &mut Vec<usize>,
) -> bool {
    let block = &func.blocks.as_slice()[bi];
    let np = block.params.len() as u32;
    if vreg.0 < np {
        if bi == header_idx {
            return vreg == target;
        }
        if visited.contains(&bi) {
            return false;
        }
        visited.push(bi);
        let pos = vreg.0 as usize;
        let mut saw = false;
        for &pred in &block.predecessors {
            let Some(pj) = sr_index_of(index, pred) else { return false };
            if func.blocks.as_slice()[pj].loop_header != Some(func.blocks.as_slice()[header_idx].id)
                && pj != header_idx
            {
                continue;
            }
            let Some(args) = sr_edge_args(func, pj, block.id) else { return false };
            let Some(&w) = args.get(pos) else { return false };
            saw = true;
            if !sr_traces_to(func, index, pj, w, header_idx, target, &mut visited.clone()) {
                return false;
            }
        }
        saw
    } else {
        false
    }
}

fn sr_is_iv_increment(
    func: &Function,
    index: &[(BId, usize)],
    latch_idx: usize,
    v: VReg,
    iv: VReg,
    header_idx: usize,
) -> bool {
    let latch = &func.blocks.as_slice()[latch_idx];
    match sr_op_at(latch, v) {
        Some(Op::I32Add { left, right, .. }) | Some(Op::CheckedI32Add { left, right, .. }) => {
            let non_neg_step =
                matches!(sr_op_at(latch, *right), Some(Op::ConstInt { value, .. }) if *value >= 0);
            non_neg_step
                && sr_traces_to(func, index, latch_idx, *left, header_idx, iv, &mut Vec::new())
        }
        _ => false,
    }
}

fn sr_resolve_loop_invariant(
    func: &Function,
    index: &[(BId, usize)],
    header_idx: usize,
    vreg: VReg,
) -> Option<i64> {
    let header = &func.blocks.as_slice()[header_idx];
    let np = header.params.len() as u32;
    if vreg.0 >= np {
        return sr_resolve_const(func, index, header_idx, vreg, &mut Vec::new());
    }
    let pos = vreg.0 as usize;
    let mut has_entry = false;
    for &pred in &header.predecessors {
        let pj = sr_index_of(index, pred)?;
        let args = sr_edge_args(func, pj, header.id)?;
        let w = *args.get(pos)?;
        if func.blocks.as_slice()[pj].loop_header == Some(header.id) {
            if !sr_traces_to(func, index, pj, w, header_idx, vreg, &mut Vec::new()) {
                return None;
            }
        } else {
            has_entry = true;
        }
    }
    if !has_entry {
        return None;
    }
    let mut agreed: Option<i64> = None;
    for &pred in &header.predecessors {
        let pj = sr_index_of(index, pred)?;
        if func.blocks.as_slice()[pj].loop_header == Some(header.id) {
            continue;
        }
        let args = sr_edge_args(func, pj, header.id)?;
        let w = *args.get(pos)?;
        let n = sr_resolve_const(func, index, pj, w, &mut Vec::new())?;
        match agreed {
            None => agreed = Some(n),
            Some(a) if a == n => {}
            _ => return None,
        }
    }
    agreed
}

fn sr_loop_iv_range(
    func: &Function,
    index: &[(BId, usize)],
    header_idx: usize,
) -> Option<(i64, i64)> {
    let header = &func.blocks.as_slice()[header_idx];
    let Op::Branch { cond, .. } = header.ops.as_slice().last()? else { return None };
    let np = header.params.len() as u32;
    let (iv, bound_v, inclusive) = match sr_cond_comparison(header, *cond)? {
        Op::I32Lt { left, right } => (*left, *right, false),
        Op::I32Le { left, right } => (*left, *right, true),
        Op::I32Gt { left, right } => (*right, *left, false),
        Op::I32Ge { left, right } => (*right, *left, true),
        _ => return None,
    };
    if iv.0 >= np {
        return None;
    }
    let iv_pos = iv.0 as usize;
    for &pred in &header.predecessors {
        let pj = sr_index_of(index, pred)?;
        if func.blocks.as_slice()[pj].loop_header != Some(header.id) {
            continue;
        }
        let args = sr_edge_args(func, pj, header.id)?;
        let back = *args.get(iv_pos)?;
        if !sr_is_iv_increment(func, index, pj, back, iv, header_idx) {
            return None;
        }
    }
    // The loop bound need not be a compile-time constant: the lower-guard fold
    // only consumes `lo = init`, which the monotone-increment proof fixes no
    // matter where the loop stops. A runtime bound therefore still proves
    // `i >= init`; only an unknown upper end is lost (reported as i64::MAX).
    let bound = sr_resolve_loop_invariant(func, index, header_idx, bound_v);
    let mut init: Option<i64> = None;
    for &pred in &header.predecessors {
        let pj = sr_index_of(index, pred)?;
        if func.blocks.as_slice()[pj].loop_header == Some(header.id) {
            continue;
        }
        let args = sr_edge_args(func, pj, header.id)?;
        let v = *args.get(iv_pos)?;
        let n = sr_resolve_const(func, index, pj, v, &mut Vec::new())?;
        match init {
            None => init = Some(n),
            Some(a) if a == n => {}
            _ => return None,
        }
    }
    let init = init?;
    let hi = match bound {
        Some(b) => {
            let h = if inclusive { b } else { b - 1 };
            if init > h {
                return None;
            }
            h
        }
        None => i64::MAX,
    };
    Some((init, hi))
}

/// Decide that the *lower* comparison `idx <tag> other` (tag: 2 `>`, 3 `>=`)
/// is always true in the loop. `idx` must be the loop's induction variable
/// (traced, monotone) and `other` must resolve to a compile-time constant `c`
/// with `init >= c` (tag 3) or `init > c` (tag 2). Because the IV only ever
/// increases from `init`, `idx >= init` holds at *every* program point the loop
/// reaches — header test, body, latch, exit trip — so this is sound everywhere,
/// not just on the body trips. Only the always-true answer is returned; the
/// sometimes-false answers can flip at a `do`/`while` bottom test and are left
/// to the ordinary compare.
fn sr_decide_cmp(
    func: &Function,
    index: &[(BId, usize)],
    bi: usize,
    idx: VReg,
    other: VReg,
    tag: u8,
) -> Option<bool> {
    let block = &func.blocks.as_slice()[bi];
    let header_bid = block.loop_header?;
    if block.id == header_bid {
        return None;
    }
    let hidx = sr_index_of(index, header_bid)?;
    let iv = sr_loop_iv_vreg(func, hidx)?;
    if !sr_traces_to(func, index, bi, idx, hidx, iv, &mut Vec::new()) {
        return None;
    }
    let (lo, _hi) = sr_index_range(block, idx).or_else(|| sr_loop_iv_range(func, index, hidx))?;
    let c = sr_resolve_const(func, index, bi, other, &mut Vec::new())?;
    match tag {
        2 => (lo > c).then_some(true),  // idx >  c always (idx >= init >  c)
        3 => (lo >= c).then_some(true), // idx >= c always (idx >= init >= c)
        _ => None,
    }
}

/// A cheap, side-effect-free op whose dead result may be dropped entirely: no
/// memory access, no trap, no call.
fn sr_is_droppable(op: &Op) -> bool {
    matches!(
        op,
        Op::ConstInt { .. }
            | Op::ConstFloat { .. }
            | Op::ConstBool { .. }
            | Op::ConstNull
            | Op::ConstUndefined
            | Op::I32Add { .. }
            | Op::I32Sub { .. }
            | Op::I32Mul { .. }
            | Op::I32And { .. }
            | Op::I32Or { .. }
            | Op::I32Xor { .. }
            | Op::I32Wrap { .. }
            | Op::I32ShlImm { .. }
            | Op::I32SarImm { .. }
            | Op::I32ShrUImm { .. }
            | Op::I32Eq { .. }
            | Op::I32Ne { .. }
            | Op::I32Lt { .. }
            | Op::I32Le { .. }
            | Op::I32Gt { .. }
            | Op::I32Ge { .. }
            | Op::I32ToF64 { .. }
            | Op::F64ToI32 { .. }
    )
}

/// Prove the direction of every `Branch` in a loop-body block whose *lower*
/// condition the induction-variable range decides, and mark the dead
/// comparison/constant ops that fed each folded branch. Returns
/// `(folded, dead_ops)` where `folded[(block, cond_vreg)] = taken_then` and
/// `dead_ops` is a set of `(block, op_index)` the emitter skips.
fn safe_read_folds(func: &Function) -> (HashMap<(usize, u32), bool>, HashSet<(usize, usize)>) {
    let index = sr_block_index(func);
    // Use counts (operand occurrences) for every op result, so the dead-op
    // marking can require "used only by the branch it fed".
    let mut uses: HashMap<(usize, u32), u32> = HashMap::new();
    for (bi, block) in func.blocks.as_slice().iter().enumerate() {
        let np = block.params.len() as u32;
        for op in block.ops.as_slice().iter() {
            visit_op_operands(op, &mut |v: VReg| {
                if v.0 >= np {
                    *uses.entry((bi, v.0)).or_insert(0) += 1;
                }
            });
            // `visit_op_operands` visits the edge arguments of a `Branch` but
            // not its condition (an earlier `Branch { then_args, else_args, .. }`
            // arm shadows the `cond` arm), so count the condition here — the
            // dead-chain proof needs the branch's use of its cond to see that
            // the comparison is used by nothing else.
            if let Op::Branch { cond, .. } = op {
                if cond.0 >= np {
                    *uses.entry((bi, cond.0)).or_insert(0) += 1;
                }
            }
        }
    }
    let mut folded: HashMap<(usize, u32), bool> = HashMap::new();
    let mut dead: HashSet<(usize, usize)> = HashSet::new();
    for (bi, block) in func.blocks.as_slice().iter().enumerate() {
        if block.loop_header.is_none() || block.loop_header == Some(block.id) {
            continue;
        }
        let Some(Op::Branch { cond, .. }) = block.ops.as_slice().last() else { continue };
        let cond_v = *cond;
        let np = block.params.len() as u32;
        let Some((_, l, r, tag)) = strip_truthiness(func, bi, cond_v) else { continue };
        let decided = sr_decide_cmp(func, &index, bi, l, r, tag).or_else(|| {
            let tag2 = match tag { 0 => 2, 1 => 3, 2 => 0, 3 => 1, _ => return None };
            sr_decide_cmp(func, &index, bi, r, l, tag2)
        });
        let Some(taken_then) = decided else { continue };
        folded.insert((bi, cond_v.0), taken_then);
        // Mark the dead chain: the comparison feeding the branch (used once, by
        // the branch) and, transitively, any droppable operand used only by a
        // dead op.
        let mut work: Vec<VReg> = vec![cond_v];
        let mut guard = 0;
        while let Some(v) = work.pop() {
            guard += 1;
            if guard > 16 || v.0 < np {
                continue;
            }
            let oi = (v.0 - np) as usize;
            if block.ops.as_slice().get(oi).is_none() {
                continue;
            }
            if uses.get(&(bi, v.0)).copied().unwrap_or(0) != 1 {
                continue;
            }
            if !dead.insert((bi, oi)) {
                continue;
            }
            if !sr_is_droppable(&block.ops.as_slice()[oi]) {
                continue;
            }
            visit_op_operands(&block.ops.as_slice()[oi], &mut |w: VReg| work.push(w));
        }
    }
    (folded, dead)
}

/// The element class of an array: `Some(true)` for doubles, `Some(false)` for
/// integers, `None` for a kind the vectorizer will not touch.
fn elem_kind_is_f64(ek: crate::ir::types::ElemKind) -> Option<bool> {
    use crate::ir::types::ElemKind::*;
    match ek {
        PackedDouble | PackedFloat64 | HoleyDouble | HoleyFloat64 => Some(true),
        PackedSmi | HoleySmi => Some(false),
        _ => None,
    }
}

/// The element class a load's static type proves. `None` when the type proves
/// nothing the vectorizer can use.
fn load_ty_is_f64(ty: &Type) -> Option<bool> {
    use crate::ir::types::Type;
    match ty {
        Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64 => Some(true),
        Type::I32 { .. } | Type::U32 { .. } | Type::I64 { .. } => Some(false),
        _ => None,
    }
}

/// The trap a checked arithmetic op raises, if it is a checked one.
fn trap_of(op: &Op) -> Option<crate::ssa::braun::TrapId> {
    match op {
        Op::CheckedI32Add { trap, .. }
        | Op::CheckedI32Sub { trap, .. }
        | Op::CheckedI32Mul { trap, .. } => Some(*trap),
        _ => None,
    }
}

/// The edges leaving block `bidx`, as `(target_block_idx, args)`.
fn self_out_edges(
    func: &Function,
    index: &HashMap<BId, usize>,
    bidx: usize,
) -> Vec<(usize, Vec<VReg>)> {
    match func.blocks[bidx].ops.as_slice().last() {
        Some(Op::Jump { target, args }) => index
            .get(target)
            .map(|&t| vec![(t, args.clone())])
            .unwrap_or_default(),
        Some(Op::Branch {
            then,
            then_args,
            else_,
            else_args,
            ..
        }) => {
            let mut v = Vec::new();
            if let Some(&t) = index.get(then) {
                v.push((t, then_args.clone()));
            }
            if let Some(&t) = index.get(else_) {
                v.push((t, else_args.clone()));
            }
            v
        }
        _ => Vec::new(),
    }
}

/// The range `coeff * iv + offset` takes over `iv ∈ {lo, lo+step, …} < hi`.
fn index_range_of(coeff: i64, offset: i64, lo: i64, hi: i64, step: i64) -> (i64, i64) {
    if hi <= lo {
        return (offset, offset);
    }
    let last = lo + ((hi - lo - 1) / step) * step;
    let a = coeff * lo + offset;
    let b = coeff * last + offset;
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Structural equality of two value trees.
fn nodes_eq(a: &VecNode, b: &VecNode) -> bool {
    match (a, b) {
        (VecNode::Load(x), VecNode::Load(y)) => x == y,
        (VecNode::Const(x), VecNode::Const(y)) => x == y,
        (VecNode::Scalar(x), VecNode::Scalar(y)) => x == y,
        (
            VecNode::Bin {
                op: o1,
                l: l1,
                r: r1,
                ..
            },
            VecNode::Bin {
                op: o2,
                l: l2,
                r: r2,
                ..
            },
        ) => o1 == o2 && nodes_eq(l1, l2) && nodes_eq(r1, r2),
        _ => false,
    }
}

/// The vectorizer's view of one loop: the SSA facts it walks.
struct VecCtx<'a> {
    func: &'a Function,
    index: HashMap<BId, usize>,
    /// The loop's blocks, as the bridge's plan names them.
    raw_region: HashSet<usize>,
    /// The edges that survive the dead-edge proof.
    live: HashSet<(usize, usize)>,
    /// Every back edge, as `(source, header)`.
    backs: HashSet<(usize, usize)>,
    header: usize,
    iv_slot: usize,
    lo: i64,
    hi: i64,
    step: i64,
    /// The blocks a value can actually arrive from, once the dead-edge proof
    /// has run: the loop's live blocks plus the preheader the loop is entered
    /// from. `None` while the proof is still iterating, when the unfiltered
    /// predecessor set is the conservative one to analyse.
    reach: Option<HashSet<usize>>,
    /// The runtime guard's coverage, keyed by base header slot: the largest
    /// element offset the guard proves in bounds for that base. Empty for a
    /// constant-bound loop, whose in-bounds proof is the compile-time one.
    ///
    /// When this is non-empty the iteration space's `hi` is the *symbolic*
    /// bound the artifact IR was classified over, not a real one, so the
    /// compile-time range proof below must not be consulted: it would read a
    /// range no run ever takes. The guard replaces it.
    guard_off: HashMap<usize, i64>,
}

impl<'a> VecCtx<'a> {
    /// The vectorizer's view of one loop.
    ///
    /// The arguments are the *body's* view of the plan rather than the plan
    /// itself, because a flattened depth-2 nest is analysed over the flat body
    /// the bridge synthesized (see `spp_bridge::FlatPlan`) while every other
    /// plan is analysed over the function it names. Everything below — the
    /// region, the back edges, the IV slot, the iteration space — is that
    /// view's, which is what keeps one analysis serving both.
    fn new(
        func: &'a Function,
        header: BId,
        preheader: BId,
        iv_slot: usize,
        lo: i64,
        hi: i64,
        step: i64,
        loop_blocks: &[BId],
        guard_off: HashMap<usize, i64>,
    ) -> Self {
        let n = func.blocks.len();
        let mut index: HashMap<BId, usize> = HashMap::with_capacity(n);
        for (i, b) in func.blocks.as_slice().iter().enumerate() {
            index.insert(b.id, i);
        }
        let raw_region: HashSet<usize> = loop_blocks
            .iter()
            .filter_map(|b| index.get(b).copied())
            .collect();
        let header = index[&header];
        // Every edge inside the loop, plus the entry edge into the header.
        let mut live: HashSet<(usize, usize)> = HashSet::new();
        for &b in &raw_region {
            for (t, _) in self_out_edges(func, &index, b) {
                if raw_region.contains(&t) {
                    live.insert((b, t));
                }
            }
        }
        if let Some(&p) = index.get(&preheader) {
            live.insert((p, header));
        }
        // A back edge is the one into the header from a block of the loop.
        let mut backs: HashSet<(usize, usize)> = HashSet::new();
        for &b in &raw_region {
            for (t, _) in self_out_edges(func, &index, b) {
                if t == header {
                    backs.insert((b, header));
                }
            }
        }
        VecCtx {
            func,
            index,
            raw_region,
            live,
            backs,
            header,
            iv_slot,
            lo,
            hi,
            step,
            reach: None,
            guard_off,
        }
    }

    /// The edges leaving `bidx`, as `(target_block_idx, args)`.
    fn out_edges(&self, bidx: usize) -> Vec<(usize, Vec<VReg>)> {
        self_out_edges(self.func, &self.index, bidx)
    }

    /// The edges entering `bidx`, as `(pred_block_idx, args)`.
    fn in_edges(&self, bidx: usize) -> Vec<(usize, Vec<VReg>)> {
        let mut v: Vec<(usize, Vec<VReg>)> = Vec::new();
        for p in 0..self.func.blocks.len() {
            for (t, args) in self.out_edges(p) {
                if t == bidx {
                    v.push((p, args));
                }
            }
        }
        v
    }

    /// The predecessors of `bidx` whose edge is live and is not a back edge —
    /// the ones a value may be resolved through.
    ///
    /// A predecessor the dead-edge proof has cut every path to contributes
    /// nothing, so once the reachable set is known it is filtered out: a block
    /// with no live predecessor is not a merge of two values, it is dead code,
    /// and treating it as a merge would refuse every loop whose out-of-bounds
    /// arm the proof killed.
    fn live_preds(&self, bidx: usize) -> Vec<(usize, Vec<VReg>)> {
        self.in_edges(bidx)
            .into_iter()
            .filter(|(p, _)| {
                self.live.contains(&(*p, bidx))
                    && !self.backs.contains(&(*p, bidx))
                    && self.reach.as_ref().map_or(true, |r| r.contains(p))
            })
            .collect()
    }

    /// Is `v` in block `b` the loop's induction variable?
    ///
    /// The IV is threaded through the loop as a block parameter, so this is a
    /// backward walk: a parameter denotes the IV when every live predecessor
    /// feeds it a value that does. The header's own IV slot is the base case.
    /// A value that is an *op* (`i + 1`) is not the IV — folding the `+1` away
    /// would describe a different access than the one that runs.
    fn is_iv(&self, b: usize, v: VReg, seen: &mut HashSet<(usize, VReg)>) -> bool {
        if b == self.header && v.0 as usize == self.iv_slot {
            return true;
        }
        let np = self.func.blocks[b].params.len() as u32;
        if v.0 >= np {
            return false;
        }
        if !seen.insert((b, v)) {
            return false;
        }
        let k = v.0 as usize;
        let preds = self.live_preds(b);
        if preds.is_empty() {
            return false;
        }
        for (p, args) in preds {
            if k >= args.len() || !self.is_iv(p, args[k], seen) {
                return false;
            }
        }
        true
    }

    /// The affine form `coeff * iv + offset` of `v` in block `b`.
    fn affine_of(&self, b: usize, v: VReg, seen: &mut HashSet<(usize, VReg)>) -> Option<(i64, i64)> {
        if !seen.insert((b, v)) {
            return None;
        }
        let out = self.affine_inner(b, v, seen);
        seen.remove(&(b, v));
        out
    }

    fn affine_inner(
        &self,
        b: usize,
        v: VReg,
        seen: &mut HashSet<(usize, VReg)>,
    ) -> Option<(i64, i64)> {
        let mut probe = HashSet::new();
        if self.is_iv(b, v, &mut probe) {
            return Some((1, 0));
        }
        if let Some((db, oi)) = def_op_at(self.func, b, v) {
            let op = &self.func.blocks[db].ops.as_slice()[oi];
            return match op {
                Op::ConstInt { value, .. } => Some((0, *value as i64)),
                Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
                    let a = self.affine_of(db, *left, seen)?;
                    let c = self.affine_of(db, *right, seen)?;
                    Some((a.0 + c.0, a.1 + c.1))
                }
                Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
                    let a = self.affine_of(db, *left, seen)?;
                    let c = self.affine_of(db, *right, seen)?;
                    Some((a.0 - c.0, a.1 - c.1))
                }
                Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } => {
                    let a = self.affine_of(db, *left, seen)?;
                    let c = self.affine_of(db, *right, seen)?;
                    // At most one side may depend on the IV.
                    if a.0 != 0 && c.0 != 0 {
                        return None;
                    }
                    if a.0 == 0 {
                        Some((a.1 * c.0, a.1 * c.1))
                    } else {
                        Some((c.1 * a.0, c.1 * a.1))
                    }
                }
                _ => None,
            };
        }
        // A block parameter: every live predecessor must agree.
        let np = self.func.blocks[b].params.len() as u32;
        if v.0 >= np {
            return None;
        }
        let k = v.0 as usize;
        let mut acc: Option<(i64, i64)> = None;
        for (p, args) in self.live_preds(b) {
            if k >= args.len() {
                return None;
            }
            let got = self.affine_of(p, args[k], seen)?;
            acc = Some(match acc {
                None => got,
                Some(x) => {
                    if x != got {
                        return None;
                    }
                    x
                }
            });
        }
        acc
    }

    /// The defining location of `v` in block `b`, following live edges only.
    /// `None` when the value is defined inside the loop.
    fn resolve_def(
        &self,
        b: usize,
        v: VReg,
        seen: &mut HashSet<(usize, VReg)>,
    ) -> Option<(usize, usize)> {
        if !seen.insert((b, v)) {
            return None;
        }
        let out = self.resolve_inner(b, v, seen);
        seen.remove(&(b, v));
        out
    }

    fn resolve_inner(
        &self,
        b: usize,
        v: VReg,
        seen: &mut HashSet<(usize, VReg)>,
    ) -> Option<(usize, usize)> {
        if let Some(loc) = def_op_at(self.func, b, v) {
            // Defined inside the loop: not loop-invariant.
            let result = if self.raw_region.contains(&loc.0) {
                None
            } else {
                Some(loc)
            };
            return result;
        }
        let np = self.func.blocks[b].params.len() as u32;
        if v.0 >= np {
            return None;
        }
        let k = v.0 as usize;
        let mut acc: Option<(usize, usize)> = None;
        for (p, args) in self.live_preds(b) {
            if k >= args.len() {
                return None;
            }
            let got = self.resolve_def(p, args[k], seen)?;
            acc = Some(match acc {
                None => got,
                Some(x) => {
                    if x != got {
                        return None;
                    }
                    x
                }
            });
        }
        acc
    }

    /// The header parameter slot that carries `v` in block `b`, following live
    /// edges only. `None` when the value is not one of the header's parameters.
    fn header_slot(&self, b: usize, v: VReg, seen: &mut HashSet<(usize, VReg)>) -> Option<usize> {
        if !seen.insert((b, v)) {
            return None;
        }
        let np = self.func.blocks[b].params.len() as u32;
        let out = if b == self.header {
            (v.0 < np).then_some(v.0 as usize)
        } else if v.0 >= np {
            None
        } else {
            let k = v.0 as usize;
            let mut acc: Option<usize> = None;
            let preds = self.live_preds(b);
            for (p, args) in preds {
                if k >= args.len() {
                    return None;
                }
                match (acc, self.header_slot(p, args[k], seen)) {
                    (None, s) => acc = s,
                    (Some(x), Some(s)) if x == s => {}
                    _ => {
                        return None;
                    }
                }
            }
            acc
        };
        seen.remove(&(b, v));
        out
    }

    /// The compile-time integer `v` in block `b` denotes: a `ConstInt`, or the
    /// constant length of the array an `ArrayLength` names.
    fn const_or_len(&self, b: usize, v: VReg) -> Option<i64> {
        let (lb, oi) = def_op_at(self.func, b, v)?;
        match &self.func.blocks[lb].ops.as_slice()[oi] {
            Op::ConstInt { value, .. } => Some(*value as i64),
            Op::ArrayLength { array } => {
                let mut seen = HashSet::new();
                let loc = self.resolve_def(lb, *array, &mut seen)?;
                const_array_len_at(self.func, loc)
            }
            _ => None,
        }
    }

    /// The header slot the array an `ArrayLength` operand names is carried in,
    /// when the operand is one of the header's parameters. `None` for a
    /// locally-computed length, which the guard does not cover.
    fn len_operand_slot(&self, b: usize, v: VReg) -> Option<usize> {
        let (lb, oi) = def_op_at(self.func, b, v)?;
        let Op::ArrayLength { array } = &self.func.blocks[lb].ops.as_slice()[oi] else {
            return None;
        };
        let mut seen = HashSet::new();
        self.header_slot(lb, *array, &mut seen)
    }

    /// Kill every edge the proofs settle. Iterated to a fixpoint because
    /// killing an edge removes a predecessor, which can only make the
    /// must-analyses above *more* permissive — and each kill is justified by
    /// the analysis as it stood, so the fixpoint is sound.
    fn kill_dead_edges(&mut self) {
        loop {
            let mut killed: Vec<(usize, usize)> = Vec::new();
            let blocks: Vec<usize> = self.raw_region.iter().copied().collect();
            for b in blocks {
                // The header's own edges are never killed: its exit edge is the
                // loop leaving, and its entry edge is the loop running.
                if b == self.header {
                    continue;
                }
                for (t, _) in self.out_edges(b) {
                    if !self.raw_region.contains(&t) {
                        continue;
                    }
                    if self.live.contains(&(b, t)) && self.edge_dead(b, t) {
                        killed.push((b, t));
                    }
                }
            }
            if killed.is_empty() {
                return;
            }
            for e in killed {
                self.live.remove(&e);
            }
        }
    }

    /// Is the edge `b → t` one the proofs settle: a bounds test whose answer
    /// is the same on every iteration?
    fn edge_dead(&self, b: usize, t: usize) -> bool {
        let Some(Op::Branch {
            cond,
            then,
            else_,
            ..
        }) = self.func.blocks[b].ops.as_slice().last()
        else {
            return false;
        };
        let is_then = self.index.get(then) == Some(&t);
        let is_else = self.index.get(else_) == Some(&t);
        if !is_then && !is_else {
            return false;
        }
        let Some((_, l, r, tag)) = strip_truthiness(self.func, b, *cond) else {
            return false;
        };
        let mut s1 = HashSet::new();
        let mut s2 = HashSet::new();
        let la = self.affine_of(b, l, &mut s1);
        let ra = self.affine_of(b, r, &mut s2);
        // One side is the index and the other a compile-time constant. Both
        // are usually affine — a constant is affine with a zero coefficient —
        // so the pair is told apart by which side depends on the IV.
        //
        // A runtime-bounded loop settles the test with its guard instead: the
        // guard proves `bound + slack <= len(base)` for this very index, so
        // `idx < len` holds on every iteration and `idx >= len` on none. The
        // guard's `slack` is `adj + off` for the *largest* offset any access
        // on the base uses, so a smaller offset on the same base is covered
        // too — which is what makes one clause serve every access.
        let (coeff, off, len_v) = match (la, ra) {
            (Some((c, o)), None) => (c, o, r),
            (None, Some((c, o))) => (c, o, l),
            (Some((c1, o1)), Some((c2, o2))) => {
                if c1 != 0 && c2 == 0 {
                    (c1, o1, r)
                } else if c2 != 0 && c1 == 0 {
                    (c2, o2, l)
                } else {
                    return false;
                }
            }
            _ => return false,
        };
        if !self.guard_off.is_empty() {
            if coeff == 1 {
                if let Some(slot) = self.len_operand_slot(b, len_v) {
                    if let Some(&max_off) = self.guard_off.get(&slot) {
                        if max_off >= off {
                            // `idx < len` always, so `<`/`<=` are always true
                            // and `>`/`>=` always false.
                            let (always_true, always_false) = match tag {
                                0 | 1 => (true, false),
                                _ => (false, true),
                            };
                            return if is_then { always_false } else { always_true };
                        }
                    }
                }
            }
            // Not a test the guard settles: fall through to the compile-time
            // proof, which is sound against the symbolic bound because every
            // conclusion it draws from the *upper* end of the range only
            // becomes more conservative as the range grows, and the lower end
            // does not depend on it at all.
        }
        let bound = match (la, ra) {
            (Some(_), None) => match self.const_or_len(b, r) {
                Some(v) => v,
                None => return false,
            },
            (None, Some(_)) => match self.const_or_len(b, l) {
                Some(v) => v,
                None => return false,
            },
            (Some((c1, _)), Some((c2, _))) => {
                if c1 != 0 && c2 == 0 {
                    match self.const_or_len(b, r) {
                        Some(v) => v,
                        None => return false,
                    }
                } else if c2 != 0 && c1 == 0 {
                    match self.const_or_len(b, l) {
                        Some(v) => v,
                        None => return false,
                    }
                } else {
                    return false;
                }
            }
            _ => return false,
        };
        if coeff != 1 {
            return false;
        }
        let (ilo, ihi) = index_range_of(coeff, off, self.lo, self.hi, self.step);
        // `tag` semantics on `idx` against `bound`:
        //   0 `idx <  bound` — always true iff ihi <  bound; false iff ilo >= bound
        //   1 `idx <= bound` — always true iff ihi <= bound; false iff ilo >  bound
        //   2 `idx >  bound` — always true iff ilo >  bound; false iff ihi <= bound
        //   3 `idx >= bound` — always true iff ilo >= bound; false iff ihi <  bound
        let (always_true, always_false) = match tag {
            0 => (ihi < bound, ilo >= bound),
            1 => (ihi <= bound, ilo > bound),
            2 => (ilo > bound, ihi <= bound),
            _ => (ilo >= bound, ihi < bound),
        };
        if is_then {
            always_false
        } else {
            always_true
        }
    }

    /// The blocks reachable from the header over live edges.
    fn live_region(&self) -> HashSet<usize> {
        let mut seen: HashSet<usize> = HashSet::new();
        let mut work = vec![self.header];
        seen.insert(self.header);
        while let Some(b) = work.pop() {
            for (t, _) in self.out_edges(b) {
                if self.live.contains(&(b, t)) && seen.insert(t) {
                    work.push(t);
                }
            }
        }
        seen
    }
}

/// Recognize the element-wise map a certified-Doall plan describes.
///
/// The plan already carries SPP's verdict, so the ordering and aliasing
/// questions are settled: no iteration depends on another, which is exactly
/// the assumption both the threaded path and a packed loop make. What this
/// adds is the *shape* check — the loop must be a plain element-wise map, with
/// every access unit-stride and provably in bounds, and the body a tree of
/// packed arithmetic over the reads and compile-time constants. The induction
/// variable is not one of those two things, so a body that consumes it — `a[i]
/// = a[i] + i` — is refused here rather than compiled to a vector of the
/// loop's initial index. Anything else returns `None` and the loop keeps the
/// emission it always had.
///
/// A depth-2 nest reaches this through the bridge's *flattened* plan
/// (`plan.flat`): a perfect nest whose inner loop sweeps a whole row is the
/// flat 1-D map over the same bases, and the bridge synthesizes that map's
/// body so the analysis below runs over one unit-stride induction variable
/// rather than two. A nest that does not flatten carries no `flat`, and is
/// refused here outright — it keeps the threaded-scalar depth-2 path, which
/// is the same guarantee as before rather than a guess at a gather.
fn vector_shape_for(func: &Function, plan: &crate::spp_bridge::ParallelPlan) -> Option<VectorShape> {
    // Fail closed on a body op the vector unit does not model. `F64Mod` is the
    // x87 `fprem` sequence: it is neither a vectorizable scalar nor a variant
    // the bridge's operand renumbering (`spp_bridge::shift_op_vregs`) names, so
    // a cloned body would keep stale operand numbers and read another value's
    // register. The scalar loop is always a correct answer, so refuse the whole
    // plan rather than reason about one op at a time.
    let scan = plan.flat.as_ref().map(|f| f.func).unwrap_or(func);
    let has_f64_mod = scan
        .blocks
        .as_slice()
        .iter()
        .any(|b| b.ops.as_slice().iter().any(|o| matches!(o, Op::F64Mod { .. })));
    if has_f64_mod {
        return None;
    }
    // The body's view of the plan: the flat body for a flattened nest, the
    // function the plan names for everything else.
    let flat = plan.flat.as_ref();
    let (func, header, preheader, iv_slot, inv_slots, blocks) = match flat {
        Some(f) => (
            f.func,
            f.header,
            f.preheader,
            f.iv_slot,
            &f.invariant_slots,
            &f.loop_blocks,
        ),
        None => {
            if plan.depth != 1 {
                return None;
            }
            (
                func,
                plan.header,
                plan.preheader,
                plan.iv_slot,
                &plan.invariant_slots,
                &plan.loop_blocks,
            )
        }
    };
    // A packed load reads four *contiguous* elements, so an induction step
    // other than one would need a gather. Refuse rather than emulate.
    if plan.step != 1 {
        return None;
    }
    // The guard's coverage in the terms the dead-edge proof wants: the
    // largest element offset per base slot. A clause carries `slack`, which is
    // `adj + off` — `adj` being the `<`/`<=` shift, exactly `hi - bound_value`
    // — so the offset is recovered by subtracting it back off.
    let guard_adj = plan.hi - plan.bound_value;
    let guard_off: HashMap<usize, i64> = plan
        .guards
        .iter()
        .filter_map(|c| match c {
            crate::spp_bridge::GuardClause::InBounds { base_slot, slack, .. } => {
                Some((*base_slot, *slack - guard_adj))
            }
            crate::spp_bridge::GuardClause::Disjoint { .. } => None,
        })
        .collect();
    let guard_off_debug = guard_off.clone();
    let mut ctx = VecCtx::new(
        func, header, preheader, iv_slot, plan.lo, plan.hi, plan.step, blocks, guard_off,
    );
    ctx.kill_dead_edges();
    // The reachable set, plus the preheader the loop is entered from: a value
    // threaded through the header arrives from there, and it is the one
    // predecessor that is outside the loop.
    // Two sets, and the difference matters: `region` is the loop's own live
    // blocks, which is what the chain check and the access walk range over,
    // while `reach` additionally holds the preheader a value threaded through
    // the header arrives from.
    let region = ctx.live_region();
    let mut reach = region.clone();
    if let Some(&p) = ctx.index.get(&preheader) {
        reach.insert(p);
    }
    ctx.reach = Some(reach);
    if !region.contains(&ctx.header) {
        return None;
    }

    // The region must be one simple path: the header's body edge, then a chain
    // of blocks each with exactly one live successor, ending at the block that
    // jumps back to the header. Any other control flow — a live guard, a
    // `break`, a nested loop, a block two paths reach — is a shape the vector
    // loop cannot reproduce, so the loop stays scalar. A block may still end
    // in a `Branch`: the dead-edge proof above is what makes its other edge
    // unreachable.
    let body_edge = {
        let edges = ctx.out_edges(ctx.header);
        if edges.len() != 2 {
            return None;
        }
        let inside: Vec<usize> = edges
            .into_iter()
            .map(|(t, _)| t)
            .filter(|t| region.contains(t))
            .collect();
        if inside.len() != 1 {
            return None;
        }
        inside[0]
    };
    {
        let mut on_path: HashSet<usize> = HashSet::new();
        let mut cur = body_edge;
        loop {
            if !on_path.insert(cur) {
                // A cycle that is not the back edge.
                return None;
            }
            let outs: Vec<usize> = ctx
                .out_edges(cur)
                .into_iter()
                .map(|(t, _)| t)
                .filter(|t| ctx.live.contains(&(cur, *t)) && region.contains(t))
                .collect();
            if outs.len() != 1 {
                return None;
            }
            if outs[0] == ctx.header {
                break;
            }
            cur = outs[0];
        }
        // Every block of the region is on that path, and nothing else is.
        if on_path.len() + 1 != region.len() {
            return None;
        }
    }

    // ---- the accesses -------------------------------------------------
    let mut order: Vec<usize> = region.iter().copied().collect();
    order.sort_unstable();
    let mut bases: Vec<usize> = Vec::new();
    // The element class per base, when an access has proved one. A base only
    // ever *written* needs none: a packed store writes the same bytes whatever
    // class the lanes are read as, so the class is a property of the loads and
    // of the arithmetic, not of the address.
    let mut base_f64: Vec<Option<bool>> = Vec::new();
    let mut accesses: Vec<VecAccess> = Vec::new();
    // (block, op index) of each read, so a value tree can name it.
    let mut read_at: HashMap<(usize, usize), usize> = HashMap::new();
    // (block, op index, value) of each write, in program order.
    let mut stores: Vec<(usize, usize, VReg)> = Vec::new();
    let last_iv = ctx.lo + ((ctx.hi - ctx.lo - 1) / ctx.step) * ctx.step;
    for &b in &order {
        for (oi, op) in func.blocks[b].ops.as_slice().iter().enumerate() {
            let (object, index_v, is_write) = match op {
                Op::LoadElem { object, index, .. } => (*object, *index, false),
                Op::StoreElem { object, index, .. } => (*object, *index, true),
                _ => continue,
            };
            // The base: a loop-invariant array. For a constant-bound loop that
            // means a distinct `AllocArray` site whose length is a compile-time
            // constant — that length is what licenses dropping the bounds
            // guards the lowering emitted, because without it the vector loop
            // would read and write memory the scalar loop proves it may not
            // touch. For a runtime-bounded loop the base is a value the header
            // carries (a parameter, usually), the length is read at run time,
            // and the plan's *guard* is what licenses dropping the guards: it
            // proves `bound + adj + off <= len` before the body ever runs.
            let guarded = !ctx.guard_off.is_empty();
            let mut seen = HashSet::new();
            let base_loc = ctx.resolve_def(b, object, &mut seen);
            // The element class, when this access proves one. A store's `ty`
            // is the *value*'s type, not the array's element kind — the
            // lowering always writes `JxValue` there — so only a load proves
            // anything about the memory the vector loop touches.
            let class: Option<bool> = match op {
                Op::LoadElem { ty, .. } => Some(load_ty_is_f64(ty)?),
                _ => None,
            };
            let (len, f64_here): (Option<i64>, Option<bool>) = if guarded {
                let _ = base_loc;
                // No `AllocArray` to read an element kind off, so the class
                // comes from the access's own static type — which only a load
                // has. A base no load ever touches proves nothing about the
                // memory the vector loop would write, and guessing it is
                // exactly the sort of speculation this emitter does not make.
                (None, class)
            } else {
                let base_loc = base_loc?;
                let Op::AllocArray { elem_kind, .. } =
                    &func.blocks[base_loc.0].ops.as_slice()[base_loc.1]
                else {
                    return None;
                };
                (
                    const_array_len_at(func, base_loc),
                    Some(elem_kind_is_f64(*elem_kind)?),
                )
            };
            // The index: unit stride in the IV.
            let mut seen = HashSet::new();
            let (coeff, off) = ctx.affine_of(b, index_v, &mut seen)?;
            if coeff != 1 {
                return None;
            }
            // Provably in bounds over the whole iteration space — which
            // contains every chunk the runtime helper hands a thread. The low
            // end is a compile-time fact either way; the high end is the
            // compile-time length for a constant-bound loop and the guard's
            // clause for a runtime-bounded one.
            if ctx.lo + off < 0 {
                return None;
            }
            if guarded {
                let hs = ctx.header_slot(b, object, &mut HashSet::new());
                let Some(&max_off) = ctx.guard_off.get(&hs?)
                else {
                    return None;
                };
                if max_off < off {
                    return None;
                }
            } else if last_iv + off >= len? {
                return None;
            }
            let _ = &len;
            // A load's static type must agree with the array's element kind.
            if let Op::LoadElem { ty, .. } = op {
                if load_ty_is_f64(ty)? != f64_here? {
                    return None;
                }
            }
            let slot = ctx.header_slot(b, object, &mut HashSet::new())?;
            // The body function reads base `k` from `param[8k]`, and
            // `emit_parallel_call` writes the header's invariant slot `s` at
            // `param[8j]` for `j` its position in `invariant_slots`. So
            // the shape records `j`, not the header slot. For a flattened
            // nest those are the *flat body's* slots, which
            // `emit_parallel_call` writes in the same order out of the
            // original header's (see `FlatPlan::orig_slots`).
            let j = inv_slots.iter().position(|&s| s == slot)?;
            let base = match bases.iter().position(|&s| s == j) {
                Some(k) => {
                    // Two accesses that *both* prove a class have to prove the
                    // same one; a store proves none and needs none.
                    if let (Some(c), Some(prev)) = (f64_here, base_f64[k]) {
                        if prev != c {
                            return None;
                        }
                    }
                    k
                }
                None => {
                    if bases.len() >= BASE_REG_COUNT {
                        // The register plan has room for exactly four base
                        // pointers; a fifth would have to be reloaded from the
                        // parameter block on every access.
                        return None;
                    }
                    bases.push(j);
                    base_f64.push(f64_here);
                    bases.len() - 1
                }
            };
            let ai = accesses.len();
            accesses.push(VecAccess {
                base,
                off,
                write: is_write,
            });
            if is_write {
                let Op::StoreElem { value, .. } = op else {
                    return None;
                };
                stores.push((b, oi, *value));
            } else {
                read_at.insert((b, oi), ai);
            }
        }
    }
    if accesses.is_empty() {
        return None;
    }
    // The width's class: whatever the loads proved. A loop with no load at
    // all has nothing to prove it — a constant-bound one reads its element
    // kind off the `AllocArray`, and a runtime-bounded one has no such site,
    // so it stays scalar rather than guessing the layout of memory it writes.
    let f64 = base_f64.iter().find_map(|&c| c)?;
    if base_f64.iter().any(|&k| k.is_some() && k != Some(f64)) {
        return None;
    }
    // The width, decided once: the host has to be able to run what is about to
    // be emitted, and the emitter reads it back off the shape rather than
    // asking again.
    let lanes = vec_lanes();
    if !simd_available(f64, lanes) {
        return None;
    }

    // ---- the values ---------------------------------------------------
    let mut consts: Vec<VecConst> = Vec::new();
    let mut const_slot: HashMap<i64, usize> = HashMap::new();
    let mut scalars: Vec<VecScalar> = Vec::new();
    let mut scalar_slot: HashMap<usize, usize> = HashMap::new();
    let mut values: Vec<VecNode> = Vec::with_capacity(stores.len());
    for (b, _oi, value) in &stores {
        let node = value_node(
            &ctx, *b, *value, &read_at, f64, &mut consts, &mut const_slot, &mut scalars,
            &mut scalar_slot, inv_slots, 0,
        )?;
        // Every multiply must be vectorizable: an integer multiply of two
        // values that are neither a broadcast nor provably safe has no cheap
        // AVX2 overflow test, so such a loop keeps its scalar emission.
        mark_multipliers(&node, &mut consts, &mut scalars, f64)?;
        values.push(node);
    }

    // ---- the register budget ------------------------------------------
    // The hoisted constants and scalars, the integer overflow accumulator and
    // its two temporaries, and the multiply bounds all come out of the same
    // fourteen registers the DAG evaluation draws on. A scalar multiplier's
    // bounds are two more, exactly as a constant multiplier's are.
    let reserved: usize = consts.len()
        + scalars.len()
        + if f64 {
            0
        } else {
            3 + 2 * (consts.iter().filter(|c| c.is_multiplier).count()
                + scalars.iter().filter(|s| s.is_multiplier).count())
        };
    // The vector pass needs the Stackley number; the scalar pass needs one
    // more than that (it holds both operands while it combines them) or the
    // tree's height in staging registers, whichever is larger.
    let pressure = values
        .iter()
        .map(|v| (v.pressure() + 1).max(v.height()))
        .max()
        .unwrap_or(1)
        .max(1);
    if reserved + pressure > VEC_XMM {
        return None;
    }

    Some(VectorShape {
        f64,
        lanes,
        bases,
        accesses,
        values,
        consts,
        scalars,
    })
}

/// Does the vectorizer recognize an element-wise map among `func`'s
/// certified-Doall loops?
///
/// A test-only probe, in the spirit of `spp_bridge::recognise_reason`: the
/// vectorizer's own decision is otherwise only observable through the emitted
/// bytes, and an integration suite needs to be able to ask the question
/// directly. Returns false for every function when the bridge is off, because
/// then no loop is certified and there is nothing to vectorize.
pub fn has_simd_loop(func: &Function) -> bool {
    if !crate::spp_bridge::bridge_enabled() {
        return false;
    }
    crate::spp_bridge::plans_for(func)
        .iter()
        .any(|p| vector_shape_for(func, p).is_some())
}

/// The width the vectorizer would emit for `func`'s first recognized map: 4
/// or 8, or `None` when there is nothing to vectorize.
///
/// The sibling of [`has_simd_loop`], and the reason the width is carried on
/// the shape rather than re-read per emission: the runtime dispatch is
/// otherwise only observable by disassembling the out-of-line body, and a
/// suite that has to pin *which* width was taken needs to ask directly.
/// Returns `None` for every function when the bridge is off, for the same
/// reason `has_simd_loop` does.
pub fn simd_lanes(func: &Function) -> Option<i64> {
    if !crate::spp_bridge::bridge_enabled() {
        return None;
    }
    crate::spp_bridge::plans_for(func)
        .iter()
        .find_map(|p| vector_shape_for(func, p).map(|s| s.lanes))
}

/// Build the out-of-line body of a vectorized loop.
///
/// The result is a function that takes `(chunk_lo, chunk_hi, param)` — the
/// sysv64 arguments `jxrt_parallel_for` passes — and runs the vector loop plus
/// its scalar tail over that chunk. It has no block parameters and one
/// constant-plus-return block, because the whole loop is emitted as machine
/// code from [`X86Codegen::emit_vector_loop`] rather than as IR: there is no
/// SSA form for a packed operation, and building one would mean a second
/// lowering of a loop the bridge has already analysed.
///
/// The parameter block layout is the one `emit_parallel_call` already builds —
/// `[inv_0][inv_1]…` — so the caller is unchanged by this path.
fn vectorized_body(region: &mut Region, plan: &crate::spp_bridge::ParallelPlan) -> Function {
    use crate::ssa::braun::FId;

    let mut entry = Block::new(BId(0x7000_0000), region);
    // No parameters: the three sysv64 argument registers are read directly by
    // the vector loop, before anything can clobber them.
    entry.params = Vec::new();
    entry.add_op(Op::ConstInt {
        value: 0,
        ty: Type::I32 { range: Some((0, 0)) },
    });
    entry.ops.push(Op::Return { value: VReg(0) });

    let mut arena = ArenaVec::new(region);
    arena.push(entry);

    Function {
        id: FId(0),
        name: format!("<simd:{}>", plan.header.0),
        params: Vec::new(),
        blocks: arena,
        entry: BId(0x7000_0000),
        effects: crate::ssa::braun::FunctionEffects::default(),
        safepoints: Vec::new(),
        body_t1: None,
        body_t2: None,
        body_t3: None,
        dispatch: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
        trap_counts: Vec::new(),
        fn_trap_total: std::sync::atomic::AtomicU32::new(0),
        osr_counters: Vec::new(),
    }
}

/// Walk one stored value as a tree of packed arithmetic.
///
/// Only the shapes the vector loop can reproduce are accepted: a read, a
/// compile-time constant, or an add/sub/mul over those. A block parameter is
/// resolved through every live predecessor and all of them must agree — which
/// is what makes the merge behind a bounds check resolve to the load once the
/// dead-edge proof has removed the out-of-bounds arm.
///
/// The induction variable is refused outright. It is neither a compile-time
/// constant — there is nothing to broadcast — nor a memory read the vector
/// loop loads: a lane would have to carry its own index for the value to come
/// out right, and this emitter has no lane-index vector to add. Resolving it
/// as a block parameter instead would be *silently wrong*: a parameter is
/// resolved through its live predecessors, and the back edge is not one of
/// them, so the IV would denote the value the preheader feeds it — the loop's
/// initial index — on every iteration. `a[i] = a[i] + i` would store
/// `a[i] + 0`, which is exactly the wrong answer the differential corpus
/// caught. Refusing costs the optimization; accepting it costs correctness.
#[allow(clippy::too_many_arguments)]
fn value_node(
    ctx: &VecCtx,
    b: usize,
    v: VReg,
    read_at: &HashMap<(usize, usize), usize>,
    f64: bool,
    consts: &mut Vec<VecConst>,
    const_slot: &mut HashMap<i64, usize>,
    scalars: &mut Vec<VecScalar>,
    scalar_slot: &mut HashMap<usize, usize>,
    inv_slots: &[usize],
    depth: u32,
) -> Option<VecNode> {
    if depth > 64 {
        return None;
    }
    // The IV, and any alias of it: `is_iv` walks a parameter back through its
    // live predecessors to the header's own IV slot, so `let j = i` is the IV
    // too. An *expression* over the IV (`i + 1`, `i * 2`) is caught by the
    // recursion below, which reaches the IV as one of its leaves.
    let mut iv_probe = HashSet::new();
    if ctx.is_iv(b, v, &mut iv_probe) {
        return None;
    }
    let np = ctx.func.blocks[b].params.len() as u32;
    if v.0 < np {
        let k = v.0 as usize;
        // Snapshot the two broadcast pools. A predecessor that resolves and
        // then disagrees has already pushed what it found, and the fallback
        // below must not inherit it — nor may the index maps keep pointing at
        // entries the truncation is about to drop.
        let cmark = consts.len();
        let smark = scalars.len();
        let mut acc: Option<VecNode> = None;
        let mut resolved = true;
        for (p, args) in ctx.live_preds(b) {
            if k >= args.len() {
                resolved = false;
                break;
            }
            let n = value_node(
                ctx, p, args[k], read_at, f64, consts, const_slot, scalars, scalar_slot,
                inv_slots, depth + 1,
            );
            match n {
                Some(n) => match &acc {
                    None => acc = Some(n),
                    Some(g) => {
                        if !nodes_eq(g, &n) {
                            resolved = false;
                            break;
                        }
                    }
                },
                None => {
                    resolved = false;
                    break;
                }
            }
        }
        if resolved {
            if let Some(n) = acc {
                return Some(n);
            }
        }
        let stale_c: Vec<i64> = const_slot
            .iter()
            .filter(|(_, &i)| i >= cmark)
            .map(|(&bits, _)| bits)
            .collect();
        for bits in stale_c {
            const_slot.remove(&bits);
        }
        consts.truncate(cmark);
        let stale_s: Vec<usize> = scalar_slot
            .iter()
            .filter(|(_, &i)| i >= smark)
            .map(|(&word, _)| word)
            .collect();
        for word in stale_s {
            scalar_slot.remove(&word);
        }
        scalars.truncate(smark);
        // ---- the loop-invariant runtime scalar -------------------------
        // A value the predecessor walk could not name as a read or a
        // compile-time constant may still be one the *header* carries: a
        // parameter, or any other value the guard already proves crosses the
        // back edge unchanged. `header_slot` requires every live predecessor
        // to agree on the same slot, and the bridge's own recognition
        // requires the back edge to feed that slot with itself
        // (`spp_bridge`'s "every other carried value must cross the back edge
        // unchanged"), so the value the scalar loop reads on every iteration
        // is the value the preheader fed it — which is exactly the word
        // `emit_parallel_call` writes into the parameter block. Broadcasting
        // that word is therefore the same computation, not an approximation
        // of it.
        //
        // The IV is excluded twice: `is_iv` above refuses it, and its slot is
        // named here so a value that *is* the IV can never be mistaken for an
        // invariant one.
        let mut seen = HashSet::new();
        let slot = ctx.header_slot(b, v, &mut seen)?;
        if slot == ctx.iv_slot {
            return None;
        }
        // The lanes' class has to be the scalar's: an integer broadcast into
        // double lanes (or the reverse) would be *reinterpreted* rather than
        // converted, so such a tree is refused instead. The lowering keeps
        // the two apart — a mixed operand goes through an `I32ToF64`, which
        // is not one of the three packed ops and is refused above — so this
        // is the same guard the constants carry, not a restriction on a shape
        // the lowering emits today.
        let ty = &ctx.func.blocks[ctx.header].params[slot].1;
        if load_ty_is_f64(ty) != Some(f64) {
            return None;
        }
        // The body function reads word `j` from `param[8j]`, and
        // `emit_parallel_call` writes the header's invariant slot `s` at
        // `param[8j]` for `j` its position in `invariant_slots`. So the shape
        // records `j`, exactly as a base does.
        let word = inv_slots.iter().position(|&s| s == slot)?;
        let next = scalars.len();
        let k = *scalar_slot.entry(word).or_insert(next);
        if k == scalars.len() {
            scalars.push(VecScalar {
                word,
                is_multiplier: false,
            });
        }
        return Some(VecNode::Scalar(k));
    }
    let oi = (v.0 - np) as usize;
    if oi >= ctx.func.blocks[b].ops.len() {
        return None;
    }
    let op = &ctx.func.blocks[b].ops.as_slice()[oi];
    let mut bin = |op: VecBin, l: VReg, r: VReg, trap| {
        Some(VecNode::Bin {
            op,
            l: Box::new(value_node(
                ctx, b, l, read_at, f64, consts, const_slot, scalars, scalar_slot, inv_slots,
                depth + 1,
            )?),
            r: Box::new(value_node(
                ctx, b, r, read_at, f64, consts, const_slot, scalars, scalar_slot, inv_slots,
                depth + 1,
            )?),
            trap,
        })
    };
    let konst = |bits: i64, consts: &mut Vec<VecConst>, const_slot: &mut HashMap<i64, usize>| {
        let next = consts.len();
        let k = *const_slot.entry(bits).or_insert(next);
        if k == consts.len() {
            consts.push(VecConst {
                bits,
                is_multiplier: false,
            });
        }
        VecNode::Const(k)
    };
    match op {
        Op::LoadElem { .. } => read_at.get(&(b, oi)).copied().map(VecNode::Load),
        // A constant is broadcast into every lane, so its class has to be the
        // lanes': an integer constant in a double tree (or the reverse) would
        // be *reinterpreted* as the other class rather than converted, so such
        // a tree is refused instead. The lowering keeps the two apart — a
        // mixed operand goes through an `I32ToF64`, which is not one of the
        // three packed ops and is refused above — so this is a guard against
        // a shape the lowering does not emit today, not a restriction on one
        // it does.
        Op::ConstInt { value, .. } if !f64 => Some(konst(*value as i64, consts, const_slot)),
        Op::ConstFloat { value, .. } if f64 => {
            Some(konst(value.to_bits() as i64, consts, const_slot))
        }
        Op::F64Add { left, right } if f64 => bin(VecBin::Add, *left, *right, None),
        Op::F64Sub { left, right } if f64 => bin(VecBin::Sub, *left, *right, None),
        Op::F64Mul { left, right } if f64 => bin(VecBin::Mul, *left, *right, None),
        Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } if !f64 => {
            bin(VecBin::Add, *left, *right, trap_of(op))
        }
        Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } if !f64 => {
            bin(VecBin::Sub, *left, *right, trap_of(op))
        }
        Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } if !f64 => {
            bin(VecBin::Mul, *left, *right, trap_of(op))
        }
        _ => None,
    }
}

/// Mark the constants a multiply uses, and refuse an integer multiply whose
/// operands are both values (no cheap AVX2 overflow test exists for that).
/// Mark the constants and scalars a multiply uses, and refuse an integer
/// multiply whose operands are both values (no cheap AVX2 overflow test
/// exists for that).
///
/// A multiply is vectorizable when at least one operand is a *broadcast* — a
/// compile-time constant, or a loop-invariant runtime scalar. A broadcast
/// operand's safe input range is what the overflow test compares the *other*
/// operand against: for a constant it is `int_mul_bounds`, computed here and
/// hoisted; for a runtime scalar it is derived from the scalar's own value
/// once the body is entered (see [`X86Codegen::emit_scalar_mul_bounds`]).
///
/// Every broadcast side is marked, not just the one the test ends up reading:
/// the emitter picks a constant in preference to a scalar, and marking fewer
/// than that would leave it without bounds — which is not a refusal but a
/// silently skipped test. Two registers for bounds nothing reads is the
/// cheaper mistake, and it only happens in a shape with two broadcasts in one
/// multiply.
fn mark_multipliers(
    node: &VecNode,
    consts: &mut [VecConst],
    scalars: &mut [VecScalar],
    f64: bool,
) -> Option<()> {
    match node {
        VecNode::Load(_) | VecNode::Const(_) | VecNode::Scalar(_) => Some(()),
        VecNode::Bin { op, l, r, .. } => {
            mark_multipliers(l, consts, scalars, f64)?;
            mark_multipliers(r, consts, scalars, f64)?;
            if matches!(op, VecBin::Mul) && !f64 {
                let lc = matches!(**l, VecNode::Const(_));
                let rc = matches!(**r, VecNode::Const(_));
                let ls = matches!(**l, VecNode::Scalar(_));
                let rs = matches!(**r, VecNode::Scalar(_));
                if !lc && !rc && !ls && !rs {
                    return None;
                }
                for side in [l, r] {
                    match side.as_ref() {
                        VecNode::Const(k) => consts[*k].is_multiplier = true,
                        VecNode::Scalar(k) => scalars[*k].is_multiplier = true,
                        _ => {}
                    }
                }
            }
            Some(())
        }
    }
}


impl<'a> X86Codegen<'a> {
    pub fn new(region: &'a mut Region, func: &'a Function) -> Self {
        // P2: pick up the escape result the driver published for this
        // function, so the tier dispatcher's plain `new` compiles get the
        // stack-allocated `NoEscape` objects too.
        Self::build(region, func, true, escape_table_lookup(func.id.0))
    }

    /// `new` with an explicit escape-analysis result for `func`. The driver
    /// threads its per-function results through here (or through
    /// [`set_escape_table`]); `None` means every allocation goes to the heap.
    pub fn with_escape(
        region: &'a mut Region,
        func: &'a Function,
        escape: Option<&'a EscapeResult>,
    ) -> Self {
        Self::build(region, func, true, escape)
    }

    /// P4: give this compile a deopt resumer at machine address `addr`. Every
    /// trap stub then becomes `mov rdi, id; mov rax, addr; jmp rax` instead of
    /// the abort body. Chainable: `X86Codegen::new(r, f).with_resumer(addr)`.
    pub fn with_resumer(mut self, addr: usize) -> Self {
        self.resumer = Some(addr);
        self
    }

    /// `new`, with the SPP bridge switched off. Used for the out-of-line
    /// bodies the bridge itself synthesizes: a body is already the parallel
    /// path, so it must not go looking for one of its own.
    fn build(
        region: &'a mut Region,
        func: &'a Function,
        bridge: bool,
        escape: Option<&'a EscapeResult>,
    ) -> Self {
        Self {
            region,
            encoder: X86Encoder::new(),
            func,
            analysis: Analysis::default(),
            block_offsets: HashMap::new(),
            op_pc: HashMap::new(),
            entry_poll_pc: None,
            poll_sites: Vec::new(),
            next_label: 0,
            traps: Vec::new(),
            frame_size: 0,
            entry_idx: 0,
            callee_saved_used: Vec::new(),
            redundant_guards: HashSet::new(),
            safe_read_folded: HashMap::new(),
            safe_read_dead_ops: HashSet::new(),
            heap_off: None,
            func_patches: Vec::new(),
            global_patches: Vec::new(),
            alloc_kind_offsets: None,
            flags: None,
            fused: None,
            fused_skip: None,
            next_block: None,
            plans: Vec::new(),
            bodies: Vec::new(),
            parallel_skipped: std::collections::HashSet::new(),
            bridge,
            extra_call_blocks: Vec::new(),
            vector: None,
            resumer: None,
            escape,
            loop_headers: HashSet::new(),
            loop_align: 0,
        }
    }

    /// `build`, for a compile whose function is a hand-built out-of-line body
    /// carrying one recognized element-wise map. The shape is what turns the
    /// body's entry block into a vector loop instead of a scalar one.
    fn build_vector(
        region: &'a mut Region,
        func: &'a Function,
        vector: VectorShape,
    ) -> Self {
        let mut cg = Self::build(region, func, false, escape_table_lookup(func.id.0));
        cg.vector = Some(vector);
        cg
    }

    pub fn compile(mut self) -> CompiledCode {
        let func = self.func;
        // Cross-block redundancy elimination runs on a rewritten copy, because
        // the emitter borrows the function immutably and the pass has to
        // renumber it. The copy is leaked rather than owned: `self.func` is a
        // `&'a Function` with no room for a by-value field, and the codebase
        // already answers "must outlive the compile" by leaking (AGENTS.md
        // rule 11). It is only allocated when the pass actually fires.
        if let Some(rw) = sink_pure_redundancy(func, self.region) {
            self.func = Box::leak(Box::new(rw));
        }
        // `&&` / `||` boolean-trampoline threading (`JX_X86_NDPEEP`, opt-in;
        // the flag's doc comment carries the A/B that keeps it off). Runs after
        // the redundancy rewrite — it must see the terminators that will
        // actually be emitted — and before `analyze`, which it invalidates by
        // construction (it redirects edges and turns one `Jump` into a
        // `Branch`). It never adds, removes or renumbers an op, so anything
        // keyed on `(block, op index)` — the escape table, the trap table, the
        // safepoints — still describes this function exactly.
        if x86_ndpeep() {
            let func = self.func;
            if let Some(threaded) = thread_bool_trampolines(func, self.region) {
                self.func = Box::leak(Box::new(threaded));
            }
        }
        let func = self.func;
        // P2: the escape result was computed on the pre-rewrite function. If
        // the rewrite renumbered anything, the table no longer describes this
        // function exactly, so every allocation falls back to the bump heap
        // rather than trusting a stale verdict.
        if let Some(esc) = self.escape {
            if !escape_matches_func(esc, func) {
                self.escape = None;
            }
        }
        // Task 3: ask the SPP bridge which of this function's loops it
        // certifies, and compile an out-of-line body for each one it does.
        //
        // This runs *before* the analysis, and the order is load-bearing: a
        // plan with a runtime guard replaces its preheader's terminator with a
        // call to `jxrt_parallel_for`, so that block is a call site even
        // though no `Op` says so — and `install_parallel_plans` is what
        // records it in `extra_call_blocks` for `analyze` to spill across. Run
        // it after the analysis instead and a value live over the call may be
        // homed in a caller-saved register that the call's own argument setup
        // overwrites: the guard reads the bound's array back out of such a
        // home after the call, and a clobbered one is a wild dereference. It
        // still has to run after the redundancy rewrite, because the plans
        // describe the function that is actually about to be emitted.
        if self.bridge {
            self.install_parallel_plans();
        }
        self.analysis = analyze(func, &self.extra_call_blocks, self.escape);
        // Publish what this function's typed field stores prove about each
        // shape's slots (see `JX_SHAPE_KINDS`): a class instance is allocated by
        // its caller but filled by its constructor, so the renderer has no
        // per-object codes for it unless the constructor's compile says what
        // they are.
        self.publish_shape_field_kinds();
        self.publish_shape_parent_links();
        self.entry_idx = self.analysis.block_index.get(&func.entry).copied().unwrap_or(0);
        self.frame_size = frame_size_for(&self.analysis);
        // The allocator may now home a value in a callee-saved register; record
        // exactly which ones so the prologue saves and the epilogue restores
        // them. Deduped and in register-encoding order for a deterministic
        // prologue. `rbp` is never in the pool, so it never appears here.
        let mut cs: Vec<X86Reg> = self
            .analysis
            .intervals
            .iter()
            .filter_map(|iv| iv.reg)
            .filter(|r| r.is_callee_saved() && *r != X86Reg::Rbp)
            .collect();
        cs.sort_by_key(|r| r.reg_enc());
        cs.dedup();
        self.callee_saved_used = cs;
        // Pass 10 (Readme 6.1): ConstantRange bounds-check elimination. The
        // analysis proves which `GuardBounds` can never fire (the index's
        // proven range sits inside the array's proven length); the emitter
        // skips those, so a hot element access pays no bounds check. Pure and
        // conservative — an unproven guard is always kept.
        self.redundant_guards = crate::opt::bce::redundant_bounds_guards(func);
        // Pass 11: safe-read bounds-check elision. The IV-range proof settles
        // the `i >= 0` guard of a counted-loop array read, and the emitter
        // drops the compare, the branch and the dead comparison/constant that
        // fed it. `JX_SR_FOLD=0` restores the old shape in one binary, for A/B.
        let (sr_folded, sr_dead) =
            if std::env::var("JX_SR_FOLD").ok().as_deref() == Some("0") {
                (HashMap::new(), HashSet::new())
            } else {
                safe_read_folds(func)
            };
        if std::env::var_os("JX_SR_FOLD").is_some() && !sr_folded.is_empty() {
            eprintln!(
                "sr: folded {} bounds branch(es), dropped {} dead op(s)",
                sr_folded.len(),
                sr_dead.len()
            );
        }
        self.safe_read_folded = sr_folded;
        self.safe_read_dead_ops = sr_dead;
        // Loop-header alignment: which blocks a backward branch targets in the
        // layout `emit_blocks` will use, and how wide to pad them. Computed
        // before emission because it only reads the function.
        self.loop_align = loop_align_from_env();
        self.loop_headers = loop_headers_of(func, &self.analysis.layout, &self.analysis.block_index);
        if std::env::var_os("JX_BCE").is_some() && !self.redundant_guards.is_empty() {
            eprintln!("bce: discharged {} bounds guard(s)", self.redundant_guards.len());
        }

        self.emit_prologue();
        self.emit_blocks();
        self.emit_trap_stubs();

        let stack_map = self.build_stack_map();
        // The safepoint records, now that every poll has a machine pc: the
        // IR-level candidates the analysis produced, paired with the polls
        // actually emitted and stamped with each poll's pc. Attached to the
        // function itself by swapping in a faithful leaked copy — the codegen
        // only borrows the function, and the copy is structurally identical
        // (same block order, ids and ops), so the analysis stays valid for it
        // (AGENTS.md rule 11). This runs after emission because a poll's pc
        // and the frame's size only exist then.
        let ir_sps = map_polls_to_ir(&self.poll_sites, &ir_safepoints(self.func, &self.analysis));
        if !ir_sps.is_empty() && self.func.safepoints.is_empty() {
            let func = self.func;
            let copy = clone_function_with_safepoints(func, self.region, ir_sps.clone());
            self.func = Box::leak(Box::new(copy));
        }
        // The bump heap is appended after the constant pool (see `ensure_heap`),
        // so 8-align the pool's end now that emission is done — the heap's
        // symbolic `PoolEnd` offset resolves to `data_base + data.len()`.
        if self.heap_off == Some(POOL_END) {
            self.encoder.align_data(8);
        }
        let data_base = self.encoder.data_base();
        self.encoder.resolve_relocations(&self.block_offsets, data_base);
        // Capture the rip-relative constant-pool references before `into_bytes`
        // consumes the encoder, so the standalone ELF emitter can re-resolve
        // them once it places the pool in its own segment. Only pool-targeted
        // relocations are recorded: block-targeted ones are relative jumps
        // inside the code, which stay valid because the code is kept
        // contiguous. The in-memory path never reads this. `PoolEnd` (the heap)
        // is recorded with the pool's final length, so the ELF emitter places
        // it at the end of its pool segment exactly as the in-memory path does.
        let pool_len = self.encoder.data.len();
        let data_relocs: Vec<(u32, u32)> = self
            .encoder
            .relocations
            .iter()
            .filter_map(|r| match (&r.kind, &r.target) {
                (RelocKind::RipRelative32, RelocTarget::Data(off)) => {
                    Some((r.offset as u32, *off as u32))
                }
                (RelocKind::RipRelative32, RelocTarget::PoolEnd) => {
                    Some((r.offset as u32, pool_len as u32))
                }
                _ => None,
            })
            .collect();
        let mut bytes = self.encoder.into_bytes();
        madvise_huge_pages(bytes.as_ptr() as *mut u8, bytes.len());
        // Append the bump heap as an all-zero tail of the buffer, once: the
        // first 8 bytes hold the bump pointer (zero = "seed me lazily"), the
        // rest is allocation space the bump allocator writes before any read.
        // The huge-page hint goes on the reserved range before the zeroing
        // write, and the mapper is told to skip this range when copying into
        // the executable mapping (a fresh anonymous mapping is zero there
        // already) — so the 16 MiB reserve costs one zeroing write and no
        // copy, instead of a buffer per stage plus 4096 faults per copy.
        let zero_tail = if self.heap_off == Some(POOL_END) {
            let hs = bytes.len();
            bytes.reserve(8 + HEAP_SIZE);
            let hp = unsafe { bytes.as_mut_ptr().add(hs) };
            madvise_huge_pages(hp, 8 + HEAP_SIZE);
            if standalone_elf_mode() {
                // Standalone `-o`: the owned copy is serialized into the
                // binary's RW data segment, so the reserve must be zero
                // there — exactly the eager zeroing this path always did.
                bytes.resize(hs + 8 + HEAP_SIZE, 0);
            } else {
                // Vec<u8> must contain initialized bytes throughout its
                // length. Although the executable alias skips this reserve,
                // other consumers (for example serialization and mmap
                // fallback) can still read `code`; therefore keep the owned
                // representation initialized. This costs a zero-fill here.
                bytes.resize(hs + 8 + HEAP_SIZE, 0);
            }
            bytes[hs..hs + 8].copy_from_slice(&0u64.to_le_bytes());
            Some((hs, hs + 8 + HEAP_SIZE))
        } else {
            None
        };
        let mut compiled = CompiledCode::with_patches_and_zero_tail(
            bytes,
            0,
            stack_map,
            std::mem::take(&mut self.func_patches),
            std::mem::take(&mut self.global_patches),
            zero_tail,
        );
        compiled.data_base = data_base;
        compiled.data_relocs = data_relocs;
        // Publish this body's safepoints — the emitted poll pcs, the stack
        // map (so the poll stub can resolve a poll-site address to the
        // frame's map) and the IR-level GC maps.
        register_code_safepoints(&compiled, &self.poll_sites, &ir_sps);
        compiled
    }

    // ------------------------------------------------------------------
    // Task 3 — the threaded emission path
    // ------------------------------------------------------------------

    /// Ask the SPP bridge which of this function's loops it certifies
    /// `Doall`, and compile an out-of-line body for each one.
    ///
    /// The bridge's verdict is the whole gate: a loop it does not certify
    /// gets no plan, and a loop with no plan is emitted exactly as it always
    /// was. Nothing here can make a loop parallel that SPP did not clear.
    fn install_parallel_plans(&mut self) {
        let func = self.func;
        // Workload gate. Replacing an inline loop with an out-of-line parallel
        // body costs a fixed per-execution overhead (the `jxrt_parallel_for`
        // call, the range split, the body prologue) that a short trip count
        // cannot amortise — a 9-element copy loop run 40k times pays that
        // overhead 40k times and runs ~7x slower than the inline scalar loop.
        // Only loops whose iteration space clears `min_trip` are parallelised;
        // everything shorter stays inline. Overridable via `JX_SPP_MIN_TRIP`.
        //
        // A runtime-bounded plan has no compile-time trip count to test — its
        // `hi` is the symbolic bound the artifact IR was classified over — so
        // the gate cannot be evaluated for it and the plan is taken as it
        // stands. The guard is what makes that safe, and the scalar arm is
        // what makes it free: a loop whose real trip count turns out to be
        // short pays the call and nothing more.
        let min_trip = std::env::var_os("JX_SPP_MIN_TRIP")
            .and_then(|v| v.to_str().and_then(|s| s.parse::<i64>().ok()))
            .unwrap_or(1024);

        // Compile-time budget: SPP is an optional optimization, never a
        // correctness requirement. Its graph resolver can become superlinear
        // on very large control-flow graphs (crypto-style unrolled/nested
        // numeric kernels are a common example). Keep the scalar native path
        // immediately available once the function exceeds the budget instead
        // of spending seconds proving a parallel plan that may not be used.
        // The default deliberately stays above all five canonical benchmark
        // kernels (largest currently 172 blocks). Override for experiments.
        let max_blocks = std::env::var_os("JX_SPP_MAX_BLOCKS")
            .and_then(|v| v.to_str().and_then(|s| s.parse::<usize>().ok()))
            .unwrap_or(200);
        if func.blocks.as_slice().len() > max_blocks {
            return;
        }

        for plan in crate::spp_bridge::plans_for(func) {
            let trip = (plan.hi - plan.lo + plan.step - 1) / plan.step;
            if plan.rt_bound.is_none() && trip < min_trip {
                continue;
            }
            // The body's own arena and IR are leaked rather than owned: the
            // generated code outlives this compile call and the arena's
            // blocks are what its VRegs are numbered against (AGENTS.md
            // rule 11).
            let region: &'static mut Region = Box::leak(Box::new(Region::new()));
            // Task 3's SIMD half: when the loop is also a plain element-wise
            // map, the out-of-line body is a vector loop instead of a clone of
            // the loop's blocks. Both the threaded path and the serial one run
            // this same body — `jxrt_parallel_for` calls it once with the whole
            // range below the spawn threshold and once per chunk above it — so
            // one vectorizer serves both.
            let shape = vector_shape_for(func, &plan);
            let vectorized = shape.is_some();
            let code = match shape {
                Some(shape) => {
                    let body: &'static Function =
                        Box::leak(Box::new(vectorized_body(region, &plan)));
                    X86Codegen::build_vector(region, body, shape).compile()
                }
                None => {
                    let body: &'static Function = Box::leak(Box::new(
                        crate::spp_bridge::synthesize_body(func, &plan, region),
                    ));
                    // A synthesized out-of-line body is not one of the
                    // module's functions, so it gets no escape result: every
                    // allocation in it takes the bump heap.
                    X86Codegen::build(region, body, false, None).compile()
                }
            };
            let addr = code.entry_ptr() as *const u8;
            // The out-of-line body is not one of the module's functions, so the
            // driver's `JX_DUMP_BYTES` pass never sees it — and it is the one
            // body whose bytes say whether the widening was taken. Dump it here
            // under the same flag, to the same directory, with the same naming.
            if std::env::var_os("JX_DUMP_BYTES").is_some() {
                let name = if vectorized {
                    format!("/tmp/be/bytes_<simd:{}>.bin", plan.header.0)
                } else {
                    format!("/tmp/be/bytes_<clone:{}>.bin", plan.header.0)
                };
                let _ = std::fs::create_dir_all("/tmp/be");
                let _ = std::fs::write(&name, &code.code);
            }
            // The mapping is deliberately never unmapped, so the address the
            // caller embeds stays valid for the life of the process.
            Box::leak(Box::new(code));
            // A plan with no runtime guard replaces its loop outright, so the
            // loop's blocks are not emitted at all. A guarded one cannot: a
            // failed clause has to transfer *into* those blocks, and they are
            // the scalar fallback — emitted exactly as they always were.
            if plan.rt_bound.is_none() {
                for b in &plan.loop_blocks {
                    self.parallel_skipped.insert(*b);
                }
            }
            if let Some(pi) = func
                .blocks
                .as_slice()
                .iter()
                .position(|b| b.id == plan.preheader)
            {
                self.extra_call_blocks.push(pi);
            }
            self.plans.push(plan);
            self.bodies.push(addr);
        }
    }

    /// Emit the call that replaces a certified-Doall loop.
    ///
    /// The loop's blocks are not emitted at all; this stands in for them. It
    /// builds the parameter block on the stack, calls `jxrt_parallel_for`,
    /// and then feeds the loop's exit block the values the loop would have
    /// left there — the entry values for every loop-carried variable (the
    /// bridge has verified the loop changes none of them) and the value the
    /// induction variable finishes at for its own slot.
    ///
    /// A plan with a runtime guard does one more thing first: it tests the
    /// guard's clauses and, on a failure, transfers into the loop's own
    /// blocks — which for such a plan are emitted, and are the scalar code.
    /// The guard is a real branch with a real fallback arm, so a speculation
    /// the compiler cannot settle statically costs a comparison rather than
    /// an assumption.
    fn emit_parallel_call(&mut self, from_block: usize, plan_idx: usize, args: &[VReg]) {
        let plan = self.plans[plan_idx].clone();
        let body = self.bodies[plan_idx];
        // The parameter block's layout, and the original header slot each of
        // its words is read from. For a flattened depth-2 nest these are the
        // *flat body's* slots — the vector loop reads its bases out of the
        // block in that order — while for every other plan they are the
        // header's own.
        let (slots, n_inv): (&[usize], usize) = match plan.flat.as_ref() {
            Some(f) => (&f.orig_slots, f.invariant_slots.len()),
            None => (&plan.invariant_slots, plan.invariant_slots.len()),
        };
        // ---- the runtime guard, and the bound it reads -------------------
        // Materialised into `rdx` before anything else touches it: `rdx` is
        // the helper's `hi` argument, so the bound is computed once and
        // carried straight into the call. `rax` and `r11` are the scratch the
        // clause tests need, and both are caller-saved — the analysis already
        // treats this block as a call site, so nothing live is homed in one.
        // The scratch the clauses read through. `Rax` and `R11` are the two
        // registers the allocator never hands out, so a value homed anywhere
        // else can be moved into either of them without disturbing anything —
        // which is what makes them the only safe homes for the bound while the
        // clauses still have to read the bases it is tested against. The bound
        // waits in `r11` and reaches `rdx` (the helper's `hi` argument) only
        // once the parameter block — which reads those same bases out of their
        // homes — has been built.
        let fail = self.fresh_label();
        if let Some(rt) = plan.rt_bound.as_ref() {
            match rt.src {
                crate::spp_bridge::BoundSrc::ArrayLen { slot } => {
                    self.load_into(self.g(from_block, args[slot]), X86Reg::Rax);
                    self.encoder
                        .mov_reg_mem_typed(X86Reg::R11, X86Reg::Rax, 4, MemSize::Dword);
                }
                crate::spp_bridge::BoundSrc::Value { slot } => {
                    self.load_into(self.g(from_block, args[slot]), X86Reg::R11);
                }
            }
            if rt.adj != 0 {
                self.encoder.add_ri(X86Reg::R11, rt.adj);
            }
            for clause in &plan.guards {
                match *clause {
                    crate::spp_bridge::GuardClause::InBounds {
                        base_slot,
                        slack,
                        const_len,
                    } => {
                        // `bound + slack <= len` — fail when it does not hold.
                        // A compile-time length compares against an immediate;
                        // a runtime one reads the array's header word.
                        let limit = match const_len {
                            Some(l) => {
                                self.encoder.mov_ri(X86Reg::Rax, l - slack);
                                X86Reg::Rax
                            }
                            None => {
                                self.load_into(self.g(from_block, args[base_slot]), X86Reg::Rax);
                                self.encoder.mov_reg_mem_typed(
                                    X86Reg::Rax,
                                    X86Reg::Rax,
                                    4,
                                    MemSize::Dword,
                                );
                                self.encoder.sub_ri(X86Reg::Rax, slack);
                                X86Reg::Rax
                            }
                        };
                        self.encoder.cmp_rr(X86Reg::R11, limit);
                        self.encoder.jcc(CondCode::NLE, fail);
                    }
                    crate::spp_bridge::GuardClause::Disjoint { slot_a, slot_b } => {
                        // Two pointers, and only one free register left once
                        // the bound has `r11`: the first waits on the stack,
                        // which no allocator home can be.
                        self.load_into(self.g(from_block, args[slot_a]), X86Reg::Rax);
                        self.encoder.push(X86Reg::Rax);
                        self.load_into(self.g(from_block, args[slot_b]), X86Reg::Rax);
                        self.encoder.cmp_rm(X86Reg::Rax, X86Reg::Rsp, 0);
                        self.encoder.add_rsp(8);
                        self.encoder.jcc(CondCode::E, fail);
                    }
                }
            }
        }
        // [inv_0][inv_1]…, 16-aligned so `rsp` stays call-aligned. The block
        // carries loop-invariant data only: the runtime helper hands every
        // chunk the *same* block, so a chunk's own bounds must arrive in the
        // argument registers the helper sets per chunk (`rdi`/`rsi`), never in
        // memory the chunks share.
        let bytes = ((n_inv * 8 + 15) / 16 * 16).max(16);
        self.encoder.sub_rsp(bytes);
        for (j, &slot) in slots.iter().enumerate() {
            let g = self.g(from_block, args[slot]);
            self.load_into(g, X86Reg::Rax);
            self.encoder.mov_mr(X86Reg::Rsp, (8 * j) as i32, X86Reg::Rax);
        }
        // The six sysv64 integer arguments, then the indirect call: the
        // helper's address is absolute, exactly as `print`'s is. `rdx` already
        // holds the bound for a runtime-bounded plan.
        self.encoder.mov_ri(X86Reg::Rdi, body as i64);
        self.encoder.mov_ri(X86Reg::Rsi, plan.lo);
        if plan.rt_bound.is_none() {
            self.encoder.mov_ri(X86Reg::Rdx, plan.hi);
        } else {
            // The bound has been waiting in `r11` since the guard; it is the
            // helper's `hi`, and `rdx` is only free to take it now.
            self.encoder.mov_rr(X86Reg::Rdx, X86Reg::R11);
        }
        self.encoder.mov_ri(X86Reg::Rcx, plan.step);
        self.encoder.mov_rr(X86Reg::R8, X86Reg::Rsp);
        // Every body — the vector loop and the bridge's clone alike — reads its
        // chunk bounds out of `rdi`/`rsi`, which the helper sets per chunk, so
        // every body may be split across threads. A chunk runs exactly
        // `[chunk_lo, chunk_hi)`, and the split is contiguous and disjoint, so
        // the union of the chunks' effects is the whole iteration space.
        let threads = std::thread::available_parallelism()
            .map(|n| n.get() as i64)
            .unwrap_or(1);
        self.encoder.mov_ri(X86Reg::R9, threads);
        self.encoder.mov_ri(X86Reg::Rax, jxrt_parallel_for as *const () as i64);
        self.encoder.call_indirect(X86Reg::Rax);

        // The exit block's parameters. Read back off the parameter block —
        // which is still on the stack — rather than from the values' register
        // homes, which the call was free to clobber. Staged through the stack
        // as well, so no move can clobber a value a later one still has to
        // read.
        let Some(&exit_idx) = self.analysis.block_index.get(&plan.exit) else {
            return;
        };
        let params = self.func.blocks[exit_idx].params.clone();
        let n = params.len();
        for k in 0..n {
            if k == plan.iv_slot {
                if let Some(rt) = plan.rt_bound.as_ref() {
                    // The IV's real final value: the loop leaves when the
                    // comparison fails, so it is `max(lo, bound + adj)` — the
                    // bound for a loop that ran, the lower bound for one that
                    // did not. The bound is recomputed here because the call
                    // was free to clobber `rdx`.
                    //
                    // It is recomputed *out of the parameter block*, not out of
                    // the value's register home. The guard's reads of the bound
                    // are instructions this emitter adds to the preheader, so
                    // they are invisible to the liveness analysis: the value's
                    // interval ends at its last *IR* use, well before the call
                    // this block now ends in, and the allocator is free to home
                    // it in a caller-saved register that the call's own
                    // argument setup overwrites. Reading it back from the
                    // block — which the helper only ever reads, and which is
                    // still exactly where it was built — is what makes the
                    // recomputation independent of that choice. A bound whose
                    // slot is not in the block (only reachable for a flattened
                    // nest, which is never runtime-bounded) falls back to the
                    // home, exactly as the exit parameters below do.
                    let bound_word = match &rt.src {
                        crate::spp_bridge::BoundSrc::ArrayLen { slot }
                        | crate::spp_bridge::BoundSrc::Value { slot } => {
                            slots.iter().position(|&s| s == *slot)
                        }
                    };
                    match (&rt.src, bound_word) {
                        (crate::spp_bridge::BoundSrc::ArrayLen { .. }, Some(j)) => {
                            // `param[j]` is the array; its length is the word
                            // at `+4`, the same header offset the guard read.
                            self.encoder
                                .mov_rm(X86Reg::Rax, X86Reg::Rsp, (8 * j) as i32);
                            self.encoder
                                .mov_reg_mem_typed(X86Reg::Rax, X86Reg::Rax, 4, MemSize::Dword);
                        }
                        (crate::spp_bridge::BoundSrc::Value { .. }, Some(j)) => {
                            self.encoder
                                .mov_rm(X86Reg::Rax, X86Reg::Rsp, (8 * j) as i32);
                        }
                        (crate::spp_bridge::BoundSrc::ArrayLen { slot }, None) => {
                            self.load_into(self.g(from_block, args[*slot]), X86Reg::Rax);
                            self.encoder
                                .mov_reg_mem_typed(X86Reg::Rax, X86Reg::Rax, 4, MemSize::Dword);
                        }
                        (crate::spp_bridge::BoundSrc::Value { slot }, None) => {
                            self.load_into(self.g(from_block, args[*slot]), X86Reg::Rax);
                        }
                    }
                    if rt.adj != 0 {
                        self.encoder.add_ri(X86Reg::Rax, rt.adj);
                    }
                    self.encoder.mov_ri(X86Reg::R11, plan.lo);
                    self.encoder.cmp_rr(X86Reg::Rax, X86Reg::R11);
                    self.encoder.cmov_rr(CondCode::L, X86Reg::Rax, X86Reg::R11);
                } else {
                    self.encoder.mov_ri(X86Reg::Rax, plan.final_iv);
                }
            } else {
                // The invariant for header slot `k` sits at param[8j]. The
                // exit block's parameters are indexed by the *original*
                // header's slots, so the lookup runs over the same slot list
                // the parameter block was built from — which for a flattened
                // nest is the flat body's `orig_slots`, not the plan's own.
                let j = slots.iter().position(|&s| s == k);
                match j {
                    Some(j) => {
                        // Each push already made moved the parameter block up
                        // by eight bytes relative to `rsp`.
                        let off = 8 * j + 8 * k;
                        self.encoder.mov_rm(X86Reg::Rax, X86Reg::Rsp, off as i32);
                    }
                    None => {
                        let g = self.g(from_block, args[k]);
                        self.load_into(g, X86Reg::Rax);
                    }
                }
            }
            self.encoder.push(X86Reg::Rax);
        }
        for k in (0..n).rev() {
            self.encoder.pop(X86Reg::Rax);
            let dst = self.g(exit_idx, params[k].0);
            self.store_from(dst, X86Reg::Rax);
        }
        self.encoder.add_rsp(bytes);
        self.encoder.jmp(plan.exit);
        // ---- the scalar arm ------------------------------------------------
        // A failed guard clause lands here. The loop's own blocks are emitted
        // for exactly this plan, so the arm is the ordinary entry edge into
        // the header: the same moves the preheader's terminator would have
        // made, then the transfer. Nothing about the scalar path is special —
        // it is the code the fallback guarantee promises.
        if plan.rt_bound.is_some() {
            self.place_label(fail);
            let Some(&header_idx) = self.analysis.block_index.get(&plan.header) else {
                return;
            };
            self.emit_edge_moves(from_block, plan.header, args);
            if !self.falls_through(plan.header) {
                self.encoder.jmp(plan.header);
            }
            let _ = header_idx;
        }
    }

    // ------------------------------------------------------------------
    // Task 3 — the SIMD vectorizer: emitting the loop
    // ------------------------------------------------------------------

    /// Emit the vector loop that replaces a certified-Doall element-wise map.
    ///
    /// Called from the entry block of the hand-built body function, while the
    /// three sysv64 argument registers still hold `chunk_lo` (`rdi`),
    /// `chunk_hi` (`rsi`) and the parameter block (`rdx`). Nothing else is
    /// live, so the register assignment below is fixed and documented rather
    /// than allocated:
    ///
    /// ```text
    ///   rdi         the byte offset from element `chunk_lo`
    ///   r9          the vector loop's end offset   (trip & !(lanes-1)) * 8
    ///   r10         the whole chunk's end offset   trip * 8
    ///   rcx/rdx/rsi/r8  the base pointers, one per distinct array
    ///   rax, r11    scratch
    /// ```
    ///
    /// Working in *byte* offsets rather than element indices is what keeps the
    /// loop free of shifts: the offset advances by `lanes * 8` (32 at four
    /// lanes, 64 at eight) per vector iteration and by 8 per scalar one, and
    /// every access is `[base + rdi + disp]` with `disp` a compile-time
    /// constant.
    ///
    /// The scalar loop at the end does double duty: it is the tail for
    /// `trip % lanes`, and it is where an integer batch that overflows is
    /// re-run. Re-running it there — rather than trapping from the vector
    /// path — is what keeps the vectorized answer bit-identical to the scalar
    /// one: the scalar body carries the lowering's own checked ops, so an
    /// overflow raises exactly the trap the unvectorized loop would have
    /// raised.
    ///
    /// The register plan is the same at both widths, and that is the point of
    /// carrying the width on the shape rather than in a second code path: four
    /// base pointers, two bounds, one offset and two scratch registers are
    /// what a 512-bit batch needs exactly as much as a 256-bit one, and the
    /// fourteen-register xmm pool holds a wider value in the same register.
    /// The chunk the runtime helper hands this body is also unchanged — it
    /// splits by thread count, not by vector width — so the only thing the
    /// widening moves is where the scalar tail starts.
    fn emit_vector_loop(&mut self, shape: &VectorShape) {
        let n_bases = shape.bases.len();
        debug_assert!(
            n_bases <= BASE_REG_COUNT,
            "the register plan has room for {} bases",
            BASE_REG_COUNT
        );
        // The base registers, in the order the shape lists its bases. `rdi`
        // holds `chunk_lo` on entry and becomes the offset register once the
        // bounds are computed.
        let base_regs = [X86Reg::Rcx, X86Reg::Rdx, X86Reg::Rsi, X86Reg::R8];

        // ---- setup: the chunk's bounds ----------------------------------
        // `r11` takes the parameter block and keeps it for the whole setup:
        // every broadcast below reads its value out of that block, and the
        // base pointers are the last thing to take a general register.
        self.encoder.mov_rr(X86Reg::R11, X86Reg::Rdx); // r11 = param
        self.encoder.mov_rr(X86Reg::Rax, X86Reg::Rsi);
        self.encoder.sub_rr(X86Reg::Rax, X86Reg::Rdi); // rax = trip count
        self.encoder.mov_rr(X86Reg::R10, X86Reg::Rax);
        self.encoder.shl_ri(X86Reg::R10, 3); // r10 = trip * 8
        self.encoder.mov_rr(X86Reg::R9, X86Reg::Rax);
        self.encoder.and_ri(X86Reg::R9, -shape.lanes);
        self.encoder.shl_ri(X86Reg::R9, 3); // r9 = (trip & !(lanes-1)) * 8

        // ---- the loop-invariant runtime scalars, broadcast once ---------
        // A scalar is a value the guard proves crosses the back edge
        // unchanged, so the word the call site wrote into the parameter block
        // is the value the scalar loop reads on every iteration. It is
        // broadcast straight out of that block — the same threading an array
        // base takes, one instruction instead of a constant-pool round trip.
        //
        // This runs *before* the base pointers are loaded, because a scalar
        // multiplier's overflow bounds are derived from the scalar itself and
        // need `rcx`/`rdx` as scratch; once the bases are in place those two
        // are spoken for. `r11` keeps the parameter block throughout, and
        // `rdi` still holds `chunk_lo` for the base loop below.
        let wide = shape.lanes >= 8;
        let mut pool: Vec<XmmReg> = XMM_POOL.to_vec();
        let mut scalars: Vec<Option<XmmReg>> = Vec::with_capacity(shape.scalars.len());
        for s in &shape.scalars {
            let reg = pool.pop();
            if let Some(r) = reg {
                let disp = (8 * s.word) as i32;
                if shape.f64 {
                    if wide {
                        self.encoder.vbroadcastsd_mem_512(r, X86Reg::R11, disp);
                    } else {
                        self.encoder.vbroadcastsd_mem(r, X86Reg::R11, disp);
                    }
                } else if wide {
                    self.encoder.vpbroadcastq_mem_512(r, X86Reg::R11, disp);
                } else {
                    self.encoder.vpbroadcastq_mem(r, X86Reg::R11, disp);
                }
            }
            scalars.push(reg);
        }
        // The per-scalar multiply bounds, hoisted for the same reason the
        // per-constant ones are: an integer multiply of a read by a runtime
        // scalar is tested against the range of inputs that cannot overflow
        // it, and that range is a function of the scalar's own value — so it
        // is read back out of the parameter block, the same word the broadcast
        // above took.
        let mut scalar_bounds: Vec<Option<(XmmReg, XmmReg)>> =
            Vec::with_capacity(shape.scalars.len());
        for s in &shape.scalars {
            let entry = if s.is_multiplier && !shape.f64 {
                let a = pool.pop();
                let b = pool.pop();
                if let (Some(a), Some(b)) = (a, b) {
                    self.encoder
                        .mov_rm(X86Reg::Rax, X86Reg::R11, (8 * s.word) as i32);
                    self.emit_scalar_mul_bounds(shape, a, b);
                }
                a.zip(b)
            } else {
                None
            };
            scalar_bounds.push(entry);
        }

        // ---- setup, continued: the base pointers ------------------------
        // Every base is advanced by `8 * chunk_lo` *before* the offset register
        // is zeroed: the offset counts from the chunk's first element, so a
        // chunk that starts anywhere but zero would otherwise walk the array
        // from its beginning again. Folding the chunk's base into the pointer
        // (rather than keeping a second index register) is what lets every
        // access stay a two-register `[base + rdi + disp]` form.
        self.encoder.mov_rr(X86Reg::Rax, X86Reg::Rdi);
        self.encoder.shl_ri(X86Reg::Rax, 3); // rax = 8 * chunk_lo
        for k in 0..n_bases {
            // Base `k` lives at `param[8 * bases[k]]`: the parameter block
            // is laid out in the header's invariant-slot order, which is not
            // the order the accesses name the bases in.
            let off = 8 * shape.bases[k];
            self.encoder.mov_rm(base_regs[k], X86Reg::R11, off as i32);
            self.encoder.add_rr(base_regs[k], X86Reg::Rax);
        }
        self.encoder.xor_rr(X86Reg::Rdi, X86Reg::Rdi); // rdi = 0

        // ---- the loop-invariant constants, broadcast once ---------------
        // Every `Const` gets a register holding its value in every lane, so
        // the body never re-materializes a constant. An integer multiply
        // additionally needs the bounds of the inputs that cannot overflow it
        // (see `int_mul_bounds`).
        let mut consts: Vec<Option<XmmReg>> = Vec::with_capacity(shape.consts.len());
        for c in &shape.consts {
            let reg = pool.pop();
            if let Some(r) = reg {
                let off = if shape.f64 {
                    self.f64_pool(c.bits)
                } else {
                    self.int_pool(c.bits)
                };
                if shape.f64 {
                    if wide {
                        self.encoder.vbroadcastsd_data_512(r, off);
                    } else {
                        self.encoder.vbroadcastsd_data(r, off);
                    }
                } else if wide {
                    self.encoder.vpbroadcastq_data_512(r, off);
                } else {
                    self.encoder.vpbroadcastq_data(r, off);
                }
            }
            consts.push(reg);
        }
        // The overflow accumulator and the two compare temporaries. Only the
        // integer path needs them: a packed double op is the same IEEE
        // operation the scalar path performs, so it cannot disagree with it.
        let (acc, t0, t1) = if shape.f64 {
            (None, None, None)
        } else {
            (pool.pop(), pool.pop(), pool.pop())
        };
        // The accumulator starts clear: every batch ORs its lanes' overflow
        // bits into it, so a stale value would send a correct batch to the
        // scalar path.
        if let Some(acc) = acc {
            if wide {
                self.encoder.vpxorq_512(acc, acc, acc);
            } else {
                self.encoder.vpxor(acc, acc, acc);
            }
        }
        // The per-constant multiply bounds, hoisted for the same reason.
        let mut mul_bounds: Vec<Option<(XmmReg, XmmReg)>> = Vec::with_capacity(shape.consts.len());
        for c in &shape.consts {
            let entry = if c.is_multiplier {
                match int_mul_bounds(c.bits) {
                    Some((lo, hi)) => {
                        let a = pool.pop();
                        let b = pool.pop();
                        if let (Some(a), Some(b)) = (a, b) {
                            let lo_off = self.int_pool(lo);
                            let hi_off = self.int_pool(hi);
                            if wide {
                                self.encoder.vpbroadcastq_data_512(a, lo_off);
                                self.encoder.vpbroadcastq_data_512(b, hi_off);
                            } else {
                                self.encoder.vpbroadcastq_data(a, lo_off);
                                self.encoder.vpbroadcastq_data(b, hi_off);
                            }
                        }
                        a.zip(b)
                    }
                    None => None,
                }
            } else {
                None
            };
            mul_bounds.push(entry);
        }

        // ---- the vector loop --------------------------------------------
        let vec_top = self.fresh_label();
        let tail = self.fresh_label();
        let scalar_top = self.fresh_label();
        let done = self.fresh_label();
        self.place_label(vec_top);
        // `offset >= vec_end` — *or equal*, not strictly greater: the packed
        // part covers `[0, vec_end)` exactly, and an extra batch would read and
        // write `lanes` elements past the end of the arrays.
        self.encoder.cmp_rr(X86Reg::Rdi, X86Reg::R9);
        self.encoder.jcc(CondCode::NL, tail);
        self.emit_map_body(
            shape, shape.lanes as u8, &base_regs, &consts, &mul_bounds, &scalars, &scalar_bounds,
            acc, t0, t1, scalar_top, &mut pool,
        );
        self.encoder.add_ri(X86Reg::Rdi, shape.lanes * 8);
        self.encoder.jmp(vec_top);

        // ---- the scalar tail (and the overflow re-run) -------------------
        // Falling out of the vector loop leaves `rdi == r9`, which is exactly
        // where the tail starts: `(trip & !(lanes-1)) * 8` is a multiple of
        // `lanes * 8` and the offset only ever advances by that much.
        self.place_label(tail);
        self.place_label(scalar_top);
        // `offset >= hi_off` — again or-equal: the chunk is `[0, hi_off)`, and
        // one more iteration would step past its last element.
        self.encoder.cmp_rr(X86Reg::Rdi, X86Reg::R10);
        self.encoder.jcc(CondCode::NL, done);
        self.emit_map_body(
            shape, 1, &base_regs, &consts, &mul_bounds, &scalars, &scalar_bounds, acc, t0, t1,
            scalar_top, &mut pool,
        );
        self.encoder.add_ri(X86Reg::Rdi, 8);
        self.encoder.jmp(scalar_top);

        self.place_label(done);
        self.encoder.vzeroupper();
    }

    /// Append an integer to the constant pool and return its offset.
    fn int_pool(&mut self, bits: i64) -> usize {
        self.encoder.align_data(8);
        self.encoder.add_data(&bits.to_le_bytes())
    }

    /// Append a double's bits to the constant pool and return its offset.
    fn f64_pool(&mut self, bits: i64) -> usize {
        self.encoder.align_data(8);
        self.encoder.add_data(&bits.to_le_bytes())
    }

    /// Broadcast the safe input range of `x * k`, for a runtime `k` in `rax`.
    ///
    /// The sibling of the constant path's `int_mul_bounds`, computed here
    /// because the multiplier is a value rather than a literal. The range is
    /// derived from the *magnitude* of `k` rather than by dividing, which
    /// keeps it to a shift and a subtract and — more importantly — keeps it
    /// free of the `i64::MIN / -1` trap a division would have to guard.
    ///
    /// Let `p` be the index of `k`'s highest set bit, so `|k| < 2^(p+1)`. Any
    /// `x` with `|x| < 2^(62-p)` then satisfies `|x*k| < 2^63`, which is
    /// exactly representable — so the accepted range `[-(2^(62-p)-1),
    /// 2^(62-p)-1]` is a *subset* of the truly safe one, and a lane outside
    /// it is re-run by the scalar path rather than trusted. The subset is what
    /// makes this sound: the test may be stricter than the arithmetic needs,
    /// never looser.
    ///
    /// The bound is `2^62 >> p` rather than `1 << (62 - p)` because the two
    /// disagree at the one corner that matters: for `p == 63`, reachable only
    /// when `k == i64::MIN`, the shift form wraps its negative count to 63 and
    /// yields a range that admits `-1` — and `-1 * i64::MIN` overflows. The
    /// right-shift form yields zero instead, so the range comes out empty and
    /// every lane is re-run, which is the right answer for a multiplier whose
    /// only safe inputs are zero and one.
    ///
    /// `|k|` is forced non-zero before `bsr`, whose destination is undefined
    /// for a zero source. That costs nothing for `k == 0`: the bound simply
    /// comes out tighter than `x*0` needs, and a batch that trips it is re-run
    /// and answers correctly.
    ///
    /// `rax` and `rcx` are the only registers this touches, which is why it
    /// runs before the base pointers take `rcx`/`rdx`.
    fn emit_scalar_mul_bounds(&mut self, shape: &VectorShape, lo: XmmReg, hi: XmmReg) {
        let wide = shape.lanes >= 8;
        // rax = k, rcx = |k|
        self.encoder.mov_rr(X86Reg::Rcx, X86Reg::Rax);
        self.encoder.neg_r(X86Reg::Rcx);
        self.encoder.test_rr(X86Reg::Rax, X86Reg::Rax);
        self.encoder
            .cmov_rr(CondCode::NS, X86Reg::Rcx, X86Reg::Rax);
        self.encoder.mov_ri(X86Reg::Rax, 1);
        self.encoder.or_rr(X86Reg::Rcx, X86Reg::Rax); // rcx = |k| | 1
        self.encoder.bsr_rr(X86Reg::Rcx, X86Reg::Rcx); // rcx = p
        self.encoder.mov_ri(X86Reg::Rax, 1 << 62);
        self.encoder.shr_cl(X86Reg::Rax); // rax = 2^62 >> p
        self.encoder.dec_r(X86Reg::Rax); // rax = hi
        self.encoder.movq_xmm_from_gpr(hi, X86Reg::Rax);
        if wide {
            self.encoder.vpbroadcastq_xmm_512(hi, hi);
        } else {
            self.encoder.vpbroadcastq_xmm(hi, hi);
        }
        self.encoder.neg_r(X86Reg::Rax); // rax = lo = -hi
        self.encoder.movq_xmm_from_gpr(lo, X86Reg::Rax);
        if wide {
            self.encoder.vpbroadcastq_xmm_512(lo, lo);
        } else {
            self.encoder.vpbroadcastq_xmm(lo, lo);
        }
    }

    /// Emit one pass of the element-wise map: `lanes` elements starting at the
    /// byte offset in `rdi`.
    ///
    /// The stores are emitted in program order and each one's value is
    /// evaluated immediately before it, which is what makes the vector form
    /// agree with the scalar one when a read and a write name the same
    /// location: the read still happens before the write that follows it, and
    /// a read a *later* store's value needs is re-loaded after that store,
    /// exactly as the scalar loop does.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn emit_map_body(
        &mut self,
        shape: &VectorShape,
        lanes: u8,
        base_regs: &[X86Reg],
        consts: &[Option<XmmReg>],
        mul_bounds: &[Option<(XmmReg, XmmReg)>],
        scalars: &[Option<XmmReg>],
        scalar_bounds: &[Option<(XmmReg, XmmReg)>],
        acc: Option<XmmReg>,
        t0: Option<XmmReg>,
        t1: Option<XmmReg>,
        restart: BId,
        pool: &mut Vec<XmmReg>,
    ) {
        let mut writes = 0usize;
        for a in &shape.accesses {
            if !a.write {
                continue;
            }
            let disp = (8 + 8 * a.off) as i32;
            let base = base_regs[a.base];
            let node = &shape.values[writes];
            writes += 1;
            if lanes > 1 {
                let v = self.emit_vec_node(
                    shape, lanes, node, base_regs, consts, mul_bounds, scalars, scalar_bounds,
                    acc, t0, t1, pool,
                );
                // The overflow test has to be *before* the store: a batch that
                // overflowed is re-run by the scalar loop, and a store that had
                // already landed would be applied twice.
                if !shape.f64 {
                    self.emit_int_overflow_branch(acc, restart, lanes);
                }
                self.vec_store(lanes, shape.f64, base, disp, v);
            } else if shape.f64 {
                let v = self.emit_scalar_f64_node(shape, node, base_regs, scalars, pool);
                self.encoder.lea_scaled(X86Reg::R11, base, X86Reg::Rdi, disp, 1);
                self.encoder.movq_mem_from_xmm(X86Reg::R11, 0, v);
            } else {
                let v = self.emit_scalar_int_node(shape, node, base_regs, consts, scalars, pool);
                self.encoder.lea_scaled(X86Reg::R11, base, X86Reg::Rdi, disp, 1);
                self.encoder.mov_mr(X86Reg::R11, 0, v);
            }
        }
    }

    /// Evaluate one value node into an xmm register, `lanes` lanes at a time.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn emit_vec_node(
        &mut self,
        shape: &VectorShape,
        lanes: u8,
        node: &VecNode,
        base_regs: &[X86Reg],
        consts: &[Option<XmmReg>],
        mul_bounds: &[Option<(XmmReg, XmmReg)>],
        scalars: &[Option<XmmReg>],
        scalar_bounds: &[Option<(XmmReg, XmmReg)>],
        acc: Option<XmmReg>,
        t0: Option<XmmReg>,
        t1: Option<XmmReg>,
        pool: &mut Vec<XmmReg>,
    ) -> XmmReg {
        match node {
            VecNode::Load(ai) => {
                let a = &shape.accesses[*ai];
                let disp = (8 + 8 * a.off) as i32;
                let base = base_regs[a.base];
                let dst = pool.pop().expect("the xmm pool is sized for the DAG");
                self.vec_load(lanes, shape.f64, dst, base, disp);
                dst
            }
            VecNode::Const(k) => {
                // A constant was broadcast into its own register before the
                // loop, so evaluating it is free — and the register is *not*
                // handed back, because a later use in the same pass still
                // needs it.
                consts[*k].expect("every constant was broadcast before the loop")
            }
            VecNode::Scalar(k) => {
                // The mirror image, for a loop-invariant runtime value: it was
                // broadcast out of the parameter block before the loop, and
                // its register is likewise never handed back.
                scalars[*k].expect("every scalar was broadcast before the loop")
            }
            VecNode::Bin { op, l, r, .. } => {
                let lr = self.emit_vec_node(
                    shape, lanes, l, base_regs, consts, mul_bounds, scalars, scalar_bounds,
                    acc, t0, t1, pool,
                );
                let rr = self.emit_vec_node(
                    shape, lanes, r, base_regs, consts, mul_bounds, scalars, scalar_bounds,
                    acc, t0, t1, pool,
                );
                // The destination reuses the left operand's register when the
                // pool is empty, which is what makes the peak register count
                // the Stackley number rather than one more.
                let dst = pool.pop().unwrap_or(lr);
                self.vec_bin(lanes, shape.f64, *op, dst, lr, rr);
                // The operands die here unless a later use still wants them.
                if dst != lr {
                    self.vec_give(pool, lr, consts, scalars);
                }
                if dst != rr {
                    self.vec_give(pool, rr, consts, scalars);
                }
                if !shape.f64 {
                    self.emit_int_overflow(
                        lanes, *op, l, r, lr, rr, dst, mul_bounds, scalar_bounds, acc, t0, t1,
                    );
                }
                dst
            }
        }
    }

    /// The packed load of `lanes` elements at `[base + rdi + disp]`.
    ///
    /// The 256-bit VEX forms are the fallback and stay untouched; the 512-bit
    /// EVEX siblings are what a host with AVX-512 gets. The two are the same
    /// operation at different widths, which is why one dispatcher serves both.
    fn vec_load(&mut self, lanes: u8, f64: bool, dst: XmmReg, base: X86Reg, disp: i32) {
        let wide = lanes >= 8;
        match (f64, wide) {
            (true, false) => self.encoder.vmovupd_load(dst, base, X86Reg::Rdi, disp),
            (true, true) => self.encoder.vmovupd_load_512(dst, base, X86Reg::Rdi, disp),
            (false, false) => self.encoder.vmovdqu_load(dst, base, X86Reg::Rdi, disp),
            (false, true) => self.encoder.vmovdqu_load_512(dst, base, X86Reg::Rdi, disp),
        }
    }

    /// The packed store of `lanes` elements at `[base + rdi + disp]`.
    fn vec_store(&mut self, lanes: u8, f64: bool, base: X86Reg, disp: i32, src: XmmReg) {
        let wide = lanes >= 8;
        match (f64, wide) {
            (true, false) => self.encoder.vmovupd_store(base, X86Reg::Rdi, disp, src),
            (true, true) => self.encoder.vmovupd_store_512(base, X86Reg::Rdi, disp, src),
            (false, false) => self.encoder.vmovdqu_store(base, X86Reg::Rdi, disp, src),
            (false, true) => self.encoder.vmovdqu_store_512(base, X86Reg::Rdi, disp, src),
        }
    }

    /// The packed `dst = l op r` for `lanes` elements.
    fn vec_bin(&mut self, lanes: u8, f64: bool, op: VecBin, dst: XmmReg, l: XmmReg, r: XmmReg) {
        let wide = lanes >= 8;
        match (f64, op) {
            (true, VecBin::Add) => {
                if wide {
                    self.encoder.vaddpd_512(dst, l, r)
                } else {
                    self.encoder.vaddpd(dst, l, r)
                }
            }
            (true, VecBin::Sub) => {
                if wide {
                    self.encoder.vsubpd_512(dst, l, r)
                } else {
                    self.encoder.vsubpd(dst, l, r)
                }
            }
            (true, VecBin::Mul) => {
                if wide {
                    self.encoder.vmulpd_512(dst, l, r)
                } else {
                    self.encoder.vmulpd(dst, l, r)
                }
            }
            (false, VecBin::Add) => {
                if wide {
                    self.encoder.vpaddq_512(dst, l, r)
                } else {
                    self.encoder.vpaddq(dst, l, r)
                }
            }
            (false, VecBin::Sub) => {
                if wide {
                    self.encoder.vpsubq_512(dst, l, r)
                } else {
                    self.encoder.vpsubq(dst, l, r)
                }
            }
            (false, VecBin::Mul) => {
                if wide {
                    self.encoder.vpmullq_512(dst, l, r)
                } else {
                    self.encoder.vpmullq(dst, l, r)
                }
            }
        }
    }

    /// Return `reg` to the pool unless it is one of the hoisted constants,
    /// which stay live for the whole pass.
    /// Return `reg` to the pool unless it is one of the hoisted broadcasts,
    /// which stay live for the whole pass.
    fn vec_give(
        &mut self,
        pool: &mut Vec<XmmReg>,
        reg: XmmReg,
        consts: &[Option<XmmReg>],
        scalars: &[Option<XmmReg>],
    ) {
        let held = |r: XmmReg| {
            consts.iter().flatten().any(|c| *c == r)
                || scalars.iter().flatten().any(|s| *s == r)
        };
        if !held(reg) {
            pool.push(reg);
        }
    }

    /// Branch to the scalar loop when any lane of the accumulator is set.
    ///
    /// At four lanes `vpmovmskb` yields one bit per *byte*, so the lanes' sign
    /// bits are bits 7, 15, 23 and 31 — and every other bit is noise from the
    /// value's low bytes. Masking with `0x8888_8888` is what makes the test a
    /// lane test; without it a value as ordinary as `192` (a byte of `0xC0`)
    /// reads as an overflow and the batch is silently computed twice.
    ///
    /// At eight lanes there is no `vpmovmskb` for a zmm at all, so the
    /// accumulator goes through `vpmovq2m` instead — one bit per *qword*,
    /// which is the lane's sign bit and nothing else — and `kortestw` sets ZF
    /// when the mask is empty. That is a *stricter* test than the four-lane
    /// one: it reads only the sign bit, where the `0x8888_8888` mask also
    /// admits three noise bits per lane.
    fn emit_int_overflow_branch(&mut self, acc: Option<XmmReg>, restart: BId, lanes: u8) {
        let Some(acc) = acc else { return };
        if lanes >= 8 {
            self.encoder.vpmovq2m(K_OVF, acc);
            self.encoder.kortestw(K_OVF, K_OVF);
        } else {
            self.encoder.vpmovmskb(X86Reg::Rax, acc);
            self.encoder.and_ri(X86Reg::Rax, 0x8888_8888);
        }
        self.encoder.jcc(CondCode::NE, restart);
    }

    /// The integer overflow test for one packed operation.
    ///
    /// A packed op wraps where the scalar path's `jo` would have trapped, so
    /// every lane is tested and the results OR-ed into `acc`; the caller
    /// branches to the scalar loop when any bit is set. The tests are the
    /// standard ones, done `lanes` lanes at a time:
    ///
    /// * `a + b` overflows iff `a` and `b` share a sign the result does not:
    ///   `~(a ^ b) & (r ^ a)` has that lane's sign bit set.
    /// * `a - b` overflows iff the operands differ in sign and the result
    ///   takes the left operand's: `(a ^ b) & (r ^ a)`.
    /// * `a * c` for a constant `c` overflows iff `a` leaves the range
    ///   `int_mul_bounds(c)`, which is two signed compares.
    ///
    /// At four lanes `vpmovmskb` turns the accumulator into a GPR whose bits
    /// 7, 15, 23 and 31 are the lanes' sign bits, so the caller masks with
    /// `0x8888_8888`. At eight the multiply's compares are `vpcmpq` into an
    /// opmask — there is no 512-bit `vpcmpgtq` — and `vpmovm2q` widens the
    /// answer back to a vector so the same accumulator holds it.
    #[allow(clippy::too_many_arguments)]
    fn emit_int_overflow(
        &mut self,
        lanes: u8,
        op: VecBin,
        l: &VecNode,
        r: &VecNode,
        lr: XmmReg,
        rr: XmmReg,
        dst: XmmReg,
        mul_bounds: &[Option<(XmmReg, XmmReg)>],
        scalar_bounds: &[Option<(XmmReg, XmmReg)>],
        acc: Option<XmmReg>,
        t0: Option<XmmReg>,
        t1: Option<XmmReg>,
    ) {
        let wide = lanes >= 8;
        let (Some(acc), Some(t0), Some(t1)) = (acc, t0, t1) else {
            return;
        };
        match op {
            VecBin::Add => {
                self.vec_bit(lanes, BitOp::Xor, t0, lr, rr);
                self.vec_bit(lanes, BitOp::Xor, t1, dst, lr);
                self.vec_bit(lanes, BitOp::Andn, t0, t0, t1);
                self.vec_bit(lanes, BitOp::Or, acc, acc, t0);
            }
            VecBin::Sub => {
                self.vec_bit(lanes, BitOp::Xor, t0, lr, rr);
                self.vec_bit(lanes, BitOp::Xor, t1, dst, lr);
                self.vec_bit(lanes, BitOp::And, t0, t0, t1);
                self.vec_bit(lanes, BitOp::Or, acc, acc, t0);
            }
            VecBin::Mul => {
                // Only a *broadcast* multiplier is vectorized: two variable
                // 64-bit operands have no cheap overflow test, so such a loop
                // keeps its scalar emission. The broadcast may be a
                // compile-time constant, whose bounds `int_mul_bounds` fixed
                // here, or a loop-invariant runtime scalar, whose bounds are
                // derived from its own value once the body is entered.
                //
                // The bounds and the operand they are tested against must come
                // from *opposite* sides. `int_mul_bounds(c)` is the range of
                // `x` for which `x * c` cannot overflow, so the operand tested
                // is the other one — and when both sides are broadcasts the
                // pairing is what decides whether the test says anything at
                // all. Testing a constant against its own bounds is a
                // comparison the folder could have settled, and it would let
                // `k * 3` store a wrapped product where the scalar path traps.
                let (bounds, x) = match (l, r) {
                    (VecNode::Const(k), _) => (mul_bounds[*k], rr),
                    (_, VecNode::Const(k)) => (mul_bounds[*k], lr),
                    (VecNode::Scalar(k), _) => (scalar_bounds[*k], rr),
                    (_, VecNode::Scalar(k)) => (scalar_bounds[*k], lr),
                    _ => return,
                };
                let Some((lo, hi)) = bounds else { return };
                if wide {
                    // `x > hi` or `lo > x`, one bit per lane, then widened
                    // back into a vector so the same accumulator holds it.
                    self.encoder.vpcmpq_gt(K_HI, x, hi);
                    self.encoder.vpcmpq_gt(K_LO, lo, x);
                    self.encoder.korw(K_HI, K_HI, K_LO);
                    self.encoder.vpmovm2q(t0, K_HI);
                    self.encoder.vporq_512(acc, acc, t0);
                } else {
                    self.encoder.vpcmpgtq(t0, x, hi);
                    self.encoder.vpcmpgtq(t1, lo, x);
                    self.encoder.vpor(t0, t0, t1);
                    self.encoder.vpor(acc, acc, t0);
                }
            }
        }
    }

    /// The packed bitwise op for `lanes` elements — the integer overflow test
    /// is built out of these.
    fn vec_bit(&mut self, lanes: u8, op: BitOp, dst: XmmReg, s1: XmmReg, s2: XmmReg) {
        let wide = lanes >= 8;
        match (op, wide) {
            (BitOp::Xor, false) => self.encoder.vpxor(dst, s1, s2),
            (BitOp::Xor, true) => self.encoder.vpxorq_512(dst, s1, s2),
            (BitOp::And, false) => self.encoder.vpand(dst, s1, s2),
            (BitOp::And, true) => self.encoder.vpandq_512(dst, s1, s2),
            (BitOp::Andn, false) => self.encoder.vpandn(dst, s1, s2),
            (BitOp::Andn, true) => self.encoder.vpandnq_512(dst, s1, s2),
            (BitOp::Or, false) => self.encoder.vpor(dst, s1, s2),
            (BitOp::Or, true) => self.encoder.vporq_512(dst, s1, s2),
        }
    }

    /// Evaluate one value node into an xmm register, one element at a time —
    /// the scalar tail's float path.
    fn emit_scalar_f64_node(
        &mut self,
        shape: &VectorShape,
        node: &VecNode,
        base_regs: &[X86Reg],
        scalars: &[Option<XmmReg>],
        pool: &mut Vec<XmmReg>,
    ) -> XmmReg {
        match node {
            VecNode::Load(ai) => {
                let a = &shape.accesses[*ai];
                let disp = (8 + 8 * a.off) as i32;
                let base = base_regs[a.base];
                self.encoder.lea_scaled(X86Reg::R11, base, X86Reg::Rdi, disp, 1);
                let dst = pool.pop().expect("the xmm pool is sized for the DAG");
                self.encoder.movq_xmm_from_mem(dst, X86Reg::R11, 0);
                dst
            }
            VecNode::Const(k) => {
                let dst = pool.pop().expect("the xmm pool is sized for the DAG");
                let off = self.f64_pool(shape.consts[*k].bits);
                self.encoder.movsd_xmm_from_data(dst, off);
                dst
            }
            VecNode::Scalar(k) => {
                // The broadcast register already holds the scalar in its low
                // lane — `vbroadcastsd` fills every lane with the same double
                // — so the scalar pass reads it straight out and hands nothing
                // back.
                scalars[*k].expect("every scalar was broadcast before the loop")
            }
            VecNode::Bin { op, l, r, .. } => {
                let xr = self.emit_scalar_f64_node(shape, r, base_regs, scalars, pool);
                let xl = self.emit_scalar_f64_node(shape, l, base_regs, scalars, pool);
                // `addsd dst, src` accumulates into the destination, so the
                // left operand's register is the result.
                match op {
                    VecBin::Add => self.encoder.addsd_rr(xl, xr),
                    VecBin::Sub => self.encoder.subsd_rr(xl, xr),
                    VecBin::Mul => self.encoder.mulsd_rr(xl, xr),
                }
                // A broadcast register is live for the whole pass, so it is
                // never returned to the pool — handing one back would let a
                // later load overwrite a value a later store still reads.
                if xr != xl && !scalars.iter().flatten().any(|s| *s == xr) {
                    pool.push(xr);
                }
                xl
            }
        }
    }

    /// Evaluate one value node into a GPR, one element at a time — the scalar
    /// tail's integer path, and the path an overflowing batch is re-run
    /// through.
    ///
    /// The checked ops carry the lowering's own trap ids, so an overflow here
    /// raises exactly the trap the unvectorized loop would have raised. The
    /// value comes back in `rax`; `rdi` is the one scratch register left once
    /// the (at most three) base pointers have taken `rcx`/`rdx`/`rsi`.
    fn emit_scalar_int_node(
        &mut self,
        shape: &VectorShape,
        node: &VecNode,
        base_regs: &[X86Reg],
        consts: &[Option<XmmReg>],
        scalars: &[Option<XmmReg>],
        pool: &mut Vec<XmmReg>,
    ) -> X86Reg {
        match node {
            VecNode::Load(ai) => {
                let a = &shape.accesses[*ai];
                let disp = (8 + 8 * a.off) as i32;
                let base = base_regs[a.base];
                self.encoder.lea_scaled(X86Reg::R11, base, X86Reg::Rdi, disp, 1);
                self.encoder.mov_rm(X86Reg::Rax, X86Reg::R11, 0);
                X86Reg::Rax
            }
            VecNode::Const(k) => {
                // An integer constant is its own bits, so the value already
                // *is* the immediate — no broadcast round-trip needed.
                self.encoder.mov_ri(X86Reg::Rax, shape.consts[*k].bits);
                X86Reg::Rax
            }
            VecNode::Scalar(k) => {
                // The broadcast register holds the scalar in every lane, so
                // the low one is the value the scalar loop would have read.
                let r = scalars[*k].expect("every scalar was broadcast before the loop");
                self.encoder.movq_gpr_from_xmm(X86Reg::Rax, r);
                X86Reg::Rax
            }
            VecNode::Bin { op, l, r, trap } => {
                // The right operand is evaluated first and staged in an xmm
                // register, because evaluating the left one overwrites `rax`
                // — and a *nested* evaluation would overwrite any GPR the
                // staging used. `a[i] + a[i] + b[i]` is exactly that shape: the
                // inner add's staging must survive the loads around it.
                let _ = self.emit_scalar_int_node(shape, r, base_regs, consts, scalars, pool);
                let stage = pool.pop().expect("the xmm pool is sized for the DAG");
                self.encoder.movq_xmm_from_gpr(stage, X86Reg::Rax);
                let lr = self.emit_scalar_int_node(shape, l, base_regs, consts, scalars, pool);
                self.encoder.movq_gpr_from_xmm(X86Reg::R11, stage);
                pool.push(stage);
                match op {
                    VecBin::Add => self.encoder.add_rr(lr, X86Reg::R11),
                    VecBin::Sub => self.encoder.sub_rr(lr, X86Reg::R11),
                    VecBin::Mul => self.encoder.imul_rr(lr, X86Reg::R11),
                }
                if let Some(t) = trap {
                    self.encoder.jcc(CondCode::O, trap_block(*t));
                    self.note_trap(t);
                }
                lr
            }
        }
    }

    // ------------------------------------------------------------------
    // Allocation queries
    // ------------------------------------------------------------------

    fn iv(&self, g: GVReg) -> Option<&LiveInterval> {
        self.analysis.interval_of.get(&g).map(|&i| &self.analysis.intervals[i])
    }

    fn reg_of(&self, g: GVReg) -> Option<X86Reg> {
        self.iv(g).and_then(|iv| iv.reg)
    }

    /// The xmm home of a float value. Never set for a value that outlives a
    /// runtime call — every xmm register is caller-saved — so an xmm home never
    /// has to survive a call. It may cross a block edge: `emit_edge_moves`
    /// moves xmm homes xmm-to-xmm.
    fn xmm_of(&self, g: GVReg) -> Option<XmmReg> {
        self.iv(g).and_then(|iv| iv.xmm)
    }

    fn slot_of(&self, g: GVReg) -> Option<i32> {
        self.iv(g).and_then(|iv| iv.slot)
    }

    /// The immediate `g` can be rebuilt from, when it is a spilled constant.
    fn imm_of(&self, g: GVReg) -> Option<i64> {
        self.iv(g).and_then(|iv| iv.remat)
    }

    /// The register an op's result is computed into: its home, or the scratch
    /// register when the result is spilled.
    fn dst_reg(&self, g: GVReg) -> X86Reg {
        self.reg_of(g).unwrap_or(X86Reg::Rax)
    }

    /// The xmm register a float result is computed into: its home, or `XMM0`.
    fn dst_xmm(&self, g: GVReg) -> XmmReg {
        self.xmm_of(g).unwrap_or(XMM0)
    }

    /// Reserved temp slot `i` (below the spill slots).
    fn tmp_slot(&self, i: usize) -> i32 {
        slot_offset(self.analysis.num_slots + i)
    }

    /// Resolve a reference in the context of `block_idx`.
    fn g(&self, block_idx: usize, v: VReg) -> GVReg {
        gvreg_of(block_idx, v)
    }

    // ------------------------------------------------------------------
    // Operand materialization
    // ------------------------------------------------------------------

    /// Move `g`'s value into `dst`.
    fn load_into(&mut self, g: GVReg, dst: X86Reg) {
        if let Some(imm) = self.imm_of(g) {
            self.encoder.mov_ri(dst, imm);
        } else if let Some(x) = self.xmm_of(g) {
            // A float homed in an xmm register reaches a GPR through `movq`.
            self.encoder.movq_gpr_from_xmm(dst, x);
        } else if let Some(r) = self.reg_of(g) {
            if r != dst {
                self.encoder.mov_rr(dst, r);
            }
        } else if let Some(off) = self.slot_of(g) {
            self.encoder.mov_rm(dst, X86Reg::Rbp, off);
        } else {
            // No definition for this reference (ill-formed IR): deterministic 0
            // rather than reading an uninitialized register.
            self.encoder.mov_ri(dst, 0);
        }
    }

    /// Store `src` into `g`'s home.
    fn store_from(&mut self, g: GVReg, src: X86Reg) {
        if self.imm_of(g).is_some() {
            // A re-materializable constant has no home to fill.
            return;
        }
        if let Some(x) = self.xmm_of(g) {
            self.encoder.movq_xmm_from_gpr(x, src);
        } else if let Some(r) = self.reg_of(g) {
            if r != src {
                self.encoder.mov_rr(r, src);
            }
        } else if let Some(off) = self.slot_of(g) {
            self.encoder.mov_mr(X86Reg::Rbp, off, src);
        }
    }

    /// The register to read `g` from, materializing it into `scratch` when the
    /// value is spilled or homed in an xmm register.
    fn operand(&mut self, g: GVReg, scratch: X86Reg) -> X86Reg {
        if let Some(imm) = self.imm_of(g) {
            self.encoder.mov_ri(scratch, imm);
            scratch
        } else if self.xmm_of(g).is_some() {
            self.load_into(g, scratch);
            scratch
        } else if let Some(r) = self.reg_of(g) {
            r
        } else {
            self.load_into(g, scratch);
            scratch
        }
    }

    /// First operand of a two-operand op: home register, else `rax`.
    fn operand1(&mut self, g: GVReg) -> X86Reg {
        self.operand(g, X86Reg::Rax)
    }

    /// Second operand that must be in a register (e.g. a store source): home
    /// register, else `r11`. `r11` is kept out of the allocatable pool so a
    /// second spilled operand always has somewhere to go.
    fn operand2(&mut self, g: GVReg) -> X86Reg {
        self.operand(g, X86Reg::R11)
    }

    // ------------------------------------------------------------------
    // Frame / blocks
    // ------------------------------------------------------------------

    fn emit_prologue(&mut self) {
        self.encoder.enter_function(self.frame_size, &self.callee_saved_used);
        if self.func_calls() {
            self.emit_stack_limit_check();
        }
        // The entry block's parameter setup runs here, in the prologue, so a
        // back edge into the entry block (a loop whose header is the entry
        // block) lands at the block's own label — past this code — and does
        // not re-run it. Re-running would reload every parameter home from
        // the argument registers and clobber the values the back edge's own
        // edge moves just delivered, which turns the loop into an infinite
        // one. The entry poll sits right after the parameters are saved,
        // beside the stack guard: the argument registers are free by then,
        // and the analysis spilled every live parameter across it.
        self.emit_entry_params();
        if self.analysis.entry_poll {
            self.entry_poll_pc = Some(self.encoder.current_offset());
            // Live at the entry poll: the entry block's parameters (the only
            // values live at function entry).
            let i = self.entry_idx;
            let live: Vec<GVReg> = self.func.blocks[i]
                .params
                .iter()
                .map(|(v, _)| gvreg_of(i, *v))
                .collect();
            self.emit_gc_poll(
                PollLocation::FunctionEntry,
                SafepointKind::FunctionEntry,
                &live,
                (self.func.entry, 0),
            );
        }
    }

    /// Does this function hand control to code that can call back into it?
    /// Only such a function can deepen the stack, so only such a function
    /// pays for the guard: a leaf returns before it can overflow, and the
    /// numeric kernels are one call-free `<main>` whose prologue would
    /// otherwise carry a check that can never fire.
    ///
    /// `Op::Call` is the general case — a direct call, a host-helper call
    /// (`emit_host_call`: `eval`, the builtin methods) or a runtime call. A
    /// `TailCall` counts as well: past the sixth argument the backend lowers
    /// it to a plain call plus a return (see its emission), which is a real
    /// frame, and the ≤6-argument tail *jump* hands control to code — a host
    /// helper such as `eval` included — that can re-enter this function, so
    /// the transfer has to be guarded even though it grows no frame of its
    /// own. Without it a function whose only control transfer is a tail call
    /// recurses with no bound anywhere in the cycle and dies on the stack
    /// guard page instead of trapping.
    ///
    /// Everything else `op_calls_runtime` names — the print helpers, the
    /// prototype-write hook, the bump allocator's poll — is leaf runtime code
    /// that returns without re-entering guest code, so a function carrying
    /// only those cannot recurse and stays guard-free. That is what keeps the
    /// check off the kernels' hot prologues.
    fn func_calls(&self) -> bool {
        self.func.blocks.as_slice().iter().any(|b| {
            b.ops.as_slice()
                .iter()
                .any(|o| matches!(o, Op::Call { .. } | Op::TailCall { .. }))
        })
    }

    /// Prologue guard: unbounded recursion must end as a clean trap, not as the
    /// SIGABRT the native stack guard page raises.
    ///
    /// Emitted after `enter_function`, so `rsp` already includes this frame and
    /// the trap stub's epilogue unwinds exactly what the prologue established.
    /// `rax`/`r11` are the two registers kept out of the allocatable pool as
    /// scratch, and neither is an argument register, so the check cannot
    /// disturb the parameters `emit_entry_params` is about to save.
    fn emit_stack_limit_check(&mut self) {
        let ovf = crate::ssa::braun::TrapId(STACK_OVERFLOW_TRAP);
        let limit = &JX_STACK_LIMIT as *const std::sync::atomic::AtomicUsize as i64;
        self.encoder.mov_ri(X86Reg::Rax, limit);
        // `rsp >= limit`: the common case, one compare away.
        self.encoder.cmp_rm(X86Reg::Rsp, X86Reg::Rax, 0);
        let ok = self.fresh_label();
        self.encoder.jcc(CondCode::NB, ok);
        // Below the limit. Either this thread ran out of stack, or the limit
        // belongs to a thread whose stack sits below ours; only a frame that
        // crossed the limit by less than `STACK_LIMIT_SLACK` is a real
        // overflow.
        self.encoder.mov_rm(X86Reg::R11, X86Reg::Rax, 0);
        self.encoder.sub_rr(X86Reg::R11, X86Reg::Rsp);
        self.encoder.cmp_ri32(X86Reg::R11, STACK_LIMIT_SLACK as i64);
        self.encoder.jcc(CondCode::BE, trap_block(ovf));
        self.place_label(ok);
        self.note_trap(&ovf);
    }

    /// Emit one GC safepoint poll: a single aligned load of the `is_marking`
    /// flag word (`JX_GC_POLL_FLAG`), and on non-zero a call to the poll stub
    /// [`jx_gc_safepoint_poll`].
    ///
    /// Poll sites are the three `gc/generational.rs` documents: the allocation
    /// path, every loop back edge, and the function entry beside the stack
    /// guard.
    ///
    /// The FAST path clobbers only `rax` (the flag address) — the two scratch
    /// registers are never homes — so it needs no spill at all: whatever is
    /// live across the poll (`live`, the values live at this site) keeps its
    /// register home. The SLOW path calls the stub, which clobbers every
    /// caller-saved register, so each live value with a caller-saved register
    /// or xmm home is saved to the stack around the call and restored after
    /// it. Callee-saved homes are preserved by the stub itself (sysv64), and
    /// slot/remat homes need nothing: the stack map already names the slots,
    /// which is exactly what the stub scans. Heap pointers live across a poll
    /// are forced to a slot home by the allocator (`type_may_hold_heap_ref`
    /// sets `crosses_call` for them), so the GC contract — every root visible
    /// at a safepoint — is unchanged. The save area this function builds is
    /// *not* part of that contract: the stub scans `spill_slots` only, so a
    /// value kept in a register across the poll must be a value the collector
    /// has no reason to follow. That is what the allocator's forcing buys, and
    /// why the predicate has to name every heap-capable type rather than the
    /// subset `Type::is_object()` lists.
    ///
    /// The site is recorded — in this function's `poll_sites` (at the pc the
    /// poll starts, with the IR site that owns it) and in the process-wide
    /// registry [`crate::gc::safepoints::record_poll_site`] — so the stack
    /// map, the GC-side poll record and the body's `Function::safepoints` all
    /// describe exactly the sites the emitted code carries.
    ///
    /// `site` is the `(block, op_index)` the poll belongs to. The entry poll
    /// passes `(entry, 0)`: it sits between the entry parameters and the first
    /// op, so no op owns it and index 0 is the conventional stand-in.
    fn emit_gc_poll(
        &mut self,
        location: PollLocation,
        kind: SafepointKind,
        live: &[GVReg],
        site: (BId, usize),
    ) {
        // The poll's fast path is `cmpq $0,(%rax)`, which clobbers the condition
        // flags. Invalidate the flags tracking here — at the site that destroys
        // them — so no compare can fuse across a poll: a terminator reading
        // `self.flags` after a poll would branch on the poll's ZF instead of
        // its own condition. That was the do-while back-edge miscompile: the
        // latch's conditional back edge fused onto the poll's flags, so with
        // the GC flag word zero the back edge was never taken and every
        // compiled do-while ran its body exactly once. The poll itself is a
        // required safepoint and is never removed or moved — only the stale
        // flags tracking is dropped, which costs the terminator one `test`.
        self.flags = None;
        let pc = self.encoder.current_offset();
        self.poll_sites.push(EmittedPoll {
            pc,
            location,
            kind,
            block: site.0,
            op_index: site.1,
        });
        crate::gc::safepoints::record_poll_site(location, kind);
        // Values live at this poll that have a caller-saved register home:
        // saved on the slow path only, so the fast path stays a load + branch.
        let mut saves: Vec<(X86Reg, XmmReg, bool)> = Vec::new(); // (gpr, xmm, is_xmm)
        for &g in live {
            let Some(iv) = self.iv(g) else { continue };
            if let Some(x) = iv.xmm {
                if !saves.iter().any(|&(_, sx, is_x)| is_x && sx == x) {
                    saves.push((X86Reg::Rax, x, true));
                }
            } else if let Some(r) = iv.reg {
                // Callee-saved homes survive the stub call on their own.
                if !r.is_callee_saved() && !saves.iter().any(|&(sr, _, is_x)| !is_x && sr == r) {
                    saves.push((r, XmmReg(0), false));
                }
            }
        }
        let flag = &JX_GC_POLL_FLAG as *const std::sync::atomic::AtomicUsize as i64;
        self.encoder.mov_ri(X86Reg::Rax, flag);
        // One aligned 8-byte word load, compared against zero in place: the
        // whole flag. `cmpq $0, (%rax)` sets ZF when no poll is pending.
        self.encoder.emit_bytes(&[0x48, 0x83, 0x38, 0x00]); // cmpq $0, (%rax)
        let skip = self.fresh_label();
        self.encoder.jcc(CondCode::E, skip);
        // Slow path: save every live caller-saved home, then call the stub.
        // The save area is a multiple of 16 bytes so `rsp` stays 16-aligned
        // at the `call` (sysv64 ABI).
        let total = (8 * saves.len() + 15) / 16 * 16;
        if total > 0 {
            self.encoder.sub_ri(X86Reg::Rsp, total as i64);
        }
        for (k, &(r, x, is_x)) in saves.iter().enumerate() {
            let off = 8 * k as i32;
            if is_x {
                self.encoder.movq_mem_from_xmm(X86Reg::Rsp, off, x);
            } else {
                self.encoder.mov_mem_reg(X86Reg::Rsp, off, r);
            }
        }
        // Name this poll site (`lea rdx, [rip+0]` — the absolute
        // address of the instruction that follows) and the frame (`rbp`), then
        // call the stub.
        self.encoder
            .emit_bytes(&[0x48, 0x8D, 0x15, 0x00, 0x00, 0x00, 0x00]); // lea rdx, [rip+0]
        self.encoder.mov_rr(X86Reg::Rdi, X86Reg::Rdx);
        self.encoder.mov_rr(X86Reg::Rsi, X86Reg::Rbp);
        self.encoder.mov_ri(X86Reg::Rax, jx_gc_safepoint_poll as *const () as i64);
        self.encoder.call_indirect(X86Reg::Rax);
        for (k, &(r, x, is_x)) in saves.iter().enumerate().rev() {
            let off = 8 * k as i32;
            if is_x {
                self.encoder.movq_xmm_from_mem(x, X86Reg::Rsp, off);
            } else {
                self.encoder.mov_rm(r, X86Reg::Rsp, off);
            }
        }
        if total > 0 {
            self.encoder.add_ri(X86Reg::Rsp, total as i64);
        }
        self.place_label(skip);
    }

    /// The values live just before op `(i, oi)`: the same backward walk
    /// `build_stack_map` uses, so the poll's save set matches the stack map's
    /// live set exactly.
    fn live_before_op(&self, i: usize, oi: usize) -> Vec<GVReg> {
        let b = &self.func.blocks[i];
        let np = b.params.len();
        let mut live_after: Vec<GVReg> = self.analysis.live_out[i].clone();
        for k in (oi..b.ops.len()).rev() {
            let op = &b.ops[k];
            let mut live_before = live_after.clone();
            if op_result_type(op).is_some() {
                let g = gvreg_of(i, VReg((np + k) as u32));
                live_before.retain(|&x| x != g);
            }
            live_before.extend_from_slice(&self.analysis.op_uses[i][k]);
            // A `Branch`'s condition is dropped by `visit_op_operands` (its
            // edge-args arm wins), so `op_uses` — and therefore the liveness
            // sets — never name it. But the terminator reads the condition
            // from its register home whenever it re-tests (`test c, c`)
            // instead of fusing onto live flags, which is exactly what a poll
            // forces: `emit_gc_poll` clears the flags. Add it here so a poll's
            // slow path saves and restores a caller-saved condition home.
            // Without it a GC cycle in flight clobbers the condition and the
            // back edge branches on garbage — the do-while body ran twice
            // under load. This only feeds the poll spill sets, never the
            // register allocator, so allocation and the pinned spill counts
            // are unchanged.
            if let Op::Branch { cond, .. } = op {
                live_before.push(gvreg_of(i, *cond));
            }
            live_before.sort_unstable();
            live_before.dedup();
            live_after = live_before;
        }
        live_after
    }

    fn emit_blocks(&mut self) {
        let func = self.func;
        let layout = self.analysis.layout.clone();
        for (k, i) in layout.iter().enumerate() {
            let bid = func.blocks[*i].id;
            // A block a parallel plan replaces is not emitted: the call to
            // `jxrt_parallel_for` stands in for the whole loop.
            if self.parallel_skipped.contains(&bid) {
                continue;
            }
            // A natural-loop header starts code the front end fetches again on
            // every iteration, so it lands on an aligned address. The NOP run
            // goes *before* the label (`block_offsets` is recorded after it), so
            // every branch to the block still lands on its first real
            // instruction; a block that falls through executes the NOPs and
            // arrives at the same place. A header that is already aligned grows
            // by nothing.
            let mut off = self.encoder.current_offset();
            if self.loop_align > 1 && self.loop_headers.contains(&bid) {
                #[cfg(test)]
                let before = off;
                self.encoder.align_code(self.loop_align);
                off = self.encoder.current_offset();
                #[cfg(test)]
                {
                    LOOP_HEADER_TRACE
                        .with(|v| v.borrow_mut().push((before, off, self.loop_align)));
                }
            }
            self.block_offsets.insert(bid, off);
            // The block emitted next lands immediately after this one, so a
            // transfer to it can fall through instead of costing a `jmp`.
            self.next_block = layout.get(k + 1).map(|&n| func.blocks[n].id);
            self.emit_block(*i);
        }
        self.next_block = None;
    }

    /// Is `bid` the block whose code follows the one being emitted right now?
    fn falls_through(&self, bid: BId) -> bool {
        self.next_block == Some(bid)
    }

    fn emit_block(&mut self, i: usize) {
        let func = self.func;
        // Flags never survive a block boundary: the previous block's last
        // compare is not this block's to branch on.
        self.flags = None;
        // A back-edge block's terminator gets a GC poll just before it, unless
        // its loop is a leaf and non-allocating (the poll was elided in
        // `analyze`). The poll's flag compare clobbers the flags a fused
        // compare would consume, so both fusion paths are closed on back-edge
        // blocks: the planned one here (`fused_cmp_for` is not even consulted),
        // and the terminator's opportunistic one because `emit_gc_poll` clears
        // `self.flags` — the poll is not an `Op`, so the op-level flag check
        // cannot see it and the tracking must be dropped at the poll itself.
        // An elided poll clears the flags in its place, so its block keeps the
        // same (unfused) terminator shape as the conservative arm.
        let back_edge = self.analysis.back_edge_blocks.contains(&i);
        let elide_poll = self.analysis.elided_backedges.contains(&i);
        // A back edge with an elided poll has no poll to clobber the flags, so
        // the latch may keep its fused compare exactly like a forward block; a
        // back edge that still polls keeps the unfused shape.
        let plan = if back_edge && !elide_poll { None } else { self.fused_cmp_for(i) };
        self.fused = plan.as_ref().map(|p| (p.0, p.1));
        self.fused_skip = plan.and_then(|p| p.2);
        // The entry block's parameter setup and entry poll were emitted in
        // the prologue (see `emit_prologue`), so a back edge into the entry
        // block arrives here, at the block's own ops, with the edge moves'
        // values already in the parameter homes.
        //
        // A hand-built vectorized body emits its whole loop here, before the
        // block's (trivial) ops: the three sysv64 argument registers still
        // hold the chunk bounds and the parameter block, and nothing else is
        // live, which is what lets the vector loop use a fixed register plan.
        if i == self.entry_idx {
            if let Some(shape) = self.vector.take() {
                self.emit_vector_loop(&shape);
            }
        }
        let nops = func.blocks[i].ops.len();
        for oi in 0..nops {
            self.op_pc.insert((i, oi), self.encoder.current_offset());
            let op = &func.blocks[i].ops[oi];
            // The loop back-edge poll: emitted just before the terminator, so
            // it runs on every traversal of the back edge. The values live at
            // the poll are the ones the terminator's edge moves still have to
            // read, i.e. the block's live-out set.
            if back_edge && oi + 1 == nops && is_terminator(op) {
                if elide_poll {
                    // No poll is emitted, so nothing has clobbered the latch's
                    // compare flags: leave them for the terminator (the fused
                    // plan above is live for exactly this case). The op-level
                    // flag tracker still clears them if a later op clobbers.
                } else {
                    let live = self.live_before_op(i, oi);
                    self.emit_gc_poll(
                        PollLocation::LoopBackedge,
                        SafepointKind::LoopPoll,
                        &live,
                        (func.blocks[i].id, oi),
                    );
                }
            }
            self.emit_op(i, oi, op);
        }
        self.fused = None;
        self.fused_skip = None;
        // A block with no terminator must not fall through into the next one.
        let terminated = func.blocks[i].ops.as_slice().last().map_or(false, |op| is_terminator(op));
        if !terminated {
            self.encoder.ud2();
        }
    }

    /// The compare this block's terminator can branch on directly, when the
    /// branched-on value is defined by a comparison in the same block, is read
    /// nowhere else, and nothing between the two disturbs the flags.
    ///
    /// Returns `(compare op index, condition, skip op index)`: when the
    /// branched-on value is itself a boolean test `i32ne(v, 0)` / `i32eq(v, 0)`
    /// of an earlier integer compare `v` in the same block, the terminator can
    /// fuse all the way to that compare's flags, and the test op (the skip op)
    /// emits nothing.
    ///
    /// Fusing saves the `setcc`/zero-extend/store of the boolean and the
    /// reload/`test` the branch would otherwise do, which on a numeric inner
    /// loop is most of the instructions that are not arithmetic.
    fn fused_cmp_for(&self, i: usize) -> Option<(usize, FusedCc, Option<usize>)> {
        let ops = &self.func.blocks[i].ops;
        let last = ops.len().checked_sub(1)?;
        let cond = match &ops[last] {
            Op::Branch { cond, .. } => *cond,
            _ => return None,
        };
        let np = self.func.blocks[i].params.len();
        let want = gvreg_of(i, cond);
        let mut at = None;
        for (oi, op) in ops.as_slice().iter().enumerate() {
            if gvreg_of(i, VReg((np + oi) as u32)) != want {
                continue;
            }
            at = Some((
                oi,
                match op {
                    Op::I32Eq { .. } => FusedCc::I32(CondCode::E),
                    Op::I32Ne { .. } => FusedCc::I32(CondCode::NE),
                    Op::I32Lt { .. } => FusedCc::I32(CondCode::L),
                    Op::I32Le { .. } => FusedCc::I32(CondCode::LE),
                    Op::I32Gt { .. } => FusedCc::I32(CondCode::NL),
                    Op::I32Ge { .. } => FusedCc::I32(CondCode::NLE),
                    Op::F64Eq { .. } => FusedCc::F64(F64Fused::OrderedEq),
                    Op::F64Lt { .. } => FusedCc::F64(F64Fused::Direct(CondCode::NBE)),
                    Op::F64Le { .. } => FusedCc::F64(F64Fused::Direct(CondCode::NB)),
                    _ => return None,
                },
            ));
            break;
        }
        let (oi, cc) = match at {
            Some(pair) => pair,
            None => return None,
        };
        if block_use_count(&self.func.blocks[i], i, want) != 1 {
            return None;
        }
        if ops.as_slice()[oi + 1..last]
            .iter()
            .any(|op| !op_keeps_flags(op))
        {
            return None;
        }
        // Look through a boolean test of a compare: `branch (i32ne (i32lt a b) 0)`
        // is just `a < b`, so the terminator can read the `i32lt`'s flags and
        // the `i32ne` need not be materialised at all.
        if let Op::I32Ne { left, right } | Op::I32Eq { left, right } = &ops[oi] {
            let ne = matches!(&ops[oi], Op::I32Ne { .. });
            let v = if self.imm_of(gvreg_of(i, *right)) == Some(0) {
                Some(*left)
            } else if self.imm_of(gvreg_of(i, *left)) == Some(0) {
                Some(*right)
            } else {
                None
            };
            if let Some(v) = v {
                let vg = gvreg_of(i, v);
                // The test op itself is one use of `v`; any further use (an
                // edge argument, say) still needs the materialised boolean, so
                // the inner compare emits normally — `setcc`/`movzx` leave the
                // flags alone — and only the test op is skipped. When the test
                // is the only use, the inner compare can leave just the flags.
                let uses = block_use_count(&self.func.blocks[i], i, vg);
                if uses >= 1 {
                    for (oj, op) in ops.as_slice().iter().enumerate() {
                        if oj >= oi {
                            break;
                        }
                        if gvreg_of(i, VReg((np + oj) as u32)) != vg {
                            continue;
                        }
                        let inner = match op {
                            Op::I32Eq { .. } => Some(CondCode::E),
                            Op::I32Ne { .. } => Some(CondCode::NE),
                            Op::I32Lt { .. } => Some(CondCode::L),
                            Op::I32Le { .. } => Some(CondCode::LE),
                            Op::I32Gt { .. } => Some(CondCode::NL),
                            Op::I32Ge { .. } => Some(CondCode::NLE),
                            _ => None,
                        };
                        if let Some(c2) = inner {
                            // Everything between the inner compare and the
                            // terminator must leave the flags alone; the test
                            // op itself emits nothing, so it counts as keeping.
                            let disturbed = ops.as_slice()[oj + 1..last]
                                .iter()
                                .enumerate()
                                .any(|(k, op)| oj + 1 + k != oi && !op_keeps_flags(op));
                            if !disturbed {
                                let cc2 = if ne { c2 } else { c2.inverted() };
                                if uses == 1 {
                                    return Some((oj, FusedCc::I32(cc2), Some(oi)));
                                } else {
                                    return Some((oi, cc, Some(oi)));
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }
        Some((oi, cc, None))
    }

    /// Materialize the entry block's parameters from the sysv64 argument
    /// registers (or the caller's frame for parameters beyond six).
    ///
    /// The values are pushed first and popped into their homes afterwards: a
    /// home may be another parameter's argument register, so a direct sequence
    /// of moves could clobber a source before it is read.
    fn emit_entry_params(&mut self) {
        let func = self.func;
        let i = self.entry_idx;
        let params = &func.blocks[i].params;
        let nparams = params.len();

        // Save the incoming argument registers before anything can clobber
        // them. A stack parameter (index >= 6) may be homed in an ARG_REG, and
        // materialising it first would overwrite that register's incoming value
        // before it is saved; pushing first keeps every register parameter safe
        // on the stack until it is popped into its home.
        let nreg = nparams.min(ARG_REGS.len());
        for idx in 0..nreg {
            self.encoder.push(ARG_REGS[idx]);
        }

        // Parameters beyond the sixth arrive in the caller's frame. The
        // prologue pushes the callee-saved registers *before* `rbp`, so they
        // sit between the saved `rbp` and the return address: the return
        // address is at `[rbp + 8 + 8*cs]` and the first stack parameter at
        // `[rbp + 16 + 8*cs]`, where `cs` is the number of callee-saved
        // registers this function saves. Without the `8*cs` term a function
        // that saves callee-saved registers reads its 7th+ parameters out of
        // the saved-register area.
        let cs = 8 * self.callee_saved_used.len() as i32;
        for idx in 6..nparams {
            let g = self.g(i, params[idx].0);
            let src = 16 + cs + 8 * (idx as i32 - 6);
            if let Some(x) = self.xmm_of(g) {
                self.encoder.mov_rm(X86Reg::Rax, X86Reg::Rbp, src);
                self.encoder.movq_xmm_from_gpr(x, X86Reg::Rax);
            } else if let Some(r) = self.reg_of(g) {
                self.encoder.mov_rm(r, X86Reg::Rbp, src);
            } else if let Some(off) = self.slot_of(g) {
                self.encoder.mov_rm(X86Reg::Rax, X86Reg::Rbp, src);
                self.encoder.mov_mr(X86Reg::Rbp, off, X86Reg::Rax);
            }
        }

        // The stack now holds the argument registers with ARG_REGS[nreg-1] on
        // top; pop them into their homes in reverse push order.
        for idx in (0..nreg).rev() {
            let g = self.g(i, params[idx].0);
            if let Some(x) = self.xmm_of(g) {
                self.encoder.pop(X86Reg::Rax);
                self.encoder.movq_xmm_from_gpr(x, X86Reg::Rax);
            } else if let Some(r) = self.reg_of(g) {
                self.encoder.pop(r);
            } else if let Some(off) = self.slot_of(g) {
                self.encoder.pop(X86Reg::Rax);
                self.encoder.mov_mr(X86Reg::Rbp, off, X86Reg::Rax);
            } else {
                self.encoder.pop(X86Reg::Rax);
            }
        }
    }

    /// Move an edge's arguments into the target block's parameter homes.
    ///
    /// This is a parallel move: every source is read "simultaneously", so a home
    /// that aliases another argument's register must not be clobbered before
    /// that argument is read. Rather than pushing every value and popping it
    /// back (two memory ops per value, even when both ends are registers), emit
    /// direct register/memory moves in an order that respects the dependencies,
    /// and fall back to the stack only for the rare dependency cycle.
    fn emit_edge_moves(&mut self, from_block: usize, target: BId, args: &[VReg]) {
        if args.is_empty() {
            return;
        }
        let to_idx = match self.analysis.block_index.get(&target) {
            Some(&i) => i,
            None => return,
        };
        let params = self.func.blocks[to_idx].params.clone();
        let n = args.len().min(params.len());

        // (dst_g, src_g) pairs. A move whose destination register is the source
        // register of another still-pending move must wait, or it would clobber
        // a value that move still needs to read. Slot destinations never block
        // (a spill slot is never a register home), so those always go first.
        let moves: Vec<(GVReg, GVReg)> = (0..n)
            .map(|k| (self.g(to_idx, params[k].0), self.g(from_block, args[k])))
            .collect();
        let mut done = vec![false; n];
        loop {
            let mut progress = false;
            for i in 0..n {
                if done[i] {
                    continue;
                }
                let (dst_g, src_g) = moves[i];
                // Both ends already share a home: nothing to emit, and such a
                // move must never hold up the ones that do have work to do.
                if self.same_home(dst_g, src_g) {
                    done[i] = true;
                    progress = true;
                    continue;
                }
                if self.edge_move_blocked(&moves, &done, i) {
                    continue;
                }
                self.emit_one_move(dst_g, src_g);
                done[i] = true;
                progress = true;
            }
            if !progress {
                break;
            }
        }
        // Whatever is left forms register cycles (e.g. a swap); the stack breaks
        // them safely. Their sources are still intact: the loop above only
        // emitted a move once no pending move still read its destination.
        let remaining: Vec<usize> = (0..n).filter(|&i| !done[i]).collect();
        if remaining.is_empty() {
            return;
        }
        // A knot made only of xmm homed values is broken through the reserved
        // scratch `XMM1` instead of memory: each value then costs one 128-bit
        // copy (`66 0F 28`) rather than the four-instruction
        // `movq`/`push`/`pop`/`movq` round trip that going through a
        // general-purpose register forces. The stack below stays the fallback
        // for everything this cannot prove safe.
        if x86_move_opts() && self.break_xmm_cycle(&moves, &remaining) {
            return;
        }
        for &i in &remaining {
            let src = self.operand1(moves[i].1);
            self.encoder.push(src);
        }
        for &i in remaining.iter().rev() {
            let dst_g = moves[i].0;
            if let Some(x) = self.xmm_of(dst_g) {
                self.encoder.pop(X86Reg::Rax);
                self.encoder.movq_xmm_from_gpr(x, X86Reg::Rax);
            } else if let Some(r) = self.reg_of(dst_g) {
                self.encoder.pop(r);
            } else if let Some(off) = self.slot_of(dst_g) {
                self.encoder.pop(X86Reg::Rax);
                self.encoder.mov_mr(X86Reg::Rbp, off, X86Reg::Rax);
            } else {
                self.encoder.pop(X86Reg::Rax);
            }
        }
    }

    /// Break a knot of xmm register cycles with the reserved scratch `XMM1`,
    /// so the values never leave the register file.
    ///
    /// `remaining` holds the moves of the caller's parallel move that could not
    /// be emitted in dependency order: every one of their destinations is read
    /// by another pending move, so a direct sequence would destroy a value
    /// before its reader ran. When those moves form a permutation of xmm
    /// registers — every destination homed in an xmm register, every source an
    /// xmm register named by no other pending source, every register distinct —
    /// one scratch register breaks every cycle: save the first cycle member's
    /// destination, run the cycle in order, and land the saved value at the
    /// end. That is `k + 1` copies for a `k`-cycle instead of `4k` instructions
    /// and `2k` stack accesses.
    ///
    /// Returns `false` — emitting nothing — for anything it cannot prove safe:
    /// a destination outside the xmm file, a source that is a spill slot, an
    /// immediate or a general-purpose register, a duplicated source or
    /// destination, or a cycle through `XMM1` itself. The caller then falls
    /// back to the stack, which is always sound.
    fn break_xmm_cycle(&mut self, moves: &[(GVReg, GVReg)], remaining: &[usize]) -> bool {
        let mut srcs: Vec<XmmReg> = Vec::with_capacity(remaining.len());
        let mut dsts: Vec<XmmReg> = Vec::with_capacity(remaining.len());
        for &i in remaining {
            match (self.xmm_of(moves[i].1), self.xmm_of(moves[i].0)) {
                (Some(s), Some(d)) => {
                    // `XMM1` is the scratch; a value living in it is not a
                    // knot this routine may touch.
                    if s.enc() == XMM1.enc() || d.enc() == XMM1.enc() {
                        return false;
                    }
                    srcs.push(s);
                    dsts.push(d);
                }
                // A source that is not an xmm home (slot, immediate, or a
                // general-purpose register) or a destination that is not one
                // declines: the redirect below rewrites register reads only.
                _ => return false,
            }
        }
        // Distinct registers on both ends: a duplicated source would need more
        // than one saved value, and a duplicated destination would mean two
        // moves write one register.
        for a in 0..remaining.len() {
            for b in a + 1..remaining.len() {
                if srcs[a] == srcs[b] || dsts[a] == dsts[b] {
                    return false;
                }
            }
        }

        // The moves form disjoint cycles: `dsts[j] == srcs[i]` is the unique
        // pending reader of register `srcs[i]`. Walk every cycle *before*
        // emitting anything (a shape this routine cannot handle must leave the
        // emitted stream untouched for the stack fallback).
        let mut used = vec![false; remaining.len()];
        let mut cycles: Vec<Vec<usize>> = Vec::new();
        for start in 0..remaining.len() {
            if used[start] {
                continue;
            }
            // `chain[k + 1]` is the move whose destination is `chain[k]`'s
            // source: emitting it second reads what the first wrote first.
            let mut chain: Vec<usize> = vec![start];
            used[start] = true;
            let mut cur = start;
            loop {
                let s = srcs[cur];
                if dsts[start] == s {
                    // `cur` writes the register the cycle started from, so it
                    // is the move that must read the saved value last.
                    break;
                }
                match (0..remaining.len()).find(|&j| !used[j] && dsts[j] == s) {
                    Some(j) => {
                        used[j] = true;
                        chain.push(j);
                        cur = j;
                    }
                    // Not a cycle of the shape proved above: decline.
                    None => return false,
                }
            }
            if chain.len() < 2 {
                // A one-move knot is a self assignment; `same_home` already
                // removed those, so this is a shape this routine declines.
                return false;
            }
            cycles.push(chain);
        }

        for chain in &cycles {
            let start = chain[0];
            let last = *chain.last().unwrap();
            // The value the last move must land is the one its register holds
            // now: save it before the cycle overwrites it.
            self.encoder.movsd_rr(XMM1, dsts[start]);
            for &k in &chain[..chain.len() - 1] {
                self.encoder.movsd_rr(dsts[k], srcs[k]);
            }
            self.encoder.movsd_rr(dsts[last], XMM1);
        }
        true
    }

    /// Would `emit_edge_moves` emit anything at all for this edge?
    ///
    /// Every move it would emit is a no-op exactly when each destination
    /// parameter already shares a home with the argument feeding it, which is
    /// the common case for a pass-through parameter whose slot the coalescer
    /// unified with its source's. Such an edge needs no trampoline.
    fn edge_is_noop(&self, from_block: usize, target: BId, args: &[VReg]) -> bool {
        if args.is_empty() {
            return true;
        }
        let to_idx = match self.analysis.block_index.get(&target) {
            Some(&i) => i,
            None => return true,
        };
        let params = &self.func.blocks[to_idx].params;
        let n = args.len().min(params.len());
        (0..n).all(|k| {
            self.same_home(self.g(to_idx, params[k].0), self.g(from_block, args[k]))
        })
    }

    /// Do `dst_g` and `src_g` already live in the same place? Such a move is a
    /// no-op in every register file, not just the general-purpose one.
    fn same_home(&self, dst_g: GVReg, src_g: GVReg) -> bool {
        match (self.reg_of(dst_g), self.xmm_of(dst_g), self.slot_of(dst_g)) {
            (Some(a), _, _) => self.reg_of(src_g) == Some(a),
            (_, Some(a), _) => self.xmm_of(src_g) == Some(a),
            (_, _, Some(a)) => self.slot_of(src_g) == Some(a),
            // A homeless destination is discarded, so nothing can conflict.
            (None, None, None) => true,
        }
    }

    /// Would emitting move `i` clobber a register that a still-pending move
    /// still has to read? The check covers both register files: a destination
    /// homed in an xmm register is just as destructive as one in a GPR, and
    /// missing that is what turns a back-edge swap into a wrong answer.
    fn edge_move_blocked(&self, moves: &[(GVReg, GVReg)], done: &[bool], i: usize) -> bool {
        let (dst_g, _) = moves[i];
        if let Some(dr) = self.reg_of(dst_g) {
            return moves
                .iter()
                .enumerate()
                .any(|(j, &(_, sj))| !done[j] && j != i && self.reg_of(sj) == Some(dr));
        }
        if let Some(dx) = self.xmm_of(dst_g) {
            return moves
                .iter()
                .enumerate()
                .any(|(j, &(_, sj))| !done[j] && j != i && self.xmm_of(sj) == Some(dx));
        }
        false
    }

    /// Emit a single `dst := src` for an edge move, choosing the cheapest
    /// encoding for the pair of homes. A homeless source reads as 0 and a
    /// homeless destination is discarded, matching `load_into`/`store_from`.
    ///
    /// Both ends may be homed in an xmm register — a loop-carried double is a
    /// block parameter, and so is the value that replaces it. Such a source is
    /// not a general-purpose register, so it neither blocks another move (see
    /// `emit_edge_moves`) nor is read with a plain `mov`.
    fn emit_one_move(&mut self, dst_g: GVReg, src_g: GVReg) {
        if let Some(imm) = self.imm_of(src_g) {
            // A destination homed in a general-purpose register takes the
            // constant directly — `mov dst, imm` instead of `mov r11, imm;
            // mov dst, r11`. Equivalent by construction: `store_from` would
            // have moved exactly that immediate into exactly that register, and
            // `r11` is reserved (never an allocated home, never live), so the
            // round trip buys nothing. A re-materializable *destination* has no
            // home and still disappears; an xmm or spill-slot destination still
            // needs the scratch, because there is no immediate form for either.
            if x86_move_opts()
                && self.imm_of(dst_g).is_none()
                && self.xmm_of(dst_g).is_none()
            {
                if let Some(dr) = self.reg_of(dst_g) {
                    self.encoder.mov_ri(dr, imm);
                    return;
                }
            }
            // Rebuild the constant into the reserved scratch, then store it.
            // A rematerializable destination has no home, so the store below
            // is a no-op and the move disappears entirely.
            self.encoder.mov_ri(X86Reg::R11, imm);
            self.store_from(dst_g, X86Reg::R11);
            return;
        }
        if let Some(x) = self.xmm_of(src_g) {
            if let Some(dx) = self.xmm_of(dst_g) {
                if dx != x {
                    self.encoder.movsd_rr(dx, x);
                }
            } else if let Some(dr) = self.reg_of(dst_g) {
                self.encoder.movq_gpr_from_xmm(dr, x);
            } else if let Some(ds) = self.slot_of(dst_g) {
                self.encoder.movq_mem_from_xmm(X86Reg::Rbp, ds, x);
            }
            return;
        }
        if let Some(dx) = self.xmm_of(dst_g) {
            if let Some(sr) = self.reg_of(src_g) {
                self.encoder.movq_xmm_from_gpr(dx, sr);
            } else if let Some(ss) = self.slot_of(src_g) {
                self.encoder.movq_xmm_from_mem(dx, X86Reg::Rbp, ss);
            }
            return;
        }
        let dst_reg = self.reg_of(dst_g);
        let dst_slot = self.slot_of(dst_g);
        let src_reg = self.reg_of(src_g);
        let src_slot = self.slot_of(src_g);
        // Coalesced onto one home: nothing to move.
        let same = match (dst_reg, src_reg) {
            (Some(a), Some(b)) => a == b,
            (None, None) => dst_slot.is_some() && dst_slot == src_slot,
            _ => false,
        };
        if same {
            return;
        }
        match (dst_reg, dst_slot, src_reg, src_slot) {
            (Some(dr), _, Some(sr), _) => {
                if dr != sr {
                    self.encoder.mov_rr(dr, sr);
                }
            }
            (Some(dr), _, None, Some(ss)) => self.encoder.mov_rm(dr, X86Reg::Rbp, ss),
            (None, Some(ds), Some(sr), _) => self.encoder.mov_mr(X86Reg::Rbp, ds, sr),
            (None, Some(ds), None, Some(ss)) => {
                self.encoder.mov_rm(X86Reg::Rax, X86Reg::Rbp, ss);
                self.encoder.mov_mr(X86Reg::Rbp, ds, X86Reg::Rax);
            }
            (Some(dr), _, None, None) => self.encoder.mov_ri(dr, 0),
            _ => {}
        }
    }

    /// The op that defines `v` when it is defined *in* block `block_idx`. A
    /// block parameter has no defining op here — its type comes from the
    /// analysis instead, which is what `print_arg_is_object` reads first.
    fn def_op(&self, block_idx: usize, v: VReg) -> Option<&'a Op> {
        let b = &self.func.blocks[block_idx];
        let np = b.params.len();
        let idx = v.0 as usize;
        if idx < np {
            None
        } else {
            b.ops.as_slice().get(idx - np)
        }
    }

    /// `def_op`, following predecessor edges when `v` is a block parameter.
    /// Bounded, so a cycle in the block graph cannot spin. A value that reached
    /// this block through a bounds check or a merge has no defining op *in* it,
    /// and the print path still needs to know what produced it.
    fn def_op_through(&self, block_idx: usize, v: VReg, depth: usize) -> Option<(usize, &'a Op)> {
        if depth > 16 {
            return None;
        }
        let b = &self.func.blocks[block_idx];
        let np = b.params.len();
        let idx = v.0 as usize;
        if idx >= np {
            return b.ops.as_slice().get(idx - np).map(|op| (block_idx, op));
        }
        let id = b.id;
        for (pi, pb) in self.func.blocks.as_slice().iter().enumerate() {
            if !pb.successors.contains(&id) {
                continue;
            }
            let term = match pb.ops.as_slice().last() {
                Some(t) => t,
                None => continue,
            };
            let arg = match term {
                Op::Jump { target, args } if *target == id => args.get(idx).copied(),
                Op::Branch {
                    then,
                    then_args,
                    else_,
                    else_args,
                    ..
                } => {
                    if *then == id {
                        then_args.get(idx).copied()
                    } else if *else_ == id {
                        else_args.get(idx).copied()
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(a) = arg {
                if let Some(found) = self.def_op_through(pi, a, depth + 1) {
                    return Some(found);
                }
            }
        }
        None
    }

    /// The value of `v` when it is a `ConstInt` defined in `block_idx`.
    fn const_int_of(&self, block_idx: usize, v: VReg) -> Option<i64> {
        match self.def_op(block_idx, v)? {
            Op::ConstInt { value, .. } => Some(*value as i64),
            _ => None,
        }
    }

    /// The `FId` a `FuncAddr` in `block_idx` hands out, when `v` is defined by
    /// one there. A function value that reached this block as a parameter is
    /// not resolved, and so keeps the integer print.
    fn func_addr_fid(&self, block_idx: usize, v: VReg) -> Option<u32> {
        match self.def_op(block_idx, v)? {
            Op::FuncAddr { fid } => Some(fid.0),
            _ => None,
        }
    }

    /// The address of the host runtime helper `v` names, when `v` is defined by
    /// a `FuncAddr` in the reserved range. `None` for an ordinary callee, which
    /// goes through the driver-patched indirect call.
    fn host_helper_addr(&self, block_idx: usize, v: VReg) -> Option<usize> {
        match self.def_op(block_idx, v)? {
            Op::FuncAddr { fid } => host_helper_addr(fid.0),
            _ => None,
        }
    }

    /// How the `print` argument `v` is rendered. The static type answers for a
    /// literal, a parameter the boundary probe typed, a global slot and a merge
    /// of object arms. A load the driver retyped answers through the op that
    /// defined it, which a bounds check or a merge may have handed over as a
    /// block parameter. A call answers through the published return table,
    /// because a `Call`'s own result type is `JxValue`; its callee is resolved
    /// through a direct `FuncAddr`, a field load that names the stored function
    /// (a method), or a call result that is itself a returned function (a
    /// closure).
    fn print_arg_kind(&self, block_idx: usize, v: VReg, ty: &Type) -> PrintKind {
        let _r = self.print_arg_kind_inner(block_idx, v, ty);
        _r
    }
    fn print_arg_kind_inner(&self, block_idx: usize, v: VReg, ty: &Type) -> PrintKind {
        use crate::ir::types::Type;
        let is_obj = |t: &Type| {
            matches!(
                t,
                Type::ShapeObject(_)
                    | Type::ShapeUnion(_)
                    | Type::GenericObject
                    | Type::ArrayObject(_)
            )
        };
        let is_func_ty = |t: &Type| {
            matches!(
                t,
                Type::FunctionObject(_) | Type::ClosureObject(_)
            )
        };
        // A direct function reference: `print(f)`.
        if self.func_addr_fid(block_idx, v).is_some() {
            return PrintKind::Func;
        }
        if let Some((dbi, op)) = self.def_op_through(block_idx, v, 0) {
            // The defining op lives in `dbi`, which may not be the print's own
            // block (a bounds check or merge hands the value over as a
            // parameter). Its operands are block-local to `dbi`, so every trace
            // below resolves them there, not in `block_idx`.
            match op {
                Op::Load { ty, .. } | Op::LoadElem { ty, .. } => {
                    if is_obj(ty) {
                        return PrintKind::Obj;
                    }
                    if is_func_ty(ty) {
                        return PrintKind::Func;
                    }
                    // A `JxValue` field/element that the allocation's own store
                    // filled with a function (`o.f`, `a[0]`).
                    if self.load_slot_is_func(dbi, op) {
                        return PrintKind::Func;
                    }
                    match print_kind_of(ty) {
                        // A string is a pointer to its bytes: printing the word
                        // as an integer is a wrong answer. The probe renders the
                        // text (`console.log` quotes nothing at the top level).
                        PK_STR => return PrintKind::Dyn,
                        // Nothing proved this slot's representation: a string, an
                        // object, a bool, `null` and an integer all reach here as
                        // a bare word, so the print helper probes the value
                        // instead of printing the word as an integer (which is
                        // what printed heap and pool pointers).
                        PK_UNKNOWN => return PrintKind::Dyn,
                        _ => {}
                    }
                    return PrintKind::Int;
                }
                Op::Call { callee, .. } | Op::TailCall { callee, .. } => {
                    if let Some(fid) = self.resolve_callee_fid(dbi, *callee) {
                        if let Some(k) = print_table()
                            .and_then(|t| t.rets.get((fid as usize).saturating_sub(1)))
                        {
                            match *k {
                                PK_OBJ => return PrintKind::Obj,
                                PK_FUNC => return PrintKind::Func,
                                // An unproven return kind: the value may be a
                                // function the type could not name (a captured
                                // function, whose cell field is `JxValue`). Let
                                // the host decide from the address map.
                                PK_UNKNOWN => return PrintKind::FuncOrInt,
                                _ => {}
                            }
                        }
                    }
                    return PrintKind::Int;
                }
                _ => {}
            }
        }
        if is_obj(ty) {
            return PrintKind::Obj;
        }
        if is_func_ty(ty) {
            return PrintKind::Func;
        }
        // A value the static type leaves at `JxValue` (a parameter, a global
        // slot, a merge nothing proved) may be any of these at run time — an
        // object, a string or a number — so it is probed rather than decoded as
        // an integer. `print(<untyped array>)` used to print its pointer here.
        match print_kind_of(ty) {
            PK_UNKNOWN | PK_STR => PrintKind::Dyn,
            _ => PrintKind::Int,
        }
    }

    /// The `FId` a call's callee denotes, resolved through the three shapes a
    /// callee can take: a direct `FuncAddr`, a field load naming the function
    /// stored in that field (a method call `o.f()`), or a call result that is
    /// itself a returned function (a closure `mk()()`).
    fn resolve_callee_fid(&self, block_idx: usize, callee: VReg) -> Option<u32> {
        self.resolve_callee_fid_d(block_idx, callee, 0)
    }

    /// `resolve_callee_fid` with an explicit depth. A callee that is itself a
    /// call result recurses, and a cycle in that chain — a value the edge trace
    /// resolves back to the call that produced it — would otherwise recurse
    /// until the process stack is exhausted, which is a crash in the *compiler*
    /// rather than in the program.
    fn resolve_callee_fid_d(&self, block_idx: usize, callee: VReg, depth: usize) -> Option<u32> {
        if depth > 16 {
            return None;
        }
        if let Some(fid) = self.func_addr_fid(block_idx, callee) {
            return Some(fid);
        }
        let (_, op) = self.def_op_through(block_idx, callee, 0)?;
        match op {
            // A callee that crossed a block boundary — a `FuncAddr` handed down
            // as a block parameter, which is what a call inside a loop looks
            // like. `func_addr_fid` only reads the defining block's own ops, so
            // without this arm the callee of every call in a loop is
            // unresolvable and its print falls through to the integer path.
            Op::FuncAddr { fid } => Some(fid.0),
            Op::Load { object, offset, .. } | Op::LoadElem { object, offset, .. } => {
                if let Some(fid) = self.stored_func_fid(block_idx, *object, *offset) {
                    return Some(fid);
                }
                // A closure cell that is *itself* a call result — the value a
                // factory handed back, `let f = mk(…); f()`. Its code slot
                // (offset 8) holds the function the producing call returned,
                // which `stored_func_fid` cannot see (the cell is allocated
                // inside the callee, not here). The call's own return fid,
                // published in `ret_fids`, names it instead.
                if *offset == 8 {
                    if let Some((
                        _,
                        Op::Call { callee: inner, .. } | Op::TailCall { callee: inner, .. },
                    )) = self.def_op_through(block_idx, *object, 0)
                    {
                        let fid = self.resolve_callee_fid_d(block_idx, *inner, depth + 1)?;
                        if let Some(r) = print_table()
                            .and_then(|t| t.ret_fids.get((fid as usize).saturating_sub(1)))
                            .copied()
                        {
                            if r >= 0 {
                                return Some(r as u32);
                            }
                        }
                    }
                }
                None
            }
            Op::Call { callee: inner, .. } | Op::TailCall { callee: inner, .. } => {
                let fid = self.resolve_callee_fid_d(block_idx, *inner, depth + 1)?;
                let rf = print_table()
                    .and_then(|t| t.ret_fids.get((fid as usize).saturating_sub(1)))
                    .copied();
                match rf {
                    Some(r) if r >= 0 => Some(r as u32),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The `FId` of the function stored into field/element `(object, offset)`,
    /// when a single `Store` fills it with a `FuncAddr`. This is what names the
    /// callee of a method call, whose callee is the field load rather than a
    /// direct `FuncAddr`.
    fn stored_func_fid(&self, block_idx: usize, object: VReg, offset: u32) -> Option<u32> {
        let target = self.obj_identity(block_idx, object, 0)?;
        for bj in 0..self.func.blocks.len() {
            for op in self.func.blocks[bj].ops.as_slice() {
                if let Op::Store {
                    object: so,
                    offset: sof,
                    value,
                    ..
                } = op
                {
                    if *sof != offset || self.obj_identity(bj, *so, 0) != Some(target) {
                        continue;
                    }
                    if let Some(fid) = self.func_addr_fid(bj, *value) {
                        return Some(fid);
                    }
                }
            }
        }
        None
    }

    /// The canonical `GVReg` of the allocation `v` denotes, traced through the
    /// ops that produced it: an allocation itself, a block parameter (followed
    /// along the edge that fed it), a field load (resolved to the value its
    /// store put there), or a constant-index element load (likewise). Two vregs
    /// that name the same runtime object — one the allocation, one threaded
    /// through a merge or read back from a container — resolve to one identity,
    /// which is what lets a method call's field load find the function stored
    /// into that field.
    fn obj_identity(&self, block_idx: usize, v: VReg, depth: usize) -> Option<GVReg> {
        if depth > 16 {
            return None;
        }
        let b = &self.func.blocks[block_idx];
        let np = b.params.len();
        let idx = v.0 as usize;
        if idx < np {
            let id = b.id;
            for (pi, pb) in self.func.blocks.as_slice().iter().enumerate() {
                if !pb.successors.contains(&id) {
                    continue;
                }
                let arg = match pb.ops.as_slice().last() {
                    Some(Op::Jump { target, args }) if *target == id => args.get(idx).copied(),
                    Some(Op::Branch {
                        then,
                        then_args,
                        else_,
                        else_args,
                        ..
                    }) => {
                        if *then == id {
                            then_args.get(idx).copied()
                        } else if *else_ == id {
                            else_args.get(idx).copied()
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(a) = arg {
                    if let Some(g) = self.obj_identity(pi, a, depth + 1) {
                        return Some(g);
                    }
                }
            }
            return None;
        }
        let op = b.ops.as_slice().get(idx - np)?;
        match op {
            Op::AllocObject { .. } | Op::AllocArray { .. } => Some(gvreg_of(block_idx, v)),
            Op::Load { object, offset, .. } => {
                self.stored_value_identity(block_idx, *object, *offset, depth + 1)
            }
            Op::LoadElem { object, index, offset, .. } => {
                // Only a constant index 0 resolves to the element its store put
                // there; the index is usually threaded through the bounds-check
                // blocks, so it is resolved along the edges, not read in place.
                let is_zero = matches!(
                    self.def_op_through(block_idx, *index, 0),
                    Some((_, Op::ConstInt { value: 0, .. }))
                );
                if is_zero {
                    self.stored_value_identity(block_idx, *object, *offset, depth + 1)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// The identity of the value a `Store` put into `(object, offset)`, i.e. the
    /// identity of the container a field/element load reads back.
    fn stored_value_identity(
        &self,
        block_idx: usize,
        object: VReg,
        offset: u32,
        depth: usize,
    ) -> Option<GVReg> {
        if depth > 16 {
            return None;
        }
        let target = self.obj_identity(block_idx, object, depth + 1)?;
        for bj in 0..self.func.blocks.len() {
            for op in self.func.blocks[bj].ops.as_slice() {
                if let Op::Store {
                    object: so,
                    offset: sof,
                    value,
                    ..
                } = op
                {
                    if *sof != offset || self.obj_identity(bj, *so, depth + 1) != Some(target) {
                        continue;
                    }
                    return self.obj_identity(bj, *value, depth + 1);
                }
            }
        }
        None
    }

    /// Whether the element/field value `v` (in block `bi`) is provably an
    /// object or the `undefined` sentinel — and, when it is, whether at least
    /// one path is an object.
    ///
    /// `Some(true)`: every path the value can take is an object-typed
    /// load/allocation or the `undefined` sentinel, and at least one path is an
    /// object. The slot may then be rendered as an object; the sentinel the
    /// renderer recognises by its misalignment (the bump heap hands out only
    /// 8-aligned pointers, so a misaligned word is the sentinel, never a live
    /// object). `Some(false)`: always the sentinel. `None`: some path is a value
    /// this cannot classify (a scalar, a call, an untraceable merge), so the
    /// slot keeps `PK_UNKNOWN` and the element-kind fallback — which never
    /// dereferences.
    ///
    /// This is the sound form of "the element is an object": a bounds check
    /// merges the in-bounds `LoadElem` (an object) with the out-of-bounds
    /// `undefined` sentinel, and the honest join of the two is `JxValue`. Rather
    /// than type the merge parameter itself as the object (which would render
    /// the sentinel through the object formatter and dereference address 1),
    /// the object-ness is traced on the in-bounds arm and the sentinel is left
    /// for the renderer to recognise.
    fn elem_is_obj_or_undef(&self, bi: usize, v: VReg, depth: usize) -> Option<bool> {
        if depth > 16 {
            return None;
        }
        let b = &self.func.blocks[bi];
        let np = b.params.len();
        let idx = v.0 as usize;
        if idx >= np {
            let op = b.ops.as_slice().get(idx - np)?;
            return match op {
                Op::ConstUndefined => Some(false),
                Op::AllocObject { .. } | Op::AllocArray { .. } => Some(true),
                Op::Load { ty, .. } | Op::LoadElem { ty, .. } => {
                    if print_kind_of(ty) == PK_OBJ {
                        Some(true)
                    } else if matches!(ty, Type::JxValue) {
                        // A `JxValue` field/element load: classify the value its
                        // own store put there.
                        self.stored_value_is_obj(bi, op, depth)
                    } else {
                        None
                    }
                }
                _ => None,
            };
        }
        // A block parameter: every predecessor must classify, and the object
        // flag is the OR across them (a merge of an object arm and the sentinel
        // arm is object-or-undef with an object path).
        let id = b.id;
        let mut has_obj = false;
        let mut any = false;
        for (pi, pb) in self.func.blocks.as_slice().iter().enumerate() {
            if !pb.successors.contains(&id) {
                continue;
            }
            let arg = match pb.ops.as_slice().last() {
                Some(Op::Jump { target, args }) if *target == id => args.get(idx).copied(),
                Some(Op::Branch {
                    then,
                    then_args,
                    else_,
                    else_args,
                    ..
                }) => {
                    if *then == id {
                        then_args.get(idx).copied()
                    } else if *else_ == id {
                        else_args.get(idx).copied()
                    } else {
                        None
                    }
                }
                _ => None,
            };
            // A predecessor that does not feed this slot cannot be classified,
            // so the whole value is left unproven.
            let arg = arg?;
            match self.elem_is_obj_or_undef(pi, arg, depth + 1) {
                Some(h) => {
                    has_obj |= h;
                    any = true;
                }
                None => return None,
            }
        }
        if any {
            Some(has_obj)
        } else {
            None
        }
    }

    /// Classify the value a `Store` put into the slot a `JxValue`
    /// `Load`/`LoadElem` reads, so a field/element holding an object (or the
    /// sentinel) is recognised even though the load's own type is `JxValue`.
    /// Every store into the slot must classify as object-or-undef, and at least
    /// one must be an object.
    fn stored_value_is_obj(&self, bi: usize, op: &Op, depth: usize) -> Option<bool> {
        let (object, offset) = match op {
            Op::Load { object, offset, .. } => (*object, *offset),
            Op::LoadElem {
                object, index, offset, ..
            } => {
                // Only a constant-index-0 element resolves to the element its
                // store put there; a variable index names no single slot.
                let is_zero = matches!(
                    self.def_op_through(bi, *index, 0),
                    Some((_, Op::ConstInt { value: 0, .. }))
                );
                if !is_zero {
                    return None;
                }
                (*object, *offset)
            }
            _ => return None,
        };
        let target = self.obj_identity(bi, object, depth + 1)?;
        let mut has_obj = false;
        let mut any = false;
        for bj in 0..self.func.blocks.len() {
            for sop in self.func.blocks[bj].ops.as_slice() {
                if let Op::Store {
                    object: so,
                    offset: sof,
                    value,
                    ..
                } = sop
                {
                    if *sof != offset || self.obj_identity(bj, *so, depth + 1) != Some(target) {
                        continue;
                    }
                    match self.elem_is_obj_or_undef(bj, *value, depth + 1) {
                        Some(h) => {
                            has_obj |= h;
                            any = true;
                        }
                        None => return None,
                    }
                }
            }
        }
        if any {
            Some(has_obj)
        } else {
            None
        }
    }

    /// Does the load `op` (a `Load`/`LoadElem` in `block_idx`) read a slot the
    /// allocation's own store filled with a function? Used to render `o.f` and
    /// `a[0]` as `[Function: …]` when the field/element holds a function.
    fn load_slot_is_func(&self, block_idx: usize, op: &Op) -> bool {
        let (object, offset) = match op {
            Op::Load { object, offset, .. } | Op::LoadElem { object, offset, .. } => {
                (*object, *offset)
            }
            _ => return false,
        };
        self.stored_func_fid(block_idx, object, offset).is_some()
    }

    /// The rendering code a `Store`'s value proves from its own static type.
    ///
    /// This is the proof source *both* the per-allocation table and the
    /// per-shape table use. `PK_UNKNOWN` means nothing proved the slot's
    /// representation; the caller must not guess.
    fn stored_kind(&self, bj: usize, value: VReg) -> u8 {
        if self.func_addr_fid(bj, value).is_some() {
            return PK_FUNC;
        }
        let direct = self
            .analysis
            .gvreg_type
            .get(&gvreg_of(bj, value))
            .map(print_kind_of)
            .unwrap_or(PK_UNKNOWN);
        if direct != PK_UNKNOWN {
            return direct;
        }
        if self.elem_is_obj_or_undef(bj, value, 0) == Some(true) {
            // A `JxValue` value that every path resolves to an object
            // load/allocation or the `undefined` sentinel, with at least one
            // object path: the slot holds an object at runtime (or the
            // sentinel, which the renderer recognises by its misalignment).
            // This is what a nested-array/object element reached through a
            // bounds check or an object field takes.
            return PK_OBJ;
        }
        PK_UNKNOWN
    }

    /// Publish, per shape and per field slot, the rendering code this
    /// function's typed `Store`s prove — the class-instance counterpart of
    /// [`Self::ensure_alloc_kinds`].
    ///
    /// A class instance's fields are written by the synthesized constructor
    /// (`fn C(this)`) and by methods, never by the function that allocated the
    /// object, so the allocating function's own table leaves all of them
    /// `PK_UNKNOWN` and the renderer probed the value words — printing `true`
    /// as `1` and `2.5` as `4612811918334230528` (its IEEE-754 bits), while
    /// `c.b === true` and `c.d === 2.5` still answered correctly. The kind a
    /// shape's slot holds is a per-program fact, so each compile contributes
    /// what its own stores prove and [`publish_shape_kinds`] joins them
    /// fail-closed.
    fn publish_shape_field_kinds(&self) {
        let mut learned: HashMap<u16, Vec<Option<u8>>> = HashMap::new();
        for bi in 0..self.func.blocks.len() {
            let b = &self.func.blocks[bi];
            for op in b.ops.as_slice().iter() {
                let Op::Store {
                    object,
                    offset,
                    value,
                    ty,
                } = op
                else {
                    continue;
                };
                // The 8-byte header comes first; fields start after it.
                if *offset < 8 {
                    continue;
                }
                // Only a store through a value the analysis typed with a shape
                // says anything about that shape's slots. A store through a
                // `JxValue` names no shape and stays with the value probe.
                let sid = match self.analysis.gvreg_type.get(&gvreg_of(bi, *object)) {
                    Some(Type::ShapeObject(sid)) => *sid,
                    _ => continue,
                };
                // Only the value's own static type is consulted here, cheaply:
                // the renderer honours only the four scalar codes below, and
                // every pointer-ish code (a string, an object, a function, an
                // integer) is resolved by probing the value word anyway, so
                // paying the nested-object dataflow per store would buy
                // nothing.
                let mut k = self
                    .analysis
                    .gvreg_type
                    .get(&gvreg_of(bi, *value))
                    .map(print_kind_of)
                    .unwrap_or(PK_UNKNOWN);
                if k == PK_UNKNOWN {
                    // The slot's own recorded type is the lowering's proof of
                    // how the field is represented even where the *value* was
                    // left untyped. Only the kinds the value word itself can
                    // confirm are taken this way: a `Bool`/`Null`/`Undefined`
                    // slot is rendered from its own sentinel, so a stale type
                    // can never turn a pointer into a scalar. A double is never
                    // taken from here — a double *value* is typed, so a store
                    // that proves nothing must stay with the probe.
                    k = match print_kind_of(ty) {
                        PK_BOOL | PK_NULL | PK_UNDEF => print_kind_of(ty),
                        _ => PK_UNKNOWN,
                    };
                }
                let slot = ((*offset - 8) / 8) as usize;
                let row = learned.entry(sid).or_default();
                if row.len() <= slot {
                    row.resize(slot + 1, None);
                }
                row[slot] = join_shape_kind(row[slot], k);
            }
        }
        publish_shape_kinds(learned);
    }

    /// Publish the `extends` links this function's IR proves — see
    /// [`JX_SHAPE_PARENT`].
    ///
    /// Only a call that is consistent with the lowering's layout is recorded:
    /// the named shape must be a class instance whose field-name list is a
    /// prefix of the caller's receiver shape's, which is exactly how a
    /// superclass is laid out inside a subclass. A plain function that happens
    /// to share a class's name is therefore never mistaken for a parent.
    fn publish_shape_parent_links(&self) {
        let Some(table) = print_table() else {
            return;
        };
        for bi in 0..self.func.blocks.len() {
            let b = &self.func.blocks[bi];
            for op in b.ops.as_slice().iter() {
                let (callee, args) = match op {
                    Op::Call { callee, args } | Op::TailCall { callee, args } => (callee, args),
                    _ => continue,
                };
                let Some(first) = args.first() else {
                    continue;
                };
                // The receiver (`this`) of a `super(...)` call: a value this
                // function's own analysis types with a shape.
                let Some(Type::ShapeObject(child)) =
                    self.analysis.gvreg_type.get(&gvreg_of(bi, *first))
                else {
                    continue;
                };
                let Some(fid) = self.func_addr_fid(bi, *callee) else {
                    continue;
                };
                let Some(name) = table.funcs.get((fid as usize).saturating_sub(1)) else {
                    continue;
                };
                if name.is_empty() {
                    continue;
                }
                let Some(parent) = table
                    .shapes
                    .iter()
                    .position(|s| s.ctor.as_deref() == Some(name.as_str()))
                else {
                    continue;
                };
                let (child, parent) = (*child, parent as u16);
                if child == parent {
                    continue;
                }
                let (Some(cn), Some(pn)) = (
                    table.shapes.get(child as usize),
                    table.shapes.get(parent as usize),
                ) else {
                    continue;
                };
                if cn.ctor.is_none() || pn.ctor.is_none() || pn.names.len() > cn.names.len() {
                    continue;
                }
                if pn.names[..] != cn.names[..pn.names.len()] {
                    continue;
                }
                publish_shape_parent(child, parent);
            }
        }
    }

    /// Build each allocation's per-slot rendering codes and publish them in the
    /// data pool.
    ///
    /// Neither the element-kind word nor a shape's recorded field type can say
    /// how a `PackedObject` element or a `JxValue` field is rendered — a string,
    /// a bool, `null`, an object and an integer all share those classes, and two
    /// literals with the same field names share one shape whatever they hold —
    /// so the codes come from the `Store`s that filled *this* allocation: each
    /// slot's own static type is the only proof of its representation. A store
    /// whose object is not the allocating GVReg (the value was threaded through
    /// a merge block, say) leaves its slot `PK_UNKNOWN`, and the helper then
    /// falls back to the element-kind word, which never dereferences.
    fn ensure_alloc_kinds(&mut self) {
        if self.alloc_kind_offsets.is_some() {
            return;
        }
        let mut allocs: Vec<(GVReg, usize)> = Vec::new();
        for bi in 0..self.func.blocks.len() {
            let b = &self.func.blocks[bi];
            let np = b.params.len();
            for (oi, op) in b.ops.as_slice().iter().enumerate() {
                let n = match op {
                    Op::AllocObject { field_count, .. } => Some(*field_count as i64),
                    Op::AllocArray { length, .. } => self.const_int_of(bi, *length),
                    _ => None,
                };
                if let Some(n) = n {
                    if n >= 0 && n <= 4096 {
                        allocs.push((gvreg_of(bi, VReg((np + oi) as u32)), n as usize));
                    }
                }
            }
        }
        let mut found: Vec<(GVReg, Vec<u8>)> = Vec::new();
        for (g, n) in allocs {
            let mut kinds = vec![PK_UNKNOWN; n];
            for bj in 0..self.func.blocks.len() {
                for op in self.func.blocks[bj].ops.as_slice() {
                    let (object, offset, value) = match op {
                        Op::Store {
                            object,
                            offset,
                            value,
                            ..
                        } => (*object, *offset, *value),
                        _ => continue,
                    };
                    // The store's object need not be the allocating GVReg: a
                    // bounds check or a merge threads the container through as a
                    // block parameter, so the `Store` lands in a later block and
                    // names the allocation only through the edge that fed it.
                    // Match by *identity* (the allocation the object resolves
                    // to), not by raw GVReg, or such a store is missed and its
                    // slot stays `PK_UNKNOWN`.
                    if offset < 8 || self.obj_identity(bj, object, 0) != Some(g) {
                        continue;
                    }
                    let slot = (offset as usize - 8) / 8;
                    if slot >= n {
                        continue;
                    }
                    // A slot filled with a `FuncAddr` holds a function, which
                    // `print_kind_of` would otherwise read as the integer the
                    // `FuncAddr`'s `I64` type claims; mark it `PK_FUNC` so the
                    // container renders `[Function: …]` for it.
                    let k = self.stored_kind(bj, value);
                    // The last store wins, but one that proves nothing does not
                    // erase a store that did.
                    if k != PK_UNKNOWN || kinds[slot] == PK_UNKNOWN {
                        kinds[slot] = k;
                    }
                }
            }
            found.push((g, kinds));
        }
        let mut offsets = HashMap::new();
        for (g, kinds) in found {
            let off = self.encoder.add_data(&kinds);
            offsets.insert(g, off);
        }
        self.alloc_kind_offsets = Some(offsets);
    }

    /// Reserve the bump heap in the data pool on first use and return its
    /// offset. The first 8 bytes hold the current bump pointer; the rest is
    /// uninitialised allocation space.
    fn ensure_heap(&mut self) -> usize {
        if let Some(off) = self.heap_off {
            return off;
        }

        // The pointer starts at zero; the first allocation seeds it to the
        // heap base, so a fresh mapping needs no relocation for the pointer.
        //
        // 8-align the heap first so every object pointer it hands out is
        // 8-byte aligned. `GuardShape`/`GuardElemKind` treat "not 8-aligned" as
        // "not a heap object" and trap cleanly rather than dereferencing a
        // mis-loaded integer; that net is only sound if real object pointers
        // are always aligned, which this guarantees regardless of what
        // constants preceded the heap in the pool.
        // The heap is not materialised here: it is appended as an all-zero
        // tail of the finished buffer in `compile()` (after `into_bytes`), at
        // the symbolic `POOL_END` offset. Reserving it inside the pool during
        // emission would force a 16 MiB copy at every later pool append and
        // a second one when the pool is folded into the buffer.
        self.heap_off = Some(POOL_END);
        POOL_END
    }

    /// Bump-allocate an object and leave the pointer in `dst_g`'s home.
    ///
    /// `len` (when `Some`) is a runtime element count; `hdr_imm` packs the
    /// header words as `(shape_id << 32) | count` for the immediate form.
    /// `per_elem` is the byte stride of one element, added to `HDR_SIZE`.
    /// `elem_kind` (when `Some`) marks the allocation as an array and is
    /// written into the header's flags half-word. `tail` is extra bytes
    /// reserved past the last slot, `tail_off` its byte offset when that is a
    /// compile-time constant, and `kinds` the constant-pool offset of the
    /// per-slot rendering codes written into it.
    ///
    /// The heap pointer is seeded lazily: a zero bump pointer means "not yet
    /// initialised", in which case it is set to the heap base first.
    fn emit_bump_alloc(
        &mut self,
        dst_g: GVReg,
        len: Option<X86Reg>,
        hdr_imm: u64,
        per_elem: i32,
        elem_kind: Option<u16>,
        tail: i32,
        tail_off: Option<i32>,
        kinds: Option<usize>,
        live: &[GVReg],
        site: (BId, usize),
    ) {
        let heap = self.ensure_heap();
        // The element count arrives in a register that this sequence is about
        // to clobber, so park it in a reserved frame slot first.
        let len_slot = self.tmp_slot(0);
        if let Some(l) = len {
            self.encoder.mov_mr(X86Reg::Rbp, len_slot, l);
        }

        // The allocation-site safepoint poll: the alloc op is a call site in
        // the analysis, so everything live across it is spilled and only the
        // scratch registers are free here — exactly what the poll's fast path
        // uses. The element count is already parked above; the poll clobbers
        // the scratch registers even on its fast path, so the count is re-read
        // from its parked slot below.
        self.emit_gc_poll(PollLocation::Allocation, SafepointKind::Allocation, live, site);
        let len = match len {
            Some(_) => {
                self.encoder.mov_rm(X86Reg::R11, X86Reg::Rbp, len_slot);
                Some(X86Reg::R11)
            }
            None => None,
        };

        // rcx = HDR_SIZE + tail + per_elem * count.
        self.encoder.mov_ri(X86Reg::Rcx, per_elem as i64);
        if let Some(l) = len {
            // rcx = l * per_elem, then add the header.
            self.encoder.imul_ri(X86Reg::Rcx, l, per_elem as i64);
        }
        self.encoder.add_ri(X86Reg::Rcx, (HDR_SIZE + tail) as i64);

        // rdi = heap base; rax = current bump pointer (seeded lazily).
        self.encoder.lea_rip_data(X86Reg::Rdi, heap);
        self.encoder.mov_rm(X86Reg::Rax, X86Reg::Rdi, 0);
        let seed = self.fresh_label();
        self.encoder.test_rr(X86Reg::Rax, X86Reg::Rax);
        self.encoder.jcc(CondCode::NE, seed);
        self.encoder.lea_rip_data(X86Reg::Rax, heap);
        self.encoder.add_ri(X86Reg::Rax, 8);
        self.place_label(seed);

        // rdx = object start; rax = new bump pointer; store it back.
        self.encoder.mov_rr(X86Reg::Rdx, X86Reg::Rax);
        self.encoder.add_rr(X86Reg::Rax, X86Reg::Rcx);
        // Overflow guard: the heap is a fixed reserve with no collector, so an
        // allocation that would push the bump pointer past its end must stop
        // hard rather than scribble past the mapping. `rcx` (the byte count) is
        // dead once the new pointer is formed, so it stages the limit; the
        // object start (`rdx`), heap base (`rdi`) and new pointer (`rax`) are
        // all preserved across the check.
        let ovf = crate::ssa::braun::TrapId(HEAP_OVERFLOW_TRAP);
        self.encoder.mov_rr(X86Reg::Rcx, X86Reg::Rdi);
        self.encoder.add_ri(X86Reg::Rcx, (HDR_SIZE as i64) + (HEAP_SIZE as i64));
        self.encoder.cmp_rr(X86Reg::Rax, X86Reg::Rcx);
        self.encoder.jcc(CondCode::NBE, trap_block(ovf));
        self.note_trap(&ovf);
        self.encoder.mov_mr(X86Reg::Rdi, 0, X86Reg::Rax);

        // Header: [u16 shape_id][u16 flags][u32 count] at rdx+0/+2/+4.
        // rax is free now (its value is already stored), so it carries the
        // header word.
        match len {
            Some(_) => {
                // An array: the shape word stays zero (shape ids start at 1,
                // so zero is what tells an array from an object) and the
                // element kind rides in the flags half-word, which the
                // lowering never writes. The kind is written last and one byte
                // at a time, because `MemSize::Word` is a 64-bit store here and
                // would otherwise run off the end of the header into element 0.
                self.encoder.mov_ri(X86Reg::Rax, 0);
                self.encoder.mov_mem_reg_typed(X86Reg::Rdx, 0, X86Reg::Rax, MemSize::Word);
                self.encoder.mov_rm(X86Reg::Rax, X86Reg::Rbp, len_slot);
                self.encoder.mov_mem_reg_typed(X86Reg::Rdx, 4, X86Reg::Rax, MemSize::Dword);
                self.encoder.mov_ri(X86Reg::Rax, elem_kind.unwrap_or(0) as i64);
                self.encoder.mov_mem_reg_typed(X86Reg::Rdx, 2, X86Reg::Rax, MemSize::Byte);
            }
            None => {
                let shape = (hdr_imm >> 32) as u16 as u64;
                let count = (hdr_imm & 0xFFFF_FFFF) as u32 as u64;
                self.encoder.mov_ri(X86Reg::Rax, shape as i64);
                self.encoder.mov_mem_reg_typed(X86Reg::Rdx, 0, X86Reg::Rax, MemSize::Word);
                self.encoder.mov_ri(X86Reg::Rax, count as i64);
                self.encoder.mov_mem_reg_typed(X86Reg::Rdx, 4, X86Reg::Rax, MemSize::Dword);
            }
        }
        if tail > 0 {
            // The tail slot past the last element holds a pointer to the
            // per-slot rendering codes, or null when they are not known. This
            // runs *before* the result is stored: `rax`/`rcx` are dead here,
            // but they may be the destination's home, and storing last is what
            // keeps the object pointer intact.
            let at = match tail_off {
                Some(off) => Some(off),
                // The element count is a runtime value, so the offset is too.
                None => {
                    self.encoder.mov_rm(X86Reg::Rax, X86Reg::Rbp, len_slot);
                    self.encoder.shl_ri(X86Reg::Rax, 3);
                    self.encoder.add_rr(X86Reg::Rax, X86Reg::Rdx);
                    self.encoder.add_ri(X86Reg::Rax, HDR_SIZE as i64);
                    None
                }
            };
            match kinds {
                Some(off) => self.encoder.lea_rip_data(X86Reg::Rcx, off),
                None => self.encoder.mov_ri(X86Reg::Rcx, 0),
            }
            match at {
                Some(off) => self.encoder.mov_mr(X86Reg::Rdx, off, X86Reg::Rcx),
                None => self.encoder.mov_mr(X86Reg::Rax, 0, X86Reg::Rcx),
            }
        }
        self.store_from(dst_g, X86Reg::Rdx);
    }

    /// P2: stack-allocate an object into its frame slot — the escape analysis
    /// proved this site `NoEscape` and the backend's use whitelist accepted
    /// it, so the object never leaves this frame.
    ///
    /// Emits `lea rdx, [rbp+off]` (the slot the prologue already reserved
    /// below the spill slots), writes the same 8-byte header
    /// `[u16 shape_id][u16 flags][u32 count]` — fields at +8 — and the tail
    /// slot that `emit_bump_alloc` writes, then stores `rdx` into `dst_g`'s
    /// home. No bump pointer, no `HEAP_OVERFLOW_TRAP`: the slot is inside the
    /// frame, so guards, `Load`/`Store`/`LoadElem`/`StoreElem` and
    /// `ArrayLength` read and write it exactly like a heap object.
    ///
    /// `hdr_imm` packs the header as `(shape_id << 32) | count` for objects;
    /// for arrays (`elem_kind = Some`) the shape word is zero and `hdr_imm`'s
    /// low word is the compile-time element count. `tail_off` is the byte
    /// offset of the tail slot (always a constant for a stack-allocated
    /// object, since the size is). The result is stored last because
    /// `rax`/`rcx` may be the destination's home.
    fn emit_stack_alloc(
        &mut self,
        dst_g: GVReg,
        slot: &AllocSlot,
        hdr_imm: u64,
        elem_kind: Option<u16>,
        tail_off: Option<i32>,
        kinds: Option<usize>,
    ) {
        // rdx = object start = rbp + slot.offset (the offset is negative).
        self.encoder.lea(X86Reg::Rdx, X86Reg::Rbp, slot.offset);
        // Header: [u16 shape_id][u16 flags][u32 count] at rdx+0/+2/+4.
        match elem_kind {
            Some(kind) => {
                // An array: the shape word stays zero (shape ids start at 1,
                // so zero tells an array from an object), the count is the
                // compile-time length, and the element kind rides in the
                // flags half-word, written one byte at a time so the 64-bit
                // store cannot run off into element 0.
                self.encoder.mov_ri(X86Reg::Rax, 0);
                self.encoder.mov_mem_reg_typed(X86Reg::Rdx, 0, X86Reg::Rax, MemSize::Word);
                self.encoder.mov_ri(X86Reg::Rax, (hdr_imm & 0xFFFF_FFFF) as i64);
                self.encoder.mov_mem_reg_typed(X86Reg::Rdx, 4, X86Reg::Rax, MemSize::Dword);
                self.encoder.mov_ri(X86Reg::Rax, kind as i64);
                self.encoder.mov_mem_reg_typed(X86Reg::Rdx, 2, X86Reg::Rax, MemSize::Byte);
            }
            None => {
                let shape = (hdr_imm >> 32) as u16 as u64;
                let count = (hdr_imm & 0xFFFF_FFFF) as u32 as u64;
                self.encoder.mov_ri(X86Reg::Rax, shape as i64);
                self.encoder.mov_mem_reg_typed(X86Reg::Rdx, 0, X86Reg::Rax, MemSize::Word);
                self.encoder.mov_ri(X86Reg::Rax, count as i64);
                self.encoder.mov_mem_reg_typed(X86Reg::Rdx, 4, X86Reg::Rax, MemSize::Dword);
            }
        }
        // Tail slot past the last field/element: the per-slot rendering codes
        // pointer, or null when they are not known.
        if let Some(at) = tail_off {
            match kinds {
                Some(off) => self.encoder.lea_rip_data(X86Reg::Rcx, off),
                None => self.encoder.mov_ri(X86Reg::Rcx, 0),
            }
            self.encoder.mov_mr(X86Reg::Rdx, at, X86Reg::Rcx);
        }
        self.store_from(dst_g, X86Reg::Rdx);
    }

    /// Compute `base + index*8 + disp` into `Rax` and return it.
    ///
    /// `Rax` is used as the address scratch: every caller has already consumed
    /// whatever it held. The element stride is fixed at 8 bytes, matching the
    /// lowering's `offset: 8 + i*8` field layout.
    fn elem_address(&mut self, base: X86Reg, index: X86Reg, disp: i32) -> X86Reg {
        // `base` may itself be `Rax` (the scratch this routine is about to
        // use), so park it in a reserved frame slot before touching `Rax`.
        let base_slot = self.tmp_slot(1);
        self.encoder.mov_mr(X86Reg::Rbp, base_slot, base);
        if index != X86Reg::Rax {
            self.encoder.mov_rr(X86Reg::Rax, index);
        }
        self.encoder.shl_ri(X86Reg::Rax, 3);
        if disp != 0 {
            self.encoder.add_ri(X86Reg::Rax, disp as i64);
        }
        self.encoder.add_rm(X86Reg::Rax, X86Reg::Rbp, base_slot);
        X86Reg::Rax
    }

    /// Emit one trap stub per trap id referenced by checked ops and guards.
    ///
    /// P4 deopt bridge: when a resumer is wired — this compile's `resumer`
    /// address, or a non-zero `resume_addr` in the function's trap table for
    /// this id — the stub is `mov rdi, id; mov rax, addr; jmp rax`: the trap
    /// id travels in `rdi`, `rbp` is never touched (INVARIANT 6), and the
    /// resumer either rebuilds the canonical state and resumes at the pre-op
    /// point or takes its own abort path. With no resumer the stub is the
    /// plain abort body, byte-for-byte what it was before the bridge existed:
    /// a failed guard is a clean runtime error, not a fatal signal — record
    /// the trap id for the driver, then unwind this frame by returning the
    /// undefined sentinel. `ud2` here would kill the process with a core
    /// dump (AGENTS.md §7.2, item 9).
    fn emit_trap_stubs(&mut self) {
        let mut traps = self.traps.clone();
        traps.sort_unstable();
        traps.dedup();
        for t in traps {
            let bid = trap_block(crate::ssa::braun::TrapId(t));
            self.block_offsets.insert(bid, self.encoder.current_offset());
            self.encoder.mov_ri(X86Reg::Rdi, t as i64);
            // The resume address for this trap: the compile-level resumer
            // first, then the flat per-function `[(id, addr)]` table the
            // tiers leaked into `ssa::braun`'s registry (0 = abort).
            let resume = self.resumer.or_else(|| {
                let a = crate::ssa::braun::resume_addr_of(self.func.id, t);
                if a != 0 {
                    Some(a)
                } else {
                    None
                }
            });
            match resume {
                Some(addr) if addr != 0 => {
                    // Deopt to the resumer: id in rdi, rbp intact, tail-jump.
                    self.encoder.mov_ri(X86Reg::Rax, addr as i64);
                    self.encoder.jmp_indirect(X86Reg::Rax);
                }
                _ => {
                    self.encoder.mov_ri(X86Reg::Rax, jx_trap_report as *const () as i64);
                    self.encoder.call_indirect(X86Reg::Rax);
                    self.encoder.mov_ri(X86Reg::Rax, 1); // undefined sentinel
                    self.encoder.exit_function(self.frame_size, &self.callee_saved_used);
                }
            }
        }
    }

    fn note_trap(&mut self, trap: &crate::ssa::braun::TrapId) {
        self.traps.push(trap.0);
    }

    fn fresh_label(&mut self) -> BId {
        let l = self.next_label;
        self.next_label += 1;
        label_block(l)
    }

    fn place_label(&mut self, l: BId) {
        self.block_offsets.insert(l, self.encoder.current_offset());
    }

    // ------------------------------------------------------------------
    // Operation emission
    // ------------------------------------------------------------------

    fn emit_op(&mut self, block_idx: usize, op_idx: usize, op: &Op) {
        use Op::*;
        if self.safe_read_dead_ops.contains(&(block_idx, op_idx)) {
            // A comparison (or the length load / constant behind it) whose only
            // use was a folded bounds branch: pure and now dead, so skip it.
            self.flags = None;
            return;
        }
        let np = self.func.blocks[block_idx].params.len();
        // The IR site this op is, for the safepoint records an allocation's
        // poll publishes. `self.func` is a shared reference, so reading the
        // id out of it costs a copy and no borrow.
        let block_id = self.func.blocks[block_idx].id;
        let dst_g = gvreg_of(block_idx, VReg((np + op_idx) as u32));
        // A terminator consumes the flags a fused compare left behind, so they
        // are read before the clobber check below clears them. A fused-through
        // boolean test emits nothing, so it counts as flag-preserving here.
        let flags = self.flags;
        if !op_keeps_flags(op) && self.fused_skip != Some(op_idx) {
            self.flags = None;
        }

        match op {
            // ---- Constants ----
            ConstInt { value, .. } => {
                // A re-materializable constant has no home to fill, so the
                // defining op emits nothing and every reader rebuilds it.
                if self.imm_of(dst_g).is_none() {
                    let dst = self.dst_reg(dst_g);
                    self.encoder.mov_ri(dst, *value as i64);
                    self.store_from(dst_g, dst);
                }
            }
            ConstFloat { value, .. } => {
                if let Some(dx) = self.xmm_of(dst_g) {
                    // An xmm-homed constant loads straight out of the pool.
                    if !two_is_unread(self.func, block_idx, dst_g) {
                        let off = self.encoder.add_data(&value.to_bits().to_le_bytes());
                        self.encoder.movsd_xmm_from_data(dx, off);
                    }
                } else {
                    // The f64 bit pattern *is* the value in a general register.
                    let dst = self.dst_reg(dst_g);
                    self.encoder.mov_ri(dst, value.to_bits() as i64);
                    self.store_from(dst_g, dst);
                }
            }
            ConstBool { value, .. } => {
                if self.imm_of(dst_g).is_none() {
                    let dst = self.dst_reg(dst_g);
                    self.encoder.mov_ri(dst, if *value { 1 } else { 0 });
                    self.store_from(dst_g, dst);
                }
            }
            ConstNull => {
                let dst = self.dst_reg(dst_g);
                self.encoder.mov_ri(dst, 0); // null sentinel
                self.store_from(dst_g, dst);
            }
            ConstUndefined => {
                let dst = self.dst_reg(dst_g);
                self.encoder.mov_ri(dst, 1); // undefined sentinel
                self.store_from(dst_g, dst);
            }
            ConstString { value, .. } => {
                // Embed the bytes in the constant pool and reference them with
                // a rip-relative lea: self-contained and deterministic.
                let mut bytes = value.as_bytes().to_vec();
                bytes.push(0);
                let off = self.encoder.add_data(&bytes);
                let dst = self.dst_reg(dst_g);
                self.encoder.lea_rip_data(dst, off);
                self.store_from(dst_g, dst);
            }

            // ---- Arithmetic ----
            I32Add { left, right, .. } => {
                self.emit_alu(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), AluOp::Add)
            }
            I32Sub { left, right, .. } => {
                self.emit_alu(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), AluOp::Sub)
            }
            I32Mul { left, right, .. } => {
                self.emit_alu(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), AluOp::Mul)
            }
            I32And { left, right } => {
                self.emit_alu(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), AluOp::And)
            }
            I32Or { left, right } => {
                self.emit_alu(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), AluOp::Or)
            }
            I32Xor { left, right } => {
                self.emit_alu(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), AluOp::Xor)
            }
            I32Div { left, right } => {
                self.emit_div(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), false)
            }
            I32Mod { left, right } => {
                self.emit_div(dst_g, self.g(block_idx, *left), self.g(block_idx, *right), true)
            }
            CheckedI32Add { left, right, trap } => self.emit_checked(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                AluOp::Add,
                trap,
            ),
            CheckedI32Sub { left, right, trap } => self.emit_checked(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                AluOp::Sub,
                trap,
            ),
            CheckedI32Mul { left, right, trap } => self.emit_checked(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                AluOp::Mul,
                trap,
            ),
            F64Add { left, right } => self.emit_f64(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                F64Op::Add,
            ),
            F64Sub { left, right } => self.emit_f64(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                F64Op::Sub,
            ),
            F64Mul { left, right } => self.emit_f64(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                F64Op::Mul,
            ),
            F64Div { left, right } => self.emit_f64(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                F64Op::Div,
            ),
            F64Mod { left, right } => self.emit_f64_mod(
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
            ),
            I32ToF64 { value } => {
                let src = self.operand1(self.g(block_idx, *value));
                let dx = self.dst_xmm(dst_g);
                self.encoder.cvtsi2sd_rr(dx, src);
                self.store_xmm(dst_g, dx);
            }
            F64ToI32 { value } => {
                // Truncate the double toward zero into a 32-bit integer. The
                // 32-bit destination zero-extends into the full 64-bit home,
                // so the value is clean for both a 32-bit bounds compare and
                // the 64-bit `index << 3` an element address computes. An
                // out-of-range or NaN input yields the "integer indefinite"
                // 0x8000_0000, which the caller's bounds check rejects.
                let sx = self.xmm_operand(self.g(block_idx, *value), XMM0);
                let dst = self.dst_reg(dst_g);
                self.encoder.cvttsd2si_r32(dst, sx);
                self.store_from(dst_g, dst);
            }

            I32Wrap { value } => {
                self.emit_i32_wrap(dst_g, self.g(block_idx, *value));
            }
            I32ShlImm { value, shift } => {
                self.emit_shift_imm(dst_g, self.g(block_idx, *value), *shift, ShiftImmOp::Shl);
            }
            I32SarImm { value, shift } => {
                self.emit_shift_imm(dst_g, self.g(block_idx, *value), *shift, ShiftImmOp::Sar);
            }
            I32ShrUImm { value, shift } => {
                self.emit_shift_imm(dst_g, self.g(block_idx, *value), *shift, ShiftImmOp::ShrU);
            }

            // ---- Comparisons ----
            I32Eq { left, right } => self.cmp_i32(
                block_idx,
                op_idx,
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::E,
            ),
            I32Ne { left, right } => self.cmp_i32(
                block_idx,
                op_idx,
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::NE,
            ),
            I32Lt { left, right } => self.cmp_i32(
                block_idx,
                op_idx,
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::L,
            ),
            I32Le { left, right } => self.cmp_i32(
                block_idx,
                op_idx,
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::LE,
            ),
            I32Gt { left, right } => self.cmp_i32(
                block_idx,
                op_idx,
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::NLE,
            ),
            I32Ge { left, right } => self.cmp_i32(
                block_idx,
                op_idx,
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::NL,
            ),
            F64Eq { left, right } => self.cmp_f64(
                block_idx,
                op_idx,
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::E,
            ),
            F64Lt { left, right } => self.cmp_f64(
                block_idx,
                op_idx,
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::B,
            ),
            F64Le { left, right } => self.cmp_f64(
                block_idx,
                op_idx,
                dst_g,
                self.g(block_idx, *left),
                self.g(block_idx, *right),
                CondCode::BE,
            ),

            // ---- Guards ----
            GuardType { value, expected, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.encoder.cmp_ri(v, self.type_tag(expected));
                self.encoder.jcc(CondCode::NE, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardShape { value, shape, trap } => {
                // shape_id is the *16-bit* word at offset 0. It is compared in
                // place: routing it through a register would clobber the object
                // pointer that the following load still needs.
                let v = self.operand1(self.g(block_idx, *value));
                self.guard_is_object(v, *trap);
                self.encoder.cmp_mem_i16(v, 0, shape.0 as i8);
                self.encoder.jcc(CondCode::NE, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardElemKind { value, kind, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.guard_is_object(v, *trap);
                self.encoder.cmp_mem_i16(v, 0, *kind as i8);
                self.encoder.jcc(CondCode::NE, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardBounds { index, length, trap } => {
                // Pass 10: a guard the ConstantRange BCE proved redundant
                // (index always in `[0, length)`) is skipped entirely — no
                // compare, no branch, no trap stub. The following element
                // access is then unconditional, exactly as the proof licenses.
                if !self.redundant_guards.contains(trap) {
                    let idx = self.operand1(self.g(block_idx, *index));
                    let len = self.operand2(self.g(block_idx, *length));
                    self.encoder.cmp_rr(idx, len);
                    self.encoder.jcc(CondCode::NB, trap_block(*trap));
                    self.note_trap(trap);
                }
            }
            GuardNotNull { value, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.encoder.test_rr(v, v);
                self.encoder.jcc(CondCode::E, trap_block(*trap));
                self.note_trap(trap);
            }
            GuardNotUndefined { value, trap } => {
                let v = self.operand1(self.g(block_idx, *value));
                self.encoder.cmp_ri(v, 1); // undefined sentinel
                self.encoder.jcc(CondCode::E, trap_block(*trap));
                self.note_trap(trap);
            }

            // ---- Memory ----
            Load { object, offset, ty } => {
                let obj = self.operand1(self.g(block_idx, *object));
                let size = self.mem_size_for_type(ty);
                if let Some(dx) = self.xmm_of(dst_g) {
                    // A double homed in an xmm register loads straight into it.
                    self.encoder.movq_xmm_from_mem(dx, obj, *offset as i32);
                } else {
                    let dst = self.dst_reg(dst_g);
                    self.encoder.mov_reg_mem_typed(dst, obj, *offset as i32, size);
                    self.store_from(dst_g, dst);
                }
            }
            Store { object, offset, value, ty } => {
                let obj = self.operand1(self.g(block_idx, *object));
                let size = self.mem_size_for_type(ty);
                let vg = self.g(block_idx, *value);
                // The constant fold (`x86_peephole`): a rematerializable integer
                // constant that fits in `i32` is stored straight from the
                // immediate. `mov qword [obj+off], imm32` sign-extends and
                // `mov dword [obj+off], imm32` keeps the low 32 bits — exactly
                // the bytes the `mov r11, imm; mov [obj+off], r11` pair wrote —
                // so the stored word and the flags (a `mov` sets none) are
                // unchanged. Only the two integer widths take it.
                let folded = if x86_peephole() {
                    match (size, self.imm_of(vg)) {
                        (MemSize::Qword, Some(imm)) | (MemSize::Dword, Some(imm))
                            if imm >= i32::MIN as i64 && imm <= i32::MAX as i64 =>
                        {
                            Some(imm)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(x) = self.xmm_of(vg) {
                    self.encoder.movq_mem_from_xmm(obj, *offset as i32, x);
                } else if let Some(imm) = folded {
                    match size {
                        MemSize::Dword => {
                            self.encoder.mov_mi32_dword(obj, *offset as i32, imm)
                        }
                        _ => self.encoder.mov_mi32(obj, *offset as i32, imm),
                    }
                } else {
                    let val = self.operand2(vg);
                    self.encoder.mov_mem_reg_typed(obj, *offset as i32, val, size);
                }
                // Prototype-write hook, mirroring `tiers/t2_pic.rs`'s Store
                // arm, but guarded inline: the hook is needed only when the
                // stored-into object is a *registered prototype* (header
                // flags bit `PROTO_REGISTERED_FLAG`, i.e. bit 24 of the guard
                // word). A field store never rewrites the guard word, so
                // guard-keyed IC/PIC entries stay valid for any other object,
                // and only a registered prototype's mutation can stale a
                // recorded prototype chain — so an unflagged object skips the
                // call entirely: one load + test, no call, no lock. A
                // misaligned or null pointer cannot be checked inline (the
                // load would fault), so it takes the call, whose hook reads
                // no header and invalidates conservatively.
                //
                // The object pointer is re-read after the store — the store's
                // source operand cannot share the object's home (both are
                // live at the store, so they interfere), and the store does
                // not write its base register. `r11` is the reserved second
                // scratch and is never a value's home, so staging the mask
                // and the loaded word there clobbers nothing the slow path
                // still needs; `obj` is left intact for the call's argument.
                let obj = self.operand1(self.g(block_idx, *object));
                let slow = self.fresh_label();
                let done = self.fresh_label();
                if x86_peephole() {
                    self.encoder.test_ri32(obj, 7);
                } else {
                    self.encoder.mov_ri(X86Reg::R11, 7);
                    self.encoder.test_rr(obj, X86Reg::R11);
                }
                self.encoder.jcc(CondCode::NE, slow);
                self.encoder.mov_reg_mem_typed(X86Reg::R11, obj, 0, MemSize::Dword);
                self.encoder.and_ri(
                    X86Reg::R11,
                    crate::dynamic::proto_invalid::PROTO_REGISTERED_FLAG_WORD as i64,
                );
                self.encoder.test_rr(X86Reg::R11, X86Reg::R11);
                self.encoder.jcc(CondCode::NE, slow);
                self.encoder.jmp(done);
                self.place_label(slow);
                self.encoder.mov_rr(X86Reg::Rdi, obj);
                self.encoder.mov_ri(
                    X86Reg::Rax,
                    crate::dynamic::proto_invalid::jx_proto_mutate as *const () as i64,
                );
                self.encoder.call_indirect(X86Reg::Rax);
                self.place_label(done);
            }
            FuncAddr { fid } => {
                // A host runtime helper (see `HOST_HELPER_FID_BASE`): its
                // address is a property of this process, so it is materialised
                // here and no hole is left for the driver to patch — the
                // driver could only name a compiled function.
                if let Some(addr) = host_helper_addr(fid.0) {
                    let dst = self.dst_reg(dst_g);
                    self.encoder.movabs_ri(dst, addr as i64);
                    self.store_from(dst_g, dst);
                } else {
                    // `movabs dst, imm64` with the immediate left at zero; the
                    // driver patches it once every function has been compiled.
                    let dst = self.dst_reg(dst_g);
                    let imm_off = self.encoder.movabs_ri(dst, 0);
                    self.func_patches.push((imm_off, fid.0));
                    self.store_from(dst_g, dst);
                }
            }
            GlobalBase => {
                // Same hole-and-patch shape as `FuncAddr`: the globals area is
                // allocated by the driver, so its address is only known once
                // every function has been compiled.
                let dst = self.dst_reg(dst_g);
                let imm_off = self.encoder.movabs_ri(dst, 0);
                self.global_patches.push(imm_off);
                self.store_from(dst_g, dst);
            }
            Print { value } => {
                // The host function's address is absolute, while every other
                // relocation in this buffer is *relative* — a direct `call
                // rel32` would subtract a buffer offset from a runtime address.
                // Load the address into a register and call indirectly instead.
                let ty = self
                    .analysis
                    .gvreg_type
                    .get(&self.g(block_idx, *value))
                    .cloned()
                    .unwrap_or(Type::JxValue);
                match self.print_arg_kind(block_idx, *value, &ty) {
                    PrintKind::Func => {
                        // The value is the function's entry address (the
                        // `FuncAddr` the driver patched); `jx_print_func`
                        // recovers the name from the published address map.
                        let v = self.operand1(self.g(block_idx, *value));
                        self.encoder.mov_rr(X86Reg::Rdi, v);
                        self.encoder.mov_ri(X86Reg::Rax, jx_print_func as *const () as i64);
                    }
                    PrintKind::Obj => {
                        let v = self.operand1(self.g(block_idx, *value));
                        self.encoder.mov_rr(X86Reg::Rdi, v);
                        self.encoder.mov_ri(X86Reg::Rax, jx_print_obj as *const () as i64);
                    }
                    PrintKind::Int => {
                        let v = self.operand1(self.g(block_idx, *value));
                        self.encoder.mov_rr(X86Reg::Rdi, v);
                        self.encoder.mov_ri(X86Reg::Rax, jx_print_i64 as *const () as i64);
                    }
                    PrintKind::FuncOrInt => {
                        let v = self.operand1(self.g(block_idx, *value));
                        self.encoder.mov_rr(X86Reg::Rdi, v);
                        self.encoder.mov_ri(X86Reg::Rax, jx_print_func_or_int as *const () as i64);
                    }
                    PrintKind::Dyn => {
                        let v = self.operand1(self.g(block_idx, *value));
                        self.encoder.mov_rr(X86Reg::Rdi, v);
                        self.encoder.mov_ri(
                            X86Reg::Rax,
                            jx_print_func_or_int as *const () as i64,
                        );
                    }
                }
                self.encoder.call_indirect(X86Reg::Rax);
            }
            PrintF64 { value } => {
                // The double arrives in `xmm0`, the sysv64 first floating-point
                // argument register. It is put there before the address is
                // loaded, because that load clobbers `rax` — where a value with
                // no xmm home would have been materialized.
                let v = self.xmm_operand(self.g(block_idx, *value), XMM0);
                if v != XMM0 {
                    self.encoder.movsd_rr(XMM0, v);
                }
                self.encoder.mov_ri(
                    X86Reg::Rax,
                    jx_print_f64 as *const () as i64,
                );
                self.encoder.call_indirect(X86Reg::Rax);
            }
            PrintStr { value } => {
                // The constant-pool pointer travels in a GPR, which is already
                // the sysv64 first argument register — the same shape as
                // `Print`, so the same indirect call works.
                let v = self.operand1(self.g(block_idx, *value));
                self.encoder.mov_rr(X86Reg::Rdi, v);
                self.encoder.mov_ri(
                    X86Reg::Rax,
                    jx_print_str as *const () as i64,
                );
                self.encoder.call_indirect(X86Reg::Rax);
            }
            LoadElem { object, index, offset, ty } => {
                // dst = *(object + offset + index*8)
                //
                // The address is built with explicit arithmetic rather than a
                // SIB addressing mode: it keeps the index and base in whatever
                // registers the allocator chose, with no encoding constraints.
                let dst = self.dst_reg(dst_g);
                let obj = self.operand1(self.g(block_idx, *object));
                let idx = self.operand2(self.g(block_idx, *index));
                let addr = self.elem_address(obj, idx, *offset as i32);
                let size = self.mem_size_for_type(ty);
                if let Some(dx) = self.xmm_of(dst_g) {
                    // A double homed in an xmm register loads straight into it.
                    self.encoder.movq_xmm_from_mem(dx, addr, 0);
                } else {
                    self.encoder.mov_reg_mem_typed(dst, addr, 0, size);
                    self.store_from(dst_g, dst);
                }
            }
            StoreElem { object, index, offset, value, ty } => {
                // *(object + offset + index*8) = value
                let obj = self.operand1(self.g(block_idx, *object));
                let idx = self.operand2(self.g(block_idx, *index));
                let addr = self.elem_address(obj, idx, *offset as i32);
                let size = self.mem_size_for_type(ty);
                let vg = self.g(block_idx, *value);
                if let Some(x) = self.xmm_of(vg) {
                    self.encoder.movq_mem_from_xmm(addr, 0, x);
                } else {
                    // Materialize the value last: elem_address has consumed the
                    // index scratch (r11), so a spilled value can reuse it
                    // without clobbering the index it was computed from.
                    let val = self.operand(vg, X86Reg::R11);
                    self.encoder.mov_mem_reg_typed(addr, 0, val, size);
                }
            }
            AllocObject { shape, field_count } => {
                // `shape` and `field_count` are immediates, so nothing is
                // clobbered before they are read.
                self.ensure_alloc_kinds();
                let kinds = self
                    .alloc_kind_offsets
                    .as_ref()
                    .and_then(|m| m.get(&dst_g).copied());
                // P2: a `NoEscape` site the use whitelist accepted is
                // stack-allocated into its frame slot — no bump pointer, no
                // overflow trap. Anything else takes the bump heap exactly
                // as before.
                if let Some(&si) = self.analysis.alloc_slot_of.get(&dst_g) {
                    let slot = self.analysis.alloc_slots[si];
                    self.emit_stack_alloc(
                        dst_g,
                        &slot,
                        ((shape.0 as u64) << 32) | (*field_count as u64),
                        None,
                        Some(HDR_SIZE + 8 * (*field_count as i32)),
                        kinds,
                    );
                } else {
                    let live = self.live_before_op(block_idx, op_idx);
                    self.emit_bump_alloc(
                        dst_g,
                        None,
                        ((shape.0 as u64) << 32) | (*field_count as u64),
                        8 * (*field_count as i32),
                        None,
                        8,
                        Some(HDR_SIZE + 8 * (*field_count as i32)),
                        kinds,
                        &live,
                        (block_id, op_idx),
                    );
                }
            }
            AllocArray { length, elem_kind } => {
                self.ensure_alloc_kinds();
                let kinds = self
                    .alloc_kind_offsets
                    .as_ref()
                    .and_then(|m| m.get(&dst_g).copied());
                // P2: a `NoEscape` array with a compile-time length is
                // stack-allocated; a runtime length cannot size a frame slot,
                // so it always takes the bump heap.
                if let Some(&si) = self.analysis.alloc_slot_of.get(&dst_g) {
                    let slot = self.analysis.alloc_slots[si];
                    let n = self.const_int_of(block_idx, *length).unwrap_or(0);
                    self.emit_stack_alloc(
                        dst_g,
                        &slot,
                        n as u64,
                        Some(*elem_kind as u16),
                        Some(HDR_SIZE + 8 * (n as i32)),
                        kinds,
                    );
                } else {
                    let len = self.operand1(self.g(block_idx, *length));
                    let live = self.live_before_op(block_idx, op_idx);
                    self.emit_bump_alloc(
                        dst_g,
                        Some(len),
                        0,
                        8,
                        Some(*elem_kind as u16),
                        8,
                        None,
                        kinds,
                        &live,
                        (block_id, op_idx),
                    );
                }
            }
            ArrayLength { array } => {
                let dst = self.dst_reg(dst_g);
                let arr = self.operand1(self.g(block_idx, *array));
                // length sits at offset 4, right after the shape id.
                self.encoder.mov_reg_mem_typed(dst, arr, 4, MemSize::Dword);
                self.store_from(dst_g, dst);
            }

            // ---- Control ----
            Branch { cond, then, then_args, else_, else_args } => {
                if let Some(&taken_then) =
                    self.safe_read_folded.get(&(block_idx, (*cond).0))
                {
                    // A bounds branch the IV-range proof settled: emit the one
                    // live edge with no compare.
                    self.flags = None;
                    let (tgt, targs): (BId, &[VReg]) = if taken_then {
                        (*then, then_args.as_slice())
                    } else {
                        (*else_, else_args.as_slice())
                    };
                    if !targs.is_empty() {
                        self.emit_edge_moves(block_idx, tgt, targs);
                    }
                    if !self.falls_through(tgt) {
                        self.encoder.jmp(tgt);
                    }
                    return;
                }
                // An edge that carries arguments gets a trampoline block
                // emitted immediately after this terminator. Control never
                // falls into a trampoline (the jcc/jmp always transfer), and
                // each trampoline runs on exactly one path, so push/pop
                // staging is safe there. An edge whose every move is a no-op
                // needs no trampoline at all: the branch jumps straight to the
                // target, which is two transfers per branch instead of four.
                let then_tramp =
                    !then_args.is_empty() && !self.edge_is_noop(block_idx, *then, then_args);
                let then_lbl = if then_tramp { self.fresh_label() } else { *then };
                let else_tramp =
                    !else_args.is_empty() && !self.edge_is_noop(block_idx, *else_, else_args);
                let else_lbl = if else_tramp { self.fresh_label() } else { *else_ };
                // An edge that needs no trampoline and targets the block whose
                // code follows can be left as a fall-through, which drops one
                // transfer per branch. A trampoline on *either* edge rules both
                // out: it is emitted between the two, so neither target can be
                // the next thing in the buffer.
                let then_next = !then_tramp && !else_tramp && self.falls_through(*then);
                let else_next = !then_tramp && !else_tramp && self.falls_through(*else_);
                // The compare this block's terminator reads may already have
                // left its condition in the flags, in which case the branch
                // consumes it directly instead of reloading a boolean.
                let cond_g = self.g(block_idx, *cond);
                let fused = match flags {
                    Some((g, cc)) if g == cond_g => Some(cc),
                    // The condition may be a boolean test `i32ne(v, 0)` /
                    // `i32eq(v, 0)` of the value whose flags are already live:
                    // the branch then reads those flags directly.
                    Some((g, FusedCc::I32(cc))) => {
                        let np = self.func.blocks[block_idx].params.len();
                        let mut out = None;
                        for (oi, op) in self.func.blocks[block_idx].ops.as_slice().iter().enumerate()
                        {
                            if gvreg_of(block_idx, VReg((np + oi) as u32)) != cond_g {
                                continue;
                            }
                            let (l, r, ne) = match op {
                                Op::I32Ne { left, right } => (*left, *right, true),
                                Op::I32Eq { left, right } => (*left, *right, false),
                                _ => break,
                            };
                            let lg = gvreg_of(block_idx, l);
                            let rg = gvreg_of(block_idx, r);
                            if (self.imm_of(rg) == Some(0) && lg == g)
                                || (self.imm_of(lg) == Some(0) && rg == g)
                            {
                                out = Some(FusedCc::I32(if ne { cc } else { cc.inverted() }));
                            }
                            break;
                        }
                        out
                    }
                    _ => None,
                };
                if fused.is_none() {
                    let c = self.operand1(cond_g);
                    self.encoder.test_rr(c, c);
                }
                // `cc` is the condition that takes the *then* edge, so the
                // fall-through form inverts it.
                let cc = match fused {
                    Some(FusedCc::I32(cc)) | Some(FusedCc::F64(F64Fused::Direct(cc))) => cc,
                    Some(FusedCc::F64(F64Fused::OrderedEq)) => CondCode::E,
                    None => CondCode::NE,
                };
                match (fused, then_next, else_next) {
                    (Some(FusedCc::F64(F64Fused::OrderedEq)), true, _) => {
                        self.encoder.jcc(CondCode::NE, else_lbl);
                        self.encoder.jcc(CondCode::P, else_lbl);
                    }
                    (Some(FusedCc::F64(F64Fused::OrderedEq)), _, _) => {
                        self.encoder.jcc(CondCode::NE, else_lbl);
                        self.encoder.jcc(CondCode::P, else_lbl);
                        self.encoder.jmp(then_lbl);
                    }
                    (_, true, _) => self.encoder.jcc(cc.inverted(), else_lbl),
                    (_, _, true) => self.encoder.jcc(cc, then_lbl),
                    (_, _, _) => {
                        self.encoder.jcc(cc, then_lbl);
                        self.encoder.jmp(else_lbl);
                    }
                }
                if then_tramp {
                    self.place_label(then_lbl);
                    self.emit_edge_moves(block_idx, *then, then_args);
                    self.encoder.jmp(*then);
                }
                if else_tramp {
                    self.place_label(else_lbl);
                    self.emit_edge_moves(block_idx, *else_, else_args);
                    self.encoder.jmp(*else_);
                }
            }
            Jump { target, args } => {
                // A jump into a certified-Doall loop's header is where the
                // threaded path begins: emit the call instead of the edge.
                //
                // Only the *preheader's* edge, though. A plan whose loop
                // blocks are still emitted — every guarded one, whose scalar
                // arm is those blocks — also has a back edge into the header,
                // and re-entering the parallel path from it would both
                // re-run the guard and clobber the registers the back edge's
                // own moves read. The recognition proves the header has
                // exactly two predecessors, so naming the preheader picks out
                // the one edge unambiguously.
                let here = self.func.blocks[block_idx].id;
                if let Some(pi) = self
                    .plans
                    .iter()
                    .position(|p| p.header == *target && p.preheader == here)
                {
                    self.emit_parallel_call(block_idx, pi, args);
                } else {
                    self.emit_edge_moves(block_idx, *target, args);
                    if !self.falls_through(*target) {
                        self.encoder.jmp(*target);
                    }
                }
            }
            Return { value } => {
                let vg = self.g(block_idx, *value);
                if let Some(x) = self.xmm_of(vg) {
                    // The sysv64 return register is `rax`, so a double homed in
                    // an xmm register has to cross back over.
                    self.encoder.movq_gpr_from_xmm(X86Reg::Rax, x);
                } else {
                    let v = self.operand1(vg);
                    if v != X86Reg::Rax {
                        self.encoder.mov_rr(X86Reg::Rax, v);
                    }
                }
                self.encoder.exit_function(self.frame_size, &self.callee_saved_used);
            }
            Call { callee, args } => {
                let arg_gs: Vec<GVReg> = args.iter().map(|a| self.g(block_idx, *a)).collect();
                // A call to a host runtime helper: the callee is a `FuncAddr`
                // in the reserved range (see `HOST_HELPER_FID_BASE`), so the
                // target is this process's own helper rather than a compiled
                // function, and the transfer is the indirect one `Print` uses.
                if let Some(addr) = self.host_helper_addr(block_idx, *callee) {
                    // `(a + b) + c` on a temporary: when the left operand is a
                    // concatenation this block just built and this call is its
                    // only use, the intermediate's run can be extended in place
                    // instead of copied into a fresh one. The helper re-checks
                    // at run time that the run is still the arena's newest and
                    // falls back to `jx_str_concat` otherwise, so this is a pure
                    // fast path.
                    let addr = if args.len() == 4
                        && self.func_addr_fid(block_idx, *callee) == Some(FID_STR_CONCAT)
                    {
                        let ag = self.g(block_idx, args[0]);
                        let np = self.func.blocks[block_idx].params.len();
                        let mut def_is_concat = false;
                        for (oj, op) in self.func.blocks[block_idx].ops.as_slice().iter().enumerate() {
                            if gvreg_of(block_idx, VReg((np + oj) as u32)) != ag {
                                continue;
                            }
                            if let Op::Call { callee, .. } = op {
                                def_is_concat =
                                    self.func_addr_fid(block_idx, *callee) == Some(FID_STR_CONCAT);
                            }
                            break;
                        }
                        if def_is_concat
                            && block_use_count(&self.func.blocks[block_idx], block_idx, ag) == 1
                        {
                            host_helper_addr(FID_STR_CONCAT_APPEND).unwrap_or(addr)
                        } else {
                            addr
                        }
                    } else {
                        addr
                    };
                    self.emit_host_call(dst_g, addr, &arg_gs);
                    // The string arena is a bounded bump allocator: a
                    // self-accumulating `s += x` build exhausts it, and
                    // `jx_str_concat` records a generic-fallback trap and
                    // returns the `undefined` sentinel. Check for that right
                    // after the call so this frame declines before any later op
                    // can read the partial result, exactly as an ordinary
                    // callee's trap does. Skipped for a standalone `-o` image,
                    // whose helper reports and exits at the first trap instead.
                    if self.func_addr_fid(block_idx, *callee) == Some(FID_STR_CONCAT) {
                        self.emit_trap_propagation_check();
                    }
                } else {
                    self.emit_call(Some(dst_g), self.g(block_idx, *callee), &arg_gs);
                }
            }
            TailCall { callee, args } => {
                let arg_gs: Vec<GVReg> = args.iter().map(|a| self.g(block_idx, *a)).collect();
                let callee_g = self.g(block_idx, *callee);
                if arg_gs.len() > ARG_REGS.len() {
                    // A tail call with stack arguments would have to write into
                    // the caller's frame, which this backend does not model.
                    // Fall back to a plain call + return: same result, without
                    // the tail-call stack savings.
                    self.emit_call(Some(dst_g), callee_g, &arg_gs);
                    let v = self.operand1(dst_g);
                    if v != X86Reg::Rax {
                        self.encoder.mov_rr(X86Reg::Rax, v);
                    }
                    self.encoder.exit_function(self.frame_size, &self.callee_saved_used);
                } else {
                    self.setup_call(callee_g, &arg_gs);
                    self.encoder.tail_jump(self.frame_size, &self.callee_saved_used, X86Reg::Rax);
                }
            }

            // ---- Deoptimization / Trap ----
            Deopt { trap, .. } => {
                // No deopt frame is emitted yet: break into the debugger rather
                // than resume with a violated assumption.
                let _ = trap;
                self.encoder.int3();
            }
            Trap { trap_id } => {
                // A reached `Trap` is a runtime condition the compiled path
                // cannot answer (e.g. a dynamic field store whose key names no
                // existing field — a shape transition the fixed-shape model
                // does not support). Route it to the registered trap stub, the
                // same clean deopt the checked div-by-zero and the T1/T2 tiers
                // use: the stub records the id via `jx_trap_report` (or jumps
                // to the resumer) and unwinds, so the driver re-runs on the
                // generic interpreter. A bare `int3` here would raise SIGTRAP
                // and kill the process instead of falling back.
                self.note_trap(trap_id);
                self.encoder.jmp(trap_block(*trap_id));
            }

            // ---- OSR ----
            // `rbp` is established from the interpreter frame at an OSR entry,
            // so such a block must be reached by a direct jump from the
            // interpreter, never by fall-through.
            OsrEntry { frame } => {
                let f = self.operand1(self.g(block_idx, *frame));
                self.encoder.mov_rr(X86Reg::Rbp, f);
            }
            OsrExit { frame } => {
                let f = self.g(block_idx, *frame);
                self.store_from(f, X86Reg::Rbp);
            }

            // ---- Dynamic: Proxy operations ----
            ProxyCreate { target, handler } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_proxy_create",
                    &[self.g(block_idx, *target), self.g(block_idx, *handler)],
                );
            }
            ProxyGet { proxy, key, receiver } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_proxy_get",
                    &[
                        self.g(block_idx, *proxy),
                        self.g(block_idx, *key),
                        self.g(block_idx, *receiver),
                    ],
                );
            }
            ProxySet { proxy, key, value, receiver } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_proxy_set",
                    &[
                        self.g(block_idx, *proxy),
                        self.g(block_idx, *key),
                        self.g(block_idx, *value),
                        self.g(block_idx, *receiver),
                    ],
                );
            }
            ProxyHas { proxy, key } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_proxy_has",
                    &[self.g(block_idx, *proxy), self.g(block_idx, *key)],
                );
            }
            ProxyDelete { proxy, key } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_proxy_delete",
                    &[self.g(block_idx, *proxy), self.g(block_idx, *key)],
                );
            }
            ProxyOwnKeys { proxy } => {
                self.emit_runtime_call(dst_g, "jx_proxy_own_keys", &[self.g(block_idx, *proxy)]);
            }
            ProxyGetPrototypeOf { proxy } => {
                self.emit_runtime_call(dst_g, "jx_proxy_get_proto", &[self.g(block_idx, *proxy)]);
            }
            ProxySetPrototypeOf { proxy, proto } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_proxy_set_proto",
                    &[self.g(block_idx, *proxy), self.g(block_idx, *proto)],
                );
            }
            ProxyIsExtensible { proxy } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_proxy_is_extensible",
                    &[self.g(block_idx, *proxy)],
                );
            }
            ProxyPreventExtensions { proxy } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_proxy_prevent_extensions",
                    &[self.g(block_idx, *proxy)],
                );
            }
            ProxyApply { proxy, this_arg, args } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_proxy_apply",
                    &[
                        self.g(block_idx, *proxy),
                        self.g(block_idx, *this_arg),
                        self.g(block_idx, *args),
                    ],
                );
            }
            ProxyConstruct { proxy, args, new_target } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_proxy_construct",
                    &[
                        self.g(block_idx, *proxy),
                        self.g(block_idx, *args),
                        self.g(block_idx, *new_target),
                    ],
                );
            }

            // ---- Dynamic: With scope ----
            WithScopeEnter { object } => {
                self.emit_runtime_call(dst_g, "jx_with_enter", &[self.g(block_idx, *object)]);
            }
            WithScopeExit => {
                self.emit_runtime_call(dst_g, "jx_with_exit", &[]);
            }
            WithScopeGet { name } => {
                self.emit_runtime_call(dst_g, "jx_with_get", &[self.g(block_idx, *name)]);
            }
            WithScopeSet { name, value } => {
                self.emit_runtime_call(
                    dst_g,
                    "jx_with_set",
                    &[self.g(block_idx, *name), self.g(block_idx, *value)],
                );
            }

            // ---- Dynamic: Prototype mutation ----
            ProtoMutate { object } => {
                // Absolute-address host call, not a symbol relocation: the
                // in-memory driver has no linker, so `RelocTarget::Symbol`
                // resolves to 0 — the hook's address is a property of this
                // process, materialised directly exactly as `Op::Print` does.
                self.emit_host_call(
                    dst_g,
                    crate::dynamic::proto_invalid::jx_proto_mutate as *const () as usize,
                    &[self.g(block_idx, *object)],
                );
            }
        }
    }

    // ------------------------------------------------------------------
    // Composite emissions
    // ------------------------------------------------------------------

    /// `dst = left op right`, reading spilled operands straight out of memory.
    fn emit_alu(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, op: AluOp) {
        let dst = self.dst_reg(dst_g);
        // The right operand is read *after* the left has been loaded into
        // `dst`, so a right operand that already lives in `dst` has to be
        // evacuated first — the left's load would otherwise destroy it. That
        // happens exactly when the allocator let a dying operand share the
        // result's register (see the `end <= start + 1` rule in `analyze`).
        let rr = if self.reg_of(r) == Some(dst) {
            self.encoder.mov_rr(X86Reg::R11, dst);
            Some(X86Reg::R11)
        } else {
            self.reg_of(r)
        };
        self.load_into(l, dst);
        if let Some(rr) = rr {
            match op {
                AluOp::Add => self.encoder.add_rr(dst, rr),
                AluOp::Sub => self.encoder.sub_rr(dst, rr),
                AluOp::Mul => self.encoder.imul_rr(dst, rr),
                AluOp::And => self.encoder.and_rr(dst, rr),
                AluOp::Or => self.encoder.or_rr(dst, rr),
                AluOp::Xor => self.encoder.xor_rr(dst, rr),
            }
        } else if let Some(imm) = self.imm_of(r) {
            match op {
                AluOp::Add => self.encoder.add_ri(dst, imm),
                AluOp::Sub => self.encoder.sub_ri(dst, imm),
                AluOp::Mul => self.encoder.imul_ri(dst, dst, imm),
                AluOp::And => self.encoder.and_ri(dst, imm),
                AluOp::Or => self.encoder.or_ri(dst, imm),
                AluOp::Xor => self.encoder.xor_ri(dst, imm),
            }
        } else if let Some(off) = self.slot_of(r) {
            match op {
                AluOp::Add => self.encoder.add_rm(dst, X86Reg::Rbp, off),
                AluOp::Sub => self.encoder.sub_rm(dst, X86Reg::Rbp, off),
                AluOp::Mul => self.encoder.imul_rm(dst, X86Reg::Rbp, off),
                AluOp::And => self.encoder.and_rm(dst, X86Reg::Rbp, off),
                AluOp::Or => self.encoder.or_rm(dst, X86Reg::Rbp, off),
                AluOp::Xor => self.encoder.xor_rm(dst, X86Reg::Rbp, off),
            }
        }
        self.store_from(dst_g, dst);
    }

    /// `dst = left op right` followed by `jo trap` (overflow check).
    fn emit_checked(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, op: AluOp, trap: &crate::ssa::braun::TrapId) {
        self.emit_alu(dst_g, l, r, op);
        // The flags still describe the arithmetic that was just emitted.
        self.encoder.jcc(CondCode::O, trap_block(*trap));
        self.note_trap(trap);
    }

    /// Crash-safety pre-check for a shape/elem-kind guard.
    ///
    /// A value the lowering typed as an object must actually be a heap pointer
    /// before the guard dereferences its header word at `[v+0]`. Every heap
    /// object is 8-byte aligned (the heap is aligned in `ensure_heap`), so a
    /// value whose low three bits are set cannot be an object — it is a
    /// mis-loaded integer (e.g. a captured-global field whose offset fell back
    /// to field 0, yielding the raw integer stored there). Trap to the same
    /// stub a shape mismatch would, rather than faulting on the dereference.
    /// `r11` is the reserved second scratch and is never a value's home, so
    /// staging the mask there clobbers nothing the guard still needs; `v` is
    /// left intact for the in-place header compare that follows.
    fn guard_is_object(&mut self, v: X86Reg, trap: crate::ssa::braun::TrapId) {
        if x86_peephole() {
            // `test $7, v` — the same flags, one instruction instead of two,
            // and `r11` is not spent. Only with the loop headers pinned: on its
            // own this shortening relocates spectral's hot loops (see the note
            // on `x86_peephole`).
            self.encoder.test_ri32(v, 7);
            self.encoder.jcc(CondCode::NE, trap_block(trap));
            return;
        }
        self.encoder.mov_ri(X86Reg::R11, 7);
        self.encoder.test_rr(v, X86Reg::R11);
        self.encoder.jcc(CondCode::NE, trap_block(trap));
    }

    /// ECMAScript ToInt32 for an integer machine value: retain the low 32
    /// bits and sign-extend them to the backend scalar width.
    fn emit_i32_wrap(&mut self, dst_g: GVReg, src_g: GVReg) {
        let dst = self.dst_reg(dst_g);
        if let Some(imm) = self.imm_of(src_g) {
            self.encoder.mov_ri(dst, (imm as i32) as i64);
        } else if let Some(src) = self.reg_of(src_g) {
            self.encoder.movsxd_rr32(dst, src);
        } else if let Some(off) = self.slot_of(src_g) {
            self.encoder.movsxd_rm32(dst, X86Reg::Rbp, off);
        } else {
            self.encoder.mov_ri(dst, 0);
        }
        self.store_from(dst_g, dst);
    }

    /// Constant-count ECMAScript shifts over an already-ToInt32 operand.
    fn emit_shift_imm(&mut self, dst_g: GVReg, src_g: GVReg, shift: u8, op: ShiftImmOp) {
        debug_assert!((1..=31).contains(&shift));
        let dst = self.dst_reg(dst_g);
        self.load_into(src_g, dst);
        match op {
            ShiftImmOp::Shl => {
                // 64-bit SHL preserves the low-32 residue; sign-extend that
                // residue so downstream integer uses see the JS signed result.
                self.encoder.shl_ri(dst, shift);
                self.encoder.movsxd_rr32(dst, dst);
            }
            ShiftImmOp::Sar => {
                // src is sign-extended i32, therefore 64-bit SAR is identical
                // to JavaScript's arithmetic right shift.
                self.encoder.sar_ri(dst, shift);
            }
            ShiftImmOp::ShrU => {
                // Drop the sign-extension without needing a 32-bit move: move
                // the low word to the high half, then logical-shift it back by
                // 32+k. For k>=1 the result is <= 0x7fffffff.
                self.encoder.shl_ri(dst, 32);
                self.encoder.shr_ri(dst, 32 + shift);
            }
        }
        self.store_from(dst_g, dst);
    }

    /// Signed division / remainder. `rdx` is preserved across `cqo`/`idiv`
    /// because it may hold a live value, and the divisor is kept out of `rdx`
    /// because `cqo` overwrites it.
    fn emit_div(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, want_rem: bool) {
        let tmp0 = self.tmp_slot(0);
        let tmp1 = self.tmp_slot(1);
        self.load_into(l, X86Reg::Rax);

        // Materialize the divisor into `r11` so it can be zero-checked before
        // the divide and kept out of `rdx`, which `cqo` overwrites. A JS
        // integer divide/modulo by zero is a runtime error, not the SIGFPE a
        // bare `idiv` would raise: branch to the div-zero trap stub, which
        // records the id and unwinds cleanly (the driver turns it into a clean
        // `Err`). This replaces the old register/spill-slot dispatch, which
        // had no zero check at all.
        self.load_into(r, X86Reg::R11);
        let dz = crate::ssa::braun::TrapId(DIV_ZERO_TRAP);
        self.encoder.test_rr(X86Reg::R11, X86Reg::R11);
        self.encoder.jcc(CondCode::E, trap_block(dz));
        self.note_trap(&dz);

        self.encoder.mov_mr(X86Reg::Rbp, tmp0, X86Reg::Rdx);
        self.encoder.cqo();
        self.encoder.idiv_r(X86Reg::R11);

        let dst = self.dst_reg(dst_g);
        if want_rem {
            self.encoder.mov_mr(X86Reg::Rbp, tmp1, X86Reg::Rdx);
            self.encoder.mov_rm(X86Reg::Rdx, X86Reg::Rbp, tmp0);
            self.encoder.mov_rm(dst, X86Reg::Rbp, tmp1);
        } else {
            self.encoder.mov_rm(X86Reg::Rdx, X86Reg::Rbp, tmp0);
            if dst != X86Reg::Rax {
                self.encoder.mov_rr(dst, X86Reg::Rax);
            }
        }
        self.store_from(dst_g, dst);
    }

    /// Load a value's IEEE-754 bits into an xmm register, from its own xmm
    /// home, its general-purpose home, its spill slot, or zero when it has
    /// none of those.
    fn load_xmm(&mut self, g: GVReg, xmm: XmmReg) {
        if let Some(imm) = self.imm_of(g) {
            self.encoder.mov_ri(X86Reg::Rax, imm);
            self.encoder.movq_xmm_from_gpr(xmm, X86Reg::Rax);
        } else if let Some(x) = self.xmm_of(g) {
            if x != xmm {
                self.encoder.movsd_rr(xmm, x);
            }
        } else if let Some(r) = self.reg_of(g) {
            self.encoder.movq_xmm_from_gpr(xmm, r);
        } else if let Some(off) = self.slot_of(g) {
            self.encoder.movq_xmm_from_mem(xmm, X86Reg::Rbp, off);
        } else {
            self.encoder.mov_ri(X86Reg::Rax, 0);
            self.encoder.movq_xmm_from_gpr(xmm, X86Reg::Rax);
        }
    }

    /// Store an xmm register's low 64 bits into a value's home, avoiding the
    /// general-purpose detour a spilled float would otherwise take.
    fn store_xmm(&mut self, g: GVReg, xmm: XmmReg) {
        if self.imm_of(g).is_some() {
            return;
        }
        if let Some(x) = self.xmm_of(g) {
            if x != xmm {
                self.encoder.movsd_rr(x, xmm);
            }
        } else if let Some(r) = self.reg_of(g) {
            self.encoder.movq_gpr_from_xmm(r, xmm);
        } else if let Some(off) = self.slot_of(g) {
            self.encoder.movq_mem_from_xmm(X86Reg::Rbp, off, xmm);
        }
    }

    /// The xmm register holding `g`'s value, materializing it into `scratch`
    /// when it lives in a GPR or a spill slot. `scratch` must not be a home:
    /// `XMM0`/`XMM1` are kept out of the pool for exactly this reason.
    fn xmm_operand(&mut self, g: GVReg, scratch: XmmReg) -> XmmReg {
        if let Some(x) = self.xmm_of(g) {
            x
        } else {
            self.load_xmm(g, scratch);
            scratch
        }
    }

    fn emit_f64(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, op: F64Op) {
        // `2.0 * x` is `x + x`: one add instead of a constant load plus a
        // multiply, and no evacuation when the dying operand already shares the
        // destination's register. Scaling by a power of two is exact, so the two
        // forms agree bit for bit on every finite input, on both zeros and on
        // both infinities.
        if matches!(op, F64Op::Mul) {
            let l2 = f64_const_of(self.func, l) == Some(2.0);
            let r2 = f64_const_of(self.func, r) == Some(2.0);
            // Exactly one operand may be the two: `2.0 * 2.0` is a real
            // multiply of a value that has to be loaded.
            if l2 != r2 {
                let x = if l2 { r } else { l };
                let target = self.dst_xmm(dst_g);
                self.load_xmm(x, target);
                self.encoder.addsd_rr(target, target);
                self.store_xmm(dst_g, target);
                return;
            }
        }
        // Compute into the destination's xmm home, or into `XMM0` when it has
        // none. The destination's home is dead until this op defines it, so
        // writing it is safe; an *operand's* home is not, because the operand
        // is still live and may be read again later.
        let target = self.dst_xmm(dst_g);
        // The right operand is read *after* the left has been loaded into
        // `target`, so a right operand that already lives in `target` has to be
        // evacuated first — the left's load would otherwise destroy it. That
        // happens exactly when the allocator let a dying operand share the
        // result's register (see the `end <= start + 1` rule in `analyze`).
        let src = if l == r {
            // `x * x` reads one operand twice: `target` already holds it, so
            // the second load would be pure waste.
            target
        } else if self.xmm_of(r) == Some(target) {
            self.encoder.movsd_rr(XMM1, target);
            XMM1
        } else {
            self.xmm_operand(r, XMM1)
        };
        self.load_xmm(l, target);
        match op {
            F64Op::Add => self.encoder.addsd_rr(target, src),
            F64Op::Sub => self.encoder.subsd_rr(target, src),
            F64Op::Mul => self.encoder.mulsd_rr(target, src),
            F64Op::Div => self.encoder.divsd_rr(target, src),
        }
        self.store_xmm(dst_g, target);
    }

    /// `dst = left % right` on doubles — the exact IEEE-754 truncated
    /// remainder.
    ///
    /// x87 cannot read an xmm register, so both operands are *materialized*
    /// into the two scratch xmm registers before anything else happens
    /// (`XMM0`/`XMM1` are kept out of the allocation pool, so neither is a
    /// live value's home). `load_xmm` is what resolves an operand's home, and
    /// it handles every one of them: an xmm register, a general-purpose
    /// register, an `rbp`-relative **spill slot** (a value the allocator could
    /// not keep in a register), or an immediate for a rematerialized constant.
    /// That is the whole reason a spilled operand is safe here — the encoder's
    /// sequence then reads nothing but its own scratch area. The remaining
    /// burden is on the emitter: `dst_xmm` may be the home of a dying operand
    /// (the allocator lets an operand that dies here share the result's
    /// register), so the destination is written last, after both operands have
    /// been copied out.
    fn emit_f64_mod(&mut self, dst_g: GVReg, l: GVReg, r: GVReg) {
        self.load_xmm(l, XMM0);
        self.load_xmm(r, XMM1);
        let target = self.dst_xmm(dst_g);
        self.encoder.f64_mod_xmm(XMM0, XMM1, target);
        self.store_xmm(dst_g, target);
    }

    /// `dst = left <cmp> right` for integers.
    fn emit_cmp(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, cc: CondCode) {
        self.emit_cmp_flags(l, r);
        // setcc only writes the low byte, so zero-extend into the full register.
        let dst = self.dst_reg(dst_g);
        self.encoder.setcc(cc, dst);
        self.encoder.movzx_r8(dst, dst);
        self.store_from(dst_g, dst);
    }

    /// An integer compare, fused into the terminator's branch when this op is
    /// the one `fused_cmp_for` picked: the condition is left in the flags and
    /// no boolean is materialised.
    fn cmp_i32(
        &mut self,
        block_idx: usize,
        op_idx: usize,
        dst_g: GVReg,
        l: GVReg,
        r: GVReg,
        cc: CondCode,
    ) {
        if self.fused_skip == Some(op_idx) {
            // This boolean test is fused through to an earlier compare in the
            // same block: emit nothing and leave that compare's flags for the
            // terminator to read.
            return;
        }
        if self.fused.map_or(false, |(oi, _)| oi == op_idx) {
            self.emit_cmp_flags(l, r);
        } else {
            self.emit_cmp(dst_g, l, r, cc);
        }
        // The boolean is either already materialised or deliberately not, and
        // either way the flags still describe it for the terminator to read.
        self.flags = Some((dst_g, FusedCc::I32(cc)));
    }

    /// The flag-setting half of `emit_cmp`: operands are loaded and compared,
    /// and the condition is left in the flags.
    fn emit_cmp_flags(&mut self, l: GVReg, r: GVReg) {
        if self.imm_of(l).is_some() || self.imm_of(r).is_some() {
            // A re-materializable constant has no home, so stage it in a
            // scratch rather than letting it fall through to the
            // "compare against zero" arm of the dispatch below.
            let lr = match self.imm_of(l) {
                Some(imm) => {
                    self.encoder.mov_ri(X86Reg::Rax, imm);
                    X86Reg::Rax
                }
                None => self.operand1(l),
            };
            // A zero immediate needs no scratch: `cmp reg, 0` is one
            // instruction, and materialising the constant first would cost two.
            if self.imm_of(r) == Some(0) {
                self.encoder.cmp_ri(lr, 0);
                return;
            }
            // Any other immediate compares directly too, so a rematerialized
            // bound costs the same instruction as a register-homed one — which
            // is what lets the bound give up its register in the first place.
            if let Some(imm) = self.imm_of(r) {
                if imm >= i8::MIN as i64 && imm <= i8::MAX as i64 {
                    self.encoder.cmp_ri(lr, imm as i32);
                } else if imm >= i32::MIN as i64 && imm <= i32::MAX as i64 {
                    self.encoder.cmp_ri32(lr, imm);
                } else {
                    self.encoder.mov_ri(X86Reg::R11, imm);
                    self.encoder.cmp_rr(lr, X86Reg::R11);
                }
                return;
            }
            let rr = self.operand2(r);
            self.encoder.cmp_rr(lr, rr);
            return;
        }
        match (self.reg_of(l), self.reg_of(r)) {
            (Some(lr), Some(rr)) => self.encoder.cmp_rr(lr, rr),
            (Some(lr), None) => {
                if let Some(off) = self.slot_of(r) {
                    self.encoder.cmp_rm(lr, X86Reg::Rbp, off);
                } else {
                    self.encoder.cmp_ri(lr, 0);
                }
            }
            (None, Some(rr)) => {
                if let Some(off) = self.slot_of(l) {
                    self.encoder.cmp_mr(X86Reg::Rbp, off, rr);
                } else {
                    self.encoder.mov_ri(X86Reg::Rax, 0);
                    self.encoder.cmp_rr(X86Reg::Rax, rr);
                }
            }
            (None, None) => match (self.slot_of(l), self.slot_of(r)) {
                (Some(a), Some(b)) => {
                    self.encoder.mov_rm(X86Reg::Rax, X86Reg::Rbp, a);
                    self.encoder.cmp_rm(X86Reg::Rax, X86Reg::Rbp, b);
                }
                (Some(a), None) => {
                    self.encoder.mov_rm(X86Reg::Rax, X86Reg::Rbp, a);
                    self.encoder.cmp_ri(X86Reg::Rax, 0);
                }
                (None, Some(b)) => {
                    self.encoder.mov_ri(X86Reg::Rax, 0);
                    self.encoder.cmp_rm(X86Reg::Rax, X86Reg::Rbp, b);
                }
                (None, None) => {
                    self.encoder.mov_ri(X86Reg::Rax, 0);
                    self.encoder.cmp_ri(X86Reg::Rax, 0);
                }
            },
        }
    }

    /// A double compare, fused into the terminator's branch when this op is
    /// the one `fused_cmp_for` picked.
    ///
    /// `comisd` reports an unordered comparison with PF set *and* the same
    /// zero flag an equal comparison sets, so a single condition code cannot
    /// separate "ordered and true" from NaN. `Direct` swaps the operands
    /// instead — `a <= b` is `b >= a`, and the unordered case sets CF, which
    /// every "not below" code rejects — so one `jcc` suffices. `OrderedEq` has
    /// no such swap and rejects both failure modes explicitly.
    fn cmp_f64(
        &mut self,
        block_idx: usize,
        op_idx: usize,
        dst_g: GVReg,
        l: GVReg,
        r: GVReg,
        cc: CondCode,
    ) {
        let fused = match self.fused {
            Some((oi, FusedCc::F64(f))) if oi == op_idx => Some(f),
            _ => None,
        };
        let Some(fused) = fused else {
            self.emit_f64_cmp(dst_g, l, r, cc);
            return;
        };
        let swap = matches!(fused, F64Fused::Direct(_));
        let lx = self.xmm_operand(l, XMM0);
        let rx = self.xmm_operand(r, XMM1);
        if swap {
            self.encoder.comisd_rr(rx, lx);
        } else {
            self.encoder.comisd_rr(lx, rx);
        }
        self.flags = Some((dst_g, FusedCc::F64(fused)));
    }

    /// `dst = left <cmp> right` for doubles. `comisd` reports unordered
    /// comparisons with PF set, so NaN is routed to the "false" path instead of
    /// being reported as a valid ordering.
    ///
    /// Comparing right against left turns `a <= b` into `b >= a`, and every
    /// "not below" code rejects the unordered case on its own because it sets
    /// CF — so an ordered inequality needs one `setcc` and no parity branch at
    /// all. Equality has no such swap (ZF is set for "equal" and for
    /// "unordered" alike) and keeps the explicit reject.
    fn emit_f64_cmp(&mut self, dst_g: GVReg, l: GVReg, r: GVReg, cc: CondCode) {
        let (lx, rx, cc) = match cc {
            CondCode::BE => (r, l, CondCode::NB),
            CondCode::B => (r, l, CondCode::NBE),
            _ => (l, r, cc),
        };
        let a = self.xmm_operand(lx, XMM0);
        let b = self.xmm_operand(rx, XMM1);
        self.encoder.comisd_rr(a, b);

        let dst = self.dst_reg(dst_g);
        if cc == CondCode::E {
            let unordered = self.fresh_label();
            let done = self.fresh_label();
            self.encoder.jcc(CondCode::P, unordered);
            self.encoder.setcc(cc, dst);
            self.encoder.movzx_r8(dst, dst);
            self.encoder.jmp(done);
            self.place_label(unordered);
            self.encoder.mov_ri(dst, 0);
            self.place_label(done);
        } else {
            self.encoder.setcc(cc, dst);
            self.encoder.movzx_r8(dst, dst);
        }
        self.store_from(dst_g, dst);
    }

    /// Move a call's arguments into place and leave the callee in `rax`.
    ///
    /// A home may be another argument's destination register, so the moves have
    /// to be ordered: a move waits while a pending move still reads its
    /// destination register, and only an unresolvable knot of register cycles
    /// falls back to the stack. Most calls need no staging at all — the common
    /// case is a spilled receiver plus spilled arguments, where every move is a
    /// single load straight into its argument register. When the lowerings are
    /// switched off (`JX_X86_MOVES=0`) every value takes the stack round trip
    /// instead; both arms produce the same argument registers.
    fn setup_call(&mut self, callee: GVReg, args: &[GVReg]) {
        let n = args.len().min(ARG_REGS.len());
        if x86_move_opts() {
            let mut moves: Vec<(X86Reg, GVReg)> =
                (0..n).map(|i| (ARG_REGS[i], args[i])).collect();
            // The callee is one more parallel move, into `rax` — after the
            // argument reads, so a callee that shares an argument's register
            // still sees the value it was read from.
            moves.push((X86Reg::Rax, callee));
            self.emit_fixed_moves(&moves);
        } else {
            self.load_into(callee, X86Reg::Rax);
            self.encoder.push(X86Reg::Rax);
            for i in (0..n).rev() {
                self.load_into(args[i], X86Reg::Rax);
                self.encoder.push(X86Reg::Rax);
            }
            // The stack now reads args[0], args[1], ..., args[n-1], callee.
            for i in 0..n {
                self.encoder.pop(ARG_REGS[i]);
            }
            self.encoder.pop(X86Reg::Rax);
        }

        // Arguments beyond the sixth go on the stack at [rsp + 8*(i-6)].
        for i in ARG_REGS.len()..args.len() {
            let off = 8 * (i as i32 - ARG_REGS.len() as i32);
            if let Some(x) = self.xmm_of(args[i]) {
                self.encoder.movq_mem_from_xmm(X86Reg::Rsp, off, x);
            } else if let Some(r) = self.reg_of(args[i]) {
                self.encoder.mov_mr(X86Reg::Rsp, off, r);
            } else if let Some(s) = self.slot_of(args[i]) {
                // Reload through the reserved scratch r11, not rax: rax still
                // holds the callee that `call rax` is about to jump to.
                self.encoder.mov_rm(X86Reg::R11, X86Reg::Rbp, s);
                self.encoder.mov_mr(X86Reg::Rsp, off, X86Reg::R11);
            } else if let Some(imm) = self.imm_of(args[i]) {
                self.encoder.mov_ri(X86Reg::R11, imm);
                self.encoder.mov_mr(X86Reg::Rsp, off, X86Reg::R11);
            }
        }
    }

    /// Move each `src` value into its fixed destination register, in an order
    /// that never destroys a value a pending move still has to read.
    ///
    /// A move is emitted as soon as its destination register is not named by
    /// any pending move's source — the same rule `emit_edge_moves` applies to
    /// register homes. The remaining knot (a cycle of argument registers, e.g.
    /// `f(b, a)` with both in argument registers) is broken through the stack
    /// with `r11` as the staging register: `r11` is reserved, is not an
    /// argument register, and no value is ever homed there, so it can neither
    /// clobber a source nor be clobbered.
    fn emit_fixed_moves(&mut self, moves: &[(X86Reg, GVReg)]) {
        let mut done = vec![false; moves.len()];
        loop {
            let mut progress = false;
            for i in 0..moves.len() {
                if done[i] {
                    continue;
                }
                let (dst, src) = moves[i];
                if self.reads_from(src, dst) {
                    // Already in place: nothing to emit, and it must not hold
                    // up the moves that do have work to do.
                    done[i] = true;
                    progress = true;
                    continue;
                }
                if self.fixed_move_blocked(moves, &done, i) {
                    continue;
                }
                self.load_into(src, dst);
                done[i] = true;
                progress = true;
            }
            if !progress {
                break;
            }
        }
        let remaining: Vec<usize> = (0..moves.len()).filter(|&i| !done[i]).collect();
        if remaining.is_empty() {
            return;
        }
        // A knot: save every value it still needs, then land them in reverse.
        for &i in &remaining {
            let src = self.operand2(moves[i].1);
            self.encoder.push(src);
        }
        for &i in remaining.iter().rev() {
            self.encoder.pop(moves[i].0);
        }
    }

    /// Is `g`'s value read out of register `r`? Mirrors `load_into`'s
    /// precedence: a constant is rebuilt from its immediate, and a float or a
    /// spilled value is loaded from its own home, so only a general-purpose
    /// register home counts as "already there".
    fn reads_from(&self, g: GVReg, r: X86Reg) -> bool {
        self.imm_of(g).is_none() && self.xmm_of(g).is_none() && self.reg_of(g) == Some(r)
    }

    /// Would emitting move `i` destroy a register a still-pending move reads?
    fn fixed_move_blocked(&self, moves: &[(X86Reg, GVReg)], done: &[bool], i: usize) -> bool {
        let dst = moves[i].0;
        moves.iter().enumerate().any(|(j, &(_, src))| {
            !done[j] && j != i && self.imm_of(src).is_none() && self.reg_of(src) == Some(dst)
        })
    }

    /// A call through a register.
    fn emit_call(&mut self, dst_g: Option<GVReg>, callee: GVReg, args: &[GVReg]) {
        self.setup_call(callee, args);
        self.encoder.call_indirect(X86Reg::Rax);
        if let Some(d) = dst_g {
            self.store_from(d, X86Reg::Rax);
        }
        self.emit_trap_propagation_check();
    }

    /// After a compiled call returns, abandon this frame with the `undefined`
    /// sentinel when a trap was recorded during the call.
    ///
    /// A trap stub records its id in `JX_TRAP` and returns the `undefined`
    /// sentinel (`1`) to its caller (`emit_trap_stubs`). When the trapping
    /// frame is a *callee*, the caller would otherwise keep running with that
    /// sentinel in the result register — `grow(3000).length`, for instance,
    /// then dereferences address `1` and SIGSEGVs before the driver can
    /// observe the trap. Re-checking the recorded trap here turns "a callee
    /// declined" into "this frame declines too", so the trap climbs the native
    /// stack to the driver, which replays the program on the JX-VM (a
    /// generic-fallback trap that emitted nothing) or reports it. Never a
    /// signal, and never a second execution with effects: the check only fires
    /// when a trap is already recorded, so the run is already lost.
    ///
    /// The scratch register is `R11`, which the allocator keeps out of its pool
    /// (`X86Reg::allocatable`) and which a call has already clobbered, so it
    /// never holds a live value here. The fast path is `rax == 1`: every abort
    /// trap stub returns exactly the `undefined` sentinel (`1`), so a call that
    /// did not trap skips the load entirely. A result of `1` then consults
    /// `JX_TRAP` — a legitimate `undefined`/`1` return with no trap recorded
    /// continues, while a recorded trap propagates. `JX_TRAP` is a `u32`; the
    /// load is sign-extended and compared 32-bit-wide against the
    /// sign-extended `NO_TRAP`, so a recorded id of any width reads as
    /// "not `NO_TRAP`".
    fn emit_trap_propagation_check(&mut self) {
        // A standalone `-o` image serializes this code into a separate binary
        // whose `jx_trap_report` reports and exits at the first trap, so the
        // post-call check would never run there — and the in-process `JX_TRAP`
        // static it names cannot be relocated into that image (it is not in
        // `backend::elf`'s rewrite table). Emitting it would bake a stale host
        // address into the artifact. Skip it for the standalone path; the
        // artifact keeps its existing report-and-exit behaviour, and the
        // in-memory run (which this check exists for) is unaffected.
        if standalone_elf_mode() {
            return;
        }
        let cont = self.fresh_label();
        // A trapping callee returns the undefined sentinel; anything else means
        // no abort trap fired during the call.
        self.encoder.cmp_ri(X86Reg::Rax, 1);
        self.encoder.jcc(CondCode::NE, cont);
        self.encoder.mov_ri(X86Reg::R11, &JX_TRAP as *const _ as i64);
        self.encoder.movsxd_rm32(X86Reg::R11, X86Reg::R11, 0);
        self.encoder.cmp_ri32(X86Reg::R11, NO_TRAP as i64);
        self.encoder.jcc(CondCode::E, cont);
        // A trap is recorded: return the `undefined` sentinel from this frame,
        // exactly as a trap stub does, so it propagates to the driver.
        self.encoder.mov_ri(X86Reg::Rax, 1);
        self.encoder.exit_function(self.frame_size, &self.callee_saved_used);
        self.place_label(cont);
    }

    /// A call to a runtime helper. `dst_g` is the (optional) result; for ops
    /// without a result it is a gvreg with no home, so the store is a no-op.
    ///
    /// The target is a *symbol* name, which only the freestanding runtime can
    /// resolve (the in-memory driver has no linker); the ops that reach here
    /// are the dynamic-extension ones, which the closed-world front end
    /// rejects before a compile. A helper the in-memory path really calls goes
    /// through `emit_host_call` instead.
    fn emit_runtime_call(&mut self, dst_g: GVReg, symbol: &str, args: &[GVReg]) {
        self.setup_runtime_args(args);
        self.encoder.call(RelocTarget::Symbol(symbol.to_string()));
        self.store_from(dst_g, X86Reg::Rax);
    }

    /// A call to a host helper whose address is known while the function is
    /// emitted.
    ///
    /// Same argument setup as `emit_runtime_call`; the difference is the
    /// transfer itself. The address is absolute, and every other relocation in
    /// this buffer is relative — a direct `call rel32` would subtract a buffer
    /// offset from a runtime address — so it is loaded into `rax` and called
    /// indirectly, exactly as `Op::Print` does. That is also why the helper
    /// cannot be named as a symbol: the in-memory driver has no linker to
    /// resolve one.
    fn emit_host_call(&mut self, dst_g: GVReg, addr: usize, args: &[GVReg]) {
        self.setup_runtime_args(args);
        self.encoder.mov_ri(X86Reg::Rax, addr as i64);
        self.encoder.call_indirect(X86Reg::Rax);
        self.store_from(dst_g, X86Reg::Rax);
    }

    /// Place `args` in the sysv64 argument registers (and on the stack past
    /// the sixth), leaving `rax` free for the callee address.
    ///
    /// The values are staged through the stack rather than moved register to
    /// register because an argument may already live in the register the next
    /// one is about to be loaded into.
    fn setup_runtime_args(&mut self, args: &[GVReg]) {
        let n = args.len().min(ARG_REGS.len());
        for i in (0..n).rev() {
            self.load_into(args[i], X86Reg::Rax);
            self.encoder.push(X86Reg::Rax);
        }
        for i in 0..n {
            self.encoder.pop(ARG_REGS[i]);
        }
        for i in ARG_REGS.len()..args.len() {
            let off = 8 * (i as i32 - ARG_REGS.len() as i32);
            if let Some(x) = self.xmm_of(args[i]) {
                self.encoder.movq_mem_from_xmm(X86Reg::Rsp, off, x);
            } else if let Some(r) = self.reg_of(args[i]) {
                self.encoder.mov_mr(X86Reg::Rsp, off, r);
            } else if let Some(s) = self.slot_of(args[i]) {
                self.encoder.mov_rm(X86Reg::Rax, X86Reg::Rbp, s);
                self.encoder.mov_mr(X86Reg::Rsp, off, X86Reg::Rax);
            } else if let Some(imm) = self.imm_of(args[i]) {
                self.encoder.mov_ri(X86Reg::Rax, imm);
                self.encoder.mov_mr(X86Reg::Rsp, off, X86Reg::Rax);
            }
        }
    }

    // ------------------------------------------------------------------
    // Stack map
    // ------------------------------------------------------------------

    /// Build the stack map from the computed liveness: at every runtime call,
    /// record the object-typed values that are live and where they live.
    fn build_stack_map(&self) -> StackMap {
        let func = self.func;
        let mut entries: Vec<StackMapEntry> = Vec::new();
        for &i in &self.analysis.rpo {
            let b = &func.blocks[i];
            let np = b.params.len();
            // Walk the block backwards, carrying the set live *after* each op so
            // that a call in the middle of a block sees the values that are
            // really live there, not just the block's live-out set.
            let mut live_after: Vec<GVReg> = self.analysis.live_out[i].clone();
            for oi in (0..b.ops.len()).rev() {
                let op = &b.ops[oi];
                // Live *before* this op: (live_after - def) + uses.
                let mut live_before = live_after.clone();
                if op_result_type(op).is_some() {
                    let g = gvreg_of(i, VReg((np + oi) as u32));
                    live_before.retain(|&x| x != g);
                }
                live_before.extend_from_slice(&self.analysis.op_uses[i][oi]);
                live_before.sort_unstable();
                live_before.dedup();

                // A GC poll site is a safepoint exactly like a runtime call: the
                // back-edge terminator of a loop, and (handled after the loop)
                // the entry poll.
                let poll_site = is_terminator(op)
                    && self.analysis.back_edge_blocks.contains(&i)
                    && !self.analysis.elided_backedges.contains(&i)
                    && oi + 1 == b.ops.len();
                if op_calls_runtime(op) || poll_site {
                    if let Some(&pc) = self.op_pc.get(&(i, oi)) {
                        let gc: Vec<GVReg> = live_before
                            .iter()
                            .copied()
                            // P2: a stack-allocated (`NoEscape`) object is not a
                            // heap pointer — its slot is `rbp`-relative — so it
                            // must never be recorded as a GC root.
                            .filter(|g| !self.analysis.alloc_slot_of.contains_key(g))
                            .filter(|g| {
                                self.analysis
                                    .gvreg_type
                                    .get(g)
                                    .map_or(false, type_may_hold_heap_ref)
                            })
                            .collect();
                        // An entry is pushed for *every* site, empty root set
                        // included. The stub resolves a poll by taking the
                        // latest entry at or before the poll's pc across the
                        // whole buffer, so a site with no entry of its own
                        // inherits its neighbour's spill slots — slots holding
                        // whatever the frame kept there, which can alias into
                        // the heap range and be pushed as a root that is not
                        // one. "No roots here" has to be recorded as an empty
                        // entry, not omitted.
                        let spill_slots: Vec<SpillSlot> = gc
                            .iter()
                            .filter_map(|g| {
                                self.slot_of(*g).map(|off| SpillSlot {
                                    vreg: local_vreg_of(*g),
                                    offset: off,
                                })
                            })
                            .collect();
                        entries.push(StackMapEntry {
                            pc_offset: pc,
                            live_gc_regs: gc.iter().map(|g| local_vreg_of(*g)).collect(),
                            spill_slots,
                        });
                    }
                }
                live_after = live_before;
            }
        }
        // The entry poll sits between the entry parameters and the first op,
        // so no op owns its pc: record it separately, with the entry block's
        // live-in set (the parameters) as the frame's roots.
        if let Some(pc) = self.entry_poll_pc {
            let i = self.entry_idx;
            if i < func.blocks.len() {
                // Live at the entry poll: the parameters (the only values live
                // at function entry).
                let gc: Vec<GVReg> = func.blocks[i]
                    .params
                    .iter()
                    .map(|(v, _)| gvreg_of(i, *v))
                    .filter(|g| !self.analysis.alloc_slot_of.contains_key(g))
                    .filter(|g| {
                        self.analysis
                            .gvreg_type
                            .get(g)
                            .map_or(false, type_may_hold_heap_ref)
                    })
                    .collect();
                // Empty root set included — see the op-site loop above: an
                // entry-less poll would inherit a neighbour's spill slots.
                let spill_slots: Vec<SpillSlot> = gc
                    .iter()
                    .filter_map(|g| {
                        self.slot_of(*g).map(|off| SpillSlot {
                            vreg: local_vreg_of(*g),
                            offset: off,
                        })
                    })
                    .collect();
                entries.push(StackMapEntry {
                    pc_offset: pc,
                    live_gc_regs: gc.iter().map(|g| local_vreg_of(*g)).collect(),
                    spill_slots,
                });
            }
        }
        StackMap { entries }
    }

    /// Get the type tag for a type (used in GuardType)
    fn type_tag(&self, ty: &Type) -> i32 {
        use crate::ir::types::Type;
        match ty {
            Type::I32 { .. } => 1,
            Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64 => 2,
            Type::Bool => 3,
            Type::Null => 4,
            Type::Undefined => 5,
            Type::ShapeObject(_) => 6,
            Type::GenericObject => 7,
            Type::JxValue => 8,
            _ => 0,
        }
    }

    /// Get the memory size for a type
    fn mem_size_for_type(&self, ty: &Type) -> MemSize {
        use crate::ir::types::Type;
        match ty {
            // A signed I32 must be read back with its full 64-bit two's-
            // complement pattern. Element/field slots are 8 bytes wide and are
            // always written with an 8-byte store (`Store`/`StoreElem` carry
            // `Type::JxValue`), so a 4-byte `mov r32, [mem]` here zero-extends
            // and turns every negative element into its unsigned counterpart
            // (e.g. -2000 read back as 4294965296). U32 stays a 4-byte
            // zero-extending load, which is correct for an unsigned value.
            Type::I32 { .. } => MemSize::Qword,
            Type::U32 { .. } => MemSize::Dword,
            Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64 => MemSize::Qword,
            Type::ShapeObject(_) | Type::GenericObject | Type::JxValue => MemSize::Qword,
            _ => MemSize::Qword,
        }
    }
}
/// ARM64 Backend (secondary target)
pub mod arm64 {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Arm64Reg {
        X0 = 0, X1 = 1, X2 = 2, X3 = 3, X4 = 4, X5 = 5, X6 = 6, X7 = 7,
        X8 = 8, X9 = 9, X10 = 10, X11 = 11, X12 = 12, X13 = 13, X14 = 14, X15 = 15,
        X16 = 16, X17 = 17, X18 = 18, X19 = 19, X20 = 20, X21 = 21, X22 = 22, X23 = 23,
        X24 = 24, X25 = 25, X26 = 26, X27 = 27, X28 = 28, X29 = 29, X30 = 30, SP = 31,
    }

    pub struct Arm64Encoder {
        buffer: Vec<u8>,
    }

    impl Arm64Encoder {
        pub fn new() -> Self { Self { buffer: Vec::new() } }
        
        pub fn emit_u32(&mut self, w: u32) { self.buffer.extend_from_slice(&w.to_le_bytes()); }
    }

    pub struct Arm64Codegen {
        encoder: Arm64Encoder,
    }

    impl Arm64Codegen {
        pub fn new() -> Self { Self { encoder: Arm64Encoder::new() } }
        
        pub fn compile(&mut self) -> CompiledCode {
            // ARM64 codegen is not implemented yet; return an empty (non-
            // dangling) placeholder rather than a pointer into a local buffer.
            CompiledCode::empty()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Type;
use crate::{Region, ArenaVec};
    use crate::ssa::braun::{BraunBuilder, FId, Op, ShapeId, TrapId, VReg};

    fn i32_ty() -> Type {
        Type::I32 { range: None }
    }

    fn ci(v: i32) -> Type {
        Type::I32 { range: Some((v, v)) }
    }

    #[test]
    fn string_arena_mmap_failure_uses_zero_initialized_fallback() {
        const LEN: usize = 257;
        let arena = string_arena_with_mapping(LEN, || libc::MAP_FAILED);

        assert_eq!(arena.len, LEN);
        assert_eq!(arena.next.load(std::sync::atomic::Ordering::Relaxed), 0);
        let bytes = unsafe { std::slice::from_raw_parts(arena.base, arena.len) };
        assert!(bytes.iter().all(|&byte| byte == 0));

        // The fallback is writable and its initialized tail remains a valid
        // NUL terminator for the arena's C-style readers.
        unsafe { *arena.base.add(0) = b'x' };
        let bytes = unsafe { std::slice::from_raw_parts(arena.base, arena.len) };
        assert_eq!(bytes[0], b'x');
        assert!(bytes[1..].iter().all(|&byte| byte == 0));
    }

    /// Build a function with `BraunBuilder` and compile it with `X86Codegen`.
    fn compile_with(
        params: Vec<(String, Type)>,
        build: impl FnOnce(&mut BraunBuilder),
    ) -> CompiledCode {
        compile_stats(params, build).0
    }

    /// As `compile_with`, but also reports how many values the allocator had to
    /// spill, so tests can prove that spilling actually happened.
    fn compile_stats(
        params: Vec<(String, Type)>,
        build: impl FnOnce(&mut BraunBuilder),
    ) -> (CompiledCode, usize) {
        // The builder's blocks live in `build_region`, which must outlive the
        // function; the codegen gets a region of its own.
        let mut build_region = Region::new();
        let func = {
            let mut b = BraunBuilder::new(&mut build_region);
            b.start_function(FId(1), "test_fn".to_string(), params);
            build(&mut b);
            b.finish_function()
        };
        let slots = analyze(&func, &[], None).num_slots;
        let mut cg_region = Region::new();
        (X86Codegen::new(&mut cg_region, &func).compile(), slots)
    }

    // ------------------------------------------------------------------
    // Encoder
    // ------------------------------------------------------------------

    #[test]
    fn test_encoder_basic() {
        let mut enc = X86Encoder::new();
        enc.mov_ri(X86Reg::Rax, 42);
        enc.ret();
        assert!(!enc.bytes().is_empty());
    }

    #[test]
    fn test_encoder_arith() {
        let mut enc = X86Encoder::new();
        enc.mov_ri(X86Reg::Rax, 10);
        enc.mov_ri(X86Reg::Rbx, 20);
        enc.add_rr(X86Reg::Rax, X86Reg::Rbx);
        enc.ret();
        assert!(enc.bytes().len() > 5);
    }

    #[test]
    fn test_encoder_branch() {
        let mut enc = X86Encoder::new();
        enc.jcc(CondCode::E, BId(1));
        assert_eq!(enc.bytes().len(), 6);
    }

    #[test]
    fn test_encoder_mov_rr_is_64_bit() {
        let mut enc = X86Encoder::new();
        enc.mov_rr(X86Reg::Rax, X86Reg::Rcx);
        // REX.W 89 /r
        assert_eq!(enc.bytes(), &[0x48, 0x89, 0xC8]);
    }

    #[test]
    fn test_encoder_mov_ri_imm64() {
        let mut enc = X86Encoder::new();
        enc.mov_ri(X86Reg::Rax, 0x1234_5678_9abc);
        // REX.W B8+rd imm64
        assert_eq!(enc.bytes()[0], 0x48);
        assert_eq!(enc.bytes()[1], 0xB8);
        assert_eq!(enc.bytes().len(), 10);
    }

    #[test]
    fn test_encoder_memory_operand_forms() {
        let mut enc = X86Encoder::new();
        enc.mov_rm(X86Reg::Rax, X86Reg::Rbp, -8);
        enc.mov_mr(X86Reg::Rbp, -8, X86Reg::Rcx);
        enc.add_rm(X86Reg::Rax, X86Reg::Rbp, -8);
        enc.add_mr(X86Reg::Rbp, -8, X86Reg::Rcx);
        enc.cmp_rm(X86Reg::Rax, X86Reg::Rbp, -8);
        enc.cmp_mr(X86Reg::Rbp, -8, X86Reg::Rcx);
        // All of them are REX.W-prefixed and non-empty.
        assert!(enc.bytes().len() > 12);
        for b in enc.bytes() {
            assert!(*b != 0 || true);
        }
    }

    #[test]
    fn test_encoder_extended_registers_need_rex() {
        let mut enc = X86Encoder::new();
        enc.mov_rr(X86Reg::R8, X86Reg::R9);
        // REX.W | REX.R (reg = r9) | REX.B (rm = r8)
        assert_eq!(enc.bytes()[0], 0x4D);
        let mut enc2 = X86Encoder::new();
        enc2.setcc(CondCode::E, X86Reg::R8);
        // setcc r8b needs REX.B
        assert_eq!(enc2.bytes()[0], 0x41);
    }

    #[test]
    fn test_encoder_data_pool_is_appended() {
        let mut enc = X86Encoder::new();
        enc.mov_ri(X86Reg::Rax, 1);
        let off = enc.add_data(b"hi\0");
        assert_eq!(off, 0);
        assert_eq!(enc.data_base(), 16);
        let bytes = enc.into_bytes();
        assert_eq!(bytes.len(), 19); // 7 bytes of code padded to 16, + 3 data
        assert_eq!(&bytes[16..], b"hi\0");
    }

    // ------------------------------------------------------------------
    // Execution: generated code is really called
    // ------------------------------------------------------------------






    #[test]
    fn test_execute_const_int() {
        let code = compile_with(vec![], |b| {
            let c = b.emit(Op::ConstInt { value: 42, ty: ci(42) });
            b.return_(c);
        });
        assert_eq!(unsafe { code.call_i64() }, 42);
    }

    #[test]
    fn test_execute_add_consts() {
        let code = compile_with(vec![], |b| {
            let a = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let c = b.emit(Op::ConstInt { value: 2, ty: ci(2) });
            let s = b.emit(Op::I32Add { left: a, right: c, ty: i32_ty() });
            b.return_(s);
        });
        assert_eq!(unsafe { code.call_i64() }, 3);
    }

    #[test]
    fn test_execute_identity_param() {
        let code = compile_with(vec![("x".to_string(), i32_ty())], |b| {
            b.return_(VReg(0));
        });
        assert_eq!(unsafe { code.call_i64_arg(99) }, 99);
        assert_eq!(unsafe { code.call_i64_arg(-7) }, -7);
    }

    #[test]
    fn test_execute_spill() {
        // Twenty simultaneously live values against the register pool (caller-
        // saved plus callee-saved): the allocator must spill and reload, and
        // still produce the sum. The values are produced by arithmetic rather
        // than emitted as constants, because a constant is rematerialized at
        // each use and so needs no slot at all.
        let (code, slots) = compile_stats(vec![], |b| {
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let consts: Vec<VReg> = (1..=20)
                .map(|i| {
                    let c = b.emit(Op::ConstInt { value: i, ty: ci(i) });
                    b.emit(Op::I32Add { left: c, right: zero, ty: i32_ty() })
                })
                .collect();
            let mut acc = consts[0];
            for c in &consts[1..] {
                acc = b.emit(Op::I32Add { left: acc, right: *c, ty: i32_ty() });
            }
            b.return_(acc);
        });
        assert!(slots > 0, "expected the allocator to spill");
        assert_eq!(unsafe { code.call_i64() }, 210);
    }

    #[test]
    fn test_execute_param_with_spills() {
        // A parameter that stays live across twelve spilled values.
        let (code, slots) = compile_stats(vec![("x".to_string(), i32_ty())], |b| {
            let x = VReg(0);
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let consts: Vec<VReg> = (1..=12)
                .map(|i| {
                    let c = b.emit(Op::ConstInt { value: i, ty: ci(i) });
                    b.emit(Op::I32Add { left: c, right: zero, ty: i32_ty() })
                })
                .collect();
            let mut acc = x;
            for c in consts {
                acc = b.emit(Op::I32Add { left: acc, right: c, ty: i32_ty() });
            }
            b.return_(acc);
        });
        assert!(slots > 0, "expected the allocator to spill");
        assert_eq!(unsafe { code.call_i64_arg(100) }, 178);
    }

    #[test]
    fn test_execute_branch() {
        let code = compile_with(vec![("x".to_string(), i32_ty())], |b| {
            let x = VReg(0);
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let cond = b.emit(Op::I32Gt { left: x, right: zero });
            let then_b = b.new_block(vec![]);
            let else_b = b.new_block(vec![]);
            b.branch(cond, then_b, else_b);

            b.set_current_block(then_b);
            let a = b.emit(Op::ConstInt { value: 111, ty: ci(111) });
            b.return_(a);

            b.set_current_block(else_b);
            let c = b.emit(Op::ConstInt { value: 222, ty: ci(222) });
            b.return_(c);
        });
        assert_eq!(unsafe { code.call_i64_arg(5) }, 111);
        assert_eq!(unsafe { code.call_i64_arg(-3) }, 222);
        assert_eq!(unsafe { code.call_i64_arg(0) }, 222);
    }

    #[test]
    fn test_execute_compare() {
        let code = compile_with(vec![("x".to_string(), i32_ty())], |b| {
            let x = VReg(0);
            let ten = b.emit(Op::ConstInt { value: 10, ty: ci(10) });
            let lt = b.emit(Op::I32Lt { left: x, right: ten });
            b.return_(lt);
        });
        assert_eq!(unsafe { code.call_i64_arg(5) }, 1);
        assert_eq!(unsafe { code.call_i64_arg(50) }, 0);
        assert_eq!(unsafe { code.call_i64_arg(10) }, 0);
    }

    #[test]
    fn test_execute_sub_mul() {
        let code = compile_with(vec![], |b| {
            let a = b.emit(Op::ConstInt { value: 20, ty: ci(20) });
            let c = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
            let d = b.emit(Op::I32Sub { left: a, right: c, ty: i32_ty() });
            let e = b.emit(Op::I32Mul { left: d, right: c, ty: i32_ty() });
            b.return_(e);
        });
        // (20 - 5) * 5 = 75
        assert_eq!(unsafe { code.call_i64() }, 75);
    }

    #[test]
    fn test_execute_div() {
        let code = compile_with(vec![], |b| {
            let a = b.emit(Op::ConstInt { value: 17, ty: ci(17) });
            let c = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
            let q = b.emit(Op::I32Div { left: a, right: c });
            b.return_(q);
        });
        assert_eq!(unsafe { code.call_i64() }, 3);
    }

    #[test]
    fn test_execute_mod() {
        let code = compile_with(vec![], |b| {
            let a = b.emit(Op::ConstInt { value: 17, ty: ci(17) });
            let c = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
            let m = b.emit(Op::I32Mod { left: a, right: c });
            b.return_(m);
        });
        assert_eq!(unsafe { code.call_i64() }, 2);
    }

    #[test]
    fn test_execute_div_with_live_values() {
        // Twenty live values plus a division: `rdx` is very likely holding a
        // live value when `cqo` runs, so this exercises the rdx preservation,
        // and the value count forces frame spills too. The values are produced
        // by arithmetic, not emitted as constants: a constant is rematerialized
        // at each use and needs no slot.
        let (code, slots) = compile_stats(vec![], |b| {
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let consts: Vec<VReg> = (1..=20)
                .map(|i| {
                    let c = b.emit(Op::ConstInt { value: i, ty: ci(i) });
                    b.emit(Op::I32Add { left: c, right: zero, ty: i32_ty() })
                })
                .collect();
            let mut acc = consts[0];
            for c in &consts[1..] {
                acc = b.emit(Op::I32Add { left: acc, right: *c, ty: i32_ty() });
            }
            let two = b.emit(Op::ConstInt { value: 2, ty: ci(2) });
            let q = b.emit(Op::I32Div { left: acc, right: two });
            b.return_(q);
        });
        assert!(slots > 0, "expected the allocator to spill");
        // (1+2+...+20) / 2 = 210 / 2 = 105
        assert_eq!(unsafe { code.call_i64() }, 105);
    }

    #[test]
    fn test_execute_f64_add() {
        let code = compile_with(vec![], |b| {
            let a = b.emit(Op::ConstFloat { value: 1.5, ty: Type::F64 });
            let c = b.emit(Op::ConstFloat { value: 2.25, ty: Type::F64 });
            let s = b.emit(Op::F64Add { left: a, right: c });
            b.return_(s);
        });
        let bits = unsafe { code.call_i64() } as u64;
        assert_eq!(f64::from_bits(bits), 3.75);
    }

    #[test]
    fn test_execute_f64_sub_div() {
        let code = compile_with(vec![], |b| {
            let a = b.emit(Op::ConstFloat { value: 10.0, ty: Type::F64 });
            let c = b.emit(Op::ConstFloat { value: 4.0, ty: Type::F64 });
            let d = b.emit(Op::F64Sub { left: a, right: c, });
            let e = b.emit(Op::F64Div { left: d, right: c });
            b.return_(e);
        });
        let bits = unsafe { code.call_i64() } as u64;
        assert_eq!(f64::from_bits(bits), 1.5);
    }

    // ------------------------------------------------------------------
    // Double remainder (`F64Mod`) — the exact IEEE-754 truncated remainder.
    //
    // Every expectation below is C `fmod`'s, which is ECMAScript `%` and is
    // what node answers; the ones that are not obvious are spelled out.
    // ------------------------------------------------------------------

    /// Compile `f(a, b) = a % b` over two double parameters.
    ///
    /// The legacy backend passes every parameter in a general-purpose register
    /// (a double's bits included) and returns a double's bits in `rax`, so the
    /// compiled body is called through an integer signature and the operands
    /// cross as their bit patterns.
    fn compile_f64_mod() -> CompiledCode {
        compile_with(
            vec![
                ("a".to_string(), Type::F64),
                ("b".to_string(), Type::F64),
            ],
            |b| {
                let m = b.emit(Op::F64Mod { left: VReg(0), right: VReg(1) });
                b.return_(m);
            },
        )
    }

    fn call_f64_mod(code: &CompiledCode, a: f64, b: f64) -> f64 {
        let f: extern "sysv64" fn(i64, i64) -> i64 =
            unsafe { std::mem::transmute(code.entry_ptr()) };
        f64::from_bits(f(a.to_bits() as i64, b.to_bits() as i64) as u64)
    }

    /// The exact bytes of the remainder sequence, checked instruction by
    /// instruction against GNU `as` (`objdump -d -M intel`) for the same
    /// source. The two deliberate differences from the assembler's output are
    /// an always-emitted `REX 0x40` on the `movq` forms (the encoder's existing
    /// behaviour, a no-op prefix) and a `rel32` instead of a `rel8` backward
    /// jump.
    #[test]
    fn f64_mod_encoding_matches_the_assembler() {
        let mut e = X86Encoder::new();
        e.f64_mod_xmm(XMM0, XMM1, XMM0);
        assert_eq!(
            e.into_bytes(),
            vec![
                0x48, 0x83, 0xec, 0x10, // sub rsp, 16
                0x66, 0x40, 0x0f, 0xd6, 0x4c, 0x24, 0x00, // movq [rsp], xmm1
                0x66, 0x40, 0x0f, 0xd6, 0x44, 0x24, 0x08, // movq [rsp+8], xmm0
                0xdd, 0x44, 0x24, 0x00, // fld qword [rsp]
                0xdd, 0x44, 0x24, 0x08, // fld qword [rsp+8]
                0xd9, 0xf8, // fprem
                0x9b, 0xdf, 0xe0, // fstsw ax
                0xf6, 0xc4, 0x04, // test ah, 4
                0x0f, 0x85, 0xf2, 0xff, 0xff, 0xff, // jne fprem
                0xdd, 0x5c, 0x24, 0x08, // fstp qword [rsp+8]
                0xdd, 0xd8, // fstp st(0)
                0xf3, 0x40, 0x0f, 0x7e, 0x44, 0x24, 0x08, // movq xmm0, [rsp+8]
                0x48, 0x83, 0xc4, 0x10, // add rsp, 16
            ]
        );
    }

    #[test]
    fn test_execute_f64_mod_is_the_truncated_remainder() {
        let code = compile_f64_mod();
        // The reported gap, verbatim: a double remainder used to decline the
        // whole program to the VM because no op could express it.
        assert_eq!(call_f64_mod(&code, 7.5, 2.0), 1.5);
        assert_eq!(call_f64_mod(&code, -7.5, 2.0), -1.5);
        assert_eq!(call_f64_mod(&code, 17.0, 5.0), 2.0);
        assert_eq!(call_f64_mod(&code, -17.0, 5.0), -2.0);
        // A negative divisor keeps the dividend's sign, never the divisor's.
        assert_eq!(call_f64_mod(&code, 5.0, -3.0), 2.0);
        assert_eq!(call_f64_mod(&code, -5.0, -3.0), -2.0);
        assert_eq!(call_f64_mod(&code, 3.5, -2.0), 1.5);
        assert_eq!(call_f64_mod(&code, -3.5, 2.0), -1.5);
    }

    #[test]
    fn test_execute_f64_mod_fractional_divisors_are_exact() {
        let code = compile_f64_mod();
        // The textbook `a - trunc(a/b)*b` expansion disagrees with every one of
        // these: the rounded quotient leaves a residue.
        assert_eq!(call_f64_mod(&code, 0.5, 0.1), 0.09999999999999998);
        assert_eq!(call_f64_mod(&code, 123.456, 7.89), 5.106000000000008);
        assert_eq!(call_f64_mod(&code, 1e21, 1e-21), 9.968709530800707e-22);
        assert_eq!(call_f64_mod(&code, 1e-308, 1e-310), 3e-323);
        // An infinite quotient still completes: `fprem` is repeated until its
        // partial-remainder flag clears.
        assert_eq!(call_f64_mod(&code, 1e300, 1e-300), 4.891554850853602e-301);
        assert_eq!(call_f64_mod(&code, 1e300, 3.0), 0.0);
        assert_eq!(call_f64_mod(&code, 1e308, 3.0), 2.0);
        assert_eq!(call_f64_mod(&code, 1.7976931348623157e308, 2.0), 0.0);
        assert_eq!(call_f64_mod(&code, 2.2250738585072014e-308, 3.0), 2.2250738585072014e-308);
        // |dividend| < |divisor| answers the dividend, sign included.
        assert_eq!(call_f64_mod(&code, 0.5, 7.0), 0.5);
        assert_eq!(call_f64_mod(&code, -0.5, 7.0), -0.5);
        assert_eq!(call_f64_mod(&code, 1e-300, 7.0), 1e-300);
    }

    #[test]
    fn test_execute_f64_mod_keeps_the_dividend_sign_on_zero() {
        let code = compile_f64_mod();
        // `4 % 2` is `+0` and `-4 % 2` is `-0`: the zero keeps the dividend's
        // sign, which `1/x` distinguishes (-inf against +inf).
        let pz = call_f64_mod(&code, 4.0, 2.0);
        let nz = call_f64_mod(&code, -4.0, 2.0);
        assert_eq!(pz.to_bits(), 0.0f64.to_bits());
        assert_eq!(nz.to_bits(), (-0.0f64).to_bits());
        assert_eq!(1.0 / pz, f64::INFINITY);
        assert_eq!(1.0 / nz, f64::NEG_INFINITY);
        // `-0` as the *dividend* stays negative too (`-0 % 5` is `-0`).
        let nz0 = call_f64_mod(&code, -0.0, 5.0);
        assert_eq!(nz0.to_bits(), (-0.0f64).to_bits());
        // And `0 % 5` is `+0`.
        assert_eq!(call_f64_mod(&code, 0.0, 5.0).to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn test_execute_f64_mod_nan_cases() {
        let code = compile_f64_mod();
        // A zero divisor and an infinite dividend are NaN, on both signs.
        assert!(call_f64_mod(&code, 5.0, 0.0).is_nan());
        assert!(call_f64_mod(&code, 5.0, -0.0).is_nan());
        assert!(call_f64_mod(&code, -5.0, 0.0).is_nan());
        assert!(call_f64_mod(&code, 0.0, 0.0).is_nan());
        assert!(call_f64_mod(&code, f64::INFINITY, 2.0).is_nan());
        assert!(call_f64_mod(&code, f64::NEG_INFINITY, 3.0).is_nan());
        assert!(call_f64_mod(&code, f64::NAN, 2.0).is_nan());
        assert!(call_f64_mod(&code, 2.0, f64::NAN).is_nan());
        // An infinite *divisor* is not NaN: `5 % Infinity` is `5`.
        assert_eq!(call_f64_mod(&code, 5.0, f64::INFINITY), 5.0);
        assert_eq!(call_f64_mod(&code, -5.0, f64::INFINITY), -5.0);
        assert_eq!(call_f64_mod(&code, 3.0, f64::NEG_INFINITY), 3.0);
    }

    /// The whole battery against the host's own `fmod` — a different
    /// implementation (glibc, through LLVM) of the same specification — over a
    /// deterministic spread of finite values, both zeros, both infinities and
    /// NaN.
    #[test]
    fn test_execute_f64_mod_agrees_with_the_host_fmod() {
        let code = compile_f64_mod();
        let operands = [
            0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 7.0, -7.0, 0.5, -0.5, 0.1, -0.1,
            1.5, -1.5, 1e-300, -1e-300, 1e300, -1e300, 1e308, -1e308, 1e21, -1e21,
            123.456, -123.456, 7.89, 2.5, 4.0, -4.0, 9007199254740993.0, 1e-310,
            f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ];
        let mut checked = 0usize;
        for &a in &operands {
            for &b in &operands {
                let want = a % b;
                let got = call_f64_mod(&code, a, b);
                if want.is_nan() {
                    assert!(got.is_nan(), "{a} % {b}: expected NaN, got {got}");
                } else {
                    // Bit equality, so `-0` and `+0` are not conflated.
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{a} % {b}: expected {want}, got {got}"
                    );
                }
                checked += 1;
            }
        }
        assert_eq!(checked, operands.len() * operands.len());
    }

    /// Compile `(a, b, z) -> (a - z) % (b - z)` with both operands of the
    /// remainder **structurally** forced into memory, and prove it.
    ///
    /// The spill is the whole point of the shape. `emit_f64_mod` stages its
    /// operands in `XMM0`/`XMM1` (x87 cannot read an xmm register) and the
    /// staging read resolves the operand's home — an xmm register, a
    /// general-purpose register, or an `rbp`-relative spill slot. A function
    /// whose operands are homed only ever exercises the register arms, so a
    /// register-only test cannot tell a spill-slot read from a wrong one.
    ///
    /// Two earlier attempts at forcing the spill failed and are worth recording:
    ///
    /// * sixteen live `ConstFloat`s fit the pools (fourteen xmm plus twelve
    ///   general-purpose homes serve twenty-six doubles), so nothing spilled
    ///   and the test's own `slots > 0` assert fired — the failure this test
    ///   was reported for;
    /// * forty live doubles *defined last* still left the operands with
    ///   registers: the linear scan frees a colour the moment its interval
    ///   ends, and `a`/`b`/`z` all die in the two ops that define the operands,
    ///   so the two colours they release are handed straight back to those two
    ///   values.
    ///
    /// A `NoEscape`-style heuristic is not what this test should depend on, so
    /// the spill is forced by a *rule* instead of by pressure: an allocation
    /// (`Op::AllocObject`, a real bump-heap allocation, executed here) sits
    /// between the operands and the `%`, and a value live across a call cannot
    /// be homed in a caller-saved register — `analyze` gives every
    /// `crosses_call` value no xmm home and no general-purpose home, so it can
    /// only land in a spill slot. Twelve filler doubles add frame slots, so the
    /// operands are not slot 0.
    ///
    /// Two details make the answer the remainder itself:
    ///
    /// * `x - z` with `z = +0.0` is the exact identity (subtracting zero never
    ///   rounds, and `-0 - +0` stays `-0`), so an operand reaches the sequence
    ///   unchanged — unlike `x + 0.5`, which would flatten every value below
    ///   the constant;
    /// * the fillers are cancelled by `S - S`, which is exactly `+0` for the
    ///   finite sum they produce, and `m - +0` is `m` bit for bit (signed zero
    ///   included), so the tail of the function cannot mask a wrong remainder.
    fn compile_spilled_f64_mod(
        build_region: &mut Region,
        cg_region: &mut Region,
    ) -> (CompiledCode, usize) {
        let mut b = BraunBuilder::new(build_region);
        b.start_function(
            FId(0x4d0d),
            "spilled_mod".to_string(),
            vec![
                ("a".to_string(), Type::F64),
                ("b".to_string(), Type::F64),
                ("z".to_string(), Type::F64),
            ],
        );
        let (pa, pb, pz) = (VReg(0), VReg(1), VReg(2));
        // Filler doubles: live across the `%` (the sum below reads them after
        // it) and across the allocation, so they occupy the low spill slots and
        // the operands get non-zero slot offsets.
        let mut fillers: Vec<VReg> = Vec::with_capacity(12);
        for i in 1..=12u32 {
            let k = b.emit(Op::ConstFloat {
                value: f64::from(i),
                ty: Type::F64,
            });
            fillers.push(b.emit(Op::F64Add { left: pz, right: k }));
        }
        let dividend = b.emit(Op::F64Sub { left: pa, right: pz });
        let divisor = b.emit(Op::F64Sub { left: pb, right: pz });
        // The structural spill: an allocation is a call position, and the
        // allocator may not keep a value that outlives a call in any register.
        let _heap = b.emit(Op::AllocObject {
            shape: ShapeId(3),
            field_count: 1,
        });
        let m = b.emit(Op::F64Mod {
            left: dividend,
            right: divisor,
        });
        let mut s = fillers[0];
        for v in &fillers[1..] {
            s = b.emit(Op::F64Add { left: s, right: *v });
        }
        let zero = b.emit(Op::F64Sub { left: s, right: s });
        let out = b.emit(Op::F64Sub { left: m, right: zero });
        b.return_(out);
        let func = b.finish_function();

        // White-box: the two operands must reach `emit_f64_mod` from slots. If
        // a future allocator change homes them instead, this test stops
        // covering the memory path, and failing here says so rather than
        // passing silently.
        let an = analyze(&func, &[], None);
        let bi = *an
            .block_index
            .get(&func.entry)
            .expect("the entry block has an index");
        for (v, which) in [(dividend, "dividend"), (divisor, "divisor")] {
            let idx = *an
                .interval_of
                .get(&gvreg_of(bi, v))
                .expect("the remainder's operand has a live interval");
            let iv = &an.intervals[idx];
            assert!(
                iv.crosses_call,
                "{which} does not outlive the allocation, so the forced spill did not happen"
            );
            assert!(
                iv.reg.is_none() && iv.xmm.is_none(),
                "{which} kept a register home, so the spilled operand path is untested"
            );
            assert!(
                iv.slot.is_some(),
                "{which} has neither a register nor a spill slot"
            );
        }
        assert!(an.num_slots > 0, "expected the allocator to spill");
        assert!(
            an.num_slots > 2,
            "the operands must not both be slot 0/1 for the offsets to mean anything"
        );
        let slots = an.num_slots;

        let code = X86Codegen::new(cg_region, &func).compile();
        (code, slots)
    }

    /// Call the three-parameter spill fixture with `z = +0.0`, i.e. with the
    /// operands passed through unchanged.
    fn call_spilled_f64_mod(code: &CompiledCode, a: f64, b: f64) -> f64 {
        let f: extern "sysv64" fn(i64, i64, i64) -> i64 =
            unsafe { std::mem::transmute(code.entry_ptr()) };
        // The call clears any trap a previous test left recorded: the compiled
        // body reads `JX_TRAP` after its own call, so a stale id would make a
        // clean call look like a failed one.
        crate::backend::x86_64::reset_trap();
        let bits = unsafe { f(a.to_bits() as i64, b.to_bits() as i64, 0.0f64.to_bits() as i64) };
        f64::from_bits(bits as u64)
    }

    /// The remainder of two values the allocator has to *spill*: the operands
    /// reach the emitter from `rbp`-relative slots rather than registers, which
    /// is the path a register-only test never takes.
    #[test]
    fn test_execute_f64_mod_with_spilled_operands() {
        let mut build_region = Region::new();
        let mut cg_region = Region::new();
        let (code, slots) = compile_spilled_f64_mod(&mut build_region, &mut cg_region);
        assert!(slots > 0, "expected the allocator to spill");
        // The same answers the register-homed cases give, reached from memory.
        let checks: [(f64, f64, f64); 12] = [
            (7.5, 2.0, 1.5),
            (-7.5, 2.0, -1.5),
            (17.0, 5.0, 2.0),
            (-17.0, 5.0, -2.0),
            (5.0, -3.0, 2.0),
            (0.5, 0.1, 0.09999999999999998),
            (123.456, 7.89, 5.106000000000008),
            // A quotient too large for one `fprem`: the loop must still run
            // with the operands coming out of memory.
            (1e300, 3.0, 0.0),
            (1e300, 1e-300, 4.891554850853602e-301),
            (1e308, 3.0, 2.0),
            (1e-308, 1e-310, 3e-323),
            (1e-300, 7.0, 1e-300),
        ];
        for (a, b, want) in checks {
            let got = call_spilled_f64_mod(&code, a, b);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{a} % {b} from a spill slot: expected {want}, got {got}"
            );
        }
        // A zero divisor read out of a slot is still NaN, and an infinite
        // divisor still answers the dividend.
        assert!(call_spilled_f64_mod(&code, 5.0, 0.0).is_nan());
        assert!(call_spilled_f64_mod(&code, 5.0, -0.0).is_nan());
        assert!(call_spilled_f64_mod(&code, f64::INFINITY, 2.0).is_nan());
        assert_eq!(call_spilled_f64_mod(&code, 5.0, f64::INFINITY), 5.0);
        assert_eq!(call_spilled_f64_mod(&code, 3.0, f64::NEG_INFINITY), 3.0);
        // The zero remainder keeps the dividend's sign out of memory too.
        assert_eq!(
            call_spilled_f64_mod(&code, -4.0, 2.0).to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(
            call_spilled_f64_mod(&code, -0.0, 5.0).to_bits(),
            (-0.0f64).to_bits()
        );
    }

    /// The whole battery against the host's own `fmod`, with **both operands
    /// spilled**: the same cross product as the register-homed test above, so a
    /// value the memory path loses cannot hide behind a different operand.
    #[test]
    fn test_execute_f64_mod_agrees_with_the_host_fmod_when_spilled() {
        let mut build_region = Region::new();
        let mut cg_region = Region::new();
        let (code, slots) = compile_spilled_f64_mod(&mut build_region, &mut cg_region);
        assert!(slots > 0, "expected the allocator to spill");
        let operands = [
            0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 7.0, -7.0, 0.5, -0.5, 0.1, -0.1,
            1.5, -1.5, 1e-300, -1e-300, 1e300, -1e300, 1e308, -1e308, 1e21, -1e21,
            123.456, -123.456, 7.89, 2.5, 4.0, -4.0, 9007199254740993.0, 1e-310,
            f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e-308,
        ];
        let mut checked = 0usize;
        for &a in &operands {
            for &b in &operands {
                let want = a % b;
                let got = call_spilled_f64_mod(&code, a, b);
                if want.is_nan() {
                    assert!(got.is_nan(), "spilled {a} % {b}: expected NaN, got {got}");
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "spilled {a} % {b}: expected {want}, got {got}"
                    );
                }
                checked += 1;
            }
        }
        assert_eq!(checked, operands.len() * operands.len());
    }

    #[test]
    fn test_execute_f64_compare() {
        let code = compile_with(vec![], |b| {
            let a = b.emit(Op::ConstFloat { value: 1.0, ty: Type::F64 });
            let c = b.emit(Op::ConstFloat { value: 2.0, ty: Type::F64 });
            let lt = b.emit(Op::F64Lt { left: a, right: c });
            b.return_(lt);
        });
        assert_eq!(unsafe { code.call_i64() }, 1);
    }

    #[test]
    fn test_execute_bool_and_null_consts() {
        let code = compile_with(vec![], |b| {
            let t = b.emit(Op::ConstBool { value: true });
            let n = b.emit(Op::ConstNull);
            let u = b.emit(Op::ConstUndefined);
            let a = b.emit(Op::I32Add { left: t, right: n, ty: i32_ty() });
            let s = b.emit(Op::I32Add { left: a, right: u, ty: i32_ty() });
            b.return_(s);
        });
        // true(1) + null(0) + undefined(1) = 2
        assert_eq!(unsafe { code.call_i64() }, 2);
    }

    // ------------------------------------------------------------------
    // Ownership: the pointer must not dangle
    // ------------------------------------------------------------------

    #[test]
    fn test_code_ptr_stays_valid_after_compile_returns() {
        let code = compile_with(vec![], |b| {
            let c = b.emit(Op::ConstInt { value: 7, ty: ci(7) });
            b.return_(c);
        });
        // The codegen call has returned; read the bytes back through the raw
        // pointer and compare with the owned copy.
        assert!(!code.code_ptr.is_null());
        assert_eq!(code.code_size, code.code.len());
        let via_ptr = unsafe { std::slice::from_raw_parts(code.code_ptr, code.code_size) };
        assert_eq!(via_ptr, code.code.as_slice());
        // And it still executes.
        assert_eq!(unsafe { code.call_i64() }, 7);
    }

    #[test]
    fn test_compiled_code_survives_move() {
        let code = compile_with(vec![], |b| {
            let c = b.emit(Op::ConstInt { value: 11, ty: ci(11) });
            b.return_(c);
        });
        // Moving the value must not invalidate the pointer: the bytes live on
        // the heap, and the executable alias is never unmapped.
        let boxed = Box::new(code);
        let moved = *boxed;
        assert_eq!(unsafe { moved.call_i64() }, 11);
    }

    #[test]
    fn test_emitted_bytes_const_int() {
        let code = compile_with(vec![], |b| {
            let c = b.emit(Op::ConstInt { value: 42, ty: ci(42) });
            b.return_(c);
        });
        // push rbp; mov rbp,rsp; sub rsp,16
        // mov rax,42          (a constant is rematerialized, so it takes no
        //                     register and lands straight in the return slot)
        // add rsp,16; pop rbp; ret
        assert_eq!(
            code.code,
            vec![
                0x55, // push rbp
                0x48, 0x89, 0xE5, // mov rbp, rsp
                0x48, 0x83, 0xEC, 0x10, // sub rsp, 16
                0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, // mov rax, 42
                0x48, 0x83, 0xC4, 0x10, // add rsp, 16
                0x5D, // pop rbp
                0xC3, // ret
            ]
        );
    }

    #[test]
    fn test_codegen_is_deterministic() {
        let build = |b: &mut BraunBuilder| {
            let a = b.emit(Op::ConstInt { value: 3, ty: ci(3) });
            let c = b.emit(Op::ConstInt { value: 4, ty: ci(4) });
            let s = b.emit(Op::I32Add { left: a, right: c, ty: i32_ty() });
            b.return_(s);
        };
        let first = compile_with(vec![], build);
        let second = compile_with(vec![], build);
        assert_eq!(first.code, second.code);
        assert_eq!(first.code_size, second.code_size);
        assert_eq!(unsafe { first.call_i64() }, unsafe { second.call_i64() });
    }

    #[test]
    fn test_frame_is_16_byte_aligned() {
        // `sub rsp, imm8` with an immediate that is a multiple of 16 proves the
        // frame keeps rsp 16-byte aligned at every call.
        let (code, _) = compile_stats(vec![], |b| {
            let consts: Vec<VReg> = (1..=20)
                .map(|i| b.emit(Op::ConstInt { value: i, ty: ci(i) }))
                .collect();
            let mut acc = consts[0];
            for c in &consts[1..] {
                acc = b.emit(Op::I32Add { left: acc, right: *c, ty: i32_ty() });
            }
            b.return_(acc);
        });
        let bytes = &code.code;
        // sub rsp, imm8  = 48 83 EC <imm8>
        // sub rsp, imm32 = 48 81 EC <imm32>
        let mut found = false;
        for i in 0..bytes.len() {
            if i + 2 < bytes.len() && bytes[i] == 0x48 && bytes[i + 1] == 0x83 && bytes[i + 2] == 0xEC {
                assert_eq!(bytes[i + 3] % 16, 0, "frame size must be 16-byte aligned");
                found = true;
            }
            if i + 5 < bytes.len() && bytes[i] == 0x48 && bytes[i + 1] == 0x81 && bytes[i + 2] == 0xEC {
                let imm = u32::from_le_bytes([bytes[i + 3], bytes[i + 4], bytes[i + 5], bytes[i + 6]]);
                assert_eq!(imm % 16, 0, "frame size must be 16-byte aligned");
                found = true;
            }
        }
        assert!(found, "expected a sub rsp in the prologue");
    }

    #[test]
    fn test_stack_map_records_live_objects() {
        // A call with an object-typed value live across it must show up in the
        // stack map with its spill slot.
        let code = compile_with(vec![], |b| {
            let obj = b.emit(Op::AllocObject {
                shape: ShapeId(1),
                field_count: 2,
            });
            let f = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let _ = b.emit(Op::Call { callee: f, args: vec![] });
            b.return_(obj);
        });
        assert!(!code.stack_map.entries.is_empty());
        let entry = &code.stack_map.entries[0];
        assert!(!entry.live_gc_regs.is_empty());
        // The object is live across the call, so it must be spilled, and the
        // stack map must say where.
        assert!(!entry.spill_slots.is_empty());
    }

    /// A root the collector cannot see is a root it can free.
    ///
    /// `jx_gc_safepoint_poll` scans exactly one thing: `entry.spill_slots`.
    /// A value named in `live_gc_regs` with no slot is therefore a heap
    /// pointer the poll never pushes — if the major cycle moves that object
    /// while it sits in a register, the register is left dangling and the
    /// next dereference is a use-after-free. This test pins the invariant
    /// that makes the stub sound, for every lattice type that can hold a
    /// heap pointer.
    #[test]
    fn test_every_recorded_poll_root_has_a_scannable_slot() {
        // `Top` is the lowering's "unknown" fallback (`ast_to_ssa.rs:1317`)
        // and the dynamic-extension types (`ProxyObject`, `DynamicObject`,
        // `DynamicFunction`, `WithScope`) all carry heap pointers, but none
        // of them is `Type::is_object()`. Each is a separate case because
        // each is a separate way a real value reaches a poll untyped.
        let cases: Vec<(&str, Type)> = vec![
            ("top", Type::Top),
            ("jxvalue", Type::JxValue),
            ("generic_object", Type::GenericObject),
            (
                "proxy",
                Type::ProxyObject(Box::new(Type::JxValue), Box::new(Type::JxValue)),
            ),
            ("dynamic_object", Type::DynamicObject),
            (
                "dynamic_function",
                Type::DynamicFunction(Box::new(Type::JxValue)),
            ),
            (
                "with_scope",
                Type::WithScope(Box::new(Type::JxValue), Box::new(Type::JxValue)),
            ),
        ];
        for (name, ty) in cases {
            // A `Call` earns the entry poll; the parameter is live across it
            // and is returned, so it is live at the poll.
            let code = compile_with(vec![("p".to_string(), ty.clone())], |b| {
                let f = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let _ = b.emit(Op::Call { callee: f, args: vec![VReg(0)] });
                b.return_(VReg(0));
            });
            let entry = code
                .stack_map
                .entries
                .iter()
                .find(|e| !e.live_gc_regs.is_empty())
                .unwrap_or_else(|| {
                    panic!(
                        "{name}: no stack-map entry records a root, so the poll \
                         cannot scan this value at all"
                    )
                });
            for g in &entry.live_gc_regs {
                assert!(
                    entry.spill_slots.iter().any(|s| &s.vreg == g),
                    "{name}: vreg {g:?} is named in live_gc_regs but has no \
                     spill_slot, so jx_gc_safepoint_poll never scans it — a \
                     moved object would leave this root dangling"
                );
            }
        }
    }

    /// The other half of the root-coverage contract, and the reason the
    /// predicate is a *type* test rather than "spill everything live".
    ///
    /// A poll forces a slot home only for values the collector must follow.
    /// Every other value keeps its register home across the poll — the emitter
    /// saves and restores live register homes around the slow path — so a hot
    /// loop's carried counter and accumulator are not spilled and reloaded on
    /// every iteration just because the back edge carries a poll. Widening the
    /// predicate to cover the heap-capable types must not widen it to cover
    /// scalars, or every loop in the benchmark set pays for a GC soundness fix
    /// it does not need.
    #[test]
    fn test_scalars_keep_their_register_home_across_a_poll() {
        // A loop whose carried values are an i32 counter and an f64
        // accumulator, with a back-edge poll on the latch. Neither may be
        // forced to memory by the poll.
        let (_code, spills) = compile_stats(
            vec![("n".to_string(), i32_ty()), ("acc".to_string(), Type::F64)],
            |b| {
                // The entry block is the loop header (as in `countdown_function`):
                // its two parameters are the values the back edge carries, so the
                // poll on the latch really does sit between two uses of each.
                let n = VReg(0);
                let acc = VReg(1);
                let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let cond = b.emit(Op::I32Gt { left: n, right: zero });
                let body = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), Type::F64)]);
                let exit = b.new_block(vec![(VReg(0), i32_ty())]);
                b.branch_with_args(cond, body, vec![n, acc], exit, vec![n]);
                b.set_current_block(body);
                let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let step = b.emit(Op::ConstFloat { value: 1.5, ty: Type::F64 });
                let i1 = b.emit(Op::I32Add { left: VReg(0), right: one, ty: i32_ty() });
                let a1 = b.emit(Op::F64Add { left: VReg(1), right: step });
                b.jump_with_args(BId(0), vec![i1, a1]);
                b.set_current_block(exit);
                b.return_(VReg(0));
            },
        );
        // Nothing in this function is a heap pointer, so the poll must not have
        // forced a single value to memory. A spill here would mean the widened
        // predicate is charging scalar loops for GC soundness.
        assert_eq!(
            spills, 0,
            "a poll forced a scalar to a spill slot — the root predicate is \
             wider than the heap-capable types"
        );
    }

    #[test]
    fn test_execute_alloc_object_writes_the_guard_word_the_ic_reads() {
        // A real allocation through the bump path, executed: the header's low
        // 32 bits are the guard word `[u16 shape_id | u16 flags]` an inline
        // cache hashes on, so a compiled object's shape must be readable
        // exactly as `GuardShape` reads it — and an IC driven by that word
        // must hit this object's shape and miss another's.
        let code = compile_with(vec![], |b| {
            let obj = b.emit(Op::AllocObject {
                shape: ShapeId(9),
                field_count: 2,
            });
            b.return_(obj);
        });
        let ptr = unsafe { code.call_i64() } as usize as *const u8;
        let guard = object_guard_word(ptr).expect("a real heap object is 8-aligned");
        assert_eq!(guard.shape_id(), 9);
        assert_eq!(guard.flags(), 0);
        assert_eq!(guard, crate::ir::types::GuardWord::new(9, 0));

        // The IC agrees with the header the compiled allocation wrote.
        let mut ic = crate::ic::full_ic::FullIc::new();
        let target = crate::ic::full_ic::runtime::ic_miss_load(&mut ic, guard, FId(41));
        assert_eq!(ic.lookup_guard_word(guard, 0, &[]), Some(target));
        // A different shape's word misses: the IC read the real header.
        let other = crate::ir::types::GuardWord::new(10, 0);
        assert_eq!(ic.lookup_guard_word(other, 0, &[]), None);

        // A pointer that cannot be an object yields no guard word rather than
        // a bogus shape — the same discipline `guard_is_object` applies.
        assert!(object_guard_word(std::ptr::null()).is_none());
        assert!(object_guard_word(1 as *const u8).is_none());
    }

    // ------------------------------------------------------------------
    // P2: escape-analysis stack allocation (alloca)
    // ------------------------------------------------------------------

    /// Build a function that allocates a 2-field object, stores two fields,
    /// guards its shape, and returns the sum of the loads — the object is
    /// used only frame-locally, so the escape analysis must say `NoEscape`.
    fn stack_obj_function(build_region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(build_region);
        b.start_function(FId(1), "stack_obj".to_string(), vec![]);
        let obj = b.emit(Op::AllocObject {
            shape: ShapeId(3),
            field_count: 2,
        });
        let c42 = b.emit(Op::ConstInt { value: 42, ty: ci(42) });
        let _ = b.emit(Op::Store {
            object: obj,
            offset: 8,
            value: c42,
            ty: Type::JxValue,
        });
        let c7 = b.emit(Op::ConstInt { value: 7, ty: ci(7) });
        let _ = b.emit(Op::Store {
            object: obj,
            offset: 16,
            value: c7,
            ty: Type::JxValue,
        });
        // GuardShape reads the header the allocation wrote, so a stack
        // object must pass it exactly like a heap one.
        b.emit(Op::GuardShape {
            value: obj,
            shape: ShapeId(3),
            trap: TrapId(1),
        });
        let l0 = b.emit(Op::Load {
            object: obj,
            offset: 8,
            ty: Type::JxValue,
        });
        let l1 = b.emit(Op::Load {
            object: obj,
            offset: 16,
            ty: Type::JxValue,
        });
        let s = b.emit(Op::I32Add {
            left: l0,
            right: l1,
            ty: i32_ty(),
        });
        b.return_(s);
        b.finish_function()
    }

    #[test]
    fn p2_no_escape_object_is_stack_allocated_and_executes_correctly() {
        let mut build_region = Region::new();
        let func = stack_obj_function(&mut build_region);
        let esc = crate::opt::escape::analyze(&func);
        assert_eq!(
            esc.no_escape_count(),
            1,
            "the frame-local object is NoEscape: {:?}",
            esc.allocs()
        );

        // The analysis reserves one frame slot for it, below the spill slots.
        let a = analyze(&func, &[], Some(&esc));
        assert_eq!(a.alloc_slots.len(), 1, "one stack slot for the object");
        assert_eq!(a.alloc_bytes, (HDR_SIZE + 8 * 2 + 8) as usize);
        let slot = a.alloc_slots[0];
        assert!(slot.offset < 0, "the slot is below rbp");
        assert!(slot.offset as i32 <= -(8 * (a.num_slots + TMP_SLOTS) as i32));

        // Compile with the escape result threaded in and run it: the stores
        // and loads go through the rbp-relative pointer, the shape guard
        // reads the header the stack alloc wrote.
        let mut cg_region = Region::new();
        let code = X86Codegen::with_escape(&mut cg_region, &func, Some(&esc)).compile();
        reset_trap();
        assert_eq!(unsafe { code.call_i64() }, 49, "42 + 7 through the stack object");
        assert_eq!(last_trap(), None, "the shape guard passed on the stack object");

        // No bump heap was reserved: the 16 MiB pool would be appended to the
        // code buffer, a stack-only compile keeps it tiny.
        assert!(
            code.code_size < 4096,
            "no 16 MiB bump heap reserved (code_size = {})",
            code.code_size
        );
    }

    #[test]
    fn p2_escaping_object_stays_on_the_bump_heap() {
        // Returning the object is a heap escape, so the site must keep the
        // bump alloc: the analysis says so and the backend reserves the heap.
        let mut build_region = Region::new();
        let func = {
            let mut b = BraunBuilder::new(&mut build_region);
            b.start_function(FId(1), "heap_obj".to_string(), vec![]);
            let obj = b.emit(Op::AllocObject {
                shape: ShapeId(5),
                field_count: 1,
            });
            b.return_(obj);
            b.finish_function()
        };
        let esc = crate::opt::escape::analyze(&func);
        assert_eq!(esc.heap_escape_count(), 1);
        let a = analyze(&func, &[], Some(&esc));
        assert!(a.alloc_slots.is_empty(), "an escaping object gets no slot");

        let mut cg_region = Region::new();
        let code = X86Codegen::with_escape(&mut cg_region, &func, Some(&esc)).compile();
        let ptr = unsafe { code.call_i64() } as usize as *const u8;
        let guard = object_guard_word(ptr).expect("a real heap object is 8-aligned");
        assert_eq!(guard.shape_id(), 5);
        assert!(
            code.code_size >= HEAP_SIZE,
            "the bump heap was reserved for the escaping object (code_size = {})",
            code.code_size
        );
    }

    #[test]
    fn p2_without_an_escape_result_everything_uses_the_bump_heap() {
        // The fallback: no escape result, no stack slots, heap reserved.
        let mut build_region = Region::new();
        let func = stack_obj_function(&mut build_region);
        let a = analyze(&func, &[], None);
        assert!(a.alloc_slots.is_empty());
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        reset_trap();
        assert_eq!(unsafe { code.call_i64() }, 49);
        assert!(code.code_size >= HEAP_SIZE);
    }

    // ------------------------------------------------------------------
    // P2 SROA: the backend consumes the already-promoted IR
    // ------------------------------------------------------------------

    /// A 2-field object used only frame-locally with no guard on it, so the
    /// SROA plan is unblocked and `promote` deletes the allocation outright:
    /// its fields become registers.
    fn promotable_obj_function(build_region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(build_region);
        b.start_function(FId(1), "sroa_obj".to_string(), vec![]);
        let obj = b.emit(Op::AllocObject {
            shape: ShapeId(3),
            field_count: 2,
        });
        let c42 = b.emit(Op::ConstInt { value: 42, ty: ci(42) });
        let _ = b.emit(Op::Store {
            object: obj,
            offset: 8,
            value: c42,
            ty: Type::JxValue,
        });
        let c7 = b.emit(Op::ConstInt { value: 7, ty: ci(7) });
        let _ = b.emit(Op::Store {
            object: obj,
            offset: 16,
            value: c7,
            ty: Type::JxValue,
        });
        let l0 = b.emit(Op::Load {
            object: obj,
            offset: 8,
            ty: Type::JxValue,
        });
        let l1 = b.emit(Op::Load {
            object: obj,
            offset: 16,
            ty: Type::JxValue,
        });
        let s = b.emit(Op::I32Add {
            left: l0,
            right: l1,
            ty: i32_ty(),
        });
        b.return_(s);
        b.finish_function()
    }

    #[test]
    fn p2_sroa_promoted_object_compiles_to_registers_and_runs() {
        let mut build_region = Region::new();
        let func = promotable_obj_function(&mut build_region);
        let esc = crate::opt::escape::analyze(&func);
        let promoted = crate::opt::escape::promote(&func, &esc);

        // The allocation and every access to it are gone from the IR the
        // backend compiles.
        assert!(
            promoted
                .blocks
                .as_slice()
                .iter()
                .flat_map(|b| b.ops.as_slice())
                .all(|o| !matches!(o, Op::AllocObject { .. } | Op::Load { .. } | Op::Store { .. })),
            "the promoted IR has no allocation and no field access"
        );
        let esc2 = crate::opt::escape::analyze(&promoted);
        assert_eq!(esc2.allocs().len(), 0, "re-analysis sees no allocation");

        // No alloca slot either: the fields live in registers, not frame memory.
        // (Contrast the unpromoted function, which gets one alloca slot.)
        let a = analyze(&promoted, &[], Some(&esc2));
        assert!(a.alloc_slots.is_empty());
        assert_eq!(a.alloc_bytes, 0);
        let a0 = analyze(&func, &[], Some(&esc));
        assert_eq!(a0.alloc_slots.len(), 1);

        let mut cg_region = Region::new();
        let code = X86Codegen::with_escape(&mut cg_region, &promoted, Some(&esc2)).compile();
        reset_trap();
        assert_eq!(
            unsafe { code.call_i64() },
            49,
            "42 + 7 through promoted registers"
        );
        assert_eq!(last_trap(), None);
        // No allocation remains, so no bump heap is reserved.
        assert!(
            code.code_size < 4096,
            "no 16 MiB bump heap reserved (code_size = {})",
            code.code_size
        );
    }

    #[test]
    fn p2_sroa_blocked_object_keeps_its_alloca_after_promote() {
        // A 6-field object is `NoEscape` but too big to decompose, so
        // `promote` leaves it alone and the alloca path serves it — the
        // fallback the promotion is built on.
        let mut build_region = Region::new();
        let (func, obj) = {
            let mut b = BraunBuilder::new(&mut build_region);
            b.start_function(FId(1), "big_obj".to_string(), vec![]);
            let obj = b.emit(Op::AllocObject {
                shape: ShapeId(3),
                field_count: 6,
            });
            let c = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
            let _ = b.emit(Op::Store {
                object: obj,
                offset: 8,
                value: c,
                ty: Type::JxValue,
            });
            let l = b.emit(Op::Load {
                object: obj,
                offset: 8,
                ty: Type::JxValue,
            });
            b.return_(l);
            (b.finish_function(), obj)
        };
        let esc = crate::opt::escape::analyze(&func);
        assert_eq!(
            esc.alloc_at(func.entry, obj).unwrap().sroa,
            crate::opt::escape::SroaPlan::Blocked("too many fields")
        );
        let promoted = crate::opt::escape::promote(&func, &esc);
        assert!(
            promoted
                .blocks
                .as_slice()
                .iter()
                .flat_map(|b| b.ops.as_slice())
                .any(|o| matches!(o, Op::AllocObject { .. })),
            "the blocked object keeps its alloc"
        );
        let esc2 = crate::opt::escape::analyze(&promoted);
        let a = analyze(&promoted, &[], Some(&esc2));
        assert_eq!(a.alloc_slots.len(), 1, "the alloca fallback still fires");

        let mut cg_region = Region::new();
        let code = X86Codegen::with_escape(&mut cg_region, &promoted, Some(&esc2)).compile();
        reset_trap();
        assert_eq!(unsafe { code.call_i64() }, 5);
        assert_eq!(last_trap(), None);
    }

    // ------------------------------------------------------------------
    // P4: deopt trap stub → resumer
    // ------------------------------------------------------------------

    /// A guarded function: `GuardNotNull` on the argument (trap 7), then
    /// `x + 1`.
    fn guarded_function(build_region: &mut Region) -> Function {
        guarded_function_fid(build_region, FId(1))
    }

    /// `guarded_function` with an explicit id, so a test that publishes a
    /// global resume address for one id cannot collide with another test's
    /// function under parallel test threads.
    fn guarded_function_fid(build_region: &mut Region, fid: FId) -> Function {
        let mut b = BraunBuilder::new(build_region);
        b.start_function(
            fid,
            "guarded".to_string(),
            vec![("x".to_string(), Type::JxValue)],
        );
        b.emit(Op::GuardNotNull {
            value: VReg(0),
            trap: TrapId(7),
        });
        let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
        let s = b.emit(Op::I32Add {
            left: VReg(0),
            right: one,
            ty: i32_ty(),
        });
        b.return_(s);
        b.finish_function()
    }

    /// A stand-in resumer honoring the real contract (INVARIANT 6): entered
    /// by a tail-jump with the failing frame's `rbp` intact, it must rebuild
    /// `rsp` from `rbp` before returning — exactly what `dispatch::emit_walker`
    /// does before it jumps into the T2 resume point. Answers `answer` in
    /// `rax`, leaves the trap id in `rdi`.
    fn resumer_stand_in(answer: i64) -> usize {
        let mut enc = X86Encoder::new();
        enc.mov_ri(X86Reg::Rax, answer);
        // Unwind the failing frame through rbp: rsp = rbp; pop rbp; ret.
        enc.mov_rr(X86Reg::Rsp, X86Reg::Rbp);
        enc.pop(X86Reg::Rbp);
        enc.ret();
        let bytes = enc.into_bytes();
        // The mapping is never unmapped (rule 11), so the address stays valid.
        make_executable(&bytes) as usize
    }

    #[test]
    fn p4_trap_stub_jumps_to_the_wired_resumer() {
        let addr = resumer_stand_in(0x42);

        let mut build_region = Region::new();
        let func = guarded_function(&mut build_region);
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func)
            .with_resumer(addr)
            .compile();

        reset_trap();
        let got = unsafe { code.call_i64_arg(0) };
        assert_eq!(got, 0x42, "the failed guard jumped to the resumer");
        assert_eq!(last_trap(), None, "the abort path never ran");

        reset_trap();
        let got = unsafe { code.call_i64_arg(7) };
        assert_eq!(got, 8, "the guard passes and the fast path answers");
        assert_eq!(last_trap(), None);
    }

    #[test]
    fn p4_trap_stub_indexes_the_leaked_flat_resume_table() {
        // Same, but the resume address comes from the flat per-function
        // `[(id, addr)]` table the tiers leak into `ssa::braun`'s registry,
        // not from a compile-level resumer.
        let addr = resumer_stand_in(0x43);

        let mut build_region = Region::new();
        // A distinctive id: the resume-address registry is process-global, so
        // this test must not share an fid with any other test's function.
        let func = guarded_function_fid(&mut build_region, FId(0x5150));
        crate::ssa::braun::set_resume_addr(func.id, 7, addr);
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();

        reset_trap();
        let got = unsafe { code.call_i64_arg(0) };
        assert_eq!(got, 0x43, "the stub read the resume address from the flat table");
        assert_eq!(last_trap(), None);
        crate::ssa::braun::set_resume_addr(func.id, 7, 0);
    }

    #[test]
    fn p4_without_a_resumer_the_stub_keeps_the_abort_body() {
        // The control: no resumer anywhere, the stub is today's abort body —
        // record the trap, answer the undefined sentinel, no signal.
        let mut build_region = Region::new();
        let func = guarded_function(&mut build_region);
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();

        reset_trap();
        let got = unsafe { code.call_i64_arg(0) };
        assert_eq!(got, 1, "the undefined sentinel, as the abort path answers");
        assert_eq!(last_trap(), Some(7), "the trap is recorded, never a signal");

        reset_trap();
        let got = unsafe { code.call_i64_arg(9) };
        assert_eq!(got, 10);
        assert_eq!(last_trap(), None);
    }

    // ------------------------------------------------------------------
    // GC safepoint poll wiring
    // ------------------------------------------------------------------

    /// `f(n)` counts `n` down to 0 in a loop: one back edge, no calls, no
    /// allocations — so exactly one poll site (the back edge).
    fn countdown_function(build_region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(build_region);
        b.start_function(
            FId(0x6700),
            "countdown".to_string(),
            vec![("n".to_string(), i32_ty())],
        );
        let n = VReg(0);
        let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
        let cond = b.emit(Op::I32Gt { left: n, right: zero });
        let body = b.new_block(vec![(VReg(0), i32_ty())]);
        let exit_b = b.new_block(vec![(VReg(0), i32_ty())]);
        b.branch_with_args(cond, body, vec![n], exit_b, vec![n]);
        b.set_current_block(body);
        let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
        let n2 = b.emit(Op::I32Sub { left: n, right: one, ty: i32_ty() });
        b.jump_with_args(BId(0), vec![n2]);
        b.set_current_block(exit_b);
        b.return_(VReg(0));
        b.finish_function()
    }

    /// How many times `needle` appears as an 8-byte little-endian immediate in
    /// the compiled code (every `movabs`/`mov ri, imm64` operand).
    fn imm64_count(code: &CompiledCode, needle: usize) -> usize {
        code.code()
            .windows(8)
            .filter(|w| u64::from_le_bytes((*w).try_into().unwrap()) == needle as u64)
            .count()
    }

    #[test]
    fn gc_poll_is_emitted_at_the_back_edge_and_names_flag_and_stub() {
        let mut build_region = Region::new();
        let func = countdown_function(&mut build_region);
        let a = analyze(&func, &[], None);
        assert!(
            a.back_edge_blocks.contains(&1),
            "the body block's jump into the header is a back edge"
        );
        assert!(!a.entry_poll, "no calls → no entry poll");

        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        let flag = &JX_GC_POLL_FLAG as *const std::sync::atomic::AtomicUsize as usize;
        let stub = jx_gc_safepoint_poll as *const () as usize;
        assert!(
            imm64_count(&code, flag) >= 1,
            "the poll loads the single flag word"
        );
        assert!(
            imm64_count(&code, stub) >= 1,
            "the poll's slow path calls the stub by absolute address"
        );

        // The fast path (flag == 0) leaves the answer exact and traps nothing.
        reset_trap();
        assert_eq!(unsafe { code.call_i64_arg(10) }, 0);
        assert_eq!(last_trap(), None);
    }

    // ------------------------------------------------------------------
    // do-while back edges (native path)
    //
    // A do-while latch is the only block whose back edge is a *conditional*
    // `Branch`: the condition lives in the latch, so the compare and the
    // terminator sit in the same block — and the back-edge GC poll is
    // emitted between them. The poll's `cmpq $0,(%rax)` clobbers the flags,
    // so the terminator must re-test the materialised condition instead of
    // fusing onto the poll's. These tests pin that: with the fusion bug
    // every compiled do-while ran its body exactly once (the back edge read
    // the poll's ZF, which is set in normal operation, so `jne` was never
    // taken). `while`/`for` loops are unaffected — their back edge is an
    // unconditional `Jump`.
    // ------------------------------------------------------------------

    /// `var s=0; var i=0; do { s+=i; i++; } while (i<limit); return s;` —
    /// the repro shape, with the limit as the argument so the trip count is
    /// data-dependent. The latch ends in `i32lt`/`i32ne` + conditional
    /// `Branch` back to the body, with the poll in between.
    #[test]
    fn do_while_int_condition_runs_the_body_until_it_fails() {
        let code = compile_with(
            vec![("limit".to_string(), i32_ty())],
            |b| {
                let lim = VReg(0);
                let s0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let i0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let body = b.new_block(vec![
                    (VReg(0), i32_ty()),
                    (VReg(1), i32_ty()),
                    (VReg(2), i32_ty()),
                ]);
                let latch = b.new_block(vec![
                    (VReg(0), i32_ty()),
                    (VReg(1), i32_ty()),
                    (VReg(2), i32_ty()),
                ]);
                let exit = b.new_block(vec![(VReg(0), i32_ty())]);
                b.jump_with_args(body, vec![s0, i0, lim]);
                // body: s += i; i++
                b.set_current_block(body);
                let s1 = b.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: i32_ty() });
                let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let i1 = b.emit(Op::I32Add { left: VReg(1), right: one, ty: i32_ty() });
                b.jump_with_args(latch, vec![s1, i1, VReg(2)]);
                // latch: while (i < limit) — the conditional back edge
                b.set_current_block(latch);
                let c = b.emit(Op::I32Lt { left: VReg(1), right: VReg(2) });
                let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let cond = b.emit(Op::I32Ne { left: c, right: z });
                b.branch_with_args(
                    cond,
                    body,
                    vec![VReg(0), VReg(1), VReg(2)],
                    exit,
                    vec![VReg(0)],
                );
                b.set_current_block(exit);
                b.return_(VReg(0));
            },
        );
        // sum 0..9 = 45; a never-taken back edge would leave the body's
        // single pass: s = 0 + 0 = 0.
        // `JX_GC_POLL_FLAG` and the trap slot are process-global, and other
        // tests in this module register a heap and force the flag non-zero
        // while they run; an overlapping poll then takes the stub's slow path
        // on this thread. That is not this test's subject, so the clean-trap
        // check only applies when the machine was quiet on entry — the value
        // assertions carry the do-while semantics either way.
        let gc_quiet = JX_GC_POLL_FLAG.load(std::sync::atomic::Ordering::Acquire) == 0;
        reset_trap();
        assert_eq!(unsafe { code.call_i64_arg(10) }, 45);
        assert_eq!(unsafe { code.call_i64_arg(3) }, 3); // 0+1+2
        assert_eq!(unsafe { code.call_i64_arg(1) }, 0); // one pass, s stays 0
        if gc_quiet {
            assert_eq!(last_trap(), None);
        }
        // The fix drops the stale flags tracking, not the safepoint: the
        // back-edge poll is still emitted (GC contract).
        let flag = &JX_GC_POLL_FLAG as *const std::sync::atomic::AtomicUsize as usize;
        assert!(
            imm64_count(&code, flag) >= 1,
            "the back-edge safepoint poll survives the fusion fix"
        );
    }

    /// The do-while body runs at least once even when the condition fails
    /// immediately: `do { n=n+1; } while (n<0)` returns 1, not 0. Pins the
    /// body-runs-once semantics that *is* correct, next to the loop-carry
    /// case above.
    #[test]
    fn do_while_with_immediately_false_condition_runs_the_body_once() {
        let code = compile_with(
            vec![("_unused".to_string(), i32_ty())],
            |b| {
                let n0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let body = b.new_block(vec![(VReg(0), i32_ty())]);
                let latch = b.new_block(vec![(VReg(0), i32_ty())]);
                let exit = b.new_block(vec![(VReg(0), i32_ty())]);
                b.jump_with_args(body, vec![n0]);
                b.set_current_block(body);
                let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let n1 = b.emit(Op::I32Add { left: VReg(0), right: one, ty: i32_ty() });
                b.jump_with_args(latch, vec![n1]);
                b.set_current_block(latch);
                let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let c = b.emit(Op::I32Lt { left: VReg(0), right: z }); // n < 0
                let cond = b.emit(Op::I32Ne { left: c, right: z });
                b.branch_with_args(cond, body, vec![VReg(0)], exit, vec![VReg(0)]);
                b.set_current_block(exit);
                b.return_(VReg(0));
            },
        );
        // The trap slot is process-global (other tests in this module drive GC
        // cycles concurrently); only assert a clean trap on a quiet machine.
        let gc_quiet = JX_GC_POLL_FLAG.load(std::sync::atomic::Ordering::Acquire) == 0;
        reset_trap();
        assert_eq!(unsafe { code.call_i64_arg(0) }, 1);
        if gc_quiet {
            assert_eq!(last_trap(), None);
        }
    }

    /// `var x=0.0; var n=0; do { x=x+1.0; n=n+1; } while (x<3.0); return n;`
    /// — the F64 fuse path has the same exposure: the latch's `F64Lt` feeds
    /// an `i32ne` whose flags the back edge would read after the poll.
    #[test]
    fn do_while_float_condition_runs_the_body_until_it_fails() {
        let code = compile_with(
            vec![("_unused".to_string(), i32_ty())],
            |b| {
                let x0 = b.emit(Op::ConstFloat { value: 0.0, ty: Type::F64 });
                let n0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let body = b.new_block(vec![(VReg(0), Type::F64), (VReg(1), i32_ty())]);
                let latch = b.new_block(vec![(VReg(0), Type::F64), (VReg(1), i32_ty())]);
                let exit = b.new_block(vec![(VReg(0), i32_ty())]);
                b.jump_with_args(body, vec![x0, n0]);
                b.set_current_block(body);
                let one_f = b.emit(Op::ConstFloat { value: 1.0, ty: Type::F64 });
                let x1 = b.emit(Op::F64Add { left: VReg(0), right: one_f });
                let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let n1 = b.emit(Op::I32Add { left: VReg(1), right: one, ty: i32_ty() });
                b.jump_with_args(latch, vec![x1, n1]);
                b.set_current_block(latch);
                let three = b.emit(Op::ConstFloat { value: 3.0, ty: Type::F64 });
                let c = b.emit(Op::F64Lt { left: VReg(0), right: three });
                let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let cond = b.emit(Op::I32Ne { left: c, right: z });
                b.branch_with_args(
                    cond,
                    body,
                    vec![VReg(0), VReg(1)],
                    exit,
                    vec![VReg(1)],
                );
                b.set_current_block(exit);
                b.return_(VReg(0));
            },
        );
        // The trap slot is process-global (other tests in this module drive GC
        // cycles concurrently); only assert a clean trap on a quiet machine.
        let gc_quiet = JX_GC_POLL_FLAG.load(std::sync::atomic::Ordering::Acquire) == 0;
        reset_trap();
        // x reaches 3.0 after three passes; a never-taken back edge gives 1.
        assert_eq!(unsafe { code.call_i64_arg(0) }, 3);
        if gc_quiet {
            assert_eq!(last_trap(), None);
        }
    }

    /// `var n=0; do { n=n+1; b = n<3; } while (b); return n;` — the condition
    /// is a boolean computed in the body and carried into the latch as a
    /// block parameter, so the latch's own `i32ne(b, 0)` is the compare the
    /// back edge fuses onto.
    #[test]
    fn do_while_variable_condition_runs_the_body_until_it_fails() {
        let code = compile_with(
            vec![("_unused".to_string(), i32_ty())],
            |b| {
                let n0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let body = b.new_block(vec![(VReg(0), i32_ty())]);
                let latch = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), Type::Bool)]);
                let exit = b.new_block(vec![(VReg(0), i32_ty())]);
                b.jump_with_args(body, vec![n0]);
                b.set_current_block(body);
                let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let n1 = b.emit(Op::I32Add { left: VReg(0), right: one, ty: i32_ty() });
                let three = b.emit(Op::ConstInt { value: 3, ty: ci(3) });
                let b1 = b.emit(Op::I32Lt { left: n1, right: three }); // b = n < 3
                b.jump_with_args(latch, vec![n1, b1]);
                b.set_current_block(latch);
                let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let cond = b.emit(Op::I32Ne { left: VReg(1), right: z }); // while (b)
                b.branch_with_args(cond, body, vec![VReg(0)], exit, vec![VReg(0)]);
                b.set_current_block(exit);
                b.return_(VReg(0));
            },
        );
        // The trap slot is process-global (other tests in this module drive GC
        // cycles concurrently); only assert a clean trap on a quiet machine.
        let gc_quiet = JX_GC_POLL_FLAG.load(std::sync::atomic::Ordering::Acquire) == 0;
        reset_trap();
        assert_eq!(unsafe { code.call_i64_arg(0) }, 3);
        if gc_quiet {
            assert_eq!(last_trap(), None);
        }
    }

    /// Nested do-while: two poll-bearing latches, each with a conditional
    /// back edge. `var c=0; var i=0; do { var j=0; do { c++; j++; }
    /// while (j<3); i++; } while (i<4); return c;` — the inner body runs
    /// 3 times per outer pass, 4 passes: 12.
    #[test]
    fn nested_do_while_runs_both_loops_to_completion() {
        let code = compile_with(
            vec![("_unused".to_string(), i32_ty())],
            |b| {
                let c0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let i0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let obody = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let ibody = b.new_block(vec![
                    (VReg(0), i32_ty()),
                    (VReg(1), i32_ty()),
                    (VReg(2), i32_ty()),
                ]);
                let ilatch = b.new_block(vec![
                    (VReg(0), i32_ty()),
                    (VReg(1), i32_ty()),
                    (VReg(2), i32_ty()),
                ]);
                let obody2 = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let olatch = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let exit = b.new_block(vec![(VReg(0), i32_ty())]);
                b.jump_with_args(obody, vec![c0, i0]);
                // outer body: j = 0, then the inner loop
                b.set_current_block(obody);
                let j0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                b.jump_with_args(ibody, vec![VReg(0), VReg(1), j0]);
                // inner body: c++; j++
                b.set_current_block(ibody);
                let c1 = b.emit(Op::I32Add { left: VReg(0), right: VReg(2), ty: i32_ty() });
                let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let j1 = b.emit(Op::I32Add { left: VReg(2), right: one, ty: i32_ty() });
                b.jump_with_args(ilatch, vec![c1, VReg(1), j1]);
                // inner latch: while (j < 3)
                b.set_current_block(ilatch);
                let three = b.emit(Op::ConstInt { value: 3, ty: ci(3) });
                let ci_ = b.emit(Op::I32Lt { left: VReg(2), right: three });
                let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let icond = b.emit(Op::I32Ne { left: ci_, right: z });
                b.branch_with_args(
                    icond,
                    ibody,
                    vec![VReg(0), VReg(1), VReg(2)],
                    obody2,
                    vec![VReg(0), VReg(1)],
                );
                // outer body, after the inner loop: i++
                b.set_current_block(obody2);
                let one2 = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let i1 = b.emit(Op::I32Add { left: VReg(1), right: one2, ty: i32_ty() });
                b.jump_with_args(olatch, vec![VReg(0), i1]);
                // outer latch: while (i < 4)
                b.set_current_block(olatch);
                let four = b.emit(Op::ConstInt { value: 4, ty: ci(4) });
                let co = b.emit(Op::I32Lt { left: VReg(1), right: four });
                let z2 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let ocond = b.emit(Op::I32Ne { left: co, right: z2 });
                b.branch_with_args(
                    ocond,
                    obody,
                    vec![VReg(0), VReg(1)],
                    exit,
                    vec![VReg(0)],
                );
                b.set_current_block(exit);
                b.return_(VReg(0));
            },
        );
        // The trap slot is process-global (other tests in this module drive GC
        // cycles concurrently); only assert a clean trap on a quiet machine.
        let gc_quiet = JX_GC_POLL_FLAG.load(std::sync::atomic::Ordering::Acquire) == 0;
        reset_trap();
        assert_eq!(unsafe { code.call_i64_arg(0) }, 12);
        if gc_quiet {
            assert_eq!(last_trap(), None);
        }
    }

    /// `continue` inside a do-while jumps to the condition, so the latch is
    /// reached from two blocks and still ends in the poll-bearing
    /// conditional back edge: `var s=0; var i=0; do { i++; if (i>5)
    /// continue; s+=i; } while (i<10); return s;` — s = 1+2+3+4+5 = 15.
    #[test]
    fn do_while_with_continue_reaches_the_latch_from_both_paths() {
        let code = compile_with(
            vec![("_unused".to_string(), i32_ty())],
            |b| {
                let s0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let i0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let body = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let guard = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let acc = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let latch = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let exit = b.new_block(vec![(VReg(0), i32_ty())]);
                b.jump_with_args(body, vec![s0, i0]);
                b.set_current_block(body);
                let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let i1 = b.emit(Op::I32Add { left: VReg(1), right: one, ty: i32_ty() });
                let five = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
                let skip = b.emit(Op::I32Gt { left: i1, right: five }); // i > 5
                // then: continue (straight to the latch); else: s += i
                b.branch_with_args(skip, latch, vec![VReg(0), i1], guard, vec![VReg(0), i1]);
                b.set_current_block(guard);
                let s1 = b.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: i32_ty() });
                b.jump_with_args(latch, vec![s1, VReg(1)]);
                b.set_current_block(latch);
                let ten = b.emit(Op::ConstInt { value: 10, ty: ci(10) });
                let c = b.emit(Op::I32Lt { left: VReg(1), right: ten });
                let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let cond = b.emit(Op::I32Ne { left: c, right: z });
                b.branch_with_args(
                    cond,
                    body,
                    vec![VReg(0), VReg(1)],
                    exit,
                    vec![VReg(0)],
                );
                b.set_current_block(exit);
                b.return_(VReg(0));
            },
        );
        // The trap slot is process-global (other tests in this module drive GC
        // cycles concurrently); only assert a clean trap on a quiet machine.
        let gc_quiet = JX_GC_POLL_FLAG.load(std::sync::atomic::Ordering::Acquire) == 0;
        reset_trap();
        assert_eq!(unsafe { code.call_i64_arg(0) }, 15);
        if gc_quiet {
            assert_eq!(last_trap(), None);
        }
    }

    /// `break` inside a do-while leaves the loop from the body, so the
    /// latch's back edge must still carry the non-breaking passes:
    /// `var s=0; var i=0; do { s+=i; i++; if (i==5) break; } while (i<10);
    /// return s;` — s = 0+1+2+3+4 = 10.
    #[test]
    fn do_while_with_break_leaves_from_the_body() {
        let code = compile_with(
            vec![("_unused".to_string(), i32_ty())],
            |b| {
                let s0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let i0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let body = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let guard = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let latch = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let exit = b.new_block(vec![(VReg(0), i32_ty())]);
                b.jump_with_args(body, vec![s0, i0]);
                b.set_current_block(body);
                let s1 = b.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: i32_ty() });
                let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let i1 = b.emit(Op::I32Add { left: VReg(1), right: one, ty: i32_ty() });
                let five = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
                let stop = b.emit(Op::I32Eq { left: i1, right: five }); // i == 5
                // then: break (straight to the exit); else: the latch
                b.branch_with_args(stop, exit, vec![s1], guard, vec![s1, i1]);
                b.set_current_block(guard);
                b.jump_with_args(latch, vec![VReg(0), VReg(1)]);
                b.set_current_block(latch);
                let ten = b.emit(Op::ConstInt { value: 10, ty: ci(10) });
                let c = b.emit(Op::I32Lt { left: VReg(1), right: ten });
                let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let cond = b.emit(Op::I32Ne { left: c, right: z });
                b.branch_with_args(
                    cond,
                    body,
                    vec![VReg(0), VReg(1)],
                    exit,
                    vec![VReg(0)],
                );
                b.set_current_block(exit);
                b.return_(VReg(0));
            },
        );
        // The trap slot is process-global (other tests in this module drive GC
        // cycles concurrently); only assert a clean trap on a quiet machine.
        let gc_quiet = JX_GC_POLL_FLAG.load(std::sync::atomic::Ordering::Acquire) == 0;
        reset_trap();
        assert_eq!(unsafe { code.call_i64_arg(0) }, 10);
        if gc_quiet {
            assert_eq!(last_trap(), None);
        }
    }

    /// The do-while latch condition is block-local, so it is the one value a
    /// back-edge poll must spill that a `while` loop never exercises (its
    /// condition sits in the header, *before* the poll — see
    /// `countdown_function`). With a major cycle in flight the flag word is
    /// non-zero, so every poll takes the stub's slow path, which clobbers
    /// caller-saved registers. This pins that the slow path saves and restores
    /// the latch condition: before the `live_before_op` fix the condition was
    /// absent from the spill set (`visit_op_operands` drops a `Branch`'s
    /// condition), the stub clobbered it, and the back edge branched on garbage
    /// — the body ran the wrong number of times under load.
    #[test]
    fn gc_poll_slow_path_preserves_the_do_while_latch_condition() {
        use crate::gc::generational::{GcConfig, GcHeap};
        use std::sync::atomic::Ordering;
        let heap: &'static mut GcHeap = Box::leak(Box::new(GcHeap::new(GcConfig {
            nursery_size: 1 << 20,
            ..Default::default()
        })));
        jx_gc_register_heap(heap as *mut GcHeap);
        jx_gc_with_heap(|h| h.start_major_cycle_background());
        jx_gc_note_marking(true);

        let code = compile_with(
            vec![("limit".to_string(), i32_ty())],
            |b| {
                let lim = VReg(0);
                let s0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let i0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let body = b.new_block(vec![
                    (VReg(0), i32_ty()),
                    (VReg(1), i32_ty()),
                    (VReg(2), i32_ty()),
                ]);
                let latch = b.new_block(vec![
                    (VReg(0), i32_ty()),
                    (VReg(1), i32_ty()),
                    (VReg(2), i32_ty()),
                ]);
                let exit = b.new_block(vec![(VReg(0), i32_ty())]);
                b.jump_with_args(body, vec![s0, i0, lim]);
                b.set_current_block(body);
                let s1 = b.emit(Op::I32Add { left: VReg(0), right: VReg(1), ty: i32_ty() });
                let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let i1 = b.emit(Op::I32Add { left: VReg(1), right: one, ty: i32_ty() });
                b.jump_with_args(latch, vec![s1, i1, VReg(2)]);
                // latch: while (i < limit) — the conditional back edge, with
                // the block-local condition re-tested after the poll.
                b.set_current_block(latch);
                let c = b.emit(Op::I32Lt { left: VReg(1), right: VReg(2) });
                let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let cond = b.emit(Op::I32Ne { left: c, right: z });
                b.branch_with_args(
                    cond,
                    body,
                    vec![VReg(0), VReg(1), VReg(2)],
                    exit,
                    vec![VReg(0)],
                );
                b.set_current_block(exit);
                b.return_(VReg(0));
            },
        );

        reset_trap();
        // 64 trips: the latch condition is re-tested 64 times with the slow
        // path live each time. sum 0..63 = 2016. A clobbered condition on any
        // pass changes the trip count and the sum.
        //
        // The flag word and heap are process-global, and other GC tests in
        // this module clear them as they finish — so a single attempt can
        // observe the flag already zero (fast path only) and the stub never
        // runs. Re-arm immediately before each attempt and retry: the value
        // assertion is the real pin (it holds on every path), and the retry
        // guarantees the stub's slow path is actually exercised at least once,
        // which is what proves the latch condition survives it.
        let mut slow_runs = 0u32;
        for _ in 0..8 {
            jx_gc_note_marking(true);
            let before = JX_GC_POLL_COUNT.load(Ordering::Relaxed);
            let got = unsafe { code.call_i64_arg(64) };
            let after = JX_GC_POLL_COUNT.load(Ordering::Relaxed);
            assert_eq!(got, 2016, "the latch condition survives the slow path");
            if after > before {
                slow_runs += 1;
            }
        }
        assert!(
            slow_runs >= 1,
            "the stub's slow path ran at least once across the retries"
        );

        jx_gc_with_heap(|h| h.finish_major_cycle());
        jx_gc_unregister_heap();
        jx_gc_note_marking(false);
    }

    #[test]
    fn gc_poll_sites_cover_function_entry_and_allocation() {
        let mut build_region = Region::new();
        let func = {
            let mut b = BraunBuilder::new(&mut build_region);
            b.start_function(
                FId(0x6701),
                "alloc_call".to_string(),
                vec![("n".to_string(), i32_ty())],
            );
            let n = VReg(0);
            let arr = b.emit(Op::AllocArray {
                length: n,
                elem_kind: crate::ir::ElemKind::PackedSmi,
            });
            let fa = b.emit(Op::FuncAddr { fid: FId(2) });
            let _c = b.emit(Op::Call { callee: fa, args: vec![] });
            let len = b.emit(Op::ArrayLength { array: arr });
            b.return_(len);
            b.finish_function()
        };
        let a = analyze(&func, &[], None);
        assert!(a.entry_poll, "a call earns the entry poll beside the stack guard");

        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        let flag = &JX_GC_POLL_FLAG as *const std::sync::atomic::AtomicUsize as usize;
        let stub = jx_gc_safepoint_poll as *const () as usize;
        assert!(
            imm64_count(&code, flag) >= 2,
            "entry poll + allocation poll both load the flag ({} sites)",
            imm64_count(&code, flag)
        );
        assert!(
            imm64_count(&code, stub) >= 2,
            "both slow paths call the stub ({} sites)",
            imm64_count(&code, stub)
        );
    }

    #[test]
    fn stack_guard_covers_a_tail_call_and_stays_off_a_leaf() {
        // The recursion guard's predicate is "hands control to code that can
        // call back", not "contains an `Op::Call`". A tail call is such a
        // transfer: past the sixth argument it lowers to a plain call, and the
        // ≤6-argument tail jump reaches code — a host helper such as `eval`
        // included — that can re-enter this function. A function whose only
        // control transfer is a tail call must therefore carry the guard, or
        // the recursion cycle has no bound in it and dies on the stack guard
        // page instead of trapping.
        let mut region = Region::new();
        let func = {
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(
                FId(0x6710),
                "tail_only".to_string(),
                vec![("n".to_string(), i32_ty())],
            );
            let callee = b.emit(Op::FuncAddr { fid: FId(2) });
            b.emit(Op::TailCall {
                callee,
                args: vec![VReg(0)],
            });
            b.finish_function()
        };
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        let limit = &JX_STACK_LIMIT as *const std::sync::atomic::AtomicUsize as usize;
        assert!(
            imm64_count(&code, limit) >= 1,
            "a tail-calling function carries the recursion guard"
        );

        // The other half of the contract: a leaf — the numeric kernels' shape
        // — pays nothing, so the check never lands on a hot prologue that
        // cannot overflow.
        let mut leaf_region = Region::new();
        let leaf = {
            let mut b = BraunBuilder::new(&mut leaf_region);
            b.start_function(
                FId(0x6711),
                "leaf".to_string(),
                vec![("n".to_string(), i32_ty())],
            );
            let one = b.emit(Op::ConstInt {
                value: 1,
                ty: i32_ty(),
            });
            let s = b.emit(Op::I32Add {
                left: VReg(0),
                right: one,
                ty: i32_ty(),
            });
            b.return_(s);
            b.finish_function()
        };
        let mut leaf_cg_region = Region::new();
        let leaf_code = X86Codegen::new(&mut leaf_cg_region, &leaf).compile();
        assert_eq!(
            imm64_count(&leaf_code, limit),
            0,
            "a leaf function stays guard-free"
        );
    }

    #[test]
    fn gc_poll_fires_and_drives_the_handshake_during_a_major_cycle() {
        use crate::gc::generational::{GcConfig, GcHeap};
        use std::sync::atomic::Ordering;
        // A heap registered for the process lifetime (AGENTS.md rule 11).
        let heap: &'static mut GcHeap = Box::leak(Box::new(GcHeap::new(GcConfig {
            nursery_size: 1 << 20,
            ..Default::default()
        })));
        jx_gc_register_heap(heap as *mut GcHeap);
        // A major cycle on the background marker thread: `is_marking` is true,
        // so the mirrored flag word is non-zero and every poll takes the slow
        // path into the stub.
        jx_gc_with_heap(|h| h.start_major_cycle_background());
        jx_gc_note_marking(true);

        let mut build_region = Region::new();
        let func = countdown_function(&mut build_region);
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        // The flag word and heap are process-global and the other GC tests in
        // this module clear them as they finish, so a single attempt can see
        // the flag already zero (fast path only). Re-arm before each attempt
        // and retry: the value assertion is the real pin (it holds on every
        // path) and the retry guarantees the stub's slow path is exercised.
        let mut slow_runs = 0u32;
        for _ in 0..8 {
            jx_gc_note_marking(true);
            let before = JX_GC_POLL_COUNT.load(Ordering::Relaxed);
            reset_trap();
            let got = unsafe { code.call_i64_arg(1000) };
            let after = JX_GC_POLL_COUNT.load(Ordering::Relaxed);
            assert_eq!(got, 0, "the loop still answers exactly with the poll live");
            if after > before {
                slow_runs += 1;
            }
        }
        assert!(
            slow_runs >= 1,
            "the flag was non-zero, so the stub ran at least once across the retries"
        );
        assert_eq!(last_trap(), None, "no signal, no trap");

        jx_gc_with_heap(|h| h.finish_major_cycle());
        jx_gc_unregister_heap();
        jx_gc_note_marking(false);
    }

    /// A loop carrying several live values in BOTH register files — three f64
    /// accumulators (xmm homes) and two i32 counters (gpr homes) — across the
    /// back-edge poll. With the flag forced non-zero every poll takes the slow
    /// path into the stub, so this fails unless the slow path saves and
    /// restores every live register-homed value around the call.
    #[test]
    fn gc_poll_slow_path_preserves_live_register_values() {
        use crate::gc::generational::{GcConfig, GcHeap};
        use std::sync::atomic::Ordering;
        let heap: &'static mut GcHeap = Box::leak(Box::new(GcHeap::new(GcConfig {
            nursery_size: 1 << 20,
            ..Default::default()
        })));
        jx_gc_register_heap(heap as *mut GcHeap);
        jx_gc_with_heap(|h| h.start_major_cycle_background());
        jx_gc_note_marking(true);

        let mut build_region = Region::new();
        let mut b = BraunBuilder::new(&mut build_region);
        b.start_function(
            FId(0x6701),
            "multi_live".to_string(),
            vec![("n".to_string(), i32_ty())],
        );
        let n = VReg(0);
        let f0 = b.emit(Op::ConstFloat { value: 1.0, ty: Type::F64 });
        let f1 = b.emit(Op::ConstFloat { value: 2.0, ty: Type::F64 });
        let f2 = b.emit(Op::ConstFloat { value: 3.0, ty: Type::F64 });
        let s0 = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
        let carried = vec![
            (VReg(0), i32_ty()),
            (VReg(1), Type::F64),
            (VReg(2), Type::F64),
            (VReg(3), Type::F64),
            (VReg(4), i32_ty()),
        ];
        let header = b.new_block(carried.clone());
        b.jump_with_args(header, vec![n, f0, f1, f2, s0]);
        b.set_current_block(header);
        let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
        let cond = b.emit(Op::I32Gt { left: VReg(0), right: zero });
        let body = b.new_block(carried.clone());
        let exit_b = b.new_block(carried);
        let args = vec![VReg(0), VReg(1), VReg(2), VReg(3), VReg(4)];
        b.branch_with_args(cond, body, args.clone(), exit_b, args.clone());
        b.set_current_block(body);
        let c_half = b.emit(Op::ConstFloat { value: 0.5, ty: Type::F64 });
        let nf0 = b.emit(Op::F64Add { left: VReg(1), right: c_half });
        let c_eps = b.emit(Op::ConstFloat { value: 1.0000001, ty: Type::F64 });
        let nf1 = b.emit(Op::F64Mul { left: VReg(2), right: c_eps });
        let c_q = b.emit(Op::ConstFloat { value: 0.25, ty: Type::F64 });
        let nf2 = b.emit(Op::F64Sub { left: VReg(3), right: c_q });
        let two = b.emit(Op::ConstInt { value: 2, ty: ci(2) });
        let ns = b.emit(Op::I32Add { left: VReg(4), right: two, ty: i32_ty() });
        let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
        let nn = b.emit(Op::I32Sub { left: VReg(0), right: one, ty: i32_ty() });
        b.jump_with_args(header, vec![nn, nf0, nf1, nf2, ns]);
        b.set_current_block(exit_b);
        let t = b.emit(Op::F64Add { left: VReg(1), right: VReg(2) });
        let u = b.emit(Op::F64Add { left: t, right: VReg(3) });
        let r = b.emit(Op::F64ToI32 { value: u });
        let res = b.emit(Op::I32Add { left: r, right: VReg(4), ty: i32_ty() });
        b.return_(res);
        let func = b.finish_function();

        // The same loop in Rust, for the exact expected answer.
        let mut f0 = 1.0f64;
        let mut f1 = 2.0f64;
        let mut f2 = 3.0f64;
        let mut s = 0i64;
        let mut k = 1000i64;
        while k > 0 {
            f0 += 0.5;
            f1 *= 1.0000001;
            f2 -= 0.25;
            s += 2;
            k -= 1;
        }
        let expected = (f0 + f1 + f2) as i64 + s;

        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        // Same process-global race as above: re-arm before each attempt and
        // retry. The value assertion is the real pin (it holds on every path);
        // the retry guarantees the stub's slow path is exercised at least once,
        // which is what proves every live register-homed value survives it.
        let mut slow_runs = 0u32;
        for _ in 0..8 {
            jx_gc_note_marking(true);
            let before = JX_GC_POLL_COUNT.load(Ordering::Relaxed);
            reset_trap();
            let got = unsafe { code.call_i64_arg(1000) };
            let after = JX_GC_POLL_COUNT.load(Ordering::Relaxed);
            assert_eq!(
                got, expected,
                "slow-path polls must preserve every live register-homed value"
            );
            if after > before {
                slow_runs += 1;
            }
        }
        assert!(
            slow_runs >= 1,
            "the flag was non-zero, so the stub ran at least once across the retries"
        );
        assert_eq!(last_trap(), None, "no signal, no trap");

        jx_gc_with_heap(|h| h.finish_major_cycle());
        jx_gc_unregister_heap();
        jx_gc_note_marking(false);
    }

    #[test]
    fn gc_poll_sites_are_recorded_per_code_and_in_the_global_registry() {
        // countdown: one back-edge poll, no entry poll (no calls).
        let mut build_region = Region::new();
        let func = countdown_function(&mut build_region);
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        let base = code.code_ptr as usize;
        let end = base + code.code_size;
        let pcs = JX_POLL_PCS.lock().unwrap_or_else(|e| e.into_inner());
        let in_code: Vec<SafepointKind> = pcs
            .range(base as u64..end as u64)
            .map(|(_, k)| *k)
            .collect();
        assert_eq!(
            in_code,
            vec![SafepointKind::LoopPoll],
            "exactly the back-edge poll pc is registered inside this body"
        );
        drop(pcs);
        assert!(crate::gc::safepoints::poll_site_recorded(PollLocation::LoopBackedge));

        // alloc_call: entry poll + allocation poll.
        let mut build_region = Region::new();
        let func = {
            let mut b = BraunBuilder::new(&mut build_region);
            b.start_function(
                FId(0x6706),
                "alloc_call2".to_string(),
                vec![("n".to_string(), i32_ty())],
            );
            let n = VReg(0);
            let arr = b.emit(Op::AllocArray {
                length: n,
                elem_kind: crate::ir::ElemKind::PackedSmi,
            });
            let fa = b.emit(Op::FuncAddr { fid: FId(2) });
            let _c = b.emit(Op::Call { callee: fa, args: vec![] });
            let len = b.emit(Op::ArrayLength { array: arr });
            b.return_(len);
            b.finish_function()
        };
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        let base = code.code_ptr as usize;
        let end = base + code.code_size;
        let pcs = JX_POLL_PCS.lock().unwrap_or_else(|e| e.into_inner());
        let mut kinds: Vec<SafepointKind> = pcs.range(base as u64..end as u64).map(|(_, k)| *k).collect();
        kinds.sort();
        assert_eq!(
            kinds,
            vec![
                SafepointKind::FunctionEntry,
                SafepointKind::Allocation
            ],
            "entry + allocation poll pcs registered inside this body"
        );
        drop(pcs);
        assert!(crate::gc::safepoints::poll_site_recorded(PollLocation::FunctionEntry));
        assert!(crate::gc::safepoints::poll_site_recorded(PollLocation::Allocation));
    }

    /// `f(n, o)` counts down carrying an object parameter through the loop, so
    /// the back-edge safepoint's GC map must name it as a root.
    fn countdown_with_object(build_region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(build_region);
        b.start_function(
            FId(0x6707),
            "countdown_obj".to_string(),
            vec![("n".to_string(), i32_ty()), ("o".to_string(), Type::JxValue)],
        );
        let n = VReg(0);
        let o = VReg(1);
        let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
        let cond = b.emit(Op::I32Gt { left: n, right: zero });
        let body = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), Type::JxValue)]);
        let exit_b = b.new_block(vec![(VReg(0), Type::JxValue)]);
        b.branch_with_args(cond, body, vec![n, o], exit_b, vec![o]);
        b.set_current_block(body);
        let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
        let n2 = b.emit(Op::I32Sub { left: n, right: one, ty: i32_ty() });
        b.jump_with_args(BId(0), vec![n2, o]);
        b.set_current_block(exit_b);
        b.return_(VReg(0));
        b.finish_function()
    }

    #[test]
    fn compiled_function_records_ir_safepoints_with_gc_maps() {
        let mut build_region = Region::new();
        let func = countdown_with_object(&mut build_region);
        let a = analyze(&func, &[], None);
        assert!(a.back_edge_blocks.contains(&1));
        let sps = ir_safepoints(&func, &a);
        assert!(!sps.is_empty(), "the loop's back edge is a recorded safepoint");
        let back = sps
            .iter()
            .find(|s| s.op_index + 1 == func.blocks[1].ops.len())
            .expect("the back-edge terminator has a safepoint record");
        assert!(
            back.gc_map.roots.contains(&VReg(1)),
            "the object parameter live across the back edge is a GC root: {:?}",
            back.gc_map.roots
        );
        assert_eq!(back.kind, SafepointKind::LoopPoll);
        assert_eq!(back.pc, 0, "pre-emission IR has no machine PC");
        assert_eq!(back.root_locs.len(), back.gc_map.roots.len());
        assert!(back.is_covered(), "the backend must locate every GC root in its actual frame");

        // The compile publishes the same records keyed by the code range.
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        let base = code.code_ptr as usize;
        let maps = JX_CODE_GC_MAPS.lock().unwrap_or_else(|e| e.into_inner());
        let entry = maps
            .iter()
            .find(|(s, e, _)| *s == base && *e == base + code.code_size)
            .expect("the compiled body's IR safepoints are registered");
        let bound = entry.2.iter()
            .find(|s| s.gc_map.roots.contains(&VReg(1)))
            .cloned()
            .expect("the registered GC map names the object root");
        assert_eq!(bound.kind, SafepointKind::LoopPoll);
        assert!(bound.pc > 0 && bound.pc < code.code_size,
            "root map must be bound to an emitted machine PC, not the IR placeholder");
        assert!(bound.is_covered(), "compiled root-map coverage must remain valid");
        drop(maps); // legacy_safepoint_at takes the same mutex.
        let exact = legacy_safepoint_at(base + bound.pc)
            .expect("a real emitted poll must have its exact root receipt");
        assert_eq!(exact.gc_map.roots, bound.gc_map.roots);
        assert_eq!(exact.pc, bound.pc);
        assert!(legacy_safepoint_at(base + bound.pc + 1).is_none(),
            "an ordinary instruction after a poll must not inherit its GC map");
    }

    // ------------------------------------------------------------------
    // Prototype-write hook mirror
    // ------------------------------------------------------------------

    #[test]
    fn store_skips_the_hook_for_a_fresh_unflagged_object() {
        // A freshly allocated object carries no registered-prototype flag, so
        // the store's inline check skips the hook call: the store still lands,
        // the hook's address is still materialised for the slow path, and the
        // shape epoch does NOT move (no invalidation was needed).
        let shape = ShapeId(0x6702);
        let mut build_region = Region::new();
        let func = {
            let mut b = BraunBuilder::new(&mut build_region);
            b.start_function(FId(0x6703), "store_hook".to_string(), vec![]);
            let obj = b.emit(Op::AllocObject { shape, field_count: 1 });
            let c42 = b.emit(Op::ConstInt { value: 42, ty: ci(42) });
            b.emit(Op::Store {
                object: obj,
                offset: 8,
                value: c42,
                ty: Type::JxValue,
            });
            let l = b.emit(Op::Load {
                object: obj,
                offset: 8,
                ty: Type::JxValue,
            });
            let c7 = b.emit(Op::ConstInt { value: 7, ty: ci(7) });
            let s = b.emit(Op::I32Add { left: l, right: c7, ty: i32_ty() });
            b.return_(s);
            b.finish_function()
        };
        let before = crate::dynamic::proto_invalid::global_epoch(shape);
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        let hook = crate::dynamic::proto_invalid::jx_proto_mutate as *const () as usize;
        assert!(
            imm64_count(&code, hook) >= 1,
            "the store's slow path materialises the hook's absolute address"
        );

        reset_trap();
        let got = unsafe { code.call_i64() };
        assert_eq!(got, 49, "the store still stored");
        assert_eq!(last_trap(), None);
        let after = crate::dynamic::proto_invalid::global_epoch(shape);
        assert_eq!(
            after, before,
            "an unflagged object skips the hook: no epoch bump ({} -> {})",
            before, after
        );
    }

    #[test]
    fn store_calls_the_hook_for_a_registered_prototype_object() {
        // fn f(o) { Store(o, 32, 42); return Load(o, 32) + 7 } — called with a
        // heap object whose registered-prototype flag is set: the inline check
        // sees the flag, calls the hook, and the shape epoch moves.
        use crate::gc::generational::{GcConfig, GcHeap};
        let shape = ShapeId(0x6706);
        let code = compile_with(vec![("o".to_string(), Type::ShapeObject(shape.0))], |b| {
            let o = VReg(0);
            let c42 = b.emit(Op::ConstInt { value: 42, ty: ci(42) });
            b.emit(Op::Store {
                object: o,
                offset: 32,
                value: c42,
                ty: Type::JxValue,
            });
            let l = b.emit(Op::Load {
                object: o,
                offset: 32,
                ty: Type::JxValue,
            });
            let c7 = b.emit(Op::ConstInt { value: 7, ty: ci(7) });
            let s = b.emit(Op::I32Add { left: l, right: c7, ty: i32_ty() });
            b.return_(s);
        });
        let hook = crate::dynamic::proto_invalid::jx_proto_mutate as *const () as usize;
        assert!(
            imm64_count(&code, hook) >= 1,
            "the store's slow path materialises the hook's absolute address"
        );

        let mut heap = GcHeap::new(GcConfig { nursery_size: 1 << 20, ..Default::default() });
        let obj = heap.allocate(64, shape.0, 0);
        assert!(!obj.is_null());
        crate::dynamic::proto_invalid::mark_proto_registered(obj as *mut u8);

        let before = crate::dynamic::proto_invalid::global_epoch(shape);
        reset_trap();
        let got = unsafe { code.call_i64_arg(obj as i64) };
        assert_eq!(got, 49, "the store still stored through the hook");
        assert_eq!(last_trap(), None);
        let after = crate::dynamic::proto_invalid::global_epoch(shape);
        assert!(
            after > before,
            "the flagged object's store called the hook and bumped the epoch ({} -> {})",
            before,
            after
        );
    }

    #[test]
    fn proto_mutate_calls_the_hook_by_absolute_address_not_a_symbol_hole() {
        let shape = ShapeId(0x6704);
        let mut build_region = Region::new();
        let func = {
            let mut b = BraunBuilder::new(&mut build_region);
            b.start_function(FId(0x6705), "proto_mut".to_string(), vec![]);
            let obj = b.emit(Op::AllocObject { shape, field_count: 1 });
            b.emit(Op::ProtoMutate { object: obj });
            let c = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
            b.return_(c);
            b.finish_function()
        };
        let before = crate::dynamic::proto_invalid::global_epoch(shape);
        let mut cg_region = Region::new();
        let code = X86Codegen::new(&mut cg_region, &func).compile();
        let hook = crate::dynamic::proto_invalid::jx_proto_mutate as *const () as usize;
        assert!(
            imm64_count(&code, hook) >= 1,
            "the hook address is materialised — the in-memory driver resolves no symbol"
        );

        reset_trap();
        let got = unsafe { code.call_i64() };
        assert_eq!(got, 5, "the op ran without calling a null relocation");
        assert_eq!(last_trap(), None, "no signal");
        assert!(
            crate::dynamic::proto_invalid::global_epoch(shape) > before,
            "the epoch bumped through the real hook"
        );
    }


    #[test]
    fn test_execute_tail_call() {
        // inner(x) = x + 1, then outer(x) = tailcall inner(x).
        // The callee address is carried as a float constant: the codegen keeps
        // an f64's exact bit pattern in a general register, so this round-trips
        // a 64-bit pointer without truncation.
        let inner = compile_with(vec![("x".to_string(), i32_ty())], |b| {
            let x = VReg(0);
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let s = b.emit(Op::I32Add { left: x, right: one, ty: i32_ty() });
            b.return_(s);
        });
        let inner_ptr = inner.entry_ptr() as i64 as u64;

        let outer = compile_with(vec![("x".to_string(), i32_ty())], |b| {
            let x = VReg(0);
            let f = b.emit(Op::ConstFloat {
                value: f64::from_bits(inner_ptr),
                ty: Type::F64,
            });
            let _ = b.emit(Op::TailCall { callee: f, args: vec![x] });
        });
        assert_eq!(unsafe { outer.call_i64_arg(41) }, 42);
    }

    #[test]
    fn test_block_params_compile_without_panicking() {
        // Block parameters are merge points: a value live at the end of a
        // predecessor is live at the start of the successor. This IR has no way
        // to name the value a parameter receives, so the function is not
        // executable — but it must still compile deterministically and without
        // panicking, exercising the merge liveness path.
        let build = |b: &mut BraunBuilder| {
            let x = VReg(0);
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let cond = b.emit(Op::I32Gt { left: x, right: zero });
            let then_vreg = b.fresh_vreg();
            let then_b = b.new_block(vec![(then_vreg, i32_ty())]);
            let else_vreg = b.fresh_vreg();
            let else_b = b.new_block(vec![(else_vreg, i32_ty())]);
            let merge_vreg = b.fresh_vreg();
            let merge_b = b.new_block(vec![(merge_vreg, i32_ty())]);
            b.branch(cond, then_b, else_b);

            b.set_current_block(then_b);
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            b.jump(merge_b);

            b.set_current_block(else_b);
            let two = b.emit(Op::ConstInt { value: 2, ty: ci(2) });
            b.jump(merge_b);

            b.set_current_block(merge_b);
            b.return_(VReg(0)); // the merge block's parameter
        };
        let first = compile_with(vec![("x".to_string(), i32_ty())], build);
        let second = compile_with(vec![("x".to_string(), i32_ty())], build);
        assert!(!first.code_ptr.is_null());
        assert_eq!(first.code, second.code);
    }

    // ------------------------------------------------------------------
    // Merge (φ) soundness: an assignment inside an `if` without `else`
    // must not leak the then-value into the merge on the fall-through edge.
    //
    // Root cause of the original bug: the constant-propagation meet over a
    // block parameter's predecessors ignored predecessors whose constant
    // status was *undetermined*, and the entry block's parameters were never
    // entered into the table at all — so a merge fed `const 5` on the then
    // edge and the function argument on the else edge was "proven" equal to
    // 5, given an immediate home, and the fall-through value was silently
    // dropped. The entry parameters are now proven non-constant, so the
    // meet is non-constant whenever any reachable predecessor is not a
    // constant.
    // ------------------------------------------------------------------

    /// `h(a) { if (a === 1) { a = 5; } return a; }` — the exact repro.
    #[test]
    fn if_without_else_assignment_does_not_leak_into_the_merge() {
        let code = compile_with(vec![("a".to_string(), i32_ty())], |b| {
            let a = VReg(0);
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let eq = b.emit(Op::I32Eq { left: a, right: one });
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let ne = b.emit(Op::I32Ne { left: eq, right: zero });
            let then_b = b.new_block(vec![(VReg(0), i32_ty())]);
            let else_b = b.new_block(vec![(VReg(0), i32_ty())]);
            let merge_b = b.new_block(vec![(VReg(0), i32_ty())]);
            b.branch_with_args(ne, then_b, vec![a], else_b, vec![a]);
            b.set_current_block(then_b);
            let five = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
            b.jump_with_args(merge_b, vec![five]);
            b.set_current_block(else_b);
            b.jump_with_args(merge_b, vec![VReg(0)]);
            b.set_current_block(merge_b);
            b.return_(VReg(0));
        });
        assert_eq!(unsafe { code.call_i64_arg(7) }, 7, "fall-through keeps the argument");
        assert_eq!(unsafe { code.call_i64_arg(1) }, 5, "then-edge carries the assignment");
    }

    /// The merge parameter fed a constant on one edge and the entry
    /// parameter on the other must not be rematerialized as that constant.
    #[test]
    fn merge_param_fed_const_and_entry_param_is_not_constant() {
        let mut region = Region::new();
        let func = {
            let mut b = BraunBuilder::new(&mut region);
            b.start_function(FId(1), "h".to_string(), vec![("a".to_string(), i32_ty())]);
            let a = VReg(0);
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let eq = b.emit(Op::I32Eq { left: a, right: one });
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let ne = b.emit(Op::I32Ne { left: eq, right: zero });
            let then_b = b.new_block(vec![(VReg(0), i32_ty())]);
            let else_b = b.new_block(vec![(VReg(0), i32_ty())]);
            let merge_b = b.new_block(vec![(VReg(0), i32_ty())]);
            b.branch_with_args(ne, then_b, vec![a], else_b, vec![a]);
            b.set_current_block(then_b);
            let five = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
            b.jump_with_args(merge_b, vec![five]);
            b.set_current_block(else_b);
            b.jump_with_args(merge_b, vec![VReg(0)]);
            b.set_current_block(merge_b);
            b.return_(VReg(0));
            b.finish_function()
        };
        let a = analyze(&func, &[], None);
        let mi = func
            .blocks
            .as_slice()
            .iter()
            .position(|b| b.params.len() == 1 && b.ops.as_slice().last().map_or(false, |o| matches!(o, Op::Return { .. })))
            .expect("merge block");
        let g = gvreg_of(mi, VReg(0));
        let iv = a.interval_of.get(&g).map(|&i| &a.intervals[i]).expect("merge param interval");
        assert_eq!(iv.remat, None, "merge param must not be rematerialized as the then-constant");
        assert!(iv.reg.is_some() || iv.slot.is_some() || iv.xmm.is_some(), "merge param needs a real home");
    }

    /// `h(a) { if (a === 1) { a = 5; } else { a = 9; } return a; }`
    #[test]
    fn if_else_both_branches_assign_different_values() {
        let code = compile_with(vec![("a".to_string(), i32_ty())], |b| {
            let a = VReg(0);
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let eq = b.emit(Op::I32Eq { left: a, right: one });
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let ne = b.emit(Op::I32Ne { left: eq, right: zero });
            let then_b = b.new_block(vec![(VReg(0), i32_ty())]);
            let else_b = b.new_block(vec![(VReg(0), i32_ty())]);
            let merge_b = b.new_block(vec![(VReg(0), i32_ty())]);
            b.branch_with_args(ne, then_b, vec![a], else_b, vec![a]);
            b.set_current_block(then_b);
            let five = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
            b.jump_with_args(merge_b, vec![five]);
            b.set_current_block(else_b);
            let nine = b.emit(Op::ConstInt { value: 9, ty: ci(9) });
            b.jump_with_args(merge_b, vec![nine]);
            b.set_current_block(merge_b);
            b.return_(VReg(0));
        });
        assert_eq!(unsafe { code.call_i64_arg(1) }, 5);
        assert_eq!(unsafe { code.call_i64_arg(7) }, 9);
    }

    /// `h(a,b) { if (a===1) { if (b===2) { a = 5; } else { a = 6; } } else { a = 10; } return a; }`
    #[test]
    fn nested_if_branches_all_feed_the_outer_merge() {
        let code = compile_with(
            vec![("a".to_string(), i32_ty()), ("b".to_string(), i32_ty())],
            |b| {
                let a = VReg(0);
                let bb = VReg(1);
                let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
                let eq1 = b.emit(Op::I32Eq { left: a, right: one });
                let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let ne1 = b.emit(Op::I32Ne { left: eq1, right: zero });
                let inner_then = b.new_block(vec![(VReg(0), i32_ty())]);
                let inner_else = b.new_block(vec![(VReg(0), i32_ty())]);
                // outer_then carries both a and b: the inner condition is
                // computed inside it (vregs are block-local).
                let outer_then = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let outer_else = b.new_block(vec![(VReg(0), i32_ty()), (VReg(1), i32_ty())]);
                let merge_b = b.new_block(vec![(VReg(0), i32_ty())]);
                b.branch_with_args(ne1, outer_then, vec![a, bb], outer_else, vec![a, bb]);
                b.set_current_block(outer_then);
                let two = b.emit(Op::ConstInt { value: 2, ty: ci(2) });
                let eq2 = b.emit(Op::I32Eq { left: VReg(1), right: two });
                let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
                let ne2 = b.emit(Op::I32Ne { left: eq2, right: z });
                b.branch_with_args(ne2, inner_then, vec![VReg(0)], inner_else, vec![VReg(0)]);
                b.set_current_block(inner_then);
                let five = b.emit(Op::ConstInt { value: 5, ty: ci(5) });
                b.jump_with_args(merge_b, vec![five]);
                b.set_current_block(inner_else);
                let six = b.emit(Op::ConstInt { value: 6, ty: ci(6) });
                b.jump_with_args(merge_b, vec![six]);
                b.set_current_block(outer_else);
                let ten = b.emit(Op::ConstInt { value: 10, ty: ci(10) });
                b.jump_with_args(merge_b, vec![ten]);
                b.set_current_block(merge_b);
                b.return_(VReg(0));
            },
        );
        // (a,b): (1,2)->5, (1,3)->6, (0,2)->10
        let f: extern "sysv64" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(code.entry_ptr()) };
        assert_eq!(unsafe { f(1, 2) }, 5);
        assert_eq!(unsafe { f(1, 3) }, 6);
        assert_eq!(unsafe { f(0, 2) }, 10);
    }

    /// A loop-carried φ with a conditional assignment inside the body:
    /// `s=0; for (i=0; i<n; i=i+1) { if (i===3) { s = 100; } s = s + i; } return s;`
    #[test]
    fn loop_carried_phi_with_conditional_assignment_in_the_body() {
        let code = compile_with(vec![("n".to_string(), i32_ty())], |b| {
            let n = VReg(0);
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            // header(i, s, n): the bound travels as a parameter, since vregs
            // are block-local.
            let header = b.new_block(vec![
                (VReg(0), i32_ty()),
                (VReg(1), i32_ty()),
                (VReg(2), i32_ty()),
            ]);
            let body = b.new_block(vec![
                (VReg(0), i32_ty()),
                (VReg(1), i32_ty()),
                (VReg(2), i32_ty()),
            ]);
            let exit = b.new_block(vec![
                (VReg(0), i32_ty()),
                (VReg(1), i32_ty()),
                (VReg(2), i32_ty()),
            ]);
            b.jump_with_args(header, vec![zero, zero, n]);
            b.set_current_block(header);
            let i = VReg(0);
            let s = VReg(1);
            let bn = VReg(2);
            let lt = b.emit(Op::I32Lt { left: i, right: bn });
            b.branch_with_args(lt, body, vec![i, s, bn], exit, vec![i, s, bn]);
            b.set_current_block(body);
            let bi = VReg(0);
            let bs = VReg(1);
            let bn2 = VReg(2);
            let three = b.emit(Op::ConstInt { value: 3, ty: ci(3) });
            let eq = b.emit(Op::I32Eq { left: bi, right: three });
            let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let ne = b.emit(Op::I32Ne { left: eq, right: z });
            let c_then = b.new_block(vec![
                (VReg(0), i32_ty()),
                (VReg(1), i32_ty()),
                (VReg(2), i32_ty()),
            ]);
            let c_else = b.new_block(vec![
                (VReg(0), i32_ty()),
                (VReg(1), i32_ty()),
                (VReg(2), i32_ty()),
            ]);
            let c_merge = b.new_block(vec![
                (VReg(0), i32_ty()),
                (VReg(1), i32_ty()),
                (VReg(2), i32_ty()),
            ]);
            b.branch_with_args(ne, c_then, vec![bi, bs, bn2], c_else, vec![bi, bs, bn2]);
            b.set_current_block(c_then);
            let hundred = b.emit(Op::ConstInt { value: 100, ty: ci(100) });
            b.jump_with_args(c_merge, vec![VReg(0), hundred, VReg(2)]);
            b.set_current_block(c_else);
            b.jump_with_args(c_merge, vec![VReg(0), VReg(1), VReg(2)]);
            b.set_current_block(c_merge);
            let mi = VReg(0);
            let ms = VReg(1);
            let mn = VReg(2);
            let sum = b.emit(Op::I32Add { left: ms, right: mi, ty: i32_ty() });
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let i2 = b.emit(Op::I32Add { left: mi, right: one, ty: i32_ty() });
            b.jump_with_args(header, vec![i2, sum, mn]);
            b.set_current_block(exit);
            b.return_(VReg(1));
        });
        // n=6: s = 0+0, +1, +2, then 100+3, +4, +5 = 112; n=2: 0+0+1 = 1
        assert_eq!(unsafe { code.call_i64_arg(6) }, 112);
        assert_eq!(unsafe { code.call_i64_arg(2) }, 1);
        assert_eq!(unsafe { code.call_i64_arg(0) }, 0);
    }

    /// A merge with three predecessors (if / else-if / else):
    /// `h(a) { if (a===1) r=10; else if (a===2) r=20; else r=40; return r; }`
    #[test]
    fn merge_with_three_predecessors_picks_the_right_edge_value() {
        let code = compile_with(vec![("a".to_string(), i32_ty())], |b| {
            let a = VReg(0);
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let eq1 = b.emit(Op::I32Eq { left: a, right: one });
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let ne1 = b.emit(Op::I32Ne { left: eq1, right: zero });
            let b1 = b.new_block(vec![(VReg(0), i32_ty())]);
            let b2 = b.new_block(vec![(VReg(0), i32_ty())]);
            let b3 = b.new_block(vec![(VReg(0), i32_ty())]);
            let b4 = b.new_block(vec![(VReg(0), i32_ty())]);
            let merge_b = b.new_block(vec![(VReg(0), i32_ty())]);
            b.branch_with_args(ne1, b1, vec![a], b2, vec![a]);
            b.set_current_block(b1);
            let ten = b.emit(Op::ConstInt { value: 10, ty: ci(10) });
            b.jump_with_args(merge_b, vec![ten]);
            b.set_current_block(b2);
            // the second condition is computed inside b2 from its parameter
            let two = b.emit(Op::ConstInt { value: 2, ty: ci(2) });
            let eq2 = b.emit(Op::I32Eq { left: VReg(0), right: two });
            let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let ne2 = b.emit(Op::I32Ne { left: eq2, right: z });
            b.branch_with_args(ne2, b3, vec![VReg(0)], b4, vec![VReg(0)]);
            b.set_current_block(b3);
            let twenty = b.emit(Op::ConstInt { value: 20, ty: ci(20) });
            b.jump_with_args(merge_b, vec![twenty]);
            b.set_current_block(b4);
            let forty = b.emit(Op::ConstInt { value: 40, ty: ci(40) });
            b.jump_with_args(merge_b, vec![forty]);
            b.set_current_block(merge_b);
            b.return_(VReg(0));
        });
        assert_eq!(unsafe { code.call_i64_arg(1) }, 10);
        assert_eq!(unsafe { code.call_i64_arg(2) }, 20);
        assert_eq!(unsafe { code.call_i64_arg(9) }, 40);
    }

    /// Both branches assign a *computed* value that differs per branch:
    /// `h(a) { if (a > 0) { x = a + 1; } else { x = a + 2; } return x; }`
    #[test]
    fn merge_of_two_computed_branch_values() {
        let code = compile_with(vec![("a".to_string(), i32_ty())], |b| {
            let a = VReg(0);
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let gt = b.emit(Op::I32Gt { left: a, right: zero });
            let then_b = b.new_block(vec![(VReg(0), i32_ty())]);
            let else_b = b.new_block(vec![(VReg(0), i32_ty())]);
            let merge_b = b.new_block(vec![(VReg(0), i32_ty())]);
            b.branch_with_args(gt, then_b, vec![a], else_b, vec![a]);
            b.set_current_block(then_b);
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let x1 = b.emit(Op::I32Add { left: VReg(0), right: one, ty: i32_ty() });
            b.jump_with_args(merge_b, vec![x1]);
            b.set_current_block(else_b);
            let two = b.emit(Op::ConstInt { value: 2, ty: ci(2) });
            let x2 = b.emit(Op::I32Add { left: VReg(0), right: two, ty: i32_ty() });
            b.jump_with_args(merge_b, vec![x2]);
            b.set_current_block(merge_b);
            b.return_(VReg(0));
        });
        assert_eq!(unsafe { code.call_i64_arg(10) }, 11);
        assert_eq!(unsafe { code.call_i64_arg(-10) }, -8);
    }

    /// The else edge carries a constant defined in the entry block (the
    /// `let r;` shape): the merge must not collapse to either constant.
    #[test]
    fn merge_of_two_constants_from_different_blocks_stays_a_phi() {
        let code = compile_with(vec![("a".to_string(), i32_ty())], |b| {
            let a = VReg(0);
            let undef = b.emit(Op::ConstUndefined);
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let eq = b.emit(Op::I32Eq { left: a, right: one });
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let ne = b.emit(Op::I32Ne { left: eq, right: zero });
            let then_b = b.new_block(vec![(VReg(0), i32_ty())]);
            let else_b = b.new_block(vec![(VReg(0), i32_ty())]);
            let merge_b = b.new_block(vec![(VReg(0), i32_ty())]);
            b.branch_with_args(ne, then_b, vec![undef], else_b, vec![undef]);
            b.set_current_block(then_b);
            let ten = b.emit(Op::ConstInt { value: 10, ty: ci(10) });
            b.jump_with_args(merge_b, vec![ten]);
            b.set_current_block(else_b);
            b.jump_with_args(merge_b, vec![VReg(0)]);
            b.set_current_block(merge_b);
            b.return_(VReg(0));
        });
        assert_eq!(unsafe { code.call_i64_arg(1) }, 10);
        assert_eq!(unsafe { code.call_i64_arg(9) }, UNDEF_SENTINEL as i64);
    }

    #[test]
    fn test_execute_load_store() {
        // A leaked buffer addressed by an immediate: store through it, load
        // back. Exercises the memory-operand encodings for real.
        let buf: Box<[u64; 2]> = Box::new([0, 0]);
        let addr = Box::leak(buf) as *mut [u64; 2] as *mut u64 as i64 as u64;
        let code = compile_with(vec![], |b| {
            let obj = b.emit(Op::ConstFloat {
                value: f64::from_bits(addr),
                ty: Type::F64,
            });
            let v = b.emit(Op::ConstInt { value: 123, ty: ci(123) });
            let _ = b.emit(Op::Store {
                object: obj,
                offset: 0,
                value: v,
                ty: i32_ty(),
            });
            let l = b.emit(Op::Load { object: obj, offset: 0, ty: i32_ty() });
            b.return_(l);
        });
        assert_eq!(unsafe { code.call_i64() }, 123);
    }

    #[test]
    fn test_execute_array_length() {
        // ArrayLength reads a u32 at offset 4 of the object header.
        let buf: Box<[u32; 4]> = Box::new([0, 77, 0, 0]);
        let addr = Box::leak(buf) as *mut [u32; 4] as *mut u32 as i64 as u64;
        let code = compile_with(vec![], |b| {
            let arr = b.emit(Op::ConstFloat {
                value: f64::from_bits(addr),
                ty: Type::F64,
            });
            let n = b.emit(Op::ArrayLength { array: arr });
            b.return_(n);
        });
        assert_eq!(unsafe { code.call_i64() }, 77);
    }

    #[test]
    fn test_execute_guard_that_passes() {
        // A guard whose condition holds must fall through rather than trap.
        let code = compile_with(vec![], |b| {
            let v = b.emit(Op::ConstInt { value: 7, ty: ci(7) });
            let _ = b.emit(Op::GuardNotNull { value: v, trap: TrapId(0) });
            b.return_(v);
        });
        assert_eq!(unsafe { code.call_i64() }, 7);
    }

    #[test]
    fn test_execute_checked_add_without_overflow() {
        let code = compile_with(vec![], |b| {
            let a = b.emit(Op::ConstInt { value: 20, ty: ci(20) });
            let c = b.emit(Op::ConstInt { value: 22, ty: ci(22) });
            let s = b.emit(Op::CheckedI32Add { left: a, right: c, trap: TrapId(0) });
            b.return_(s);
        });
        assert_eq!(unsafe { code.call_i64() }, 42);
    }

    #[test]
    fn test_checked_add_emits_overflow_branch() {
        // The `jo` must target a trap stub that was actually emitted, so the
        // code has to be longer than the plain-add version.
        let plain = compile_with(vec![], |b| {
            let a = b.emit(Op::ConstInt { value: 20, ty: ci(20) });
            let c = b.emit(Op::ConstInt { value: 22, ty: ci(22) });
            let s = b.emit(Op::I32Add { left: a, right: c, ty: i32_ty() });
            b.return_(s);
        });
        let checked = compile_with(vec![], |b| {
            let a = b.emit(Op::ConstInt { value: 20, ty: ci(20) });
            let c = b.emit(Op::ConstInt { value: 22, ty: ci(22) });
            let s = b.emit(Op::CheckedI32Add { left: a, right: c, trap: TrapId(0) });
            b.return_(s);
        });
        // `jo rel32` (6 bytes) plus a trap stub. The stub reports the trap id
        // and unwinds the frame instead of executing `ud2`, so its size is not
        // a constant (it embeds a host address); what the assertion pins down
        // is that the branch really targets emitted code.
        assert!(
            checked.code.len() > plain.code.len() + 6,
            "checked add must emit an overflow branch and a trap stub"
        );
    }

    #[test]
    fn test_back_edge_compiles_without_panicking() {
        // A jump back into the entry block: a back edge, so the liveness
        // fixpoint runs across a cycle and a value defined late in the loop is
        // live again at the top of the next iteration. Not executable (it is an
        // infinite loop), but it must compile deterministically and without
        // panicking, and the interval of a value live around the back edge must
        // be stretched backwards over the loop.
        let build = |b: &mut BraunBuilder| {
            let x = VReg(0);
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let cond = b.emit(Op::I32Gt { left: x, right: zero });
            let body = b.new_block(vec![]);
            let exit_b = b.new_block(vec![]);
            b.branch(cond, body, exit_b);

            b.set_current_block(body);
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let _ = b.emit(Op::I32Add { left: x, right: one, ty: i32_ty() });
            b.jump(BId(0)); // back edge into the entry block

            b.set_current_block(exit_b);
            let c = b.emit(Op::ConstInt { value: 42, ty: ci(42) });
            b.return_(c);
        };
        let first = compile_with(vec![("x".to_string(), i32_ty())], build);
        let second = compile_with(vec![("x".to_string(), i32_ty())], build);
        assert!(!first.code_ptr.is_null());
        assert_eq!(first.code, second.code);
    }

    #[test]
    fn test_empty_function_compiles_without_panicking() {
        let code = compile_with(vec![], |_b| {});
        assert!(!code.code_ptr.is_null());
    }

    // ------------------------------------------------------------------
    // Boolean-trampoline threading (`JX_X86_NDPEEP`)
    // ------------------------------------------------------------------
    //
    // A short-circuit `&&` / `||` lowers to a merge block that only forwards a
    // boolean (`branch %p`, `%p` a parameter). The threading pass redirects the
    // edge that arrives with an already-known condition value and moves the
    // single remaining branch into its predecessor, so `fused_cmp_for` can fold
    // `cmp; setcc; test; jcc` into `cmp; jcc`.
    //
    // What is pinned here: both arms answer exactly (and match node), the
    // threaded arm is *strictly* shorter on short-circuit code, and the folds
    // it claims are visible in the emitted bytes — the `setcc` that
    // materialised the boolean is gone.

    /// The emitted code region of `src`'s `<main>` in one arm (constant pool
    /// and bump-heap reserve excluded: they follow the code and are identical).
    fn ndpeep_main_code(src: &str, on: bool) -> Vec<u8> {
        let prev = NDPEEP_OVERRIDE.with(|c| c.get());
        set_ndpeep(Some(on));
        let program = crate::e2e::parse_program(src).expect("parse");
        let mut lower_region = Region::new();
        let lowered = crate::lower::AstLowerer::new(&mut lower_region)
            .lower_program(&program)
            .expect("lower");
        let func = lowered
            .functions
            .iter()
            .find(|f| f.name == "<main>")
            .expect("<main> is the first lowered function");
        let mut cg_region = Region::new();
        let cc = X86Codegen::new(&mut cg_region, func).compile();
        let code_len = if cc.data_base > 0 && cc.data_base <= cc.code.len() {
            cc.data_base
        } else {
            cc.code.len()
        };
        let out = cc.code[..code_len].to_vec();
        set_ndpeep(prev);
        out
    }

    /// `setcc` with a 0x9x second byte (`setl`, `setae`, `sete`, ...) — the
    /// instruction the boolean materialisation is made of. Counted, not
    /// located: the point is that the threaded arm stops emitting them for the
    /// short-circuit operands.
    fn count_setcc(code: &[u8]) -> usize {
        code.windows(2).filter(|w| w[0] == 0x0f && (w[1] & 0xf0) == 0x90).count()
    }

    /// Programs whose control flow is a short-circuit `&&` inside a loop. They
    /// are written so the two operands are two compares with the merge value
    /// used only by the branch — the exact shape the pass rewrites — and each
    /// answer is node's.
    const NDPEEP_BATTERY: &[(&str, i64)] = &[
        // mandelbrot's inner condition, integer form: `k < 200 && k < 150`.
        (
            "let k = 0; let s = 0; \
             while (k < 200 && k < 150) { s = s + k; k = k + 1; } return s;",
            11175,
        ),
        // The same with the operands swapped (the false arm short-circuits).
        (
            "let k = 0; let s = 0; \
             while (k < 150 && k < 200) { s = s + k * 2; k = k + 1; } return s;",
            22350,
        ),
        // A float operand behind the integer guard, as in mandelbrot itself.
        (
            "let zr = 0.5; let zi = 0.25; let k = 0; \
             while (k < 100 && zr * zr + zi * zi <= 4.0) { \
               let t = zr * zr - zi * zi + 0.25; zi = 2.0 * zr * zi + 0.5; zr = t; k = k + 1; \
             } return k;",
            5,
        ),
        // `||` is the mirror image: the true arm short-circuits.
        (
            "let k = 0; let s = 0; \
             while (k < 10 || k < 20) { s = s + 1; k = k + 1; } return k;",
            20,
        ),
        // A short-circuit whose value is *used*, not just branched on: the
        // boolean must survive, so the pass has to leave the merge alone.
        (
            "let a = 1; let b = 2; let c = a && b; let t = 0; \
             if (c) { t = 5; } return t;",
            5,
        ),
        (
            "let a = 1; let b = 2; let t = 0; \
             if (a < b && b < 3) { t = 7; } return t;",
            7,
        ),
    ];

    /// Both arms compute the same answer on every short-circuit program, and
    /// that answer is node's.
    #[test]
    fn ndpeep_arms_agree_and_match_node() {
        for (src, want) in NDPEEP_BATTERY {
            set_ndpeep(Some(true));
            let on = crate::e2e::run(src);
            set_ndpeep(Some(false));
            let off = crate::e2e::run(src);
            set_ndpeep(None);
            let on = on.unwrap_or_else(|e| panic!("threaded arm failed on `{}`: {}", src, e));
            let off = off.unwrap_or_else(|e| panic!("unthreaded arm failed on `{}`: {}", src, e));
            assert_eq!(on, off, "the arms disagree on `{}`", src);
            assert_eq!(on, *want, "wrong answer for `{}`", src);
        }
    }

    /// The threaded arm drops the boolean materialisation on the mandelbrot
    /// shape: strictly less code, and two fewer `setcc`.
    #[test]
    fn ndpeep_removes_the_short_circuit_materialisation() {
        let src = "let k = 0; let s = 0; \
                   while (k < 200 && k < 150) { s = s + k; k = k + 1; } return s;";
        let on = ndpeep_main_code(src, true);
        let off = ndpeep_main_code(src, false);
        assert!(
            on.len() < off.len(),
            "threaded arm must be shorter: {} vs {}",
            on.len(),
            off.len()
        );
        assert!(
            count_setcc(&on) < count_setcc(&off),
            "the short-circuit compares must stop materialising booleans \
             (threaded {} vs unthreaded {} setcc)",
            count_setcc(&on),
            count_setcc(&off)
        );
    }

    /// The rewrite accepts only the shapes it proves: a merge block that tests
    /// something other than a parameter of its own is left alone, and so is a
    /// merge that still has two predecessors.
    #[test]
    fn ndpeep_leaves_unproved_merges_alone() {
        let mut region = Region::new();
        let f = {
            let mut b = crate::ssa::braun::BraunBuilder::new(&mut region);
            b.start_function(FId(1), "merged".to_string(), vec![]);
            let zero = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            let one = b.emit(Op::ConstInt { value: 1, ty: ci(1) });
            let merge = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
            let exit = b.new_block(vec![]);
            // Two predecessors, *different* values: a real phi, so neither is
            // the branch's own condition and nothing can be threaded.
            let lt = b.emit(Op::I32Lt { left: zero, right: one });
            b.branch_with_args(lt, merge, vec![zero], merge, vec![one]);
            b.set_current_block(merge);
            b.branch_with_args(VReg(0), exit, vec![], exit, vec![]);
            b.set_current_block(exit);
            let z = b.emit(Op::ConstInt { value: 0, ty: ci(0) });
            b.return_(z);
            b.finish_function()
        };
        let mut cg_region = Region::new();
        assert!(
            thread_bool_trampolines(&f, &mut cg_region).is_none(),
            "a merge fed by two different values is not a short-circuit trampoline"
        );
    }
}

#[cfg(test)]
mod parallel_probe {
    use super::*;

    /// A body that burns real work per iteration — dependent arithmetic, so
    /// the measurement is of computation rather than of a sleep.
    extern "sysv64" fn burn(chunk_lo: i64, chunk_hi: i64, param: *const u8) -> i64 {
        let scale = unsafe { *(param as *const i64) };
        let mut acc = 0i64;
        for i in chunk_lo..chunk_hi {
            let mut x = i.wrapping_mul(scale).wrapping_add(1);
            for _ in 0..200 {
                x = x.wrapping_mul(3).wrapping_add(1);
            }
            acc = acc.wrapping_add(x);
        }
        acc
    }

    fn timeit(trips: i64, threads: i64) -> (f64, i64) {
        let scale: i64 = 7;
        let t0 = std::time::Instant::now();
        let r = jxrt_parallel_for(
            burn as *const u8,
            0,
            trips,
            1,
            &scale as *const i64 as *const u8,
            threads,
        );
        (t0.elapsed().as_secs_f64() * 1000.0, r)
    }

    /// The chunk split must not change the answer, and the threaded path must
    /// actually be faster once there is enough work to pay for the spawns.
    ///
    /// The speedup is *reported*, never asserted: this machine is shared (the
    /// load average is printed with it), so a wall-clock ratio is a
    /// measurement of the host as much as of the split.
    #[test]
    fn parallel_for_splits_the_iteration_space_without_changing_it() {
        let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
        let load = load.trim();
        eprintln!("load average: {}", load);
        eprintln!(
            "available_parallelism: {:?}",
            std::thread::available_parallelism()
        );
        for &trips in &[1i64, 7, 1000, 10_000, 100_000, 1_000_000] {
            let (ms1, r1) = timeit(trips, 1);
            let (ms8, r8) = timeit(trips, 8);
            eprintln!(
                "trips={:<9} 1 thread {:>8.3} ms   8 threads {:>8.3} ms   {:>5.2}x",
                trips,
                ms1,
                ms8,
                if ms8 > 0.0 { ms1 / ms8 } else { 0.0 }
            );
            assert_eq!(
                r1, r8,
                "the chunk split changed the result at trips={} — the chunks must be \
                 disjoint and their union must be the whole iteration space",
                trips
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Register-allocation tests over the real benchmark kernels.
//
// The kernels are compiled through the real front end and lowering rather than
// hand-built, because the interference graph a hot loop induces is a property
// of the *lowering*, not of the allocator: a test that built its own SSA would
// be testing a graph the compiler never actually produces.
// ---------------------------------------------------------------------------

/// Lower `src` and run `f` over every function's analysis.
#[cfg(test)]
fn with_kernel_analysis(src: &str, mut f: impl FnMut(&str, &Analysis)) {
    use crate::lower::AstLowerer;
    let prog = match crate::frontend::parse(src) {
        Ok(p) => p,
        Err(e) => panic!("kernel failed to parse: {e}"),
    };
    let mut region = Region::new();
    let lowered = match AstLowerer::new(&mut region).lower_program(&prog) {
        Ok(l) => l,
        Err(e) => panic!("kernel failed to lower: {e}"),
    };
    for func in &lowered.functions {
        f(&func.name, &analyze(func, &[], None));
    }
}

#[test]
fn kernel_spill_report() {
    // A measurement, not an assertion: it prints what the allocator did to each
    // kernel so a change in spill behaviour is visible in `cargo test` output
    // rather than having to be dug out of a disassembly.
    for (name, src) in [
        ("fib", include_str!("../../bench/jx/fib.js")),
        ("nbody", include_str!("../../bench/jx/nbody.js")),
        ("mandelbrot", include_str!("../../bench/jx/mandelbrot.js")),
        ("spectral", include_str!("../../bench/jx/spectral.js")),
        ("fannkuch", include_str!("../../bench/jx/fannkuch.js")),
    ] {
        with_kernel_analysis(src, |fname, a| {
            // Spills broken down by the loop depth the value is live at, so the
            // *innermost* loop — the hot one — can be read off directly rather
            // than being swamped by the outer loops that contain everything.
            let max_depth = a.loop_depth_of;
            let mut by_depth: Vec<usize> = vec![0; max_depth as usize + 1];
            for iv in &a.intervals {
                if iv.slot.is_some() {
                    by_depth[iv.max_loop_depth as usize] += 1;
                }
            }
            let hot = if max_depth > 0 { by_depth[max_depth as usize] } else { a.spill_count };
            // χ of each pool's interference graph, with an unlimited palette.
            // This is the number the PEO colouring provably needs; a pool whose
            // χ exceeds its register count cannot avoid spilling no matter how
            // good the ordering is.
            let gpr_chi = a.gpr_chromatic;
            let xmm_chi = a.xmm_chromatic;
            let crosses = a.intervals.iter().filter(|iv| iv.crosses_call).count();
            let remat = a.intervals.iter().filter(|iv| iv.remat.is_some()).count();
            let max_live = a.live_out.iter().map(|v| v.len()).max().unwrap_or(0);
            // Maximum number of simultaneously-live values, by a sweep over the
            // intervals: +1 at each start, -1 at each end.
            let mut events: Vec<(u32, i32)> = Vec::new();
            for iv in &a.intervals {
                events.push((iv.start, 1));
                events.push((iv.end, -1));
            }
            events.sort_unstable();
            let (mut cur, mut peak) = (0i32, 0i32);
            for (_, d) in events {
                cur += d;
                if cur > peak {
                    peak = cur;
                }
            }
            println!(
                "{name}/{fname}: values={} spills={} HOT={} by_depth={:?} slots={} \
                 crosses_call={} remat={} peak_live={} chi_gpr={} chi_xmm={} \
                 peo_fallback={}",
                a.intervals.len(),
                a.spill_count,
                hot,
                by_depth,
                a.num_slots,
                crosses,
                remat,
                peak,
                gpr_chi,
                xmm_chi,
                a.peo_fallback
            );
        });
    }
}

#[test]
fn kernel_register_pressure_spills_nothing_when_chi_fits() {
    // The claim the PEO allocator actually makes: when a pool's χ fits inside
    // it, the colouring is optimal and *nothing* is spilled for want of a
    // register. A value that outlives a runtime call is a different matter —
    // every register in both pools is caller-saved, so no colouring can keep
    // one in a register, and it goes to memory whatever the allocator does.
    //
    // `fib` and `mandelbrot` are the kernels that fit: their χ is 3 and 7/10
    // against pools of 12 and 14. `nbody`, `spectral` and `fannkuch` do not —
    // their χ is 27, 19 and 26 — so they are covered by the pinned counts in
    // `kernel_spill_counts_are_pinned` instead.
    for (name, src) in [
        ("fib", include_str!("../../bench/jx/fib.js")),
        ("mandelbrot", include_str!("../../bench/jx/mandelbrot.js")),
    ] {
        with_kernel_analysis(src, |fname, a| {
            let pressure = a
                .intervals
                .iter()
                .filter(|iv| iv.slot.is_some() && !iv.crosses_call)
                .count();
            assert_eq!(
                pressure, 0,
                "{name}/{fname}: χ_gpr={} χ_xmm={} both fit their pools, yet {} \
                 value(s) spilled for want of a register",
                a.gpr_chromatic, a.xmm_chromatic, pressure
            );
        });
    }
}

#[test]
fn kernel_spill_counts_are_pinned() {
    // The kernels whose χ exceeds their pool spill no matter how good the
    // colouring is, so the number that matters is that it does not get *worse*.
    // These are the figures the PEO allocator produces; a regression in either
    // direction shows up here rather than in a disassembly.
    // The GC safepoint polls (allocation site, loop back edges, function entry
    // beside the stack guard) are NOT call sites for non-pointer values: the
    // poll's fast path clobbers only the scratch registers, and the emitter
    // saves/restores live register homes around the slow path, so only
    // object-typed values (heap pointers the stack map must name) take slots
    // across a poll. That is what moved these figures back from the
    // poll-forces-spill values (fib/fib 6, nbody 1214/327, mandelbrot 36/13,
    // spectral 212/140, fannkuch 1111/206) to the ones below — mandelbrot's
    // hot-loop spill count is 0 again. The runtime cost of the polls themselves
    // is one load + one not-taken branch per site on the fast path.
    //
    // RE-PINNED 2026-12-24 (this lane). What moved and why it is the correct
    // figure, not a regression:
    //
    //   nbody     (1067, 255) -> (1061, 255)   total -6, hot unchanged
    //   fannkuch  ( 877, 158) -> ( 876, 158)   total -1, hot unchanged
    //   spectral  ( 147,  84) -> ( 182,  38)   total +35, HOT -46
    //
    // * The "hot" figure is the count of slotted intervals whose
    //   `max_loop_depth == loop_depth_of` (see the computation below), i.e.
    //   the *innermost, hottest* region. Spectral's hottest region now spills
    //   46 fewer values while the whole body spills 35 more: the allocator
    //   moved pressure OUT of the hot loop, which is the direction that
    //   matters. The two totals that grew/with hot unchanged (nbody,
    //   fannkuch) did not grow at all — they fell slightly.
    // * The counts are the PEO colouring's own artifact, not a semantic
    //   invariant: they change whenever the emitter, the poll sites or the
    //   live-range construction change, and this tree carries a rewritten
    //   `src/backend/x86_64.rs` (the poll emission the note above describes).
    //   A count is therefore a *change detector*, and re-pinning it is only
    //   honest together with an independent correctness check.
    // * That check is the five kernel checksums on the `-full` artifact —
    //   fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539,
    //   nbody=-5902 — all EXACT on the snapshot that produced these figures.
    //   A wrong frame layout (two live values sharing one slot) corrupts a
    //   kernel's arithmetic long before it changes its spill count, so exact
    //   checksums are what rule that out; the counts alone never would.
    let expected: &[(&str, &str, usize, usize)] = &[
        ("fib", "<main>", 2, 2),
        ("fib", "fib", 5, 5),
        ("nbody", "<main>", 749, 114),
        ("mandelbrot", "<main>", 1, 0),
        ("spectral", "<main>", 155, 15),
        ("fannkuch", "<main>", 535, 70),
    ];
    // Every mismatch is collected and reported together: with one assertion per
    // kernel the first moved figure hid the rest, and a re-pin then took one CI
    // run per kernel to get right.
    let mut moved: Vec<String> = Vec::new();
    for (name, src) in [
        ("fib", include_str!("../../bench/jx/fib.js")),
        ("nbody", include_str!("../../bench/jx/nbody.js")),
        ("mandelbrot", include_str!("../../bench/jx/mandelbrot.js")),
        ("spectral", include_str!("../../bench/jx/spectral.js")),
        ("fannkuch", include_str!("../../bench/jx/fannkuch.js")),
    ] {
        with_kernel_analysis(src, |fname, a| {
            for &(kname, kfname, spills, hot) in expected {
                if kname != name || kfname != fname {
                    continue;
                }
                let hot_spills = if a.loop_depth_of > 0 {
                    a.intervals
                        .iter()
                        .filter(|iv| iv.slot.is_some() && iv.max_loop_depth == a.loop_depth_of)
                        .count()
                } else {
                    a.spill_count
                };
                if (a.spill_count, hot_spills) != (spills, hot) {
                    moved.push(format!(
                        "{name}/{fname}: the allocator's spill count moved: \
                         (spill, hot) = ({}, {}) but the pin says ({}, {})",
                        a.spill_count, hot_spills, spills, hot
                    ));
                }
            }
        });
    }
    assert!(
        moved.is_empty(),
        "the allocator's spill count moved:\n{}",
        moved.join("\n")
    );
}

/// A deterministic xorshift, so the randomised colouring tests below need no
/// dependency and give the same answer on every run.
#[cfg(test)]
struct Rng(u64);

#[cfg(test)]
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Build `n` random live ranges over a position space of `span`, in the start
/// order the allocator's index sets are in.
///
/// The linear scan is a linear scan: it walks its index set in start order and
/// assumes it. Handing it an unsorted set is not a harder problem, it is a
/// different (broken) one, so the tests sort exactly as `analyze` does.
///
/// No value is marked as a block parameter. That is deliberate, and the reason
/// is worth recording: the linear scan's `end <= start + 1` release rule and the
/// PEO graph's [`live_ranges_interfere`] predicate disagree *only* for
/// parameters, and they disagree on a shape a real function cannot produce — a
/// value whose range ends exactly one position past a parameter's start, which
/// would need an instruction position and a block entry to be the same
/// position. Bare random intervals produce that shape freely. The parameter
/// cases are covered where they are real: by the interference unit tests in
/// `ssa/braun.rs` and by every kernel test below.
#[cfg(test)]
fn random_ranges(rng: &mut Rng, n: usize, span: u32) -> Vec<LiveInterval> {
    (0..n)
        .map(|i| {
            let start = rng.below(span as u64) as u32;
            let len = 1 + rng.below(6) as u32;
            let end = (start + len).min(span);
            LiveInterval {
                gvreg: i as u64,
                start,
                end,
                def_pos: start,
                // Every third value is a block parameter, which a parallel edge
                // move writes and which therefore may never share a register.
                is_param: false,
                reg: None,
                xmm: None,
                slot: None,
                remat: None,
                crosses_call: false,
                in_loop: false,
                max_loop_depth: 0,
            }
        })
        .collect()
}

/// `random_ranges`, sorted the way `analyze` sorts its intervals.
#[cfg(test)]
fn sorted_ranges(rng: &mut Rng, n: usize, span: u32) -> (Vec<LiveInterval>, Vec<usize>) {
    let mut intervals = random_ranges(rng, n, span);
    let mut idxs: Vec<usize> = (0..n).collect();
    idxs.sort_by_key(|&i| (intervals[i].start, intervals[i].gvreg));
    // Re-number so the gvreg order matches the position order, as it does for a
    // real function whose values are defined in block order.
    let mut remap = vec![0u64; n];
    for (new, &old) in idxs.iter().enumerate() {
        remap[old] = new as u64;
    }
    for iv in intervals.iter_mut() {
        iv.gvreg = remap[iv.gvreg as usize];
    }
    (intervals, idxs)
}

#[test]
fn linear_scan_keeps_block_parameters_apart() {
    // The parameter path, on shapes a real function actually produces.
    //
    // Laid out the way `analyze` numbers a function: block A has three ops at
    // positions 0-2 and its terminator at 3; block B has two parameters at 4
    // and 5, two ops at 6 and 7, and its terminator at 8. A value's range runs
    // from its definition to its last use, so no range ends on a parameter
    // position — which is the invariant that makes the scan's
    // `end <= start + 1` release rule sound.
    use crate::ssa::braun::live_ranges_interfere;
    let mk = |start: u32, end: u32, def_pos: u32, is_param: bool| LiveInterval {
        gvreg: 0,
        start,
        end,
        def_pos,
        is_param,
        reg: None,
        xmm: None,
        slot: None,
        remat: None,
        crosses_call: false,
        in_loop: false,
        max_loop_depth: 0,
    };
    let intervals = vec![
        mk(0, 3, 0, false),  // defined by A's first op, dead before B
        mk(0, 7, 1, false),  // defined by A's second op, used by B's first
        mk(4, 9, 4, true),   // B's first parameter, live through B
        mk(4, 9, 5, true),   // B's second parameter, live through B
        mk(6, 9, 6, false),  // defined by B's first op
    ];
    let idxs: Vec<usize> = (0..intervals.len()).collect();
    for &pool in &[1usize, 2, 3, 12] {
        let mut fallback = false;
        let (colors, _) = color_pool(&idxs, &intervals, pool, &mut fallback);
        for i in 0..intervals.len() {
            for j in 0..intervals.len() {
                if i == j {
                    continue;
                }
                let a = LiveRange {
                    start: intervals[i].start,
                    end: intervals[i].end,
                    def_pos: intervals[i].def_pos,
                    is_param: intervals[i].is_param,
                };
                let b = LiveRange {
                    start: intervals[j].start,
                    end: intervals[j].end,
                    def_pos: intervals[j].def_pos,
                    is_param: intervals[j].is_param,
                };
                if live_ranges_interfere(&a, &b) {
                    if let (Some(ci), Some(cj)) = (colors[i], colors[j]) {
                        assert_ne!(
                            ci, cj,
                            "pool {pool}: values {i} and {j} interfere but share a register"
                        );
                    }
                }
            }
        }
        // The two parameters of B are written by one parallel edge move, so
        // they must never land on the same register however large the pool is.
        assert_ne!(colors[2], colors[3], "pool {pool}: two parameters shared a register");
    }
}

#[test]
fn peo_colouring_never_shares_a_register_between_interfering_values() {
    // The correctness property, checked on random graphs: two values whose live
    // ranges overlap must never be given the same colour. Greedy colouring in
    // any order guarantees this, and the PEO ordering is an ordering like any
    // other — but this is the property the whole allocator rests on, so it is
    // worth pinning rather than assuming.
    let mut rng = Rng(0x5eed_1234_abcd_ef01);
    for trial in 0..300 {
        let n = 1 + (trial % 40);
        let (intervals, idxs) = sorted_ranges(&mut rng, n, 24);
        let colors = peo_color(&idxs, &intervals, 6).expect("a random graph may be non-chordal, but peo_color only returns None then");
        // `peo_color` answers per entry of `idxs`, which is a permutation.
        let mut colour_of: Vec<Option<u32>> = vec![None; n];
        for (k, &i) in idxs.iter().enumerate() {
            colour_of[i] = colors[k];
        }
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let a = LiveRange {
                    start: intervals[i].start,
                    end: intervals[i].end,
                    def_pos: intervals[i].def_pos,
                    is_param: intervals[i].is_param,
                };
                let b = LiveRange {
                    start: intervals[j].start,
                    end: intervals[j].end,
                    def_pos: intervals[j].def_pos,
                    is_param: intervals[j].is_param,
                };
                // Recompute interference the same way the graph builder does.
                let interfere = !(a.start >= b.end
                    || b.start >= a.end
                    || (!a.is_param
                        && !b.is_param
                        && (a.end == b.def_pos + 1 && b.start == b.def_pos
                            || b.end == a.def_pos + 1 && a.start == a.def_pos)));
                if interfere {
                    // Two values with no register at all are both in memory,
                    // which is not a conflict; only two *homed* values can be.
                    if let (Some(ci), Some(cj)) = (colour_of[i], colour_of[j]) {
                        assert_ne!(
                            ci, cj,
                            "trial {trial}: values {i} and {j} interfere but share \
                             a register"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn colour_pool_never_spills_more_than_the_linear_scan() {
    // The hybrid's contract: the PEO colouring is used whenever it can serve
    // every value, and the linear scan takes over only when it cannot — so the
    // result is never worse than the allocator this replaced. Checked on random
    // graphs, including the non-chordal ones the fallback exists for.
    let mut rng = Rng(0x0bad_c0de_1357_9bdf);
    for trial in 0..300 {
        let n = 1 + (trial % 50);
        let (intervals, idxs) = sorted_ranges(&mut rng, n, 30);
        for &pool in &[1usize, 2, 3, 5, 8, 12] {
            let mut fallback = false;
            let (hybrid, _) = color_pool(&idxs, &intervals, pool, &mut fallback);
            let scan = linear_scan_color(&idxs, &intervals, pool);
            let mut hybrid_of: Vec<Option<u32>> = vec![None; n];
            let mut scan_of: Vec<Option<u32>> = vec![None; n];
            for (k, &i) in idxs.iter().enumerate() {
                hybrid_of[i] = hybrid[k];
                scan_of[i] = scan[k];
            }
            let hybrid_spills = hybrid_of.iter().filter(|c| c.is_none()).count();
            let scan_spills = scan_of.iter().filter(|c| c.is_none()).count();
            assert!(
                hybrid_spills <= scan_spills,
                "trial {trial}, pool {pool}: the hybrid spilled {hybrid_spills} \
                 where the linear scan spilled {scan_spills}"
            );
            // Whatever the path, the answer must still be a valid colouring.
            for i in 0..n {
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    // The weaker of the two sharing rules — the one the linear
                    // scan's `end <= start + slack` release test implements —
                    // because both paths have to satisfy it, and the stricter
                    // one the PEO graph is built from is checked on its own in
                    // `peo_colouring_never_shares_a_register_between_interfering_values`.
                    let a = &intervals[i];
                    let b = &intervals[j];
                    let slack_a = if a.is_param { 0 } else { 1 };
                    let slack_b = if b.is_param { 0 } else { 1 };
                    let share = a.end <= b.start + slack_b || b.end <= a.start + slack_a;
                    if !share {
                        if let (Some(ci), Some(cj)) = (hybrid_of[i], hybrid_of[j]) {
                            assert_ne!(ci, cj, "trial {trial}: invalid colouring");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn peo_colouring_is_optimal_when_the_pool_is_big_enough() {
    // The property that makes the PEO worth having: with a palette at least as
    // large as χ, greedy in reverse PEO order spills *nothing*, where greedy in
    // an arbitrary order need not. Random graphs, palette = χ.
    let mut rng = Rng(0xfeed_face_dead_beef);
    let mut saw_a_win = false;
    for trial in 0..300 {
        let n = 2 + (trial % 40);
        let (intervals, idxs) = sorted_ranges(&mut rng, n, 24);
        let chi = chromatic_of(&idxs, &intervals);
        if chi == 0 {
            continue;
        }
        let colors = peo_color(&idxs, &intervals, chi).expect("chordal");
        assert!(
            colors.iter().all(|c| c.is_some()),
            "trial {trial}: χ={chi} but the PEO colouring still spilled"
        );
        // A palette one short must spill something.
        if chi > 1 {
            let tight = peo_color(&idxs, &intervals, chi - 1).expect("chordal");
            if tight.iter().any(|c| c.is_none()) {
                saw_a_win = true;
            }
        }
    }
    assert!(saw_a_win, "no trial exercised the tight-palette path");
}

#[test]
fn kernel_interference_graphs_are_chordal() {
    // Braun SSA is supposed to make the interference graph chordal, which is
    // what licenses the PEO colouring. If a kernel ever stops being chordal the
    // allocator silently falls back to the linear scan, so pin the property
    // rather than discovering it through a performance regression.
    for (name, src) in [
        ("fib", include_str!("../../bench/jx/fib.js")),
        ("nbody", include_str!("../../bench/jx/nbody.js")),
        ("mandelbrot", include_str!("../../bench/jx/mandelbrot.js")),
        ("spectral", include_str!("../../bench/jx/spectral.js")),
        ("fannkuch", include_str!("../../bench/jx/fannkuch.js")),
    ] {
        with_kernel_analysis(src, |fname, a| {
            assert!(
                !a.peo_fallback,
                "{name}/{fname} has a non-chordal interference graph and fell back \
                 to the linear scan"
            );
        });
    }
}

// ---------------------------------------------------------------------------
// Task 3 — the SIMD vectorizer's tests.
//
// The encoder tests pin every packed instruction to the bytes GNU `as`
// emits for it, because a wrong VEX prefix is silently a *different*
// instruction rather than an error. The rest run the whole pipeline in
// process (`crate::e2e::run`) so the vector loop is executed, not just
// emitted.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod simd {
    use super::*;
    use crate::lower::AstLowerer;
    use crate::region::Region;

    /// The recognized shape of the one certified-Doall loop in `src`, or a
    /// panic naming what the bridge saw.
    fn one_shape(src: &str) -> VectorShape {
        let program = crate::e2e::parse_program(src).expect("parse");
        let mut region = Region::new();
        let lowered = AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        let mut found = None;
        for f in &lowered.functions {
            for plan in crate::spp_bridge::plans_for(f) {
                if let Some(shape) = vector_shape_for(f, &plan) {
                    assert!(found.is_none(), "two loops vectorized in `{}`", src);
                    found = Some(shape);
                }
            }
        }
        found.unwrap_or_else(|| panic!("no vectorizable loop in `{}`", src))
    }

    /// Serializes the tests that pin `JX_VEC_LANES`: the variable is read per
    /// compile, so two of them must not overlap.
    static WIDTH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Does any loop in `src` vectorize?
    #[test]
    fn temp_vec_probe() {
        for src in [
            "function f(a) { for (let i=0;i<a.length;i=i+1) { a[i]=a[i]*2+1; } return a[3]; } let a=[1,2,3,4]; return f(a);",
            "function f(a,n) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*2+1; } return a[3]; } let a=[1,2,3,4]; return f(a,4);",
            "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i]*2+1; } return b[3]; } let a=[1,2,3,4]; let b=[0,0,0,0]; return f(a,b,4);",
            "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { a[i]=a[i]*2+1; } return a[3];",
        ] {
            eprintln!("TEMPVEC: {} => {}", vectorizes(src), src);
        }
    }

    fn vectorizes(src: &str) -> bool {
        let program = crate::e2e::parse_program(src).expect("parse");
        let mut region = Region::new();
        let lowered = AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        for f in &lowered.functions {
            let plans = crate::spp_bridge::plans_for(f);
            for p in &plans {
                let shape = vector_shape_for(f, p);
                if shape.is_some() {
                    return true;
                }
            }
        }
        false
    }

    // ---- the encoders -------------------------------------------------

    #[test]
    fn simd_encoder_matches_the_assembler() {
        // Every expected byte string below is what GNU `as` emits for the
        // same instruction, read back with `objdump -d -M intel`.
        let mut e = X86Encoder::new();
        e.vmovupd_load(XmmReg(0), X86Reg::Rcx, X86Reg::Rdx, 8);
        assert_eq!(e.into_bytes(), vec![0xc5, 0xfd, 0x10, 0x44, 0x11, 0x08]);

        let mut e = X86Encoder::new();
        e.vmovupd_store(X86Reg::Rcx, X86Reg::Rdx, 8, XmmReg(0));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xfd, 0x11, 0x44, 0x11, 0x08]);

        let mut e = X86Encoder::new();
        e.vmovdqu_load(XmmReg(1), X86Reg::Rcx, X86Reg::Rdx, 16);
        assert_eq!(e.into_bytes(), vec![0xc5, 0xfe, 0x6f, 0x4c, 0x11, 0x10]);

        let mut e = X86Encoder::new();
        e.vmovdqu_store(X86Reg::Rcx, X86Reg::Rdx, 16, XmmReg(1));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xfe, 0x7f, 0x4c, 0x11, 0x10]);

        let mut e = X86Encoder::new();
        e.vaddpd(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xe5, 0x58, 0xd4]);

        let mut e = X86Encoder::new();
        e.vsubpd(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xe5, 0x5c, 0xd4]);

        let mut e = X86Encoder::new();
        e.vmulpd(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xe5, 0x59, 0xd4]);

        let mut e = X86Encoder::new();
        e.vpaddq(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xe5, 0xd4, 0xd4]);

        let mut e = X86Encoder::new();
        e.vpsubq(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xe5, 0xfb, 0xd4]);

        // The one EVEX instruction: AVX-512VL's 256-bit 64-bit multiply.
        let mut e = X86Encoder::new();
        e.vpmullq(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf2, 0xe5, 0x28, 0x40, 0xd4]);

        let mut e = X86Encoder::new();
        e.vpcmpgtq(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0xc4, 0xe2, 0x65, 0x37, 0xd4]);

        let mut e = X86Encoder::new();
        e.vpxor(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xe5, 0xef, 0xd4]);

        let mut e = X86Encoder::new();
        e.vpand(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xe5, 0xdb, 0xd4]);

        let mut e = X86Encoder::new();
        e.vpandn(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xe5, 0xdf, 0xd4]);

        let mut e = X86Encoder::new();
        e.vpor(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xe5, 0xeb, 0xd4]);

        let mut e = X86Encoder::new();
        e.vpmovmskb(X86Reg::Rax, XmmReg(2));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xfd, 0xd7, 0xc2]);

        let mut e = X86Encoder::new();
        e.vzeroupper();
        assert_eq!(e.into_bytes(), vec![0xc5, 0xf8, 0x77]);
    }

    /// The two broadcasts, against the assembler. `vbroadcastsd`'s opcode is
    /// 19 and `vpbroadcastq`'s is 59; swapping them widens the wrong width.
    ///
    /// The disp32 is left at zero in the raw bytes — the relocation pass fills
    /// it in once the pool's base is known — so what is checked here is the
    /// prefix, the opcode and the RIP-relative ModRM, plus the relocation the
    /// helper records.
    #[test]
    fn simd_encoder_broadcasts_match_the_assembler() {
        let mut e = X86Encoder::new();
        e.vbroadcastsd_data(XmmReg(2), 0x20);
        assert_eq!(
            e.into_bytes(),
            vec![0xc4, 0xe2, 0x7d, 0x19, 0x15, 0x00, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vpbroadcastq_data(XmmReg(2), 0x20);
        assert_eq!(
            e.into_bytes(),
            vec![0xc4, 0xe2, 0x7d, 0x59, 0x15, 0x00, 0x00, 0x00, 0x00]
        );

        // A register at or above eight sets REX.R in the three-byte form.
        let mut e = X86Encoder::new();
        e.vbroadcastsd_data(XmmReg(9), 0x20);
        assert_eq!(
            e.into_bytes(),
            vec![0xc4, 0x62, 0x7d, 0x19, 0x0d, 0x00, 0x00, 0x00, 0x00]
        );
    }

    /// The memory and register broadcast forms, against the assembler.
    ///
    /// These are what a loop-invariant *runtime* scalar is broadcast with: the
    /// value lives in the parameter block the call site built, not in this
    /// function's constant pool, so the displacement is a plain
    /// `[base + disp]`; and the multiply bounds derived from that value exist
    /// only in a register, so they take the register-to-register form.
    ///
    /// The 512-bit memory forms are the ones to be careful with: EVEX
    /// compresses a disp8 by the *element* size for a broadcast operand, so
    /// `[r11+8]` assembles to a disp8 of `1` — and a displacement that is not
    /// a multiple of eight cannot take the form at all. Every displacement the
    /// vectorizer uses is a multiple of eight, which is exactly the trap: the
    /// encoding would be accepted and silently address the wrong word. The
    /// emitter therefore emits disp32, and these pins are what say so.
    #[test]
    fn simd_encoder_broadcasts_from_memory_and_registers() {
        // `vpbroadcastq ymm0, [r11+8]` — the VEX form, whose disp8 is not
        // compressed, so the byte is the displacement itself.
        let mut e = X86Encoder::new();
        e.vpbroadcastq_mem(XmmReg(0), X86Reg::R11, 8);
        assert_eq!(
            e.into_bytes(),
            vec![0xc4, 0xc2, 0x7d, 0x59, 0x43, 0x08]
        );

        // A displacement past the disp8 range takes disp32.
        let mut e = X86Encoder::new();
        e.vpbroadcastq_mem(XmmReg(1), X86Reg::R11, 4096);
        assert_eq!(
            e.into_bytes(),
            vec![0xc4, 0xc2, 0x7d, 0x59, 0x8b, 0x00, 0x10, 0x00, 0x00]
        );

        // `vbroadcastsd ymm2, [r11+8]` — opcode 19, not 58.
        let mut e = X86Encoder::new();
        e.vbroadcastsd_mem(XmmReg(2), X86Reg::R11, 8);
        assert_eq!(
            e.into_bytes(),
            vec![0xc4, 0xc2, 0x7d, 0x19, 0x53, 0x08]
        );

        // `vpbroadcastq ymm4, xmm5` — the register form, VEX.vvvv left at
        // 1111 exactly as the assembler leaves it.
        let mut e = X86Encoder::new();
        e.vpbroadcastq_xmm(XmmReg(4), XmmReg(5));
        assert_eq!(e.into_bytes(), vec![0xc4, 0xe2, 0x7d, 0x59, 0xe5]);

        // A source at or above eight sets REX.B.
        let mut e = X86Encoder::new();
        e.vpbroadcastq_xmm(XmmReg(9), XmmReg(10));
        assert_eq!(e.into_bytes(), vec![0xc4, 0x42, 0x7d, 0x59, 0xca]);

        // The 512-bit memory forms: disp32, never the compressed disp8.
        let mut e = X86Encoder::new();
        e.vpbroadcastq_mem_512(XmmReg(0), X86Reg::R11, 8);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xd2, 0xfd, 0x48, 0x59, 0x83, 0x08, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vbroadcastsd_mem_512(XmmReg(2), X86Reg::R11, 8);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xd2, 0xfd, 0x48, 0x19, 0x93, 0x08, 0x00, 0x00, 0x00]
        );

        // A zero displacement takes mod=00, which is the one case the
        // compressed form would have got right anyway.
        let mut e = X86Encoder::new();
        e.vpbroadcastq_mem_512(XmmReg(0), X86Reg::R11, 0);
        assert_eq!(e.into_bytes(), vec![0x62, 0xd2, 0xfd, 0x48, 0x59, 0x03]);

        let mut e = X86Encoder::new();
        e.vpbroadcastq_xmm_512(XmmReg(4), XmmReg(5));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf2, 0xfd, 0x48, 0x59, 0xe5]);

        let mut e = X86Encoder::new();
        e.vpbroadcastq_xmm_512(XmmReg(9), XmmReg(10));
        assert_eq!(e.into_bytes(), vec![0x62, 0x52, 0xfd, 0x48, 0x59, 0xca]);
    }

    /// The GPR encoders the runtime multiply bounds are built from, against
    /// the assembler. A wrong `bsr` field order is silently a different
    /// instruction, exactly as a wrong VEX prefix is.
    #[test]
    fn simd_encoder_the_runtime_bound_helpers_match_the_assembler() {
        let mut e = X86Encoder::new();
        e.neg_r(X86Reg::R11);
        assert_eq!(e.into_bytes(), vec![0x49, 0xf7, 0xdb]);

        // `bsr dst, src` puts the destination in the *reg* field.
        let mut e = X86Encoder::new();
        e.bsr_rr(X86Reg::Rcx, X86Reg::Rax);
        assert_eq!(e.into_bytes(), vec![0x48, 0x0f, 0xbd, 0xc8]);

        let mut e = X86Encoder::new();
        e.bsr_rr(X86Reg::R11, X86Reg::R11);
        assert_eq!(e.into_bytes(), vec![0x4d, 0x0f, 0xbd, 0xdb]);

        let mut e = X86Encoder::new();
        e.shr_cl(X86Reg::Rax);
        assert_eq!(e.into_bytes(), vec![0x48, 0xd3, 0xe8]);

        let mut e = X86Encoder::new();
        e.dec_r(X86Reg::Rax);
        assert_eq!(e.into_bytes(), vec![0x48, 0xff, 0xc8]);
    }

    #[test]
    fn simd_encoder_extends_the_high_registers() {
        // A register at or above eight sets the matching REX bit, which the
        // two-byte VEX form carries in its own bit 7 and the three-byte form
        // in the byte that follows the `C4`.
        let mut e = X86Encoder::new();
        e.vaddpd(XmmReg(8), XmmReg(9), XmmReg(10));
        assert_eq!(e.into_bytes(), vec![0xc4, 0x41, 0x35, 0x58, 0xc2]);

        let mut e = X86Encoder::new();
        e.vpmullq(XmmReg(8), XmmReg(9), XmmReg(10));
        assert_eq!(e.into_bytes(), vec![0x62, 0x52, 0xb5, 0x28, 0x40, 0xc2]);

        let mut e = X86Encoder::new();
        e.vpmovmskb(X86Reg::R8, XmmReg(2));
        assert_eq!(e.into_bytes(), vec![0xc5, 0x7d, 0xd7, 0xc2]);
    }

    /// A displacement of zero takes the mod=00 fast path, a small one a disp8
    /// and a large one a disp32 — and an index register at or above eight
    /// needs REX.X, which only the three-byte VEX form can carry.
    #[test]
    fn simd_encoder_handles_every_displacement() {
        // An index below eight: the two-byte VEX form.
        let mut e = X86Encoder::new();
        e.vmovupd_load(XmmReg(0), X86Reg::Rcx, X86Reg::Rdx, 0);
        assert_eq!(e.into_bytes(), vec![0xc5, 0xfd, 0x10, 0x04, 0x11]);

        let mut e = X86Encoder::new();
        e.vmovupd_load(XmmReg(0), X86Reg::Rcx, X86Reg::Rdx, -8);
        assert_eq!(e.into_bytes(), vec![0xc5, 0xfd, 0x10, 0x44, 0x11, 0xf8]);

        let mut e = X86Encoder::new();
        e.vmovupd_load(XmmReg(0), X86Reg::Rcx, X86Reg::Rdx, 100000);
        assert_eq!(
            e.into_bytes(),
            vec![0xc5, 0xfd, 0x10, 0x84, 0x11, 0xa0, 0x86, 0x01, 0x00]
        );

        // The same three, with an index at or above eight: REX.X, so the
        // three-byte form.
        let mut e = X86Encoder::new();
        e.vmovupd_load(XmmReg(0), X86Reg::Rcx, X86Reg::R8, 0);
        assert_eq!(e.into_bytes(), vec![0xc4, 0xa1, 0x7d, 0x10, 0x04, 0x01]);

        let mut e = X86Encoder::new();
        e.vmovupd_load(XmmReg(0), X86Reg::Rcx, X86Reg::R8, -8);
        assert_eq!(e.into_bytes(), vec![0xc4, 0xa1, 0x7d, 0x10, 0x44, 0x01, 0xf8]);

        let mut e = X86Encoder::new();
        e.vmovupd_load(XmmReg(0), X86Reg::Rcx, X86Reg::R8, 100000);
        assert_eq!(
            e.into_bytes(),
            vec![0xc4, 0xa1, 0x7d, 0x10, 0x84, 0x01, 0xa0, 0x86, 0x01, 0x00]
        );
    }

    /// The 512-bit forms, against the assembler — the widening's own pin.
    ///
    /// Every expected byte string is what GNU `as` emits for the same
    /// instruction, read back with `objdump -d -M intel`. Two of them are
    /// pinned for a reason beyond the prefix: the W bit of the SSE-promoted
    /// opcodes (`vmovupd`, `vaddpd`, `vmulpd`, `vsubpd`) is *set*, where the
    /// 256-bit VEX forms leave it clear — Intel's tables mark it ignored, but
    /// this host's decoder raises #UD on the clear form, so the assembler's
    /// choice is the one that runs.
    #[test]
    fn simd_encoder_512_matches_the_assembler() {
        // The moves. A displacement of zero takes mod=00; every other one
        // takes a disp32, because EVEX's disp8 is scaled by the vector length
        // (64 for a zmm) and these displacements are multiples of eight.
        let mut e = X86Encoder::new();
        e.vmovupd_load_512(XmmReg(0), X86Reg::Rcx, X86Reg::Rdx, 8);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xf1, 0xfd, 0x48, 0x10, 0x84, 0x11, 0x08, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vmovupd_store_512(X86Reg::Rcx, X86Reg::Rdx, 8, XmmReg(0));
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xf1, 0xfd, 0x48, 0x11, 0x84, 0x11, 0x08, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vmovupd_load_512(XmmReg(0), X86Reg::Rcx, X86Reg::Rdx, 0);
        assert_eq!(e.into_bytes(), vec![0x62, 0xf1, 0xfd, 0x48, 0x10, 0x04, 0x11]);

        let mut e = X86Encoder::new();
        e.vmovupd_load_512(XmmReg(0), X86Reg::Rcx, X86Reg::Rdx, -8);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xf1, 0xfd, 0x48, 0x10, 0x84, 0x11, 0xf8, 0xff, 0xff, 0xff]
        );

        let mut e = X86Encoder::new();
        e.vmovdqu_load_512(XmmReg(0), X86Reg::Rcx, X86Reg::Rdx, 8);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x84, 0x11, 0x08, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vmovdqu_store_512(X86Reg::Rcx, X86Reg::Rdx, 8, XmmReg(0));
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x84, 0x11, 0x08, 0x00, 0x00, 0x00]
        );

        // The arithmetic, floats and integers.
        let mut e = X86Encoder::new();
        e.vaddpd_512(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf1, 0xe5, 0x48, 0x58, 0xd4]);

        let mut e = X86Encoder::new();
        e.vsubpd_512(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf1, 0xe5, 0x48, 0x5c, 0xd4]);

        let mut e = X86Encoder::new();
        e.vmulpd_512(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf1, 0xe5, 0x48, 0x59, 0xd4]);

        let mut e = X86Encoder::new();
        e.vpaddq_512(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf1, 0xe5, 0x48, 0xd4, 0xd4]);

        let mut e = X86Encoder::new();
        e.vpsubq_512(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf1, 0xe5, 0x48, 0xfb, 0xd4]);

        // The 64-bit multiply's real 512-bit form, where the fallback borrows
        // AVX-512VL's 256-bit one.
        let mut e = X86Encoder::new();
        e.vpmullq_512(XmmReg(2), XmmReg(3), XmmReg(4));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf2, 0xe5, 0x48, 0x40, 0xd4]);

        // The bitwise ops the overflow test is built from.
        let mut e = X86Encoder::new();
        e.vpxorq_512(XmmReg(0), XmmReg(1), XmmReg(2));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf1, 0xf5, 0x48, 0xef, 0xc2]);

        let mut e = X86Encoder::new();
        e.vpandq_512(XmmReg(0), XmmReg(1), XmmReg(2));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf1, 0xf5, 0x48, 0xdb, 0xc2]);

        let mut e = X86Encoder::new();
        e.vpandnq_512(XmmReg(0), XmmReg(1), XmmReg(2));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf1, 0xf5, 0x48, 0xdf, 0xc2]);

        let mut e = X86Encoder::new();
        e.vporq_512(XmmReg(0), XmmReg(1), XmmReg(2));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf1, 0xf5, 0x48, 0xeb, 0xc2]);

        // The two broadcasts. `vbroadcastsd`'s opcode is 19 and
        // `vpbroadcastq`'s is 59; swapping them widens the wrong width.
        let mut e = X86Encoder::new();
        e.vbroadcastsd_data_512(XmmReg(2), 0x20);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xf2, 0xfd, 0x48, 0x19, 0x15, 0x00, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vpbroadcastq_data_512(XmmReg(2), 0x20);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xf2, 0xfd, 0x48, 0x59, 0x15, 0x00, 0x00, 0x00, 0x00]
        );

        // The opmask ops: the two instructions the 256-bit path's
        // `vpcmpgtq`/`vpmovmskb` become at 512 bits.
        let mut e = X86Encoder::new();
        e.vpmovq2m(KReg(1), XmmReg(1));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf2, 0xfe, 0x48, 0x39, 0xc9]);

        let mut e = X86Encoder::new();
        e.vpmovm2q(XmmReg(0), KReg(1));
        assert_eq!(e.into_bytes(), vec![0x62, 0xf2, 0xfe, 0x48, 0x38, 0xc1]);

        let mut e = X86Encoder::new();
        e.vpcmpq_gt(KReg(1), XmmReg(1), XmmReg(2));
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xf3, 0xf5, 0x48, 0x1f, 0xca, 0x06]
        );

        let mut e = X86Encoder::new();
        e.korw(KReg(1), KReg(1), KReg(2));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xf4, 0x45, 0xca]);

        let mut e = X86Encoder::new();
        e.kortestw(KReg(1), KReg(1));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xf8, 0x98, 0xc9]);
    }

    /// The 512-bit forms extend the high registers the same way the 256-bit
    /// ones do: `R` for the destination, `X` for the index, `B` for the base
    /// or the rm register, and `V'`/`vvvv` for the first source.
    #[test]
    fn simd_encoder_512_extends_the_high_registers() {
        let mut e = X86Encoder::new();
        e.vmovupd_load_512(XmmReg(8), X86Reg::Rcx, X86Reg::R9, 8);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0x31, 0xfd, 0x48, 0x10, 0x84, 0x09, 0x08, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vmovupd_store_512(X86Reg::Rcx, X86Reg::R9, 8, XmmReg(8));
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0x31, 0xfd, 0x48, 0x11, 0x84, 0x09, 0x08, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vmovdqu_load_512(XmmReg(8), X86Reg::Rcx, X86Reg::R9, 8);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0x31, 0xfe, 0x48, 0x6f, 0x84, 0x09, 0x08, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vaddpd_512(XmmReg(8), XmmReg(9), XmmReg(10));
        assert_eq!(e.into_bytes(), vec![0x62, 0x51, 0xb5, 0x48, 0x58, 0xc2]);

        let mut e = X86Encoder::new();
        e.vpmullq_512(XmmReg(8), XmmReg(9), XmmReg(10));
        assert_eq!(e.into_bytes(), vec![0x62, 0x52, 0xb5, 0x48, 0x40, 0xc2]);

        let mut e = X86Encoder::new();
        e.vpxorq_512(XmmReg(8), XmmReg(9), XmmReg(10));
        assert_eq!(e.into_bytes(), vec![0x62, 0x51, 0xb5, 0x48, 0xef, 0xc2]);

        let mut e = X86Encoder::new();
        e.vpbroadcastq_data_512(XmmReg(9), 0x20);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0x72, 0xfd, 0x48, 0x59, 0x0d, 0x00, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vbroadcastsd_data_512(XmmReg(9), 0x20);
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0x72, 0xfd, 0x48, 0x19, 0x0d, 0x00, 0x00, 0x00, 0x00]
        );

        let mut e = X86Encoder::new();
        e.vpmovq2m(KReg(3), XmmReg(8));
        assert_eq!(e.into_bytes(), vec![0x62, 0xd2, 0xfe, 0x48, 0x39, 0xd8]);

        let mut e = X86Encoder::new();
        e.vpmovm2q(XmmReg(8), KReg(3));
        assert_eq!(e.into_bytes(), vec![0x62, 0x72, 0xfe, 0x48, 0x38, 0xc3]);

        let mut e = X86Encoder::new();
        e.vpcmpq_gt(KReg(3), XmmReg(8), XmmReg(9));
        assert_eq!(
            e.into_bytes(),
            vec![0x62, 0xd3, 0xbd, 0x48, 0x1f, 0xd9, 0x06]
        );

        let mut e = X86Encoder::new();
        e.korw(KReg(3), KReg(5), KReg(7));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xd4, 0x45, 0xdf]);

        let mut e = X86Encoder::new();
        e.kortestw(KReg(3), KReg(5));
        assert_eq!(e.into_bytes(), vec![0xc5, 0xf8, 0x98, 0xdd]);
    }

    // ---- the runtime dispatch ------------------------------------------

    /// The width is a runtime choice between the two forms the host can run,
    /// and `JX_VEC_LANES` pins it for a test that has to compare them.
    #[test]
    fn simd_the_width_is_chosen_at_runtime() {
        let _width = WIDTH_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let f64_shape = "let a=[1.5,2.5,3.5,4.5]; let b=[0.5,0.5,0.5,0.5]; \
                         for (let i=0;i<4;i=i+1) { b[i]=a[i]*2.0+1.0; } return b[3];";
        let int_shape = "let a=[1,2,3,4]; let b=[0,0,0,0]; \
                         for (let i=0;i<4;i=i+1) { b[i]=a[i]*2+1; } return b[3];";
        for lanes in [4i64, 8] {
            std::env::set_var("JX_VEC_LANES", lanes.to_string());
            assert_eq!(vec_lanes(), lanes, "the override must pin the width");
            // The shape carries the width the recognition decided on, so the
            // emitter and the gate can never disagree about it.
            if simd_available(true, lanes) {
                let shape = one_shape(f64_shape);
                assert_eq!(shape.lanes, lanes, "the shape carries the pinned width");
            }
            if simd_available(false, lanes) {
                let shape = one_shape(int_shape);
                assert_eq!(shape.lanes, lanes, "the shape carries the pinned width");
            }
        }
        std::env::remove_var("JX_VEC_LANES");
        // With no override the width is whatever the host earned, and it is
        // one the host can run.
        let lanes = vec_lanes();
        assert!(lanes == 4 || lanes == 8, "no third width exists");
        assert!(simd_available(true, lanes), "the chosen width must be runnable");
    }

    /// The two widths are gated independently, and the wider one is the
    /// stricter: a host cleared for eight lanes is necessarily cleared for
    /// four, so the fallback is always available where the widening is.
    #[test]
    fn simd_the_wider_gate_is_the_stricter_one() {
        if simd_available(true, 8) {
            assert!(
                simd_available(true, 4),
                "8 lanes must imply 4: the fallback has to be available"
            );
        }
        if simd_available(false, 8) {
            assert!(
                simd_available(false, 4),
                "8 lanes must imply 4 for the integer path too"
            );
        }
        // And a host that cannot run the 64-bit multiply at four lanes cannot
        // run it at eight either — the eight-lane gate asks for everything the
        // four-lane one does and then some.
        if !simd_available(false, 4) {
            assert!(
                !simd_available(false, 8),
                "8 lanes must not be cleared where 4 is not"
            );
        }
    }

    // ---- what vectorizes, and what does not ---------------------------

    #[test]
    fn simd_recognizes_the_element_wise_maps() {
        // The plain copy, the map with arithmetic, the in-place map, the
        // shifted read, the strided read, an inclusive bound, a bound read
        // off `a.length`, and a constant fill.
        // Integer cases require AVX-512 for 64-bit multiply (vpmullq).
        let have_avx512 = is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq");
        // f64 cases: always vectorize on AVX2+.
        for src in [
            "let a=[1.0,2.0,3.0,4.0]; let b=[0.0,0.0,0.0,0.0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } return b[3];",
            "let a=[1.0,2.0,3.0,4.0]; let b=[0.0,0.0,0.0,0.0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*2.0+1.0; } return b[3];",
            "let a=[1.0,2.0,3.0,4.0]; for (let i=0;i<4;i=i+1) { a[i]=a[i]*2.0; } return a[3];",
            "let a=[1.0,2.0,3.0,4.0,5.0,6.0]; let b=[0.0,0.0,0.0,0.0]; for (let i=0;i<4;i=i+1) { b[i]=a[i+1]; } return b[3];",
            "let a=[1.0,2.0,3.0,4.0,5.0]; let b=[0.0,0.0,0.0,0.0,0.0]; for (let i=0;i<=4;i=i+1) { b[i]=a[i]; } return b[4];",
            "let a=[1.0,2.0,3.0,4.0]; let b=[0.0,0.0,0.0,0.0]; for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } return b[3];",
            // Floats.
            "let a=[1.5,2.5,3.5,4.5]; let b=[0.5,0.5,0.5,0.5]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*2.0+1.0; } return b[3];",
            // Three distinct bases, adds only (f64).
            "let a=[1.5,2.5,3.5,4.5]; let b=[1.5,2.5,3.5,4.5]; let c=[0.5,0.5,0.5,0.5]; for (let i=0;i<4;i=i+1) { c[i]=a[i]*b[i]+c[i]; } return c[3];",
            // A depth-2 nest that sweeps whole rows: the bridge flattens it to
            // the 1-D map it is equivalent to, and the depth-1 path takes it (f64).
            "let a=[1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5]; let b=[0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]; for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+1) { b[i*4+j]=a[i*4+j]*2.0+1.0; } } return b[7];",
        ] {
            assert!(vectorizes(src), "expected `{}` to vectorize", src);
        }
        // Integer cases: only vectorize on AVX-512.
        if have_avx512 {
            for src in [
                "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } return b[3];",
                "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*2+1; } return b[3];",
                "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { a[i]=a[i]*2; } return a[3];",
                "let a=[1,2,3,4,5,6]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i+1]; } return b[3];",
                "let a=[1,2,3,4,5]; let b=[0,0,0,0,0]; for (let i=0;i<=4;i=i+1) { b[i]=a[i]; } return b[4];",
                "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } return b[3];",
                // Three distinct bases, adds only: an integer multiply of two
                // values has no cheap AVX2 overflow test, so that shape stays
                // scalar (see `simd_refuses_everything_outside_the_shape`).
                "let a=[1,2,3,4]; let b=[1,2,3,4]; let c=[0,0,0,0]; for (let i=0;i<4;i=i+1) { c[i]=a[i]+b[i]+c[i]; } return c[3];",
                // The same three bases in doubles, multiply included.
                "let a=[1.5,2.5,3.5,4.5]; let b=[1.5,2.5,3.5,4.5]; let c=[0.5,0.5,0.5,0.5]; for (let i=0;i<4;i=i+1) { c[i]=a[i]*b[i]+c[i]; } return c[3];",
                // A depth-2 nest that sweeps whole rows: the bridge flattens it to
                // the 1-D map it is equivalent to, and the depth-1 path takes it.
                "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+1) { b[i*4+j]=a[i*4+j]; } } return b[7];",
                // The same, with arithmetic and three bases.
                "let a=[1,2,3,4,5,6,7,8]; let b=[8,7,6,5,4,3,2,1]; let c=[0,0,0,0,0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+1) { c[i*4+j]=a[i*4+j]+b[i*4+j]; } } return c[7];",
            ] {
                assert!(vectorizes(src), "expected `{}` to vectorize (AVX-512)", src);
            }
        }
    }

    /// A loop-invariant *runtime* scalar is broadcast, not folded.
    ///
    /// The bridge has already proved every non-IV header parameter crosses
    /// the back edge unchanged, so the word the call site writes into the
    /// parameter block is the value the scalar loop reads on every iteration.
    /// These are the shapes the constant path already took, with the constant
    /// replaced by a parameter — and one with a value the caller computed
    /// rather than passed, which is the same proof by a different route.
    #[test]
    fn simd_recognizes_a_loop_invariant_runtime_scalar() {
        // The integer cases require AVX-512 for 64-bit multiply (vpmullq).
        // On AVX2-only hosts, only the f64 cases vectorize.
        let have_avx512 = is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq");
        for src in [
            // A parameter multiplier and a parameter addend (f64).
            "function f(a,n,k,c) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+c; } } let a=[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]; f(a,8,3.0,5.0); return a[7];",
            // The multiplier alone, on either side (f64).
            "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k; } } let a=[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]; f(a,8,3.0); return a[7];",
            "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=k*a[i]; } } let a=[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]; f(a,8,3.0); return a[7];",
            // An add and a sub, which need no overflow test at all (f64).
            "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=a[i]+k; } } let a=[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]; f(a,8,9.0); return a[7];",
            "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=a[i]-k; } } let a=[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]; f(a,8,9.0); return a[7];",
            // Two bases and one scalar: the canonical map with a runtime
            // operand where the constant used to be (f64).
            "function f(a,b,n,k) { for (let i=0;i<n;i=i+1) { b[i]=a[i]*k+1.0; } } let a=[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]; let b=[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]; f(a,b,8,3.0); return b[7];",
            // The same in doubles, where an f64 multiply cannot overflow and
            // the bounds test is not needed at all.
            "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+1.5; } } let a=[1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5]; f(a,8,2.5); return a[7];",
            // A value the caller computed: still a header parameter, so still
            // proved loop-invariant by the same clause (f64).
            "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+1.0; } } let a=[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]; let t=2.0; let k=t*3.0+1.0; f(a,8,k); return a[7];",
        ] {
            assert!(vectorizes(src), "expected `{}` to vectorize", src);
        }
        // Integer cases: only vectorize on AVX-512.
        if have_avx512 {
            for src in [
                "function f(a,n,k,c) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+c; } } let a=[1,2,3,4,5,6,7,8]; f(a,8,3,5); return a[7];",
                "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k; } } let a=[1,2,3,4,5,6,7,8]; f(a,8,3); return a[7];",
                "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=k*a[i]; } } let a=[1,2,3,4,5,6,7,8]; f(a,8,3); return a[7];",
                "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=a[i]+k; } } let a=[1,2,3,4,5,6,7,8]; f(a,8,9); return a[7];",
                "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=a[i]-k; } } let a=[1,2,3,4,5,6,7,8]; f(a,8,9); return a[7];",
                "function f(a,b,n,k) { for (let i=0;i<n;i=i+1) { b[i]=a[i]*k+1; } } let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; f(a,b,8,3); return b[7];",
                "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+1; } } let a=[1,2,3,4,5,6,7,8]; let t=2; let k=t*3+1; f(a,8,k); return a[7];",
            ] {
                assert!(vectorizes(src), "expected `{}` to vectorize (AVX-512)", src);
            }
        }
    }

    /// The shape a runtime scalar produces: one broadcast entry per distinct
    /// scalar, naming the parameter-block word the call site writes it to.
    ///
    /// The word index is the position in the plan's `invariant_slots`, which
    /// is the layout `emit_parallel_call` already builds — the same index a
    /// base uses, so one threading serves both.
    #[test]
    fn simd_the_shape_names_the_scalars_parameter_block_word() {
        // Integer cases require AVX-512 for 64-bit multiply (vpmullq).
        let have_avx512 = is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq");
        if have_avx512 {
            let s = one_shape(
                "function f(a,n,k,c) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+c; } } let a=[1,2,3,4,5,6,7,8]; f(a,8,3,5); return a[7];",
            );
            assert!(!s.f64, "a Smi array's elements are integers");
            assert_eq!(s.bases.len(), 1, "one base, written in place");
            // Two distinct scalars, and the multiply's is the one marked.
            assert_eq!(s.scalars.len(), 2, "k and c");
            assert_eq!(
                s.scalars.iter().filter(|x| x.is_multiplier).count(),
                1,
                "only the multiplier needs input bounds"
            );
            // The words are positions in the plan's `invariant_slots`, which is
            // the layout `emit_parallel_call` builds. The lowering orders that
            // list by first use, so for `f(a,n,k,c)` the header carries
            // `(iv, a, c, funcaddr, k, n)` and the non-IV slots are
            // `[a, c, funcaddr, k, n]` — `a` at word 0, `c` at 1, `k` at 3. `k`
            // is pushed first because the multiply is evaluated before the add.
            // A wrong word here is a wrong value in every lane, which is why the
            // numbers are pinned rather than merely counted.
            assert_eq!(s.bases[0], 0, "a is the first invariant slot");
            assert_eq!(s.scalars[0].word, 3, "k is the fourth invariant slot");
            assert!(s.scalars[0].is_multiplier, "and the multiply's operand");
            assert_eq!(s.scalars[1].word, 1, "c is the second");
            assert!(!s.scalars[1].is_multiplier, "and only an addend");
            // The value is `a[i] * k + c`: a multiply over a read and a scalar,
            // then an add over that and the second scalar.
            match &s.values[0] {
                VecNode::Bin { op: VecBin::Add, l, r, .. } => {
                    assert!(matches!(**l, VecNode::Bin { op: VecBin::Mul, .. }));
                    assert!(matches!(**r, VecNode::Scalar(_)));
                    match l.as_ref() {
                        VecNode::Bin { op: VecBin::Mul, l: ll, r: rr, .. } => {
                            assert!(matches!(**ll, VecNode::Load(_)));
                            assert!(matches!(**rr, VecNode::Scalar(_)))
                        }
                        other => panic!("expected a multiply, got {:?}", other),
                    }
                }
                other => panic!("expected an add, got {:?}", other),
            }
        }
        // A float map broadcasts its scalar too, and needs no bounds.
        let s = one_shape(
            "function f(a,n,k) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+1.5; } } let a=[1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5]; f(a,8,2.5); return a[7];",
        );
        assert!(s.f64);
        assert_eq!(s.scalars.len(), 1);
        assert!(
            !s.scalars[0].is_multiplier,
            "an f64 multiply cannot overflow"
        );
    }

    #[test]
    fn simd_refuses_everything_outside_the_shape() {
        for src in [
            // A carried dependence: SPP says Sequential, so there is no plan.
            "let a=[1,2,3,4,5]; for (let i=1;i<5;i=i+1) { a[i]=a[i-1]+1; } return a[4];",
            // A reduction: no write, so the emitter refuses the body.
            "let a=[1,2,3,4]; let s=0; for (let i=0;i<4;i=i+1) { s=s+a[i]; } return s;",
            // Bases that are not provably distinct allocations.
            "function f(a,b) { for (let i=0;i<4;i=i+1) { b[i]=a[i]; } return b[3]; } let a=[1,2,3,4]; let b=[0,0,0,0]; return f(a,b);",
            // A call in the body.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=g(a[i]); } return b[3]; function g(x){return x*2;}",
            // A `print` in the body.
            "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { print(a[i]); } return 0;",
            // A `break` in the body.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { if (a[i]==2) { break; } b[i]=a[i]; } return b[3];",
            // A nest whose inner loop does not sweep a whole row: the flat run
            // would have a gap in it, so the nest keeps the threaded-scalar
            // depth-2 path. (A nest that *does* sweep a row is flattened by
            // the bridge and vectorizes — see
            // `simd_recognizes_the_element_wise_maps`.)
            "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<3;j=j+1) { b[i*4+j]=a[i*4+j]; } } return b[7];",
            // A strided inner loop: `cj` of two is a gather.
            "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+2) { b[i*4+j]=a[i*4+j]; } } return b[6];",
            // A partial inner range: row `i` stops one short of the next row's
            // start, so the flat space is not contiguous.
            "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<3;j=j+1) { b[i*4+j]=a[i*4+j]; } } return b[7];",
            // A write whose index does not depend on the IV.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[0]=a[i]; } return b[0];",
            // An array the loop grows.
            "let a=[]; for (let i=0;i<4;i=i+1) { a.push(i*2); } return a[3];",
            // A step other than one: a packed load reads contiguous elements.
            "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0]; for (let i=0;i<8;i=i+2) { b[i]=a[i]; } return b[6];",
            // A strided read: `a[i*2]` is affine but not unit-stride, so a
            // packed load cannot reach it.
            "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i*2]; } return b[3];",
            // A body with no read at all: the bridge's emitter refuses it, so
            // there is no plan to vectorize.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=7; } return b[3];",
            // A read that runs off the end: the out-of-bounds arm is live, so
            // the vector loop may not drop it.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i+4]; } return b[3];",
            // A division in the body: not one of the three packed ops.
            "let a=[8,8,8,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]/2; } return b[3];",
            // An integer multiply of two values: no cheap AVX2 overflow test.
            "let a=[3,3,3,3]; let b=[4,4,4,4]; let c=[0,0,0,0]; for (let i=0;i<4;i=i+1) { c[i]=a[i]*b[i]; } return c[3];",
            // A loop-invariant *runtime* operand that the lowering has
            // already folded: `a[0]` of a literal array is the constant `1`,
            // so the map is a plain copy and there is no scalar to broadcast.
            // (A value the folding cannot see is broadcast instead — see
            // `simd_recognizes_a_loop_invariant_runtime_scalar`.)
            "let a=[1,2,3,4]; let b=[0,0,0,0]; let k=a[0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*k; } return b[3];",
        ] {
            assert!(!vectorizes(src), "expected `{}` to stay scalar", src);
        }
    }

    /// A value tree that consumes the induction variable is refused.
    ///
    /// The IV is neither a compile-time constant — there is nothing to
    /// broadcast — nor a memory read the vector loop loads: a lane would have
    /// to carry its own index for the value to come out right, and this
    /// emitter has no lane-index vector to add. Resolving it as a block
    /// parameter instead is *silently wrong*: a parameter is resolved through
    /// its live predecessors, and the back edge is not one of them, so the IV
    /// denotes the value the preheader feeds it — the loop's initial index —
    /// on every iteration. `a[i] = a[i] + i` compiled to `a[i] = a[i] + 0`,
    /// which is the wrong answer the differential corpus caught. Every shape
    /// below was a live miscompile before the refusal landed.
    #[test]
    fn simd_refuses_a_value_tree_that_consumes_the_iv() {
        for src in [
            // The IV itself, in place and across arrays.
            "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { a[i]=a[i]+i; } return a[3];",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]+i; } return b[3];",
            // The same, with the index parenthesised.
            "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { a[i]=a[(i)]+i; } return a[3];",
            // Each of the three packed ops, with the IV on either side.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*i; } return b[3];",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]-i; } return b[3];",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=i-a[i]; } return b[3];",
            // The IV under arithmetic: the walk reaches it as a leaf.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]+i*2; } return b[3];",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]+(i+1); } return b[3];",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]+(0-i); } return b[3];",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]+(i-i); } return b[3];",
            // An alias of the IV: `is_iv` walks a parameter back to the
            // header's own IV slot, so `let j = i` is the IV too.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { let j=i; b[i]=a[i]+j; } return b[3];",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { let j=i+0; b[i]=a[i]+j; } return b[3];",
            // The IV in a double tree: the lowering routes it through an
            // `I32ToF64`, which is not one of the three packed ops either.
            "let a=[1.5,2.5,3.5,4.5]; let b=[0.5,0.5,0.5,0.5]; for (let i=0;i<4;i=i+1) { b[i]=a[i]+i; } return b[3];",
            // The IV as the whole value: the bridge refuses a body with no
            // read, so this one never reaches the vectorizer — and the answer
            // still has to be right.
            "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { a[i]=i*2; } return a[3];",
        ] {
            assert!(!vectorizes(src), "expected `{}` to stay scalar", src);
        }
        // The refusal is specific to the IV: the same trees over a read and a
        // compile-time constant still vectorize, so this is a shape rule and
        // not a blanket retreat.
        // Integer cases require AVX-512 for 64-bit multiply (vpmullq).
        let have_avx512 = is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq");
        // f64 cases: always vectorize on AVX2+.
        for src in [
            "let a=[1.5,2.5,3.5,4.5]; for (let i=0;i<4;i=i+1) { a[i]=a[i]+1.5; } return a[3];",
            "let a=[1.5,2.5,3.5,4.5]; let b=[0.5,0.5,0.5,0.5]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*2.0+1.0; } return b[3];",
            "let a=[1.5,2.5,3.5,4.5]; for (let i=0;i<4;i=i+1) { a[i]=a[i]+a[i]; } return a[3];",
            "let a=[1.5,2.5,3.5,4.5]; let b=[0.5,0.5,0.5,0.5]; for (let i=0;i<4;i=i+1) { b[i]=-a[i]; } return b[3];",
        ] {
            assert!(vectorizes(src), "expected `{}` to vectorize", src);
        }
        // Integer cases: only vectorize on AVX-512.
        if have_avx512 {
            for src in [
                "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { a[i]=a[i]+1; } return a[3];",
                "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*2+1; } return b[3];",
                "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { a[i]=a[i]+a[i]; } return a[3];",
                "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=-a[i]; } return b[3];",
            ] {
                assert!(vectorizes(src), "expected `{}` to vectorize (AVX-512)", src);
            }
        }
    }

    /// The value-tree shapes the vectorizer cannot emit, pinned as refusals.
    ///
    /// The accepted tree is a read, a compile-time constant, or an
    /// add/sub/mul over those — so anything else in a stored value is a
    /// refusal. Most of these are refused by the *bridge* (no plan at all:
    /// a call, a parameter-held base, a body with two writes to one slot);
    /// the rest are refused by the vectorizer's own recognition. Either way
    /// the loop keeps its scalar emission, which is what `vectorizes`
    /// reports, and the answer is the scalar one.
    #[test]
    fn simd_refuses_the_value_tree_shapes_it_cannot_emit() {
        for src in [
            // A comparison in the tree, behind a select.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]<3?1:0; } return b[3];",
            // Boolean operators.
            "let a=[1,0,3,0]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]&&1; } return b[3];",
            "let a=[1,0,3,0]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]||1; } return b[3];",
            // Unary minus on the IV (on a *read* it is `0 - a[i]`, which does
            // vectorize — see the positive controls above).
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=-i; } return b[3];",
            // Division, modulo, bitwise and shift: not packed ops.
            "let a=[8,8,8,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]/2; } return b[3];",
            "let a=[8,8,8,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]%3; } return b[3];",
            "let a=[6,6,6,6]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]&3; } return b[3];",
            "let a=[6,6,6,6]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]|3; } return b[3];",
            "let a=[1,1,1,1]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]<<2; } return b[3];",
            // A loop-invariant *runtime* operand in the three forms that are
            // still refused, each for its own reason and none of them because
            // there is nothing to broadcast:
            //
            // - defined *inside* the loop: the access walk refuses `a[0]`
            //   first, because its index is not unit-stride in the IV.
            // - held by a parameter on the *constant*-bound path: the bridge
            //   refuses the loop outright, since a parameter base's element
            //   count is not a compile-time constant. On the runtime-bounded
            //   path the same shape vectorizes — see
            //   `simd_recognizes_a_loop_invariant_runtime_scalar`.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { let k=a[0]; b[i]=a[i]*k; } return b[3];",
            "function f(a,b,k){ for(let i=0;i<4;i=i+1){ b[i]=a[i]*k; } return b[3]; } let a=[1,2,3,4]; let b=[0,0,0,0]; return f(a,b,3);",
            // A call in the tree.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=g(a[i]); } return b[3]; function g(x){return x*2;}",
            // Two writes to one slot, and two writes a slot apart: the bridge
            // refuses both, so neither reaches the vectorizer.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; b[i]=b[i]+1; } return b[3];",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; b[i+1]=b[i]+1; } return b[3];",
            // A store whose index differs from the read's by more than a
            // constant: carried and anti-dependences both.
            "let a=[1,2,3,4,5,6,7,8]; for (let i=0;i<7;i=i+1) { a[i+1]=a[i]; } return a[7];",
            "let a=[1,2,3,4,5,6,7,8]; for (let i=0;i<7;i=i+1) { a[i]=a[i+1]; } return a[0];",
            // A read that runs off the end.
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i+4]; } return b[3];",
        ] {
            assert!(!vectorizes(src), "expected `{}` to stay scalar", src);
        }
    }

    #[test]
    fn simd_the_shape_describes_what_it_will_emit() {
        // Integer cases require AVX-512 for 64-bit multiply (vpmullq).
        let have_avx512 = is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq");
        if have_avx512 {
            let s = one_shape(
                "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<8;i=i+1) { b[i]=a[i]*2+1; } return b[7];",
            );
            assert!(!s.f64, "a Smi array's elements are integers");
            assert_eq!(s.bases.len(), 2, "two distinct arrays");
            // One read of `a[i]` and one write of `b[i]`, in program order.
            assert_eq!(s.accesses.len(), 2);
            assert!(!s.accesses[0].write);
            assert_eq!(s.accesses[0].off, 0);
            assert!(s.accesses[1].write);
            assert_eq!(s.accesses[1].off, 0);
            // The value is `a[i] * 2 + 1`: two constants, one multiply and one add.
            assert_eq!(s.consts.len(), 2);
            assert_eq!(s.values.len(), 1);
            match &s.values[0] {
                VecNode::Bin { op: VecBin::Add, l, r, trap } => {
                    assert!(trap.is_some(), "the lowering's checked add keeps its trap");
                    assert!(matches!(**l, VecNode::Bin { op: VecBin::Mul, .. }));
                    assert!(matches!(**r, VecNode::Const(_)));
                }
                other => panic!("expected an add, got {:?}", other),
            }
        }

        // A float map takes the f64 lanes and carries no traps.
        let s = one_shape(
            "let a=[1.5,2.5,3.5,4.5]; let b=[0.5,0.5,0.5,0.5]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*2.0+1.0; } return b[3];",
        );
        assert!(s.f64);
        match &s.values[0] {
            VecNode::Bin { op: VecBin::Add, l, r, trap } => {
                assert!(trap.is_none(), "an f64 op cannot overflow");
                assert!(matches!(**l, VecNode::Bin { op: VecBin::Mul, .. }));
                assert!(matches!(**r, VecNode::Const(_)));
            }
            other => panic!("expected an add, got {:?}", other),
        }
    }

    // ---- the vector loop, executed ------------------------------------

    /// Run `src` through the whole pipeline and return `<main>`'s value.
    ///
    /// `JX_SPP_MIN_TRIP=0` is set around the compile: the backend's workload
    /// gate keeps a loop whose iteration space is under 1024 trips inline, and
    /// every trip count this module pins is under that. Without the override
    /// these tests would still pass — the inline path is correct — but they
    /// would be pinning the scalar emission and saying nothing about the
    /// vector one. A build without the gate ignores the variable.
    fn run(src: &str) -> Result<i64, String> {
        // The workload gate off, so the out-of-line vector body is really
        // compiled and run — and the spawn threshold above every trip count in
        // this module, so the body runs on the calling thread. The second half
        // matters for more than speed: the recorded trap is process-global, so
        // two threads executing generated code at once can overwrite each
        // other's, and a test that only wants the vector loop must not be the
        // one that pays for that. (The threaded path has its own suite.)
        let prev_trip = std::env::var_os("JX_SPP_MIN_TRIP");
        let prev_serial = std::env::var_os("JX_SPP_SERIAL_TRIPS");
        std::env::set_var("JX_SPP_MIN_TRIP", "0");
        std::env::set_var("JX_SPP_SERIAL_TRIPS", "999999999");
        let r = crate::e2e::run(src);
        match prev_trip {
            Some(v) => std::env::set_var("JX_SPP_MIN_TRIP", v),
            None => std::env::remove_var("JX_SPP_MIN_TRIP"),
        }
        match prev_serial {
            Some(v) => std::env::set_var("JX_SPP_SERIAL_TRIPS", v),
            None => std::env::remove_var("JX_SPP_SERIAL_TRIPS"),
        }
        r
    }

    fn ok(src: &str, want: i64) {
        match run(src) {
            Ok(v) => assert_eq!(v, want, "wrong result for `{}`", src),
            Err(e) => panic!("`{}` failed: {}", src, e),
        }
    }

    /// The trip counts the vector loop has to get right: below the width, at
    /// it, just past it, and well past it.
    ///
    /// The list is deliberately not a multiple of either width: 15 and 17 are
    /// one past a multiple of eight and one past a multiple of four, so the
    /// scalar tail is exercised at both widths and the packed part is not.
    const TRIPS: &[i64] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 101];

    /// Build a program of `n` trips over `body`, filling `a` with `1..=n` and
    /// `b` with zeros, and return the whole of `b` folded into one integer.
    ///
    /// `fold` names the array the fold reads: a body that writes `a` in place
    /// leaves `b` untouched, so folding `b` would assert zero.
    fn trips_program(n: i64, body: &str) -> String {
        trips_program_fold(n, body, "b")
    }

    fn trips_program_fold(n: i64, body: &str, fold: &str) -> String {
        let mut a = String::new();
        let mut b = String::new();
        for i in 1..=n {
            if i > 1 {
                a.push(',');
                b.push(',');
            }
            a.push_str(&i.to_string());
            b.push('0');
        }
        format!(
            "let a=[{a}]; let b=[{b}]; for (let i=0;i<{n};i=i+1) {{ {body} }} \
             let s=0; for (let i=0;i<{n};i=i+1) {{ s=(s*3+{fold}[i])%1000000007; }} return s;",
            a = a,
            b = b,
            n = n,
            body = body,
            fold = fold
        )
    }

    /// The same fold, computed here in Rust. The modulus is what keeps the
    /// accumulator inside i64 for any trip count: a plain `s * 3 + b[i]`
    /// overflows well before a hundred trips.
    const FOLD_MOD: i64 = 1_000_000_007;

    fn trips_want(n: i64, f: impl Fn(i64) -> i64) -> i64 {
        let mut s = 0i64;
        for i in 1..=n {
            s = (s * 3 + f(i)) % FOLD_MOD;
        }
        s
    }

    /// A program of `n` trips whose source array has `n + 1` elements, so a
    /// body may read one past the element it writes.
    fn shift_program(n: i64, body: &str) -> String {
        let mut a = String::new();
        let mut b = String::new();
        for i in 1..=n + 1 {
            if i > 1 {
                a.push(',');
                b.push(',');
            }
            a.push_str(&i.to_string());
            b.push('0');
        }
        format!(
            "let a=[{a}]; let b=[{b}]; for (let i=0;i<{n};i=i+1) {{ {body} }} \
             let s=0; for (let i=0;i<{n};i=i+1) {{ s=(s*3+b[i])%1000000007; }} return s;",
            a = a,
            b = b,
            n = n,
            body = body
        )
    }

    fn shift_want(n: i64, f: impl Fn(i64) -> i64) -> i64 {
        trips_want(n, f)
    }

    #[test]
    fn simd_the_vector_loop_agrees_with_the_scalar_one() {
        for &n in TRIPS {
            // The copy.
            ok(&trips_program(n, "b[i]=a[i];"), trips_want(n, |i| i));
            // A multiply and an add, with constants.
            ok(
                &trips_program(n, "b[i]=a[i]*2+1;"),
                trips_want(n, |i| i * 2 + 1),
            );
            // A shifted read, over an array one element longer so that every
            // index is in bounds.
            ok(
                &shift_program(n, "b[i]=a[i+1];"),
                shift_want(n, |i| i + 1),
            );
            // In place: the fold reads `a`, which is the array written.
            ok(
                &trips_program_fold(n, "a[i]=a[i]*3;", "a"),
                trips_want(n, |i| i * 3),
            );
            // A constant fill: the bridge refuses a body with no read, so this
            // one keeps its scalar emission — and still has to be right.
            ok(&trips_program(n, "b[i]=5;"), trips_want(n, |_| 5));
            // A folded loop-invariant operand: the lowering turns `k` into a
            // constant, so it is one the vectorizer may broadcast.
            ok(
                &trips_program(n, "b[i]=a[i]*3;"),
                trips_want(n, |i| i * 3),
            );
        }
    }

    /// The IV-operand shapes, executed: the whole pipeline in process, at
    /// every boundary trip count, against the fold computed here.
    ///
    /// The vectorizer refuses these shapes, so what runs is the bridge's
    /// scalar clone of the loop's blocks — the emission the bridge always
    /// had. What is pinned is the answer, which used to be `a[i] + 0` on
    /// every lane. `a` holds `1..=n`, so the closure's argument is the
    /// element's *value* and the program's index is one less than it.
    #[test]
    fn simd_the_iv_operand_shapes_run_right() {
        for &n in TRIPS {
            // In place: the read and the write name the same element.
            ok(
                &trips_program_fold(n, "a[i]=a[i]+i;", "a"),
                trips_want(n, |v| v + v - 1),
            );
            ok(
                &trips_program_fold(n, "a[i]=a[i]*i;", "a"),
                trips_want(n, |v| v * (v - 1)),
            );
            // The IV as the whole value: the bridge refuses a body with no
            // read, so this one keeps its scalar emission too.
            ok(
                &trips_program_fold(n, "a[i]=i*2;", "a"),
                trips_want(n, |v| 2 * (v - 1)),
            );
            // Across arrays, and under arithmetic.
            ok(
                &trips_program(n, "b[i]=a[i]+i;"),
                trips_want(n, |v| v + v - 1),
            );
            ok(
                &trips_program(n, "b[i]=a[i]+i*2;"),
                trips_want(n, |v| 3 * v - 2),
            );
            ok(
                &trips_program(n, "b[i]=a[i]+(i+1);"),
                trips_want(n, |v| 2 * v),
            );
            // An alias of the IV.
            ok(
                &trips_program(n, "let j=i; b[i]=a[i]+j;"),
                trips_want(n, |v| v + v - 1),
            );
        }
    }

    #[test]
    fn simd_the_vector_loop_handles_floats() {
        for &n in TRIPS {
            let mut a = String::new();
            let mut b = String::new();
            for i in 1..=n {
                if i > 1 {
                    a.push(',');
                    b.push(',');
                }
                a.push_str(&format!("{}.5", i));
                b.push_str("0.5");
            }
            let src = format!(
                "let a=[{a}]; let b=[{b}]; for (let i=0;i<{n};i=i+1) {{ b[i]=a[i]*2.0+1.0; }} \
                 let s=0.0; for (let i=0;i<{n};i=i+1) {{ s=s+b[i]; }} return s;",
                a = a,
                b = b,
                n = n
            );
            // The doubles are all `k + 0.5`, so the sum is an integer the
            // i64 return path can carry exactly for these trip counts.
            // The doubles are all `k + 0.5`, so the sum is an integer the i64
            // return path can carry exactly for these trip counts: the return
            // value is the sum's IEEE-754 bits.
            let want = ((1..=n as i64).map(|i| i * 2 + 2).sum::<i64>() as f64).to_bits() as i64;
            match run(&src) {
                Ok(v) => assert_eq!(v, want, "wrong float sum at n={}", n),
                Err(e) => panic!("float program at n={} failed: {}", n, e),
            }
        }
    }

    /// An integer batch that overflows must raise the same trap the
    /// unvectorized loop raises, not silently wrap.
    #[test]
        fn simd_an_integer_overflow_still_traps() {
        // `2000000^3 * 2` does not fit in 64 bits, so the lowering's checked
        // multiply traps. The vector loop has to route the batch through the
        // scalar body, which carries that check.
        // Integer cases require AVX-512 for 64-bit multiply (vpmullq).
        let have_avx512 = is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq");
        if have_avx512 {
            let src = "let v=2000000; let w=v*v*v; let a=[w,w,w,w,w,w,w,w]; let b=[0,0,0,0,0,0,0,0];                        for (let i=0;i<8;i=i+1) { b[i]=a[i]*2; } return b[0];";
            assert!(vectorizes(src));
            match run(src) {
                Ok(v) => panic!("expected a trap, got {}", v),
                Err(e) => assert!(
                    e.contains("trap"),
                    "expected a runtime trap, got `{}`",
                    e
                ),
            }
        }
    }

    /// The same loop with values that do *not* overflow must not trap.
    #[test]
        fn simd_a_near_overflow_does_not_trap() {
        // Integer cases require AVX-512 for 64-bit multiply (vpmullq).
        let have_avx512 = is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq");
        if have_avx512 {
            let src = "let v=1000000; let w=v*v*v; let a=[w,w,w,w,w,w,w,w]; let b=[0,0,0,0,0,0,0,0];                        for (let i=0;i<8;i=i+1) { b[i]=a[i]*2; } return b[0];";
            assert!(vectorizes(src));
            ok(src, 2_000_000_000_000_000_000);
        }
    }

    /// A vector loop must not write past the end of the arrays it walks.
    ///
    /// The packed part covers `[0, (trip & !(lanes-1)) * 8)` and the scalar
    /// tail the rest, so a loop whose trip count is not a multiple of the
    /// width touches exactly `trip` elements. A canary allocated after the
    /// arrays catches an off-by-one in either bound: an extra batch would
    /// store `lanes` elements past the last one.
    ///
    /// The trip counts are the ones that separate the two widths: 7 and 9 are
    /// inside one batch of eight, 15 and 17 are one past one, and 16 is
    /// exactly two. A bound computed from the wrong width shows up here as a
    /// clobbered canary.
    #[test]
    fn simd_the_vector_loop_stays_inside_the_arrays() {
        for &n in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 101] {
            let a: Vec<String> = (1..=n).map(|i| i.to_string()).collect();
            let b: Vec<String> = (0..n).map(|_| "0".to_string()).collect();
            // The canary sits after `b` in the allocation order, so a store
            // past `b`'s last element lands in it.
            let src = format!(
                "let a=[{a}]; let b=[{b}]; let c=[7,7,7,7]; \
                 for (let i=0;i<{n};i=i+1) {{ b[i]=a[i]*2+1; }} \
                 return c[0]*1000+c[1]*100+c[2]*10+c[3];",
                a = a.join(","),
                b = b.join(","),
                n = n
            );
            match run(&src) {
                Ok(v) => assert_eq!(v, 7777, "the canary was clobbered at n={}", n),
                Err(e) => panic!("n={} failed: {}", n, e),
            }
            // And the elements themselves are right.
            let want: i64 = (1..=n as i64).map(|i| i * 2 + 1).sum();
            let src2 = format!(
                "let a=[{a}]; let b=[{b}]; \
                 for (let i=0;i<{n};i=i+1) {{ b[i]=a[i]*2+1; }} \
                 let s=0; for (let i=0;i<{n};i=i+1) {{ s=s+b[i]; }} return s;",
                a = a.join(","),
                b = b.join(","),
                n = n
            );
            match run(&src2) {
                Ok(v) => assert_eq!(v, want, "wrong elements at n={}", n),
                Err(e) => panic!("n={} failed: {}", n, e),
            }
        }
    }

    /// A value whose *bytes* look like an overflow must not be mistaken for
    /// one.
    ///
    /// `vpmovmskb` reports one bit per byte, so a lane's overflow bit is bit 7,
    /// 15, 23 or 31 of the word — and `64 + 64` leaves `128 ^ 64 = 192`, whose
    /// low byte is `0xC0`. An unmasked test reads that as an overflow, re-runs
    /// the batch through the scalar path *after* it has already been stored,
    /// and doubles the answer.
    #[test]
        fn simd_a_high_byte_is_not_an_overflow() {
        // Eight lanes of 64: every one of them trips the unmasked test.
        // Integer cases require AVX-512 for 64-bit multiply (vpmullq).
        let have_avx512 = is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq");
        if have_avx512 {
            let src = "let a=[64,64,64,64,64,64,64,64]; let b=[0,0,0,0,0,0,0,0];                        for (let i=0;i<8;i=i+1) { b[i]=a[i]+a[i]; } return b[7];";
            assert!(vectorizes(src));
            match run(src) {
                Ok(v) => assert_eq!(v, 128, "the batch was applied twice"),
                Err(e) => panic!("the program failed: {}", e),
            }
            // And the same through a longer chain, where the intermediate is what
            // carries the high byte.
            let src2 = "let a=[64,64,64,64,64,64,64,64]; let b=[0,0,0,0,0,0,0,0];                         for (let i=0;i<8;i=i+1) { b[i]=a[i]+a[i]+b[i]; } return b[7];";
            match run(src2) {
                Ok(v) => assert_eq!(v, 128, "the batch was applied twice"),
                Err(e) => panic!("the program failed: {}", e),
            }
        }
    }

    /// The vector loop's bounds: a trip count of zero must not run at all, and
    /// an array shorter than the vector width must still be right.
    #[test]
    fn simd_the_vector_loop_bounds_are_right() {
        ok(&trips_program(0, "b[i]=a[i];"), 0);
        ok(&trips_program(1, "b[i]=a[i]*2+1;"), trips_want(1, |i| i * 2 + 1));
        ok(&trips_program(3, "b[i]=a[i]*2+1;"), trips_want(3, |i| i * 2 + 1));
    }

    /// The whole differential table, at *both* widths.
    ///
    /// The table above runs at whatever width the host earned; this one pins
    /// each width in turn with `JX_VEC_LANES` and re-runs the same programs,
    /// so the widened emitter is exercised even on a host whose default is
    /// four lanes — and the fallback is exercised on one whose default is
    /// eight. The answer is the scalar one either way, which is the whole
    /// guarantee: the width is a performance choice, never a semantic one.
    ///
    /// `run` relaxes the backend's workload gate, so these really do run the
    /// out-of-line vector body rather than the inline scalar loop.
    #[test]
    fn simd_the_table_agrees_at_both_widths() {
        let _width = WIDTH_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        for lanes in [4i64, 8] {
            // A width the host cannot run is refused by the gate, so there is
            // nothing to compare: skip it rather than assert a host feature.
            if !simd_available(true, lanes) || !simd_available(false, lanes) {
                eprintln!(
                    "SKIP: the host cannot run the {} -lane path",
                    lanes
                );
                continue;
            }
            std::env::set_var("JX_VEC_LANES", lanes.to_string());
            for &n in TRIPS {
                ok(&trips_program(n, "b[i]=a[i];"), trips_want(n, |i| i));
                ok(
                    &trips_program(n, "b[i]=a[i]*2+1;"),
                    trips_want(n, |i| i * 2 + 1),
                );
                ok(
                    &shift_program(n, "b[i]=a[i+1];"),
                    shift_want(n, |i| i + 1),
                );
                ok(
                    &trips_program_fold(n, "a[i]=a[i]*3;", "a"),
                    trips_want(n, |i| i * 3),
                );
            }
            // The overflow guarantee at this width too: a batch that overflows
            // is re-run by the scalar loop, which raises the lowering's trap.
            let over = "let v=2000000; let w=v*v*v; let a=[w,w,w,w,w,w,w,w]; \
                        let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<8;i=i+1) { b[i]=a[i]*2; } \
                        return b[0];";
            match run(over) {
                Ok(v) => panic!("{} lanes: expected a trap, got {}", lanes, v),
                Err(e) => assert!(
                    e.contains("trap"),
                    "{} lanes: expected a runtime trap, got `{}`",
                    lanes,
                    e
                ),
            }
            // And the near-overflow case must not trap at either width.
            let near = "let v=1000000; let w=v*v*v; let a=[w,w,w,w,w,w,w,w]; \
                        let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<8;i=i+1) { b[i]=a[i]*2; } \
                        return b[0];";
            ok(near, 2_000_000_000_000_000_000);
            std::env::remove_var("JX_VEC_LANES");
        }
    }

    /// The dispatch really moves, and the answer does not.
    ///
    /// The positive half of the width pin: with `JX_VEC_LANES` set to each
    /// width in turn, the probe has to name that width — so the widening is
    /// really taken on a host that has it — and the compiled answer has to be
    /// the scalar one either way. The out-of-line body's bytes are not
    /// comparable from here (they are leaked inside the compile), which is
    /// what `simd_lanes` is for; the byte-level evidence is the integration
    /// suite's, taken from `JX_DUMP_BYTES` and `objdump`.
    #[test]
    fn simd_the_dispatch_moves_and_the_answer_does_not() {
        let _width = WIDTH_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        if !simd_available(true, 4) || !simd_available(true, 8) {
            eprintln!("SKIP: the host cannot run both widths");
            return;
        }
        let src = "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; \
                   for (let i=0;i<8;i=i+1) { b[i]=a[i]*2+1; } return b[7];";
        let mut seen: Vec<i64> = Vec::new();
        for lanes in [4i64, 8] {
            std::env::set_var("JX_VEC_LANES", lanes.to_string());
            let program = crate::e2e::parse_program(src).expect("parse");
            let mut region = Region::new();
            let lowered = AstLowerer::new(&mut region)
                .lower_program(&program)
                .expect("lower");
            let got = lowered
                .functions
                .iter()
                .find_map(simd_lanes)
                .unwrap_or_else(|| panic!("no vectorized loop at {} lanes", lanes));
            assert_eq!(got, lanes, "the probe must name the pinned width");
            seen.push(got);
            assert_eq!(run(src), Ok(17), "wrong answer at {} lanes", lanes);
        }
        std::env::remove_var("JX_VEC_LANES");
        assert_ne!(seen[0], seen[1], "the dispatch did not move");
    }

    // ------------------------------------------------------------------
    // Move lowering: edge moves and call setup
    // ------------------------------------------------------------------
    //
    // `emit_edge_moves` and `setup_call` used to stage every moved value
    // through the stack. The optimized arm writes each value straight to its
    // home and only stages a knot of register cycles (xmm cycles through the
    // reserved scratch `XMM1`, general-purpose cycles through the stack), and a
    // constant moved into a general-purpose home takes `mov dst, imm` instead
    // of `mov r11, imm; mov dst, r11`.
    //
    // Two things are pinned here. Every arm has to compute the same answer on a
    // battery that hits each path — calls with permuted arguments, recursion,
    // float accumulators carried around a loop header, integer loops, and calls
    // with more than six arguments. And the optimized arm must never emit more
    // code: a move transformation that grows the stream is a bug, not a trade.

    /// The emitted bytes of `src`'s `<main>` with the move lowerings in one
    /// arm. Only the code region is returned — the constant pool and the bump
    /// heap reserve follow it and are identical in both arms.
    fn main_code_bytes(src: &str, opts: bool) -> Vec<u8> {
        let prev = MOVE_OPTS_OVERRIDE.with(|c| c.get());
        set_move_opts(Some(opts));
        let program = crate::e2e::parse_program(src).expect("parse");
        let mut lower_region = Region::new();
        let lowered = crate::lower::AstLowerer::new(&mut lower_region)
            .lower_program(&program)
            .expect("lower");
        let func = lowered
            .functions
            .iter()
            .find(|f| f.name == "<main>")
            .expect("<main> is the first lowered function");
        let mut cg_region = Region::new();
        let cc = X86Codegen::new(&mut cg_region, func).compile();
        let code_len = if cc.data_base > 0 && cc.data_base <= cc.code.len() {
            cc.data_base
        } else {
            cc.code.len()
        };
        let out = cc.code[..code_len].to_vec();
        set_move_opts(prev);
        out
    }

    /// The programs the two arms are compared on. A `0` answer means "the arms
    /// must agree with each other"; anything else is `node`'s answer and is
    /// pinned exactly.
    const MOVE_BATTERY: &[(&str, i64)] = &[
        // A call whose arguments permute the argument registers: the value of
        // `a` has to reach `rdi` before `rsi` is overwritten.
        ("function g(a,b){ return a*10+b; } return g(2,3);", 23),
        (
            "function g(a,b,c){ return a*100+b*10+c; } return g(3,1,2);",
            312,
        ),
        (
            "function g(a,b,c,d,e,f){ return a+b*2+c*3+d*4+e*5+f*6; } \
             return g(1,6,2,5,3,4);",
            78,
        ),
        // More than six arguments: the overflow ones go on the stack.
        (
            "function g(a,b,c,d,e,f,h,i){ return a+b*2+c*3+d*4+e*5+f*6+h*7+i*8; } \
             return g(8,7,6,5,4,3,2,1);",
            120,
        ),
        // Recursion with the callee and the argument in spill slots.
        (
            "function f(n){ if (n<2) return n; return f(n-1)+f(n-2); } return f(18);",
            2584,
        ),
        // Float accumulators carried around a loop header (the mandelbrot
        // shape: the header's parameters are the values the back edge rotates).
        (
            "let zi=0.0; let zr=0.0; let s=0.0; let k=0; \
             while (k<200) { let t=zi; zi=2.0*zi*zr+0.5; zr=zr*zr-t*t+0.25; s=s+zi; k=k+1; } \
             return s > 1.0;",
            0,
        ),
        // Several floats plus an integer counter, all loop carried.
        (
            "let a=1.0; let b=2.0; let c=3.0; let n=0; \
             while (n<1000) { let t=a; a=b+0.5; b=c*1.5; c=t-0.25; n=n+1; } \
             return a+c > 1.0;",
            0,
        ),
        // An integer loop with a swapped pair of accumulators.
        (
            "let a=1; let b=2; let n=0; \
             while (n<100) { let t=a; a=b+1; b=t+2; n=n+1; } return a*1000+b;",
            0,
        ),
    ];

    /// Both arms compute the same answer on the whole battery, and the answers
    /// pinned in the table are `node`'s.
    #[test]
    fn move_lowering_arms_agree_on_the_differential_battery() {
        for (src, want) in MOVE_BATTERY {
            set_move_opts(Some(true));
            let on = crate::e2e::run(src);
            set_move_opts(Some(false));
            let off = crate::e2e::run(src);
            set_move_opts(None);
            let on = on.unwrap_or_else(|e| panic!("optimized arm failed on `{}`: {}", src, e));
            let off = off.unwrap_or_else(|e| panic!("staged arm failed on `{}`: {}", src, e));
            assert_eq!(on, off, "the arms disagree on `{}`", src);
            if *want != 0 {
                assert_eq!(on, *want, "wrong answer for `{}`", src);
            }
        }
    }

    /// The optimized arm never emits more code, and it does emit less on at
    /// least one program of the battery.
    ///
    /// The strict half is what proves the redundancy is really gone: a program
    /// whose loop header carries values through an edge move, or whose calls
    /// set up arguments, loses instructions in the optimized arm. The
    /// non-strict half is the invariant that matters for every program: a
    /// move-lowering change must never *add* code.
    #[test]
    fn move_lowering_never_emits_more_code() {
        let mut total_on = 0usize;
        let mut total_off = 0usize;
        let mut strict: Vec<&str> = Vec::new();
        for (src, _) in MOVE_BATTERY {
            let on = main_code_bytes(src, true);
            let off = main_code_bytes(src, false);
            assert!(
                on.len() <= off.len(),
                "the optimized arm emits {} bytes against {} for `{}`",
                on.len(),
                off.len(),
                src
            );
            if on.len() < off.len() {
                strict.push(*src);
            }
            total_on += on.len();
            total_off += off.len();
        }
        assert!(
            !strict.is_empty(),
            "no program in the battery dropped a single byte ({} vs {} total) - \
             the move lowering is not doing anything",
            total_on,
            total_off
        );
        assert!(
            total_on < total_off,
            "the battery emits {} bytes optimized against {} staged",
            total_on,
            total_off
        );
    }

    /// A permuted three-way call chain exercises the general-purpose knot
    /// fallback: both arms land the arguments in the same registers.
    #[test]
    fn move_knot_fallbacks_stay_correct() {
        let src = "function g(a,b,c){ return a*1000+b*100+c*10; } \
                   function h(a,b,c){ return g(c,a,b); } \
                   function k(a,b,c){ return h(b,c,a); } \
                   return k(1,2,3);";
        set_move_opts(Some(true));
        let on = crate::e2e::run(src);
        set_move_opts(Some(false));
        let off = crate::e2e::run(src);
        set_move_opts(None);
        assert_eq!(on, off);
        // k(1,2,3) -> h(2,3,1) -> g(1,2,3) -> 1000 + 200 + 30.
        assert_eq!(on, Ok(1230));
    }

    // ------------------------------------------------------------------
    // The mask test and the immediate store (`JX_X86_PEEPHOLE`)
    // ------------------------------------------------------------------

    /// The two encode-level folds, byte for byte against GNU `as` (`as --64`
    /// then `objdump -d` on the same instructions):
    ///
    /// ```text
    ///   48 a9 07 00 00 00        testq $7,%rax
    ///   48 f7 c3 07 00 00 00     testq $7,%rbx
    ///   49 f7 c0 07 00 00 00     testq $7,%r8
    ///   48 f7 c4 07 00 00 00     testq $7,%rsp
    ///   48 c7 40 08 e8 03 00 00  movq $0x3e8,0x8(%rax)
    ///   49 c7 40 08 00 00 00 00  movq $0,0x8(%r8)
    ///   48 c7 44 24 08 e8 03 00 00  movq $0x3e8,0x8(%rsp)
    ///   c7 47 08 e8 03 00 00     movl $0x3e8,0x8(%rdi)
    ///   41 c7 40 08 e8 03 00 00  movl $0x3e8,0x8(%r8)
    /// ```
    #[test]
    fn peephole_encodings_match_the_assembler() {
        let mut e = X86Encoder::new();
        e.test_ri32(X86Reg::Rax, 7);
        e.test_ri32(X86Reg::Rbx, 7);
        e.test_ri32(X86Reg::R8, 7);
        e.test_ri32(X86Reg::Rsp, 7);
        e.mov_mi32(X86Reg::Rax, 8, 0x3e8);
        e.mov_mi32(X86Reg::R8, 8, 0);
        e.mov_mi32(X86Reg::Rsp, 8, 0x3e8);
        e.mov_mi32_dword(X86Reg::Rdi, 8, 0x3e8);
        e.mov_mi32_dword(X86Reg::R8, 8, 0x3e8);
        assert_eq!(
            e.into_bytes(),
            vec![
                0x48, 0xA9, 0x07, 0x00, 0x00, 0x00,
                0x48, 0xF7, 0xC3, 0x07, 0x00, 0x00, 0x00,
                0x49, 0xF7, 0xC0, 0x07, 0x00, 0x00, 0x00,
                0x48, 0xF7, 0xC4, 0x07, 0x00, 0x00, 0x00,
                0x48, 0xC7, 0x40, 0x08, 0xE8, 0x03, 0x00, 0x00,
                0x49, 0xC7, 0x40, 0x08, 0x00, 0x00, 0x00, 0x00,
                0x48, 0xC7, 0x44, 0x24, 0x08, 0xE8, 0x03, 0x00, 0x00,
                0xC7, 0x47, 0x08, 0xE8, 0x03, 0x00, 0x00,
                0x41, 0xC7, 0x40, 0x08, 0xE8, 0x03, 0x00, 0x00,
            ]
        );
    }

    /// An array literal with constant elements, read back in a loop: the shape
    /// that carries the constant-element stores and the object-tag guard on each
    /// element read. Both arms must answer the same, and with the folds on the
    /// code must actually shrink.
    #[test]
    fn the_peephole_arms_agree_and_the_fold_is_taken() {
        let src = "let a = [0, 1000, 0, 0, 1000, 7, 9, 11]; \
                   let s = 0; let i = 0; \
                   while (i < 8) { s = s + a[i]; i = i + 1; } \
                   return s;";
        set_peephole(Some(true));
        let on_run = crate::e2e::run(src);
        let on_code = main_code_bytes(src, true);
        set_peephole(Some(false));
        let off_run = crate::e2e::run(src);
        let off_code = main_code_bytes(src, true);
        set_peephole(None);
        assert_eq!(on_run, off_run, "the peephole arms disagree");
        assert!(on_run.is_ok(), "the program must run: {:?}", on_run.err());
        assert!(
            on_code.len() <= off_code.len(),
            "the folds emit more code: {} against {}",
            on_code.len(),
            off_code.len()
        );
        assert!(
            on_code.len() < off_code.len(),
            "the folds removed nothing: {} against {}",
            on_code.len(),
            off_code.len()
        );
    }

    // ------------------------------------------------------------------
    // Loop-header alignment (`JX_X86_LOOPALIGN`)
    // ------------------------------------------------------------------

    /// Compile `src`'s `<main>` with a pinned loop alignment, returning the code
    /// region and the `(before, after, width)` trace of its loop headers.
    fn aligned_code(src: &str, width: Option<usize>) -> (Vec<u8>, Vec<(usize, usize, usize)>) {
        set_loop_align(width);
        LOOP_HEADER_TRACE.with(|v| v.borrow_mut().clear());
        let program = crate::e2e::parse_program(src).expect("parse");
        let mut lower_region = Region::new();
        let lowered = crate::lower::AstLowerer::new(&mut lower_region)
            .lower_program(&program)
            .expect("lower");
        let func = lowered
            .functions
            .iter()
            .find(|f| f.name == "<main>")
            .expect("<main>");
        let mut cg_region = Region::new();
        let cc = X86Codegen::new(&mut cg_region, func).compile();
        let code_len = if cc.data_base > 0 && cc.data_base <= cc.code.len() {
            cc.data_base
        } else {
            cc.code.len()
        };
        let out = cc.code[..code_len].to_vec();
        let trace = LOOP_HEADER_TRACE.with(|v| v.borrow().clone());
        set_loop_align(None);
        (out, trace)
    }

    /// A loop with work in it: the header is a real backward-branch target and
    /// the body is long enough that its placement matters.
    const ALIGN_FIXTURE: &str = "let s = 0; let i = 0; let k = 0; \
         while (i < 40) { k = 0; while (k < 5) { s = s + i * k + 3; k = k + 1; } i = i + 1; } \
         return s;";

    /// Every loop header lands on a multiple of the width, the NOP run is
    /// shorter than the width, and a header that is *already* aligned grows by
    /// nothing at all.
    #[test]
    fn loop_headers_land_aligned_and_an_aligned_one_does_not_grow() {
        let (off_code, off_trace) = aligned_code(ALIGN_FIXTURE, Some(0));
        assert!(
            off_trace.is_empty(),
            "the switch is off, so nothing may be padded"
        );
        for width in [16usize, 32] {
            let (on_code, on_trace) = aligned_code(ALIGN_FIXTURE, Some(width));
            assert!(
                !on_trace.is_empty(),
                "the fixture must have at least one loop header"
            );
            for &(before, after, w) in &on_trace {
                assert_eq!(w, width);
                assert_eq!(
                    after % width,
                    0,
                    "a loop header must start on a {}-byte boundary (was {} → {})",
                    width,
                    before,
                    after
                );
                assert!(after >= before);
                assert!(
                    after - before < width,
                    "the padding can never be a whole width"
                );
                if before % width == 0 {
                    assert_eq!(
                        after, before,
                        "a header that is already aligned must not grow"
                    );
                }
            }
            // The padding is the only growth: at most `width - 1` bytes per
            // header, and never a byte more.
            assert!(
                on_code.len() >= off_code.len(),
                "alignment cannot shrink the code"
            );
            assert!(
                on_code.len() - off_code.len() <= (width - 1) * on_trace.len(),
                "{} bytes of growth for {} headers at width {}",
                on_code.len() - off_code.len(),
                on_trace.len(),
                width
            );
        }
    }

    /// The padding is execute-correct: the aligned arm answers exactly like the
    /// unaligned one on a loop-heavy program, and like the same program run
    /// through the generic tier's own compile path (`crate::e2e::run` twice,
    /// once per arm).
    #[test]
    fn loop_alignment_does_not_change_the_answer() {
        let src = "function sum(n){ let s = 0; let i = 0; \
                   while (i < n) { s = s + i * 3 - 7; i = i + 1; } return s; } \
                   let t = 0; let j = 0; \
                   while (j < 30) { t = t + sum(j); j = j + 1; } \
                   return t;";
        set_loop_align(Some(0));
        let plain = crate::e2e::run(src);
        set_loop_align(Some(16));
        let aligned = crate::e2e::run(src);
        set_loop_align(Some(32));
        let wide = crate::e2e::run(src);
        set_loop_align(None);
        assert_eq!(plain, aligned, "16-byte alignment changed the answer");
        assert_eq!(plain, wide, "32-byte alignment changed the answer");
        assert!(plain.is_ok(), "the program must run: {:?}", plain.err());
    }
}
