//! GC backend safepoint wiring — the four documented poll sites.
//!
//! `gc/generational.rs`'s module doc ("Safepoints, and where the backend
//! would emit the poll") names the sites the backend owns and the handshake
//! each one runs:
//!
//!   1. **the allocation slow path** — beside the bump-pointer overflow trap;
//!   2. **every loop back edge** — just before the latch's terminator;
//!   3. **the entry of every function that can reach a call** — beside the
//!      stack guard;
//!   4. **the stack-map handshake** — at each poll: load the `is_marking`
//!      word; on non-zero call the stub, which scans the frame's stack map
//!      into the root set, runs the collection entry, and re-points every
//!      mapped slot before returning.
//!
//! What is pinned here, from outside the crate:
//!
//! * **Each site is really emitted** — the body's published safepoint records
//!   name a poll of that kind, and the machine code at the record's pc is the
//!   poll itself (the flag-word load, the in-place compare, the conditional
//!   jump), read straight out of the emitted bytes rather than trusted from
//!   the registry.
//! * **Each site fires exactly when it should** — with the poll flag held
//!   non-zero and no heap wired, every poll the code executes enters the stub
//!   and returns at once, so the stub-entry count is an exact count of the
//!   polls executed: once per call for the entry poll, once per allocation
//!   for the allocation poll, once per iteration for the back-edge poll.
//! * **The fast path is a load, not a call** — with the flag clear the same
//!   code enters the stub zero times and still answers exactly.
//! * **The handshake reads exactly what the map names** — driving the stub
//!   over a synthetic frame re-points the mapped slots at their forwarded
//!   addresses and touches no other word of the frame.
//! * **Every poll is a genuine safepoint** — every root a record names has a
//!   machine location inside the frame, so nothing live across a poll is
//!   invisible to the collector.

use jx_ir::backend::x86_64::{
    jx_gc_note_marking, jx_gc_register_heap, jx_gc_safepoint_poll, jx_gc_unregister_heap,
    jx_gc_with_heap, legacy_code_safepoints, X86Codegen, JX_GC_POLL_COUNT, JX_GC_POLL_FLAG,
};
use jx_ir::frontend::{parse, Program};
use jx_ir::gc::generational::{GcConfig, GcHeap};
use jx_ir::gc::safepoints::{poll_site_recorded, PollLocation, SafepointKind};
use jx_ir::ir::{CompiledCode, Safepoint, StackMapEntry, VReg};
use jx_ir::lower::AstLowerer;
use jx_ir::region::Region;
use jx_ir::ssa::braun::RootLoc;
use std::sync::atomic::Ordering;
use std::sync::Mutex;

/// The poll flag, the registered heap and the poll counter are process-global
/// and this binary's tests run on parallel threads, so every test that drives
/// generated code or the stub holds this for its duration.
static GC_LOCK: Mutex<()> = Mutex::new(());

// ---------------------------------------------------------------------------
// programs
// ---------------------------------------------------------------------------

/// A callee with no poll site of its own: no allocation, no loop, no call.
/// Its caller's entry poll is the only poll the program executes.
const PURE_ONLY: &str = r#"
function pure(x) { return x + 1; }
pure(7);
"#;

/// An allocation and nothing else — no loop, no call — so the allocation slow
/// path is the only poll site in the body.
const ALLOC_ONLY: &str = r#"
function make(n) {
  let o = { tag: n };
  return o.tag;
}
make(7);
"#;

/// Two allocations and nothing else: the allocation-poll count must scale
/// with the number of allocations, one poll each.
///
/// The sums are staged through locals so no `+` has a member/call RHS: the
/// shared lowering refuses a whole function whose `+` RHS can invalidate a
/// value proof (`ast_to_ssa.rs`), which would make this program unlowerable
/// rather than untested.
const ALLOC_TWO: &str = r#"
function make2(n) {
  let a = { tag: n };
  let b = { tag: n + 1 };
  let x = a.tag;
  let y = b.tag;
  return x + y;
}
make2(7);
"#;

/// A loop and nothing else — no allocation, no call — so the loop back edge is
/// the only poll site in the body. The trip count is the literal.
fn loop_only(trips: i64) -> String {
    format!(
        r#"
function count(n) {{
  let s = 0;
  let i = 0;
  while (i < n) {{ s = s + i; i = i + 1; }}
  return s;
}}
count({trips});
"#
    )
}

/// A call and nothing else — no loop, no allocation — so the function entry is
/// the only poll site in the body.
const CALL_ONLY: &str = r#"
function leaf(x) { return x + 1; }
function caller(n) { return leaf(n); }
caller(7);
"#;

/// All three code sites in one body: it allocates inside a loop and calls.
///
/// The call's result is staged through a local so the closing `+` has a
/// variable RHS (see `ALLOC_TWO`).
const ALL_SITES: &str = r#"
function leaf(x) { return x + 1; }
function build(n) {
  let acc = { tag: 0 };
  let i = 0;
  while (i < n) {
    let o = { tag: i };
    acc = o;
    i = i + 1;
  }
  let t = leaf(0);
  return acc.tag + t;
}
build(8);
"#;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Everything a compile needs kept alive beside its code: the parsed program
/// holds the source strings the lowering copied from, the lowering owns the
/// functions (each carrying its compiled body and dispatch pointer), and the
/// region holds the blocks the code was emitted from.
struct Compiled {
    _program: Program,
    lowered: jx_ir::lower::LoweredProgram,
    _region: Region,
}

impl Compiled {
    /// The function with this name.
    fn func(&self, name: &str) -> &jx_ir::ir::Function {
        self.lowered
            .functions
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no body named {name}"))
    }

    /// The dispatched (compiled) body of the named function.
    fn body(&self, name: &str) -> &CompiledCode {
        jx_ir::tiers::dispatch::dispatched_body(self.func(name))
            .unwrap_or_else(|| panic!("no dispatched body for {name}"))
    }

    /// The first body that is not `<main>`: the main body is a one-shot
    /// wrapper, and the function under test is the one it calls.
    fn named(&self) -> (&str, &CompiledCode) {
        self.lowered
            .functions
            .iter()
            .find(|f| f.name != "<main>")
            .map(|f| (f.name.as_str(), self.body(&f.name)))
            .expect("a named function besides <main>")
    }
}

/// Parse, lower and compile every function of `src` with the legacy backend.
///
/// Each function's dispatch pointer is installed after its compile — the step
/// the tier dispatcher's T2 floor performs (`tiers/dispatch.rs`: compile with
/// `X86Codegen`, then `func.dispatch.store`). Without it a call from `<main>`
/// is an indirect call through a null slot, so executing a program that calls
/// anything would jump to address zero.
fn compile_program(src: &str) -> Compiled {
    use std::sync::atomic::Ordering;
    let program = parse(src).expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    let mut lowered = lowered;
    for f in lowered.functions.iter_mut() {
        if let Err(v) = jx_ir::verify::verify(f) {
            panic!("verify `{}`: {}", f.name, v.derived.0);
        }
        let code = X86Codegen::new(&mut region, f).compile();
        f.body_t2 = Some(code);
        let t2_ptr = f
            .body_t2
            .as_mut()
            .map(|c| c as *mut CompiledCode)
            .unwrap_or(std::ptr::null_mut());
        f.dispatch.store(t2_ptr, Ordering::Release);
    }
    // Patch the `FuncAddr` holes. A callee's address is not known until every
    // function has been compiled, so the emitter leaves a zero `movabs`
    // immediate and records the hole in `func_patches`; the driver fills each
    // one in here (`bin/jx.rs`). Without this step a call from `<main>` jumps
    // to address zero.
    let entries: Vec<*const u8> = lowered
        .functions
        .iter()
        .map(|f| {
            jx_ir::tiers::dispatch::dispatched_body(f)
                .map(|c| c.entry_ptr() as *const u8)
                .unwrap_or(std::ptr::null())
        })
        .collect();
    for f in lowered.functions.iter_mut() {
        if let Some(code) = jx_ir::tiers::dispatch::dispatched_body_mut(f) {
            let patches = std::mem::take(&mut code.func_patches);
            for (offset, fid) in patches {
                let idx = (fid as usize).saturating_sub(1);
                if let Some(&target) = entries.get(idx) {
                    code.patch_func_addr(offset, target);
                }
            }
        }
    }
    Compiled {
        _program: program,
        lowered,
        _region: region,
    }
}

/// The registered safepoint records of one compiled body, selected by its code
/// range so a concurrently-compiled body cannot be mistaken for it.
fn records_of(code: &CompiledCode) -> Vec<Safepoint> {
    let base = code.code_ptr as usize;
    let end = base + code.code_size;
    legacy_code_safepoints()
        .into_iter()
        .find(|(s, e, _)| *s == base && *e == end)
        .map(|(_, _, sps)| sps)
        .unwrap_or_default()
}

/// The records of one body whose poll is of `kind`.
fn records_of_kind(code: &CompiledCode, kind: SafepointKind) -> Vec<Safepoint> {
    records_of(code)
        .into_iter()
        .filter(|s| s.kind == kind)
        .collect()
}

/// The stack-map entry the poll stub resolves for a poll at `poll_pc`: the
/// latest entry at or before it, exactly as `jx_gc_safepoint_poll` picks.
fn resolved_entry(code: &CompiledCode, poll_pc: usize) -> Option<StackMapEntry> {
    code.stack_map
        .entries
        .iter()
        .filter(|e| e.pc_offset <= poll_pc)
        .max_by_key(|e| e.pc_offset)
        .cloned()
}

/// The frame-relative offsets of the roots a record locates in the frame.
fn root_slots(sp: &Safepoint) -> Vec<i32> {
    sp.root_locations()
        .into_iter()
        .filter_map(|(_, l)| match l {
            RootLoc::Stack(off) => Some(off),
            _ => None,
        })
        .collect()
}

/// The address of the single flag word every poll loads.
fn flag_addr() -> u64 {
    &JX_GC_POLL_FLAG as *const std::sync::atomic::AtomicUsize as u64
}

/// Assert the bytes at `pc` are a GC poll: `mov rax, <flag word>`;
/// `cmpq $0, (%rax)`; a conditional jump over the slow path.
///
/// Read from the emitted bytes, so this is an independent witness that the
/// poll is in the code at the pc the record names — not a restatement of the
/// registry that published the record.
fn assert_poll_bytes(code: &CompiledCode, pc: usize, what: &str) {
    let b = &code.code[pc..];
    let flag = flag_addr();
    // `mov rax, imm64` (48 B8) or `mov rax, imm32` sign-extended (48 C7 C0).
    let after = if b.len() >= 10 && b[0] == 0x48 && b[1] == 0xB8 {
        let imm = u64::from_le_bytes(b[2..10].try_into().unwrap());
        assert_eq!(
            imm, flag,
            "{what}: the poll at pc {pc} loads {imm:#x}, not the flag word"
        );
        10
    } else if b.len() >= 7 && b[0] == 0x48 && b[1] == 0xC7 && b[2] == 0xC0 {
        let imm = i32::from_le_bytes(b[3..7].try_into().unwrap()) as i64 as u64;
        assert_eq!(
            imm, flag,
            "{what}: the poll at pc {pc} loads {imm:#x}, not the flag word"
        );
        7
    } else {
        panic!(
            "{what}: no `mov rax, <flag>` at pc {pc}: {:02x?}",
            &b[..b.len().min(12)]
        );
    };
    let rest = &b[after..];
    assert!(
        rest.starts_with(&[0x48, 0x83, 0x38, 0x00]),
        "{what}: no `cmpq $0,(%rax)` after the flag load at pc {pc}: {:02x?}",
        &rest[..rest.len().min(8)]
    );
    let j = &rest[4..];
    assert!(
        matches!(j.first(), Some(0x74) | Some(0x0F)),
        "{what}: no conditional jump over the slow path at pc {pc}: {:02x?}",
        &j[..j.len().min(4)]
    );
}

/// Run the program's `<main>` with the poll flag held non-zero and no heap
/// wired, so every poll the code executes enters the stub — which returns at
/// once, because the heap pointer is null. The stub-entry delta is then an
/// exact count of the polls the code executed.
fn polls_with_flag_set(code: &CompiledCode) -> (i64, u64) {
    use jx_ir::backend::x86_64::{last_trap, reset_trap};
    jx_gc_unregister_heap();
    jx_gc_note_marking(true);
    reset_trap();
    let before = JX_GC_POLL_COUNT.load(Ordering::Relaxed);
    let got = unsafe { code.call_i64() };
    let delta = JX_GC_POLL_COUNT.load(Ordering::Relaxed) - before;
    let trap = last_trap();
    jx_gc_note_marking(false);
    assert!(trap.is_none(), "the program trapped with the polls live: {trap:?}");
    (got, delta)
}

/// Run the program's `<main>` with the poll flag clear: the fast path. No poll
/// may enter the stub, and the answer must be unchanged.
fn polls_fast_path(code: &CompiledCode) -> (i64, u64) {
    use jx_ir::backend::x86_64::{last_trap, reset_trap};
    jx_gc_unregister_heap();
    jx_gc_note_marking(false);
    reset_trap();
    let before = JX_GC_POLL_COUNT.load(Ordering::Relaxed);
    let got = unsafe { code.call_i64() };
    let delta = JX_GC_POLL_COUNT.load(Ordering::Relaxed) - before;
    let trap = last_trap();
    assert!(trap.is_none(), "the program trapped on the fast path: {trap:?}");
    (got, delta)
}

/// A heap registered for one test, unregistered on the way out so the
/// process-wide poll flag and heap pointer never leak into the next test.
struct HeapGuard {
    heap: &'static mut GcHeap,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl HeapGuard {
    fn new() -> Self {
        let lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let heap: &'static mut GcHeap = Box::leak(Box::new(GcHeap::new(GcConfig {
            nursery_size: 1 << 20,
            ..Default::default()
        })));
        jx_gc_register_heap(heap as *mut GcHeap);
        HeapGuard { heap, _lock: lock }
    }

    /// Arm the polls: a major cycle in flight and the flag word non-zero, so
    /// every poll takes the stub's slow path.
    fn arm(&mut self) {
        jx_gc_with_heap(|h| h.start_major_cycle());
        jx_gc_note_marking(true);
    }
}

impl Drop for HeapGuard {
    fn drop(&mut self) {
        jx_gc_with_heap(|h| {
            while h.is_marking() {
                h.major_step();
            }
        });
        jx_gc_unregister_heap();
        jx_gc_note_marking(false);
    }
}

/// Headroom below the frame pointer for the negative rbp-relative slot offsets.
const BELOW_FRAME: usize = 4096;

/// A synthetic native frame: a buffer whose base the negative slot offsets
/// reach backwards from, plus the frame pointer itself.
struct Frame {
    buf: Vec<u64>,
    frame: usize,
}

impl Frame {
    fn new(frame_size: usize) -> Self {
        Frame {
            buf: vec![0u64; (BELOW_FRAME + frame_size) / 8 + 8],
            frame: BELOW_FRAME,
        }
    }

    fn ptr(&self) -> *mut u8 {
        unsafe { (self.buf.as_ptr() as *const u8).add(self.frame) as *mut u8 }
    }

    fn index(&self, offset: i32) -> usize {
        (self.frame as i64 + offset as i64) as usize / 8
    }

    fn write(&mut self, offset: i32, value: u64) {
        let i = self.index(offset);
        self.buf[i] = value;
    }

    fn read(&self, offset: i32) -> u64 {
        self.buf[self.index(offset)]
    }
}

/// The absolute pc a poll's slow path hands the stub: the address of the
/// instruction after the poll's `lea`, which is `poll_pc + 7`.
fn stub_site(code: &CompiledCode, poll_pc: usize) -> u64 {
    (code.code_ptr as usize + poll_pc + 7) as u64
}

// ---------------------------------------------------------------------------
// 1. the allocation slow path
// ---------------------------------------------------------------------------

#[test]
fn the_allocation_slow_path_polls() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let compiled = compile_program(ALLOC_ONLY);
    let (name, code) = compiled.named();

    // The body's published records name an allocation poll, and the bytes at
    // its pc are the poll itself.
    let allocs = records_of_kind(code, SafepointKind::Allocation);
    assert_eq!(
        allocs.len(),
        1,
        "{name}: exactly one allocation poll, got {}",
        allocs.len()
    );
    assert_poll_bytes(code, allocs[0].pc, "allocation poll");
    // The allocation is the only site in the body: no loop, no call.
    assert!(
        records_of_kind(code, SafepointKind::LoopPoll).is_empty(),
        "{name}: an allocation-only body carries no back-edge poll"
    );
    assert!(
        records_of_kind(code, SafepointKind::FunctionEntry).is_empty(),
        "{name}: an allocation-only body carries no entry poll"
    );
    assert!(poll_site_recorded(PollLocation::Allocation));

    // The poll fires exactly once per allocation: one object literal, one
    // stub entry above the caller's own entry poll.
    let pure = compile_program(PURE_ONLY);
    let (_, base) = polls_with_flag_set(pure.body("<main>"));
    let (got, delta) = polls_with_flag_set(code_body(&compiled));
    assert_eq!(got, 7, "{name}: the program still answers 7");
    assert_eq!(
        delta,
        base + 1,
        "{name}: one allocation poll on top of the caller's entry poll \
         (baseline {base}, got {delta})"
    );
    // Two allocations, two polls.
    let two = compile_program(ALLOC_TWO);
    let (_, delta2) = polls_with_flag_set(code_body(&two));
    assert_eq!(
        delta2 - delta,
        1,
        "a second allocation adds exactly one poll (got {})",
        delta2 - delta
    );
    // The fast path: the flag clear, no stub entry, same answer.
    let (got_fast, delta_fast) = polls_fast_path(code_body(&compiled));
    assert_eq!(got_fast, 7, "the fast path answers 7 too");
    assert_eq!(delta_fast, 0, "the fast path enters the stub zero times");
}

/// The `<main>` body of a compiled program.
fn code_body(c: &Compiled) -> &CompiledCode {
    c.body("<main>")
}

// ---------------------------------------------------------------------------
// 2. every loop back edge
// ---------------------------------------------------------------------------

#[test]
fn every_loop_back_edge_polls_once_per_iteration() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let small = compile_program(&loop_only(16));
    let (name, code) = small.named();

    let loops = records_of_kind(code, SafepointKind::LoopPoll);
    assert_eq!(
        loops.len(),
        1,
        "{name}: exactly one back-edge poll, got {}",
        loops.len()
    );
    assert_poll_bytes(code, loops[0].pc, "back-edge poll");
    assert!(
        records_of_kind(code, SafepointKind::Allocation).is_empty(),
        "{name}: a loop-only body carries no allocation poll"
    );
    assert!(
        records_of_kind(code, SafepointKind::FunctionEntry).is_empty(),
        "{name}: a loop-only body carries no entry poll"
    );
    assert!(poll_site_recorded(PollLocation::LoopBackedge));

    // The poll count scales exactly with the trip count: each iteration
    // traverses the back edge once, and the back edge polls once.
    let (got, small_delta) = polls_with_flag_set(code_body(&small));
    assert_eq!(got, 120, "{name}: sum 0..15 is 120");
    let large = compile_program(&loop_only(1600));
    let (got_large, large_delta) = polls_with_flag_set(code_body(&large));
    assert_eq!(got_large, 1_279_200, "sum 0..1599");
    assert_eq!(
        large_delta - small_delta,
        1584,
        "1584 extra iterations add exactly 1584 back-edge polls \
         (small {small_delta}, large {large_delta})"
    );
    // The fast path: no stub entry, same answer.
    let (got_fast, delta_fast) = polls_fast_path(code_body(&small));
    assert_eq!(got_fast, 120, "the fast path answers 120 too");
    assert_eq!(delta_fast, 0, "the fast path enters the stub zero times");
}

// ---------------------------------------------------------------------------
// 3. the function entry
// ---------------------------------------------------------------------------

#[test]
fn the_function_entry_polls_beside_the_stack_guard() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let compiled = compile_program(CALL_ONLY);
    let (name, code) = ("caller", compiled.body("caller"));

    let entries = records_of_kind(code, SafepointKind::FunctionEntry);
    assert_eq!(
        entries.len(),
        1,
        "{name}: exactly one entry poll, got {}",
        entries.len()
    );
    assert_poll_bytes(code, entries[0].pc, "entry poll");
    // The entry poll sits at pc 0's neighbourhood: between the entry
    // parameters and the first op, so it is the body's first poll.
    assert!(
        records_of(code)
            .iter()
            .all(|s| s.kind == SafepointKind::FunctionEntry),
        "{name}: a call-only body carries only the entry poll"
    );
    assert!(poll_site_recorded(PollLocation::FunctionEntry));

    // A calling function's entry poll fires exactly once per call: the same
    // program shape with a non-calling callee has one poll fewer.
    let pure = compile_program(PURE_ONLY);
    let (_, base) = polls_with_flag_set(pure.body("<main>"));
    let (got, delta) = polls_with_flag_set(code_body(&compiled));
    assert_eq!(got, 8, "{name}: leaf(7) is 8");
    assert_eq!(
        delta,
        base + 1,
        "{name}: the callee's entry poll adds exactly one stub entry \
         (baseline {base}, got {delta})"
    );
    let (got_fast, delta_fast) = polls_fast_path(code_body(&compiled));
    assert_eq!(got_fast, 8, "the fast path answers 8 too");
    assert_eq!(delta_fast, 0, "the fast path enters the stub zero times");
}

// ---------------------------------------------------------------------------
// 4. the stack-map handshake
// ---------------------------------------------------------------------------

#[test]
fn the_handshake_scans_and_re_points_exactly_the_mapped_slots() {
    let mut guard = HeapGuard::new();
    let compiled = compile_program(ALL_SITES);
    let (name, code) = ("build", compiled.body("build"));

    // A poll whose record names roots: the loop carries an object across the
    // back edge, so the collector has something to follow there.
    let sp = records_of(code)
        .into_iter()
        .find(|s| !s.gc_map.roots.is_empty())
        .unwrap_or_else(|| panic!("{name}: no poll names a root"));
    let slots = root_slots(&sp);
    assert!(
        !slots.is_empty(),
        "{name}: pc {} names roots but locates none in the frame",
        sp.pc
    );
    // The two independent walks agree: the record's located root offsets are
    // the stack-map entry's spill slots — what the stub actually reads.
    let entry = resolved_entry(code, sp.pc)
        .unwrap_or_else(|| panic!("{name}: pc {} resolves to no stack-map entry", sp.pc));
    assert_eq!(
        entry.pc_offset, sp.pc,
        "{name}: the poll at {} inherited the map at {}",
        sp.pc, entry.pc_offset
    );
    let mut map_slots: Vec<i32> = entry.spill_slots.iter().map(|s| s.offset).collect();
    map_slots.sort_unstable();
    let mut record_slots = slots.clone();
    record_slots.sort_unstable();
    assert_eq!(
        map_slots, record_slots,
        "{name}: the record's located roots and the stack map's spill slots \
         disagree at pc {}",
        sp.pc
    );

    // One young object per mapped slot, each copied by a nursery collection
    // while it is rooted. A from-space address keeps a forwarding pointer to
    // its copy, so a reader that re-points the slot — which is what the stub
    // does — must produce the copy's address.
    let stales: Vec<*mut jx_ir::gc::generational::ObjectHeader> = (0..slots.len())
        .map(|_| {
            let o = guard.heap.allocate(64, 7, 1);
            jx_gc_with_heap(|h| h.add_root(o));
            o
        })
        .collect();
    jx_gc_with_heap(|h| h.collect_nursery());
    let copies: Vec<*mut jx_ir::gc::generational::ObjectHeader> =
        stales.iter().map(|s| guard.heap.nursery.forward_of(*s)).collect();
    for (stale, copy) in stales.iter().zip(copies.iter()) {
        assert_ne!(
            *stale as usize, *copy as usize,
            "the nursery collection did not copy the object, so this test \
             cannot observe a re-point"
        );
        // The collection re-pointed the root list, so the entry to drop is
        // the copy, not the stale address.
        jx_gc_with_heap(|h| h.remove_root(*copy));
    }

    // The frame: every mapped slot holds its own stale address; every other
    // word holds a sentinel that is not a heap pointer at all.
    let mut frame = Frame::new(sp.frame_size);
    for (k, &off) in slots.iter().enumerate() {
        frame.write(off, stales[k] as u64);
    }
    let mapped: Vec<usize> = slots.iter().map(|&off| frame.index(off)).collect();
    for (i, word) in frame.buf.iter_mut().enumerate() {
        if !mapped.contains(&i) {
            *word = 0xDEAD_0000_0000_0000u64 + i as u64;
        }
    }
    let before: Vec<u64> = frame.buf.clone();

    guard.arm();
    let polls = JX_GC_POLL_COUNT.load(Ordering::Relaxed);
    unsafe { jx_gc_safepoint_poll(stub_site(code, sp.pc), frame.ptr() as u64) };
    assert!(
        JX_GC_POLL_COUNT.load(Ordering::Relaxed) > polls,
        "the stub never ran for the poll at pc {}",
        sp.pc
    );

    // Every mapped slot was read and re-pointed at its copy.
    for (k, &off) in slots.iter().enumerate() {
        assert_eq!(
            frame.read(off),
            copies[k] as u64,
            "{name}: pc {} slot {} was not re-pointed — the stub did not read \
             the slot the map names",
            sp.pc,
            off
        );
    }
    // And nothing else in the frame was touched: the stub scanned the map's
    // slots and only those.
    for (i, (&after, &was)) in frame.buf.iter().zip(before.iter()).enumerate() {
        if !mapped.contains(&i) {
            assert_eq!(
                after, was,
                "{name}: pc {} touched frame word {} (offset {}), which the \
                 map does not name",
                sp.pc,
                i,
                (i as isize - frame.frame as isize) * 8
            );
        }
    }
    // The stub refreshes the flag word from the heap's phase, so a finished
    // cycle cannot leave every later poll on the slow path.
    assert_eq!(
        JX_GC_POLL_FLAG.load(Ordering::Acquire) as usize,
        jx_gc_with_heap(|h| h.is_marking() as usize).unwrap_or(0),
        "the stub must refresh the flag word from the heap's phase"
    );
}

#[test]
fn a_null_mapped_slot_is_left_alone() {
    let mut guard = HeapGuard::new();
    let compiled = compile_program(ALL_SITES);
    let (name, code) = ("build", compiled.body("build"));
    let sp = records_of(code)
        .into_iter()
        .find(|s| !s.gc_map.roots.is_empty())
        .unwrap_or_else(|| panic!("{name}: no poll names a root"));
    let slots = root_slots(&sp);
    assert!(!slots.is_empty(), "no located root to test with");

    // A frame whose mapped slots are all null: a dead local, or a value the
    // allocator never homed. The stub must not invent a root from it.
    let mut frame = Frame::new(sp.frame_size);
    for &off in &slots {
        frame.write(off, 0);
    }
    guard.arm();
    let polls = JX_GC_POLL_COUNT.load(Ordering::Relaxed);
    unsafe { jx_gc_safepoint_poll(stub_site(code, sp.pc), frame.ptr() as u64) };
    assert!(
        JX_GC_POLL_COUNT.load(Ordering::Relaxed) > polls,
        "the stub never ran"
    );
    for &off in &slots {
        assert_eq!(frame.read(off), 0, "a null slot must stay null");
    }
    assert_eq!(
        JX_GC_POLL_FLAG.load(Ordering::Acquire) as usize,
        jx_gc_with_heap(|h| h.is_marking() as usize).unwrap_or(0),
        "the stub must refresh the flag word from the heap's phase"
    );
}

// ---------------------------------------------------------------------------
// 5. every poll is a genuine safepoint
// ---------------------------------------------------------------------------

#[test]
fn every_poll_of_every_body_is_a_genuine_safepoint() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let compiled = compile_program(ALL_SITES);
    let mut polls = 0;
    for f in compiled.lowered.functions.iter() {
        let name = f.name.as_str();
        let code = compiled.body(name);
        let records = records_of(code);
        // A body with no allocation, no loop and no call has no poll site and
        // therefore no record — that is correct, not a missing map. `leaf` in
        // this program is exactly that.
        if records.is_empty() {
            continue;
        }
        for sp in &records {
            polls += 1;
            // The record's pc is a poll in the emitted bytes.
            assert_poll_bytes(code, sp.pc, &format!("{name} poll"));
            // Every root has a machine location inside the frame: a value the
            // collector cannot see is a value it can free.
            assert!(
                sp.is_covered(),
                "{name}: pc {} is not covered ({:?})",
                sp.pc,
                sp.root_locations()
            );
            for (v, loc) in sp.root_locations() {
                assert!(
                    !matches!(loc, RootLoc::Const),
                    "{name}: pc {}: root {v:?} has no machine location",
                    sp.pc
                );
                if let RootLoc::Stack(off) = loc {
                    let in_frame = off < 0
                        && off.checked_neg().is_some_and(|bytes| {
                            bytes % 8 == 0 && (bytes as usize) <= sp.frame_size
                        });
                    assert!(
                        in_frame,
                        "{name}: pc {}: root {v:?} slot {off} is outside the \
                         {}-byte frame",
                        sp.pc,
                        sp.frame_size
                    );
                }
            }
            // No root is located twice.
            let mut seen: Vec<VReg> = Vec::new();
            for (v, _) in sp.root_locations() {
                assert!(
                    !seen.contains(&v),
                    "{name}: pc {}: root {v:?} is located twice",
                    sp.pc
                );
                seen.push(v);
            }
            // The poll resolves to its own stack-map entry, never a
            // neighbour's: different branches have different live roots.
            if let Some(entry) = resolved_entry(code, sp.pc) {
                assert_eq!(
                    entry.pc_offset, sp.pc,
                    "{name}: the poll at {} inherited the map at {}",
                    sp.pc, entry.pc_offset
                );
            }
        }
    }
    assert!(polls > 0, "no poll was checked");
    // The program as a whole must trace something.
    let rooted = compiled
        .lowered
        .functions
        .iter()
        .flat_map(|f| records_of(compiled.body(&f.name)))
        .filter(|s| !s.gc_map.roots.is_empty())
        .count();
    assert!(
        rooted >= 1,
        "no poll in the program names a root, so nothing is being traced"
    );
}

#[test]
fn all_four_documented_sites_are_wired() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    // One program carrying all three code sites; the handshake is pinned by
    // the stub tests above.
    let compiled = compile_program(ALL_SITES);
    let (name, code) = ("build", compiled.body("build"));
    let mut kinds: Vec<SafepointKind> = records_of(code).iter().map(|s| s.kind).collect();
    kinds.sort();
    kinds.dedup();
    assert_eq!(
        kinds,
        vec![
            SafepointKind::FunctionEntry,
            SafepointKind::Allocation,
            SafepointKind::LoopPoll,
        ],
        "{name}: the body does not carry all three code poll sites"
    );
    assert!(poll_site_recorded(PollLocation::Allocation));
    assert!(poll_site_recorded(PollLocation::LoopBackedge));
    assert!(poll_site_recorded(PollLocation::FunctionEntry));
}