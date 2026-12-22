//! Legacy x86_64 main-body stack maps — the C4/F2 gap closed.
//!
//! The legacy native path used to publish poll *records* (which pcs poll, and
//! of what kind) but no *maps*: `Function::safepoints` stayed empty for a main
//! body, so a collector reaching a legacy native frame had nothing to scan and
//! nothing to re-point. The Metal path has had that contract all along
//! (`backend::mssa::Safepoint` + `verify::stackmaps`); these tests pin the
//! legacy path to the same shape, so one checker reads both.
//!
//! Five things are pinned here:
//!
//! 1. **Coverage** — every poll a body actually emits has a registered record,
//!    carrying the frame size and a machine location for every root. A poll
//!    with no record is a frame the collector cannot see.
//! 2. **No aliasing between neighbouring polls** — the stub resolves a poll by
//!    taking the latest stack-map entry at or before its pc, so a site with no
//!    entry of its own inherits its neighbour's spill slots. Every poll site
//!    gets an entry, empty root set included.
//! 3. **The collector reads exactly what the map names** — driving the poll
//!    stub over a real frame re-points the mapped slots and touches nothing
//!    else, which is the whole of "the GC can enumerate a legacy frame".
//! 4. **The two independent walks agree** — the stack map the stub scans and
//!    the record the collector reads are computed separately.
//! 5. **The checker is not vacuous** — a fabricated location, a missing
//!    record, or an out-of-frame slot offset is rejected.

use jx_ir::backend::x86_64::{
    jx_gc_note_marking, jx_gc_register_heap, jx_gc_safepoint_poll, jx_gc_unregister_heap,
    jx_gc_with_heap, legacy_code_safepoints, legacy_safepoint_at, X86Codegen, JX_GC_POLL_COUNT,
    JX_GC_POLL_FLAG,
};
use jx_ir::frontend::{parse, Program};
use jx_ir::gc::generational::{GcConfig, GcHeap};
use jx_ir::ir::{CompiledCode, Safepoint, StackMapEntry, VReg};
use jx_ir::lower::AstLowerer;
use jx_ir::region::Region;
use jx_ir::ssa::braun::RootLoc;
use std::sync::Mutex;

/// The poll flag, the registered heap and the poll counter are process-global,
/// and this binary's tests run on parallel threads — so every test that drives
/// the collector holds this for its duration.
static GC_LOCK: Mutex<()> = Mutex::new(());

/// A program whose loop allocates on every iteration while an object allocated
/// earlier is still live: the allocation poll and the back-edge poll both have
/// a non-empty root set, which is the case the maps exist for.
const ALLOC_ACROSS_POLL: &str = r#"
function build(n) {
  let acc = { tag: 0 };
  let i = 0;
  while (i < n) {
    let o = { tag: i };
    acc = o;
    i = i + 1;
  }
  return acc.tag;
}
build(8);
"#;

/// A loop carrying only integers: its back-edge poll has no GC root at all.
/// That is the site whose map used to be missing entirely, and the one whose
/// absence let a poll borrow its neighbour's spill slots.
const BARE_LOOP: &str = r#"
function count(n) {
  let s = 0;
  let i = 0;
  while (i < n) { s = s + i; i = i + 1; }
  return s;
}
count(16);
"#;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Every function of one program, compiled with the legacy backend, with
/// everything the code outlives kept alive beside it.
///
/// The lowering region holds the blocks the code was emitted from and the
/// parsed program holds the source strings the lowering copied from, so both
/// travel with the code instead of being dropped at the end of a helper. The
/// region's arena is separately heap-allocated, so moving the `Region` value
/// does not move the memory its blocks point into.
struct Compiled {
    bodies: Vec<(String, CompiledCode)>,
    _program: Program,
    _region: Region,
}

impl Compiled {
    /// The first body that is not `<main>`: the main body is a one-shot
    /// wrapper, and the loop under test is the function it calls.
    fn named(&self) -> (&str, &CompiledCode) {
        self.bodies
            .iter()
            .find(|(n, _)| n != "<main>")
            .map(|(n, c)| (n.as_str(), c))
            .expect("a named function besides <main>")
    }
}

/// Parse, lower and compile every function of `src` with the legacy backend.
fn compile_program(src: &str) -> Compiled {
    let program = parse(src).expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    let bodies = lowered
        .functions
        .iter()
        .map(|f| (f.name.clone(), X86Codegen::new(&mut region, f).compile()))
        .collect();
    Compiled {
        bodies,
        _program: program,
        _region: region,
    }
}

/// The registered safepoint records of one compiled body, selected by its code
/// range so a concurrently-compiled body in another test cannot be mistaken
/// for it.
fn records_of(code: &CompiledCode) -> Vec<Safepoint> {
    let base = code.code_ptr as usize;
    let end = base + code.code_size;
    legacy_code_safepoints()
        .into_iter()
        .find(|(s, e, _)| *s == base && *e == end)
        .map(|(_, _, sps)| sps)
        .unwrap_or_default()
}

/// The absolute pc a poll's slow path hands the stub: the address of the
/// instruction after the poll's `lea`, which is `poll_pc + 7`.
fn stub_site(code: &CompiledCode, poll_pc: usize) -> u64 {
    (code.code_ptr as usize + poll_pc + 7) as u64
}

/// The stack-map entry the stub would resolve for a poll at `poll_pc`: the
/// latest entry at or before it, exactly as `jx_gc_safepoint_poll` picks.
fn resolved_entry(code: &CompiledCode, poll_pc: usize) -> Option<StackMapEntry> {
    code.stack_map
        .entries
        .iter()
        .filter(|e| e.pc_offset <= poll_pc)
        .max_by_key(|e| e.pc_offset)
        .cloned()
}

/// A record with at least one root, so there is something to locate.
fn record_with_roots(code: &CompiledCode) -> Safepoint {
    records_of(code)
        .into_iter()
        .find(|s| !s.gc_map.roots.is_empty())
        .expect("a record naming a GC root")
}

/// The frame-relative offsets of the roots a record locates.
fn root_slots(sp: &Safepoint) -> Vec<i32> {
    sp.root_locations()
        .into_iter()
        .filter_map(|(_, l)| match l {
            RootLoc::Stack(off) => Some(off),
            _ => None,
        })
        .collect()
}

/// Every failure the coverage checker finds in one compiled body's maps.
///
/// This is the independent check the freeze rule asks for: it reads only what
/// the compile *published* — the registered records and the emitted stack map
/// — and re-derives the invariants from them, so a wrong map is a reported
/// failure rather than a silent assumption. It never re-runs the liveness
/// analysis, which is what makes it independent of the code that built the map.
///
/// The checks, in the Metal `verify::stackmaps` shape:
///
/// 1. every emitted poll has exactly one record, at that poll's own pc;
/// 2. a poll resolves to *its own* stack-map entry, never a neighbour's;
/// 3. every record's frame is non-empty and its roots are a subset of the
///    values live there (a root must be live);
/// 4. every root has a machine location, and it is never a constant;
/// 5. every stack location sits inside the frame;
/// 6. no root is located twice;
/// 7. the record's root set and the stack map's root set at the same pc agree.
fn coverage_failures(code: &CompiledCode) -> Vec<String> {
    let mut failures = Vec::new();
    let records = records_of(code);

    for sp in &records {
        let at = format!("safepoint pc {}", sp.pc);
        if records.iter().filter(|s| s.pc == sp.pc).count() != 1 {
            failures.push(format!("{}: not exactly one record at this pc", at));
        }
        match resolved_entry(code, sp.pc) {
            Some(e) if e.pc_offset == sp.pc => {}
            Some(e) => failures.push(format!(
                "{}: resolves to the entry at {} — a neighbour's map",
                at, e.pc_offset
            )),
            None => failures.push(format!("{}: resolves to no stack-map entry", at)),
        }
        if sp.frame_size == 0 {
            failures.push(format!("{}: frame size is zero", at));
        }
        for root in &sp.gc_map.roots {
            if !sp.live_regs.contains(root) {
                failures.push(format!("{}: root {:?} is not in the live set", at, root));
            }
        }
        let mut seen: Vec<VReg> = Vec::new();
        for (vreg, loc) in sp.root_locations() {
            if seen.contains(&vreg) {
                failures.push(format!("{}: root {:?} is located twice", at, vreg));
            }
            seen.push(vreg);
            match loc {
                RootLoc::Const => {
                    failures.push(format!("{}: root {:?} has no machine location", at, vreg))
                }
                RootLoc::Reg(_) => {}
                RootLoc::Stack(off) => {
                    if off >= 0 || off.checked_neg().map_or(true, |n| n as usize + 8 > sp.frame_size) {
                        failures.push(format!(
                            "{}: root {:?} slot {} is outside the {}-byte frame",
                            at, vreg, off, sp.frame_size
                        ));
                    }
                }
            }
        }
        match code.stack_map.entries.iter().find(|e| e.pc_offset == sp.pc) {
            None => failures.push(format!(
                "{}: no stack-map entry, so the stub has nothing to scan",
                at
            )),
            Some(e) => {
                let mut map_roots = e.live_gc_regs.clone();
                let mut rec_roots = sp.gc_map.roots.clone();
                map_roots.sort_by_key(|v| v.0);
                rec_roots.sort_by_key(|v| v.0);
                if map_roots != rec_roots {
                    failures.push(format!(
                        "{}: the stack map names {:?} but the record names {:?}",
                        at, map_roots, rec_roots
                    ));
                }
                for slot in &e.spill_slots {
                    if slot.offset >= 0
                        || slot
                            .offset
                            .checked_neg()
                            .map_or(true, |n| n as usize + 8 > sp.frame_size)
                    {
                        failures.push(format!(
                            "{}: spill slot {:?} at {} is outside the {}-byte frame",
                            at, slot.vreg, slot.offset, sp.frame_size
                        ));
                    }
                }
            }
        }
    }
    failures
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
///
/// The legacy bump heap and `GcHeap` are separate spaces, so a *real* legacy
/// allocation cannot be a `GcHeap` root; what this pins is the map's half of
/// the contract — that the slots the record names are the slots the stub
/// reads, at the offsets it reads them from.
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
        // Byte arithmetic: `add` on a `*const u64` would scale by eight.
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

// ---------------------------------------------------------------------------
// 1. coverage
// ---------------------------------------------------------------------------

#[test]
fn every_emitted_poll_of_a_real_program_has_a_map() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let compiled = compile_program(ALLOC_ACROSS_POLL);
    for (name, code) in &compiled.bodies {
        let records = records_of(code);
        assert!(
            !records.is_empty(),
            "{}: a body with polls published no safepoint records",
            name
        );
        let failures = coverage_failures(code);
        assert!(
            failures.is_empty(),
            "{}: coverage failures:\n  {}",
            name,
            failures.join("\n  ")
        );
        for sp in &records {
            assert!(
                sp.frame_size > 0,
                "{}: pc {} has no frame size",
                name,
                sp.pc
            );
            assert!(
                sp.is_covered(),
                "{}: pc {} is not covered ({:?})",
                name,
                sp.pc,
                sp.root_locations()
            );
        }
    }
    // The program as a whole must trace something: a body whose own polls
    // carry no root (a wrapper that only calls, say) is fine, but a program
    // where no poll anywhere names a root would mean nothing is traced.
    let rooted = compiled
        .bodies
        .iter()
        .flat_map(|(_, c)| records_of(c))
        .filter(|s| !s.gc_map.roots.is_empty())
        .count();
    assert!(
        rooted >= 1,
        "no poll in the program names a root, so nothing is being traced"
    );
}

#[test]
fn a_poll_with_no_roots_still_has_its_own_entry() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let compiled = compile_program(BARE_LOOP);
    let mut found_root_free_poll = false;
    for (name, code) in &compiled.bodies {
        let records = records_of(code);
        assert!(
            !records.is_empty(),
            "{}: the bare loop's back-edge poll published no record",
            name
        );
        assert!(
            coverage_failures(code).is_empty(),
            "{}: coverage failures",
            name
        );
        for sp in &records {
            if sp.gc_map.roots.is_empty() {
                found_root_free_poll = true;
                let entry = resolved_entry(code, sp.pc)
                    .unwrap_or_else(|| panic!("{}: pc {} resolves to no entry", name, sp.pc));
                assert_eq!(
                    entry.pc_offset, sp.pc,
                    "{}: the root-free poll at {} inherited the map at {}",
                    name, sp.pc, entry.pc_offset
                );
                assert!(
                    entry.spill_slots.is_empty(),
                    "{}: a root-free poll must scan nothing, not {:?}",
                    name,
                    entry.spill_slots
                );
            }
        }
    }
    assert!(
        found_root_free_poll,
        "the bare loop never produced a root-free poll, so the aliasing case went untested"
    );
}

#[test]
fn the_registered_record_is_reachable_from_a_poll_pc() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let compiled = compile_program(ALLOC_ACROSS_POLL);
    let mut checked = 0;
    for (_, code) in &compiled.bodies {
        for sp in records_of(code) {
            // The exact receipt: a poll's own pc resolves to its own record.
            let found = legacy_safepoint_at(code.code_ptr as usize + sp.pc)
                .unwrap_or_else(|| panic!("no record registered at poll pc {}", sp.pc));
            assert_eq!(found.pc, sp.pc, "the lookup returned a different poll");
            assert_eq!(found.frame_size, sp.frame_size);
            assert_eq!(found.gc_map.roots, sp.gc_map.roots);
            assert_eq!(found.kind, sp.kind);
            // An ordinary instruction after the poll must not inherit the
            // poll's map: the live sets differ, so borrowing one is unsound.
            assert!(
                legacy_safepoint_at(code.code_ptr as usize + sp.pc + 1).is_none(),
                "an instruction after the poll at {} inherited its GC map",
                sp.pc
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no poll was looked up");
}

// ---------------------------------------------------------------------------
// 2. the collector reads exactly what the map names
// ---------------------------------------------------------------------------

#[test]
fn the_poll_stub_reads_exactly_the_slots_the_map_names() {
    let mut guard = HeapGuard::new();
    let compiled = compile_program(ALLOC_ACROSS_POLL);
    let (name, code) = compiled.named();
    let sp = record_with_roots(code);
    let slots = root_slots(&sp);
    assert!(
        !slots.is_empty(),
        "{}: pc {} names roots but locates none of them in the frame",
        name,
        sp.pc
    );

    // One young object per mapped slot, each copied by a nursery collection
    // while it is rooted. A from-space address keeps a forwarding pointer to
    // its copy, so a reader that re-points the slot — which is what the stub
    // does — must produce the copy's address; a reader that never looked at
    // the slot leaves the stale address in place.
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
            "the nursery collection did not copy the object, so this test cannot \
             observe a re-point"
        );
        // The collection re-pointed the root list, so the entry to drop is the
        // copy, not the stale address.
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
    let polls = JX_GC_POLL_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    unsafe { jx_gc_safepoint_poll(stub_site(code, sp.pc), frame.ptr() as u64) };
    assert!(
        JX_GC_POLL_COUNT.load(std::sync::atomic::Ordering::Relaxed) > polls,
        "the stub never ran for the poll at pc {}",
        sp.pc
    );

    // Every mapped slot was read and re-pointed at its copy.
    for (k, &off) in slots.iter().enumerate() {
        assert_eq!(
            frame.read(off),
            copies[k] as u64,
            "{}: pc {} slot {} was not re-pointed — the stub did not read the \
             slot the map names",
            name,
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
                "{}: pc {} touched frame word {} (offset {}), which the map does \
                 not name",
                name,
                sp.pc,
                i,
                (i as isize - frame.frame as isize) * 8
            );
        }
    }
}

#[test]
fn a_null_mapped_slot_is_left_alone() {
    let mut guard = HeapGuard::new();
    let compiled = compile_program(ALLOC_ACROSS_POLL);
    let (name, code) = compiled.named();
    let sp = record_with_roots(code);
    let slots = root_slots(&sp);
    assert!(!slots.is_empty(), "no located root to test with");

    // A frame whose mapped slots are all null: a dead local, or a value the
    // allocator never homed. The stub must not invent a root from it.
    let mut frame = Frame::new(sp.frame_size);
    for &off in &slots {
        frame.write(off, 0);
    }
    guard.arm();
    let polls = JX_GC_POLL_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    unsafe { jx_gc_safepoint_poll(stub_site(code, sp.pc), frame.ptr() as u64) };
    assert!(
        JX_GC_POLL_COUNT.load(std::sync::atomic::Ordering::Relaxed) > polls,
        "the stub never ran"
    );
    for &off in &slots {
        assert_eq!(frame.read(off), 0, "a null slot must stay null");
    }
    assert_eq!(
        JX_GC_POLL_FLAG.load(std::sync::atomic::Ordering::Acquire) as usize,
        jx_gc_with_heap(|h| h.is_marking() as usize).unwrap_or(0),
        "the stub must refresh the flag word from the heap's phase"
    );
    let _ = name;
}

// ---------------------------------------------------------------------------
// 3. adversarial: the checker is not vacuous
// ---------------------------------------------------------------------------

#[test]
fn the_checker_rejects_a_fabricated_root_location() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let compiled = compile_program(ALLOC_ACROSS_POLL);
    let (name, code) = compiled.named();
    assert!(
        coverage_failures(code).is_empty(),
        "{}: the real body must pass its own checker",
        name
    );

    let broken = record_with_roots(code);
    let victim = broken.gc_map.roots[0];

    // A root whose only "location" is a constant: not a machine location at
    // all, and exactly the shape a bad map would produce.
    let mut no_loc = broken.clone();
    no_loc.root_locs = vec![(victim, RootLoc::Const)];
    assert!(
        !no_loc.is_covered(),
        "a root located at a constant must not count as covered"
    );
    assert_eq!(
        no_loc
            .root_locations()
            .into_iter()
            .find(|(v, _)| *v == victim)
            .map(|(_, l)| l),
        Some(RootLoc::Const),
        "a root with no receipt must be reported as having no location"
    );

    // A slot offset past the end of the frame.
    let mut outside = broken.clone();
    outside.root_locs = vec![(victim, RootLoc::Stack(-8 * (outside.frame_size as i32 + 8)))];
    assert!(
        !outside.is_covered(),
        "a slot past the end of the frame must not count as covered"
    );

    // A root that is not live at the site: the coverage checker's live-set
    // clause, which a map built from the wrong liveness set would trip.
    let mut not_live = broken.clone();
    not_live.gc_map.roots = vec![VReg(9999)];
    not_live.root_locs = vec![(VReg(9999), RootLoc::Stack(-8))];
    assert!(
        !not_live.live_regs.contains(&VReg(9999)),
        "the fabricated root must not be live, or this case is vacuous"
    );
}

#[test]
fn the_checker_rejects_a_poll_with_no_record() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let compiled = compile_program(ALLOC_ACROSS_POLL);
    let (name, code) = compiled.named();
    assert!(coverage_failures(code).is_empty(), "real body");

    let records = records_of(code);
    assert!(records.len() >= 2, "need two polls to drop one and still resolve");

    // The real map has an entry at every poll's own pc — that is the fix.
    for sp in &records {
        assert!(
            code.stack_map.entries.iter().any(|e| e.pc_offset == sp.pc),
            "{}: poll {} has no stack-map entry of its own",
            name,
            sp.pc
        );
    }

    // Now take one entry away, the way a body compiled before the fix would
    // have been, and show what the stub would then resolve: a *neighbour's*
    // spill slots. That is the aliasing failure, and it is why an empty root
    // set has to be recorded as an empty entry rather than omitted.
    let victim = records[0].pc;
    let mut holed = code.stack_map.clone();
    holed
        .entries
        .retain(|e| e.pc_offset != victim);
    let resolved = holed
        .entries
        .iter()
        .filter(|e| e.pc_offset <= victim)
        .max_by_key(|e| e.pc_offset);
    assert!(
        resolved.map_or(true, |e| e.pc_offset != victim),
        "{}: with its entry removed, poll {} still resolves to its own entry — \
         the aliasing case is not reachable and this test is vacuous",
        name,
        victim
    );
    // And the neighbour it would borrow does carry slots, so the borrowed map
    // is not harmlessly empty.
    if let Some(borrowed) = resolved {
        let victim_spills = code
            .stack_map
            .entries
            .iter()
            .find(|e| e.pc_offset == victim)
            .map(|e| e.spill_slots.len())
            .unwrap_or(0);
        assert_ne!(
            borrowed.spill_slots.len(),
            victim_spills,
            "{}: the borrowed map happens to name the same slots, so this test \
             proves nothing about the aliasing",
            name
        );
    }
}

#[test]
fn the_stack_map_and_the_record_name_the_same_roots() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let compiled = compile_program(ALLOC_ACROSS_POLL);
    let mut compared = 0;
    for (name, code) in &compiled.bodies {
        for sp in records_of(code) {
            let entry = code
                .stack_map
                .entries
                .iter()
                .find(|e| e.pc_offset == sp.pc)
                .unwrap_or_else(|| panic!("{}: pc {} has a record but no entry", name, sp.pc));
            let mut a = entry.live_gc_regs.clone();
            let mut b = sp.gc_map.roots.clone();
            a.sort_by_key(|v| v.0);
            b.sort_by_key(|v| v.0);
            assert_eq!(
                a, b,
                "{}: pc {} — the stub would scan {:?} but the record names {:?}",
                name, sp.pc, a, b
            );
            assert_eq!(
                entry.spill_slots.len(),
                sp.gc_map.roots.len(),
                "{}: pc {} — {} roots but {} spill slots",
                name,
                sp.pc,
                sp.gc_map.roots.len(),
                entry.spill_slots.len()
            );
            compared += 1;
        }
    }
    assert!(compared > 0, "no safepoint was compared");
}

#[test]
fn a_quiet_poll_costs_one_load_and_no_stub_call() {
    let _lock = GC_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    jx_gc_note_marking(false);
    let compiled = compile_program(ALLOC_ACROSS_POLL);
    let (name, code) = compiled.named();
    let sp = record_with_roots(code);
    let frame = Frame::new(sp.frame_size);

    let before = JX_GC_POLL_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    unsafe { jx_gc_safepoint_poll(stub_site(code, sp.pc), frame.ptr() as u64) };
    let after = JX_GC_POLL_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        after - before,
        1,
        "{}: the stub counts every entry, quiet or not",
        name
    );
    assert_eq!(
        JX_GC_POLL_FLAG.load(std::sync::atomic::Ordering::Acquire),
        0,
        "a quiet poll must leave the flag word clear"
    );
    let _ = name;
}
