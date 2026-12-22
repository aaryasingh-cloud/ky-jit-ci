// GC / memory instrumentation for the JX-VM heap (BASELINE M1 "populated
// memory measured").
//
// Richards is the allocation-heavy kernel: a long dispatch loop over a fixed
// task set that allocates packets, task-control blocks and scheduler state on
// every quantum. Running it in-process and reading the heap's diagnostic
// counters answers the memory-growth questions by measurement:
//
//   - how many objects did the workload allocate in total?
//   - how many collections ran, and how many of those compacted?
//   - how much was live / dead at the last collection?
//   - how much arena capacity is retained after the run?
//   - what is the process peak RSS, and where does it live?
//
// The counters themselves live in `runtime::value::GcCounters` and are pure
// diagnostics: nothing in the collector's policy reads them.
//
// WHAT THE MEASUREMENT FOUND (2026-12-01, `--tier=vm-only`, COUNT=250000):
//
//   the old budget was `max(objects, 65536) * 2`, evaluated AFTER a collection
//   had already cut the arena back to the live set — so it was a constant
//   131 072 for every workload whose live set is below 65 536. Richards keeps
//   ~160 objects live, yet its arena oscillated between 160 and 131 071 slots
//   (48 bytes a slot) forever, and every one of those slots also pins a native
//   GC handle (16 bytes). Peak RSS was 132.7 MiB against the reference
//   interpreter's 68.1 MiB.
//
//   sizing the batch from the live set (`clamp(live * 4, 16384, 131072)`) cut
//   peak RSS to 90.4 MiB (1.34x the reference, was 1.95x) and made the run
//   8% FASTER, because the marking work of a cycle is proportional to the batch
//   it admits — the total is invariant, only the retained memory is not.

use jx_ir::frontend;
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::runtime::value::{GcCounters, GcFootprint, RetainedCapacity};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::verify_module;

/// Peak resident set of this process, in KiB (Linux `/proc`).
fn peak_rss_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.trim().trim_end_matches(" kB").trim().parse().unwrap_or(0);
        }
    }
    0
}

fn current_rss_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest.trim().trim_end_matches(" kB").trim().parse().unwrap_or(0);
        }
    }
    0
}

/// Resident bytes grouped by mapping name, biggest first (Linux `/proc`).
/// Answers *where* the RSS lives — the glibc arena, an mmap'd GC space, or the
/// binary — which is the difference between a policy bug and a fixed cost.
fn rss_by_mapping() -> Vec<(String, u64)> {
    let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") else {
        return Vec::new();
    };
    let mut agg: std::collections::BTreeMap<String, u64> = Default::default();
    let mut name = String::new();
    for line in smaps.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() >= 6 && fields[0].contains('-') && !fields[0].contains(':') {
            name = fields[5..].join(" ");
            if name.is_empty() {
                name = "[anon]".to_owned();
            }
        } else if line.starts_with("Rss:") {
            if let Ok(kib) = fields[1].parse::<u64>() {
                *agg.entry(name.clone()).or_default() += kib;
            }
        }
    }
    let mut out: Vec<(String, u64)> = agg.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1));
    out
}

/// Richards' idle-dispatch count, patched down so the default test is fast.
/// `JX_GC_RICHARDS_FULL=1` keeps the benchmark's own value.
fn richards_source() -> String {
    let src = std::fs::read_to_string("bench/richards.js")
        .expect("bench/richards.js must be readable from the crate root");
    if std::env::var_os("JX_GC_RICHARDS_FULL").is_some() {
        return src;
    }
    src.replacen("var COUNT = 2500000;", "var COUNT = 250000;", 1)
}

/// Run one source string to completion on a fresh VM and report the heap's
/// diagnostic snapshot. The VM runs on a large stack exactly as the driver
/// runs it (deep guest recursion must not overflow the test thread).
fn run_and_measure(src: &str) -> Result<(GcCounters, RetainedCapacity, GcFootprint, usize, usize), String> {
    let program = frontend::parse(src)?;
    let lowered = BytecodeLowerer::lower_program(&program).map_err(|e| format!("lower: {e}"))?;
    verify_module(&lowered.module).map_err(|e| format!("verify: {e:?}"))?;

    let src = src.to_string();
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .stack_size(512 * 1024 * 1024)
            .spawn_scoped(scope, move || {
                let mut vm = Interpreter::new();
                vm.run(&lowered.module)?;
                Ok((
                    vm.heap.gc_counters(),
                    vm.heap.retained_capacity(),
                    vm.heap.native_footprint(),
                    vm.heap.object_count(),
                    vm.heap.shape_count(),
                ))
            })
            .map_err(|e| format!("could not spawn the vm thread: {e}"))?;
        handle.join().map_err(|_| "vm thread panicked".to_string())?
    })
}

fn kib(bytes: u64) -> u64 {
    bytes / 1024
}

/// Bytes per arena slot: `PhysicalObjectSlot` carries only a 32-bit
/// family-local index + discriminant (`Legacy(u32)` / `Gc(u32)`); the payload
/// itself lives in the per-family arena (`legacy_objects` / GcHeap), so a
/// retained slot is 8 bytes even though the object it describes is dead.
const SLOT_BYTES: u64 = 8;
/// Bytes per inline field slot (`Value`).
const VALUE_BYTES: u64 = 16;
/// The arena size at which the FIRST collection runs (`value::FIRST_COLLECTION_AT`).
/// It is the bound on the very first allocation batch, before any live set has
/// been measured, so it is the floor under every later budget.
const FIRST_COLLECTION_AT: usize = 1 << 16;

#[test]
fn richards_heap_growth_is_measured() {
    let src = richards_source();
    let (counters, capacity, native, objects, shapes) =
        run_and_measure(&src).expect("richards must run to completion");

    // The workload must actually have allocated — otherwise the numbers below
    // describe an empty heap and prove nothing.
    assert!(
        counters.allocations > 10_000,
        "richards should allocate heavily, saw {}",
        counters.allocations
    );
    assert!(counters.collections > 0, "a long run must collect at least once");

    println!("--- richards VM heap (JX-VM, in-process) ---");
    println!("allocations total      : {}", counters.allocations);
    println!("collections            : {}", counters.collections);
    println!("  compacted            : {}", counters.compactions);
    println!("live at last collection: {}", counters.live_after_last);
    println!("dead at last collection: {}", counters.dead_after_last);
    println!("field slots freed (last): {}", counters.fields_freed_last);
    println!("objects after last coll: {}", counters.objects_after_last);
    println!("budget after last coll : {}", counters.threshold_after_last);
    println!("peak objects (len)     : {}", counters.peak_objects);
    println!("peak objects (capacity): {}", counters.peak_objects_capacity);
    println!("objects at end         : {}", objects);
    println!("shapes at end          : {}", shapes);
    // `PhysicalObjectSlot` is 8 bytes (a 32-bit family index + discriminant);
    // the arena's retained capacity is what a collection leaves behind, so it
    // is the number that has to track the live set.
    println!("retained object slots  : {} ({} KiB)", capacity.object_slots, kib(capacity.object_slots as u64 * SLOT_BYTES));
    println!("retained field slots   : {} ({} KiB)", capacity.field_slots, kib(capacity.field_slots as u64 * VALUE_BYTES));
    println!("retained shape slots   : {}", capacity.shape_slots);
    println!("named-prop entries     : {}", capacity.named_entries);
    println!("accessor entries       : {}", capacity.accessor_entries);
    println!("arguments entries      : {}", capacity.arguments_entries);
    println!("--- native (physical) GC footprint ---");
    println!("native heaps created   : {}", native.heaps_created);
    println!("nursery size (1 space) : {} KiB", native.nursery_size / 1024);
    println!("old-gen size           : {} KiB", native.old_gen_size / 1024);
    println!("peak old-gen used      : {} KiB", native.peak_old_gen_used / 1024);
    println!("peak old-gen live      : {} KiB", native.peak_old_gen_live / 1024);
    println!("peak nursery used      : {} KiB", native.peak_nursery_used / 1024);
    println!("peak handle slots      : {}", native.peak_handle_slots);
    println!("peak legacy roots      : {}", native.peak_legacy_roots);
    println!("peak remembered slots  : {}", native.peak_remembered_slots);
    println!("cumulative bytes alloc : {} MiB", native.bytes_allocated / 1024 / 1024);
    println!("process VmHWM          : {} KiB", peak_rss_kib());
    println!("process VmRSS (now)    : {} KiB", current_rss_kib());

    // Soundness invariant that must hold for ANY policy change: the arena never
    // grows past a budget that bounds it — the initial first-collection
    // threshold (`FIRST_COLLECTION_AT`, 1<<16) caps the very first batch, and
    // every later batch is capped by the budget the previous collection left
    // behind. So a workload whose live set is small cannot retain an
    // ever-growing arena.
    let arena_bound = counters.threshold_after_last.max(FIRST_COLLECTION_AT);
    assert!(
        counters.peak_objects < arena_bound,
        "peak arena {} reached the bound {} that limits it",
        counters.peak_objects,
        arena_bound
    );
    // The budget is sized from the live set, not pinned at a constant. Richards
    // keeps ~160 objects alive across 13 M allocations; a constant budget would
    // hand it a 131 072-slot batch (48 bytes a slot, plus a native handle per
    // object) on every cycle and hold that memory for the whole run.
    assert!(
        counters.threshold_after_last
            <= counters.live_after_last.saturating_mul(4).max(1 << 14),
        "budget {} is not live-set-relative for a live set of {}",
        counters.threshold_after_last,
        counters.live_after_last
    );
}

/// The budget policy must stay amortised: after a collection the next one is
/// at least one full budget away, so collection cost is proportional to the
/// live set rather than to the allocation count.
#[test]
fn collection_budget_is_amortised() {
    let src = richards_source();
    let (counters, _capacity, _native, _objects, _shapes) =
        run_and_measure(&src).expect("richards must run to completion");
    assert!(counters.collections > 0);
    assert!(
        counters.threshold_after_last > counters.objects_after_last,
        "budget {} must exceed the arena it was computed from {}",
        counters.threshold_after_last,
        counters.objects_after_last
    );
}

/// Fast companion to `richards_heap_growth_is_measured`: a short allocation
/// loop, so the native-GC footprint table can be read in seconds instead of
/// minutes. It answers the question the Richards table cannot — whether the
/// VM's resident growth is the *reserved* spaces (nursery / old gen) or the
/// *used* part of them.
#[test]
fn native_footprint_of_a_short_allocation_loop() {
    let src = "for (var i = 0; i < 200000; i++) { var o = {}; o.a = i; o.b = i + 1; }\nprint(\"done\");\n";
    let (counters, capacity, native, objects, shapes) =
        run_and_measure(src).expect("the allocation loop must run to completion");
    println!("--- short allocation loop (200k objects) ---");
    println!("allocations total      : {}", counters.allocations);
    println!("collections            : {}", counters.collections);
    println!("  compacted            : {}", counters.compactions);
    println!("live at last collection: {}", counters.live_after_last);
    println!("objects after last coll: {}", counters.objects_after_last);
    println!("budget after last coll : {}", counters.threshold_after_last);
    println!("peak objects (len)     : {}", counters.peak_objects);
    println!("objects at end         : {}", objects);
    println!("shapes at end          : {}", shapes);
    println!("retained object slots  : {} ({} KiB)", capacity.object_slots, kib(capacity.object_slots as u64 * SLOT_BYTES));
    println!("retained field slots   : {} ({} KiB)", capacity.field_slots, kib(capacity.field_slots as u64 * VALUE_BYTES));
    println!("--- native (physical) GC footprint ---");
    println!("native heaps created   : {}", native.heaps_created);
    println!("nursery size (1 space) : {} KiB", native.nursery_size / 1024);
    println!("old-gen size           : {} KiB", native.old_gen_size / 1024);
    println!("peak old-gen used      : {} KiB", native.peak_old_gen_used / 1024);
    println!("peak old-gen live      : {} KiB", native.peak_old_gen_live / 1024);
    println!("peak nursery used      : {} KiB", native.peak_nursery_used / 1024);
    println!("peak handle slots      : {}", native.peak_handle_slots);
    println!("peak legacy roots      : {}", native.peak_legacy_roots);
    println!("peak remembered slots  : {}", native.peak_remembered_slots);
    println!("cumulative bytes alloc : {} MiB", native.bytes_allocated / 1024 / 1024);
    println!("process VmHWM          : {} KiB", peak_rss_kib());
    println!("process VmRSS (now)    : {} KiB", current_rss_kib());
    println!("--- resident bytes by mapping (top 8) ---");
    for (name, kib) in rss_by_mapping().into_iter().take(8) {
        println!("  {:>8} KiB  {}", kib, name);
    }
}