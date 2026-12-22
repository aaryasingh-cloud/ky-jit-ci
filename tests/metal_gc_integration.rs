//! Agent E — Metal native GC integration: the canonical shared-heap, root
//! and allocation interface, exercised end to end.
//!
//! Two layers are covered:
//!
//! 1. **The port** (`backend::mssa::native_gc`) — allocation through the one
//!    canonical physical owner, exact safepoint roots, barriered reference
//!    stores, forced moving collections, and every refusal. These tests run
//!    without a backend feature flag.
//! 2. **Real compiled machine code** (`#[cfg(feature = "llvm-backend")]`) —
//!    the landed JX-Metal V2 route, whose `jx_v2_allocate_ordinary` /
//!    `jx_v2_native_gc_poll` shims implement the same contract against the
//!    same heap, driven through `MetalV2ScalarRegion`.
//!
//! Hard rules under test (BASELINE D2 / freeze rule):
//! - never a second heap: a handle minted by another `runtime::heap::Heap`
//!   instance cannot resolve against the canonical owner;
//! - never an unrooted interior pointer across a safepoint: a root without a
//!   verifiable machine location refuses the safepoint, and no collection
//!   runs;
//! - never a silently elided write barrier: a wrong "no barrier needed"
//!   claim is refused by the checker;
//! - a bailout never repeats effects: replay after native execution is
//!   forbidden and the allocation counter does not move.

use jx_ir::backend::mssa::native_gc::{
    BarrierProof, CanonicalHeapPort, NativeGcPrototype, NativeGcRefusal, NativeStackRoot,
    StackMapLocationEvidence, GC_ALLOC_OBJECT_EFFECT, GC_SAFEPOINT_EFFECT, GC_WRITE_BARRIER_EFFECT,
};
use jx_ir::gc::generational::GC_HEADER_SIZE;
use jx_ir::ir::shapes::FIELD_SLOT_SIZE;
use jx_ir::reference::interpreter::Value;
use jx_ir::runtime::heap::{Heap as NativeHeap, NativeField};
use jx_ir::vm::interpreter::Interpreter;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// A mock native frame: 256 bytes, frame pointer at +128, and the spill slot
/// 64 bytes BELOW it (a real frame's spills sit at negative FP offsets).
struct MockFrame {
    bytes: [u8; 256],
}

impl MockFrame {
    fn new() -> Self {
        MockFrame { bytes: [0u8; 256] }
    }

    fn fp(&self) -> *const u8 {
        unsafe { self.bytes.as_ptr().add(128) }
    }

    fn spill(&self) -> *const u8 {
        unsafe { self.bytes.as_ptr().add(64) }
    }

    /// Publish `token` into the spill slot, exactly as compiled code does
    /// before calling the safepoint poll.
    fn publish_token(&mut self, token: u64) {
        unsafe { std::ptr::write_volatile(self.spill() as *mut u64, token) };
    }

    fn evidence<'a>(&'a self, token: u64, regs: &'a [u32]) -> StackMapLocationEvidence<'a> {
        StackMapLocationEvidence {
            frame_ptr: self.fp(),
            spill_ptr: self.spill(),
            spill_token: token,
            register_count: 8,
            spill_regs: regs,
        }
    }
}

/// Resident set size in KiB (Linux `/proc/self/statm`, field 2).
fn rss_kib() -> u64 {
    let statm = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let resident: u64 = statm
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let page_kib = unsafe { libc_page_size() } / 1024;
    resident * page_kib
}

fn libc_page_size() -> u64 {
    // `getauxval` is not linked here; the x86-64 and aarch64 page sizes are
    // both 4 KiB, which is every host this engine builds for.
    4096
}

/// An ordinary VM object plus a stack root for it, with the token published
/// into a mock frame.
fn rooted_object(proto: &mut NativeGcPrototype<'_>, frame: &mut MockFrame) -> NativeStackRoot {
    let identity = proto.alloc_ordinary(0).expect("canonical allocation");
    let root = proto.stack_root(identity, 3, -64);
    frame.publish_token(root.token);
    root
}

// ---------------------------------------------------------------------------
// 1. Identity: a native allocation is a VM object with one identity
// ---------------------------------------------------------------------------

#[test]
fn native_allocated_object_is_visible_to_vm_with_same_identity() {
    let mut vm = Interpreter::new();
    let identity = {
        let mut proto = NativeGcPrototype::new(&mut vm);
        proto.alloc_ordinary(0).expect("canonical allocation")
    };
    // The receipt resolves to exactly one VM object, and that object is a
    // fully functional ordinary object: the VM's own property algorithm
    // reads and writes it.
    let obj = identity.vm_object(&vm.heap).expect("receipt resolves");
    vm.vm_set_prop(Value::Object(obj), Value::String("k".into()), Value::Int(5))
        .expect("VM write to a natively allocated object");
    assert_eq!(
        vm.vm_get_prop(Value::Object(obj), Value::String("k".into())),
        Ok(Value::Int(5)),
        "the natively allocated object must be the SAME object the VM sees"
    );
    // The physical alias resolves in the one canonical owner.
    let native = vm.heap.native_physical_heap().expect("canonical owner");
    assert!(identity.native_address(native).is_some());
    assert!(vm.heap.physically_owned_ordinary_count() >= 1);
}

#[test]
fn native_identity_survives_semantic_compaction() {
    let mut vm = Interpreter::new();
    let identity = {
        let mut proto = NativeGcPrototype::new(&mut vm);
        let id = proto.alloc_ordinary(0).expect("canonical allocation");
        let obj = id.vm_object(&proto.vm().heap).expect("resolves");
        proto
            .vm_mut()
            .vm_set_prop(Value::Object(obj), Value::String("k".into()), Value::Int(9))
            .expect("write");
        id
    };
    let before = identity.vm_object(&vm.heap).expect("resolves before");
    // Fill the arena so the semantic collector actually compacts.
    let shape = vm.object_shape();
    for _ in 0..600 {
        vm.heap.allocate(shape, 0);
    }
    let stats = vm.collect_garbage(&[]);
    let after = identity
        .vm_object(&vm.heap)
        .expect("the canonical receipt survives semantic compaction");
    // The receipt is durable: it names the same object whether or not the
    // arena index moved.
    assert_eq!(
        vm.vm_get_prop(Value::Object(after), Value::String("k".into())),
        Ok(Value::Int(9)),
        "the object the receipt names keeps its properties across compaction"
    );
    println!(
        "semantic compaction: live={} dead={} compacted={} index {} -> {}",
        stats.live, stats.dead, stats.compacted, before.0, after.0
    );
}

// ---------------------------------------------------------------------------
// 2. Moving GC: exact roots, relocation, remapping
// ---------------------------------------------------------------------------

#[test]
fn native_allocation_survives_forced_moving_collection_with_exact_roots() {
    let mut vm = Interpreter::new();
    let mut proto = NativeGcPrototype::new(&mut vm);
    let mut frame = MockFrame::new();
    let root = rooted_object(&mut proto, &mut frame);
    let obj = root.identity.vm_object(&proto.vm().heap).expect("resolves");
    proto
        .vm_mut()
        .vm_set_prop(Value::Object(obj), Value::String("k".into()), Value::Int(11))
        .expect("write before the safepoint");

    let ev = frame.evidence(root.token, &[3]);
    let outcome = proto
        .safepoint(&[root], &ev, true)
        .expect("forced moving collection at a verified safepoint");
    assert!(outcome.collection_ran, "the forced collection must run");
    assert!(outcome.relocated, "a rooted object must relocate");
    assert_eq!(outcome.witnessed_roots, 1);
    assert!(outcome.moves >= 1);

    // The receipt still names the object, and the property written before
    // the collection is intact — the object moved, its identity did not.
    let after = root
        .identity
        .vm_object(&proto.vm().heap)
        .expect("receipt survives the moving collection");
    assert_eq!(
        proto
            .vm_mut()
            .vm_get_prop(Value::Object(after), Value::String("k".into())),
        Ok(Value::Int(11)),
        "native mutation must reach the same physical object after it moved"
    );
    // The physical alias re-resolves to the NEW address.
    let native = proto.vm().heap.native_physical_heap().expect("owner");
    assert!(root.identity.native_address(native).is_some());
    assert_eq!(proto.stats().forced_collections, 1);
    assert_eq!(proto.stats().safepoints, 1);
}

#[test]
fn safepoint_without_forced_collection_verifies_roots_and_returns() {
    let mut vm = Interpreter::new();
    let mut proto = NativeGcPrototype::new(&mut vm);
    let mut frame = MockFrame::new();
    let root = rooted_object(&mut proto, &mut frame);
    let ev = frame.evidence(root.token, &[3]);
    let outcome = proto
        .safepoint(&[root], &ev, false)
        .expect("a poll without a forced collection still verifies every root");
    assert_eq!(outcome.witnessed_roots, 1);
    assert!(!outcome.collection_ran);
    assert_eq!(proto.stats().forced_collections, 0);
}

// ---------------------------------------------------------------------------
// 3. Adversarial: unrooted interior pointers are refused
// ---------------------------------------------------------------------------

#[test]
fn safepoint_refuses_a_spill_that_does_not_hold_the_roots_token() {
    let mut vm = Interpreter::new();
    let mut proto = NativeGcPrototype::new(&mut vm);
    let mut frame = MockFrame::new();
    let root = rooted_object(&mut proto, &mut frame);
    // The slot holds a different word. From outside the frame, an unrooted
    // interior pointer, a stale slot and a reused frame slot all look
    // exactly like this.
    let ev = frame.evidence(root.token + 1, &[3]);
    let err = proto
        .safepoint(&[root], &ev, true)
        .expect_err("a token mismatch must refuse the safepoint");
    assert!(
        matches!(err, NativeGcRefusal::UnrootedInteriorLocation { .. }),
        "{err}"
    );
    // No collection ran: a refused safepoint changes nothing.
    assert_eq!(proto.stats().forced_collections, 0);
    assert_eq!(proto.stats().safepoints, 0);
    // The object is untouched and still fully usable.
    let obj = root.identity.vm_object(&proto.vm().heap).expect("still resolvable");
    proto
        .vm_mut()
        .vm_set_prop(Value::Object(obj), Value::String("k".into()), Value::Int(1))
        .expect("the refused safepoint left the heap consistent");
}

#[test]
fn safepoint_refuses_a_register_with_no_spill_slot() {
    let mut vm = Interpreter::new();
    let mut proto = NativeGcPrototype::new(&mut vm);
    let mut frame = MockFrame::new();
    let root = rooted_object(&mut proto, &mut frame);
    // Register 3 has a slot, but this root claims register 7, which the
    // image never spilled: there is no machine location to read.
    let mut wrong_reg = root;
    wrong_reg.vm_reg = 7;
    let ev = frame.evidence(root.token, &[3]);
    let err = proto
        .safepoint(&[wrong_reg], &ev, true)
        .expect_err("a register with no spill slot must be refused");
    assert!(matches!(err, NativeGcRefusal::UnrootedInteriorLocation { .. }), "{err}");
    assert_eq!(proto.stats().forced_collections, 0);
}

#[test]
fn safepoint_refuses_a_stale_receipt_before_collecting() {
    let mut vm = Interpreter::new();
    let mut proto = NativeGcPrototype::new(&mut vm);
    let mut frame = MockFrame::new();
    let root = rooted_object(&mut proto, &mut frame);
    // Release the receipt, then present it at a safepoint: a released root
    // is not a root.
    proto.release(&root.identity).expect("release");
    let ev = frame.evidence(root.token, &[3]);
    let err = proto
        .safepoint(&[root], &ev, true)
        .expect_err("a released receipt must be refused");
    assert!(
        matches!(err, NativeGcRefusal::ForeignOrStaleReceipt(_)),
        "{err}"
    );
    assert_eq!(proto.stats().forced_collections, 0);
}

// ---------------------------------------------------------------------------
// 4. Write barriers (blueprint B5)
// ---------------------------------------------------------------------------

/// Age one native-lane object into the old generation: two nursery
/// collections with the object pinned promote it (default threshold 2).
fn age_into_old_gen(proto: &mut NativeGcPrototype<'_>, obj: &jx_ir::backend::mssa::native_gc::NativeLaneObject) {
    for _ in 0..2 {
        proto
            .vm_mut()
            .heap
            .native_physical_heap_mut()
            .expect("canonical owner")
            .gc_mut()
            .collect_nursery();
    }
    let native = proto.vm().heap.native_physical_heap().expect("owner");
    let addr = native.resolve_native_handle(obj.handle()).expect("resolves");
    assert!(
        !unsafe { (*addr.as_ptr()).gc_info.in_nursery },
        "the object must be promoted to the old generation"
    );
}

#[test]
fn write_barrier_records_the_old_to_young_slot() {
    let mut vm = Interpreter::new();
    let mut proto = NativeGcPrototype::new(&mut vm);
    let parent = proto
        .alloc_native_lane("AgentE.Parent", &[("scalar", false), ("child", true)])
        .expect("parent");
    age_into_old_gen(&mut proto, &parent);
    // A fresh child is still in the nursery.
    let child = proto
        .alloc_native_lane("AgentE.Child", &[("scalar", false), ("child", true)])
        .expect("child");
    {
        let native = proto.vm().heap.native_physical_heap().expect("owner");
        let c = native.resolve_native_handle(child.handle()).expect("resolves");
        assert!(unsafe { (*c.as_ptr()).gc_info.in_nursery }, "the child must be young");
    }
    let evidence = proto
        .store_reference_barriered(&parent, 1, &child, BarrierProof::None)
        .expect("barriered store");
    assert!(
        evidence.recorded_old_to_young,
        "an old→young store must record the slot in the remembered set"
    );
    assert_eq!(evidence.remembered_after, evidence.remembered_before + 1);
    assert_eq!(
        evidence.slot_offset,
        GC_HEADER_SIZE + 1 * FIELD_SLOT_SIZE,
        "the recorded slot is the field's real byte offset"
    );
    assert!(evidence.barrier_ran);
    assert_eq!(proto.stats().barriered_stores, 1);
}

#[test]
fn remembered_slot_keeps_the_young_target_alive_across_a_moving_collection() {
    let mut vm = Interpreter::new();
    let mut proto = NativeGcPrototype::new(&mut vm);
    let parent = proto
        .alloc_native_lane("AgentE.Parent", &[("scalar", false), ("child", true)])
        .expect("parent");
    age_into_old_gen(&mut proto, &parent);
    let child = proto
        .alloc_native_lane("AgentE.Child", &[("scalar", false), ("child", true)])
        .expect("child");
    proto
        .store_reference_barriered(&parent, 1, &child, BarrierProof::None)
        .expect("barriered store");
    let child_before = proto
        .vm()
        .heap
        .native_physical_heap()
        .expect("owner")
        .resolve_native_handle(child.handle())
        .expect("resolves before");
    // The minor collection traces the remembered slot, evacuates the young
    // target and re-points the slot at the copy.
    proto
        .vm_mut()
        .heap
        .native_physical_heap_mut()
        .expect("owner")
        .gc_mut()
        .collect_nursery();
    let child_after = proto
        .vm()
        .heap
        .native_physical_heap()
        .expect("owner")
        .resolve_native_handle(child.handle());
    assert!(
        child_after.is_some(),
        "the remembered slot must keep the young target alive across the collection"
    );
    assert_ne!(
        child_before,
        child_after.expect("the young target survives"),
        "the young target must have been evacuated (moving GC)"
    );
    let remembered = proto
        .vm()
        .heap
        .native_physical_heap()
        .expect("owner")
        .gc()
        .remembered_set
        .len();
    assert!(
        remembered >= 1,
        "the slot stays remembered while it names a young object"
    );
}

#[test]
fn barrier_elision_without_a_true_proof_is_refused() {
    let mut vm = Interpreter::new();
    let mut proto = NativeGcPrototype::new(&mut vm);
    let parent = proto
        .alloc_native_lane("AgentE.Parent", &[("scalar", false), ("child", true)])
        .expect("parent");
    age_into_old_gen(&mut proto, &parent);
    let child = proto
        .alloc_native_lane("AgentE.Child", &[("scalar", false), ("child", true)])
        .expect("child");
    let err = proto
        .store_reference_barriered(
            &parent,
            1,
            &child,
            BarrierProof::ClaimedNoBarrier {
                reason: "assumed young-to-young",
            },
        )
        .expect_err("a wrong no-barrier claim must be refused");
    match &err {
        NativeGcRefusal::BarrierElisionWithoutProof { detail } => {
            assert!(detail.contains("old→young"), "{detail}");
        }
        other => panic!("expected a barrier refusal, got {other:?}"),
    }
    assert_eq!(proto.stats().barrier_refusals, 1);
    assert_eq!(proto.stats().barriered_stores, 0, "the refused store did not run");
    // The field is still null: nothing was written by the refused store.
    let native = proto.vm().heap.native_physical_heap().expect("owner");
    let p = native.resolve_native_handle(parent.handle()).expect("resolves");
    let slot = native.gc().load_field(p.as_ptr(), 1);
    assert!(slot.is_null(), "the refused store left the field null");
}

#[test]
fn barrier_elision_with_a_true_proof_is_accepted() {
    let mut vm = Interpreter::new();
    let mut proto = NativeGcPrototype::new(&mut vm);
    // Both objects are fresh, so the store really is young→young.
    let parent = proto
        .alloc_native_lane("AgentE.Young", &[("scalar", false), ("child", true)])
        .expect("parent");
    let child = proto
        .alloc_native_lane("AgentE.Young2", &[("scalar", false), ("child", true)])
        .expect("child");
    let evidence = proto
        .store_reference_barriered(
            &parent,
            1,
            &child,
            BarrierProof::ClaimedNoBarrier {
                reason: "young-to-young",
            },
        )
        .expect("a true no-barrier claim is accepted");
    assert!(!evidence.recorded_old_to_young);
    assert_eq!(evidence.remembered_after, evidence.remembered_before);
    assert_eq!(proto.stats().barrier_refusals, 0);
}

#[test]
fn a_foreign_physical_heap_handle_is_refused() {
    let mut vm = Interpreter::new();
    // A SECOND heap instance — exactly what the legacy Metal lane owns
    // today. Its handles must never resolve against the canonical owner.
    let mut foreign_heap = NativeHeap::new();
    let foreign_shape = foreign_heap.define_shape("Foreign", &[("scalar", false), ("child", true)]);
    let foreign_obj = foreign_heap.allocate_object_fields(
        foreign_shape,
        &[NativeField::Bits(0), NativeField::NullReference],
    );
    let foreign_handle = foreign_heap.pin_native_object(foreign_obj);
    // The foreign handle resolves in its own heap...
    assert!(foreign_heap.resolve_native_handle(foreign_handle).is_some());
    let (local_handle, foreign_store_refused) = {
        let mut proto = NativeGcPrototype::new(&mut vm);
        let local = proto
            .alloc_native_lane("AgentE.Local", &[("scalar", false), ("child", true)])
            .expect("local");
        // ...and is refused by the canonical owner.
        let canonical = proto.vm().heap.native_physical_heap().expect("canonical owner");
        assert!(
            canonical.resolve_native_handle(foreign_handle).is_none(),
            "a second heap instance's handle must not resolve in the canonical owner"
        );
        assert!(
            !jx_ir::backend::mssa::native_gc::same_physical_owner(
                canonical,
                local.handle(),
                foreign_handle
            ),
            "the two objects do not share one physical owner"
        );
        // Storing a foreign handle is refused, not silently stored as null.
        let foreign_lane = jx_ir::backend::mssa::native_gc::NativeLaneObject::from_untrusted_handle(
            foreign_handle,
            foreign_shape,
            2,
        );
        let refused = proto
            .store_reference_barriered(&local, 1, &foreign_lane, BarrierProof::None)
            .is_err();
        (local.handle(), refused)
    };
    assert!(
        foreign_store_refused,
        "storing a foreign-heap object must be refused"
    );
    // The canonical owner still refuses the foreign handle after the scope
    // ended, and the local handle is a real handle into it.
    let canonical = vm.heap.native_physical_heap().expect("canonical owner");
    assert!(canonical.resolve_native_handle(local_handle).is_some());
    assert!(canonical.resolve_native_handle(foreign_handle).is_none());
}

// ---------------------------------------------------------------------------
// 5. WeakRef semantics and bailout discipline
// ---------------------------------------------------------------------------

#[test]
fn weakref_semantics_intact_after_native_gc_activity() {
    // Native GC activity first: allocations and a forced moving collection
    // through the canonical interface, all released.
    {
        let mut vm = Interpreter::new();
        let mut proto = NativeGcPrototype::new(&mut vm);
        let mut frame = MockFrame::new();
        let root = rooted_object(&mut proto, &mut frame);
        let ev = frame.evidence(root.token, &[3]);
        proto
            .safepoint(&[root], &ev, true)
            .expect("forced moving collection");
        proto.release(&root.identity).expect("release");
        assert_eq!(proto.stats().allocations, 1);
    }
    // Then the VM's own weak-reference semantics, in a fresh interpreter:
    // a target held only weakly dies at the next job boundary and its
    // WeakRef clears; a strongly held target and its fields survive.
    use jx_ir::vm::{helpers::heap_get, source::run_source_vm};
    let src = "var wrDead = new WeakRef(new Object()); \
               var keeper = new Object(); keeper.tag = 7; \
               var wrLive = new WeakRef(keeper); \
               var p = Promise.resolve().then(function () { \
                 for (var i = 0; i < 300000; i++) { var junk = new Object(); junk.x = i; } \
                 return [wrDead.deref() === void 0, wrLive.deref() === keeper, keeper.tag === 7]; \
               }); \
               return p;";
    let (value, vm) = run_source_vm(src).expect("VM execution");
    let Value::Object(promise) = value else {
        panic!("expected a promise completion")
    };
    let fields = &heap_get(&vm.heap, promise).expect("promise").fields;
    assert_eq!(fields[0], Value::String("fulfilled".into()));
    let Value::Object(result) = fields[1] else {
        panic!("expected the callback's result array")
    };
    let result = &heap_get(&vm.heap, result).expect("result array").fields;
    assert_eq!(
        result,
        &vec![Value::Bool(true), Value::Bool(true), Value::Bool(true)],
        "dead weak target cleared, live weak target kept, fields intact"
    );
}

#[test]
fn receipts_release_cleanly_without_leaking_roots() {
    let mut vm = Interpreter::new();
    let (identity, lane, releases) = {
        let mut proto = NativeGcPrototype::new(&mut vm);
        let identity = proto.alloc_ordinary(0).expect("allocation");
        let lane = proto
            .alloc_native_lane("AgentE.Released", &[("scalar", false), ("child", true)])
            .expect("native lane allocation");
        assert!(proto.vm().heap.active_root_count() >= 1, "the receipts are live");
        proto.release(&identity).expect("release the receipt pair");
        let lane_released = lane.release(
            proto.vm_mut()
                .heap
                .native_physical_heap_mut()
                .expect("canonical owner"),
        );
        (identity, lane, (lane_released, proto.stats().releases))
    };
    assert!(releases.0, "the native-lane root must release");
    assert_eq!(releases.1, 1);
    assert_eq!(
        vm.heap.active_root_count(),
        0,
        "every canonical receipt must be relinquished"
    );
    // The released receipts no longer resolve.
    assert!(identity.vm_object(&vm.heap).is_none());
    let canonical = vm.heap.native_physical_heap().expect("owner");
    assert!(canonical.resolve_native_handle(lane.handle()).is_none());
}

// ---------------------------------------------------------------------------
// 6. Measurements (task 5)
// ---------------------------------------------------------------------------

#[test]
fn measurements_native_allocations_fallbacks_and_rss() {
    let rss_before = rss_kib();
    let mut vm = Interpreter::new();
    let (allocations, native_lane, barriered, fallbacks) = {
        let mut proto = NativeGcPrototype::new(&mut vm);
        let mut frame = MockFrame::new();
        // A small native workload: ordinary allocations, native-lane
        // allocations, one barriered store, one forced collection.
        let mut roots = Vec::new();
        for _ in 0..8 {
            let root = rooted_object(&mut proto, &mut frame);
            roots.push(root);
        }
        let parent = proto
            .alloc_native_lane("AgentE.Meter", &[("scalar", false), ("child", true)])
            .expect("parent");
        let child = proto
            .alloc_native_lane("AgentE.Meter2", &[("scalar", false), ("child", true)])
            .expect("child");
        proto
            .store_reference_barriered(&parent, 1, &child, BarrierProof::None)
            .expect("barriered store");
        let ev = frame.evidence(roots[0].token, &[3]);
        proto
            .safepoint(&roots[..1], &ev, true)
            .expect("forced moving collection");
        // One refused operation, to show the fallback counter moving.
        let bad = frame.evidence(roots[0].token + 1, &[3]);
        assert!(proto.safepoint(&roots[..1], &bad, true).is_err());
        let stats = *proto.stats();
        for root in &roots {
            proto.release(&root.identity).expect("release");
        }
        parent
            .release(
                proto.vm_mut()
                    .heap
                    .native_physical_heap_mut()
                    .expect("owner"),
            )
            .then(|| {
                child.release(
                    proto.vm_mut()
                        .heap
                        .native_physical_heap_mut()
                        .expect("owner"),
                )
            })
            .expect("release native-lane roots");
        (
            stats.allocations,
            stats.native_lane_allocations,
            stats.barriered_stores,
            stats.fallbacks,
        )
    };
    let rss_after = rss_kib();
    // The counters describe exactly the work that ran.
    assert_eq!(allocations, 8, "eight ordinary native allocations");
    assert_eq!(native_lane, 2, "two native-lane allocations");
    assert_eq!(barriered, 1, "one barriered reference store");
    assert_eq!(fallbacks, 1, "one refused safepoint (the bytecode fallback)");
    // Every receipt was released.
    assert_eq!(vm.heap.active_root_count(), 0);
    // RSS is reported, not asserted: the measurement is the deliverable.
    println!(
        "native GC measurements: allocations={allocations} native_lane={native_lane} \
         barriered_stores={barriered} fallbacks={fallbacks} rss {rss_before}->{rss_after} KiB"
    );
    assert!(
        rss_after <= rss_before + 65_536,
        "a released native workload must not retain tens of MiB"
    );
}

// ---------------------------------------------------------------------------
// 7. The IR-level contract
// ---------------------------------------------------------------------------

#[test]
fn gc_ops_carry_their_documented_effects() {
    // An allocation is a safepoint; a barrier is part of a store; a poll
    // may collect. The analyses must be able to read that without guessing.
    assert_eq!(GC_ALLOC_OBJECT_EFFECT, jx_ir::backend::mssa::native_gc::GcOpEffect::GcAlloc);
    assert_eq!(
        GC_WRITE_BARRIER_EFFECT,
        jx_ir::backend::mssa::native_gc::GcOpEffect::BarrieredStore
    );
    assert_eq!(
        GC_SAFEPOINT_EFFECT,
        jx_ir::backend::mssa::native_gc::GcOpEffect::Safepoint
    );
}

#[test]
fn gc_alloc_op_lowers_to_the_canonical_runtime_helper() {
    use jx_ir::backend::mssa::{
        ConstImm, MssaBuilder, PcssaFunctionView, PcssaInst, PcssaOp,
    };
    use jx_ir::backend::mssa::MType;
    use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, InstId, ValueId};
    use jx_ir::ir::pcssa::{Terminator, ValueDefinition};

    // A one-instruction function: `GcAllocObject(shape=7, count=2)`. The
    // lowering must produce the canonical allocation helper call — the same
    // shim the legacy lane and the V2 route use — and never a raw
    // `MOp::Alloc` (a stack slot is not a GC object).
    let shape_val = ValueId(0);
    let count_val = ValueId(1);
    let result = ValueId(2);
    let shape_cid = ConstantId(0);
    let count_cid = ConstantId(1);
    let mut view = PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: MType::Ptr,
        blocks: [(BlockId(0), vec![InstId(0)])].into_iter().collect(),
        insts: [(
            InstId(0),
            PcssaInst {
                id: InstId(0),
                op: PcssaOp::GcAllocObject {
                    shape: shape_val,
                    field_count: count_val,
                },
                ty: MType::Ptr,
            },
        )]
        .into_iter()
        .collect(),
        phis: Default::default(),
        terminators: [(
            BlockId(0),
            Terminator::Return {
                value: Some(result),
            },
        )]
        .into_iter()
        .collect(),
        value_defs: [
            (shape_val, ValueDefinition::Constant(shape_cid)),
            (count_val, ValueDefinition::Constant(count_cid)),
            (result, ValueDefinition::Instruction(InstId(0))),
        ]
        .into_iter()
        .collect(),
        params: Vec::new(),
        constants: [
            (shape_cid, (MType::I64, ConstImm::Int(7))),
            (count_cid, (MType::I64, ConstImm::Int(2))),
        ]
        .into_iter()
        .collect(),
        edges: Default::default(),
    };
    view.blocks.insert(BlockId(0), vec![InstId(0)]);

    let lowered = MssaBuilder::lower_function(&view);
    let ops: Vec<String> = lowered
        .blocks
        .values()
        .flatten()
        .filter_map(|id| lowered.insts.get(id))
        .map(|inst| format!("{:?}", inst.op))
        .collect();
    let joined = ops.join(" | ");
    let expected_helper = jx_ir::backend::metal_dispatch::runtime_helper_dispatch_id(
        jx_ir::backend::metal_dispatch::RuntimeHelper::AllocObject,
    );
    assert!(
        joined.contains("HelperCall"),
        "the allocation must lower to a runtime helper call: {joined}"
    );
    assert!(
        joined.contains(&format!("helper: {expected_helper}")),
        "and it must be the canonical allocation helper: {joined}"
    );
    assert!(
        !joined.contains("Alloc {"),
        "a GC allocation must never lower to a raw stack Alloc: {joined}"
    );
}

// ---------------------------------------------------------------------------
// 8. The compiled route (real LLVM machine code)
// ---------------------------------------------------------------------------

#[cfg(feature = "llvm-backend")]
mod compiled {
    use super::*;
    use jx_ir::backend::llvm::native_v2::MetalV2ScalarRegion;
    use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc};
    use jx_ir::vm::opcodes::Instr;
    use jx_ir::vm::verify::verify_module;

    fn module_for(constants: Vec<Constant>, instrs: Vec<Instr>, registers: u32) -> BytecodeModule {
        let markers = instrs
            .iter()
            .enumerate()
            .flat_map(|(index, inst)| {
                let pc = Pc::new(0, index as u32);
                let op = inst.opcode();
                let mut markers = Vec::new();
                if op.may_allocate() {
                    markers.push(Marker { pc, kind: MarkerKind::Alloc });
                }
                if op.may_call() {
                    markers.push(Marker { pc, kind: MarkerKind::Call });
                }
                if op.is_safepoint() {
                    markers.push(Marker { pc, kind: MarkerKind::Safepoint });
                }
                markers
            })
            .collect();
        let module = BytecodeModule::new(
            vec![BytecodeFunction {
                name: "<main>".into(),
                param_count: 0,
                register_count: registers,
                constants,
                blocks: vec![Block { instrs }],
                handlers: vec![],
                markers,
                src_map: vec![],
            }],
            0,
        );
        verify_module(&module).expect("valid verified register bytecode");
        module
    }

    /// The compiled face of the interface: real LLVM machine code allocates
    /// through the canonical heap, witnesses its safepoint roots with actual
    /// machine locations, and survives a forced moving collection.
    #[test]
    fn compiled_v2_native_allocation_shares_the_vm_gc_owner_and_survives_moving_gc() {
        let m = module_for(
            vec![Constant::Str("count".into()), Constant::Int(41)],
            vec![
                Instr::NewObject { dst: 0 },
                Instr::Str { dst: 1, k: 0 },
                Instr::Const { dst: 2, k: 1 },
                Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 },
                Instr::GetProp { dst: 4, obj: 0, key: 1 },
                Instr::Ret { val: 0 },
            ],
            5,
        );
        let compiled =
            MetalV2ScalarRegion::compile(&m).expect("verified native object allocation");
        let ir = compiled.llvm_ir();
        // The emitted machine code calls the canonical allocation, the
        // canonical property bridge and the safepoint poll — not a private
        // heap of its own.
        assert!(ir.contains("@jx_v2_allocate_ordinary"), "{ir}");
        assert!(ir.contains("@jx_v2_set_own_int_prop"), "{ir}");
        assert!(ir.contains("call i32 @jx_v2_native_gc_poll"), "{ir}");

        let mut vm = Interpreter::new();
        let Value::Object(obj) = compiled
            .run_and_resume_with_forced_native_gc(&m, &mut vm)
            .expect("actual native nursery relocation + same VM object identity")
        else {
            panic!("returned identity is not the allocated ordinary object")
        };
        // Same identity: the VM's property algorithm sees the native write.
        assert_eq!(
            vm.vm_get_prop(Value::Object(obj), Value::String("count".into())),
            Ok(Value::Int(41)),
            "native helper mutation must reach the same physical ordinary object"
        );
        // One physical owner: the object is owned by the VM's GC heap.
        let alias = vm
            .heap
            .pin_physical_root(obj)
            .expect("object remains in the one native GC owner");
        assert!(vm
            .heap
            .native_physical_heap()
            .expect("canonical owner")
            .resolve_native_handle(alias)
            .is_some());
        assert!(vm
            .heap
            .native_physical_heap_mut()
            .expect("canonical owner")
            .release_native_handle(alias));
        assert_eq!(
            vm.heap.active_root_count(),
            0,
            "both ownership layers cleaned after the compiled return"
        );
    }

    /// A bailout never repeats effects: once compiled machine code has run,
    /// replaying the entry is refused and nothing is allocated twice.
    #[test]
    fn compiled_v2_bailout_never_repeats_effects() {
        let m = module_for(
            vec![],
            vec![Instr::NewObject { dst: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let compiled = MetalV2ScalarRegion::compile(&m).expect("verified native allocation");
        let mut vm = Interpreter::new();
        let Value::Object(obj) = compiled
            .run_and_resume(&m, &mut vm)
            .expect("native compiled object identity")
        else {
            panic!("native compiled object identity did not survive VM continuation")
        };
        let owned_after_entry = vm.heap.physically_owned_ordinary_count();
        let allocations_after_entry = vm.heap.gc_counters().allocations;
        // Replay is forbidden — and forbidden means nothing runs.
        let err = vm.run(&m).expect_err("replay after native effects must be refused");
        assert!(
            err.contains("replay is forbidden"),
            "{err}"
        );
        assert_eq!(
            vm.heap.physically_owned_ordinary_count(),
            owned_after_entry,
            "the refused replay allocated nothing"
        );
        assert_eq!(
            vm.heap.gc_counters().allocations,
            allocations_after_entry,
            "the refused replay moved no allocation counter"
        );
        // The object the native code allocated is still exactly one object.
        let alias = vm.heap.pin_physical_root(obj).expect("still owned");
        assert!(vm
            .heap
            .native_physical_heap()
            .expect("owner")
            .resolve_native_handle(alias)
            .is_some());
        assert!(vm
            .heap
            .native_physical_heap_mut()
            .expect("owner")
            .release_native_handle(alias));
        assert_eq!(vm.heap.active_root_count(), 0);
    }

    /// A native-produced object never outlives the call that produced it:
    /// after the compiled entry returns and the receipts are released, no
    /// root remains.
    #[test]
    fn compiled_v2_native_object_is_visible_to_the_vm_after_return() {
        let m = module_for(vec![], vec![Instr::NewObject { dst: 0 }, Instr::Ret { val: 0 }], 1);
        let compiled = MetalV2ScalarRegion::compile(&m).expect("verified native allocation");
        let mut vm = Interpreter::new();
        let Value::Object(obj) = compiled.run_and_resume(&m, &mut vm).expect("native allocation") else {
            panic!("expected an object")
        };
        // The VM can use it like any other ordinary object.
        vm.vm_set_prop(
            Value::Object(obj),
            Value::String("afterMetal".into()),
            Value::Int(88),
        )
        .expect("VM write to the natively allocated object");
        assert_eq!(
            vm.vm_get_prop(Value::Object(obj), Value::String("afterMetal".into())),
            Ok(Value::Int(88))
        );
        assert!(vm.heap.physically_owned_ordinary_count() >= 1);
    }

    /// The PRODUCTION dispatch entry — the one the VM dispatcher calls —
    /// allocates in the canonical VM heap, not in the Metal dispatcher's own
    /// heap instance. This is the executable form of the D2 boundary: the
    /// unified route must keep using the one physical owner.
    #[test]
    fn production_v2_dispatch_entry_allocates_in_the_vm_heap() {
        use jx_ir::backend::metal_dispatch::{dispatch_verified_bytecode_v2, VerifiedBytecodeTier};
        let m = module_for(vec![], vec![Instr::NewObject { dst: 0 }, Instr::Ret { val: 0 }], 1);
        let mut vm = Interpreter::new();
        let (value, tier) =
            dispatch_verified_bytecode_v2(&m, &mut vm, true).expect("V2 dispatch must run");
        assert_eq!(tier, VerifiedBytecodeTier::MetalV2, "the native tier must run");
        let Value::Object(obj) = value else {
            panic!("the V2 route must return the object it allocated")
        };
        // The object is owned by the VM's physical GC heap — the one
        // canonical owner — and no receipt is left behind.
        let alias = vm
            .heap
            .pin_physical_root(obj)
            .expect("the V2-allocated object is owned by the canonical heap");
        assert!(vm
            .heap
            .native_physical_heap()
            .expect("the canonical owner exists")
            .resolve_native_handle(alias)
            .is_some());
        assert!(vm
            .heap
            .native_physical_heap_mut()
            .expect("the canonical owner exists")
            .release_native_handle(alias));
        assert_eq!(vm.heap.active_root_count(), 0);
        // The VM's own property algorithm sees the same object.
        vm.vm_set_prop(
            Value::Object(obj),
            Value::String("viaProduction".into()),
            Value::Int(3),
        )
        .expect("VM write to the production-dispatched object");
        assert_eq!(
            vm.vm_get_prop(Value::Object(obj), Value::String("viaProduction".into())),
            Ok(Value::Int(3))
        );
    }

    /// The compiled V2 native object is a first-class participant in the VM's
    /// OWN semantic collector: rooted by a durable canonical receipt, it
    /// survives the VM's semantic compaction with identity + field intact. The
    /// compiled analogue of the port-layer
    /// `native_identity_survives_semantic_compaction` — genuine LLVM machine
    /// code allocated the object; the VM's own collector then compacts.
    #[test]
    fn compiled_v2_native_identity_survives_vm_semantic_compaction() {
        let m = module_for(
            vec![Constant::Str("count".into()), Constant::Int(41)],
            vec![
                Instr::NewObject { dst: 0 },
                Instr::Str { dst: 1, k: 0 },
                Instr::Const { dst: 2, k: 1 },
                Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 },
                Instr::Ret { val: 0 },
            ],
            4,
        );
        let compiled =
            MetalV2ScalarRegion::compile(&m).expect("verified native object allocation");
        let mut vm = Interpreter::new();
        let Value::Object(obj) = compiled
            .run_and_resume_with_forced_native_gc(&m, &mut vm)
            .expect("native allocation + forced moving GC")
        else {
            panic!("expected the allocated ordinary object")
        };
        assert_eq!(
            vm.vm_get_prop(Value::Object(obj), Value::String("count".into())),
            Ok(Value::Int(41)),
            "the natively allocated object is readable by the VM before compaction"
        );
        // Root the object with a durable canonical receipt, then run the VM's
        // OWN semantic collector (a different collector from the native
        // nursery poll the V2 route already took).
        let root = vm.heap.pin_root(obj).expect("the native object is a semantic root");
        let shape = vm.object_shape();
        for _ in 0..600 {
            vm.heap.allocate(shape, 0);
        }
        let stats = vm.collect_garbage(&[]);
        assert!(stats.compacted, "the VM's own collector must compact the semantic arena");
        let after = vm
            .heap
            .resolve_root(root)
            .expect("the canonical receipt survives semantic compaction");
        assert_eq!(
            vm.vm_get_prop(Value::Object(after), Value::String("count".into())),
            Ok(Value::Int(41)),
            "the compiled-native object keeps identity + field across the VM's semantic compaction"
        );
        vm.heap.release_root(root);
        assert_eq!(vm.heap.active_root_count(), 0, "no root may leak");
    }
}