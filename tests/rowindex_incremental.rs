//! The row-index gate is O(1) **per probe**, not O(rows) per probe.
//!
//! `AttrTable` (the per-object `(writable, enumerable, configurable)` side
//! table) answers "does this receiver have any attribute row at all?" from a
//! bitset, and `AttrTable::get` uses that answer to skip the bucket walk for
//! the overwhelming ordinary-object case. The bitset used to be tagged with the
//! table's `(id, epoch)` and **rebuilt in one pass over every key** whenever
//! the epoch had moved — but *every* descriptor write moves the epoch. A
//! workload that writes descriptors (the shape-extension path once per property
//! addition, the park slot's insert+delete pair twice per operation) therefore
//! paid an O(rows) pass on the next probe, again and again: a latent linear
//! cliff introduced by the gate itself.
//!
//! The instrumented mutators (`AttrTable::insert`, `remove`, `clear`) now update
//! the bitset **in place** — an insert sets the object's bit, a remove clears it
//! only when that key was the object's last row, a clear resets the index — so a
//! probe after a write is O(1) again. A rebuild survives only as the
//! *fail-closed* answer for mutations the index cannot follow (an uninstrumented
//! `DerefMut` write, `retain_live`/`rekey`, a re-entrant borrow, another thread).
//!
//! This suite pins both halves:
//!
//! * **exactness** — after any sequence of instrumented writes, the gate's
//!   answer and `AttrTable::get`'s answer must equal the unwrapped map's and the
//!   literal `keys().any(..)` scan, for every `(object, key)` in a grid. A gate
//!   that answered "no rows" for a receiver that has one would return `None` for
//!   a key that really has an attribute — a wrong answer, not a slow path — so
//!   this is the case that matters most.
//! * **no per-probe rebuild** — the debug-build rebuild counter (the index is
//!   semantically invisible, so a test cannot otherwise tell a maintained probe
//!   from a rebuilt one) must not move across hundreds of insert/probe/remove
//!   cycles, while the gate is demonstrably being consulted.
//!
//! Multiplicity is the subtle part and gets its own case: an object with two
//! rows must keep its bit when one of them is removed.

use jx_ir::runtime::value::{attr_gate_hit_count, row_index_rebuild_count, AttrTable};
use jx_ir::vm::fast_hash::attr_key;

const VALUE: (bool, bool, bool) = (false, true, false);

/// The literal scan the gate must agree with: does any row name `object`?
fn scan_has_rows(attrs: &AttrTable, object: usize) -> bool {
    attrs.keys().any(|(id, _)| *id == object)
}

/// The plain map's answer, bypassing the memo and the gate.
fn plain_get(attrs: &AttrTable, object: usize, key: &str) -> Option<(bool, bool, bool)> {
    (&**attrs).get(&attr_key(object, key)).copied()
}

#[test]
fn gate_answers_exactly_the_scan_across_insert_remove_churn() {
    let mut attrs = AttrTable::default();
    // Deterministic pseudo-random order (no dependency, no clock).
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let objects = 40usize;
    let keys = ["a", "b", "c"];
    for step in 0..600usize {
        let object = (next() % objects as u64) as usize;
        let key = keys[(next() % keys.len() as u64) as usize];
        let present = plain_get(&attrs, object, key).is_some();
        if present && next() & 1 == 0 {
            attrs.remove(&(object, key.to_string()));
        } else if !present {
            attrs.insert((object, key.to_string()), VALUE);
        }
        // Exactness after EVERY step, for the whole grid: the maintained index
        // must never claim "no rows" for a receiver that has one, and must not
        // claim a receiver has rows it does not.
        for o in 0..objects {
            assert_eq!(
                attrs.has_rows_for(o),
                scan_has_rows(&attrs, o),
                "step {step}: has_rows_for({o}) disagrees with the scan"
            );
            for k in keys {
                assert_eq!(
                    attrs.get(&attr_key(o, k)).copied(),
                    plain_get(&attrs, o, k),
                    "step {step}: get({o}, {k}) disagrees with the plain map"
                );
            }
        }
    }
}

#[test]
fn a_probe_after_an_instrumented_write_does_not_rebuild() {
    if !cfg!(debug_assertions) {
        return;
    }
    let mut attrs = AttrTable::default();
    // Warm the index (the one rebuild this table is allowed).
    assert_eq!(attrs.get(&attr_key(0, "w")), None);
    let rebuilds = row_index_rebuild_count();
    let hits = attr_gate_hit_count();

    let mut rows = 0u64;
    for i in 0..200usize {
        attrs.insert((i, "v".to_string()), VALUE);
        // A receiver WITH a row: the gate cannot answer, the map is probed.
        assert_eq!(attrs.get(&attr_key(i, "w")), None);
        assert!(attrs.has_rows_for(i));
        // A receiver WITHOUT a row: answered by the gate, no map walk.
        assert_eq!(attrs.get(&attr_key(10_000 + i, "w")), None);
        rows += 1;

        attrs.remove(&(i, "v".to_string()));
        // The last row is gone, so the bit must be clear again — and clearing
        // it must not have cost a rebuild either.
        assert!(!attrs.has_rows_for(i), "row {i} left its bit set");
        assert_eq!(attrs.get(&attr_key(10_000 + i, "v")), None);
        rows += 1;
    }
    assert_eq!(rows, 400);
    assert_eq!(
        row_index_rebuild_count(),
        rebuilds,
        "an instrumented write must not force an O(rows) rebuild on the next probe"
    );
    assert!(
        attr_gate_hit_count() > hits,
        "the gate must actually have been consulted (otherwise this proves nothing)"
    );
}

#[test]
fn removing_one_of_two_rows_keeps_the_object_bit() {
    let mut attrs = AttrTable::default();
    attrs.insert((5, "a".to_string()), VALUE);
    attrs.insert((5, "b".to_string()), (true, true, true));
    assert!(attrs.has_rows_for(5));
    attrs.remove(&(5, "a".to_string()));
    // One row survives, so the receiver still has rows: clearing the bit here
    // would make `get` answer `None` for "b" — a wrong answer.
    assert!(attrs.has_rows_for(5), "a surviving row must keep the bit");
    assert_eq!(attrs.get(&attr_key(5, "b")).copied(), Some((true, true, true)));
    assert_eq!(attrs.get(&attr_key(5, "a")), None);
    attrs.remove(&(5, "b".to_string()));
    assert!(!attrs.has_rows_for(5), "the last row must clear the bit");
    assert_eq!(attrs.get(&attr_key(5, "b")), None);
}

#[test]
fn a_cleared_table_reports_no_rows_and_stays_exact() {
    let mut attrs = AttrTable::default();
    for i in 0..8usize {
        attrs.insert((i, "v".to_string()), VALUE);
    }
    assert!(attrs.has_rows_for(7));
    attrs.clear();
    for i in 0..8usize {
        assert!(!attrs.has_rows_for(i), "clear left object {i} with a row bit");
        assert_eq!(attrs.get(&attr_key(i, "v")), None);
    }
    // And the index is still usable afterwards.
    attrs.insert((3, "v".to_string()), VALUE);
    assert!(attrs.has_rows_for(3));
    assert_eq!(attrs.get(&attr_key(3, "v")).copied(), Some(VALUE));
    assert_eq!(attrs.get(&attr_key(4, "v")), None);
}

#[test]
fn retain_live_and_rekey_stay_exact() {
    let mut attrs = AttrTable::default();
    for i in 0..20usize {
        attrs.insert((i, "v".to_string()), VALUE);
        attrs.insert((i, "w".to_string()), VALUE);
    }
    // A sweep-only collection drops the odd objects without moving the epoch:
    // the cached index must follow it (it invalidates and rebuilds once).
    attrs.retain_live(|idx| idx % 2 == 0);
    for i in 0..20usize {
        assert_eq!(
            attrs.has_rows_for(i),
            scan_has_rows(&attrs, i),
            "sweep: has_rows_for({i}) disagrees with the scan"
        );
        assert_eq!(attrs.get(&attr_key(i, "v")).copied(), plain_get(&attrs, i, "v"));
    }

    // A moving collection re-keys every row: object `i` lands at `i + 100`.
    let mut remap = vec![usize::MAX; 21];
    for i in (0..20usize).step_by(2) {
        remap[i] = i + 100;
    }
    attrs.rekey(&remap);
    for i in 0..120usize {
        let expected = i >= 100 && (i - 100) % 2 == 0;
        assert_eq!(
            attrs.has_rows_for(i),
            expected,
            "rekey: has_rows_for({i}) is wrong"
        );
        assert_eq!(attrs.has_rows_for(i), scan_has_rows(&attrs, i));
        assert_eq!(attrs.get(&attr_key(i, "v")).copied(), plain_get(&attrs, i, "v"));
    }
}
