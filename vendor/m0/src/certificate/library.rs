//! Item 7 (stubs.md §3): the **known-identity library** provenance table.
//!
//! A library-effect summary is a claim about code the analyzer cannot see: the
//! body of `memcpy` is not in the IR, so no re-derivation from the loop can
//! confirm what it does. stubs.md §3 item 7 states the obligation precisely:
//!
//! > the summary is a *table*, and the checker MUST verify the table's
//! > provenance — either the library is a known-identity library (in which case
//! > the checker has its own table), or the summary is rejected and the call
//! > poisons to `Unknown`.
//!
//! This module *is* that table. It lives in `m0::certificate` — the same
//! trusted surface the checker already reads `runtime_check_legs` from — so the
//! producer and the checker share one specification rather than two tables that
//! could drift. What crosses the certificate boundary is never trusted: the
//! certificate names a callee and asserts effects, and the checker looks the
//! callee up **here** and requires the assertion to match this table exactly.
//!
//! ## What the table asserts, and what it does not
//!
//! Each entry is a curated fact about a standard library function's
//! *interface contract* — `memcpy` reads its source and writes its destination
//! because the C standard says so, not because this analyzer ran it. The
//! entries are deliberately coarse: they name the effect classes
//! ([`EffectBit`]) a parallelizer must respect, not a precise semantics.
//!
//! A callee that is **not** in the table has no certifiable summary. The
//! emitter therefore never produces a [`Claim::LibraryEffect`] for it — such a
//! call already poisons the loop through the purity path (an unknown callee
//! blocks [`crate::ir::purity::Purity::Pure`], so the loop is never treated as
//! effect-free) — and the checker rejects a hand-forged summary for it.

use super::{Claim, EffectBit, LibraryEffectSummary};

/// One known-identity library function: its library, its name, and the effect
/// summary the checker will accept for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryEntry {
    /// The library the function belongs to (`"libc"`, `"libm"`, `"libpthread"`).
    pub library: &'static str,
    /// The callee name, exactly as a `StmtKind::Call` spells it.
    pub function: &'static str,
    /// The effect summary the checker re-derives for this callee.
    pub summary: LibraryEffectSummary,
}

/// A canonical, sorted, de-duplicated effect set.
///
/// A summary is a *set* of effect bits: `[Read, Write]` and `[Write, Read]` are
/// the same claim. Normalising both sides before comparing means a reordered
/// forgery is not mistaken for a different one, while a dropped or added bit
/// still is.
fn normalize(effects: &[EffectBit]) -> Vec<EffectBit> {
    let mut v = effects.to_vec();
    v.sort_by_key(bit_rank);
    v.dedup();
    v
}

/// A stable rank per bit, so normalisation does not depend on `Ord` derives
/// reaching the certificate vocabulary.
fn bit_rank(b: &EffectBit) -> u8 {
    match b {
        EffectBit::Read => 0,
        EffectBit::Write => 1,
        EffectBit::Allocate => 2,
        EffectBit::Throw => 3,
        EffectBit::Block => 4,
        EffectBit::Atomic => 5,
        EffectBit::Io => 6,
        EffectBit::Unknown => 7,
    }
}

fn entry(library: &'static str, function: &'static str, effects: &[EffectBit], unknown_state: bool) -> LibraryEntry {
    LibraryEntry {
        library,
        function,
        summary: LibraryEffectSummary {
            effects: normalize(effects),
            has_unknown_external_state: unknown_state,
        },
    }
}

/// The checker's provenance table: every library function whose effect summary
/// this crate will certify.
///
/// The table is the specification. Adding an entry is an amendment to the
/// artifact contract (stubs.md §6 change control), not a code change: a consumer
/// that trusts `Claim::LibraryEffect` trusts *this list* and nothing else.
///
/// Built once and shared: the checker reads it on every `LibraryEffect`
/// certificate, and a producer reads it on every emission, so both sides see
/// byte-identical entries.
pub fn table() -> &'static [LibraryEntry] {
    static TABLE: std::sync::OnceLock<Vec<LibraryEntry>> = std::sync::OnceLock::new();
    TABLE.get_or_init(build_table)
}

fn build_table() -> Vec<LibraryEntry> {
    vec![
        // ---- libc: memory movement ----
        // `memcpy(dst, src, n)` reads `src` and writes `dst`. `memmove` is the
        // overlap-tolerant sibling with the same effect set.
        entry("libc", "memcpy", &[EffectBit::Read, EffectBit::Write], false),
        entry("libc", "memmove", &[EffectBit::Read, EffectBit::Write], false),
        // `memset` writes its destination and reads nothing.
        entry("libc", "memset", &[EffectBit::Write], false),
        // ---- libc: allocation ----
        // The allocators obtain storage: they read their arguments and mutate
        // the heap, which is external state the summary does not model — hence
        // `has_unknown_external_state`.
        entry("libc", "malloc", &[EffectBit::Allocate], true),
        entry("libc", "calloc", &[EffectBit::Allocate], true),
        entry("libc", "realloc", &[EffectBit::Allocate, EffectBit::Read, EffectBit::Write], true),
        // `free` returns storage: it writes the heap's free structure and
        // invalidates the block, which is external state.
        entry("libc", "free", &[EffectBit::Write], true),
        // ---- libm: pure readers ----
        // The math functions read their argument and return a value: no memory
        // effect at all, which is what makes them freely reorderable.
        entry("libm", "sin", &[EffectBit::Read], false),
        entry("libm", "cos", &[EffectBit::Read], false),
        entry("libm", "sqrt", &[EffectBit::Read], false),
        entry("libm", "fabs", &[EffectBit::Read], false),
        entry("libm", "exp", &[EffectBit::Read], false),
        entry("libm", "log", &[EffectBit::Read], false),
        // ---- libc: output ----
        // Device traffic: two I/O statements must keep their order (Wolfe
        // §8.3), which is the whole reason the effect is modelled.
        entry("libc", "printf", &[EffectBit::Io], false),
        entry("libc", "fputs", &[EffectBit::Io], false),
        entry("libc", "fwrite", &[EffectBit::Io, EffectBit::Read], false),
        // ---- libpthread: synchronisation ----
        // A mutex operation blocks the caller and performs an atomic
        // read-modify-write on the lock word.
        entry("libpthread", "pthread_mutex_lock", &[EffectBit::Block, EffectBit::Atomic], false),
        entry("libpthread", "pthread_mutex_unlock", &[EffectBit::Block, EffectBit::Atomic], false),
    ]
}

/// The table entry for `function`, if the function has a known identity.
pub fn lookup(function: &str) -> Option<&'static LibraryEntry> {
    table().iter().find(|e| e.function == function)
}

/// The effect summary the table certifies for `function`, with its library.
///
/// `None` for an unknown callee: there is no summary to certify, and the caller
/// must not invent one.
pub fn library_effect_summary(function: &str) -> Option<(&'static str, LibraryEffectSummary)> {
    lookup(function).map(|e| (e.library, e.summary.clone()))
}

/// The checker-side predicate for a [`Claim::LibraryEffect`].
///
/// `callee` is the name the checker itself read out of the carried IR's call
/// statement; `library`, `function` and `effect` are what the certificate
/// asserts. The assertion is accepted only when it matches the table entry for
/// `callee` exactly — same library, same function name, same effect set, same
/// external-state flag. Anything else is a rejection:
///
/// * an unknown callee has no entry, so no summary for it can be certified;
/// * a summary that drops an effect understates what the call does, which is
///   the catastrophic direction (a consumer would reorder around a real effect);
/// * a summary that adds an effect, or names the wrong library, is simply not
///   the table's fact.
pub fn verify_library_effect(
    library: &str,
    function: &str,
    effect: &LibraryEffectSummary,
    callee: &str,
) -> Result<(), String> {
    let entry = match lookup(callee) {
        Some(e) => e,
        None => {
            return Err(format!(
                "unknown library function {callee:?}: no provenance table entry, \
                 so no effect summary for it can be certified"
            ))
        }
    };
    if function != entry.function {
        return Err(format!(
            "claim names function {function:?} but the carried call is to {callee:?}"
        ));
    }
    if library != entry.library {
        return Err(format!(
            "claim names library {library:?} but {callee:?} belongs to {:?}",
            entry.library
        ));
    }
    if normalize(&effect.effects) != entry.summary.effects {
        return Err(format!(
            "claimed effects {:?} disagree with the provenance table's {:?} for {callee:?}",
            normalize(&effect.effects),
            entry.summary.effects
        ));
    }
    if effect.has_unknown_external_state != entry.summary.has_unknown_external_state {
        return Err(format!(
            "claimed has_unknown_external_state {} disagrees with the provenance table's {} \
             for {callee:?}",
            effect.has_unknown_external_state, entry.summary.has_unknown_external_state
        ));
    }
    Ok(())
}

/// Does this claim name a library effect at all? A helper for callers that walk
/// a certificate list looking for the Item 7 claims.
pub fn is_library_effect(claim: &Claim) -> bool {
    matches!(claim, Claim::LibraryEffect { .. })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_table_entry_is_well_formed() {
        for e in table() {
            assert!(!e.function.is_empty());
            assert!(!e.library.is_empty());
            // Normalised on construction: sorted and free of duplicates.
            let mut sorted = e.summary.effects.clone();
            sorted.sort_by_key(bit_rank);
            sorted.dedup();
            assert_eq!(e.summary.effects, sorted, "{} effects not canonical", e.function);
            // No entry claims `Unknown` as an effect bit: the external-state
            // flag carries that information, and an `Unknown` bit would make
            // the summary meaningless rather than conservative.
            assert!(
                !e.summary.effects.contains(&EffectBit::Unknown),
                "{} must not carry the Unknown bit",
                e.function
            );
        }
    }

    #[test]
    fn the_obligated_entries_are_present() {
        // stubs.md §3 item 7 names the table's required members.
        for f in [
            "memcpy",
            "memmove",
            "memset",
            "malloc",
            "calloc",
            "realloc",
            "free",
            "sin",
            "cos",
            "sqrt",
            "fabs",
            "exp",
            "log",
            "printf",
            "fputs",
            "fwrite",
            "pthread_mutex_lock",
            "pthread_mutex_unlock",
        ] {
            assert!(lookup(f).is_some(), "{f} must be a known-identity library");
        }
    }

    #[test]
    fn the_obligated_effects_match_the_contract() {
        let effects = |f: &str| lookup(f).unwrap().summary.effects.clone();
        assert_eq!(effects("memcpy"), vec![EffectBit::Read, EffectBit::Write]);
        assert_eq!(effects("memmove"), vec![EffectBit::Read, EffectBit::Write]);
        assert_eq!(effects("memset"), vec![EffectBit::Write]);
        assert_eq!(effects("malloc"), vec![EffectBit::Allocate]);
        assert_eq!(effects("calloc"), vec![EffectBit::Allocate]);
        assert_eq!(effects("free"), vec![EffectBit::Write]);
        for f in ["sin", "cos", "sqrt", "fabs", "exp", "log"] {
            assert_eq!(effects(f), vec![EffectBit::Read], "{f}");
        }
        assert_eq!(effects("printf"), vec![EffectBit::Io]);
        assert_eq!(effects("fputs"), vec![EffectBit::Io]);
        assert_eq!(
            effects("pthread_mutex_lock"),
            vec![EffectBit::Block, EffectBit::Atomic]
        );
        assert_eq!(
            effects("pthread_mutex_unlock"),
            vec![EffectBit::Block, EffectBit::Atomic]
        );
        // The heap-touching entries declare external state; the pure ones do not.
        assert!(lookup("free").unwrap().summary.has_unknown_external_state);
        assert!(lookup("malloc").unwrap().summary.has_unknown_external_state);
        assert!(!lookup("memcpy").unwrap().summary.has_unknown_external_state);
        assert!(!lookup("sin").unwrap().summary.has_unknown_external_state);
    }

    #[test]
    fn an_unknown_callee_has_no_summary() {
        for f in ["mystery_func", "my_op", "user_function", "", "Memcpy"] {
            assert!(lookup(f).is_none(), "{f} must not be certified");
            assert!(library_effect_summary(f).is_none());
        }
    }

    #[test]
    fn the_tables_own_summary_is_accepted() {
        for e in table() {
            assert!(
                verify_library_effect(e.library, e.function, &e.summary, e.function).is_ok(),
                "{}: the table's own summary must verify",
                e.function
            );
            // A reordered effect set is the same claim.
            let mut reordered = e.summary.clone();
            reordered.effects.reverse();
            assert!(
                verify_library_effect(e.library, e.function, &reordered, e.function).is_ok(),
                "{}: effect order must not matter",
                e.function
            );
        }
    }

    #[test]
    fn an_understated_summary_is_rejected() {
        // The catastrophic direction: claiming memcpy is a pure reader would
        // license a reordering around the write it really performs.
        let (lib, _) = library_effect_summary("memcpy").unwrap();
        let pure = LibraryEffectSummary {
            effects: vec![EffectBit::Read],
            has_unknown_external_state: false,
        };
        let e = verify_library_effect(lib, "memcpy", &pure, "memcpy").unwrap_err();
        assert!(e.contains("disagree with the provenance table"), "{e}");
    }

    #[test]
    fn an_overstated_summary_is_rejected() {
        let (lib, _) = library_effect_summary("memset").unwrap();
        let loud = LibraryEffectSummary {
            effects: vec![EffectBit::Write, EffectBit::Io, EffectBit::Throw],
            has_unknown_external_state: false,
        };
        assert!(verify_library_effect(lib, "memset", &loud, "memset").is_err());
    }

    #[test]
    fn a_flipped_external_state_flag_is_rejected() {
        let (lib, s) = library_effect_summary("malloc").unwrap();
        let mut quiet = s.clone();
        quiet.has_unknown_external_state = false;
        let e = verify_library_effect(lib, "malloc", &quiet, "malloc").unwrap_err();
        assert!(e.contains("has_unknown_external_state"), "{e}");
    }

    #[test]
    fn a_summary_for_an_unknown_callee_is_rejected() {
        let forged = LibraryEffectSummary {
            effects: vec![EffectBit::Read],
            has_unknown_external_state: false,
        };
        let e = verify_library_effect("libc", "mystery_func", &forged, "mystery_func").unwrap_err();
        assert!(e.contains("unknown library function"), "{e}");
    }

    #[test]
    fn a_claim_naming_a_different_callee_is_rejected() {
        // The claim says `memmove`; the carried call is to `memcpy`.
        let (lib, s) = library_effect_summary("memmove").unwrap();
        let e = verify_library_effect(lib, "memmove", &s, "memcpy").unwrap_err();
        assert!(e.contains("the carried call is to"), "{e}");
    }

    #[test]
    fn a_claim_naming_the_wrong_library_is_rejected() {
        let (_, s) = library_effect_summary("sin").unwrap();
        let e = verify_library_effect("libc", "sin", &s, "sin").unwrap_err();
        assert!(e.contains("belongs to"), "{e}");
    }

    /// Deterministic xorshift64, the convention used by the crate's fuzzers.
    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Differential fuzz with the table as the brute-force oracle.
    ///
    /// The table is the ground truth (it is the specification, not the code
    /// under test); the code under test is the verifier's comparison logic. For
    /// every table entry the fuzzer asserts the entry's own summary verifies,
    /// and that *every* single-bit perturbation of it does not. For random
    /// unknown names it asserts no summary verifies at all.
    #[test]
    fn fuzz_library_table_against_its_own_oracle() {
        let mut state: u64 = 0x243f_6a88_85a3_08d3;
        let all_bits = [
            EffectBit::Read,
            EffectBit::Write,
            EffectBit::Allocate,
            EffectBit::Throw,
            EffectBit::Block,
            EffectBit::Atomic,
            EffectBit::Io,
            EffectBit::Unknown,
        ];
        let mut tested = 0u64;
        let mut bad = 0u64;
        let mut examples: Vec<String> = Vec::new();

        for e in table() {
            // The oracle: the entry's own summary verifies.
            tested += 1;
            if verify_library_effect(e.library, e.function, &e.summary, e.function).is_err() {
                bad += 1;
                examples.push(format!("{}: own summary rejected", e.function));
            }
            // Every single-bit drop and every single-bit addition is a
            // different claim, and must be refused.
            for b in all_bits {
                let mut dropped = e.summary.clone();
                dropped.effects.retain(|x| *x != b);
                tested += 1;
                if dropped.effects != e.summary.effects
                    && verify_library_effect(e.library, e.function, &dropped, e.function).is_ok()
                {
                    bad += 1;
                    examples.push(format!("{}: dropping {b:?} accepted", e.function));
                }
                let mut added = e.summary.clone();
                if !added.effects.contains(&b) {
                    added.effects.push(b);
                    tested += 1;
                    if verify_library_effect(e.library, e.function, &added, e.function).is_ok() {
                        bad += 1;
                        examples.push(format!("{}: adding {b:?} accepted", e.function));
                    }
                }
            }
            // Flipping the external-state flag is a different claim.
            let mut flipped = e.summary.clone();
            flipped.has_unknown_external_state = !flipped.has_unknown_external_state;
            tested += 1;
            if verify_library_effect(e.library, e.function, &flipped, e.function).is_ok() {
                bad += 1;
                examples.push(format!("{}: flipped external-state accepted", e.function));
            }
        }

        // Random unknown callees: nothing verifies, whatever is claimed.
        for _ in 0..2000 {
            let n = (xorshift(&mut state) % 12) as usize + 1;
            let name: String = (0..n)
                .map(|_| (b'a' + (xorshift(&mut state) % 26) as u8) as char)
                .collect();
            tested += 1;
            let forged = LibraryEffectSummary {
                effects: vec![EffectBit::Read],
                has_unknown_external_state: false,
            };
            if lookup(&name).is_none()
                && verify_library_effect("libc", &name, &forged, &name).is_ok()
            {
                bad += 1;
                if examples.len() < 5 {
                    examples.push(format!("unknown callee {name} accepted"));
                }
            }
        }

        println!("library table fuzz: tested={tested} bad={bad}");
        for ex in &examples {
            println!("  BAD {ex}");
        }
        assert_eq!(bad, 0, "library table fuzz found {} violations", bad);
    }
}
