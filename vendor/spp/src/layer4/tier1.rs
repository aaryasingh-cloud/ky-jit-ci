//! Tier 1 — Cheap runtime guards (~10 cycles)
//!
//! Guards are evaluated against a [`RuntimeValues`] context supplied by the
//! caller (the values observed at the speculation site). Every check is a
//! real comparison; a guard whose input is missing from the context fails
//! closed — an unobservable value can never license speculation.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Runtime values a guard may consult: observed indices per base, current
/// array versions per base, and pointer values per name.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RuntimeValues {
    pub indices: HashMap<String, i64>,
    pub versions: HashMap<String, u64>,
    pub pointers: HashMap<String, usize>,
}

impl RuntimeValues {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the observed index for a base array.
    pub fn with_index(mut self, base: &str, idx: i64) -> Self {
        self.indices.insert(base.into(), idx);
        self
    }

    /// Record the observed version counter for a base array.
    pub fn with_version(mut self, base: &str, version: u64) -> Self {
        self.versions.insert(base.into(), version);
        self
    }

    /// Record an observed pointer value.
    pub fn with_pointer(mut self, name: &str, addr: usize) -> Self {
        self.pointers.insert(name.into(), addr);
        self
    }
}

/// Tier 1: cheap runtime guards.
pub struct Tier1;

impl Tier1 {
    /// Evaluate a guard against observed runtime values.
    ///
    /// Fail-closed: a guard whose required value is absent from `values`
    /// evaluates to `false`. An unobservable value cannot license
    /// speculation.
    pub fn evaluate(guard: &RuntimeGuard, values: &RuntimeValues) -> bool {
        match &guard.kind {
            GuardKind::IndexRange { base, lo, hi } => {
                match values.indices.get(base) {
                    Some(&idx) => idx >= *lo && idx <= *hi,
                    None => false,
                }
            }
            GuardKind::VersionCheck { base, version } => {
                match values.versions.get(base) {
                    Some(&current) => current == *version,
                    None => false,
                }
            }
            GuardKind::PointerEquality { base1, base2 } => {
                match (values.pointers.get(base1), values.pointers.get(base2)) {
                    (Some(&p1), Some(&p2)) => p1 == p2,
                    _ => false,
                }
            }
            GuardKind::ModuloCheck { base, modulus } => {
                if *modulus == 0 {
                    // Division by zero is not a guard — it is a bug. Fail.
                    return false;
                }
                match values.indices.get(base) {
                    Some(&idx) => idx.rem_euclid(*modulus) == 0,
                    None => false,
                }
            }
        }
    }

    /// Legacy entry point. There is no runtime context here, so the honest
    /// answer is fail-closed: without observed values the guard cannot be
    /// shown to hold. (The previous placeholder returned `true` for every
    /// guard, which licensed speculation on unverified assumptions.)
    ///
    /// Use [`Tier1::evaluate`] with a [`RuntimeValues`] context instead.
    pub fn check(_guard: &RuntimeGuard) -> bool {
        false
    }

    /// Emit the C abort-check for a guard. Real code emission.
    pub fn generate_guard_code(guard: &RuntimeGuard) -> String {
        match &guard.kind {
            GuardKind::IndexRange { base, lo, hi } => {
                format!("if ({}_idx < {} || {}_idx > {}) {{ abort(); }}", base, lo, base, hi)
            }
            GuardKind::VersionCheck { base, version } => {
                format!("if ({}_version != {}) {{ abort(); }}", base, version)
            }
            GuardKind::PointerEquality { base1, base2 } => {
                format!("if ({} == {}) {{ abort(); }}", base1, base2)
            }
            GuardKind::ModuloCheck { base, modulus } => {
                format!("if ({}_idx % {} != 0) {{ abort(); }}", base, modulus)
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeGuard {
    pub id: String,
    pub kind: GuardKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GuardKind {
    IndexRange { base: String, lo: i64, hi: i64 },
    VersionCheck { base: String, version: u64 },
    PointerEquality { base1: String, base2: String },
    ModuloCheck { base: String, modulus: i64 },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guard(kind: GuardKind) -> RuntimeGuard {
        RuntimeGuard { id: "g".into(), kind }
    }

    #[test]
    fn index_range_passes_inside_and_fails_outside() {
        let g = guard(GuardKind::IndexRange { base: "A".into(), lo: 0, hi: 99 });
        let inside = RuntimeValues::new().with_index("A", 50);
        let below = RuntimeValues::new().with_index("A", -1);
        let above = RuntimeValues::new().with_index("A", 100);
        let at_lo = RuntimeValues::new().with_index("A", 0);
        let at_hi = RuntimeValues::new().with_index("A", 99);
        assert!(Tier1::evaluate(&g, &inside));
        assert!(Tier1::evaluate(&g, &at_lo));
        assert!(Tier1::evaluate(&g, &at_hi));
        assert!(!Tier1::evaluate(&g, &below));
        assert!(!Tier1::evaluate(&g, &above));
    }

    #[test]
    fn version_check_compares_real_versions() {
        let g = guard(GuardKind::VersionCheck { base: "A".into(), version: 7 });
        let same = RuntimeValues::new().with_version("A", 7);
        let changed = RuntimeValues::new().with_version("A", 8);
        assert!(Tier1::evaluate(&g, &same));
        assert!(!Tier1::evaluate(&g, &changed));
    }

    #[test]
    fn pointer_equality_needs_both_pointers() {
        let g = guard(GuardKind::PointerEquality { base1: "p".into(), base2: "q".into() });
        let both_same = RuntimeValues::new().with_pointer("p", 0x1000).with_pointer("q", 0x1000);
        let both_diff = RuntimeValues::new().with_pointer("p", 0x1000).with_pointer("q", 0x2000);
        let one_missing = RuntimeValues::new().with_pointer("p", 0x1000);
        assert!(Tier1::evaluate(&g, &both_same));
        assert!(!Tier1::evaluate(&g, &both_diff));
        assert!(!Tier1::evaluate(&g, &one_missing));
    }

    #[test]
    fn modulo_check_handles_zero_and_negative_modulus() {
        let g = guard(GuardKind::ModuloCheck { base: "A".into(), modulus: 4 });
        assert!(Tier1::evaluate(&g, &RuntimeValues::new().with_index("A", 8)));
        assert!(!Tier1::evaluate(&g, &RuntimeValues::new().with_index("A", 7)));
        // Negative indices: -8 is a multiple of 4 under Euclidean semantics.
        assert!(Tier1::evaluate(&g, &RuntimeValues::new().with_index("A", -8)));
        assert!(!Tier1::evaluate(&g, &RuntimeValues::new().with_index("A", -7)));

        let zero = guard(GuardKind::ModuloCheck { base: "A".into(), modulus: 0 });
        assert!(!Tier1::evaluate(&zero, &RuntimeValues::new().with_index("A", 8)));
    }

    #[test]
    fn missing_values_fail_closed() {
        let range = guard(GuardKind::IndexRange { base: "A".into(), lo: 0, hi: 10 });
        let version = guard(GuardKind::VersionCheck { base: "A".into(), version: 1 });
        let modulo = guard(GuardKind::ModuloCheck { base: "A".into(), modulus: 2 });
        let empty = RuntimeValues::new();
        assert!(!Tier1::evaluate(&range, &empty));
        assert!(!Tier1::evaluate(&version, &empty));
        assert!(!Tier1::evaluate(&modulo, &empty));
    }

    #[test]
    fn legacy_check_is_fail_closed() {
        let g = guard(GuardKind::IndexRange { base: "A".into(), lo: 0, hi: 10 });
        assert!(!Tier1::check(&g));
    }

    #[test]
    fn guard_code_emission_is_real_c() {
        let g = guard(GuardKind::IndexRange { base: "A".into(), lo: 0, hi: 99 });
        assert_eq!(Tier1::generate_guard_code(&g), "if (A_idx < 0 || A_idx > 99) { abort(); }");
        let v = guard(GuardKind::VersionCheck { base: "A".into(), version: 3 });
        assert_eq!(Tier1::generate_guard_code(&v), "if (A_version != 3) { abort(); }");
    }
}
