//! P1: checked affine arithmetic used before forming SPP/UDDP requests.
//!
//! This module handles mathematical index domains only. It does NOT prove
//! JavaScript `ExactInteger`, backing stability, aliasing, or native safety.
//! The producer and independent verifier must bind those assumptions before
//! using any result to authorize reordering or parallel execution.

/// A finite half-open counted loop, with the exact number and extrema of
/// visited induction-variable values (including negative steps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffineLoopDomain {
    pub start: i64,
    pub stop: i64,
    pub step: i64,
    pub trip_count: u64,
    pub min_value: i64,
    pub max_value: i64,
}

impl AffineLoopDomain {
    /// None for empty domains, zero stride, or unrepresentable arithmetic.
    /// The loop is [start,stop) for a positive step and (stop,start] for a
    /// negative step. The caller must have proven the JavaScript comparison
    /// and increment follow this mathematical model without wrap or re-entry.
    pub fn from_half_open(start: i64, stop: i64, step: i64) -> Option<Self> {
        if step == 0 || (step > 0 && start >= stop) || (step < 0 && start <= stop) {
            return None;
        }
        let distance = if step > 0 {
            i128::from(stop) - i128::from(start)
        } else {
            i128::from(start) - i128::from(stop)
        };
        let magnitude = i128::from(step).abs();
        let trip = (distance - 1).checked_div(magnitude)?.checked_add(1)?;
        let trip_count = u64::try_from(trip).ok()?;
        let last = i128::from(start).checked_add(
            (trip - 1).checked_mul(i128::from(step))?,
        )?;
        let last = i64::try_from(last).ok()?;
        Some(Self {
            start, stop, step, trip_count,
            min_value: start.min(last), max_value: start.max(last),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DimRange {
    pub lo: i64,
    pub hi: i64,
}

/// Byte-address form: `base + Σ(coefficients[d] * iv[d]) + offset`,
/// occupying `width` bytes per iteration. Base is bound separately to a
/// runtime backing identity and an established NoAlias/equivalence fact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineByteAccess {
    pub coefficients: Vec<i128>,
    pub offset: i128,
    pub width: u64,
}

impl AffineByteAccess {
    /// Inclusive [first,last] byte footprint across an entire rectangular
    /// iteration domain. Returns None on empty/malformed bounds or overflow.
    pub fn footprint(&self, dims: &[DimRange]) -> Option<(i128, i128)> {
        if self.width == 0 || dims.len() != self.coefficients.len() {
            return None;
        }
        let (mut low, mut high) = (self.offset, self.offset);
        for (coefficient, dim) in self.coefficients.iter().zip(dims) {
            if dim.hi < dim.lo { return None; }
            let low_term = coefficient.checked_mul(i128::from(if *coefficient >= 0 { dim.lo } else { dim.hi }))?;
            let high_term = coefficient.checked_mul(i128::from(if *coefficient >= 0 { dim.hi } else { dim.lo }))?;
            low = low.checked_add(low_term)?;
            high = high.checked_add(high_term)?;
        }
        high = high.checked_add(i128::from(self.width) - 1)?;
        Some((low, high))
    }

    /// Sufficient (not complete) integer proof of non-overlapping byte ranges
    /// at all pairs of iterations. A distinct backing requires a separately
    /// checked NoAlias fact, and this routine only applies to the SAME known
    /// backing. False means UNKNOWN, not evidence of dependence.
    ///
    /// Distinct byte addresses would satisfy
    ///   Σ(a[d]*i[d] - b[d]*j[d]) == b.offset-a.offset + (v-u).
    /// The left side is a multiple of gcd(all coefficients). If none of the
    /// possible byte-offset differences match that residue, overlap is
    /// impossible. Finite bounds can only make this sufficient test stronger.
    pub fn proves_modular_disjoint(&self, other: &Self) -> bool {
        if self.width == 0 || other.width == 0
            || self.width > 256 || other.width > 256 {
            return false;
        }
        let mut gcd_value = 0_i128;
        for &coefficient in self.coefficients.iter().chain(&other.coefficients) {
            let Some(abs) = coefficient.checked_abs() else { return false; };
            gcd_value = gcd(gcd_value, abs);
        }
        let Some(delta) = other.offset.checked_sub(self.offset) else { return false; };
        if gcd_value == 0 {
            let Some(a_end) = self.offset.checked_add(i128::from(self.width)-1) else { return false; };
            let Some(b_end) = other.offset.checked_add(i128::from(other.width)-1) else { return false; };
            return a_end < other.offset || b_end < self.offset;
        }
        for difference in -(i128::from(self.width)-1)..=(i128::from(other.width)-1) {
            let Some(candidate) = delta.checked_add(difference) else { return false; };
            if candidate.rem_euclid(gcd_value) == 0 { return false; }
        }
        true
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 { (a, b) = (b, a % b); }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_domain_counts_and_negative_steps() {
        assert_eq!(AffineLoopDomain::from_half_open(2, 11, 3).unwrap().trip_count, 3);
        let reverse = AffineLoopDomain::from_half_open(9, 0, -2).unwrap();
        assert_eq!((reverse.trip_count, reverse.min_value, reverse.max_value), (5, 1, 9));
        assert!(AffineLoopDomain::from_half_open(5, 5, 1).is_none());
        assert!(AffineLoopDomain::from_half_open(0, 10, 0).is_none());
        assert_eq!(AffineLoopDomain::from_half_open(i64::MIN, i64::MAX, 1).unwrap().trip_count, u64::MAX);
    }

    #[test]
    fn interleaved_even_odd_addresses_are_distinct() {
        let even = AffineByteAccess { coefficients: vec![16], offset: 0, width: 8 };
        let odd = AffineByteAccess { coefficients: vec![16], offset: 8, width: 8 };
        assert!(even.proves_modular_disjoint(&odd));
        assert!(odd.proves_modular_disjoint(&even));
        assert!(!even.proves_modular_disjoint(&even));
        // Unequal element sizes: a lane at byte 16 must collide with the
        // second byte of a lane starting at byte 15.
        let byte = AffineByteAccess { coefficients: vec![16], offset: 0, width: 1 };
        let pair = AffineByteAccess { coefficients: vec![16], offset: 15, width: 2 };
        assert!(!byte.proves_modular_disjoint(&pair));
        assert!(!pair.proves_modular_disjoint(&byte));
        assert_eq!(even.footprint(&[DimRange { lo: 0, hi: 3 }]), Some((0,55)));
        assert_eq!(odd.footprint(&[DimRange { lo: 0, hi: 3 }]), Some((8,63)));
    }

    #[test]
    fn multidimensional_stencil_and_negative_coefficients() {
        let stencil = AffineByteAccess { coefficients: vec![80, -8], offset: 16, width: 8 };
        assert_eq!(stencil.footprint(&[DimRange {lo: 1, hi: 3}, DimRange {lo: 0, hi: 4}]), Some((64,263)));
        let separate = AffineByteAccess { coefficients: vec![80, -8], offset: 20, width: 8 };
        assert!(!stencil.proves_modular_disjoint(&separate));
    }

    #[test]
    fn modular_nonoverlap_has_no_false_positives_on_small_integer_grid() {
        // Deterministic differential oracle: test every admitted claim
        // against actual byte intersections over a bounded IV box.
        let mut seed: u64 = 0x8a35_19c4_02d7_b541;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..10_000 {
            let c1 = (next() % 11) as i128 - 5;
            let c2 = (next() % 11) as i128 - 5;
            let o1 = (next() % 31) as i128 - 15;
            let o2 = (next() % 31) as i128 - 15;
            let w1 = 1 + next() % 8;
            let w2 = 1 + next() % 8;
            let a = AffineByteAccess { coefficients: vec![c1], offset: o1, width: w1 };
            let b = AffineByteAccess { coefficients: vec![c2], offset: o2, width: w2 };
            if !a.proves_modular_disjoint(&b) { continue; }
            for i in -3_i128..=3 {
                for j in -3_i128..=3 {
                    let a0 = o1 + c1 * i;
                    let b0 = o2 + c2 * j;
                    let a_end = a0 + i128::from(w1) - 1;
                    let b_end = b0 + i128::from(w2) - 1;
                    assert!(a_end < b0 || b_end < a0, "false independence: {a:?} {b:?}, i={i}, j={j}");
                }
            }
        }
    }

    #[test]
    fn modular_proof_never_accepts_an_actual_byte_overlap_exhaustive() {
        // Small exhaustive oracle: modular proof is allowed to return
        // unknown, but never to say independent when even one overlap exists.
        for ca in -2..=2_i128 {
            for cb in -2..=2_i128 {
                for oa in -2..=4_i128 {
                    for ob in -2..=4_i128 {
                        for wa in 1..=4_u64 {
                            for wb in 1..=4_u64 {
                                let a = AffineByteAccess { coefficients: vec![ca], offset: oa, width: wa };
                                let b = AffineByteAccess { coefficients: vec![cb], offset: ob, width: wb };
                                if !a.proves_modular_disjoint(&b) { continue; }
                                for i in -3..=3_i128 {
                                    for j in -3..=3_i128 {
                                        let a0 = ca*i + oa;
                                        let b0 = cb*j + ob;
                                        assert!(a0 + (wa as i128) <= b0 || b0 + (wb as i128) <= a0,
                                            "false independence: {a:?} at {i}, {b:?} at {j}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn overflow_and_malformed_inputs_fail_closed() {
        let overflow = AffineByteAccess { coefficients: vec![i128::MAX], offset: 0, width: 8 };
        assert_eq!(overflow.footprint(&[DimRange {lo: 2, hi: 3}]), None);
        let wrong = AffineByteAccess { coefficients: vec![1, 2], offset: 0, width: 1 };
        assert_eq!(wrong.footprint(&[DimRange {lo: 0, hi: 2}]), None);
        let huge = AffineByteAccess { coefficients: vec![1], offset: 0, width: 512 };
        assert!(!huge.proves_modular_disjoint(&huge));
    }
}
