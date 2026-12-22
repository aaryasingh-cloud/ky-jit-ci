//! Exact byte-address affine dependence model for the opt-in SPP pipeline.
//!
//! This module establishes *mathematical* cross-iteration independence only.
//! It does NOT establish JavaScript type/conversion, bounds, alias, lease,
//! GC, FP, exception or native-deopt safety. Consumers must independently
//! discharge those guards before translating a certificate into machine code.
//! The canonical verifier deliberately recalculates every proof step.

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AffineRegion {
    /// Iteration coordinates k range over [0, trip_counts[k]).
    pub trip_counts: Vec<u64>,
    pub accesses: Vec<AffineByteAccess>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AffineByteAccess {
    /// Canonical physical backing identity; distinct view objects are NOT
    /// necessarily distinct backing identities.
    pub backing: u64,
    /// Byte-address constant, including the proven TypedArray view offset.
    pub offset: i128,
    /// One byte-address coefficient per iteration coordinate.
    pub coefficients: Vec<i128>,
    /// Number of bytes touched by this access.
    pub width: u32,
    pub write: bool,
    /// Fixed backing allocation length in bytes; a runtime lease is required
    /// to keep this stable during native execution.
    pub backing_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Method { ModularResidues, DisjointIterationFootprints, NoAlias }

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PairProof { pub first: usize, pub second: usize, pub method: Method }

/// Equality binds the certificate to the *exact* affine relations, bounds,
/// widths, buffer identities, and read/write modes that were checked.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Certificate { pub region: AffineRegion, pub proofs: Vec<PairProof> }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    UnsupportedDomain,
    InvalidAccess,
    Overflow,
    OutOfBounds,
    PotentialDependence,
    CertificateMismatch,
    IncompleteCertificate,
}

fn checked_span(region: &AffineRegion, a: &AffineByteAccess) -> Result<(), Refusal> {
    if a.width == 0 || a.width > 16 || a.coefficients.len() != region.trip_counts.len() {
        return Err(Refusal::InvalidAccess);
    }
    if region.trip_counts.iter().any(|&t| t == 0) { return Ok(()); }
    let (mut lo, mut hi) = (a.offset, a.offset);
    for (&s, &trip) in a.coefficients.iter().zip(region.trip_counts.iter()) {
        let extent = s.checked_mul(i128::from(trip - 1)).ok_or(Refusal::Overflow)?;
        lo = lo.checked_add(extent.min(0)).ok_or(Refusal::Overflow)?;
        hi = hi.checked_add(extent.max(0)).ok_or(Refusal::Overflow)?;
    }
    let end = hi.checked_add(i128::from(a.width)).ok_or(Refusal::Overflow)?;
    if lo < 0 || end > i128::from(a.backing_bytes) {
        return Err(Refusal::OutOfBounds);
    }
    Ok(())
}

pub fn check_region(region: &AffineRegion) -> Result<(), Refusal> {
    // Bounded dimensionality prevents unbounded proof and optimizer work.
    if region.trip_counts.is_empty() || region.trip_counts.len() > 4
        || region.accesses.is_empty() || region.accesses.len() > 128 {
        return Err(Refusal::UnsupportedDomain);
    }
    for a in &region.accesses { checked_span(region, a)?; }
    Ok(())
}

fn gcd(mut a: i128, mut b: i128) -> Option<i128> {
    a = a.checked_abs()?;
    b = b.checked_abs()?;
    while b != 0 { let r = a % b; a = b; b = r; }
    Some(a)
}

/// A(i) and B(j) can never have overlapping byte extents for *any* i,j if
/// no potential byte offset in the overlap window matches the address
/// difference modulo gcd(all coefficients). This is sufficient, not complete.
pub fn modular_disjoint(a: &AffineByteAccess, b: &AffineByteAccess) -> bool {
    if a.coefficients.len() != b.coefficients.len() { return false; }
    let mut divisor = 0i128;
    for &c in a.coefficients.iter().chain(b.coefficients.iter()) {
        let Some(d) = gcd(divisor, c) else { return false };
        divisor = d;
    }
    let Some(difference) = b.offset.checked_sub(a.offset) else { return false };
    let min = 1 - i128::from(b.width);
    let max = i128::from(a.width) - 1;
    if divisor == 0 { return difference < min || difference > max; }
    (min..=max).all(|delta| {
        difference.checked_sub(delta).is_some_and(|v| v.rem_euclid(divisor) != 0)
    })
}

/// For identical iteration strides, an iteration's combined byte footprint
/// may include multiple accesses. If every *different* iteration's footprint
/// is disjoint, no pair can conflict across iterations. Handles 1D signed
/// strides and 2D/3D row-major layouts, including matrix tiles.
pub fn disjoint_iteration_footprints(
    domain: &[u64], a: &AffineByteAccess, b: &AffineByteAccess
) -> bool {
    if a.coefficients != b.coefficients || a.coefficients.len() != domain.len() { return false; }
    let Some(a_end) = a.offset.checked_add(i128::from(a.width)) else { return false };
    let Some(b_end) = b.offset.checked_add(i128::from(b.width)) else { return false };
    let Some(mut span) = a_end.max(b_end).checked_sub(a.offset.min(b.offset)) else { return false };
    if span <= 0 { return false; }
    let mut active = Vec::new();
    for (&step, &trip) in a.coefficients.iter().zip(domain.iter()) {
        if trip > 1 {
            let Some(abs_step) = step.checked_abs() else { return false };
            if abs_step == 0 { return false; }
            active.push((abs_step, trip));
        }
    }
    active.sort_unstable_by_key(|(step, _)| *step);
    for (step, trip) in active {
        if step < span { return false; }
        let Some(growth) = step.checked_mul(i128::from(trip - 1)) else { return false };
        let Some(next) = span.checked_add(growth) else { return false };
        span = next;
    }
    true
}

fn conflict_pairs(region: &AffineRegion) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    if region.trip_counts.contains(&0) { return pairs; }
    for i in 0..region.accesses.len() {
        for j in i..region.accesses.len() {
            if region.accesses[i].write || region.accesses[j].write { pairs.push((i,j)); }
        }
    }
    pairs
}

/// Caller-supplied NoAlias pairs are only usable if the independent T1
/// witness verifier established them; compiler guesses must not enter here.
fn noalias(pairs: &[(u64,u64)], a: u64, b: u64) -> bool {
    a != b && pairs.iter().any(|&(x,y)| (x==a && y==b) || (x==b && y==a))
}

/// The producer runs in the optimizer, and returns a *candidate* certificate.
pub fn propose(region: &AffineRegion, verified_noalias: &[(u64,u64)])
    -> Result<Certificate, Refusal>
{
    check_region(region)?;
    let mut proofs = Vec::new();
    for (i,j) in conflict_pairs(region) {
        let (a,b) = (&region.accesses[i], &region.accesses[j]);
        let method = if noalias(verified_noalias, a.backing, b.backing) {
            Method::NoAlias
        } else if a.backing == b.backing
            && modular_disjoint(a,b) {
            Method::ModularResidues
        } else if a.backing == b.backing
            && disjoint_iteration_footprints(&region.trip_counts,a,b) {
            Method::DisjointIterationFootprints
        } else {
            return Err(Refusal::PotentialDependence);
        };
        proofs.push(PairProof{first:i,second:j,method});
    }
    Ok(Certificate{region:region.clone(),proofs})
}

/// The independent gate checks *every* potentially conflicting ordered
/// access-pair, including each write against itself across iterations.
/// It does not trust a Boolean 'independent' claim or a producer's method.
pub fn verify(region: &AffineRegion, cert: &Certificate, trusted_noalias: &[(u64,u64)])
    -> Result<(), Refusal>
{
    check_region(region)?;
    if cert.region != *region { return Err(Refusal::CertificateMismatch); }
    let expected = conflict_pairs(region);
    if expected.len() != cert.proofs.len() { return Err(Refusal::IncompleteCertificate); }
    for ((i,j), proof) in expected.into_iter().zip(&cert.proofs) {
        if (proof.first,proof.second) != (i,j) { return Err(Refusal::CertificateMismatch); }
        let (a,b) = (&region.accesses[i],&region.accesses[j]);
        let sound = match proof.method {
            Method::NoAlias => noalias(trusted_noalias,a.backing,b.backing),
            Method::ModularResidues => a.backing == b.backing && modular_disjoint(a,b),
            Method::DisjointIterationFootprints =>
                a.backing == b.backing &&
                disjoint_iteration_footprints(&region.trip_counts,a,b),
        };
        if !sound { return Err(Refusal::PotentialDependence); }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn access(offset:i128, coefficients:&[i128], width:u32, write:bool)->AffineByteAccess{
        AffineByteAccess{backing:7,offset,coefficients:coefficients.to_vec(),width,
            write,backing_bytes:4096}
    }
    fn accept(region:AffineRegion) {
        let c=propose(&region,&[]).expect("should be independent");
        verify(&region,&c,&[]).unwrap();
    }
    #[test]
    fn even_odd_same_buffer_certified() {
        accept(AffineRegion{trip_counts:vec![128], accesses:vec![
            access(0,&[8],4,true),access(4,&[8],4,true)]});
    }
    #[test]
    fn same_element_self_write_independent() {
        accept(AffineRegion{trip_counts:vec![128], accesses:vec![access(0,&[4],4,true)]});
    }
    #[test]
    fn multidimensional_tile_and_negative_stride() {
        accept(AffineRegion{trip_counts:vec![8,8], accesses:vec![
            access(0,&[128,4],4,true)]});
        accept(AffineRegion{trip_counts:vec![16], accesses:vec![
            access(120,&[-8],8,true)]});
    }
    #[test]
    fn stencil_carried_dependence_rejected() {
        let r=AffineRegion{trip_counts:vec![128], accesses:vec![
            access(4,&[4],4,true), access(0,&[4],4,false)]};
        assert_eq!(propose(&r,&[]),Err(Refusal::PotentialDependence));
    }
    #[test]
    fn overlap_and_noninjective_rejected() {
        let r=AffineRegion{trip_counts:vec![128], accesses:vec![
            access(0,&[2],4,true)]};
        assert_eq!(propose(&r,&[]),Err(Refusal::PotentialDependence));
        let r=AffineRegion{trip_counts:vec![4,4], accesses:vec![
            access(0,&[4,4],4,true)]};
        assert_eq!(propose(&r,&[]),Err(Refusal::PotentialDependence));
    }
    #[test]
    fn reject_false_alias_and_corrupted_certificate() {
        let mut r=AffineRegion{trip_counts:vec![16], accesses:vec![
            access(0,&[4],4,true), access(0,&[4],4,false)]};
        r.accesses[1].backing=8;
        assert_eq!(propose(&r,&[]),Err(Refusal::PotentialDependence));
        let c=propose(&r,&[(7,8)]).unwrap();
        assert_eq!(verify(&r,&c,&[]),Err(Refusal::PotentialDependence));
        let mut bad=c.clone();bad.proofs.pop();
        assert_eq!(verify(&r,&bad,&[(7,8)]),Err(Refusal::IncompleteCertificate));
        let mut bad=c.clone();bad.region.accesses[0].offset=4;
        assert_eq!(verify(&r,&bad,&[(7,8)]),Err(Refusal::CertificateMismatch));
    }
    #[test]
    fn bounds_width_and_overflow() {
        let r=AffineRegion{trip_counts:vec![8], accesses:vec![
            access(0,&[1024],4,true)]};
        assert_eq!(propose(&r,&[]),Err(Refusal::OutOfBounds));
        let r=AffineRegion{trip_counts:vec![3], accesses:vec![
            access(i128::MAX,&[i128::MAX],4,true)]};
        assert_eq!(propose(&r,&[]),Err(Refusal::Overflow));
    }

    fn brute_events(region:&AffineRegion) -> Vec<(usize,Vec<u64>,i128,i128,u64,bool)> {
        fn enumerate(region:&AffineRegion, dim:usize, coords:&mut Vec<u64>,
            out:&mut Vec<(usize,Vec<u64>,i128,i128,u64,bool)>)
        {
            if dim<region.trip_counts.len() {
                for i in 0..region.trip_counts[dim] {
                    coords.push(i);
                    enumerate(region,dim+1,coords,out);
                    coords.pop();
                }
                return;
            }
            for (a, access) in region.accesses.iter().enumerate() {
                let start=access.offset + access.coefficients.iter().zip(coords.iter())
                    .map(|(&c,&i)|c*i128::from(i)).sum::<i128>();
                out.push((a,coords.clone(),start,
                    start+i128::from(access.width),access.backing,access.write));
            }
        }
        let mut events=vec![];
        enumerate(region,0,&mut vec![],&mut events);
        events
    }

    #[test]
    fn randomized_soundness_against_exhaustive_byte_overlap_oracle() {
        let mut state=0x1d5a_b33f_4188_096du64;
        let mut rand=|modulus:u64| {
            state=state.wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state>>32)%modulus
        };
        let mut checked=0usize;
        let mut certified=0usize;
        for _ in 0..10000 {
            let dims=1+rand(2) as usize;
            let domain=(0..dims).map(|_|1+rand(4)).collect::<Vec<_>>();
            let accesses=(0..1+rand(3)).map(|_|{
                AffineByteAccess {
                    backing:7,
                    offset:60+rand(100) as i128,
                    coefficients:(0..dims).map(|_|
                        rand(23) as i128-11).collect(),
                    width:1+rand(8) as u32,
                    write:rand(2)==0,
                    backing_bytes:1024,
                }
            }).collect::<Vec<_>>();
            let region=AffineRegion{trip_counts:domain,accesses};
            if let Ok(cert)=propose(&region,&[]) {
                certified+=1;
                verify(&region,&cert,&[]).unwrap();
                let events=brute_events(&region);
                for (x,a) in events.iter().enumerate() {
                    for b in events.iter().skip(x+1) {
                        if a.1==b.1 || a.4!=b.4 || !(a.5||b.5) {continue;}
                        assert!(a.3<=b.2 || b.3<=a.2,
                            "false certification: region={region:?}, collision={a:?}/{b:?}");
                    }
                }
            }
            checked+=1;
        }
        assert_eq!(checked,10000);
        assert!(certified>100,"proof corpus too sparse: {certified}");
    }

    #[test]
    fn zero_trip_no_effects() {
        let r=AffineRegion{trip_counts:vec![0], accesses:vec![access(0,&[8],8,true)]};
        accept(r);
    }
}
