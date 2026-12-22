//! P2 conservative M0/UDDP agreement audit for a byte-affine SPP certificate.
//!
//! This is an *additional* proof filter, not a replacement for the independently
//! checked byte-range certificate or a native-execution permission.
//! Accepts a limited class of uniform-width, single-backing fixed-size loops.
//! For each cross-access RAW/WAR/WAW pair, the UDDP decision must be None.
//! Write self-pairs remain the independent byte-proof verifier's obligation;
//! M0's pair solver does not check self-collisions.
use crate::opt::spp_affine_math::{AffineRegion, Certificate};
use crate::verify::spp_affine;
use m0::ir::{Access,AccessKind,IndexKind,IV,Loop,OffsetValue};

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum M0Refusal {
    MathInvalid,
    Unsupported,
    Overflow,
    UddpUnknown,
    UddpDependence,
}

#[derive(Debug,Clone)]
pub struct M0Audit {
    pub loop_hash: String,
    pub checked_cross_pairs: usize,
    pub self_write_pairs: usize,
    /// Evidence count, not a claim that any certificate has been checked by
    /// the *separate* m0-check executable.
    pub emitted_certificates: usize,
}

pub(crate) fn lower_uniform(region:&AffineRegion)->Result<Loop,M0Refusal>{
    if region.trip_counts.is_empty() || region.trip_counts.len()>4
        || region.trip_counts.contains(&0) || region.accesses.is_empty() {
        return Err(M0Refusal::Unsupported);
    }
    let width=region.accesses[0].width;
    let backing=region.accesses[0].backing;
    let len=region.accesses[0].backing_bytes;
    if width==0 || len % u64::from(width)!=0 ||
        region.accesses.iter().any(|a|
            a.backing!=backing || a.width!=width || a.backing_bytes!=len
            || a.coefficients.len()!=region.trip_counts.len()) {
        return Err(M0Refusal::Unsupported);
    }
    let elem=i64::from(width);
    let array_length=i64::try_from(len/u64::from(width)).map_err(|_|M0Refusal::Overflow)?;
    let mut body=Vec::with_capacity(region.accesses.len());
    for a in &region.accesses {
        if a.offset.rem_euclid(i128::from(elem))!=0 ||
            a.coefficients.iter().any(|c|c.rem_euclid(i128::from(elem))!=0) {
            return Err(M0Refusal::Unsupported);
        }
        let index=a.coefficients.iter().map(|c| i64::try_from(c/i128::from(elem))
            .map_err(|_|M0Refusal::Overflow)).collect::<Result<Vec<_>,_>>()?;
        let offset=i64::try_from(a.offset/i128::from(elem))
            .map_err(|_|M0Refusal::Overflow)?;
        body.push(Access{
            kind:if a.write {AccessKind::Write}else{AccessKind::Read},
            base:format!("backing_{backing}"),
            array_length:Some(array_length),
            index,
            elem_size:elem,
            offset:OffsetValue::Const(offset),
            expr:None,indirect:None,guard:None,range:None,index_kind:IndexKind::Affine,
        });
    }
    let ivs=region.trip_counts.iter().enumerate().map(|(i,n)|{
        let upper=i64::try_from(*n).map_err(|_|M0Refusal::Overflow)?;
        Ok(IV::new(format!("k{i}"),0,upper,1))
    }).collect::<Result<Vec<_>,M0Refusal>>()?;
    let loop_=Loop{
        depth:ivs.len(),ivs,body,recursion:None,chase:None,
        assertions:vec![],scalars:vec![],stmts:None,atomics:vec![]
    };
    loop_.validate().map_err(|_|M0Refusal::Unsupported)?;
    Ok(loop_)
}

/// Fail-closed cross-check. M0 returns a Decision *and* optionally a
/// certificate; neither substitutes for independent replay of the exact
/// original affine bytes. Re-run this audit on the same immutable region
/// immediately before using a plan.
pub fn audit(region:&AffineRegion,certificate:&Certificate)->Result<M0Audit,M0Refusal>{
    spp_affine::verify(region,certificate,&[]).map_err(|_|M0Refusal::MathInvalid)?;
    let artifact=lower_uniform(region)?;
    let mut checked=0;
    let mut self_writes=0;
    let mut certificates=0;
    for i in 0..region.accesses.len() {
        if region.accesses[i].write{self_writes+=1;}
        for j in (i+1)..region.accesses.len(){
            if !(region.accesses[i].write || region.accesses[j].write) {continue;}
            let (decision,cert)=m0::decide::decide_with_env(&artifact,i,j,&[]);
            certificates+=usize::from(cert.is_some());
            match decision {
                m0::decide::Decision::None=>checked+=1,
                m0::decide::Decision::Exact(_)=>return Err(M0Refusal::UddpDependence),
                m0::decide::Decision::Unknown(_)=>return Err(M0Refusal::UddpUnknown),
            }
        }
    }
    Ok(M0Audit{
        loop_hash:artifact.hash(),
        checked_cross_pairs:checked,
        self_write_pairs:self_writes,
        emitted_certificates:certificates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::spp_affine_math::{AffineByteAccess,propose};
    fn a(offset:i128,write:bool)->AffineByteAccess {
        AffineByteAccess{backing:71,offset,coefficients:vec![8],width:4,
            write,backing_bytes:512}
    }
    #[test]
    fn even_odd_requires_two_independent_proofs(){
        let region=AffineRegion{trip_counts:vec![64],accesses:vec![
            a(0,true),a(4,true)]};
        let c=propose(&region,&[]).unwrap();
        let p=audit(&region,&c).unwrap();
        assert_eq!(p.checked_cross_pairs,1);
        assert_eq!(p.self_write_pairs,2);
        assert!(!p.loop_hash.is_empty());
    }
    #[test]
    fn forged_certificate_is_rejected_before_solver(){
        let region=AffineRegion{trip_counts:vec![64],accesses:vec![
            a(0,true),a(4,true)]};
        let mut c=propose(&region,&[]).unwrap();
        c.proofs.pop();
        assert_eq!(audit(&region,&c).unwrap_err(),M0Refusal::MathInvalid);
    }
    #[test]
    fn unrepresentable_width_and_range_are_rejected(){
        let mut region=AffineRegion{trip_counts:vec![64],accesses:vec![
            a(0,true),a(4,true)]};
        region.accesses[1].width=8;
        // The byte proof might accept, but the solver mapping refuses mixed
        // element sizes and therefore cannot misinterpret the units.
        let c=propose(&region,&[]);
        if let Ok(c)=c{
            assert_eq!(audit(&region,&c).unwrap_err(),M0Refusal::Unsupported);
        }
    }
}
