//! Independent P3 affine byte-certificate checker.
//! Separate code from the producer. Rejects missing/forged pair proofs.

use crate::opt::spp_affine_math::{
    AffineByteAccess,AffineRegion,Certificate,Method,Refusal,
};

fn checked_access(region:&AffineRegion,a:&AffineByteAccess)->Result<(),Refusal>{
    if a.coefficients.len()!=region.trip_counts.len() ||
        a.width==0 || a.width>16 {return Err(Refusal::InvalidAccess);}
    if region.trip_counts.iter().any(|&n|n==0) {return Ok(());}
    let mut low=a.offset;
    let mut high=a.offset;
    for (coefficient,trip) in a.coefficients.iter().zip(&region.trip_counts){
        let delta=coefficient.checked_mul(i128::from(trip-1))
            .ok_or(Refusal::Overflow)?;
        low=low.checked_add(delta.min(0)).ok_or(Refusal::Overflow)?;
        high=high.checked_add(delta.max(0)).ok_or(Refusal::Overflow)?;
    }
    high=high.checked_add(i128::from(a.width)).ok_or(Refusal::Overflow)?;
    if low<0 || high>i128::from(a.backing_bytes) {
        return Err(Refusal::OutOfBounds);
    }
    Ok(())
}

fn independent_modulo(a:&AffineByteAccess,b:&AffineByteAccess)->bool {
    if a.coefficients.len()!=b.coefficients.len() {return false;}
    let mut divisor=0i128;
    for c in a.coefficients.iter().chain(b.coefficients.iter()){
        let Some(mut next)=c.checked_abs() else{return false;};
        while next!=0 {
            let r=divisor%next;
            divisor=next;
            next=r;
        }
    }
    // Compare every byte of two accesses, instead of trusting the
    // producer's offset-difference interval.
    for first_byte in 0..a.width {
        let Some(a_byte)=a.offset.checked_add(i128::from(first_byte))
            else{return false;};
        for second_byte in 0..b.width {
            let Some(b_byte)=b.offset.checked_add(i128::from(second_byte))
                else{return false;};
            let Some(diff)=a_byte.checked_sub(b_byte) else{return false;};
            if divisor==0 {
                if diff==0 {return false;}
            } else if diff%divisor==0 {return false;}
        }
    }
    true
}

fn independent_footprints(domain:&[u64],a:&AffineByteAccess,b:&AffineByteAccess)->bool {
    if a.coefficients!=b.coefficients || a.coefficients.len()!=domain.len() {
        return false;
    }
    let Some(end_a)=a.offset.checked_add(i128::from(a.width)) else{return false;};
    let Some(end_b)=b.offset.checked_add(i128::from(b.width)) else{return false;};
    let Some(mut footprint)=end_a.max(end_b).checked_sub(a.offset.min(b.offset))
        else{return false;};
    let mut axes=Vec::new();
    for (i,&count) in domain.iter().enumerate(){
        if count<=1 {continue;}
        let Some(stride)=a.coefficients[i].checked_abs() else{return false;};
        if stride==0{return false;}
        axes.push((stride,count));
    }
    axes.sort_unstable();
    for (stride,count) in axes {
        if stride<footprint {return false;}
        let Some(extension)=stride.checked_mul(i128::from(count-1)) else{return false;};
        let Some(total)=footprint.checked_add(extension) else{return false;};
        footprint=total;
    }
    true
}

fn has_noalias(trusted:&[(u64,u64)],a:u64,b:u64)->bool {
    a!=b && trusted.iter().any(|&(x,y)|
        (x==a && y==b) || (y==a && x==b))
}

/// Recalculate every cross-iteration RAW/WAR/WAW pair, including self writes.
/// Trusted NoAlias arguments must have separately verified T1 witnesses.
pub fn verify(
    region:&AffineRegion,certificate:&Certificate,
    trusted_noalias:&[(u64,u64)],
)->Result<(),Refusal> {
    if region.trip_counts.is_empty()||region.trip_counts.len()>4||
        region.accesses.is_empty()||region.accesses.len()>128{
        return Err(Refusal::UnsupportedDomain);
    }
    for a in &region.accesses{checked_access(region,a)?;}
    if certificate.region!=*region{return Err(Refusal::CertificateMismatch);}
    let zero_trip=region.trip_counts.contains(&0);
    let mut next=0usize;
    if !zero_trip {
        for i in 0..region.accesses.len() {
            for j in i..region.accesses.len() {
                let a=&region.accesses[i];
                let b=&region.accesses[j];
                if !(a.write||b.write){continue;}
                let Some(proof)=certificate.proofs.get(next) else{
                    return Err(Refusal::IncompleteCertificate);
                };
                next+=1;
                if proof.first!=i||proof.second!=j {
                    return Err(Refusal::CertificateMismatch);
                }
                let sound=match proof.method {
                    Method::NoAlias=>has_noalias(trusted_noalias,a.backing,b.backing),
                    Method::ModularResidues=>
                        a.backing==b.backing && independent_modulo(a,b),
                    Method::DisjointIterationFootprints=>
                        a.backing==b.backing &&
                        independent_footprints(&region.trip_counts,a,b),
                };
                if !sound {return Err(Refusal::PotentialDependence);}
            }
        }
    }
    if next!=certificate.proofs.len(){return Err(Refusal::IncompleteCertificate);}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::spp_affine_math::{propose,AffineByteAccess};
    #[test]
    fn independent_replay_accepts_even_odd_and_catches_tampering(){
        let region=AffineRegion{
            trip_counts:vec![32],
            accesses:vec![
                AffineByteAccess{backing:1,offset:0,coefficients:vec![8],
                    width:4,write:true,backing_bytes:256},
                AffineByteAccess{backing:1,offset:4,coefficients:vec![8],
                    width:4,write:true,backing_bytes:256},
            ],
        };
        let cert=propose(&region,&[]).unwrap();
        verify(&region,&cert,&[]).unwrap();
        let mut bad=cert.clone();
        bad.proofs[0].method=Method::NoAlias;
        assert_eq!(verify(&region,&bad,&[]),Err(Refusal::PotentialDependence));
        let mut bad=cert.clone();
        bad.proofs[0].first=1;
        assert_eq!(verify(&region,&bad,&[]),Err(Refusal::CertificateMismatch));
    }
}
