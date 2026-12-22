//! P2: replayable, bounded no-cross-iteration-memory-dependence evidence.
//!
//! A packet contains a complete independently replayable JX byte-certificate
//! (including self-write pairs), plus the M0/UDDP result for EVERY cross-access
//! pair with a write. Replaying calls both the independent byte verifier and
//! M0 anew; every admitted cross-pair now requires an independently checkable
//! serialized M0 no-dependence witness. Absent witness means refusal.
//!
//! This checks mathematical memory dependences only. Native admission also
//! needs exact JavaScript integer/FP semantics, no callbacks, stable backing,
//! GC roots, bytecode/PC-SSA identity and complete exit StateMaps.

use crate::opt::spp_affine_math::{self,AffineRegion,Certificate};
use crate::opt::spp_m0_audit::{lower_uniform,M0Refusal};
use crate::verify::spp_affine;
use m0::decide::Decision;

/// An explicit record per checked pair. No missing pair can silently pass.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct M0PairRecord {
    pub left: usize,
    pub right: usize,
    /// Exact `m0-check`-compatible JSON certificate. Production P2 demands
    /// this be Some with a complete no-dependence refutation witness; a
    /// missing/refuted/unknown M0 response must never authorize native code.
    pub solver_certificate: Option<Vec<u8>>,
}

/// A replayable proof artifact. Its fields are immutable evidence, not an
/// executable capability: a caller must rederive the exact input region and
/// replay this packet immediately before native admission.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NoCarryPacket {
    pub region: AffineRegion,
    pub byte_certificate: Certificate,
    pub m0_loop_hash: String,
    pub m0_pairs: Vec<M0PairRecord>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketRefusal {
    InvalidByteCertificate,
    M0(M0Refusal),
    WrongLoopHash,
    MissingOrChangedPair,
    UnexpectedDependence,
    SolverError,
    MissingM0Witness,
    MalformedM0Witness,
}

fn required_pairs(region: &AffineRegion) -> Vec<(usize,usize)> {
    if region.trip_counts.contains(&0) { return Vec::new(); }
    let mut out=Vec::new();
    for i in 0..region.accesses.len() {
        for j in (i+1)..region.accesses.len() {
            if region.accesses[i].write || region.accesses[j].write {
                out.push((i,j));
            }
        }
    }
    out
}

fn derive_m0_pairs(region:&AffineRegion)->Result<(String,Vec<M0PairRecord>),PacketRefusal>{
    let loop_=lower_uniform(region).map_err(PacketRefusal::M0)?;
    let mut records=Vec::new();
    for (left,right) in required_pairs(region) {
        let (decision, certificate)=m0::decide::decide_with_env(&loop_,left,right,&[]);
        match decision {
            Decision::None => {},
            Decision::Exact(_) => return Err(PacketRefusal::UnexpectedDependence),
            Decision::Unknown(_) => return Err(PacketRefusal::M0(M0Refusal::UddpUnknown)),
        }
        // A mathematical NONE verdict without a transportable witness is
        // insufficient for independent `m0-check`. Refuse these shapes until
        // the checker supports a complete proof. This is stronger than the
        // original informative certificate count.
        let cert=certificate.ok_or(PacketRefusal::MissingM0Witness)?;
        if cert.pair!=(left,right) || cert.loop_hash!=loop_.hash() ||
            !matches!(cert.claim,m0::certificate::Claim::None) {
            return Err(PacketRefusal::MalformedM0Witness);
        }
        let solver_certificate=Some(serde_json::to_vec(&cert)
            .map_err(|_|PacketRefusal::SolverError)?);
        records.push(M0PairRecord{left,right,solver_certificate});
    }
    Ok((loop_.hash(),records))
}

/// Export the exact M0 Loop JSON and *all* no-dependence certificate JSON
/// in the `m0-check` independent verifier's disk protocol. No caller
/// certificate, omitted pair, or forged loop hash may create an export:
/// source region and every serialized proof are rebound and checked first.
///
/// Consumers must run the separately compiled `m0-check LOOP.json CERTS.json`
/// and require exit=0 / `ACCEPT` BEFORE using this proof as trusted M0
/// evidence. This function only exports the exact transport envelope; it does
/// not claim the in-process M0 solver is its own independent verifier.
pub fn export_m0_checker_bundle(
    region:&AffineRegion,packet:&NoCarryPacket,
)->Result<(Vec<u8>,Vec<u8>),PacketRefusal>{
    replay(region,packet)?;
    let loop_=lower_uniform(region).map_err(PacketRefusal::M0)?;
    if loop_.hash()!=packet.m0_loop_hash{return Err(PacketRefusal::WrongLoopHash);}
    let mut certs=Vec::new();
    for pair in &packet.m0_pairs {
        let bytes=pair.solver_certificate.as_ref()
            .ok_or(PacketRefusal::MissingM0Witness)?;
        let cert:m0::certificate::Certificate=serde_json::from_slice(bytes)
            .map_err(|_|PacketRefusal::MalformedM0Witness)?;
        if cert.pair!=(pair.left,pair.right) || cert.loop_hash!=loop_.hash() ||
            !matches!(cert.claim,m0::certificate::Claim::None) {
            return Err(PacketRefusal::MalformedM0Witness);
        }
        certs.push(cert);
    }
    if certs.is_empty() {return Err(PacketRefusal::MissingM0Witness);}
    let loop_json=serde_json::to_vec(&loop_)
        .map_err(|_|PacketRefusal::SolverError)?;
    let certs_json=serde_json::to_vec(&certs)
        .map_err(|_|PacketRefusal::SolverError)?;
    Ok((loop_json,certs_json))
}

/// Strict opt-in compiler-time independent checker gate. It runs the
/// separately built `m0-check` executable on the precise loop and complete
/// M0 witness list, never on an optimizer acceptance flag. No JS heap or
/// native backing is borrowed while the checker process executes.
///
/// A checker failure, missing executable, malformed artifact or I/O failure
/// refuses native admission BEFORE effects. This is intentionally expensive
/// and is not a substitute for immutable code cache / in-process formal
/// checker integration in a future production release.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum ExternalM0Refusal { Packet(PacketRefusal), Io, CheckerRejected }

pub fn independent_m0_check(
    region:&AffineRegion,packet:&NoCarryPacket,checker:&std::path::Path,
)->Result<(),ExternalM0Refusal>{
    use std::io::Write;
    use std::sync::atomic::{AtomicU64,Ordering};
    static NEXT_RUN:AtomicU64=AtomicU64::new(0);
    let (loop_json,cert_json)=export_m0_checker_bundle(region,packet)
        .map_err(ExternalM0Refusal::Packet)?;
    let nonce=NEXT_RUN.fetch_add(1,Ordering::Relaxed);
    let stamp=std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_|ExternalM0Refusal::Io)?.as_nanos();
    let directory=std::env::temp_dir().join(format!(
        "jx-m0-check-{}-{stamp}-{nonce}",std::process::id()
    ));
    std::fs::create_dir(&directory).map_err(|_|ExternalM0Refusal::Io)?;
    let run=(||{
        let loop_path=directory.join("loop.json");
        let proof_path=directory.join("certificates.json");
        for (path,contents) in [(&loop_path,&loop_json),(&proof_path,&cert_json)] {
            let mut file=std::fs::OpenOptions::new().write(true).create_new(true)
                .open(path).map_err(|_|ExternalM0Refusal::Io)?;
            file.write_all(contents).map_err(|_|ExternalM0Refusal::Io)?;
            file.sync_all().map_err(|_|ExternalM0Refusal::Io)?;
        }
        let output=std::process::Command::new(checker)
            .arg(&loop_path).arg(&proof_path).output()
            .map_err(|_|ExternalM0Refusal::Io)?;
        if output.status.success() && output.stdout==b"ACCEPT\n" {
            Ok(())
        }else{Err(ExternalM0Refusal::CheckerRejected)}
    })();
    let _=std::fs::remove_dir_all(&directory);
    run
}

/// P7: per-thread bounded cache of *successful independent* M0 verifications.
/// Keyed by every byte of the exact region/packet and the canonical checker
/// executable's filesystem identity. Changed proof, checker replacement,
/// in-place rewrite, chmod or metadata failure is a cache miss (or refusal).
/// Every lookup replays the independently exported proof bundle first; only
/// the external subprocess invocation is skipped on a successful hit.
/// Never cache rejection, and never confer any authority over runtime buffer
/// identity, GC roots, view lengths or the execution lease.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CheckerIdentity {
    path:std::path::PathBuf, size:u64,
    #[cfg(unix)] dev:u64,
    #[cfg(unix)] ino:u64,
    #[cfg(unix)] mtime:i64,
    #[cfg(unix)] mtime_ns:i64,
    #[cfg(unix)] ctime:i64,
    #[cfg(unix)] ctime_ns:i64,
    modified:std::time::SystemTime,
}
fn checker_identity(path:&std::path::Path)->Result<CheckerIdentity,ExternalM0Refusal>{
    let canonical=std::fs::canonicalize(path).map_err(|_|ExternalM0Refusal::Io)?;
    let m=std::fs::metadata(&canonical).map_err(|_|ExternalM0Refusal::Io)?;
    if !m.is_file(){return Err(ExternalM0Refusal::Io);}
    #[cfg(unix)] use std::os::unix::fs::MetadataExt;
    Ok(CheckerIdentity{
        path:canonical,size:m.len(),
        #[cfg(unix)] dev:m.dev(),
        #[cfg(unix)] ino:m.ino(),
        #[cfg(unix)] mtime:m.mtime(),
        #[cfg(unix)] mtime_ns:m.mtime_nsec(),
        #[cfg(unix)] ctime:m.ctime(),
        #[cfg(unix)] ctime_ns:m.ctime_nsec(),
        modified:m.modified().map_err(|_|ExternalM0Refusal::Io)?,
    })
}
#[derive(Debug,Clone,PartialEq,Eq)]
struct ProofCacheKey{
    digest:[u8;32],checker:CheckerIdentity,
}
thread_local! {
    static VERIFIED_PROOFS:std::cell::RefCell<Vec<ProofCacheKey>> =
        const {std::cell::RefCell::new(Vec::new())};
}
const MAX_VERIFIED_PROOFS:usize=64;
pub fn independent_m0_check_cached(
    region:&AffineRegion,packet:&NoCarryPacket,checker:&std::path::Path,
)->Result<(),ExternalM0Refusal>{
    // Full replay happens even on a cache hit: malformed/tampered subjects
    // cannot obtain authority merely by colliding on a weak "loop name".
    let (loop_json,cert_json)=export_m0_checker_bundle(region,packet)
        .map_err(ExternalM0Refusal::Packet)?;
    let stamp=checker_identity(checker)?;
    let digest=*blake3::hash(
        &bincode::serialize(&(region,packet,&loop_json,&cert_json))
            .map_err(|_|ExternalM0Refusal::Io)?
    ).as_bytes();
    let key=ProofCacheKey{digest,checker:stamp.clone()};
    if VERIFIED_PROOFS.with(|cache|{
        let mut cache=cache.borrow_mut();
        if let Some(pos)=cache.iter().position(|candidate|candidate==&key){
            let entry=cache.remove(pos);
            cache.push(entry);
            true
        }else{false}
    }){return Ok(());}
    // The first subject ALWAYS invokes the separately built checker. Recheck
    // its on-disk identity afterwards so a concurrently changed executable
    // cannot seed a stale successful cache entry.
    independent_m0_check(region,packet,checker)?;
    if checker_identity(checker)? != stamp {
        return Err(ExternalM0Refusal::Io);
    }
    VERIFIED_PROOFS.with(|cache|{
        let mut cache=cache.borrow_mut();
        if cache.len()==MAX_VERIFIED_PROOFS{cache.remove(0);}
        cache.push(key);
    });
    Ok(())
}

/// Produce *candidate* evidence; check it independently before use.
pub fn propose(region:&AffineRegion)->Result<NoCarryPacket,PacketRefusal>{
    let byte_certificate=spp_affine_math::propose(region,&[])
        .map_err(|_|PacketRefusal::InvalidByteCertificate)?;
    spp_affine::verify(region,&byte_certificate,&[])
        .map_err(|_|PacketRefusal::InvalidByteCertificate)?;
    let (m0_loop_hash,m0_pairs)=derive_m0_pairs(region)?;
    Ok(NoCarryPacket{region:region.clone(),byte_certificate,m0_loop_hash,m0_pairs})
}

/// Replay *against the exact input region*, recomputing all checks. This does
/// not merely compare a signature or accept a producer's recorded Boolean.
pub fn replay(region:&AffineRegion,packet:&NoCarryPacket)->Result<(),PacketRefusal>{
    if region!=&packet.region {
        return Err(PacketRefusal::InvalidByteCertificate);
    }
    spp_affine::verify(region,&packet.byte_certificate,&[])
        .map_err(|_|PacketRefusal::InvalidByteCertificate)?;
    let (hash,pairs)=derive_m0_pairs(region)?;
    if packet.m0_loop_hash!=hash {return Err(PacketRefusal::WrongLoopHash);}
    if packet.m0_pairs!=pairs {return Err(PacketRefusal::MissingOrChangedPair);}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::spp_affine_math::AffineByteAccess;

    fn a(offset:i128,step:i128,write:bool)->AffineByteAccess {
        AffineByteAccess{backing:77,offset,coefficients:vec![step],
            width:4,write,backing_bytes:2048}
    }
    fn fill_pairs()->AffineRegion {
        AffineRegion{trip_counts:vec![128],accesses:vec![a(0,8,true),a(4,8,true)]}
    }
    #[test]
    fn p7_verified_subject_cache_skips_checker_but_invalidates_on_change() {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicU64,Ordering};
        static UNIQUE:AtomicU64=AtomicU64::new(0);
        let Ok(checker)=std::env::var("JX_M0_CHECKER_BIN") else{return;};
        let checker=std::path::PathBuf::from(checker);
        if !checker.is_file(){return;}
        let dir=std::env::temp_dir().join(format!("jx-p7-cache-{}-{}",
            std::process::id(),UNIQUE.fetch_add(1,Ordering::Relaxed)));
        std::fs::create_dir(&dir).unwrap();
        let wrapper=dir.join("m0-wrapper.sh");
        let calls=dir.join("calls");
        let body=format!("#!/bin/sh\nprintf 'x\\n' >> '{}'\nexec '{}' \"$@\"\n",
            calls.display(),checker.display());
        std::fs::write(&wrapper,&body).unwrap();
        std::fs::set_permissions(&wrapper,std::fs::Permissions::from_mode(0o700)).unwrap();
        let a=fill_pairs(); let packet=propose(&a).unwrap();
        independent_m0_check_cached(&a,&packet,&wrapper).unwrap();
        independent_m0_check_cached(&a,&packet,&wrapper).unwrap();
        assert_eq!(std::fs::read_to_string(&calls).unwrap().lines().count(),1);
        let mut different=a.clone();
        for a in &mut different.accesses {a.backing+=1;}
        let other=propose(&different).unwrap();
        independent_m0_check_cached(&different,&other,&wrapper).unwrap();
        assert_eq!(std::fs::read_to_string(&calls).unwrap().lines().count(),2);
        // Changed checker identity MUST force another independent execution.
        std::fs::write(&wrapper,format!("{body}\n# invalidated\n")).unwrap();
        independent_m0_check_cached(&a,&packet,&wrapper).unwrap();
        assert_eq!(std::fs::read_to_string(&calls).unwrap().lines().count(),3);
        let mut corrupt=packet.clone();
        corrupt.m0_loop_hash.push('X');
        assert!(independent_m0_check_cached(&a,&corrupt,&wrapper).is_err());
        assert_eq!(std::fs::read_to_string(&calls).unwrap().lines().count(),3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn certified_even_odd_round_trip_includes_self_writes() {
        let r=fill_pairs();
        let packet=propose(&r).unwrap();
        assert_eq!(packet.byte_certificate.proofs.len(),3);
        assert_eq!(packet.m0_pairs.len(),1);
        assert_eq!((packet.m0_pairs[0].left,packet.m0_pairs[0].right),(0,1));
        replay(&r,&packet).unwrap();
    }
    #[test]
    fn stale_hash_missing_pair_or_math_claim_fails_closed() {
        let r=fill_pairs();
        let mut p=propose(&r).unwrap();
        p.m0_loop_hash.push('X');
        assert_eq!(replay(&r,&p),Err(PacketRefusal::WrongLoopHash));
        let mut p=propose(&r).unwrap();
        p.m0_pairs.clear();
        assert_eq!(replay(&r,&p),Err(PacketRefusal::MissingOrChangedPair));
        let mut p=propose(&r).unwrap();
        p.byte_certificate.proofs.pop();
        assert_eq!(replay(&r,&p),Err(PacketRefusal::InvalidByteCertificate));
        let p=propose(&r).unwrap();
        let mut altered=r.clone(); altered.accesses[1].offset=8;
        assert_eq!(replay(&altered,&p),Err(PacketRefusal::InvalidByteCertificate));
    }
    #[test]
    fn inter_iteration_stencil_dependence_never_admitted() {
        let region=AffineRegion{trip_counts:vec![128],accesses:vec![
            a(4,4,true),a(0,4,false)]};
        assert_eq!(propose(&region),Err(PacketRefusal::InvalidByteCertificate));
    }
    #[test]
    fn packet_serialization_roundtrip_is_replayable() {
        let region=fill_pairs();
        let packet=propose(&region).unwrap();
        let bytes=bincode::serialize(&packet).unwrap();
        let restored:NoCarryPacket=bincode::deserialize(&bytes).unwrap();
        assert_eq!(restored,packet);
        replay(&region,&restored).unwrap();
        let mut tampered=restored;
        tampered.m0_pairs[0].solver_certificate=Some(vec![1,2,3]);
        assert_eq!(replay(&region,&tampered),Err(PacketRefusal::MissingOrChangedPair));
    }
    #[test]
    fn all_m0_proofs_export_with_hash_pair_and_none_claim() {
        let region=fill_pairs();
        let packet=propose(&region).unwrap();
        let (loop_json,proof_json)=export_m0_checker_bundle(&region,&packet).unwrap();
        let loop_:m0::ir::Loop=serde_json::from_slice(&loop_json).unwrap();
        let certs:Vec<m0::certificate::Certificate>=serde_json::from_slice(&proof_json).unwrap();
        assert_eq!(certs.len(),1);
        assert_eq!(certs[0].loop_hash,loop_.hash());
        assert_eq!(certs[0].pair,(0,1));
        assert!(matches!(certs[0].claim,m0::certificate::Claim::None));
        assert!(!certs[0].checker.is_empty());
    }
    #[test]
    fn separately_built_m0_checker_replays_serialized_witness() {
        // Opt-in external integration test. The executable is built from
        // m0/src/checker/main.rs as a *separate process*, not the optimizer.
        // No executable path is inferred from the source snapshot.
        let Ok(checker)=std::env::var("JX_M0_CHECKER_BIN") else {return;};
        let region=fill_pairs();
        let packet=propose(&region).unwrap();
        let (loop_json,certs_json)=export_m0_checker_bundle(&region,&packet).unwrap();
        let folder=std::env::temp_dir().join(format!("jx-p2-check-{}",std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let loop_path=folder.join("loop.json");
        let cert_path=folder.join("certs.json");
        std::fs::write(&loop_path,loop_json).unwrap();
        std::fs::write(&cert_path,&certs_json).unwrap();
        let result=std::process::Command::new(&checker)
            .arg(&loop_path).arg(&cert_path).output().unwrap();
        assert!(result.status.success(),"m0-check refused valid packet: {}",
            String::from_utf8_lossy(&result.stderr));
        assert!(String::from_utf8_lossy(&result.stdout).contains("ACCEPT"));
        // Tamper a transported witness without changing the mathematical
        // source loop. Independent checker, not JX solver, must refuse it.
        let mut forged:serde_json::Value=serde_json::from_slice(&certs_json).unwrap();
        forged[0]["loop_hash"]=serde_json::Value::String("forged".into());
        std::fs::write(&cert_path,serde_json::to_vec(&forged).unwrap()).unwrap();
        let rejected=std::process::Command::new(&checker)
            .arg(&loop_path).arg(&cert_path).output().unwrap();
        assert!(!rejected.status.success(),"m0-check accepted forged loop hash");
        let _=std::fs::remove_dir_all(&folder);
    }
    #[test]
    fn independent_checker_is_mandatory_for_strict_native_admission() {
        let Ok(path)=std::env::var("JX_M0_CHECKER_BIN") else{return;};
        let region=fill_pairs();
        let packet=propose(&region).unwrap();
        independent_m0_check(&region,&packet,std::path::Path::new(&path)).unwrap();
        assert_eq!(
            independent_m0_check(&region,&packet,std::path::Path::new("/missing/m0-check")),
            Err(ExternalM0Refusal::Io)
        );
    }
    #[test]
    fn non_uniform_width_refuses_m0_mapping() {
        let mut r=fill_pairs();
        r.accesses[1].width=8;
        if spp_affine_math::propose(&r,&[]).is_ok() {
            assert!(matches!(propose(&r),Err(PacketRefusal::M0(M0Refusal::Unsupported))));
        }
    }
}
