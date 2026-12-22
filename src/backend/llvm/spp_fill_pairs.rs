//! P4 isolated LLVM implementation of the first fixed, effect-free JS loop.
//!
//!   for (let i = 0; i < n; i++) { a[2*i] = even; a[2*i+1] = odd; }
//!
//! This entry does execute actual LLVM-generated vector + scalar-tail machine
//! instructions, but is NOT wired to general guest/PC-SSA dispatch. The
//! packet must be independently replayed and the exclusive P0 backing lease
//! must remain held across every native store. There are NO JS callbacks,
//! VM allocations, exception paths, safepoints or deoptimizations inside the
//! native region: those transformations are refused until exact StateMaps
//! and callback/GC handoff have their own verification gates.

use inkwell::context::Context;
use inkwell::memory_buffer::MemoryBuffer;
use inkwell::targets::{InitializationConfig, Target};
use inkwell::OptimizationLevel;

use crate::opt::spp_proof_packet::{self,NoCarryPacket};
use crate::opt::spp_runtime_gate::{self,BindError};
use crate::runtime::buffer::{BufferTable,ElemType};

/// Dynamic integer values arrive as already-checked exact i32 words. This
/// function does NOT perform JS ToNumber/ToInt32/coercion or invoke getters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeRefusal {
    UnsupportedArchitecture,
    InvalidProof,
    UnsupportedLoop,
    WrongLength,
    Bind(BindError),
    Llvm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionStats {
    pub vector_groups: usize,
    pub scalar_tail: usize,
    pub entered_llvm: bool,
}

/// One static, reviewable LLVM module with a four-iteration AVX2 store and
/// scalar remainder. Both loops use checked host-prevalidated extents, so
/// all `nuw`/`inbounds` assumptions are valid for EVERY admitted execution.
/// LLVM must preserve the original store order within each iteration.
const LLVM_FILL_PAIRS: &str = r#"
; ModuleID = 'jx_p4_proved_fillpairs_i32'
source_filename = "jx_p4_proved_fillpairs_i32"
target triple = "x86_64-pc-linux-gnu"

define void @jx_p4_fill_pairs(ptr nocapture nonnull %base, i64 %n, i32 %even, i32 %odd) #0 {
entry:
  %v0 = insertelement <8 x i32> poison, i32 %even, i32 0
  %v1 = insertelement <8 x i32> %v0, i32 %odd, i32 1
  %v2 = insertelement <8 x i32> %v1, i32 %even, i32 2
  %v3 = insertelement <8 x i32> %v2, i32 %odd, i32 3
  %v4 = insertelement <8 x i32> %v3, i32 %even, i32 4
  %v5 = insertelement <8 x i32> %v4, i32 %odd, i32 5
  %v6 = insertelement <8 x i32> %v5, i32 %even, i32 6
  %v7 = insertelement <8 x i32> %v6, i32 %odd, i32 7
  %groups = lshr i64 %n, 2
  br label %vcheck
vcheck:
  %g = phi i64 [0, %entry], [%gnext, %vbody]
  %more = icmp ult i64 %g, %groups
  br i1 %more, label %vbody, label %scalar_entry
vbody:
  %vbyte = shl nuw i64 %g, 5
  %vptr = getelementptr inbounds i8, ptr %base, i64 %vbyte
  store <8 x i32> %v7, ptr %vptr, align 4
  %gnext = add nuw i64 %g, 1
  br label %vcheck
scalar_entry:
  %first = shl nuw i64 %groups, 2
  br label %scheck
scheck:
  %i = phi i64 [%first, %scalar_entry], [%inext, %sbody]
  %smore = icmp ult i64 %i, %n
  br i1 %smore, label %sbody, label %done
sbody:
  %sbyte = shl nuw i64 %i, 3
  %sptr = getelementptr inbounds i8, ptr %base, i64 %sbyte
  store i32 %even, ptr %sptr, align 4
  %oddptr = getelementptr inbounds i8, ptr %sptr, i64 4
  store i32 %odd, ptr %oddptr, align 4
  %inext = add nuw i64 %i, 1
  br label %scheck
done:
  ret void
}
attributes #0 = { nounwind "target-features"="+avx2" }
"#;

/// P8: the kernel's immutable LLVM IR and compiled machine code are reusable
/// within one native thread. The JIT is per-thread because LLVM ExecutionEngine
/// is not Sync; each invocation still replays all proof, layout, AVX2 and
/// moving-buffer lease guards before executing. The leaked Context is a single
/// process-lifetime owner per compiling thread, not one allocation per call.
#[cfg(target_arch="x86_64")]
thread_local! {
    static FILL_PAIRS_ENGINE:
        std::cell::RefCell<Option<inkwell::execution_engine::ExecutionEngine<'static>>> =
        const {std::cell::RefCell::new(None)};
    #[cfg(test)]
    static FILL_PAIRS_JIT_COMPILES:std::cell::Cell<u64> =
        const {std::cell::Cell::new(0)};
}

/// Explicit native entry for independently checked no-dependence proof.
/// The stored packet alone does not authorize execution; we re-run the M0
/// verdicts, independent pair/byte checker, exact layout, runtime length and
/// exclusive backing checks BEFORE performing any native guest store.
///
/// No VM activation or arbitrary JS values may reach this API. It is a P4
/// fixed-kernel executor, not production fillPairs JS function dispatch.
pub fn execute_proved_fill_pairs(
    table:&mut BufferTable,buffer_id:usize,iterations:usize,
    even:i32,odd:i32,packet:&NoCarryPacket,
)->Result<ExecutionStats,NativeRefusal>{
    #[cfg(not(target_arch="x86_64"))]
    { let _=(table,buffer_id,iterations,even,odd,packet); return Err(NativeRefusal::UnsupportedArchitecture); }
    #[cfg(target_arch="x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return Err(NativeRefusal::UnsupportedArchitecture);
        }
        let region=&packet.region;
        spp_proof_packet::replay(region,packet).map_err(|_|NativeRefusal::InvalidProof)?;
        if region.trip_counts.as_slice()!=[iterations as u64] ||
           region.accesses.len()!=2 || region.accesses.iter().enumerate().any(|(i,a)|{
               a.backing!=buffer_id as u64 || !a.write || a.width!=4 ||
               a.offset!=i as i128*4 || a.coefficients.as_slice()!=[8]
           }) {
            return Err(NativeRefusal::UnsupportedLoop);
        }
        // Prevent overflow in native nuw/getelementptr assumptions and
        // guarantee that the vector body and scalar tail fit the allocation.
        let extent=iterations.checked_mul(8).ok_or(NativeRefusal::WrongLength)?;
        let size=table.byte_len(buffer_id);
        if size<extent || region.accesses.iter().any(|a|a.backing_bytes!=size as u64) {
            return Err(NativeRefusal::WrongLength);
        }
        let n=u64::try_from(iterations).map_err(|_|NativeRefusal::WrongLength)?;
        // Native guard checks above are refreshed on EVERY call. The JIT
        // cache holds only immutable machine code, never raw backing pointers,
        // heap/object IDs, lease lifetimes or previous proof decisions.
        FILL_PAIRS_ENGINE.with(|cell|{
            let mut cache=cell.borrow_mut();
            if cache.is_none(){
                Target::initialize_native(&InitializationConfig::default())
                    .map_err(|_|NativeRefusal::Llvm)?;
                let ctx: &'static Context=Box::leak(Box::new(Context::create()));
                let source=MemoryBuffer::create_from_memory_range_copy(
                    LLVM_FILL_PAIRS.as_bytes(),"jx_p4_fill_pairs");
                let module=ctx.create_module_from_ir(source).map_err(|_|NativeRefusal::Llvm)?;
                module.verify().map_err(|_|NativeRefusal::Llvm)?;
                let engine=module.create_jit_execution_engine(OptimizationLevel::Aggressive)
                    .map_err(|_|NativeRefusal::Llvm)?;
                // Make sure the symbol is generated and resolved before guest
                // effects; a failure cannot be cached as an executable.
                type Entry=unsafe extern "C" fn(*mut u8,u64,i32,i32);
                let _=unsafe {engine.get_function::<Entry>("jx_p4_fill_pairs")}
                    .map_err(|_|NativeRefusal::Llvm)?;
                *cache=Some(engine);
                #[cfg(test)]
                FILL_PAIRS_JIT_COMPILES.with(|n|n.set(n.get()+1));
            }
            type Entry=unsafe extern "C" fn(*mut u8,u64,i32,i32);
            let engine=cache.as_ref().ok_or(NativeRefusal::Llvm)?;
            let entry=unsafe {engine.get_function::<Entry>("jx_p4_fill_pairs")}
                .map_err(|_|NativeRefusal::Llvm)?;
            let mut borrowed=spp_runtime_gate::bind_single_backing(
                table,buffer_id,ElemType::I32,region,&packet.byte_certificate,
            ).map_err(NativeRefusal::Bind)?;
            let bytes=borrowed.llvm_bytes_mut();
            if extent>bytes.len(){return Err(NativeRefusal::WrongLength);}
            // SAFETY: the independent P2 replay and P4 runtime checks are
            // re-executed, the exclusive VM-owned lease is current, and this
            // fixed leaf has no callbacks, safepoints, exceptions or GC entry.
            unsafe {entry.call(bytes.as_mut_ptr(),n,even,odd)};
            Ok(ExecutionStats{
                vector_groups:iterations/4,
                scalar_tail:iterations%4,
                entered_llvm:true,
            })
        })

    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn has_avx2() -> bool {
        #[cfg(target_arch = "x86_64")]
        { std::arch::is_x86_feature_detected!("avx2") }
        #[cfg(not(target_arch = "x86_64"))]
        { false }
    }
    use crate::opt::spp_affine_math::{AffineByteAccess,AffineRegion};
    use crate::opt::spp_proof_packet::propose;

    fn packet(id:usize,n:usize,backing_bytes:usize)->NoCarryPacket {
        let accesses=[0,4].into_iter().map(|offset|AffineByteAccess{
            backing:id as u64,offset,coefficients:vec![8],width:4,
            write:true,backing_bytes:backing_bytes as u64,
        }).collect();
        propose(&AffineRegion{trip_counts:vec![n as u64],accesses}).unwrap()
    }

    #[test]
    fn p8_reuses_machine_code_with_independent_backing_leases() {
        if !has_avx2(){return;}
        let start=FILL_PAIRS_JIT_COMPILES.with(|n|n.get());
        for backing in [19usize,29,39] {
            let mut table=BufferTable::new();
            table.insert(backing,vec![0x5a;136],None);
            let proof=packet(backing,16,136);
            let stats=execute_proved_fill_pairs(
                &mut table,backing,16,backing as i32,77,&proof).unwrap();
            assert!(stats.entered_llvm);
            let bytes=table.read_range(backing,0,136).unwrap();
            for chunk in bytes[..128].chunks_exact(8){
                assert_eq!(i32::from_le_bytes(chunk[..4].try_into().unwrap()),backing as i32);
                assert_eq!(i32::from_le_bytes(chunk[4..].try_into().unwrap()),77);
            }
            assert_eq!(&bytes[128..],&[0x5a;8]);
        }
        let end=FILL_PAIRS_JIT_COMPILES.with(|n|n.get());
        assert!(end==start || end==start+1,"one JIT compile per thread");
    }

    #[test]
    fn actual_llvm_machine_code_writes_exact_even_odd_with_tail() {
        if !has_avx2() { return; }
        for n in [1usize,2,3,4,5,7,8,9,31,32,33,127,128,129,1024] {
            let mut table=BufferTable::new();
            table.insert(19,vec![0x5a; n*8+16],None);
            let proof=packet(19,n,n*8+16);
            let stats=execute_proved_fill_pairs(&mut table,19,n,10,20,&proof).unwrap();
            assert_eq!((stats.vector_groups,stats.scalar_tail), (n/4,n%4));
            assert!(stats.entered_llvm);
            let bytes=table.read_range(19,0,n*8+16).unwrap();
            for pair in bytes[..n*8].chunks_exact(8){
                assert_eq!(i32::from_le_bytes(pair[..4].try_into().unwrap()),10);
                assert_eq!(i32::from_le_bytes(pair[4..].try_into().unwrap()),20);
            }
            assert_eq!(&bytes[n*8..],&[0x5a;16]);
        }
    }

    #[test]
    fn a_remapped_backing_refuses_old_identity_before_any_native_store() {
        if !has_avx2() { return; }
        let mut table=BufferTable::new();
        table.insert(19,vec![0x5a;80],None);
        let proof=packet(19,8,80);
        let mut relocation=vec![usize::MAX;20];
        relocation[19]=2;
        table.remap_live(&relocation);
        // A physical remap cannot turn the old P2 proof into an authority
        // for the new identity; the original ID is now unknown.
        assert_eq!(
            execute_proved_fill_pairs(&mut table,19,8,10,20,&proof),
            Err(NativeRefusal::WrongLength)
        );
        assert_eq!(table.read_range(2,0,80),Some(vec![0x5a;80]));
    }

    #[test]
    fn altered_proof_or_resize_is_refused_without_guest_writes() {
        if !has_avx2() { return; }
        let mut table=BufferTable::new();
        table.insert(19,vec![0x5a;80],None);
        let mut proof=packet(19,8,80);
        proof.byte_certificate.proofs.pop();
        assert_eq!(execute_proved_fill_pairs(&mut table,19,8,10,20,&proof),Err(NativeRefusal::InvalidProof));
        assert_eq!(table.read_range(19,0,80),Some(vec![0x5a;80]));
        let proof=packet(19,8,80);
        assert_eq!(execute_proved_fill_pairs(&mut table,19,9,10,20,&proof),Err(NativeRefusal::UnsupportedLoop));
        assert_eq!(table.read_range(19,0,80),Some(vec![0x5a;80]));
        table.insert(19,vec![0x5a;80],Some(160));
        assert!(matches!(execute_proved_fill_pairs(&mut table,19,8,10,20,&proof),Err(NativeRefusal::Bind(BindError::Lease(_)))));
        assert_eq!(table.read_range(19,0,80),Some(vec![0x5a;80]));
    }
}
