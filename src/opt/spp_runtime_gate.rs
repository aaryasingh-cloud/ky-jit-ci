//! Guarded runtime binding for independently checked same-buffer affine plans.
//!
//! This gate deliberately does not lower LLVM/SIMD or execute arbitrary JS.
//! A certified region alone cannot prove a JavaScript callback-free loop;
//! P4 must also discharge T1, numeric, VM continuation and effects.

use crate::opt::spp_affine_math::{AffineRegion, Certificate};
use crate::runtime::buffer::{BackingLease, BufferTable, ElemType, LeaseError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindError {
    Unverified,
    WrongBuffer,
    WrongElementKind,
    WrongBackingLength,
    UnalignedAccess,
    Lease(LeaseError),
}

/// A native compiler may extract the base pointer only under this RAII guard.
/// Dropping it ends raw-pointer validity and permits GC remap/detach again.
#[derive(Debug)]
pub struct CertifiedBacking<'a> {
    lease: BackingLease<'a>,
    guarded_region: AffineRegion,
    pub captured_epoch: u64,
}

/// Enter without any guest-side effects. The byte-address proof is rechecked,
/// then the actual storage identity/size/type is bound to an exclusive lease.
/// Only one private backing is supported: distinct JS views and aliases need
/// an independent runtime identity/NoAlias guard.
pub fn bind_single_backing<'a>(
    table: &'a mut BufferTable,
    buffer_id: usize,
    kind: ElemType,
    region: &AffineRegion,
    certificate: &Certificate,
) -> Result<CertifiedBacking<'a>, BindError> {
    crate::verify::spp_affine::verify(region, certificate, &[])
        .map_err(|_| BindError::Unverified)?;
    let size = kind.bpe() as u64;
    if !region.accesses.iter().all(|a| {
        a.backing == buffer_id as u64 && a.width == size as u32
    }) {
        return Err(BindError::WrongBuffer);
    }
    if !region.accesses.iter().all(|a| {
        a.offset.rem_euclid(i128::from(size)) == 0 &&
        a.coefficients.iter().all(|c| c.rem_euclid(i128::from(size)) == 0)
    }) {
        return Err(BindError::UnalignedAccess);
    }
    let real_size = table.byte_len(buffer_id) as u64;
    if !region.accesses.iter().all(|a| a.backing_bytes == real_size) {
        return Err(BindError::WrongBackingLength);
    }
    let len = (real_size / size) as usize;
    if real_size % size != 0 { return Err(BindError::WrongElementKind); }
    let lease = table.acquire_backing_lease(buffer_id, 0, len, kind)
        .map_err(BindError::Lease)?;
    // Epoch and base address remain stable through the borrow. No JS
    // callbacks or GC entry are allowed while this lease is active.
    let captured_epoch=lease.captured_epoch;
    Ok(CertifiedBacking {
        lease,
        guarded_region: region.clone(),
        captured_epoch,
    })
}


impl CertifiedBacking<'_> {
    /// Internal-only native lowering handoff. The returned borrow is tied to
    /// the P0 lease lifetime; LLVM must neither retain its pointer nor call
    /// back into JavaScript/GC or deopt until native execution returns.
    #[cfg(feature = "llvm-backend")]
    pub(crate) fn llvm_bytes_mut(&mut self) -> &mut [u8] {
        self.lease.bytes_mut()
    }
}

/// Execution metadata is based on machine-lane group counts, not proof
/// admissions. SIMD is optional and only used when the CPU supports AVX2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterleavedStats {
    pub simd_groups: usize,
    pub scalar_iterations: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelError {
    UnsupportedLayout,
    Overflow,
}

/// P5A prototype: one precisely recognized integer-only loop shape.
///
/// for (i=0;i<n;i++) {
///   a[2*i] = even;
///   a[2*i+1] = odd;
/// }
///
/// This is NOT a generic JS callback or LLVM lowering: conversion of
/// arguments and callback-free-effect proof remain obligations of P4.
/// It is useful for proving that a certified same-buffer layout can
/// execute actual AVX2 native stores under a stable lease.
impl CertifiedBacking<'_> {
    pub fn execute_interleaved_i32(
        &mut self, even: i32, odd: i32, allow_simd: bool,
    ) -> Result<InterleavedStats, KernelError> {
        let region=&self.guarded_region;
        if self.lease.element_kind != ElemType::I32 ||
            region.trip_counts.len()!=1 || region.accesses.len()!=2 {
            return Err(KernelError::UnsupportedLayout);
        }
        let n=usize::try_from(region.trip_counts[0])
            .map_err(|_| KernelError::Overflow)?;
        let expected=[0i128,4i128];
        for (i,a) in region.accesses.iter().enumerate() {
            if !a.write || a.width!=4 || a.coefficients!=[8] ||
                a.offset != expected[i] {
                return Err(KernelError::UnsupportedLayout);
            }
        }
        let extent=n.checked_mul(8).ok_or(KernelError::Overflow)?;
        let bytes=self.lease.bytes_mut();
        if extent>bytes.len() { return Err(KernelError::UnsupportedLayout); }
        let mut done=0usize;
        let mut simd_groups=0usize;
        #[cfg(target_arch="x86_64")]
        if allow_simd && std::arch::is_x86_feature_detected!("avx2") {
            let groups=n/4;
            if groups>0 {
                // SAFETY: borrow-scoped stable store, n*8 <= bytes.len,
                // AVX2 runtime detection, and four full iterations/group.
                unsafe {
                    write_interleaved_avx2(bytes.as_mut_ptr(),groups,even,odd);
                }
                done=groups*4;
                simd_groups=groups;
            }
        }
        for i in done..n {
            let p=i*8;
            bytes[p..p+4].copy_from_slice(&even.to_le_bytes());
            bytes[p+4..p+8].copy_from_slice(&odd.to_le_bytes());
        }
        Ok(InterleavedStats{
            simd_groups,
            scalar_iterations:n-done,
        })
    }
}


/// P5B opt-in scoped multicore prototype. No detached worker, shared
/// ArrayBuffer, JS callback, GC, or deoptimization may run inside this scope.
/// Every worker receives a distinct &mut [u8] carved from the leased backing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelStats {
    pub worker_count: usize,
    pub simd_groups: usize,
    pub scalar_iterations: usize,
}

/// Execute a single pure, already-validated interleaved i32 pattern on a
/// disjoint worker slice. This never touches a VM reference or reenters JS.
fn fill_interleaved_chunk(
    bytes: &mut [u8], even: i32, odd: i32, allow_simd: bool
) -> InterleavedStats {
    debug_assert_eq!(bytes.len() % 8, 0);
    let n = bytes.len() / 8;
    let mut groups = 0;
    #[cfg(target_arch = "x86_64")]
    if allow_simd && std::arch::is_x86_feature_detected!("avx2") {
        groups = n / 4;
        if groups > 0 {
            // SAFETY: whole 32-byte vector groups fit within this private
            // &mut [u8], and the runtime CPU check verified AVX2.
            unsafe { write_interleaved_avx2(bytes.as_mut_ptr(), groups, even, odd); }
        }
    }
    for i in groups * 4..n {
        let p = i * 8;
        bytes[p..p + 4].copy_from_slice(&even.to_le_bytes());
        bytes[p + 4..p + 8].copy_from_slice(&odd.to_le_bytes());
    }
    InterleavedStats {
        simd_groups: groups,
        scalar_iterations: n - groups * 4,
    }
}

impl CertifiedBacking<'_> {
    /// max_workers is an explicit upper bound, not a command to spawn that
    /// many threads. Small loops remain single-threaded. Worker count is
    /// capped and never exceeds the work; chunks align to whole iterations.
    ///
    /// The caller must have independently established exact i32 arguments,
    /// NoReentry, stable backing, observable-effect equivalence and a sound
    /// VM continuation before exposing this from JS/Metal.
    pub fn execute_interleaved_i32_parallel(
        &mut self, even: i32, odd: i32, allow_simd: bool, max_workers: usize
    ) -> Result<ParallelStats, KernelError> {
        let region = &self.guarded_region;
        if self.lease.element_kind != ElemType::I32
            || region.trip_counts.len() != 1
            || region.accesses.len() != 2 {
            return Err(KernelError::UnsupportedLayout);
        }
        let n = usize::try_from(region.trip_counts[0]).map_err(|_| KernelError::Overflow)?;
        for (i, access) in region.accesses.iter().enumerate() {
            if !access.write || access.width != 4
                || access.coefficients.as_slice() != [8]
                || access.offset != (i * 4) as i128 {
                return Err(KernelError::UnsupportedLayout);
            }
        }
        let extent = n.checked_mul(8).ok_or(KernelError::Overflow)?;
        if extent > self.lease.byte_length() {
            return Err(KernelError::UnsupportedLayout);
        }
        // Refuse impossible worker configurations without modifying memory.
        if max_workers == 0 {
            return Err(KernelError::UnsupportedLayout);
        }
        let available = std::thread::available_parallelism()
            .map(|n| n.get()).unwrap_or(1);
        let workers = if n < 4096 {
            1
        } else {
            max_workers.min(available).min(n).min(8).max(1)
        };
        let bytes = self.lease.bytes_mut();
        if workers == 1 {
            let stats = fill_interleaved_chunk(
                &mut bytes[..extent], even, odd, allow_simd
            );
            return Ok(ParallelStats {
                worker_count: 1,
                simd_groups: stats.simd_groups,
                scalar_iterations: stats.scalar_iterations,
            });
        }
        // Ceil-divide using quotient+remainder to avoid adding (workers-1)
        // to potentially huge n, and keep 8-byte element boundaries.
        let chunk_elements = n / workers + usize::from(n % workers != 0);
        let chunk_bytes = chunk_elements.checked_mul(8).ok_or(KernelError::Overflow)?;
        let stats = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in bytes[..extent].chunks_mut(chunk_bytes) {
                handles.push(scope.spawn(move || {
                    fill_interleaved_chunk(chunk, even, odd, allow_simd)
                }));
            }
            let mut total = ParallelStats {
                worker_count: handles.len(),
                simd_groups: 0,
                scalar_iterations: 0,
            };
            for handle in handles {
                // Panics propagate after joining, while RAII borrow and
                // backing lifetime still exist. Never return half a plan.
                let worker = handle.join().expect("native scoped worker panicked");
                total.simd_groups += worker.simd_groups;
                total.scalar_iterations += worker.scalar_iterations;
            }
            total
        });
        debug_assert_eq!(stats.simd_groups * 4 + stats.scalar_iterations, n);
        Ok(stats)
    }
}


/// P5A strict-bit Float64 write kernel. No FP arithmetic, reassociation,
/// contraction or NaN canonicalization is performed: raw IEEE-754 bit
/// patterns are stored directly, including -0 and signaling/quiet NaNs.
/// This is a proof-kernel, NOT JS Number coercion or LLVM scheduling.
impl CertifiedBacking<'_> {
    pub fn execute_interleaved_f64_bits(
        &mut self, even_bits: u64, odd_bits: u64, allow_simd: bool
    ) -> Result<InterleavedStats, KernelError> {
        let region=&self.guarded_region;
        if self.lease.element_kind != ElemType::F64 ||
            region.trip_counts.len()!=1 || region.accesses.len()!=2 {
            return Err(KernelError::UnsupportedLayout);
        }
        let n=usize::try_from(region.trip_counts[0])
            .map_err(|_| KernelError::Overflow)?;
        for (i,a) in region.accesses.iter().enumerate() {
            if !a.write || a.width!=8 || a.coefficients.as_slice()!=[16]
                || a.offset != (i*8) as i128 {
                return Err(KernelError::UnsupportedLayout);
            }
        }
        let extent=n.checked_mul(16).ok_or(KernelError::Overflow)?;
        let bytes=self.lease.bytes_mut();
        if extent>bytes.len() { return Err(KernelError::UnsupportedLayout); }
        let mut groups=0;
        #[cfg(target_arch="x86_64")]
        if allow_simd && std::arch::is_x86_feature_detected!("avx2") {
            groups=n/2;
            if groups>0 {
                // SAFETY: exactly 32 bytes per two iterations, full bounds
                // independently checked before any store; lease owns bytes.
                unsafe {
                    write_interleaved_f64_bits_avx2(
                        bytes.as_mut_ptr(),groups,even_bits,odd_bits
                    );
                }
            }
        }
        for i in groups*2..n {
            let offset=i*16;
            bytes[offset..offset+8].copy_from_slice(&even_bits.to_le_bytes());
            bytes[offset+8..offset+16].copy_from_slice(&odd_bits.to_le_bytes());
        }
        Ok(InterleavedStats {
            simd_groups:groups,
            // For this F64 kernel each SIMD group covers 2 iterations,
            // unlike the 4-iteration i32 kernel. Use 2 in caller accounting.
            scalar_iterations:n-groups*2,
        })
    }
}

#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
unsafe fn write_interleaved_f64_bits_avx2(
    ptr: *mut u8, groups: usize, even_bits: u64, odd_bits: u64
) {
    use std::arch::x86_64::{__m256i, _mm256_setr_epi64x, _mm256_storeu_si256};
    // Integer SIMD instructions preserve NaN payloads and negative zero
    // without executing floating-point arithmetic at any stage.
    let lanes=_mm256_setr_epi64x(
        even_bits as i64,odd_bits as i64,even_bits as i64,odd_bits as i64
    );
    for i in 0..groups {
        unsafe { _mm256_storeu_si256(ptr.add(i*32) as *mut __m256i, lanes); }
    }
}

#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
unsafe fn write_interleaved_avx2(
    ptr: *mut u8, groups: usize, even: i32, odd: i32
) {
    use std::arch::x86_64::{__m256i, _mm256_setr_epi32, _mm256_storeu_si256};
    let lane=_mm256_setr_epi32(
        even,odd,even,odd,even,odd,even,odd
    );
    for group in 0..groups {
        // Each group consists of 4 iterations * 8 bytes, proven to
        // fit by checked extent and stable backing lease.
        unsafe { _mm256_storeu_si256(
            ptr.add(group*32).cast::<__m256i>(),lane
        ); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::spp_affine_math::{AffineByteAccess, AffineRegion, propose};

    fn region(length:usize) -> AffineRegion {
        AffineRegion {
            trip_counts:vec![length as u64 / 8],
            accesses:vec![
                AffineByteAccess {
                    backing:7,offset:0,coefficients:vec![8],
                    width:4,write:true,backing_bytes:length as u64,
                },
                AffineByteAccess {
                    backing:7,offset:4,coefficients:vec![8],
                    width:4,write:true,backing_bytes:length as u64,
                },
            ],
        }
    }

    #[test]
    fn checked_even_odd_writes_then_safe_detach() {
        let mut table=BufferTable::new();
        table.insert(7,vec![0;64],None);
        let r=region(64);
        let certificate=propose(&r,&[]).unwrap();
        {
            let mut entered=bind_single_backing(&mut table,7,ElemType::I32,&r,&certificate).unwrap();
            let bytes=entered.lease.bytes_mut();
            // Emulate an independently checked scalar tail/kernel. A future
            // LLVM emitter must preserve this memory lifetime and guards.
            for i in 0..8usize {
                bytes[i*8..i*8+4].copy_from_slice(&(i as i32).to_le_bytes());
                bytes[i*8+4..i*8+8].copy_from_slice(&(-(i as i32)).to_le_bytes());
            }
        }
        assert_eq!(table.read_range(7, 8, 4), Some((1_i32).to_le_bytes().to_vec()));
        table.detach(7);
        assert!(table.is_detached(7));
    }

    #[test]
    fn optional_avx2_kernel_matches_scalar_and_handles_tail() {
        for n in [0usize,1,3,4,5,7,16,17] {
            let size=n*8;
            let r=region(size);
            let cert=propose(&r,&[]).unwrap();
            let mut scalar=BufferTable::new();
            let mut native=BufferTable::new();
            scalar.insert(7,vec![0;size],None);
            native.insert(7,vec![0;size],None);
            let expected={
                let mut b=bind_single_backing(&mut scalar,7,ElemType::I32,&r,&cert).unwrap();
                b.execute_interleaved_i32(-17,33,false).unwrap()
            };
            assert_eq!(expected.simd_groups,0);
            let stats={
                let mut b=bind_single_backing(&mut native,7,ElemType::I32,&r,&cert).unwrap();
                b.execute_interleaved_i32(-17,33,true).unwrap()
            };
            assert_eq!(scalar.read_range(7,0,size),native.read_range(7,0,size));
            assert_eq!(stats.scalar_iterations+stats.simd_groups*4,n);
            #[cfg(target_arch="x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(stats.simd_groups,n/4);
            }
        }
    }


    #[test]
    fn multicore_interleaved_matches_scalar_and_preserves_tail() {
        for n in [0usize, 1, 3, 4, 4095, 4096, 4097, 65537] {
            let size=n*8;
            let r=region(size);
            let cert=propose(&r,&[]).unwrap();
            let mut scalar=BufferTable::new();
            scalar.insert(7, vec![0x5a;size],None);
            let mut multi=BufferTable::new();
            multi.insert(7,vec![0x5a;size],None);
            {
                let mut bound=bind_single_backing(&mut scalar,7,ElemType::I32,&r,&cert).unwrap();
                bound.execute_interleaved_i32(i32::MIN,i32::MAX,false).unwrap();
            }
            {
                let mut bound=bind_single_backing(&mut multi,7,ElemType::I32,&r,&cert).unwrap();
                let stats=bound.execute_interleaved_i32_parallel(
                    i32::MIN,i32::MAX,true,4
                ).unwrap();
                assert!(stats.worker_count>=1 && stats.worker_count<=4);
                if n>=4096 && std::thread::available_parallelism().map_or(false,|p|p.get()>=2) {
                    assert!(stats.worker_count>=2, "multicore branch was not exercised");
                }
                assert_eq!(stats.simd_groups*4+stats.scalar_iterations,n);
            }
            assert_eq!(scalar.read_range(7,0,size),multi.read_range(7,0,size));
            let epoch=multi.backing_epoch();
            multi.detach(7);
            assert!(multi.backing_epoch()>epoch);
        }
    }


    fn f64_region(n: usize)->AffineRegion {
        AffineRegion{trip_counts:vec![n as u64],accesses:vec![
            AffineByteAccess{backing:7,offset:0,coefficients:vec![16],
                width:8,write:true,backing_bytes:(n*16) as u64},
            AffineByteAccess{backing:7,offset:8,coefficients:vec![16],
                width:8,write:true,backing_bytes:(n*16) as u64},
        ]}
    }

    #[test]
    fn strict_f64_raw_bits_simd_matches_scalar_with_special_values() {
        let patterns = [
            0x8000000000000000u64, // -0
            0x0000000000000000u64, // +0
            0x7ff0000000000000u64, // +inf
            0xfff0000000000000u64, // -inf
            0x7ff8000000000001u64, // qNaN with payload
            0x7ff0000000000001u64, // sNaN with payload
            0x0000000000000001u64, // smallest subnormal
            0x3ff0000000000000u64, // 1.0
        ];
        for n in [0usize,1,2,3,4,7,1025] {
            for pair in patterns.windows(2) {
                let r=f64_region(n);
                let cert=propose(&r,&[]).unwrap();
                let mut scalar=BufferTable::new();
                let mut native=BufferTable::new();
                scalar.insert(7,vec![0xa5;n*16],None);
                native.insert(7,vec![0xa5;n*16],None);
                {
                    let mut b=bind_single_backing(&mut scalar,7,ElemType::F64,&r,&cert).unwrap();
                    let stats=b.execute_interleaved_f64_bits(pair[0],pair[1],false).unwrap();
                    assert_eq!(stats.scalar_iterations,n);
                }
                {
                    let mut b=bind_single_backing(&mut native,7,ElemType::F64,&r,&cert).unwrap();
                    let stats=b.execute_interleaved_f64_bits(pair[0],pair[1],true).unwrap();
                    assert_eq!(stats.simd_groups*2+stats.scalar_iterations,n);
                }
                assert_eq!(scalar.read_range(7,0,n*16),native.read_range(7,0,n*16));
                if n>0 {
                    assert_eq!(native.read_range(7,0,8),Some(pair[0].to_le_bytes().to_vec()));
                    assert_eq!(native.read_range(7,8,8),Some(pair[1].to_le_bytes().to_vec()));
                }
            }
        }
    }

    #[test]
    fn invalid_worker_count_refuses_without_modification() {
        let mut table=BufferTable::new();
        table.insert(7,vec![0x5a;32768],None);
        let r=region(32768);
        let cert=propose(&r,&[]).unwrap();
        let before=table.read_range(7,0,32768).unwrap();
        {
            let mut bound=bind_single_backing(&mut table,7,ElemType::I32,&r,&cert).unwrap();
            assert_eq!(bound.execute_interleaved_i32_parallel(1,2,true,0),
                Err(KernelError::UnsupportedLayout));
        }
        assert_eq!(table.read_range(7,0,32768),Some(before));
    }

    #[test]
    fn corrupt_certificate_cannot_enter_runtime() {
        let mut table=BufferTable::new();
        table.insert(7,vec![0;64],None);
        let r=region(64);
        let mut cert=propose(&r,&[]).unwrap();
        cert.proofs.pop();
        assert!(matches!(
            bind_single_backing(&mut table,7,ElemType::I32,&r,&cert),
            Err(BindError::Unverified)
        ));
        let cert=propose(&r,&[]).unwrap();
        assert!(matches!(
            bind_single_backing(&mut table,8,ElemType::I32,&r,&cert),
            Err(BindError::WrongBuffer)
        ));
    }

    #[test]
    fn mutation_or_length_mismatch_refuses_pre_execution() {
        let mut table=BufferTable::new();
        table.insert(7,vec![0;64],Some(128));
        let r=region(64);
        let cert=propose(&r,&[]).unwrap();
        assert!(matches!(
            bind_single_backing(&mut table,7,ElemType::I32,&r,&cert),
            Err(BindError::Lease(LeaseError::Resizable))
        ));
        table.insert(7,vec![0;96],None);
        assert!(matches!(
            bind_single_backing(&mut table,7,ElemType::I32,&r,&cert),
            Err(BindError::WrongBackingLength)
        ));
    }
}
