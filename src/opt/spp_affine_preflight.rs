//! Optional P1/P3 affine preflight for the production SPP seam.
//!
//! This is a conservative ADDITIONAL admission restriction. Existing SPP
//! structural and independent verifiers still run after this check. Neither
//! the facts nor the mathematical certificate may authorize native execution:
//! P0 lease, guarded exits, FP and lowering are separate obligations.
//!
//! Gate: JX_SPP_MATH_PREFLIGHT=1. Defaults OFF.

use std::collections::HashMap;
use crate::ir::facts::grammar::{Fact,FactId};
use crate::ir::pcssa::ids::ValueId;
use crate::ir::pcssa::ops::{PcConst, PcOp};
use crate::ir::pcssa::spp_adapter::{element_type_tag, SPPRequest, TypeTag};
use crate::ir::pcssa::value::ValueDefinition;
use crate::opt::spp_affine_extract::{self,ExtractError};
use crate::opt::spp_affine_math::{self,AffineByteAccess,AffineRegion,Certificate,Refusal};
use crate::verify::PcssaFunction;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreflightError {
    Extraction(ExtractError),
    UnknownLength,
    /// The request's element count/type must match an immutable allocation
    /// and typed-array kind actually established in source PC-SSA.
    SourceBackingNotProven,
    SourceBackingMismatch,
    /// The source grammar established a fact but the concrete SPP request
    /// did not transport that exact identifier across the trust boundary.
    UnboundExactFact(FactId),
    UnsupportedAliases,
    MixedElementWidths,
    Overflow,
    Mathematical(Refusal),
    M0(crate::opt::spp_m0_audit::M0Refusal),
    Packet(crate::opt::spp_proof_packet::PacketRefusal),
}

pub fn requested() -> bool {
    std::env::var("JX_SPP_MATH_PREFLIGHT")
        .is_ok_and(|v|v=="1")
}

/// Re-derive immutable view metadata from the producer's real entry block.
///
/// In particular, never turn a forged `BufferDesc.len` or `.elem` into
/// executable byte bounds. A request descriptor is advisory; only a fresh,
/// entry-allocated array with an entry-established typed-array kind and
/// literal length is eligible for this conservative mathematical preflight.
/// Shared, resizable, externally supplied and dynamic views need P0 leases
/// and their own independent source-bound proof instead.
///
/// This function returns *only* static byte-bound geometry, not VM backing
/// identity, a detached-buffer guarantee, or native-entry permission.
fn proved_entry_backing_len(
    func: &PcssaFunction,
    array: ValueId,
    declared_elem: TypeTag,
    declared_len: Option<u64>,
) -> Result<u64, PreflightError> {
    const SAFE: u64 = 9_007_199_254_740_991;
    let entry = func.block_insts(func.entry);
    let ValueDefinition::Instruction(array_inst) =
        func.value_defs.get(&array).ok_or(PreflightError::SourceBackingNotProven)?
    else { return Err(PreflightError::SourceBackingNotProven); };
    let array_pos = entry.iter().position(|inst| inst == array_inst)
        .ok_or(PreflightError::SourceBackingNotProven)?;
    let PcOp::AllocArray { len: len_value } = func.op(*array_inst)
        .ok_or(PreflightError::SourceBackingNotProven)?
    else { return Err(PreflightError::SourceBackingNotProven); };
    let ValueDefinition::Instruction(len_inst) =
        func.value_defs.get(len_value).ok_or(PreflightError::SourceBackingNotProven)?
    else { return Err(PreflightError::SourceBackingNotProven); };
    let len_pos = entry.iter().position(|inst| inst == len_inst)
        .ok_or(PreflightError::SourceBackingNotProven)?;
    if len_pos >= array_pos {
        return Err(PreflightError::SourceBackingNotProven);
    }
    let Some(PcOp::Const { val: PcConst::Int(raw_len) }) = func.op(*len_inst)
    else { return Err(PreflightError::SourceBackingNotProven); };
    let len = u64::try_from(*raw_len)
        .map_err(|_| PreflightError::SourceBackingNotProven)?;
    if len > SAFE {
        return Err(PreflightError::SourceBackingNotProven);
    }
    let kinds: Vec<_> = entry.iter().enumerate().filter_map(|(pos, inst)| {
        match func.op(*inst) {
            Some(PcOp::TypedArrayKind { arr, kind }) if *arr == array =>
                Some((pos, element_type_tag(kind))),
            _ => None,
        }
    }).collect();
    if kinds.len() != 1 || kinds[0].0 <= array_pos || kinds[0].1 == TypeTag::Unknown {
        return Err(PreflightError::SourceBackingNotProven);
    }
    if kinds[0].1 != declared_elem || declared_len.is_some_and(|n| n != len) {
        return Err(PreflightError::SourceBackingMismatch);
    }
    Ok(len)
}

/// Requirement: all memory sites name one identical JS TypedArray value;
/// distinct views may share backing and cannot use different buffer IDs as a
/// NoAlias claim. Require statically known full view bounds for this
/// conservative opt-in step. Runtime-bound views will need P0 lease guards.
pub fn preflight(
    func:&PcssaFunction,
    req:&SPPRequest,
    established:&HashMap<FactId,Fact>,
)->Result<Certificate,PreflightError>{
    let extracted=spp_affine_extract::extract(func,req,established)
        .map_err(PreflightError::Extraction)?;
    // A fact in JX's internal map does not automatically reach the SPP
    // proposer. Rebind every exact-integer premise to the *same* identifier
    // explicitly transported by this specific request, rather than letting
    // the certificate depend on a fact unavailable to its consumer.
    for id in &extracted.required_exact_facts {
        let wire=crate::ir::pcssa::spp_adapter::FactId::from(*id);
        if !req.established_facts.contains(&wire) || !established.contains_key(id) {
            return Err(PreflightError::UnboundExactFact(*id));
        }
    }
    let first=req.accesses.first().ok_or(PreflightError::UnsupportedAliases)?;
    if req.accesses.iter().any(|a|a.array!=first.array||a.buffer!=first.buffer){
        return Err(PreflightError::UnsupportedAliases);
    }
    let buf=req.buffers.iter().find(|b|b.id==first.buffer)
        .ok_or(PreflightError::UnknownLength)?;
    // Descriptors can be sent by the SPP producer. Prove their static
    // backing geometry against immutable source allocation/kind facts.
    // A None length is acceptable only when the real entry block supplies
    // exact immutable geometry; the native BackingLease is still separate.
    let len=proved_entry_backing_len(func,first.array,buf.elem,buf.len)?;
    if extracted.accesses.iter().any(|a|a.element_bytes!=
        extracted.accesses[0].element_bytes){
        return Err(PreflightError::MixedElementWidths);
    }
    let scale=u64::from(extracted.accesses[0].element_bytes);
    let backing_bytes=len.checked_mul(scale).ok_or(PreflightError::Overflow)?;
    let region=AffineRegion {
        trip_counts:extracted.axes.iter().map(|a|a.trip).collect(),
        accesses:extracted.accesses.iter().map(|a|AffineByteAccess{
            backing:first.array.0 as u64,
            offset:a.offset_bytes,
            coefficients:a.coefficients_bytes.clone(),
            width:a.element_bytes,
            write:a.write,
            backing_bytes,
        }).collect(),
    };
    let certificate=spp_affine_math::propose(&region,&[])
        .map_err(PreflightError::Mathematical)?;
    crate::verify::spp_affine::verify(&region,&certificate,&[])
        .map_err(PreflightError::Mathematical)?;
    // Independently rechecked byte math remains the primary safety gate.
    // Optional UDDP agreement may only refuse, never authorize execution.
    // Both JX_SPP_MATH_PREFLIGHT and JX_SPP_M0_AUDIT must be set to 1.
    if std::env::var("JX_SPP_M0_AUDIT").is_ok_and(|v|v=="1") {
        crate::opt::spp_m0_audit::audit(&region,&certificate)
            .map_err(PreflightError::M0)?;
    }
    Ok(certificate)
}

/// P2/P3 opt-in proof transport: return a replayable byte certificate and
/// the exact M0 cross-pair verdict records. This does NOT authorize guest
/// execution; the independent runtime verifier and P4 lowering must still
/// bind it to live backing identity, exact JS facts and a VM state map.
pub fn preflight_packet(
    func:&PcssaFunction,
    req:&SPPRequest,
    established:&HashMap<FactId,Fact>,
)->Result<crate::opt::spp_proof_packet::NoCarryPacket,PreflightError>{
    let byte=preflight(func,req,established)?;
    let packet=crate::opt::spp_proof_packet::propose(&byte.region)
        .map_err(PreflightError::Packet)?;
    if packet.byte_certificate!=byte {
        return Err(PreflightError::Mathematical(Refusal::CertificateMismatch));
    }
    crate::opt::spp_proof_packet::replay(&packet.region,&packet)
        .map_err(PreflightError::Packet)?;
    Ok(packet)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::ids::{BlockId, InstId};

    fn fresh_i32_array(len: i64) -> (PcssaFunction, ValueId) {
        let mut f = PcssaFunction::new(BlockId(0));
        let extent = ValueId(2);
        let array = ValueId(3);
        f.blocks.insert(BlockId(0), vec![InstId(0), InstId(1), InstId(2)]);
        f.insts.insert(InstId(0), PcOp::Const { val: PcConst::Int(len) });
        f.insts.insert(InstId(1), PcOp::AllocArray { len: extent });
        f.insts.insert(InstId(2), PcOp::TypedArrayKind { arr: array, kind: "Int32Array" });
        f.value_defs.insert(extent, ValueDefinition::Instruction(InstId(0)));
        f.value_defs.insert(array, ValueDefinition::Instruction(InstId(1)));
        (f, array)
    }

    #[test]
    fn fresh_literal_source_extent_licenses_only_mathematical_geometry() {
        let (f, array) = fresh_i32_array(8);
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, None), Ok(8));
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, Some(8)), Ok(8));
    }

    #[test]
    fn forged_source_extent_and_kind_are_rejected() {
        let (f, array) = fresh_i32_array(8);
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, Some(20)),
                   Err(PreflightError::SourceBackingMismatch));
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::F64, Some(8)),
                   Err(PreflightError::SourceBackingMismatch));
        assert_eq!(proved_entry_backing_len(&f, ValueId(100), TypeTag::I32, None),
                   Err(PreflightError::SourceBackingNotProven));
    }

    #[test]
    fn dynamic_negative_and_inexact_literal_length_refuse_source_bounds() {
        let (mut f, array) = fresh_i32_array(-1);
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, None),
                   Err(PreflightError::SourceBackingNotProven));
        f.insts.insert(InstId(0), PcOp::Const {
            val: PcConst::Int(9_007_199_254_740_992),
        });
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, None),
                   Err(PreflightError::SourceBackingNotProven));
        f.insts.insert(InstId(0), PcOp::Param { idx: 0 });
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, None),
                   Err(PreflightError::SourceBackingNotProven));
    }

    #[test]
    fn missing_ambiguous_or_reordered_kind_refuses_entry_proof() {
        let (mut f, array) = fresh_i32_array(8);
        f.blocks.get_mut(&BlockId(0)).unwrap().pop();
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, None),
                   Err(PreflightError::SourceBackingNotProven));

        let (mut f, array) = fresh_i32_array(8);
        f.blocks.get_mut(&BlockId(0)).unwrap().insert(0, InstId(3));
        f.insts.insert(InstId(3), PcOp::TypedArrayKind {
            arr: array, kind: "Int32Array",
        });
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, None),
                   Err(PreflightError::SourceBackingNotProven));

        let (mut f, array) = fresh_i32_array(8);
        f.blocks.get_mut(&BlockId(0)).unwrap().swap(1, 2);
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, None),
                   Err(PreflightError::SourceBackingNotProven));
    }

    #[test]
    fn source_allocation_and_length_definition_must_precede_kind() {
        let (mut f, array) = fresh_i32_array(8);
        f.blocks.get_mut(&BlockId(0)).unwrap().swap(0, 1);
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, None),
                   Err(PreflightError::SourceBackingNotProven));
        let (mut f, array) = fresh_i32_array(8);
        f.blocks.get_mut(&BlockId(0)).unwrap().retain(|inst| *inst != InstId(1));
        f.blocks.insert(BlockId(1), vec![InstId(1)]);
        assert_eq!(proved_entry_backing_len(&f, array, TypeTag::I32, None),
                   Err(PreflightError::SourceBackingNotProven));
    }

    /// A real P1/P2 input bundle: source-entry length and kind, two
    /// rectangular induction coordinates, and a PC-SSA index value
    /// `row * 8 + column`. This is the proof transport, not native entry:
    /// a complete T5 CFG closure and runtime BackingLease are still required.
    fn rectangular_source_bundle() ->
        (PcssaFunction, SPPRequest, HashMap<FactId, Fact>)
    {
        use crate::ir::pcssa::spp_adapter::{
            AffineRelation, BufferDesc, BufferId, Budgets, CpuCaps,
            LoopId, MemoryAccess, NumericContract, RangeProof, WorldId,
        };
        use std::collections::BTreeMap;
        let (mut f, array) = fresh_i32_array(32);
        let (row, column) = (ValueId(10), ValueId(11));
        let (eight, product, index) = (ValueId(12), ValueId(13), ValueId(14));
        f.blocks.get_mut(&BlockId(0)).unwrap().push(InstId(3));
        f.blocks.insert(BlockId(1), vec![InstId(4), InstId(5)]);
        f.insts.insert(InstId(3), PcOp::Const { val: PcConst::Int(8) });
        f.insts.insert(InstId(4), PcOp::Mul { a: row, b: eight });
        f.insts.insert(InstId(5), PcOp::Add { a: product, b: column });
        for (value, inst) in [(eight,InstId(3)),(product,InstId(4)),(index,InstId(5))] {
            f.value_defs.insert(value, ValueDefinition::Instruction(inst));
        }
        let req=SPPRequest {
            world_id:WorldId(1), loop_id:LoopId(1), header:BlockId(1),
            domain:vec![(row,RangeProof{lo:0,hi:3}),
                        (column,RangeProof{lo:0,hi:7})],
            induction_vars:vec![
                AffineRelation { var:row, stride:1, base:0 },
                AffineRelation { var:column, stride:1, base:0 }
            ],
            accesses:vec![MemoryAccess{buffer:BufferId(0),array,index,write:true}],
            alias_classes:vec![],effects:vec![],types:vec![],
            buffers:vec![BufferDesc{id:BufferId(0),elem:TypeTag::I32,
                                    len:Some(32),detachable:false}],
            numeric_contract:NumericContract{strict_fp:true,no_reassoc:true,
                                              no_fma_contraction:true},
            cpu_caps:CpuCaps{avx2:false,avx512:false,neon:false},
            budgets:Budgets{max_code_size:4096,max_compile_ms:100,max_unroll:4},
            established_facts:(1..=4).map(crate::ir::pcssa::spp_adapter::FactId).collect(),
            profile_hints:BTreeMap::new(),
        };
        let facts=HashMap::from([
            (FactId(1),Fact::ExactInteger(row)),
            (FactId(2),Fact::ExactInteger(column)),
            (FactId(3),Fact::ExactInteger(product)),
            (FactId(4),Fact::ExactInteger(index)),
        ]);
        (f,req,facts)
    }

    #[test]
    fn rectangular_pc_ssa_replays_complete_mathematical_packet() {
        let (f,req,facts)=rectangular_source_bundle();
        let cert=preflight(&f,&req,&facts).expect("source-backed geometry");
        assert_eq!(cert.region.trip_counts, vec![4,8]);
        assert_eq!(cert.region.accesses.len(),1);
        assert_eq!(cert.region.accesses[0].coefficients,vec![32,4]);
        assert_eq!(cert.region.accesses[0].backing_bytes,128);
        assert_eq!(cert.proofs.len(),1,"self-dependence is also proven");
        let packet=preflight_packet(&f,&req,&facts).expect("replayable M0 transport");
        assert_eq!(packet.byte_certificate,cert);
        crate::opt::spp_proof_packet::replay(&packet.region,&packet)
            .expect("independent packet replay");
    }

    #[test]
    fn forged_rectangular_view_and_axis_refuse_before_packet_replay() {
        let (f,mut req,facts)=rectangular_source_bundle();
        req.buffers[0].len=Some(64);
        assert_eq!(preflight(&f,&req,&facts),
                   Err(PreflightError::SourceBackingMismatch));
        req.buffers[0].len=Some(32);
        req.buffers[0].elem=TypeTag::F64;
        assert!(matches!(preflight(&f,&req,&facts),
                         Err(PreflightError::SourceBackingMismatch)));
        req.buffers[0].elem=TypeTag::I32;
        req.domain[1].1.hi=8;
        assert!(preflight_packet(&f,&req,&facts).is_err());
    }

    #[test]
    fn exact_integer_premises_must_be_in_the_request_wire_inventory() {
        let (f,mut req,facts)=rectangular_source_bundle();
        // The grammar facts really exist in JX IR, but the producer may
        // not assume a verifier received a proof ID it was never sent.
        req.established_facts.retain(|id| id.0 != 3);
        assert_eq!(preflight(&f,&req,&facts),
                   Err(PreflightError::UnboundExactFact(FactId(3))));
        assert!(preflight_packet(&f,&req,&facts).is_err());
        req.established_facts.push(crate::ir::pcssa::spp_adapter::FactId(3));
        assert!(preflight(&f,&req,&facts).is_ok());
    }

    #[test]
    fn non_affine_rectangular_index_has_no_mathematical_certificate() {
        let (mut f,req,facts)=rectangular_source_bundle();
        f.insts.insert(InstId(4), PcOp::Mul { a:ValueId(10), b:ValueId(11) });
        assert!(matches!(preflight(&f,&req,&facts),
                         Err(PreflightError::Extraction(ExtractError::NonAffine))));
    }

    #[test]
    fn flag_is_off_unless_explicitly_enabled() {
        // Do not mutate process-global environment in a parallel test.
        // Treat any other value as no native admission.
        assert_eq!(std::env::var("JX_SPP_MATH_PREFLIGHT").ok()
            .filter(|v|v=="1").is_some(), requested());
    }
}
