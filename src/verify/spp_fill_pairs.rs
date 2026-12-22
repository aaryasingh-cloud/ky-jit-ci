//! P3 source-to-proof binding for a deliberately narrow, effect-free
//! interleaved Int32Array kernel. No arbitrary JavaScript activation is
//! admitted: the native bridge still needs independent T1 witnesses, GC root
//! receipts, VM frame StateMaps and observable-entry guards.
//!
//! This entry is an independently replayable compiler-side *shape gate*;
//! it binds PC-SSA indices/stores to the exact P2 byte-dependence packet and
//! refuses any extra observable memory or callback effects.

use std::collections::{HashMap,HashSet};
use crate::ir::facts::grammar::{Fact,FactId};
use crate::ir::pcssa::ids::{BlockId,ValueId};
use crate::ir::pcssa::ops::{PcConst,PcOp};
use crate::ir::pcssa::spp_adapter::{SPPRequest,TypeTag};
use crate::ir::pcssa::value::ValueDefinition;
use crate::opt::spp_affine_extract;
use crate::opt::spp_affine_math::{AffineRegion,AffineByteAccess};
use crate::opt::spp_proof_packet::{self,NoCarryPacket};
use crate::verify::PcssaFunction;

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum SourceRefusal {
    UnsupportedRegion,
    NotExactInteger,
    IncorrectStore,
    MissingOrExtraEffect,
    ProofMismatch,
}

/// Successful P3 source/packet binding is not by itself an executable guest
/// permission. P4 may use this only for a pre-validated, callback-free host
/// kernel; the full VM-native bridge must establish the remaining contracts.
#[derive(Debug,Clone)]
pub struct CheckedFillPairs {
    packet:NoCarryPacket,
    buffer_id:usize,
    iterations:usize,
    even:i32,
    odd:i32,
}
impl CheckedFillPairs {
    pub fn packet(&self)->&NoCarryPacket{&self.packet}
    pub fn iterations(&self)->usize{self.iterations}
    pub fn buffer_id(&self)->usize{self.buffer_id}
    /// No JS coercion is executed by this method. Caller must have proven
    /// the JS-to-i32 argument conversion and no observable entry effects.
    #[cfg(feature="llvm-backend")]
    pub fn execute_host_kernel(&self,table:&mut crate::runtime::buffer::BufferTable)
        ->Result<crate::backend::llvm::spp_fill_pairs::ExecutionStats,
                crate::backend::llvm::spp_fill_pairs::NativeRefusal> {
        crate::backend::llvm::spp_fill_pairs::execute_proved_fill_pairs(
            table,self.buffer_id,self.iterations,self.even,self.odd,&self.packet)
    }
}

fn int_constant(func:&PcssaFunction,v:ValueId)->Option<i32>{
    let ValueDefinition::Instruction(inst)=func.value_defs.get(&v)? else{return None;};
    let PcOp::Const{val:PcConst::Int(n)}=func.op(*inst)? else{return None;};
    i32::try_from(*n).ok()
}

/// Exact structural and memory-inventory comparison. Request-provided IDs,
/// domains, view bounds and proofs are *not* trusted without matching the IR
/// and the independently replayed P2 byte certificate.
pub fn verify_source(
    func:&PcssaFunction,req:&SPPRequest,
    region_blocks:&[BlockId],established:&HashMap<FactId,Fact>,
    packet:&NoCarryPacket,
)->Result<CheckedFillPairs,SourceRefusal>{
    if !req.numeric_contract.strict_fp||!req.numeric_contract.no_reassoc||
       !req.numeric_contract.no_fma_contraction||
       req.domain.len()!=1||req.induction_vars.len()!=1||
       req.accesses.len()!=2||region_blocks.is_empty(){
        return Err(SourceRefusal::UnsupportedRegion);
    }
    let iv=&req.induction_vars[0];
    if req.domain[0].0!=iv.var||iv.step_eq_one_for_p3()!=Some(()) {
        return Err(SourceRefusal::UnsupportedRegion);
    }
    let first=&req.accesses[0];
    if req.accesses.iter().any(|a|!a.write||a.array!=first.array||a.buffer!=first.buffer){
        return Err(SourceRefusal::UnsupportedRegion);
    }
    let buf=req.buffers.iter().find(|b|b.id==first.buffer)
        .ok_or(SourceRefusal::UnsupportedRegion)?;
    if buf.elem!=TypeTag::I32 {return Err(SourceRefusal::UnsupportedRegion);}
    let backing_bytes=buf.len.ok_or(SourceRefusal::UnsupportedRegion)?
        .checked_mul(4).ok_or(SourceRefusal::UnsupportedRegion)?;
    let templates=spp_affine_extract::extract(func,req,established)
        .map_err(|_|SourceRefusal::NotExactInteger)?;
    if templates.axes.len()!=1 ||templates.accesses.len()!=2 {
        return Err(SourceRefusal::UnsupportedRegion);
    }
    let count=templates.axes[0].trip;
    let iterations=usize::try_from(count).map_err(|_|SourceRefusal::UnsupportedRegion)?;
    if iterations==0 || iterations.checked_mul(8).is_none_or(|needed|needed as u64>backing_bytes) {
        return Err(SourceRefusal::UnsupportedRegion);
    }
    let region=AffineRegion{
        trip_counts:vec![count],
        accesses:templates.accesses.iter().map(|a|AffineByteAccess{
            backing:first.array.0 as u64,offset:a.offset_bytes,
            coefficients:a.coefficients_bytes.clone(),width:a.element_bytes,
            write:a.write,backing_bytes,
        }).collect(),
    };
    if region!=packet.region ||spp_proof_packet::replay(&region,packet).is_err() {
        return Err(SourceRefusal::ProofMismatch);
    }
    for (i,a) in region.accesses.iter().enumerate(){
        if !a.write||a.width!=4||a.offset!=i as i128*4||a.coefficients!=[8] {
            return Err(SourceRefusal::UnsupportedRegion);
        }
    }
    // Every instruction in the declared region is inventoried exactly once.
    // We do not permit hidden properties, calls, arbitrary stores, throwing
    // conversions, or GC/exception/safepoint instructions in this leaf.
    let mut seen=HashSet::new();
    let mut stores=Vec::new();
    for &block in region_blocks {
        for &inst in func.block_insts(block) {
            if !seen.insert(inst) {return Err(SourceRefusal::MissingOrExtraEffect);}
            match func.op(inst){
                Some(PcOp::Const{val:PcConst::Int(_)})|Some(PcOp::Param{..})|
                Some(PcOp::Phi{..})|Some(PcOp::Branch{..})|
                Some(PcOp::Jump{..})|Some(PcOp::Lt{..})|
                Some(PcOp::Le{..})|Some(PcOp::Gt{..})|
                Some(PcOp::Ge{..})|Some(PcOp::Eq{..})|
                Some(PcOp::Ne{..})=>{},
                Some(PcOp::TypedArrayKind{arr,kind})
                    if *arr==first.array && *kind=="Int32Array" => {},
                Some(PcOp::Add{..}|PcOp::Sub{..}|PcOp::Mul{..}|PcOp::Neg{..})=>{
                    let result=func.inst_result(inst).ok_or(SourceRefusal::NotExactInteger)?;
                    if !established.values().any(|f| *f==Fact::ExactInteger(result)) {
                        return Err(SourceRefusal::NotExactInteger);
                    }
                }
                Some(PcOp::TypedArrayStore{arr,idx,val})
                    if *arr==first.array => stores.push((*idx,*val)),
                _=>return Err(SourceRefusal::MissingOrExtraEffect),
            }
        }
    }
    if seen.len()!=req.effects.len() ||
       req.effects.iter().any(|(inst,_)|!seen.contains(inst)) {
        return Err(SourceRefusal::MissingOrExtraEffect);
    }
    if stores.len()!=2 || stores[0].0!=req.accesses[0].index ||
       stores[1].0!=req.accesses[1].index {
        return Err(SourceRefusal::IncorrectStore);
    }
    let even=int_constant(func,stores[0].1).ok_or(SourceRefusal::IncorrectStore)?;
    let odd=int_constant(func,stores[1].1).ok_or(SourceRefusal::IncorrectStore)?;
    Ok(CheckedFillPairs{
        packet:packet.clone(),buffer_id:first.array.0 as usize,
        iterations,even,odd,
    })
}

// No change to the shared affine request vocabulary: local compatibility
// check for the one P4 kernel that requires i++ and zero induction start.
trait UnitStepFromZero {
    fn step_eq_one_for_p3(&self)->Option<()>;
}
impl UnitStepFromZero for crate::ir::pcssa::spp_adapter::AffineRelation {
    fn step_eq_one_for_p3(&self)->Option<()> {
        (self.stride==1 && self.base==0).then_some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature="llvm-backend")]
    fn has_avx2() -> bool {
        #[cfg(target_arch = "x86_64")]
        { std::arch::is_x86_feature_detected!("avx2") }
        #[cfg(not(target_arch = "x86_64"))]
        { false }
    }
    use crate::ir::pcssa::ids::{InstId,EntryDefId,ParamId};
    use crate::ir::pcssa::spp_adapter::{
        AffineRelation,AliasClassLocal,Budgets,BufferDesc,BufferId,
        CpuCaps,EffectClass,MemoryAccess,NumericContract,RangeProof,WorldId,LoopId,
    };
    use crate::opt::spp_proof_packet::propose;

    fn fixture(n:usize)->(PcssaFunction,SPPRequest,HashMap<FactId,Fact>,NoCarryPacket) {
        let mut f=PcssaFunction::new(BlockId(0));
        let iv=ValueId(1);
        let arr=ValueId(77);
        f.value_defs.insert(iv,ValueDefinition::EntryDefinition(EntryDefId(0)));
        f.value_defs.insert(arr,ValueDefinition::Parameter(ParamId(0)));
        let ops=[
            (101,PcOp::Const{val:PcConst::Int(2)}),
            (102,PcOp::Const{val:PcConst::Int(1)}),
            (103,PcOp::Const{val:PcConst::Int(10)}),
            (104,PcOp::Const{val:PcConst::Int(20)}),
            (105,PcOp::Mul{a:iv,b:ValueId(101)}),
            (106,PcOp::Add{a:ValueId(105),b:ValueId(102)}),
            (107,PcOp::TypedArrayKind{arr,kind:"Int32Array"}),
            (108,PcOp::TypedArrayStore{arr,idx:ValueId(105),val:ValueId(103)}),
            (109,PcOp::TypedArrayStore{arr,idx:ValueId(106),val:ValueId(104)}),
        ];
        for (n,op) in ops {
            f.blocks.entry(BlockId(0)).or_default().push(InstId(n));
            if n!=107 && n!=108 && n!=109 {
                f.value_defs.insert(ValueId(n),ValueDefinition::Instruction(InstId(n)));
            }
            f.insts.insert(InstId(n),op);
        }
        let facts=HashMap::from([
            (FactId(1),Fact::ExactInteger(iv)),
            (FactId(2),Fact::ExactInteger(ValueId(105))),
            (FactId(3),Fact::ExactInteger(ValueId(106))),
        ]);
        let req=SPPRequest{
            world_id:WorldId(1),loop_id:LoopId(1),header:BlockId(0),
            domain:vec![(iv,RangeProof{lo:0,hi:n as i64-1})],
            induction_vars:vec![AffineRelation{var:iv,stride:1,base:0}],
            accesses:vec![
                MemoryAccess{buffer:BufferId(0),array:arr,index:ValueId(105),write:true},
                MemoryAccess{buffer:BufferId(0),array:arr,index:ValueId(106),write:true},
            ],
            alias_classes:Vec::<(ValueId,AliasClassLocal)>::new(),
            effects:f.blocks[&BlockId(0)].iter().map(|inst|(
                *inst,if inst.0==108||inst.0==109 {EffectClass::Write}
                else {EffectClass::Pure}
            )).collect(),
            types:vec![],
            buffers:vec![BufferDesc{ id:BufferId(0),elem:TypeTag::I32,
                len:Some(2*n as u64),detachable:true}],
            numeric_contract:NumericContract{strict_fp:true,no_reassoc:true,no_fma_contraction:true},
            cpu_caps:CpuCaps{avx2:true,avx512:false,neon:false},
            budgets:Budgets{max_code_size:4096,max_compile_ms:100,max_unroll:8},
            established_facts:vec![
                crate::ir::pcssa::spp_adapter::FactId(1),
                crate::ir::pcssa::spp_adapter::FactId(2),
                crate::ir::pcssa::spp_adapter::FactId(3),
            ],
            profile_hints:Default::default(),
        };
        let r=AffineRegion{trip_counts:vec![n as u64],accesses:vec![
            AffineByteAccess{backing:77,offset:0,coefficients:vec![8],width:4,
                write:true,backing_bytes:(8*n) as u64},
            AffineByteAccess{backing:77,offset:4,coefficients:vec![8],width:4,
                write:true,backing_bytes:(8*n) as u64},
        ]};
        let packet=propose(&r).unwrap();
        (f,req,facts,packet)
    }

    #[test]
    fn p3_binds_index_form_store_constants_and_exact_region() {
        let (f,req,facts,packet)=fixture(32);
        let result=verify_source(&f,&req,&[BlockId(0)],&facts,&packet).unwrap();
        assert_eq!(result.iterations(),32);
        assert_eq!(result.buffer_id(),77);
        assert_eq!(result.packet().byte_certificate.proofs.len(),3);
    }

    #[test]
    fn tampered_source_packet_and_hidden_guest_effect_refuse() {
        let (f,req,facts,mut packet)=fixture(32);
        packet.region.accesses[0].offset=4;
        assert_eq!(verify_source(&f,&req,&[BlockId(0)],&facts,&packet).unwrap_err(),
            SourceRefusal::ProofMismatch);
        let (mut f,mut req,facts,packet)=fixture(32);
        f.insts.insert(InstId(110),PcOp::Other);
        f.blocks.get_mut(&BlockId(0)).unwrap().push(InstId(110));
        req.effects.push((InstId(110),EffectClass::MayThrow));
        assert_eq!(verify_source(&f,&req,&[BlockId(0)],&facts,&packet).unwrap_err(),
            SourceRefusal::MissingOrExtraEffect);
        let (f,req,mut facts,packet)=fixture(32);
        facts.remove(&FactId(2));
        assert_eq!(verify_source(&f,&req,&[BlockId(0)],&facts,&packet).unwrap_err(),
            SourceRefusal::NotExactInteger);
    }

    #[cfg(feature="llvm-backend")]
    #[test]
    fn source_packet_to_proved_llvm_machine_code() {
        if !has_avx2() {return;}
        let (f,req,facts,packet)=fixture(33);
        let checked=verify_source(&f,&req,&[BlockId(0)],&facts,&packet).unwrap();
        let mut table=crate::runtime::buffer::BufferTable::new();
        table.insert(77,vec![0x55;264],None);
        let run=checked.execute_host_kernel(&mut table).unwrap();
        assert_eq!((run.vector_groups,run.scalar_tail),(8,1));
        let bytes=table.read_range(77,0,264).unwrap();
        for pair in bytes.chunks_exact(8) {
            assert_eq!(i32::from_le_bytes(pair[..4].try_into().unwrap()),10);
            assert_eq!(i32::from_le_bytes(pair[4..].try_into().unwrap()),20);
        }
    }
}
