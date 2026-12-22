//! PC-SSA -> affine byte-address template extraction (P1).
//!
//! Templates describe the static integer address arithmetic and do not
//! certify backing identity, view offset/length or the runtime lease.
//! They cannot, on their own, authorize P4/P5 native execution.

use std::collections::{HashMap, HashSet};
use crate::ir::facts::grammar::{Fact, FactId};
use crate::ir::pcssa::ids::ValueId;
use crate::ir::pcssa::ops::{PcConst, PcOp};
use crate::ir::pcssa::spp_adapter::{SPPRequest, TypeTag};
use crate::ir::pcssa::value::ValueDefinition;
use crate::verify::PcssaFunction;

const MAX_SAFE_JS_INTEGER: i128 = 9_007_199_254_740_991;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IterationAxis {
    pub iv: ValueId,
    pub initial: i128,
    pub step: i128,
    pub trip: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessTemplate {
    pub array: ValueId,
    pub index: ValueId,
    pub coefficients_bytes: Vec<i128>,
    pub offset_bytes: i128,
    pub element_bytes: u32,
    pub write: bool,
    pub known_view_elements: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineTemplate {
    pub axes: Vec<IterationAxis>,
    pub accesses: Vec<AccessTemplate>,
    /// ExactInteger facts used while extracting JavaScript arithmetic.
    /// They must be re-derived independently at the optimization boundary.
    pub required_exact_facts: Vec<FactId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractError {
    Domain, NonAffine, UnprovenInteger(ValueId), Overflow,
    ObservableArithmetic, UnknownElementKind, IndexOutOfBounds,
    AmbiguousBufferDescriptor,
}

#[derive(Debug, Clone)]
struct Form {
    c: Vec<i128>,
    k: i128,
}
impl Form {
    fn constant(k:i128,d:usize)->Self{Self{c:vec![0;d],k}}
    fn scale(mut self, factor:i128)->Result<Self,ExtractError>{
        self.k=self.k.checked_mul(factor).ok_or(ExtractError::Overflow)?;
        for v in &mut self.c{*v=v.checked_mul(factor).ok_or(ExtractError::Overflow)?;}
        Ok(self)
    }
    fn combine(mut self,b:&Self,sign:i128)->Result<Self,ExtractError>{
        self.k=self.k.checked_add(b.k.checked_mul(sign).ok_or(ExtractError::Overflow)?)
            .ok_or(ExtractError::Overflow)?;
        for (a,bb) in self.c.iter_mut().zip(b.c.iter()){
            *a=a.checked_add(bb.checked_mul(sign).ok_or(ExtractError::Overflow)?)
                .ok_or(ExtractError::Overflow)?;
        }
        Ok(self)
    }
    fn bounds(&self,axes:&[IterationAxis])->Result<(i128,i128),ExtractError>{
        let (mut lo,mut hi)=(self.k,self.k);
        for (&c,axis) in self.c.iter().zip(axes){
            let v=c.checked_mul(i128::from(axis.trip.saturating_sub(1)))
                .ok_or(ExtractError::Overflow)?;
            lo=lo.checked_add(v.min(0)).ok_or(ExtractError::Overflow)?;
            hi=hi.checked_add(v.max(0)).ok_or(ExtractError::Overflow)?;
        }
        Ok((lo,hi))
    }
    fn checked_js_exact(&self,axes:&[IterationAxis])->Result<(),ExtractError>{
        let (lo,hi)=self.bounds(axes)?;
        if lo < -MAX_SAFE_JS_INTEGER || hi > MAX_SAFE_JS_INTEGER {
            return Err(ExtractError::ObservableArithmetic);
        }
        Ok(())
    }
    fn is_constant(&self)->bool{self.c.iter().all(|&v|v==0)}
}

/// Only these instruction forms can be shown affine; multiplication of two
/// variable expressions, arbitrary coercions and calls always fail closed.
fn extract_form(
    f:&PcssaFunction,
    value:ValueId,
    axes:&[IterationAxis],
    established:&HashMap<FactId,Fact>,
    used:&mut HashSet<FactId>,
    visiting:&mut HashSet<ValueId>,
    depth:usize,
)->Result<Form,ExtractError>{
    if depth>64 || !visiting.insert(value){return Err(ExtractError::NonAffine);}
    let result=(||{
        if let Some((k,axis))=axes.iter().enumerate().find(|(_,a)|a.iv==value){
            require_integer(value,established,used)?;
            let mut form=Form::constant(axis.initial,axes.len());
            form.c[k]=axis.step;
            return Ok(form);
        }
        let inst=match f.value_defs.get(&value){
            Some(ValueDefinition::Instruction(inst))=>*inst,
            _=>return Err(ExtractError::NonAffine),
        };
        let op=f.op(inst).ok_or(ExtractError::NonAffine)?;
        let child=|v:ValueId,used:&mut HashSet<FactId>,visiting:&mut HashSet<ValueId>|{
            extract_form(f,v,axes,established,used,visiting,depth+1)
        };
        let form=match op{
            PcOp::Const{val:PcConst::Int(k)}=>Form::constant(i128::from(*k),axes.len()),
            PcOp::Add{a,b}=>{
                require_integer(value,established,used)?;
                let x=child(*a,used,visiting)?;
                let y=child(*b,used,visiting)?;
                x.combine(&y,1)?
            }
            PcOp::Sub{a,b}=>{
                require_integer(value,established,used)?;
                let x=child(*a,used,visiting)?;
                let y=child(*b,used,visiting)?;
                x.combine(&y,-1)?
            }
            PcOp::Neg{a}=>{
                require_integer(value,established,used)?;
                child(*a,used,visiting)?.scale(-1)?
            }
            PcOp::Mul{a,b}=>{
                require_integer(value,established,used)?;
                let x=child(*a,used,visiting)?;
                let y=child(*b,used,visiting)?;
                if x.is_constant(){y.scale(x.k)?}
                else if y.is_constant(){x.scale(y.k)?}
                else {return Err(ExtractError::NonAffine)}
            }
            _=>return Err(ExtractError::NonAffine),
        };
        form.checked_js_exact(axes)?;
        Ok(form)
    })();
    visiting.remove(&value);
    result
}

fn require_integer(value:ValueId, established:&HashMap<FactId,Fact>,
    used:&mut HashSet<FactId>)->Result<(),ExtractError>
{
    let Some((&id,_))=established.iter().find(|(_,f)|*f==&Fact::ExactInteger(value))
        else{return Err(ExtractError::UnprovenInteger(value))};
    used.insert(id);
    Ok(())
}

/// Derive the finite axis cardinality from established inclusive IV bounds
/// and an independently verified nonzero induction stride.
fn derive_axes(req:&SPPRequest)->Result<Vec<IterationAxis>,ExtractError>{
    if req.induction_vars.is_empty()||req.induction_vars.len()>4{
        return Err(ExtractError::Domain);
    }
    let mut axes=Vec::new();
    let mut seen=HashSet::new();
    // Duplicate domains are ambiguous; extra derived-index ranges are allowed.
    let mut ranges=HashMap::new();
    for (v,r) in &req.domain {
        if r.lo>r.hi || ranges.insert(*v,r).is_some() {
            return Err(ExtractError::Domain);
        }
    }
    for iv in &req.induction_vars{
        if !seen.insert(iv.var)||iv.stride==0{return Err(ExtractError::Domain);}
        let r=ranges.get(&iv.var).ok_or(ExtractError::Domain)?;
        if (iv.stride>0 && iv.base!=r.lo) ||
           (iv.stride<0 && iv.base!=r.hi) {
            return Err(ExtractError::Domain);
        }
        let step=i128::from(iv.stride);
        let initial=i128::from(iv.base);
        let distance=if step>0{
            if initial<i128::from(r.lo)||initial>i128::from(r.hi){return Err(ExtractError::Domain);}
            i128::from(r.hi)-initial
        }else{
            if initial<i128::from(r.lo)||initial>i128::from(r.hi){return Err(ExtractError::Domain);}
            initial-i128::from(r.lo)
        };
        let divisor=step.checked_abs().ok_or(ExtractError::Overflow)?;
        // The claimed inclusive bounds are the actual first and LAST
        // visited IVs, not a loose interval surrounding the lattice.
        // Rounding distance / stride down could certify a forged endpoint
        // without ever executing it (including on a descending axis).
        if distance % divisor != 0 { return Err(ExtractError::Domain); }
        let trip=distance/divisor+1;
        let trip=u64::try_from(trip).map_err(|_|ExtractError::Overflow)?;
        // Include the exit update: an inexact JS number may change termination.
        let exit=initial.checked_add(step.checked_mul(i128::from(trip))
            .ok_or(ExtractError::Overflow)?).ok_or(ExtractError::Overflow)?;
        if !(-MAX_SAFE_JS_INTEGER..=MAX_SAFE_JS_INTEGER).contains(&initial) ||
           !(-MAX_SAFE_JS_INTEGER..=MAX_SAFE_JS_INTEGER).contains(&exit) {
            return Err(ExtractError::ObservableArithmetic);
        }
        axes.push(IterationAxis{iv:iv.var,initial,step,trip});
    }
    Ok(axes)
}

fn bytes_for_kind(tag:TypeTag)->Result<u32,ExtractError>{
    match tag{
        TypeTag::I32|TypeTag::U32=>Ok(4),
        TypeTag::I64|TypeTag::F64|TypeTag::OrderedF64=>Ok(8),
        TypeTag::Ref|TypeTag::Unknown=>Err(ExtractError::UnknownElementKind),
    }
}

/// Extraction is a structural analysis result only. NoAlias, memory lease,
/// view identity, exact runtime bounds, FP, JS re-entry and continuation
/// checks remain mandatory and are *not* fabricated by this function.
pub fn extract(
    func:&PcssaFunction, req:&SPPRequest,
    established:&HashMap<FactId,Fact>
)->Result<AffineTemplate,ExtractError>{
    let axes=derive_axes(req)?;
    // Buffer IDs must denote a single unambiguous descriptor. Picking the
    // first match could certify bounds or width from the wrong description.
    let mut buffer_ids=HashSet::new();
    for desc in &req.buffers {
        if !buffer_ids.insert(desc.id) {
            return Err(ExtractError::AmbiguousBufferDescriptor);
        }
    }
    let mut used=HashSet::new();
    for axis in &axes { require_integer(axis.iv,established,&mut used)?; }
    let mut accesses=Vec::new();
    for a in &req.accesses{
        let desc=req.buffers.iter().find(|d|d.id==a.buffer)
            .ok_or(ExtractError::UnknownElementKind)?;
        let scale=bytes_for_kind(desc.elem)?;
        let f=extract_form(func,a.index,&axes,established,&mut used,&mut HashSet::new(),0)?;
        let (lo,hi)=f.bounds(&axes)?;
        if lo<0||hi>MAX_SAFE_JS_INTEGER{return Err(ExtractError::IndexOutOfBounds);}
        if desc.len.is_some_and(|len|hi>=i128::from(len)){
            return Err(ExtractError::IndexOutOfBounds);
        }
        accesses.push(AccessTemplate{
            array:a.array,index:a.index,
            coefficients_bytes:f.c.iter().map(|c|c.checked_mul(i128::from(scale))
                .ok_or(ExtractError::Overflow)).collect::<Result<Vec<_>,_>>()?,
            offset_bytes:f.k.checked_mul(i128::from(scale)).ok_or(ExtractError::Overflow)?,
            element_bytes:scale,write:a.write,known_view_elements:desc.len,
        });
    }
    if accesses.is_empty(){return Err(ExtractError::Domain);}
    let mut facts:Vec<_>=used.into_iter().collect();
    facts.sort_by_key(|f|f.0);
    Ok(AffineTemplate{axes,accesses,required_exact_facts:facts})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::ids::{BlockId, InstId};
    use crate::ir::pcssa::spp_adapter::{
        AffineRelation, Budgets, BufferDesc, BufferId, CpuCaps,
        MemoryAccess, NumericContract, RangeProof, WorldId, LoopId,
    };
    use std::collections::BTreeMap;

    fn fixture(axes:Vec<(ValueId,i64,i64,i64,i64)>, indices:Vec<(u32,PcOp)>,
        index:ValueId, len:u64)->(PcssaFunction,SPPRequest,HashMap<FactId,Fact>)
    {
        let mut f=PcssaFunction::new(BlockId(0));
        let mut established=HashMap::new();
        for (i,(v,_,_,_,_)) in axes.iter().enumerate(){
            established.insert(FactId(i as u64+1),Fact::ExactInteger(*v));
        }
        for (i,(id,op)) in indices.into_iter().enumerate(){
            let v=ValueId(id);
            f.insts.insert(InstId(id),op.clone());
            f.value_defs.insert(v,ValueDefinition::Instruction(InstId(id)));
            if !matches!(op,PcOp::Const{..}){
                established.insert(FactId(100+i as u64),Fact::ExactInteger(v));
            }
        }
        let req=SPPRequest{
            world_id:WorldId(1),loop_id:LoopId(1),header:BlockId(0),
            domain:axes.iter().map(|(v,_,_,lo,hi)|(*v,RangeProof{lo:*lo,hi:*hi})).collect(),
            induction_vars:axes.iter().map(|(v,base,step,_,_)|AffineRelation{
                var:*v,base:*base,stride:*step}).collect(),
            accesses:vec![MemoryAccess{buffer:BufferId(0),array:ValueId(900),
                index,write:true}],
            alias_classes:vec![],effects:vec![],types:vec![],
            buffers:vec![BufferDesc{id:BufferId(0),elem:TypeTag::I32,
                len:Some(len),detachable:false}],
            numeric_contract:NumericContract{
                strict_fp:true,no_reassoc:true,no_fma_contraction:true},
            cpu_caps:CpuCaps{avx2:false,avx512:false,neon:false},
            budgets:Budgets{max_code_size:10000,max_compile_ms:100,max_unroll:4},
            established_facts:vec![],profile_hints:BTreeMap::new(),
        };
        (f,req,established)
    }

    #[test]
    fn rejects_ambiguous_ranges_and_interior_base() {
        let (f,mut req,facts)=fixture(vec![(ValueId(1),0,1,0,7)],
            vec![],ValueId(1),8);
        req.domain.push((ValueId(1),RangeProof{lo:0,hi:7}));
        assert_eq!(extract(&f,&req,&facts),Err(ExtractError::Domain));
        req.domain.pop();
        req.induction_vars[0].base=1;
        assert_eq!(extract(&f,&req,&facts),Err(ExtractError::Domain));
    }

    #[test]
    fn rejects_inexact_unused_axis_and_exit_update() {
        let (f,req,mut facts)=fixture(
            vec![(ValueId(1),0,1,0,3),(ValueId(2),0,1,0,3)],
            vec![],ValueId(1),8);
        facts.retain(|_,fact| *fact!=Fact::ExactInteger(ValueId(2)));
        assert_eq!(extract(&f,&req,&facts),
            Err(ExtractError::UnprovenInteger(ValueId(2))));
        let max=MAX_SAFE_JS_INTEGER as i64;
        let (f,req,facts)=fixture(vec![(ValueId(1),max-1,2,max-1,max-1)],
            vec![],ValueId(1),u64::MAX);
        assert_eq!(extract(&f,&req,&facts),Err(ExtractError::ObservableArithmetic));
    }

    #[test]
    fn refuses_nondivisible_claimed_axis_endpoints_in_all_directions() {
        let (f,req,facts)=fixture(
            vec![(ValueId(1),0,3,0,8)],vec![],ValueId(1),16);
        assert_eq!(extract(&f,&req,&facts),Err(ExtractError::Domain));
        let (f,req,facts)=fixture(
            vec![(ValueId(1),8,-3,0,8)],vec![],ValueId(1),16);
        assert_eq!(extract(&f,&req,&facts),Err(ExtractError::Domain));
        // Even if the other dimension is exact, one forged bound refuses
        // the whole rectangular proposal.
        let (f,req,facts)=fixture(
            vec![(ValueId(1),0,1,0,3),(ValueId(2),0,3,0,8)],
            vec![],ValueId(1),32);
        assert_eq!(extract(&f,&req,&facts),Err(ExtractError::Domain));
        let (f,req,facts)=fixture(
            vec![(ValueId(1),0,3,0,6)],vec![],ValueId(1),16);
        assert_eq!(extract(&f,&req,&facts).unwrap().axes[0].trip,3);
    }

    #[test]
    fn extracts_strided_even_odd_index() {
        let (f,req,facts)=fixture(
            vec![(ValueId(1),0,1,0,31)],
            vec![(2,PcOp::Const{val:PcConst::Int(2)}),
                 (3,PcOp::Mul{a:ValueId(1),b:ValueId(2)}),
                 (4,PcOp::Const{val:PcConst::Int(1)}),
                 (5,PcOp::Add{a:ValueId(3),b:ValueId(4)})],
            ValueId(5),64);
        let got=extract(&f,&req,&facts).unwrap();
        assert_eq!(got.axes[0].trip,32);
        assert_eq!(got.accesses[0].coefficients_bytes,vec![8]);
        assert_eq!(got.accesses[0].offset_bytes,4);
        assert!(got.required_exact_facts.len()>=3);
    }

    #[test]
    fn extracts_negative_stride() {
        let (f,req,facts)=fixture(vec![(ValueId(1),10,-2,0,10)],
            vec![],ValueId(1),16);
        let got=extract(&f,&req,&facts).unwrap();
        assert_eq!(got.axes[0].trip,6);
        assert_eq!(got.accesses[0].coefficients_bytes,vec![-8]);
        assert_eq!(got.accesses[0].offset_bytes,40);
    }

    #[test]
    fn extracts_nested_matrix_index() {
        let (f,req,facts)=fixture(
            vec![(ValueId(1),0,1,0,3),(ValueId(2),0,1,0,7)],
            vec![(10,PcOp::Const{val:PcConst::Int(8)}),
                 (11,PcOp::Mul{a:ValueId(1),b:ValueId(10)}),
                 (12,PcOp::Add{a:ValueId(11),b:ValueId(2)})],
            ValueId(12),32);
        let got=extract(&f,&req,&facts).unwrap();
        assert_eq!(got.accesses[0].coefficients_bytes,vec![32,4]);
        assert_eq!(got.axes.iter().map(|a|a.trip).collect::<Vec<_>>(),vec![4,8]);
    }

    #[test]
    fn rejects_nonlinear_or_unproven_js_index() {
        let (f,req,facts)=fixture(
            vec![(ValueId(1),0,1,0,3),(ValueId(2),0,1,0,3)],
            vec![(10,PcOp::Mul{a:ValueId(1),b:ValueId(2)})],
            ValueId(10),32);
        assert_eq!(extract(&f,&req,&facts),Err(ExtractError::NonAffine));
        let (f,req,mut facts)=fixture(vec![(ValueId(1),0,1,0,15)],
            vec![],ValueId(1),16);
        facts.clear();
        assert_eq!(extract(&f,&req,&facts),
            Err(ExtractError::UnprovenInteger(ValueId(1))));
    }

    #[test]
    fn rejects_duplicate_buffer_descriptors_before_bounds_certification() {
        let (f,mut req,facts)=fixture(vec![(ValueId(1),0,1,0,3)],
            vec![],ValueId(1),4);
        let duplicate=req.buffers[0].clone();
        req.buffers.push(duplicate.clone());
        assert_eq!(extract(&f,&req,&facts),
            Err(ExtractError::AmbiguousBufferDescriptor));
        req.buffers[1].len=Some(2);
        req.buffers[1].elem=TypeTag::F64;
        assert_eq!(extract(&f,&req,&facts),
            Err(ExtractError::AmbiguousBufferDescriptor));
    }

    #[test]
    fn rejects_out_of_bounds_and_wrong_numeric_type() {
        let (f,mut req,facts)=fixture(vec![(ValueId(1),0,1,0,31)],
            vec![],ValueId(1),8);
        assert_eq!(extract(&f,&req,&facts),Err(ExtractError::IndexOutOfBounds));
        req.buffers[0].len=None;
        req.buffers[0].elem=TypeTag::Unknown;
        assert_eq!(extract(&f,&req,&facts),Err(ExtractError::UnknownElementKind));
    }
}
