//! Opt-in source-compiled `fillPairs` guest function leaf entry.
//!
//! Only an exact JavaScript function AST may enter. The REAL frontend parses
//! the source and `BytecodeLowerer` emits/verifies its actual bytecode first.
//! The narrow source-to-PC-SSA lowering below then derives a byte-affine P2
//! candidate, independently checked by P3 and bound to a real VM TypedArray
//! object, backing-store identity and strong semantic/native root receipts.
//!
//! This is a *pre-invocation leaf specialization*, NOT a mid-frame OSR:
//! no live JS frames, handlers, pending exceptions, effects, callbacks or
//! deoptimization exist inside it. Rejections return `Ok(None)` BEFORE any
//! guest write; after native entry no VM replay is legal. Default OFF.

use std::collections::{BTreeMap,HashMap};
use crate::frontend::ast::{BinOp,Expr,ForInit,Literal,Program,Stmt,UpdateOp,VarKind};
use crate::ir::facts::grammar::{Fact,FactId};
use crate::ir::pcssa::ids::{BlockId,InstId,ValueId,ParamId};
use crate::ir::pcssa::ops::{PcConst,PcOp};
use crate::ir::pcssa::spp_adapter::{
    AffineRelation,BufferDesc,BufferId,Budgets,CpuCaps,EffectClass,
    LoopId,MemoryAccess,NumericContract,RangeProof,SPPRequest,TypeTag,WorldId,
};
use crate::ir::pcssa::value::ValueDefinition;
use crate::opt::spp_affine_math::{AffineByteAccess,AffineRegion};
use crate::reference::interpreter::Value;
use crate::verify::PcssaFunction;
use crate::vm::interpreter::Interpreter;
use crate::vm::native_root_bridge::NativeVmRootSet;

const IV:ValueId=ValueId(0xffff_0000);
const TWO:ValueId=ValueId(0xffff_0001);
const ONE:ValueId=ValueId(0xffff_0002);
const EVEN:ValueId=ValueId(0xffff_0003);
const ODD:ValueId=ValueId(0xffff_0004);
const EVEN_INDEX:ValueId=ValueId(0xffff_0005);
const ODD_INDEX:ValueId=ValueId(0xffff_0006);
const TYPED:ValueId=ValueId(0xffff_0007);
const STORE_A:ValueId=ValueId(0xffff_0008);
const STORE_B:ValueId=ValueId(0xffff_0009);

fn var(e:&Expr,name:&str)->bool{matches!(e,Expr::Var(x) if x==name)}
fn int(e:&Expr,v:i64)->bool{matches!(e,Expr::Lit(Literal::Int(x)) if *x==v)}
fn twice_i(e:&Expr)->bool{
    matches!(e,Expr::Binary{op:BinOp::Mul,left,right} if
        (var(left,"i")&&int(right,2))||(int(left,2)&&var(right,"i")))
}
fn index(e:&Expr,odd:bool)->bool{
    if !odd{return twice_i(e);}
    matches!(e,Expr::Binary{op:BinOp::Add,left,right} if
        (twice_i(left)&&int(right,1))||(int(left,1)&&twice_i(right)))
}
fn store(s:&Stmt,odd:bool)->Option<i32>{
    let Stmt::Expr(Expr::Assign{target,op:None,value})=s else{return None;};
    let Expr::Member{obj,prop,computed:true}=target.as_ref() else{return None;};
    if !var(obj,"a")||!index(prop,odd){return None;}
    let Expr::Lit(Literal::Int(n))=value.as_ref() else{return None;};
    i32::try_from(*n).ok()
}

/// Validate every syntactic operation, not source text or a manually supplied
/// PC-SSA assertion. Any other loop construct/ref/effect is refused.
fn strict_fill_pairs(program:&Program)->Option<(i32,i32)>{
    if program.dynamic||program.module_goal||program.module.is_some()||
        program.dynamic_import||program.import_meta {return None;}
    // The function may appear in a normal script with other statements.
    // The module/function identity is checked separately before any Call
    // dispatch. Refuse ambiguous top-level same-name declarations.
    let mut declarations=program.body.iter().filter_map(|stmt|match stmt{
        Stmt::Function(f) if f.name=="fillPairs"=>Some(f),
        _=>None,
    });
    let f=declarations.next()?;
    if declarations.next().is_some(){return None;}
    if f.name!="fillPairs" || f.params!=["a","n"]||f.body.len()!=1 {return None;}
    let Stmt::For{init,cond:Some(cond),update:Some(update),body}= &f.body[0] else{return None;};
    let ForInit::Var{kind:VarKind::Let,decls}=init else{return None;};
    if decls.len()!=1||decls[0].name!="i"||decls[0].pattern.is_some()||
        !decls[0].init.as_ref().is_some_and(|v|int(v,0)) {return None;}
    if !matches!(cond,Expr::Binary{op:BinOp::Lt,left,right} if
        var(left,"i")&&var(right,"n")){return None;}
    if !matches!(update,Expr::Update{op:UpdateOp::Inc,arg,..} if var(arg,"i")){
        return None;
    }
    let Stmt::Block(body)=body.as_ref() else{return None;};
    if body.len()!=2{return None;}
    Some((store(&body[0],false)?,store(&body[1],true)?))
}

fn insert(f:&mut PcssaFunction,v:ValueId,op:PcOp,effects:&mut Vec<(InstId,EffectClass)>,
    is_store:bool){
    let inst=InstId(v.0);
    f.insts.insert(inst,op);
    f.blocks.entry(BlockId(0)).or_default().push(inst);
    effects.push((inst,if is_store {EffectClass::Write}else{EffectClass::Pure}));
    if !is_store&&v!=TYPED {
        f.value_defs.insert(v,ValueDefinition::Instruction(inst));
    }
}

/// Narrow, auditable source-to-PC-SSA *lowering*, constructed only AFTER the
/// real frontend/bytecode parser and exact AST matcher have succeeded. Facts
/// are justified by runtime integer+domain guards and the exact AST:
/// in each iteration i is in 0..n, so i, 2*i, 2*i+1 are exact integers.
fn lower_verified_loop(backing_id:usize,backing_bytes:usize,n:usize,
    even:i32,odd:i32,
)->Option<(PcssaFunction,SPPRequest,HashMap<FactId,Fact>,AffineRegion)>{
    let id=u32::try_from(backing_id).ok()?;
    if id>=0xffff_0000 || n==0 || n>1_000_000_000 ||n.checked_mul(8)?>backing_bytes {
        return None;
    }
    let arr=ValueId(id);
    let len=backing_bytes/4;
    if backing_bytes%4!=0{return None;}
    let mut f=PcssaFunction::new(BlockId(0));
    f.value_defs.insert(IV,ValueDefinition::Parameter(ParamId(1)));
    f.value_defs.insert(arr,ValueDefinition::Parameter(ParamId(0)));
    let mut effects=Vec::new();
    for (v,op,write) in [
        (TWO,PcOp::Const{val:PcConst::Int(2)},false),
        (ONE,PcOp::Const{val:PcConst::Int(1)},false),
        (EVEN,PcOp::Const{val:PcConst::Int(even as i64)},false),
        (ODD,PcOp::Const{val:PcConst::Int(odd as i64)},false),
        (EVEN_INDEX,PcOp::Mul{a:IV,b:TWO},false),
        (ODD_INDEX,PcOp::Add{a:EVEN_INDEX,b:ONE},false),
        (TYPED,PcOp::TypedArrayKind{arr,kind:"Int32Array"},false),
        (STORE_A,PcOp::TypedArrayStore{arr,idx:EVEN_INDEX,val:EVEN},true),
        (STORE_B,PcOp::TypedArrayStore{arr,idx:ODD_INDEX,val:ODD},true),
    ] {insert(&mut f,v,op,&mut effects,write)}
    let established=HashMap::from([
        (FactId(1),Fact::ExactInteger(IV)),
        (FactId(2),Fact::ExactInteger(EVEN_INDEX)),
        (FactId(3),Fact::ExactInteger(ODD_INDEX)),
    ]);
    let req=SPPRequest{
        world_id:WorldId(1),loop_id:LoopId(1),header:BlockId(0),
        domain:vec![(IV,RangeProof{lo:0,hi:i64::try_from(n-1).ok()?})],
        induction_vars:vec![AffineRelation{var:IV,base:0,stride:1}],
        accesses:vec![
            MemoryAccess{buffer:BufferId(0),array:arr,index:EVEN_INDEX,write:true},
            MemoryAccess{buffer:BufferId(0),array:arr,index:ODD_INDEX,write:true},
        ],
        alias_classes:vec![],effects,types:vec![],
        buffers:vec![BufferDesc{id:BufferId(0),elem:TypeTag::I32,
            len:Some(u64::try_from(len).ok()?),detachable:false}],
        numeric_contract:NumericContract{strict_fp:true,no_reassoc:true,no_fma_contraction:true},
        cpu_caps:CpuCaps{avx2:cfg!(target_arch="x86_64"),avx512:false,neon:false},
        budgets:Budgets{max_code_size:4096,max_compile_ms:100,max_unroll:4},
        established_facts:vec![],profile_hints:BTreeMap::new(),
    };
    let region=AffineRegion{
        trip_counts:vec![u64::try_from(n).ok()?],
        accesses:vec![
            AffineByteAccess{backing:backing_id as u64,offset:0,coefficients:vec![8],
                width:4,write:true,backing_bytes:backing_bytes as u64},
            AffineByteAccess{backing:backing_id as u64,offset:4,coefficients:vec![8],
                width:4,write:true,backing_bytes:backing_bytes as u64},
        ],
    };
    Some((f,req,established,region))
}

/// Exact parser+verified-bytecode source binding. The approved function ID
/// is scoped to the immutable module hash; never resolve a new closure by
/// name alone. A missing, changed or foreign module always runs in the VM.
#[derive(Debug,Clone)]
pub(crate) struct FillPairsSourceBinding {
    pub fid:usize,
    /// Original whole-module exact hash, needed to bind source registration.
    pub bytecode_hash:[u8;32],
    /// After native-safe ordinary Call admission, dynamic source compilation
    /// can APPEND function IDs to the VM module. Re-check all originally
    /// verified function bodies, not the mutable module length or entry.
    pub initial_function_count:usize,
    pub initial_module_version:u32,
    pub immutable_prefix_hash:[u8;32],
    pub source:String,
    pub checker:String,
    /// P12: proof-admitted pure affine leaf (not the original two-store pattern).
    pub general:bool,
    pub parameter_count:usize,
}

/// All bytecode functions present during P3 source registration must remain
/// byte-for-byte identical, even when VM extends its function arena during
/// runtime. An arbitrary append is not permission to change earlier code.
fn original_function_prefix_hash(
    module:&crate::vm::bytecode::BytecodeModule, count:usize,
)->Option<[u8;32]>{
    let functions=module.functions.get(..count)?;
    let bytes=bincode::serialize(&(module.version,functions)).ok()?;
    Some(*blake3::hash(&bytes).as_bytes())
}

/// Native entry uses a real VM TypedArray object and its canonical buffer,
/// not a caller-fabricated buffer ID. The real JS source is parsed, lowered
/// and independently bytecode-verified prior to considering optimization.
///
/// Returns Some(undefined) only after successfully executing the entire
/// function; None preserves the existing VM path. Never use this from an
/// active frame until exact native return/exception StateMaps are supported.
impl Interpreter {
    /// Install P3 identity ONLY for a source/program/module tuple produced by
    /// the actual JS frontend and independently verified bytecode compiler.
    /// The caller must have already run `verify_module`. This registration
    /// performs no native effects and makes no change when the source is not
    /// the exact supported leaf. `exec_call` checks the immutable module hash
    /// and exact live closure fid on EVERY attempted native entry.
    pub fn register_verified_fill_pairs_source(
        &mut self,source:&str,program:&Program,
        module:&crate::vm::bytecode::BytecodeModule,checker:&str,
    )->bool{
        self.verified_spp_source=None;
        let fixed_stores=strict_fill_pairs(program);
        let general_spec=crate::vm::spp_affine_native::recognize(program);
        if fixed_stores.is_none() && general_spec.is_none(){return false;}
        let general=fixed_stores.is_none();
        let function_name=if general {
            general_spec.as_ref().unwrap().function.as_str()
        }else{"fillPairs"};
        let parameter_count=if general {
            general_spec.as_ref().unwrap().params.len()
        }else{2};
        // Never trust a caller-provided Program and source string as the
        // same unit! A different source could otherwise pair an unrelated
        // module's function ID with the certified native stores. Reparse and
        // lower the exact source, then compare FULL verified module bytes.
        let Ok(reparsed)=crate::frontend::parse(source) else{return false;};
        if strict_fill_pairs(&reparsed)!=fixed_stores ||
            crate::vm::spp_affine_native::recognize(&reparsed)!=general_spec {
            return false;
        }
        let Ok(recompiled)=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&reparsed)
            else{return false;};
        if crate::vm::verify::verify_module(&recompiled.module).is_err()||
            crate::vm::verify::verify_module(module).is_err(){return false;}
        if crate::vm::native_transfer::verified_bytecode_hash(&recompiled.module)!=
            crate::vm::native_transfer::verified_bytecode_hash(module){return false;}
        let mut candidates=module.functions.iter().enumerate().filter(|(_,f)|{
            f.param_count==parameter_count as u32 && crate::vm::helpers::decode_fn_meta(&f.name)
                .is_some_and(|(name,len,_,_)|name==function_name&&len==parameter_count as u32)
        });
        let Some((fid,_))=candidates.next() else{return false;};
        if candidates.next().is_some(){return false;}
        let Some(immutable_prefix_hash)=original_function_prefix_hash(
            module,module.functions.len()
        ) else{return false;};
        self.verified_spp_source=Some(FillPairsSourceBinding{
            fid,bytecode_hash:crate::vm::native_transfer::verified_bytecode_hash(module),
            initial_function_count:module.functions.len(),
            initial_module_version:module.version,
            immutable_prefix_hash,
            source:source.into(),checker:checker.into(),
            general,parameter_count,
        });
        true
    }

    /// Canonical VM `Call` asks for an optional proof-checked native leaf.
    /// A decline means the original untouched Call continues; success is a
    /// *completed* Call whose result is installed at the original PC.
    pub(crate) fn try_verified_fill_pairs_call(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        callee:&Value,argv:&[Value],
    )->Result<Option<Value>,String>{
        let Some(binding)=self.verified_spp_source.as_ref() else{return Ok(None);};
        if argv.len()!=binding.parameter_count ||
            module.version!=binding.initial_module_version ||
            module.functions.len()<binding.initial_function_count ||
            original_function_prefix_hash(module,binding.initial_function_count)
                !=Some(binding.immutable_prefix_hash) {
            return Ok(None);
        }
        // A growing VM bytecode arena is allowed ONLY when the complete
        // original function table is identical; the verified frontend source
        // and original full module hash were bound at registration time.
        // The appended functions may not alter the proven closure/body.
        debug_assert!(module.functions.len()>=binding.fid+1);
        let fid=match callee {
            Value::Closure{func,..}=>*func,
            Value::Object(o) if crate::vm::helpers::is_closure(&self.heap,*o)=>{
                let Ok(h)=crate::vm::helpers::heap_get(&self.heap,*o) else{return Ok(None);};
                match h.fields.first(){
                    Some(Value::Int(n)) if *n>=0=>*n as usize,
                    Some(Value::Float(n)) if n.is_finite()&&*n>=0.0&&n.fract()==0.0=>*n as usize,
                    _=>return Ok(None),
                }
            }
            _=>return Ok(None),
        };
        if fid!=binding.fid {return Ok(None);}
        let (src,checker,general)=(binding.source.clone(),binding.checker.clone(),binding.general);
        if general {
            self.try_verified_general_affine_native(
                &src,argv,std::path::Path::new(&checker),true,
            )
        }else{
            self.try_compile_and_run_fill_pairs_native_checked(
                &src,argv[0].clone(),argv[1].clone(),std::path::Path::new(&checker),true,
            )
        }
    }

    pub fn try_compile_and_run_fill_pairs_native(
        &mut self,source:&str,receiver:Value,count:Value,
    )->Result<Option<Value>,String>{
        if std::env::var("JX_SPP_NATIVE_FILL_PAIRS").ok().as_deref()!=Some("1"){
            return Ok(None);
        }
        let Ok(checker)=std::env::var("JX_M0_CHECKER_BIN") else{return Ok(None);};
        self.try_compile_and_run_fill_pairs_native_opted_in(
            source,receiver,count,std::path::Path::new(&checker),
        )
    }

    /// Internal gated entry for deterministic tests. Only the public wrapper
    /// may enable native guest execution from opt-in user configuration.
    fn try_compile_and_run_fill_pairs_native_opted_in(
        &mut self,source:&str,receiver:Value,count:Value,
        m0_checker:&std::path::Path,
    )->Result<Option<Value>,String>{
        self.try_compile_and_run_fill_pairs_native_checked(
            source,receiver,count,m0_checker,false,
        )
    }

    fn try_compile_and_run_fill_pairs_native_checked(
        &mut self,source:&str,receiver:Value,count:Value,
        m0_checker:&std::path::Path,allow_caller_frame:bool,
    )->Result<Option<Value>,String>{
        // A compiled *Call* is a whole, non-throwing, non-allocating leaf.
        // The original caller frame and PC remain parked and are resumed by
        // the canonical `exec_call` destination assignment after native return.
        // If guards fail, return None BEFORE any native store, letting
        // canonical VM Call execute the guest function exactly once.
        if !allow_caller_frame && !self.frames.is_empty(){
            return Ok(None);
        }
        let Ok(program)=crate::frontend::parse(source) else{return Ok(None);};
        let Some((even,odd))=strict_fill_pairs(&program) else{return Ok(None);};
        let Ok(lowered)=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&program)
            else{return Ok(None);};
        if crate::vm::verify::verify_module(&lowered.module).is_err()||
            !lowered.module.functions.iter().any(|f|
                f.param_count==2 && crate::vm::helpers::decode_fn_meta(&f.name)
                    .is_some_and(|(display,length,_,_)|display=="fillPairs"&&length==2)
            ){
            return Ok(None);
        }
        let Value::Int(signed_n)=count else{return Ok(None);};
        let Ok(n)=usize::try_from(signed_n) else{return Ok(None);};
        let Value::Object(o)=receiver else{return Ok(None);};
        let Some(name)=crate::vm::helpers::shape_name_of(&self.heap,o) else{return Ok(None);};
        if name!="Int32Array"{return Ok(None);}
        let Some((buffer,off,Some(view_len)))=self.ta_view(o) else{return Ok(None);};
        if off!=0||self.ta_valid_view_length(o).ok()!=Some(view_len)||
            self.buffers.byte_len(buffer.0)!=view_len.saturating_mul(4){
            return Ok(None);
        }
        let bytes=self.buffers.byte_len(buffer.0);
        let Some((pc,req,facts,region))=lower_verified_loop(buffer.0,bytes,n,even,odd)
            else{return Ok(None);};
        let Ok(packet)=crate::opt::spp_proof_packet::propose(&region) else{return Ok(None);};
        let Ok(checked)=crate::verify::spp_fill_pairs::verify_source(
            &pc,&req,&[BlockId(0)],&facts,&packet,
        ) else{return Ok(None);};
        // Independent M0 checker is mandatory before any live heap/root/lease
        // interaction. The M0 solver is NOT accepted as its own verifier.
        if crate::opt::spp_proof_packet::independent_m0_check_cached(
            &region,&packet,m0_checker,
        ).is_err(){return Ok(None);}
        // Root BOTH view and its backing. A borrowed slice prevents buffer
        // rekey/detach/remap while LLVM runs; no guest callbacks can occur.
        let roots=match if allow_caller_frame {
            // The same full VM root census as the moving collector, plus
            // explicit argument/view and backing ownership (not all guest
            // arguments are guaranteed to remain in visible registers).
            let hidden=self.gc_hidden_roots();
            let mut live=crate::vm::helpers::gather_vm_roots(self,&hidden);
            live.push(o);live.push(buffer);
            NativeVmRootSet::pin_object_roots(&mut self.heap,&live)
        }else{
            NativeVmRootSet::pin_object_roots(&mut self.heap,&[o,buffer])
        } {
            Ok(roots)=>roots,
            Err(_)=>return Ok(None), // pre-native root preflight refuses without effects
        };
        let outcome=(||{
            if roots.validate(&mut self.heap).is_err(){return Ok(None);};
            let run=checked.execute_host_kernel(&mut self.buffers);
            match run {
                // Every native refusal is before machine entry or guest
                // writes by P4 contract, so scalar fallback is still safe.
                Err(_) => Ok(None),
                Ok(stats) if stats.entered_llvm => {
                    // This was a completed guest leaf, not a pending VM
                    // StateMap. A second whole-script entry MUST NOT replay
                    // native effects under the same interpreter owner.
                    self.forbid_native_replay_after_entry();
                    roots.validate(&mut self.heap)?;
                    Ok(Some(Value::Undefined))
                }
                Ok(_) => Err("P4 reported success without native execution".into()),
            }
        })();
        let release=roots.release(&mut self.heap);
        release?;
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const SOURCE:&str="function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10;a[2*i+1]=20;}}";
    #[test]
    fn parsed_js_ast_recognises_only_exact_pure_fillpairs() {
        let p=crate::frontend::parse(SOURCE).unwrap();
        assert_eq!(strict_fill_pairs(&p),Some((10,20)));
        for source in [
            "function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10;a[2*i+1]=20;log(i);}}",
            "function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10;a[2*i+1]=20;}return 1;}",
            "function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10;a[2*i+1]=x;}}",
            "function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10;a[2*i+2]=20;}}",
            "function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10;a[2*i+1]=20;throw 1;}}",
        ] {
            let p=crate::frontend::parse(source).unwrap();
            assert_eq!(strict_fill_pairs(&p),None,"accepted unsafe {source}");
        }
    }
    #[test]
    fn real_vm_typed_array_executes_native_and_retains_root_ownership() {
        #[cfg(target_arch="x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2"){return;}
        let Ok(checker)=std::env::var("JX_M0_CHECKER_BIN") else{return;};
        let checker=std::path::Path::new(&checker);
        let mut vm=Interpreter::new();
        let a=vm.vm_typed_array_ctor("Int32Array",&[Value::Int(64)]).unwrap();
        let Value::Object(o)=a else{panic!("not a VM TypedArray")};
        let (backing,off,len)=vm.ta_view(o).unwrap();
        assert_eq!((off,len),(0,Some(64)));
        let before=vm.heap.active_root_count();
        let result=vm.try_compile_and_run_fill_pairs_native_opted_in(
            SOURCE,Value::Object(o),Value::Int(32),checker,
        ).unwrap();
        assert_eq!(result,Some(Value::Undefined));
        assert_eq!(vm.heap.active_root_count(),before,"native entry leaked roots");
        let compiled=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(
            &crate::frontend::parse(SOURCE).unwrap()
        ).unwrap();
        assert!(vm.run(&compiled.module).unwrap_err().contains("replay is forbidden"),
            "script entry must not replay a completed native leaf");
        let bytes=vm.buffers.read_range(backing.0,0,256).unwrap();
        for pair in bytes.chunks_exact(8){
            assert_eq!(i32::from_le_bytes(pair[..4].try_into().unwrap()),10);
            assert_eq!(i32::from_le_bytes(pair[4..8].try_into().unwrap()),20);
        }
    }

    #[test]
    fn moving_gc_before_native_entry_rebinds_both_vm_object_roots() {
        #[cfg(target_arch="x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2"){return;}
        let Ok(checker)=std::env::var("JX_M0_CHECKER_BIN") else{return;};
        let checker=std::path::Path::new(&checker);
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        for _ in 0..340 {vm.heap.allocate(shape,0);}
        let a=vm.vm_typed_array_ctor("Int32Array",&[Value::Int(64)]).unwrap();
        let Value::Object(view)=a else{panic!("not a VM TypedArray")};
        let (buffer,_,_)=vm.ta_view(view).unwrap();
        let mut roots=NativeVmRootSet::pin_object_roots(&mut vm.heap,&[view,buffer]).unwrap();
        let before=vm.heap.relocation_epoch();
        let moved=vm.collect_garbage(&[]);
        assert!(moved.compacted,"forced GC should relocate in this fixture");
        assert_ne!(vm.heap.relocation_epoch(),before);
        assert!(roots.validate(&mut vm.heap).is_err(),"stale native root epoch must fail");
        roots.rebind_after_semantic_gc(&mut vm.heap).unwrap();
        roots.validate(&mut vm.heap).unwrap();
        let live_view=roots.semantic_receipts(&vm.heap).unwrap()
            .into_iter().map(|(o,_)|o)
            .find(|o|crate::vm::helpers::shape_name_of(&vm.heap,*o).as_deref()
                ==Some("Int32Array")).unwrap();
        roots.release(&mut vm.heap).unwrap();
        let native=vm.try_compile_and_run_fill_pairs_native_opted_in(
            SOURCE,Value::Object(live_view),Value::Int(32),checker,
        ).unwrap();
        assert_eq!(native,Some(Value::Undefined));
        assert_eq!(vm.heap.active_root_count(),0,"native roots must release");
        let (new_buffer,_,_)=vm.ta_view(live_view).unwrap();
        let bytes=vm.buffers.read_range(new_buffer.0,0,256).unwrap();
        for pair in bytes.chunks_exact(8){
            assert_eq!(i32::from_le_bytes(pair[..4].try_into().unwrap()),10);
            assert_eq!(i32::from_le_bytes(pair[4..8].try_into().unwrap()),20);
        }
    }

    #[test]
    fn real_vm_entry_refuses_invalid_js_count_or_source_without_writes() {
        let Ok(checker)=std::env::var("JX_M0_CHECKER_BIN") else{return;};
        let checker=std::path::Path::new(&checker);
        let mut vm=Interpreter::new();
        let a=vm.vm_typed_array_ctor("Int32Array",&[Value::Int(64)]).unwrap();
        let Value::Object(o)=a else{panic!("not a VM TypedArray")};
        let (backing,_,_)=vm.ta_view(o).unwrap();
        let before=vm.buffers.read_range(backing.0,0,256).unwrap();
        for (src,n) in [
            (SOURCE,Value::Number(12.5)),
            (SOURCE,Value::Int(-1)),
            (SOURCE,Value::Int(33)),
            ("function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10; a[2*i+1]=20;f();}}",Value::Int(1)),
        ]{
            assert_eq!(vm.try_compile_and_run_fill_pairs_native_opted_in(
                src,Value::Object(o),n,checker,
            ).unwrap(),None);
            assert_eq!(vm.buffers.read_range(backing.0,0,256).unwrap(),before);
        }
    }

    #[test]
    fn source_program_mismatched_bytecode_identity_never_admitted() {
        let original="function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10;a[2*i+1]=20;}}";
        let forged="function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=30;a[2*i+1]=40;}}";
        let p=crate::frontend::parse(original).unwrap();
        let compiled=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&p).unwrap();
        let mut vm=Interpreter::new();
        assert!(!vm.register_verified_fill_pairs_source(
            forged,&p,&compiled.module,"/definitely/missing/m0-check"
        ),"source text and unrelated compiled program must not alias");
    }

    #[test]
    fn appended_runtime_functions_preserve_prefix_but_mutation_refuses() {
        let src=SOURCE;
        let p=crate::frontend::parse(src).unwrap();
        let compiled=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&p).unwrap();
        let mut vm=Interpreter::new();
        assert!(vm.register_verified_fill_pairs_source(
            src,&p,&compiled.module,"/definitely/missing/m0-check"
        ));
        let binding=vm.verified_spp_source.as_ref().unwrap();
        let mut extended=compiled.module.clone();
        extended.functions.push(extended.functions[0].clone());
        assert_ne!(crate::vm::native_transfer::verified_bytecode_hash(&extended),binding.bytecode_hash);
        assert_eq!(original_function_prefix_hash(&extended,binding.initial_function_count),
            Some(binding.immutable_prefix_hash),"a pure function-table append must not invalidate earlier functions");
        extended.functions[0].name.push_str("_forged");
        assert_ne!(original_function_prefix_hash(&extended,binding.initial_function_count),
            Some(binding.immutable_prefix_hash),"mutating the original function must refuse native admission");
    }

    #[test]
    fn ordinary_javascript_call_dispatch_reaches_verified_native_leaf() {
        let Ok(checker)=std::env::var("JX_M0_CHECKER_BIN") else{return;};
        let source=concat!(
            "function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10;a[2*i+1]=20;}}",
            "var a=new Int32Array(64);fillPairs(a,32);",
            "if(a[0]!==10||a[1]!==20||a[62]!==10||a[63]!==20)throw Error('bad native result');"
        );
        let p=crate::frontend::parse(source).unwrap();
        let lowered=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&p).unwrap();
        crate::vm::verify::verify_module(&lowered.module).unwrap();
        let mut vm=Interpreter::new();
        assert!(vm.register_verified_fill_pairs_source(source,&p,&lowered.module,&checker));
        vm.run(&lowered.module).unwrap();
        assert!(vm.run(&lowered.module).unwrap_err().contains("replay is forbidden"),
            "an actual Call into LLVM must set native-entry replay marker");
    }

    #[test]
    fn missing_independent_checker_uses_actual_vm_call_with_no_native_effect() {
        let source=concat!(
            "function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10;a[2*i+1]=20;}}",
            "var a=new Int32Array(64);fillPairs(a,32);",
            "if(a[0]!==10||a[1]!==20||a[62]!==10||a[63]!==20)throw Error('bad fallback');"
        );
        let p=crate::frontend::parse(source).unwrap();
        let lowered=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&p).unwrap();
        let mut vm=Interpreter::new();
        assert!(vm.register_verified_fill_pairs_source(
            source,&p,&lowered.module,"/definitely/missing/m0-check"
        ));
        vm.run(&lowered.module).unwrap();
    }

    #[test]
    fn throwing_javascript_source_refuses_native_and_runs_vm_exception_handler() {
        let source=concat!(
            "function fillPairs(a,n){for(let i=0;i<n;i++){a[2*i]=10;",
            "if(i===3)throw Error('expected');a[2*i+1]=20;}}",
            "var a=new Int32Array(64);var caught=false;",
            "try{fillPairs(a,32);}catch(e){caught=true;}",
            "if(!caught||a[6]!==10||a[7]!==0)throw Error('lost VM throw/partial effects');"
        );
        let p=crate::frontend::parse(source).unwrap();
        let lowered=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&p).unwrap();
        let mut vm=Interpreter::new();
        assert!(!vm.register_verified_fill_pairs_source(
            source,&p,&lowered.module,"/definitely/missing/m0-check"
        ));
        vm.run(&lowered.module).unwrap();
    }

    #[test]
    fn real_source_is_bytecode_compiled_and_proof_mapped() {
        let p=crate::frontend::parse(SOURCE).unwrap();
        let lowered=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&p).unwrap();
        crate::vm::verify::verify_module(&lowered.module).unwrap();
        assert!(lowered.module.functions.iter().any(|f|
            f.param_count==2 && crate::vm::helpers::decode_fn_meta(&f.name)
                .is_some_and(|(display,length,_,_)|display=="fillPairs"&&length==2)
        ));
        let (pc,req,facts,region)=lower_verified_loop(77,256,32,10,20).unwrap();
        let packet=crate::opt::spp_proof_packet::propose(&region).unwrap();
        crate::verify::spp_fill_pairs::verify_source(
            &pc,&req,&[BlockId(0)],&facts,&packet,
        ).unwrap();
    }
}
