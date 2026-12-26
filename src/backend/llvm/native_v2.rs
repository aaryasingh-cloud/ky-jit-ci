//! Executable JX-Metal V2 -> *existing* register VM continuation.
//!
//! Unlike the old C4 static metadata import, this LLVM compiler emits
//! executable instructions which snapshot each native live scalar in a
//! dedicated real stack slot, send the live slot's *address* together with
//! LLVM's actual frame address, and enter the existing V2 VM receiver while
//! the compiled stack frame still exists.
//!
//! This first executable slice is deliberately narrow: authenticated verified
//! entry bytecode, a single block of Const and proven i32 Add operations,
//! followed by an ordinary Ret. No physical JS pointers, callbacks, realms,
//! exceptions, multiple frames, or suspensions are admitted here. They MUST
//! continue to fail closed until the real full producer covers their roots.
//!
//! No third interpreter: the admitted instructions run as LLVM machine code;
//! the normal JX-VM executes only the remaining bytecode from the exact
//! recorded continuation PC. No AST or script-entry replay.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

use inkwell::context::Context;
use inkwell::memory_buffer::MemoryBuffer;
use inkwell::targets::{InitializationConfig, Target};
use inkwell::OptimizationLevel;

use crate::backend::mssa::continuation::{ExitKind, ExitStateMap};
use crate::backend::mssa::{MInstId, MachineLoc, StateId};
use crate::ir::pcssa::ids::ValueId;
use crate::reference::interpreter::{ObjectRef, Value};
use crate::runtime::value::CanonicalRoot;
use crate::gc::generational::GcHandle;
use crate::vm::bytecode::{BytecodeModule, Constant, Pc};
use crate::vm::interpreter::{Frame, Interpreter};
use crate::vm::native_transfer::{
    verified_bytecode_hash, NativeResumePhase, NativeV2Location,
    NativeV2ProducerEvidence, NativeVmExit, NATIVE_V2_ABI_VERSION,
};
use crate::vm::opcodes::Instr;
use crate::vm::verify::verify_module;

/// Mandatory exact-version header passed by machine code to the runtime.
pub const NATIVE_V2_MACHINE_MAGIC: u32 = 0x4a_58_56_32; // JXV2

/// A physical slot used by actual emitted LLVM instructions, not a fixture.
/// The live bit pattern is read from `slot`, while the tag/Reg are written
/// by emitted machine instructions at the transfer point.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MetalV2MachineSlot {
    pub vm_reg: u32,
    pub tag: u32,
    pub bits: u64,
    pub slot: *const u64,
}
const _: () = assert!(std::mem::size_of::<MetalV2MachineSlot>() == 24);

const TAG_UNDEFINED: u32 = 0;
const TAG_INT: u32 = 1;
const TAG_FLOAT: u32 = 2;
const TAG_BOOL: u32 = 3;
const TAG_NULL: u32 = 4;
const TAG_GUEST_CLOSURE: u32 = 5;
/// A generated scalar is an opaque rooted receipt ID, NEVER an ObjectRef
/// index or a native pointer. Resolve it via an owned CanonicalRoot.
const TAG_CANONICAL_OBJECT_TOKEN: u32 = 6;
/// Verified immutable string literal pool index; code emits the index bits.
const TAG_STATIC_STRING_INDEX: u32 = 7;
/// A semantic-only Generator root (not an ordinary native GcHeap pointer).
const TAG_GUEST_GENERATOR_TOKEN: u32 = 8;
const MAX_NATIVE_SCALARS: usize = 16;
// A bounded allocation cohort, never more than the proven VM register homes.
const MAX_NATIVE_OBJECTS: usize = 8;
const MAX_NATIVE_FRAME_SPAN: i64 = 1024 * 1024;
const SITE_ID: u32 = 56;

#[derive(Debug, Clone, Copy)]
enum Scalar {
    Undefined,
    Int(i32),
    Float(u64),
    Bool(bool),
    Null,
    GuestClosure(u32),
    CanonicalObjectToken(u32),
    StaticStringIndex(u32),
    GuestGeneratorToken(u32),
}
impl Scalar {
    fn of(c: &Constant) -> Result<Self, String> {
        match c.to_value() {
            Value::Undefined => Ok(Self::Undefined),
            Value::Int(i) => Ok(Self::Int(i)),
            Value::Float(v) => Ok(Self::Float(v.to_bits())),
            Value::Bool(b) => Ok(Self::Bool(b)),
            Value::Null => Ok(Self::Null),
            _ => Err("Metal V2 scalar slice cannot encode this constant".into()),
        }
    }
    fn tagged_bits(self) -> (u32, u64) {
        match self {
            Self::Undefined => (TAG_UNDEFINED, 0),
            Self::Int(i) => (TAG_INT, (i as i64) as u64),
            Self::Float(f) => (TAG_FLOAT, f),
            Self::Bool(b) => (TAG_BOOL, u64::from(b)),
            Self::Null => (TAG_NULL, 0),
            Self::GuestClosure(fid) => (TAG_GUEST_CLOSURE, fid as u64),
            Self::CanonicalObjectToken(tok) => (TAG_CANONICAL_OBJECT_TOKEN, tok as u64),
            Self::StaticStringIndex(k) => (TAG_STATIC_STRING_INDEX, k as u64),
            Self::GuestGeneratorToken(token)=>(TAG_GUEST_GENERATOR_TOKEN,token as u64),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum NativeOp {
    Const { dst: usize, value: Scalar },
    CheckedProvenI32Add { dst: usize, a: usize, b: usize },
    MakeGuestClosure { dst: usize, fid: u32 },
    GuestCall { dst: usize, callee: usize },
    GuestGeneratorCall{dst:usize,callee:usize},
    NewOrdinary { dst: usize },
    Move {dst:usize,src:usize},
    SameObject {dst:usize,a:usize,b:usize},
    SetOwnIntProp { dst:usize, obj:usize, key_index:u32, val:usize },
    GetOwnIntProp { dst:usize, obj:usize, key_index:u32 },
    /// Executed native guard whose certified failure exits BEFORE GetProp.
    /// The VM, not the compiler, performs the observable JS property lookup.
    GuardOwnMissing {obj:usize,key_index:u32},
}

#[derive(Debug, Clone, Copy)]
enum NativeTerminal {
    BeforeRet,
    BeforeOwnGuard {origin:Pc, obj:u32, key:u32},
    Throw { src: u32 },
    AfterGuestCall {origin: Pc},
}
impl NativeTerminal {
    fn machine_phase(self) -> u32 {
        match self { Self::BeforeRet | Self::BeforeOwnGuard{..} => 0,
                     Self::Throw {..} => 2, Self::AfterGuestCall {..} => 1 }
    }
    fn throw_register(self) -> u32 {
        match self { Self::BeforeRet | Self::BeforeOwnGuard{..} | Self::AfterGuestCall {..} => u32::MAX,
                     Self::Throw {src} => src }
    }
    fn origin(self, pc: Pc) -> u64 {
        match self { Self::BeforeRet => 0, Self::Throw {..} => pc.to_u64(),
                     Self::BeforeOwnGuard{origin,..}|Self::AfterGuestCall {origin} => origin.to_u64() }
    }
}

#[derive(Debug, Clone)]
pub struct MetalV2ScalarRegion {
    llvm_ir: String,
    artifact_hash: [u8; 32],
    module_hash: [u8; 32],
    bytecode_version: u32,
    function_id: u32,
    resume_pc: Pc,
    expected_defined: BTreeSet<u32>,
    register_count: usize,
    terminal: NativeTerminal,
    /// Exact verified VM register identities of each compiler-emitted
    /// native allocating safepoint's object-token stack spill.
    native_gc_spill_regs:BTreeSet<u32>,
    /// Exact keys written by native helpers; inherited setters/proxies must be
    /// rejected before any guest effect is allowed to run in Metal.
    native_own_write_keys:BTreeSet<u32>,
}
/// A deliberately narrow proof summary for the first real VM guest callback:
/// a verified guest bytecode function that returns one exact i32 constant,
/// with no JS heap, handler, async, constructor or observable side effects.
/// The *call itself* is performed by the actual existing VM, not emulated
/// by the compiler. Future broader guest targets require a rooted call ABI.
fn proven_guest_int_result(f: &crate::vm::bytecode::BytecodeFunction) -> Option<i32> {
    if f.param_count!=0 || f.register_count!=1 || !f.handlers.is_empty() ||
       f.blocks.len()!=1 || !f.markers.is_empty(){return None;}
    let [Instr::Const{dst:0,k},Instr::Ret{val:0}] = f.blocks[0].instrs.as_slice()
        else{return None;};
    match f.constants.get(*k as usize)?.to_value() {
        Value::Int(v)=>Some(v),_=>None,
    }
}

/// The register assignments the certified native guest-call handoff is
/// admitted for.
///
/// This terminal is the ONLY V2 exit that re-enters the JX-VM from *inside*
/// the live native activation (`jx_v2_guest_call` ->
/// `Interpreter::execute_verified_guest_call_from_metal`), and it then hands
/// the whole reconstructed register file back to the VM at the exact
/// `AfterCall` bytecode PC. A hand-built but verifier-legal module may place
/// the closure and the result in any two registers; the handoff is proven
/// only for the assignments it has actually been executed against:
///
///   * `callee != 0` — register 0 of a JX lowered frame is the
///     implicit-receiver slot: `BytecodeLowerer` seeds `register_count` with
///     `param_count.max(1)` and `compile` already refuses any unit with
///     parameters, so every register of an admitted lowered unit is `>= 1`
///     and a closure in `r0` is a shape the producer can never see from real
///     bytecode. Its handoff has therefore never been executed, and the
///     closure-in-`r0` assignment is the one that faulted (SIGSEGV) on
///     2026-12-22. It is unproven and declines.
///   * `dst != callee` — the emitted code loads the callee slot and then
///     stores the result into the result slot. A result written over its own
///     callee register is a distinct, never-executed shape.
///
/// Both conditions are *vacuous for lowered programs* (an admitted unit has no
/// parameters, so all of its registers are `>= 1`; and the lowerer allocates
/// the call result in a fresh register), so this refuses only assignments that
/// never reach the producer from source — zero admission cost, and no change
/// to any existing unit's admission.
///
/// A refusal is always safe: `compile` returns `Err`, so the shared Metal
/// dispatcher answers the same program on the JX-VM, which is the correctness
/// floor. Widening the set requires a committed test that executes the new
/// assignment end to end (see `tests/metal_v2_guestcall.rs`), not an argument.
fn certified_guest_call_assignment(dst:u32,callee:u32)->Result<(),String>{
    if callee==0 {
        return Err("native V2 certified guest call refuses a closure in the reserved \
                    implicit-receiver register r0 (unproven handoff assignment)".into());
    }
    if dst==callee {
        return Err("native V2 certified guest call refuses an in-place result assignment \
                    over its own callee register (unproven handoff assignment)".into());
    }
    Ok(())
}

/// A REAL sync-generator call that parks its guest frame at
/// GenParamBound before ANY body operation. Only this exact closed-world,
/// no-argument, scalar-only yield/return function is admitted. This proves
/// native *caller* suspension ownership, not native generator-body lowering.
fn proven_guest_sync_generator(
    f:&crate::vm::bytecode::BytecodeFunction
)->bool{
    if !crate::vm::ops_async::is_generator_name(&f.name) ||
        crate::vm::ops_async::is_async_name(&f.name) ||
        f.param_count!=0 || f.register_count!=2 ||
        !f.handlers.is_empty() || f.blocks.len()!=1 {
        return false;
    }
    let [
        Instr::GenParamBound,
        Instr::Const{dst:0,k:a},
        Instr::Yield{dst:1,val:0},
        resumed,
        Instr::Ret{val:0},
    ] = f.blocks[0].instrs.as_slice() else {return false;};
    let Some(Value::Int(first))=f.constants.get(*a as usize).map(Constant::to_value) else {
        return false;
    };
    match resumed {
        Instr::Const{dst:0,k:b} =>
            matches!(f.constants.get(*b as usize).map(Constant::to_value),Some(Value::Int(_))),
        // The saved guest register r0 really survives Yield. The compiled
        // resumed segment must LOAD that preserved value, compute it in
        // machine code, and write the exact i32 back. Overflow must decline
        // compilation rather than use LLVM poison or approximate JS Number.
        Instr::Add{dst:0,a:0,b:0} => first.checked_add(first).is_some(),
        _ => false,
    }
}

impl MetalV2ScalarRegion {
    /// Admit ONLY operations whose exact JavaScript meaning is statically
    /// certified for a scalar machine representation. The instruction layout
    /// is genuine verified JX register bytecode, not an independent input AST.
    pub fn compile(module: &BytecodeModule) -> Result<Self, String> {
        if !cfg!(target_arch = "x86_64") {
            return Err("Metal V2 real FP-relative stack producer currently supports x86_64 only".into());
        }
        verify_module(module).map_err(|e| format!("V2 unverified bytecode: {e:?}"))?;
        let function_id = module.entry;
        let bf = module.functions.get(function_id as usize)
            .ok_or("Metal V2 missing entry function")?;
        if bf.param_count != 0 || bf.register_count == 0 ||
            bf.register_count as usize > MAX_NATIVE_SCALARS
        {
            return Err("Metal V2 scalar slice cannot prove parameter frames or dynamic stacks".into());
        }
        let instrs = &bf.blocks[0].instrs;
        if instrs.len() < 2 {
            return Err("Metal V2 scalar slice needs a non-entry native continuation".into());
        }
        let terminal = match instrs.last() {
            Some(Instr::Ret { .. }) if bf.blocks.len()==1 && bf.handlers.is_empty() =>
                NativeTerminal::BeforeRet,
            Some(Instr::Throw { val }) => NativeTerminal::Throw { src: *val },
            _ => return Err("Metal V2 scalar slice supports only Ret or native Throw at the exit".into()),
        };
        let mut defined = vec![None; bf.register_count as usize];
        let mut ops = Vec::new();
        let mut last_guest_call: Option<Pc> = None;
        let mut guard_exit: Option<(Pc,u32,u32)> = None;
        let mut object_count=0u32;
        let mut native_gc_spill_regs=BTreeSet::new();
        let mut native_own_write_keys=BTreeSet::new();
        let mut proven_own_int_props=std::collections::BTreeMap::<(u32,u32),i32>::new();
        for (offset,instr) in instrs[..instrs.len()-1].iter().enumerate() {
            // An effects-observed transfer cannot execute another JS opcode
            // after the completed guest Call; only Ret may follow it.
            if last_guest_call.is_some() {
                return Err("native V2 post-callback instructions lack an exact effect phase".into());
            }
            // An allocation's original spill address is the only certified
            // GC root home. Never overwrite its register (or an object alias)
            // before native->VM transfer; doing so would lose the receiver's
            // object census and permit an unrooted relocation.
            let dst = match *instr {
                Instr::Const{dst,..}|Instr::Add{dst,..}|Instr::Str{dst,..}
                |Instr::NewObject{dst}|Instr::Mov{dst,..}|Instr::StrictEq{dst,..}
                |Instr::SetProp{dst,..}|Instr::GetProp{dst,..}
                |Instr::Closure{dst,..}|Instr::Call{dst,..} => dst,
                _=>return Err("Metal V2 unsupported observable/heap/guest opcode; no fallback after effects".into()),
            };
            if matches!(defined[dst as usize],Some(Scalar::CanonicalObjectToken(_))) {
                return Err("Metal V2 cannot overwrite a live native object root or alias".into());
            }
            match *instr {
                Instr::Const { dst, k } => {
                    let constant = bf.constants.get(k as usize).ok_or("V2 constant pool out of bounds")?;
                    let lit = Scalar::of(constant)?;
                    defined[dst as usize] = Some(lit);
                    ops.push(NativeOp::Const { dst: dst as usize, value: lit });
                }
                Instr::Add { dst, a, b } => {
                    let (Some(Scalar::Int(av)), Some(Scalar::Int(bv))) =
                        (defined[a as usize], defined[b as usize]) else {
                            return Err("Metal V2 Add lacks an exact i32 proof; refuse native lowering".into());
                        };
                    let sum = av.checked_add(bv).ok_or(
                        "Metal V2 Add may widen from Int to Float; decline without speculation"
                    )?;
                    // The result is generated by emitted native ADD, not
                    // materialized from this static admissibility proof.
                    defined[dst as usize] = Some(Scalar::Int(sum));
                    ops.push(NativeOp::CheckedProvenI32Add {
                        dst: dst as usize, a: a as usize, b: b as usize,
                    });
                }
                Instr::Str {dst,k} => {
                    if !matches!(bf.constants.get(k as usize),Some(Constant::Str(_))) {
                        return Err("Metal V2 only admits verified immutable string keys".into());
                    }
                    defined[dst as usize]=Some(Scalar::StaticStringIndex(k));
                    ops.push(NativeOp::Const{dst:dst as usize,value:Scalar::StaticStringIndex(k)});
                }
                Instr::NewObject {dst} => {
                    // Finite, source-order token space: each allocation is
                    // canonical at birth and individually rooted before GC.
                    if object_count as usize >= MAX_NATIVE_OBJECTS {
                        return Err("Metal V2 native object limit exceeded".into());
                    }
                    object_count+=1;
                    defined[dst as usize]=Some(Scalar::CanonicalObjectToken(object_count));
                    ops.push(NativeOp::NewOrdinary{dst:dst as usize});
                    native_gc_spill_regs.insert(dst);
                }
                Instr::Mov{dst,src} => {
                    let Some(value @ Scalar::CanonicalObjectToken(_))=defined[src as usize] else {
                        // Mov is admitted only for a pinned object alias.
                        // All other Mov operations retain their existing VM
                        // fallback policy, avoiding accidental tier expansion.
                        return Err("Metal V2 Mov requires a rooted canonical object alias".into());
                    };
                    defined[dst as usize]=Some(value);
                    ops.push(NativeOp::Move{dst:dst as usize,src:src as usize});
                }
                Instr::StrictEq{dst,a,b} => {
                    let (Some(Scalar::CanonicalObjectToken(ta)),
                         Some(Scalar::CanonicalObjectToken(tb)))=
                        (defined[a as usize],defined[b as usize]) else {
                            return Err("Metal V2 object identity requires two proven canonical receipts".into());
                        };
                    defined[dst as usize]=Some(Scalar::Bool(ta==tb));
                    ops.push(NativeOp::SameObject{dst:dst as usize,a:a as usize,b:b as usize});
                }
                Instr::SetProp {dst,obj,key,val} => {
                    let Some(Scalar::CanonicalObjectToken(token))=defined[obj as usize] else {
                        return Err("Metal V2 SetProp requires a proven canonical ordinary object".into());
                    };
                    let Some(Scalar::StaticStringIndex(k))=defined[key as usize] else {
                        return Err("Metal V2 SetProp key lacks certified string identity".into());
                    };
                    let Some(Scalar::Int(v))=defined[val as usize] else {
                        return Err("Metal V2 SetProp value is not exact i32".into());
                    };
                    let Some(Constant::Str(name))=bf.constants.get(k as usize) else {
                        return Err("Metal V2 own-property key disappeared".into());
                    };
                    if matches!(name.as_str(),"__proto__"|"prototype"|"constructor") {
                        return Err("Metal V2 prototype/constructor property is not side-effect-free".into());
                    }
                    native_own_write_keys.insert(k);
                    proven_own_int_props.insert((token,k),v);
                    defined[dst as usize]=Some(Scalar::Bool(true));
                    ops.push(NativeOp::SetOwnIntProp{dst:dst as usize,obj:obj as usize,key_index:k,val:val as usize});
                }
                Instr::GetProp {dst,obj,key} => {
                    let Some(Scalar::CanonicalObjectToken(token))=defined[obj as usize] else {
                        return Err("Metal V2 GetProp requires a proven canonical ordinary object".into());
                    };
                    let Some(Scalar::StaticStringIndex(k))=defined[key as usize] else {
                        return Err("Metal V2 GetProp key lacks certified own-property identity".into());
                    };
                    let Some(&v)=proven_own_int_props.get(&(token,k)) else {
                        // F39 narrow mid-function deopt: never execute an
                        // unknown GetProp before reconstructing the VM frame.
                        // A real native own-data guard proves the property
                        // absent; the VM will perform the complete observable
                        // [[Get]] (including prototype/accessor traps) once.
                        // An uninitialized newly allocated object or an
                        // exotic key is not a proven private T2 shape. Keep
                        // the existing whole-program VM decline in that case.
                        if !proven_own_int_props.keys().any(|(owner,_)|*owner==token) {
                            return Err("F39 own guard requires an earlier verified T2 property write".into());
                        }
                        let Some(Constant::Str(name))=bf.constants.get(k as usize) else {
                            return Err("F39 own guard requires a string literal".into());
                        };
                        if matches!(name.as_str(),"__proto__"|"prototype"|"constructor") {
                            return Err("F39 own guard refuses exotic property identity".into());
                        }
                        let origin=Pc::new(0,offset as u32);
                        // `key` is the *VM register*. `k` is the constant-pool
                        // index passed to the native property guard helper.
                        // Conflating them resumes at an unauthenticated state.
                        guard_exit=Some((origin,obj,key));
                        ops.push(NativeOp::GuardOwnMissing{obj:obj as usize,key_index:k});
                        break;
                    };
                    defined[dst as usize]=Some(Scalar::Int(v));
                    ops.push(NativeOp::GetOwnIntProp{dst:dst as usize,obj:obj as usize,key_index:k});
                }
                Instr::Closure {dst,fid} => {
                    let target=module.functions.get(fid as usize)
                        .ok_or("native guest target missing")?;
                    if proven_guest_int_result(target).is_none()
                        && !proven_guest_sync_generator(target) {
                        return Err("native guest target lacks a verified scalar-only no-root summary".into());
                    }
                    defined[dst as usize]=Some(Scalar::GuestClosure(fid));
                    ops.push(NativeOp::MakeGuestClosure{dst:dst as usize,fid});
                }
                Instr::Call {dst,callee,ref args} if args.is_empty() => {
                    let Some(Scalar::GuestClosure(fid)) = defined[callee as usize] else {
                        return Err("native call has no proven guest closure".into());
                    };
                    let target=module.functions.get(fid as usize)
                        .ok_or("native call target missing")?;
                    // Target admissibility first: an unprovable callee keeps
                    // its own (more specific) refusal message.
                    let int_result=proven_guest_int_result(target);
                    let sync_generator=proven_guest_sync_generator(target);
                    if int_result.is_none() && !sync_generator {
                        return Err("native guest callback target may allocate, suspend or throw".into());
                    }
                    // The handoff itself is admitted only for an executed
                    // register assignment; anything else declines to the
                    // JX-VM, which answers the same program exactly.
                    certified_guest_call_assignment(dst,callee)?;
                    if let Some(result)=int_result{
                        defined[dst as usize]=Some(Scalar::Int(result));
                        ops.push(NativeOp::GuestCall{dst:dst as usize,callee:callee as usize});
                    }else{
                        // Exactly one suspended generator per native entry,
                        // a semantic strong root, and NO native pointer cast.
                        defined[dst as usize]=Some(Scalar::GuestGeneratorToken(1));
                        ops.push(NativeOp::GuestGeneratorCall{dst:dst as usize,callee:callee as usize});
                    }
                    last_guest_call=Some(Pc::new(0,offset as u32));
                }
                _ => return Err("Metal V2 unsupported observable/heap/guest opcode; no fallback after effects".into()),
            }
        }
        let terminal = if let Some((origin,obj,key))=guard_exit {
            // Only straight-line ordinary returns, no handler or pending
            // completion, can be reconstructed by this bounded producer.
            if !matches!(terminal,NativeTerminal::BeforeRet) || last_guest_call.is_some() {
                return Err("F39 own guard cannot reconcile exceptional/callback state".into());
            }
            NativeTerminal::BeforeOwnGuard{origin,obj,key}
        }else if matches!(terminal,NativeTerminal::BeforeRet) {
            last_guest_call.map(|origin|NativeTerminal::AfterGuestCall{origin})
                .unwrap_or(terminal)
        }else{terminal};
        let terminal_value = match instrs.last().expect("checked above") {
            Instr::Ret { val } | Instr::Throw {val} => *val,
            _=> unreachable!(),
        };
        if guard_exit.is_none() && defined[terminal_value as usize].is_none() {
            return Err("Metal V2 native terminal consumes an undefined VM register".into());
        }
        if object_count as usize != native_gc_spill_regs.len() ||
            (1..=object_count).any(|token| !defined.iter().any(|v|
                matches!(v,Some(Scalar::CanonicalObjectToken(t)) if *t==token)))
        {
            return Err("Metal V2 created ordinary object lacks a proven live native root".into());
        }
        let expected_defined = defined.iter().enumerate()
            .filter_map(|(i,x)| x.is_some().then_some(i as u32)).collect();
        let resume_pc = guard_exit.map(|(pc,_,_)|pc)
            .unwrap_or_else(||Pc::new(0,(instrs.len()-1) as u32));
        let bytecode_hash = verified_bytecode_hash(module);
        let ir = emit_real_v2_scalar_llvm(
            &ops, &defined, bytecode_hash, module.version, function_id, resume_pc, terminal,
        );
        let artifact_hash = *blake3::hash(ir.as_bytes()).as_bytes();
        Ok(Self {
            llvm_ir:ir,artifact_hash,module_hash:bytecode_hash,
            bytecode_version:module.version,function_id,resume_pc,
            expected_defined,register_count:defined.len(),terminal,native_gc_spill_regs,
            native_own_write_keys,
        })
    }

    /// F38 admission guard for native property writes. The compiler proves
    /// only a newly created ordinary object and an exact string key: it does
    /// NOT prove that Object.prototype remains free of inherited setters,
    /// inherited non-writable data, or exotic proxy behaviour. Such a write
    /// could invoke guest effects before a later guard failure, making VM
    /// replay incorrect. Refuse the entire native entry before guest effects.
    ///
    /// This runs again in the direct run path, not only in tier dispatch,
    /// so a caller cannot bypass the guard by constructing a region itself.
    pub fn preflight_vm(
        &self, module:&BytecodeModule, vm:&mut Interpreter
    ) -> Result<(),String> {
        if module.version!=self.bytecode_version ||
           self.module_hash!=verified_bytecode_hash(module) {
            return Err("F38 native property preflight module identity changed".into());
        }
        let bf=module.functions.get(self.function_id as usize)
            .ok_or("F38 native property preflight missing entry")?;
        // Never CREATE Object.prototype here. The VM's root census runs
        // before native entry; manufacturing an intrinsic in preflight would
        // make an otherwise empty VM look root-bearing and reject all native
        // allocations. The default not-yet-materialized prototype has a
        // fixed, known built-in method set. An already materialized one must
        // be inspected without executing property access or Proxy traps.
        let existing_proto=vm.builtin_protos.get("ObjectPrototype").copied();
        for k in &self.native_own_write_keys {
            let Some(Constant::Str(key))=bf.constants.get(*k as usize) else {
                return Err("F38 native property preflight lost static key".into());
            };
            if existing_proto.is_none() {
                if matches!(key.as_str(),
                    "constructor" | "toString" | "toLocaleString" | "valueOf" |
                    "hasOwnProperty" | "isPrototypeOf" | "propertyIsEnumerable" |
                    "__defineGetter__" | "__defineSetter__" |
                    "__lookupGetter__" | "__lookupSetter__" | "__proto__"
                ) {
                    return Err("F38 native property preflight inherited builtin key".into());
                }
                continue;
            }
            let getter=format!("«get»{key}");
            let setter=format!("«set»{key}");
            let mut current=existing_proto;
            let mut hops=0usize;
            while let Some(object)=current {
                if hops>=64 {
                    return Err("F38 native property preflight unbounded prototype chain".into());
                }
                let h=vm.heap.get(object);
                let shape=vm.heap.get_shape(h.shape_id)
                    .ok_or("F38 native property preflight invalid prototype shape")?;
                // Shape transitions on ordinary objects are named `shape+key`.
                // Test for the inherited own key BEFORE classifying that shape
                // as unsupported, so inherited setters/data cannot enter
                // native code even when the shape has transitioned.
                if shape.field_names.iter().any(|name|
                    name==key || name==&getter || name==&setter)
                {
                    return Err("F38 native property preflight inherited data/accessor key".into());
                }
                // Fail closed for *all* transitioned or exotic shapes until
                // complete prototype/descriptor semantics are established.
                if shape.name!="Object" {
                    return Err("F38 native property preflight exotic prototype or Proxy".into());
                }
                current=crate::runtime::object::proto_of(h);
                hops+=1;
            }
        }
        // Root inventory, like prototype shape, is an entry-time fact.
        // Do this as a preflight probe and release every issued receipt
        // before the normal execution scope creates its own root set. It
        // also lets the dispatcher choose VM-only for nonempty JS heaps
        // without misclassifying a safe pre-entry refusal as a side exit.
        let roots=vm.pin_all_roots_before_native()?;
        let has_roots=!roots.semantic_receipts(&vm.heap)?.is_empty()
            || !roots.physical_receipts().is_empty();
        roots.release(&mut vm.heap)?;
        if has_roots {
            return Err("F38 native entry requires empty preexisting VM root state".into());
        }
        Ok(())
    }

    /// Hash of the *verified, installed LLVM module input*. The JIT engine
    /// below is built from these exact bytes. This is not yet a full AOT/ELF
    /// code-signing and code-reclamation contract.
    pub fn installed_artifact_hash(&self) -> [u8;32] { self.artifact_hash }
    pub fn llvm_ir(&self) -> &str { &self.llvm_ir }

    /// Actual executable Metal -> VM transfer. The function is resolved from
    /// LLVM's native execution engine, the runtime callback is mapped to the
    /// already-installed JX-VM receiver, and every output register is read
    /// while the *native* activation is still on its stack.
    pub fn run_and_resume(&self, module: &BytecodeModule, vm: &mut Interpreter) -> Result<Value,String> {
        self.run_with_native_gc_stress(module,vm,false)
    }

    /// Explicit forced native nursery relocation at an emitted object
    /// allocation safepoint. Used by the real moving-GC acceptance test.
    /// Does not slow normal compiled entries with unconditional collections.
    pub fn run_and_resume_with_forced_native_gc(
        &self,module:&BytecodeModule,vm:&mut Interpreter
    )->Result<Value,String>{
        self.run_with_native_gc_stress(module,vm,true)
    }

    fn run_with_native_gc_stress(
        &self,module:&BytecodeModule,vm:&mut Interpreter,force_native_gc:bool
    ) -> Result<Value,String> {
        if self.module_hash != verified_bytecode_hash(module) ||
            module.version != self.bytecode_version || self.function_id != module.entry
        {
            return Err("Metal V2 installed module identity changed".into());
        }
        if !vm.frames.is_empty() || vm.global_env.is_some() || !vm.realms.is_empty() {
            return Err("Metal V2 scalar entry cannot copy live or foreign VM activations".into());
        }
        // A property helper must not discover an inherited setter/Proxy
        // only after native allocation or an already executed guest write.
        // In that situation the dispatcher can safely select JX-VM BEFORE
        // native entry; direct native callers fail without disabling replay.
        self.preflight_vm(module,vm)?;
        // Same root census as the existing moving VM collector. A scalar
        // producer does not yet own a GC stackmap for any JS object, so
        // *refuse* every object-bearing entry before calling machine code.
        let roots = vm.pin_all_roots_before_native()?;
        if !roots.semantic_receipts(&vm.heap)?.is_empty() ||
            !roots.physical_receipts().is_empty()
        {
            roots.release(&mut vm.heap)?;
            return Err("Metal V2 scalar compiled entry rejects live JavaScript references".into());
        }
        roots.validate(&mut vm.heap)?;
        Target::initialize_native(&InitializationConfig::default())
            .map_err(|s| format!("cannot initialize LLVM native target: {s}"))?;
        let llvm_ctx = Context::create();
        let buf = MemoryBuffer::create_from_memory_range_copy(self.llvm_ir.as_bytes(),"jx_metal_v2");
        let llvm_module = llvm_ctx.create_module_from_ir(buf)
            .map_err(|e| format!("LLVM V2 parser rejected emitted module: {e}"))?;
        llvm_module.verify()
            .map_err(|e| format!("LLVM V2 verifier rejected emitted module: {e}"))?;
        let native_sink = llvm_module.get_function("jx_v2_runtime_transfer")
            .ok_or("Metal V2 emitted runtime sink missing")?;
        let engine = llvm_module.create_jit_execution_engine(OptimizationLevel::None)
            .map_err(|e| format!("Metal V2 executable JIT failed: {e}"))?;
        engine.add_global_mapping(&native_sink, jx_v2_runtime_transfer as usize);
        let guest_sink=llvm_module.get_function("jx_v2_guest_call")
            .ok_or("Metal V2 emitted guest callback stub missing")?;
        engine.add_global_mapping(&guest_sink,jx_v2_guest_call as usize);
        for (name,callback) in [
            ("jx_v2_guest_generator_call",jx_v2_guest_generator_call as usize),
            ("jx_v2_allocate_ordinary",jx_v2_allocate_ordinary as usize),
            ("jx_v2_set_own_int_prop",jx_v2_set_own_int_prop as usize),
            ("jx_v2_get_own_int_prop",jx_v2_get_own_int_prop as usize),
            ("jx_v2_guard_own_missing",jx_v2_guard_own_missing as usize),
            ("jx_v2_native_gc_poll",jx_v2_native_gc_poll as usize),
        ] {
            let declaration=llvm_module.get_function(name)
                .ok_or_else(||format!("Metal V2 emitted native object stub {name} missing"))?;
            engine.add_global_mapping(&declaration,callback);
        }
        type NativeEntry = unsafe extern "C" fn(*mut c_void)->i32;
        let entry = unsafe { engine.get_function::<NativeEntry>("jx_metal_v2_entry") }
            .map_err(|e| format!("Metal V2 native entry unresolved: {e}"))?;
        let mut ctx = MetalV2RuntimeContext {
            vm, module, region: self,
            callback_count: 0,guest_callback_count:0,
            owned_objects:Vec::new(),owned_generator_roots:Vec::new(),
            ordinary_root_submitted:false,native_stack_roots:Vec::new(),
            force_native_gc,native_gc_moves:0,operation_failure:None,
            guard_miss_verified:false,
            result: Err("compiled Metal never called runtime V2 receiver".into()),
        };
        // Mark native execution observed *before the first machine
        // instruction*. Even a bad/absent callback cannot authorize replay.
        ctx.vm.forbid_native_replay_after_entry();
        let status = unsafe { entry.call((&mut ctx as *mut MetalV2RuntimeContext).cast()) };
        let expected_guest=if matches!(self.terminal,NativeTerminal::AfterGuestCall{..}){1}else{0};
        let result = if status == 1 && ctx.callback_count == 1 &&
                        ctx.guest_callback_count == expected_guest {
            ctx.result
        } else if status == 0 && ctx.callback_count == 1 {
            match ctx.result {
                Err(cause) => Err(format!("Metal V2 native receiver rejected the executed state: {cause}")),
                Ok(()) => Err(format!("Metal V2 native status=0 despite an accepted callback; guest calls={}",ctx.guest_callback_count)),
            }
        } else {
            Err(format!("Metal V2 native transfer failed: status={status}, calls={}, guest calls={}",ctx.callback_count,ctx.guest_callback_count))
        };
        let mut all_released=true;
        for owned in ctx.owned_objects.drain(..) {
            // The receiver explicitly consumes semantic receipts on
            // successful installation AND on receiver preflight failure.
            // Any earlier failure leaves the producer responsible.
            if !ctx.ordinary_root_submitted {
                all_released &= ctx.vm.heap.release_root(owned.canonical);
            }
            all_released &= ctx.vm.heap.native_physical_heap_mut()
                .is_some_and(|native|native.release_native_handle(owned.physical));
        }
        for generator_root in ctx.owned_generator_roots.drain(..) {
            if !ctx.ordinary_root_submitted {
                all_released &= ctx.vm.heap.release_root(generator_root);
            }
        }
        let clean = roots.release(&mut ctx.vm.heap);
        clean?;
        if !all_released {
            return Err("Metal V2 failed to release an owned semantic/physical receipt".into());
        }
        result?;
        if force_native_gc && ctx.native_gc_moves==0 {
            return Err("Metal V2 stress poll did not actually relocate a rooted object".into());
        }
        ctx.vm.resume_installed_native_vm_exit()
    }
}

/// Machine layout of each real spill, C/LLVM ABI fixed and independently
/// checked at the FFI edge. Values are NOT constructed in the Rust caller.
fn emit_real_v2_scalar_llvm(
    ops: &[NativeOp], regs: &[Option<Scalar>], hash: [u8;32],
    version:u32, function:u32, pc:Pc,terminal:NativeTerminal,
) -> String {
    let hash_vals = hash.iter().map(|b|format!("i8 {b}")).collect::<Vec<_>>().join(", ");
    let n=regs.len();
    let mut ir=format!(
        r#"; JX-Metal V2 executable scalar producer; not C4 metadata
target triple = "x86_64-pc-linux-gnu"
%JxV2Slot = type {{ i32, i32, i64, ptr }}
@jx_v2_bytecode_hash = private constant [32 x i8] [{hash_vals}], align 1
declare ptr @llvm.frameaddress(i32 immarg)
declare i64 @jx_v2_guest_call(ptr, i32)
declare i64 @jx_v2_guest_generator_call(ptr, i32)
declare i64 @jx_v2_allocate_ordinary(ptr)
declare i64 @jx_v2_set_own_int_prop(ptr, i64, i32, i64)
declare i64 @jx_v2_get_own_int_prop(ptr, i64, i32)
declare i32 @jx_v2_guard_own_missing(ptr, i64, i32)
declare i32 @jx_v2_native_gc_poll(ptr, ptr, ptr, i32, i64)
declare i32 @jx_v2_runtime_transfer(ptr, i32, i32, ptr, i32, i32, i64, i32, i64, i32, ptr, ptr, i32)
define i32 @jx_metal_v2_entry(ptr %hostctx) #0 {{
entry:
"#);
    for r in 0..n {
        ir+=&format!("  %s{r} = alloca i64, align 8\n  store volatile i64 0, ptr %s{r}, align 8\n");
    }
    let mut serial=0usize;
    for op in ops {
        match *op {
            NativeOp::Const {dst,value} => {
                let (_,bits)=value.tagged_bits();
                ir+=&format!("  store volatile i64 {bits}, ptr %s{dst}, align 8\n");
            }
            NativeOp::CheckedProvenI32Add {dst,a,b} => {
                ir+=&format!(
                    "  %v{serial}a = load volatile i64, ptr %s{a}, align 8\n  %v{serial}b = load volatile i64, ptr %s{b}, align 8\n  %v{serial}ai = trunc i64 %v{serial}a to i32\n  %v{serial}bi = trunc i64 %v{serial}b to i32\n  %v{serial}sum = add nsw i32 %v{serial}ai, %v{serial}bi\n  %v{serial}wide = sext i32 %v{serial}sum to i64\n  store volatile i64 %v{serial}wide, ptr %s{dst}, align 8\n");
                serial+=1;
            }
            NativeOp::MakeGuestClosure{dst,fid}=>{
                ir+=&format!("  store volatile i64 {fid}, ptr %s{dst}, align 8\n");
            }
            NativeOp::GuestCall{dst,callee}=>{
                ir+=&format!(
                    "  %callee{serial}raw = load volatile i64, ptr %s{callee}, align 8\n  %callee{serial}fid = trunc i64 %callee{serial}raw to i32\n  %guest{serial}result = call i64 @jx_v2_guest_call(ptr %hostctx, i32 %callee{serial}fid)\n  store volatile i64 %guest{serial}result, ptr %s{dst}, align 8\n");
                serial+=1;
            }
            NativeOp::GuestGeneratorCall{dst,callee}=>{
                ir+=&format!(
                    "  %gencallee{serial}raw = load volatile i64, ptr %s{callee}, align 8\n  %gencallee{serial}fid = trunc i64 %gencallee{serial}raw to i32\n  %gencall{serial}result = call i64 @jx_v2_guest_generator_call(ptr %hostctx, i32 %gencallee{serial}fid)\n  store volatile i64 %gencall{serial}result, ptr %s{dst}, align 8\n");
                serial+=1;
            }
            NativeOp::Move{dst,src}=>{
                ir+=&format!(
                    "  %move{serial} = load volatile i64, ptr %s{src}, align 8\n  store volatile i64 %move{serial}, ptr %s{dst}, align 8\n");
                serial+=1;
            }
            NativeOp::SameObject{dst,a,b}=>{
                ir+=&format!(
                    "  %same{serial}a = load volatile i64, ptr %s{a}, align 8\n  %same{serial}b = load volatile i64, ptr %s{b}, align 8\n  %same{serial} = icmp eq i64 %same{serial}a, %same{serial}b\n  %same{serial}wide = zext i1 %same{serial} to i64\n  store volatile i64 %same{serial}wide, ptr %s{dst}, align 8\n");
                serial+=1;
            }
            NativeOp::NewOrdinary{dst}=>{
                ir+=&format!(
                    "  %obj{serial}token = call i64 @jx_v2_allocate_ordinary(ptr %hostctx)\n  store volatile i64 %obj{serial}token, ptr %s{dst}, align 8\n  %fp_poll{serial} = call ptr @llvm.frameaddress(i32 0)\n  %gc{serial}ok = call i32 @jx_v2_native_gc_poll(ptr %hostctx, ptr %fp_poll{serial}, ptr %s{dst}, i32 {dst}, i64 %obj{serial}token)\n");
                serial+=1;
            }
            NativeOp::SetOwnIntProp{dst,obj,key_index,val}=>{
                ir+=&format!(
                    "  %ot{serial} = load volatile i64, ptr %s{obj}, align 8\n  %ov{serial} = load volatile i64, ptr %s{val}, align 8\n  %set{serial} = call i64 @jx_v2_set_own_int_prop(ptr %hostctx, i64 %ot{serial}, i32 {key_index}, i64 %ov{serial})\n  store volatile i64 %set{serial}, ptr %s{dst}, align 8\n");
                serial+=1;
            }
            NativeOp::GetOwnIntProp{dst,obj,key_index}=>{
                ir+=&format!(
                    "  %ot{serial} = load volatile i64, ptr %s{obj}, align 8\n  %got{serial} = call i64 @jx_v2_get_own_int_prop(ptr %hostctx, i64 %ot{serial}, i32 {key_index})\n  store volatile i64 %got{serial}, ptr %s{dst}, align 8\n");
                serial+=1;
            }
            NativeOp::GuardOwnMissing{obj,key_index}=>{
                ir+=&format!(
                    "  %guard{serial}token = load volatile i64, ptr %s{obj}, align 8\n  %guard{serial}miss = call i32 @jx_v2_guard_own_missing(ptr %hostctx, i64 %guard{serial}token, i32 {key_index})\n");
                serial+=1;
            }
        }
    }
    ir+=&format!("  %snap = alloca [{n} x %JxV2Slot], align 8\n");
    for (r,reg) in regs.iter().enumerate() {
        let (tag,_) = reg.unwrap_or(Scalar::Undefined).tagged_bits();
        ir+=&format!(
            "  %w{r} = getelementptr inbounds [{n} x %JxV2Slot], ptr %snap, i32 0, i32 {r}\n  %wr{r} = getelementptr inbounds %JxV2Slot, ptr %w{r}, i32 0, i32 0\n  store i32 {r}, ptr %wr{r}, align 4\n  %wt{r} = getelementptr inbounds %JxV2Slot, ptr %w{r}, i32 0, i32 1\n  store i32 {tag}, ptr %wt{r}, align 4\n  %bits{r} = load volatile i64, ptr %s{r}, align 8\n  %wb{r} = getelementptr inbounds %JxV2Slot, ptr %w{r}, i32 0, i32 2\n  store i64 %bits{r}, ptr %wb{r}, align 8\n  %wp{r} = getelementptr inbounds %JxV2Slot, ptr %w{r}, i32 0, i32 3\n  store ptr %s{r}, ptr %wp{r}, align 8\n");
    }
    ir+=&format!(
        "  %fp = call ptr @llvm.frameaddress(i32 0)\n  %wstart = getelementptr inbounds [{n} x %JxV2Slot], ptr %snap, i32 0, i32 0\n  %accepted = call i32 @jx_v2_runtime_transfer(ptr %hostctx, i32 {}, i32 {}, ptr @jx_v2_bytecode_hash, i32 {}, i32 {}, i64 {}, i32 {}, i64 {}, i32 {}, ptr %fp, ptr %wstart, i32 {})\n  ret i32 %accepted\n}}\nattributes #0 = {{ noinline optnone \"frame-pointer\"=\"all\" }}\n",
        NATIVE_V2_MACHINE_MAGIC,NATIVE_V2_ABI_VERSION,version,function,pc.to_u64(),terminal.machine_phase(),terminal.origin(pc),terminal.throw_register(),n,
    );
    ir
}

#[derive(Debug,Clone,Copy)]
struct NativeOwnedOrdinary {
    canonical: CanonicalRoot,
    physical: GcHandle,
}

/// Verified final-layout witness captured from an ACTUAL LLVM JIT stack
/// frame at the moving-GC poll. Token is an opaque CanonicalRoot receipt
/// index, not a raw movable ObjectHeader pointer. Derived-pointer values
/// have no admitted tag and MUST fail V2 codegen before this point.
#[derive(Debug,Clone,Copy)]
struct NativeV2StackRootWitness {
    vm_reg:u32,
    fp_offset:i32,
    token:u64,
    canonical:CanonicalRoot,
    physical:GcHandle,
}
struct MetalV2RuntimeContext<'a> {
    vm: &'a mut Interpreter,
    module: &'a BytecodeModule,
    region: &'a MetalV2ScalarRegion,
    callback_count: u32,
    guest_callback_count: u32,
    owned_objects: Vec<NativeOwnedOrdinary>,
    owned_generator_roots:Vec<CanonicalRoot>,
    native_stack_roots:Vec<NativeV2StackRootWitness>,
    /// True only when the *existing* VM receiver has taken the full
    /// semantic root receipt set (on accepted OR rejected preflight).
    ordinary_root_submitted: bool,
    force_native_gc: bool,
    native_gc_moves: usize,
    operation_failure: Option<String>,
    /// Set only by the executed own-property guard before the native exit.
    guard_miss_verified: bool,
    result: Result<(), String>,
}

/// A compiled object register holds a one-based opaque receipt index,
/// NOT a semantic ObjectRef, physical pointer or GC handle. CanonicalRoot
/// is independently strong and resolves a potentially relocated object.
fn resolve_native_owned_object(
    ctx:&MetalV2RuntimeContext<'_>, token:u64
)->Result<ObjectRef,String>{
    let index=token.checked_sub(1)
        .and_then(|n|usize::try_from(n).ok())
        .ok_or("Metal V2 object token zero or out of bounds")?;
    let owner=ctx.owned_objects.get(index)
        .ok_or("Metal V2 machine object token has no owned root receipt")?;
    ctx.vm.heap.resolve_root(owner.canonical)
        .ok_or_else(||"Metal V2 object token points to a stale canonical root".into())
}
fn failed_native_operation(ctx:&mut MetalV2RuntimeContext<'_>, reason:String)->u64{
    if ctx.operation_failure.is_none(){ctx.operation_failure=Some(reason);}
    u64::MAX
}

/// True compiled native-call allocation using the *existing* physically
/// migrated VM ordinary-object GcHeap. Root both independently checked
/// lifetimes before returning the one-based machine token.
extern "C" fn jx_v2_allocate_ordinary(ctx:*mut c_void)->u64{
    catch_unwind(AssertUnwindSafe(||{
        if ctx.is_null(){return u64::MAX;}
        let ctx=unsafe{&mut *(ctx as *mut MetalV2RuntimeContext<'_>)};
        if ctx.operation_failure.is_some() || ctx.owned_objects.len()>=MAX_NATIVE_OBJECTS {
            return failed_native_operation(ctx,
                "Metal V2 bounded canonical allocation ownership contract failed".into());
        }
        let value=match ctx.vm.vm_new_object(){
            Ok(Value::Object(obj))=>obj,
            Ok(_)=>return failed_native_operation(ctx,
                "Metal V2 ordinary allocation did not create a canonical object".into()),
            Err(reason)=>return failed_native_operation(ctx,reason),
        };
        let Some(canonical)=ctx.vm.heap.pin_root(value) else {
            return failed_native_operation(ctx,
                "Metal V2 native allocation could not pin semantic root".into());
        };
        let Some(physical)=ctx.vm.heap.pin_physical_from_canonical_root(canonical) else {
            let _=ctx.vm.heap.release_root(canonical);
            return failed_native_operation(ctx,
                "Metal V2 native ordinary object has no physical GcHandle".into());
        };
        ctx.owned_objects.push(NativeOwnedOrdinary{canonical,physical});
        ctx.owned_objects.len() as u64
    })).unwrap_or(u64::MAX)
}

/// Explicit native compiled safepoint. Only the test stress option forces
/// native nursery relocation; normal production gets a checked no-op.
/// Canonical+physical roots were issued *before* this safepoint.
extern "C" fn jx_v2_native_gc_poll(
    ctx:*mut c_void, frame_ptr:*const u8, machine_spill:*const u64,
    vm_reg:u32, token:u64,
)->i32{
    catch_unwind(AssertUnwindSafe(||{
        if ctx.is_null(){return 0;}
        let ctx=unsafe{&mut *(ctx as *mut MetalV2RuntimeContext<'_>)};
        if resolve_native_owned_object(ctx,token).is_err() || ctx.operation_failure.is_some(){
            ctx.operation_failure.get_or_insert("Metal V2 safepoint has no live canonical object".into());
            return 0;
        }
        // C4 static register classes and guessed VReg locations are NEVER
        // accepted here. The native LLVM activation passed actual FP and
        // actual allocated spill address, both inside the running frame.
        if frame_ptr.is_null() || machine_spill.is_null() ||
            (vm_reg as usize)>=ctx.region.register_count ||
            !ctx.region.native_gc_spill_regs.contains(&vm_reg)
        {
            ctx.operation_failure.get_or_insert("Metal V2 safepoint lacks verifiable final machine location".into());
            return 0;
        }
        let delta=(machine_spill as usize as i64)
            .checked_sub(frame_ptr as usize as i64);
        let Some(off)=delta.and_then(|d|i32::try_from(d).ok()) else {
            ctx.operation_failure.get_or_insert("Metal V2 machine root offset overflows frame ABI".into());
            return 0;
        };
        if off >= 0 || (off as i64) < -MAX_NATIVE_FRAME_SPAN || off%8!=0 ||
            unsafe {machine_spill.read_volatile()} != token {
            ctx.operation_failure.get_or_insert("Metal V2 safepoint live stack spill/token mismatch".into());
            return 0;
        }
        let owned=ctx.owned_objects[(token-1) as usize];
        let current=ctx.vm.heap.pin_physical_from_canonical_root(owned.canonical);
        let Some(check)=current else {
            ctx.operation_failure.get_or_insert("Metal V2 safepoint has no physical canonical root".into());
            return 0;
        };
        let identical = if let Some(native)=ctx.vm.heap.native_physical_heap_mut() {
            let lhs=native.resolve_native_handle(check);
            let rhs=native.resolve_native_handle(owned.physical);
            let same=lhs.is_some() && lhs==rhs;
            let released=native.release_native_handle(check);
            same && released
        } else { false };
        if !identical {
            ctx.operation_failure.get_or_insert("Metal V2 safepoint canonical/physical object identity mismatch".into());
            return 0;
        }
        ctx.native_stack_roots.push(NativeV2StackRootWitness {
            vm_reg,fp_offset:off,token,canonical:owned.canonical,physical:owned.physical,
        });
        if !ctx.force_native_gc{return 1;}
        // The native collector's fixed-shape payload masks intentionally
        // do NOT scan Rust Vec<Value>. Before the native copy, conservatively
        // pin every physically migrated object reachable via the VM's OWN
        // complete semantic mark graph (fields, proto, descriptors, async,
        // generators, modules, canonical roots). No second JS heap is made.
        let pins=match ctx.vm.pin_native_gc_graph_for_safepoint(&[owned.canonical]){
            Ok(handles)=>handles,
            Err(reason)=>{
                ctx.operation_failure.get_or_insert(reason);
                return 0;
            }
        };
        let relocation = if let Some(native)=ctx.vm.heap.native_physical_heap_mut() {
            if let Some(before)=native.resolve_native_handle(owned.physical) {
                native.collect_nursery();
                native.resolve_native_handle(owned.physical)
                    .map(|after|before!=after)
            } else {None}
        } else {None};
        // Even after the nursery moves, all independent root receipts
        // resolve by generation-checked GcHandle. Every temporary graph
        // alias is released; native owner receipts survive until handoff.
        let mut released=true;
        for pin in pins {
            released &= ctx.vm.heap.native_physical_heap_mut()
                .is_some_and(|native|native.release_native_handle(pin));
        }
        if !released {
            ctx.operation_failure.get_or_insert("Metal V2 native graph pins did not all release".into());
            return 0;
        }
        if relocation != Some(true) {
            ctx.operation_failure.get_or_insert(
                "Metal V2 native moving collection failed to relocate the rooted ordinary object".into());
            return 0;
        }
        ctx.native_gc_moves+=1;
        1
    })).unwrap_or(0)
}

fn checked_string_key(ctx:&MetalV2RuntimeContext<'_>,k:u32)->Result<String,String>{
    match ctx.module.functions.get(ctx.region.function_id as usize)
        .and_then(|f|f.constants.get(k as usize)){
        Some(Constant::Str(value)) if !matches!(value.as_str(),"__proto__"|"prototype"|"constructor")
            =>Ok(value.clone()),
        _=>Err("Metal V2 property key violates the compiled own-property proof".into()),
    }
}
/// Compiled machine instructions invoke the existing canonical property
/// algorithm; they never invent or mirror a second JavaScript heap.
extern "C" fn jx_v2_set_own_int_prop(
    ctx:*mut c_void, token:u64,k:u32,bits:u64
)->u64 {
    catch_unwind(AssertUnwindSafe(||{
        if ctx.is_null(){return u64::MAX;}
        let ctx=unsafe{&mut *(ctx as *mut MetalV2RuntimeContext<'_>)};
        if ctx.operation_failure.is_some(){return u64::MAX;}
        let (obj,key) = match (resolve_native_owned_object(ctx,token),checked_string_key(ctx,k)){
            (Ok(obj),Ok(key))=>(obj,key),
            (Err(e),_)|(_,Err(e))=>return failed_native_operation(ctx,e),
        };
        let value=bits as i64;
        if value < i32::MIN as i64 || value > i32::MAX as i64 {
            return failed_native_operation(ctx,"Metal V2 property input widened beyond proven i32".into());
        }
        match ctx.vm.vm_set_prop(Value::Object(obj),Value::String(key.into()),Value::Int(value as i32)){
            Ok(true)=>1,
            Ok(false)=>failed_native_operation(ctx,"Metal V2 own property did not write".into()),
            Err(reason)=>failed_native_operation(ctx,reason),
        }
    })).unwrap_or(u64::MAX)
}
extern "C" fn jx_v2_get_own_int_prop(ctx:*mut c_void,token:u64,k:u32)->u64{
    catch_unwind(AssertUnwindSafe(||{
        if ctx.is_null(){return u64::MAX;}
        let ctx=unsafe{&mut *(ctx as *mut MetalV2RuntimeContext<'_>)};
        if ctx.operation_failure.is_some(){return u64::MAX;}
        let (obj,key) = match (resolve_native_owned_object(ctx,token),checked_string_key(ctx,k)){
            (Ok(obj),Ok(key))=>(obj,key),
            (Err(e),_)|(_,Err(e))=>return failed_native_operation(ctx,e),
        };
        match ctx.vm.vm_get_prop(Value::Object(obj),Value::String(key.into())){
            Ok(Value::Int(value))=>(value as i64) as u64,
            Ok(other)=>failed_native_operation(ctx,
                format!("Metal V2 own-property value is not a proven Int: {other:?}")),
            Err(reason)=>failed_native_operation(ctx,reason),
        }
    })).unwrap_or(u64::MAX)
}

/// F39 bounded native guard. This inspects a newly allocated ordinary
/// object's OWN shape only; never invoke [[Get]] or any getter here. The
/// actual JavaScript read is resumed by the VM at its exact source PC.
extern "C" fn jx_v2_guard_own_missing(ctx:*mut c_void,token:u64,k:u32)->i32 {
    catch_unwind(AssertUnwindSafe(||{
        if ctx.is_null(){return 0;}
        let ctx=unsafe{&mut *(ctx as *mut MetalV2RuntimeContext<'_>)};
        if ctx.operation_failure.is_some() || ctx.guard_miss_verified {
            return 0;
        }
        let (obj,key)=match (resolve_native_owned_object(ctx,token),checked_string_key(ctx,k)) {
            (Ok(obj),Ok(key))=>(obj,key),
            (Err(e),_)|(_,Err(e))=>{
                ctx.operation_failure.get_or_insert(e);return 0;
            }
        };
        let shape_id=ctx.vm.heap.get(obj).shape_id;
        let Some(shape)=ctx.vm.heap.get_shape(shape_id) else {
            ctx.operation_failure.get_or_insert("F39 native guard lost semantic shape".into());
            return 0;
        };
        if shape.field_names.iter().any(|field|field==&key) {
            ctx.operation_failure.get_or_insert("F39 unexpected native own-property guard hit".into());
            return 0;
        }
        // This is a runtime-observed miss, not a compile-time prediction.
        ctx.guard_miss_verified=true;
        1
    })).unwrap_or(0)
}

/// JIT-emitted CALL transfers from compiled Metal into the existing
/// register VM's guest-function dispatch. The callback function is verified
/// by `proven_guest_int_result` and creates no object roots. On a bad result
/// fail closed; never fabricate a successful callback or replay a call.
extern "C" fn jx_v2_guest_call(ctx:*mut c_void, fid:u32)->u64 {
    catch_unwind(AssertUnwindSafe(||{
        if ctx.is_null(){return i64::MIN as u64;}
        let ctx=unsafe{&mut *(ctx as *mut MetalV2RuntimeContext<'_>)};
        ctx.guest_callback_count+=1;
        if ctx.guest_callback_count!=1 {
            ctx.operation_failure=Some("native Metal guest callback executed more than once".into());
            ctx.result=Err("native Metal guest callback executed more than once".into());
            return i64::MIN as u64;
        }
        if ctx.module.functions.get(fid as usize)
            .and_then(proven_guest_int_result).is_none()
        {
            ctx.operation_failure=Some("native guest callback function does not match certified code".into());
            ctx.result=Err("native guest callback function does not match certified code".into());
            return i64::MIN as u64;
        }
        match ctx.vm.execute_verified_guest_call_from_metal(ctx.module,fid){
            Ok(Value::Int(v))=>(v as i64) as u64,
            Ok(other)=>{
                ctx.operation_failure=Some(format!("native guest callback returned unproven value {other:?}"));
                ctx.result=Err(format!("native guest callback returned unproven value {other:?}"));
                i64::MIN as u64
            }
            Err(reason)=>{
                ctx.operation_failure=Some(reason.clone());
                ctx.result=Err(reason);
                i64::MIN as u64
            }
        }
    })).unwrap_or(i64::MIN as u64)
}

/// The *compiled caller* starts an actual suspended guest sync-Generator
/// through JX-VM's own generator entry. No body bytecode is replayed; the
/// generator's frame parks at GenParamBound and remains in suspended_gens.
/// This is NOT a compiled generator body (that separate F milestone needs
/// native frame re-entry).
extern "C" fn jx_v2_guest_generator_call(ctx:*mut c_void,fid:u32)->u64 {
    catch_unwind(AssertUnwindSafe(||{
        if ctx.is_null(){return u64::MAX;}
        let ctx=unsafe{&mut *(ctx as *mut MetalV2RuntimeContext<'_>)};
        ctx.guest_callback_count+=1;
        if ctx.guest_callback_count!=1 || !ctx.owned_generator_roots.is_empty() ||
            !ctx.module.functions.get(fid as usize).is_some_and(proven_guest_sync_generator)
        {
            return failed_native_operation(ctx,
                "Metal V2 compiled generator call did not match the verified one-shot target".into());
        }
        match ctx.vm.execute_verified_guest_call_from_metal(ctx.module,fid) {
            Ok(Value::Object(obj)) if ctx.vm.suspended_gens.contains_key(&obj.0) =>{
                let Some(root)=ctx.vm.heap.pin_root(obj) else {
                    return failed_native_operation(ctx,
                        "Metal V2 real generator suspension returned unpinnable JS object".into());
                };
                ctx.owned_generator_roots.push(root);
                ctx.owned_generator_roots.len() as u64
            }
            Ok(other)=>failed_native_operation(ctx,
                format!("Metal V2 guest generator did not really suspend: {other:?}")),
            Err(reason)=>failed_native_operation(ctx,reason),
        }
    })).unwrap_or(u64::MAX)
}

/// This symbol is called by genuinely compiled native instructions.
/// The callback must consume the spill slots *while their stack frame
/// exists*. This is the runtime handoff to the existing JX-VM receiver.
extern "C" fn jx_v2_runtime_transfer(
    ctx:*mut c_void, magic:u32, version:u32, hash:*const u8,
    bytecode_version:u32, function_id:u32, pc:u64, phase:u32,
    origin_pc:u64, throw_reg:u32, frame_ptr:*const u8, slots:*const MetalV2MachineSlot,
    count:u32,
)->i32 {
    let rc = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() { return 0; }
        let ctx = unsafe { &mut *(ctx as *mut MetalV2RuntimeContext<'_>) };
        ctx.callback_count += 1;
        if let Some(reason)=ctx.operation_failure.as_ref() {
            ctx.result=Err(format!("Metal V2 native callback failed before transfer: {reason}"));
            return 0;
        }
        if ctx.callback_count != 1 {
            ctx.result = Err("duplicate compiled V2 exit".into());
            return 0;
        }
        if let NativeTerminal::BeforeOwnGuard{origin,obj,key}=ctx.region.terminal {
            let expected=ctx.module.functions.get(ctx.region.function_id as usize)
                .and_then(|f|f.instr_at(origin));
            if !ctx.guard_miss_verified || !matches!(expected,
                Some(Instr::GetProp{obj:source_obj,key:source_key,..}) if *source_obj==obj && *source_key==key)
            {
                ctx.result=Err("F39 native guard/bytecode PC mismatch or unobserved guard failure".into());
                return 0;
            }
        }
        ctx.result = decode_and_install(
            ctx.vm, ctx.module, ctx.region, magic,version,hash,bytecode_version,
            function_id,pc,phase,origin_pc,throw_reg,frame_ptr,slots,count,
            &ctx.owned_objects,&ctx.owned_generator_roots,
            &ctx.native_stack_roots,&mut ctx.ordinary_root_submitted,
        );
        if ctx.result.is_ok() {1} else {0}
    }));
    rc.unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn decode_and_install(
    vm:&mut Interpreter,module:&BytecodeModule,region:&MetalV2ScalarRegion,
    magic:u32,abi:u32,hash:*const u8,bytecode_version:u32,function_id:u32,
    pc:u64,phase:u32,origin_pc:u64,throw_reg:u32,frame_ptr:*const u8,
    slots:*const MetalV2MachineSlot,count:u32,
    owned_objects:&[NativeOwnedOrdinary],
    owned_generator_roots:&[CanonicalRoot],
    native_stack_roots:&[NativeV2StackRootWitness],
    ordinary_root_submitted:&mut bool,
)->Result<(),String>{
    if magic!=NATIVE_V2_MACHINE_MAGIC || abi!=NATIVE_V2_ABI_VERSION ||
       hash.is_null() || frame_ptr.is_null() || slots.is_null() ||
       bytecode_version!=region.bytecode_version || function_id!=region.function_id ||
       pc!=region.resume_pc.to_u64() ||
       phase!=region.terminal.machine_phase() ||
       origin_pc!=region.terminal.origin(Pc::from_u64(pc)) ||
       throw_reg!=region.terminal.throw_register() ||
       count as usize!=region.register_count
    {
        return Err("Metal V2 malformed/version/function/PC/effect-boundary runtime header".into());
    }
    let emitted_hash: [u8;32] = unsafe {
        std::slice::from_raw_parts(hash,32).try_into().map_err(|_|"bad V2 hash slice")?
    };
    if emitted_hash!=region.module_hash || region.module_hash!=verified_bytecode_hash(module){
        return Err("Metal V2 code-generated module hash mismatch".into());
    }
    let frame_address = frame_ptr as usize as i64;
    let mut regs=vec![Value::Undefined; region.register_count];
    let mut locations=BTreeMap::new();
    let mut v2locations=BTreeMap::new();
    let mut machine_values=BTreeMap::new();
    let mut register_map=BTreeMap::new();
    let mut gc_ref_locations=BTreeMap::new();
    let mut seen=BTreeSet::new();
    let mut seen_slots=BTreeSet::new();
    let mut max_frame_span=0i64;
    for i in 0..region.register_count {
        // SAFETY: count is bounded <=16 and all slots originate from the
        // compiler-emitted stack array. Validate pointer range BEFORE reading
        // the separate live spill pointer.
        let slot=unsafe{ slots.add(i).read_unaligned() };
        if !seen.insert(slot.vm_reg) || slot.vm_reg as usize!=i || slot.slot.is_null(){
            return Err("Metal V2 missing/duplicate/out-of-order live VM slot".into());
        }
        let offset=(slot.slot as usize as i64).checked_sub(frame_address)
            .ok_or("Metal V2 invalid frame-pointer subtraction")?;
        if offset>=0 || offset< -MAX_NATIVE_FRAME_SPAN || offset%8!=0 ||
            !seen_slots.insert(offset)
        {
            return Err("Metal V2 actual physical spill is not FP-relative/unique/aligned".into());
        }
        max_frame_span=max_frame_span.max(-offset);
        // Detect a false value written into wire bits while the real native
        // spill holds another value. The value is read from executed code's
        // actual stack location, not reconstructed from a compiler constant.
        let runtime_bits=unsafe{slot.slot.read_volatile()};
        if runtime_bits!=slot.bits{
            return Err("Metal V2 live spill bits contradict the produced register snapshot".into());
        }
        let value=match slot.tag {
            TAG_UNDEFINED if runtime_bits==0=>Value::Undefined,
            TAG_INT if (runtime_bits as i64) >= i32::MIN as i64 &&
                (runtime_bits as i64)<=i32::MAX as i64 =>
                    Value::Int(runtime_bits as i32),
            TAG_FLOAT=>Value::Float(f64::from_bits(runtime_bits)),
            TAG_BOOL if runtime_bits<=1=>Value::Bool(runtime_bits!=0),
            TAG_NULL if runtime_bits==0=>Value::Null,
            TAG_GUEST_CLOSURE if runtime_bits<=u32::MAX as u64 =>
                Value::Closure{func:runtime_bits as usize,env:0},
            TAG_CANONICAL_OBJECT_TOKEN => {
                let idx=runtime_bits.checked_sub(1)
                    .and_then(|x|usize::try_from(x).ok())
                    .ok_or("Metal V2 runtime object token invalid")?;
                let issued=owned_objects.get(idx)
                    .ok_or("Metal V2 unowned object token in actual machine spill")?;
                let current=vm.heap.resolve_root(issued.canonical)
                    .ok_or("Metal V2 object token canonical root no longer resolves")?;
                Value::Object(current)
            }
            TAG_GUEST_GENERATOR_TOKEN if runtime_bits==1 && owned_generator_roots.len()==1 => {
                let current=vm.heap.resolve_root(owned_generator_roots[0])
                    .ok_or("Metal V2 compiled Generator root was invalidated before machine handoff")?;
                Value::Object(current)
            }
            TAG_STATIC_STRING_INDEX if runtime_bits<=u32::MAX as u64 => {
                let literal=module.functions.get(function_id as usize)
                    .and_then(|f|f.constants.get(runtime_bits as usize));
                let Some(Constant::Str(string))=literal else {
                    return Err("Metal V2 machine string index not in verified constant pool".into());
                };
                Value::String(string.clone().into())
            }
            _=>return Err("Metal V2 malformed scalar tag or value bits".into()),
        };
        if value!=Value::Undefined {
            let id=ValueId(slot.vm_reg);
            let off=i32::try_from(offset).map_err(|_|"V2 FP offset cannot fit i32")?;
            locations.insert(id,MachineLoc::stack(off));
            if matches!(value,Value::Object(_)) {
                // The slot holds an *opaque canonical receipt token*, not
                // a raw native GcHeap pointer. Native collection uses the
                // issued GcHandle until the exact-PC VM transfer.
                gc_ref_locations.insert(id,MachineLoc::stack(off));
            }
            v2locations.insert(id,NativeV2Location::Stack(off));
            machine_values.insert(id,value.clone());
            register_map.insert(id,slot.vm_reg);
        }
        regs[i]=value;
    }
    if locations.keys().map(|id|id.0).collect::<BTreeSet<_>>()!=region.expected_defined {
        return Err("Metal V2 omitted or fabricated a live bytecode register".into());
    }
    // Complete native stack root coverage at *each* executed allocating
    // safepoint for all source-order canonical objects. The same FP-relative
    // location must survive to the machine-to-VM transfer, and canonical
    // and physical receipts must still be exactly those pinned by native.
    if native_stack_roots.len()!=region.native_gc_spill_regs.len()
        || native_stack_roots.len()!=owned_objects.len()
    {
        return Err("Metal V2 compiled safepoint omitted or duplicated a native GC stack root".into());
    }
    let mut seen_poll_roots=BTreeSet::new();
    for root in native_stack_roots {
        if !seen_poll_roots.insert(root.vm_reg) ||
            !region.native_gc_spill_regs.contains(&root.vm_reg) ||
            locations.get(&ValueId(root.vm_reg)) != Some(&MachineLoc::stack(root.fp_offset))
        {
            return Err("Metal V2 native GC safepoint root location not equal to final machine map".into());
        }
        let Some(issue)=root.token.checked_sub(1)
            .and_then(|i|usize::try_from(i).ok())
            .and_then(|i|owned_objects.get(i)) else {
            return Err("Metal V2 safepoint root is not an owned native allocation".into());
        };
        if issue.canonical!=root.canonical || issue.physical!=root.physical {
            return Err("Metal V2 safepoint root changed physical/canonical identity".into());
        }
        if !matches!(regs.get(root.vm_reg as usize),Some(Value::Object(obj))
            if vm.heap.resolve_root(root.canonical)==Some(*obj)) {
            return Err("Metal V2 safepoint root lost its object identity".into());
        }
    }
    let bf=module.functions.get(function_id as usize).ok_or("V2 invalid function")?;
    let state_id=StateId(SITE_ID);
    let resume_pc=Pc::from_u64(pc);
    let native_phase = match region.terminal {
        NativeTerminal::BeforeRet | NativeTerminal::BeforeOwnGuard{..} => NativeResumePhase::BeforeInstruction,
        NativeTerminal::Throw {src} => {
            let actual = regs.get(src as usize).ok_or("compiled throw source outside registers")?.clone();
            NativeResumePhase::Throw { origin: resume_pc, value: actual }
        }
        NativeTerminal::AfterGuestCall{origin} => NativeResumePhase::AfterCall{origin},
    };
    let native_kind = if matches!(region.terminal,NativeTerminal::Throw {..}) {
        ExitKind::Exception
    }else{ ExitKind::Deopt(state_id) };
    let frame=Frame {
        func:function_id,regs,pc:resume_pc,handlers:bf.handlers.clone(),
        pending:None,this_val:Value::Undefined,env:None,ctor_this:None,
        self_closure:None,yields:vec![],args:vec![],ctor_class:None,
        new_target_override:None,super_initialized:false,is_super_ctor_call:false,
        env_stack:vec![],tpk_obj:None,tpk_stage:None,pending_mcall:None,
        pending_iter_proto:None,pending_collection:vec![],pending_reflect:vec![],
        is_iter_close:false,iter_close_throwing:false,ret_promise:None,gen_obj:None,
        is_gen_resume:false,gen_start:false,
    };
    // The frame's COMPLETE VM-visible JavaScript root inventory must
    // equal exactly the objects for which native code requested strong
    // canonical roots and separately pinned physical GC aliases.
    //
    // Do not count a merely live GcHandle as an object proof; the owned
    // rooted receiver independently verifies the *same object address*
    // through a newly pinned alias before installing any VM activation.
    let frame_objects: BTreeSet<_> = frame.gc_roots()
        .into_iter().map(|object|object.0).collect();
    let owned_objects_set = owned_objects.iter().map(|receipt| {
        vm.heap.resolve_root(receipt.canonical)
            .map(|object|object.0)
            .ok_or("Metal V2 canonical object owner was invalidated before transfer")
    }).collect::<Result<BTreeSet<_>,_>>()?;
    let generator_objects_set=owned_generator_roots.iter().map(|root| {
        vm.heap.resolve_root(*root)
            .map(|object|object.0)
            .ok_or("Metal V2 parked generator root died before handoff")
    }).collect::<Result<BTreeSet<_>,_>>()?;
    if frame_objects != owned_objects_set.union(&generator_objects_set)
        .copied().collect::<BTreeSet<_>>() ||
        frame_objects.len()!=owned_objects.len()+owned_generator_roots.len() {
        return Err("Metal V2 emitted object-bearing state has incomplete or extra canonical/physical owners".into());
    }
    let mut canonical_roots=owned_objects.iter().map(|entry|{
        vm.heap.resolve_root(entry.canonical)
            .map(|obj|(obj,entry.canonical))
            .ok_or("Metal V2 owned object died before native transfer")
    }).collect::<Result<Vec<_>,_>>()?;
    for root in owned_generator_roots {
        let object=vm.heap.resolve_root(*root)
            .ok_or("Metal V2 generator root lost before exact continuation")?;
        canonical_roots.push((object,*root));
    }
    let physical_roots=owned_objects.iter().map(|entry|entry.physical).collect();
    let exit=NativeVmExit {
        bytecode_version,bytecode_hash:emitted_hash,
        heap_owner:vm.heap.owner_id(),relocation_epoch:vm.heap.relocation_epoch(),
        function_id,exit_map:ExitStateMap{
            exit:MInstId(SITE_ID),kind:native_kind,
            state_id,bytecode_pc:pc,transfer_phase:phase as u8,
            value_locations:locations,gc_ref_locations,
            unresolved:vec![],frame_size:u32::try_from(max_frame_span+16)
                .map_err(|_|"V2 machine frame span overflow")?,
        },
        phase:native_phase.clone(),frames:vec![frame],
        pending_finally:vec![None],machine_values,value_to_register:register_map,
        canonical_roots,materialized:vec![],realm_global:None,
        already_printed:false,active_leases:vec![],unresolved_guards:vec![],
    };
    let evidence=NativeV2ProducerEvidence {
        abi_version:abi,artifact_hash:region.artifact_hash,
        bytecode_hash:emitted_hash,function_id,resume_pc,
        resume_phase:native_phase,
        final_locations:v2locations,physical_roots,realm_id:0,
    };
    // Physical GC entry is deliberately empty: there are no JavaScript
    // references in this scalar machine frame. Full object-bearing V2 needs
    // the *same* VM owner and a proven native pointer/GC stackmap ABI.
    if !owned_generator_roots.is_empty() {
        // Generator is a legacy semantic VM object. The receiver proves
        // its identity in the SAME VM's actual suspended_gens map. Never
        // fabricate a GcHandle for this unmigrated object family.
        *ordinary_root_submitted=true;
        vm.install_native_vm_exit_v2_guest_generator(
            module,exit,evidence,region.artifact_hash)
    }else if owned_objects.is_empty(){
        let scalar_physical=crate::runtime::heap::Heap::new();
        vm.install_native_vm_exit_v2(module,exit,evidence,region.artifact_hash,&scalar_physical)
    }else{
        // The interpreter consumes the complete canonical receipts on
        // successful installation OR any post-entry rejection. We retain
        // ONLY independently pinned native aliases in the runtime context,
        // and release them after the executed LLVM activation returns.
        *ordinary_root_submitted=true;
        vm.install_native_vm_exit_v2_rooted(module,exit,evidence,region.artifact_hash)
    }
}

/// Round 57: real LLVM generator-body segment entry/re-entry.
///
/// This is an intentionally *closed-world* native OSR slice. The guest
/// Generator was created by an actual LLVM CALL into the SAME VM, and its
/// verified frame is already parked in Interpreter::suspended_gens. Each
/// subsequent next() checks the exact parked PC, executes the matching
/// guest-bytecode Const as ACTUAL LLVM instructions, checks the emitted
/// physical FP-relative machine spill while the native activation lives,
/// and commits that value into the same parked JX-VM generator frame. Only
/// then may the existing VM run the Yield/Ret opcode at that exact PC.
///
/// This does NOT compile arbitrary JS code, closures or async suspension.
/// There are no movable raw pointers in the admitted native segment and
/// no synthetic resumed frame, no AST or guest source-entry fallback.
#[derive(Debug, Clone)]
pub struct MetalV2GeneratorSegments {
    module_hash:[u8;32],
    function_id:u32,
    initial_ir:String,
    resumed_ir:String,
    initial_hash:[u8;32],
    resumed_hash:[u8;32],
    expected:[i32;2],
    /// True when the resumed segment reads the saved guest r0 and doubles
    /// it in actual native instructions instead of writing a new literal.
    resumed_double:bool,
}
impl MetalV2GeneratorSegments {
    pub fn compile(module:&BytecodeModule,fid:u32)->Result<Self,String>{
        verify_module(module).map_err(|e|format!("unverified native Generator: {e:?}"))?;
        if !cfg!(target_arch="x86_64"){
            return Err("V2 generator segment currently requires x86-64 frame pointers".into());
        }
        let f=module.functions.get(fid as usize).ok_or("missing generator function")?;
        if !proven_guest_sync_generator(f) {
            return Err("Metal V2 native generator segment lacks exact scalar-body proof".into());
        }
        let [Instr::GenParamBound,Instr::Const{dst:0,k:a},Instr::Yield{dst:1,val:0},
             resumed,Instr::Ret{val:0}]=f.blocks[0].instrs.as_slice()
             else {unreachable!("checked by proven_guest_sync_generator")};
        let Value::Int(first)=f.constants[*a as usize].to_value()
            else {return Err("native Generator body initial value lacks exact i32 semantics".into())};
        let (second,resumed_double)=match resumed {
            Instr::Const{dst:0,k:b}=>{
                let Value::Int(value)=f.constants[*b as usize].to_value() else {
                    return Err("native Generator resumed value lacks exact i32 semantics".into());
                };
                (value,false)
            },
            Instr::Add{dst:0,a:0,b:0}=>(
                first.checked_add(first).ok_or("native Generator addition would leave proven i32 range")?,
                true,
            ),
            _=>return Err("unverified Generator native resumed opcode".into()),
        };
        let hash=verified_bytecode_hash(module);
        let first_ir=emit_generator_segment_ir(hash,fid,Pc::new(0,1),first,false);
        let second_ir=emit_generator_segment_ir(hash,fid,Pc::new(0,3),second,resumed_double);
        Ok(Self{
            module_hash:hash,function_id:fid,
            initial_hash:*blake3::hash(first_ir.as_bytes()).as_bytes(),
            resumed_hash:*blake3::hash(second_ir.as_bytes()).as_bytes(),
            initial_ir:first_ir,resumed_ir:second_ir,expected:[first,second],resumed_double,
        })
    }
    pub fn initial_ir(&self)->&str {&self.initial_ir}
    pub fn resumed_ir(&self)->&str {&self.resumed_ir}
    /// Execute the correct compiled slice at the *actual* parked Generator PC,
    /// then run the already parked VM Yield/Ret continuation. Attempting a
    /// second native entry at the same PC is rejected; no output is replayed.
    pub fn native_next(
        &self,module:&BytecodeModule,vm:&mut Interpreter,gen:&Value,input:Value,
    )->Result<(Value,bool),String>{
        if self.module_hash!=verified_bytecode_hash(module) ||
            vm.module.as_ref().is_none_or(|active|
                verified_bytecode_hash(active)!=self.module_hash)
        {
            return Err("native generator segment bytecode/module identity mismatch".into());
        }
        let id=crate::vm::ops_async::generator_object_id(gen)?;
        let parked=vm.suspended_gens.get(&id)
            .ok_or("native generator segment has no parked VM activation")?;
        if parked.frame.func!=self.function_id || parked.has_pending_completion() ||
            parked.frame.gen_obj.as_ref()!=Some(gen) ||
            parked.frame.regs.len()!=2
        {
            return Err("native generator segment has unproven frame/hidden completion".into());
        }
        let (phase,ir,artifact_hash,value,abi_saved_i32)=match parked.frame.pc {
            Pc{block:0,offset:1} =>
                (1,&self.initial_ir,self.initial_hash,self.expected[0],0i64),
            Pc{block:0,offset:3} => {
                // After the actual Yield, r0 is inside the parked guest
                // frame. The LLVM re-entry explicitly consumes THIS value,
                // never a duplicated compile-time constant or the resuming
                // next(v) input (which belongs in r1).
                let saved=match parked.frame.regs.get(0) {
                    Some(Value::Int(v))=>*v,
                    _=>return Err("native Generator lost its preserved typed r0 after Yield".into()),
                };
                if self.resumed_double && saved!=self.expected[0] {
                    return Err("native Generator saved register does not match the certified prior segment".into());
                }
                (2,&self.resumed_ir,self.resumed_hash,self.expected[1],saved as i64)
            },
            _=>return Err("native generator segment cannot resume an unproven bytecode PC".into()),
        };
        let canonical=vm.heap.pin_root(crate::reference::interpreter::ObjectRef(id))
            .ok_or("native generator reentry cannot root parked VM Generator")?;
        let exec=(||{
            if *blake3::hash(ir.as_bytes()).as_bytes()!=artifact_hash{
                return Err("native generator segment artifact integrity differs from compiler proof".into());
            }
            Target::initialize_native(&InitializationConfig::default())
                .map_err(|e|format!("LLVM generator target unavailable: {e}"))?;
            let llvm_ctx=Context::create();
            let buf=MemoryBuffer::create_from_memory_range_copy(ir.as_bytes(),"jx_v2_gen_segment");
            let llvm=llvm_ctx.create_module_from_ir(buf)
                .map_err(|e|format!("LLVM generator segment IR malformed: {e}"))?;
            llvm.verify().map_err(|e|format!("LLVM generator segment verifier: {e}"))?;
            let sink=llvm.get_function("jx_v2_generator_segment_commit")
                .ok_or("LLVM generator native segment has no commit ABI")?;
            let engine=llvm.create_jit_execution_engine(OptimizationLevel::None)
                .map_err(|e|format!("LLVM generator segment JIT: {e}"))?;
            engine.add_global_mapping(&sink,jx_v2_generator_segment_commit as usize);
            type Entry=unsafe extern "C" fn(*mut c_void,i64)->i32;
            let entry=unsafe{engine.get_function::<Entry>("jx_metal_v2_generator_segment")}
                .map_err(|e|format!("LLVM generator segment entry missing: {e}"))?;
            let mut ctx=NativeGeneratorSegmentContext {
                vm,module,canonical,gen_obj:id,fid:self.function_id,
                expected_pc:Pc::new(0,if phase==1{1}else{3}),
                expected_value:value,phase,
                callback_count:0,result:Err("LLVM generator entry never called V2 commit".into()),
            };
            // This is actual native body code, not a fabricated callback.
            // The VM is already post-native-entry and script replay is barred.
            let status=unsafe{
                entry.call((&mut ctx as *mut NativeGeneratorSegmentContext).cast(),abi_saved_i32)
            };
            if status!=1 || ctx.callback_count!=1 {
                return Err(match ctx.result {
                    Err(reason)=>format!("native generator machine spill rejected: {reason}"),
                    Ok(())=>format!("native Generator machine entry had invalid return status {status}"),
                });
            }
            ctx.result
        })();
        let released=vm.heap.release_root(canonical);
        if !released {
            vm.suspended_gens.remove(&id);
            return Err("native generator segment lost its canonical object root".into());
        }
        if let Err(reason)=exec{
            // A partially executed segment is never eligible for entry
            // replay. Abandon this parked body instead of retrying its PC.
            vm.suspended_gens.remove(&id);
            return Err(reason);
        }
        vm.resume_native_guest_generator_next(gen,input)
    }
}

fn emit_generator_segment_ir(
    bytecode_hash:[u8;32],fid:u32,pc:Pc,expected:i32,resumed_double:bool
)->String{
    let hash=bytecode_hash.iter()
        .map(|b|format!("i8 {b}")).collect::<Vec<_>>().join(", ");
    let machine_op=if resumed_double{
        // This is real LLVM arithmetic on the r0 value read from the
        // previously suspended VM Generator frame across Yield.
        "  %saved = trunc i64 %saved_r0 to i32\n  %sum = add nsw i32 %saved, %saved\n  %wide = sext i32 %sum to i64\n  store volatile i64 %wide, ptr %r0, align 8"
            .to_owned()
    }else{
        format!("  store volatile i64 {expected}, ptr %r0, align 8")
    };
    format!(
r#"; JX-Metal V2 synchronous generator bytecode segment
target triple = "x86_64-pc-linux-gnu"
@jx_v2_gen_segment_hash = private constant [32 x i8] [{hash}], align 1
declare ptr @llvm.frameaddress(i32 immarg)
declare i32 @jx_v2_generator_segment_commit(ptr,i32,i32,ptr,i32,i64,ptr,ptr,i64)
define i32 @jx_metal_v2_generator_segment(ptr %ctx, i64 %saved_r0) #0 {{
entry:
  %r0 = alloca i64, align 8
{machine_op}
  %bits = load volatile i64, ptr %r0, align 8
  %fp = call ptr @llvm.frameaddress(i32 0)
  %accepted = call i32 @jx_v2_generator_segment_commit(ptr %ctx,i32 {},i32 {},ptr @jx_v2_gen_segment_hash,i32 {fid},i64 {},ptr %fp,ptr %r0,i64 %bits)
  ret i32 %accepted
}}
attributes #0 = {{ noinline optnone "frame-pointer"="all" }}
"#, NATIVE_V2_MACHINE_MAGIC,NATIVE_V2_ABI_VERSION,pc.to_u64())
}

struct NativeGeneratorSegmentContext<'a>{
    vm:&'a mut Interpreter,
    module:&'a BytecodeModule,
    canonical:CanonicalRoot,
    gen_obj:usize,
    fid:u32,
    expected_pc:Pc,
    expected_value:i32,
    phase:u32,
    callback_count:u32,
    result:Result<(),String>,
}
/// Checks an LLVM-produced machine register spill from an ACTUAL native
/// generator body activation, then transfers the exact state into the
/// EXISTING parked VM frame. No thread-local shadow interpreter.
extern "C" fn jx_v2_generator_segment_commit(
    ctx:*mut c_void,magic:u32,abi:u32,hash:*const u8,fid:u32,
    pc:u64,fp:*const u8,spill:*const u64,bits:u64,
)->i32{
    catch_unwind(AssertUnwindSafe(||{
        if ctx.is_null(){return 0;}
        let ctx=unsafe{&mut *(ctx as *mut NativeGeneratorSegmentContext<'_>)};
        ctx.callback_count+=1;
        let result=(||{
            if ctx.callback_count!=1 || magic!=NATIVE_V2_MACHINE_MAGIC ||
                abi!=NATIVE_V2_ABI_VERSION || fid!=ctx.fid ||
                pc!=ctx.expected_pc.to_u64() ||
                hash.is_null() || fp.is_null() || spill.is_null()
            {return Err("generator native V2 ABI/function/PC verification failed".to_string());}
            let produced_hash:[u8;32]=unsafe{
                std::slice::from_raw_parts(hash,32).try_into()
                    .map_err(|_|"invalid native generator module hash")?
            };
            if produced_hash!=verified_bytecode_hash(ctx.module){
                return Err("generator LLVM module identity does not match current VM".into());
            }
            let off=(spill as usize as i64).checked_sub(fp as usize as i64)
                .ok_or("generator machine spill is not frame-relative")?;
            if off>=0 || off < -MAX_NATIVE_FRAME_SPAN || off%8!=0 ||
                unsafe{spill.read_volatile()}!=bits ||
                bits!=(ctx.expected_value as i64) as u64
            {return Err("generator machine spill/typed scalar mismatch".into());}
            if ctx.vm.heap.resolve_root(ctx.canonical)!=
                Some(crate::reference::interpreter::ObjectRef(ctx.gen_obj))
            {return Err("generator canonical root changed during compiled reentry".into());}
            let saved=ctx.vm.suspended_gens.get_mut(&ctx.gen_obj)
                .ok_or("generator no longer has an actual suspended VM frame")?;
            if saved.frame.func!=fid || saved.has_pending_completion() ||
                saved.frame.pc!=ctx.expected_pc ||
                saved.frame.regs.len()!=2
            {return Err("generator native frame proof differs from saved continuation".into());}
            // All checks are finished BEFORE changing the saved frame: if
            // the callback rejects, native execution is poisoned, not replayed.
            saved.frame.regs[0]=Value::Int(bits as i32);
            saved.frame.pc.offset+=1;
            Ok(())
        })();
        ctx.result=result;
        if ctx.result.is_ok(){1}else{0}
    })).unwrap_or(0)
}
