// JX-IR Dynamic Feature Lowering: Proxy Traps — Phase 9 (Dynamic Extension)
// First-class IR ops for all Proxy traps

use crate::ir::{Module, Function, Block, Op, VReg, BId, FId, ShapeId, Type};
use crate::region::{Region, ArenaVec};

/// Proxy Trap Operations (Part 9)
/// 
/// Each trap is a first-class IR op with explicit semantics.
/// Guards on proxy shape ensure monomorphic fast paths where possible.

#[derive(Debug, Clone)]
pub enum ProxyTrapOp {
    /// ProxyCreate(target, handler) → proxy
    Create { target: VReg, handler: VReg },
    /// ProxyGet(proxy, key, receiver) → value
    Get { proxy: VReg, key: VReg, receiver: VReg },
    /// ProxySet(proxy, key, value, receiver) → bool
    Set { proxy: VReg, key: VReg, value: VReg, receiver: VReg },
    /// ProxyHas(proxy, key) → bool
    Has { proxy: VReg, key: VReg },
    /// ProxyDelete(proxy, key) → bool
    Delete { proxy: VReg, key: VReg },
    /// ProxyOwnKeys(proxy) → array
    OwnKeys { proxy: VReg },
    /// ProxyGetPrototypeOf(proxy) → proto | null
    GetPrototypeOf { proxy: VReg },
    /// ProxySetPrototypeOf(proxy, proto) → bool
    SetPrototypeOf { proxy: VReg, proto: VReg },
    /// ProxyIsExtensible(proxy) → bool
    IsExtensible { proxy: VReg },
    /// ProxyPreventExtensions(proxy) → bool
    PreventExtensions { proxy: VReg },
    /// ProxyApply(proxy, thisArg, args) → result
    Apply { proxy: VReg, this_arg: VReg, args: VReg },
    /// ProxyConstruct(proxy, args, newTarget) → object
    Construct { proxy: VReg, args: VReg, new_target: VReg },
}

/// Proxy Shape for guard specialization
#[derive(Debug, Clone)]
pub struct ProxyShape {
    pub id: ShapeId,
    pub trap_masks: TrapMask,  // Which traps are defined
    pub target_shape: Option<ShapeId>,  // Known target shape
    pub handler_shape: Option<ShapeId>, // Known handler shape
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrapMask(pub u16);

impl TrapMask {
    pub const GET: u16 = 1 << 0;
    pub const SET: u16 = 1 << 1;
    pub const HAS: u16 = 1 << 2;
    pub const DELETE: u16 = 1 << 3;
    pub const OWN_KEYS: u16 = 1 << 4;
    pub const GET_PROTO: u16 = 1 << 5;
    pub const SET_PROTO: u16 = 1 << 6;
    pub const IS_EXTENSIBLE: u16 = 1 << 7;
    pub const PREVENT_EXT: u16 = 1 << 8;
    pub const APPLY: u16 = 1 << 9;
    pub const CONSTRUCT: u16 = 1 << 10;
    
    pub fn has(&self, trap: u16) -> bool {
        (self.0 & trap) != 0
    }
}

/// Proxy Type in lattice
#[derive(Debug, Clone)]
pub struct ProxyType {
    pub shape: Option<ProxyShape>,
    pub target_type: Type,
    pub handler_type: Type,
}

impl ProxyType {
    pub fn unknown() -> Self {
        Self { shape: None, target_type: Type::JxValue, handler_type: Type::JxValue }
    }
    
    pub fn with_shape(shape: ProxyShape) -> Self {
        Self { shape: Some(shape), target_type: Type::JxValue, handler_type: Type::JxValue }
    }
}

/// Lowering from high-level Proxy ops to IR
pub struct ProxyLowering<'a> {
    region: &'a mut Region,
    module: &'a mut Module,
}

impl<'a> ProxyLowering<'a> {
    pub fn new(region: &'a mut Region, module: &'a mut Module) -> Self {
        Self { region, module }
    }

    /// Lower a Proxy trap call to IR ops
    pub fn lower_trap(&mut self, func: &mut Function, trap: ProxyTrapOp) -> VReg {
        match trap {
            ProxyTrapOp::Create { target, handler } => {
                self.emit_proxy_create(func, target, handler)
            }
            ProxyTrapOp::Get { proxy, key, receiver } => {
                self.emit_proxy_get(func, proxy, key, receiver)
            }
            ProxyTrapOp::Set { proxy, key, value, receiver } => {
                self.emit_proxy_set(func, proxy, key, value, receiver)
            }
            ProxyTrapOp::Has { proxy, key } => {
                self.emit_proxy_has(func, proxy, key)
            }
            ProxyTrapOp::Delete { proxy, key } => {
                self.emit_proxy_delete(func, proxy, key)
            }
            ProxyTrapOp::OwnKeys { proxy } => {
                self.emit_proxy_own_keys(func, proxy)
            }
            ProxyTrapOp::GetPrototypeOf { proxy } => {
                self.emit_proxy_get_proto(func, proxy)
            }
            ProxyTrapOp::SetPrototypeOf { proxy, proto } => {
                self.emit_proxy_set_proto(func, proxy, proto)
            }
            ProxyTrapOp::IsExtensible { proxy } => {
                self.emit_proxy_is_extensible(func, proxy)
            }
            ProxyTrapOp::PreventExtensions { proxy } => {
                self.emit_proxy_prevent_ext(func, proxy)
            }
            ProxyTrapOp::Apply { proxy, this_arg, args } => {
                self.emit_proxy_apply(func, proxy, this_arg, args)
            }
            ProxyTrapOp::Construct { proxy, args, new_target } => {
                self.emit_proxy_construct(func, proxy, args, new_target)
            }
        }
    }

    fn emit_proxy_create(&mut self, func: &mut Function, target: VReg, handler: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxyCreate { target, handler })
    }

    fn emit_proxy_get(&mut self, func: &mut Function, proxy: VReg, key: VReg, receiver: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        
        // Fast path: if proxy has known shape with GET trap, and target has known shape
        // Could emit GuardShape + direct load
        // For now, emit trap op
        block.add_op(Op::ProxyGet { proxy, key, receiver })
    }

    fn emit_proxy_set(&mut self, func: &mut Function, proxy: VReg, key: VReg, value: VReg, receiver: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxySet { proxy, key, value, receiver })
    }

    fn emit_proxy_has(&mut self, func: &mut Function, proxy: VReg, key: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxyHas { proxy, key })
    }

    fn emit_proxy_delete(&mut self, func: &mut Function, proxy: VReg, key: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxyDelete { proxy, key })
    }

    fn emit_proxy_own_keys(&mut self, func: &mut Function, proxy: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxyOwnKeys { proxy })
    }

    fn emit_proxy_get_proto(&mut self, func: &mut Function, proxy: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxyGetPrototypeOf { proxy })
    }

    fn emit_proxy_set_proto(&mut self, func: &mut Function, proxy: VReg, proto: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxySetPrototypeOf { proxy, proto })
    }

    fn emit_proxy_is_extensible(&mut self, func: &mut Function, proxy: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxyIsExtensible { proxy })
    }

    fn emit_proxy_prevent_ext(&mut self, func: &mut Function, proxy: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxyPreventExtensions { proxy })
    }

    fn emit_proxy_apply(&mut self, func: &mut Function, proxy: VReg, this_arg: VReg, args: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxyApply { proxy, this_arg, args })
    }

    fn emit_proxy_construct(&mut self, func: &mut Function, proxy: VReg, args: VReg, new_target: VReg) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];
        block.add_op(Op::ProxyConstruct { proxy, args, new_target })
    }
}

/// Proxy Guard Specialization
/// 
/// When a proxy has a known shape with known target/handler shapes,
/// we can speculatively inline trap handlers.
pub struct ProxyGuardSpeculator;

impl ProxyGuardSpeculator {
    /// Try to speculatively devirtualize a proxy trap
    pub fn try_devirtualize(func: &Function, proxy_vreg: VReg, trap: &str) -> Option<DevirtualizedTrap> {
        // Would check type of proxy_vreg
        // If ProxyType with known shape and known target/handler:
        // - GuardShape(proxy, proxy_shape)
        // - GuardShape(target, target_shape)
        // - GuardShape(handler, handler_shape)
        // - Inline handler body
        None
    }
}

#[derive(Debug)]
pub struct DevirtualizedTrap {
    pub guards: Vec<Op>,  // Guards to emit before inlined body
    pub body: Vec<Op>,    // Inlined handler body
    pub fallback: BId,    // Block to jump to on guard failure
}

/// Proxy IC Integration
/// 
/// Full ICs (Phase 7) handle proxy traps specially:
/// - Cache proxy shape + handler shape
/// - On miss, call runtime which does trap dispatch
pub mod ic_integration {
    use super::*;
    use crate::ic::full_ic::{FullIc, IcEntry}; use crate::{ShapeId, FId};

    pub struct ProxyIcEntry {
        pub proxy_shape: ShapeId,
        pub handler_shape: ShapeId,
        pub target_shape: ShapeId,
        pub trap: &'static str,
        pub target: FId,
    }

    /// Lookup in proxy IC
    pub fn proxy_ic_lookup(ic: &FullIc, proxy_shape: ShapeId, handler_shape: ShapeId, target_shape: ShapeId) -> Option<FId> {
        // Simplified: would need proxy-specific IC structure
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trap_mask() {
        let mask = TrapMask(TrapMask::GET | TrapMask::SET | TrapMask::HAS);
        assert!(mask.has(TrapMask::GET));
        assert!(mask.has(TrapMask::SET));
        assert!(!mask.has(TrapMask::APPLY));
    }

    #[test]
    fn test_proxy_type() {
        let ty = ProxyType::unknown();
        assert!(ty.shape.is_none());
        
        let shape = ProxyShape {
            id: ShapeId(1),
            trap_masks: TrapMask(TrapMask::GET),
            target_shape: Some(ShapeId(2)),
            handler_shape: Some(ShapeId(3)),
        };
        let ty2 = ProxyType::with_shape(shape);
        assert!(ty2.shape.is_some());
    }
}
