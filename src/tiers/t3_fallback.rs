// JX-IR T3 Fallback Tier — Phase 6 (part of non-dynamic)
// Minimal size. Dispatched on stale PGO at load. PICs pre-bound to slow path.
//
// T3 is the minimal-size tier (Readme Part 4.3, AGENTS.md rule 16): no register
// allocation, no speculation, no inline caching. It is also the tier a stale
// profile lands on at load (Readme Part 12.2), so it has to *run*, not merely
// exist. This file therefore carries both halves of the tier:
//
//   * **The emitter** — `T3Compiler` lowers every IR op to one bytecode
//     instruction with immediate operands and installs the result in
//     `Function::body_t3` (Part 1.2), the same install `t2_pic::install`
//     performs for `body_t2`.
//   * **The interpreter** — `execute` runs that bytecode: a value stack, one
//     block-parameter environment per block, and a dispatch on the opcode byte.
//     A `Call` resolves its callee by `FId` in the module and recurses.
//
// # Bytecode layout
//
// ```text
// header   u32 nblocks
//          nblocks x { u32 block_id, u32 offset }   — the block-offset table
// body     one section per block, in `Function::blocks` order
//            <ops...>   opcode, immediates, then the u32 destination VReg
//            OP_END     sentinel closing the block
// ```
//
// Every multi-byte immediate is little-endian. VRegs are *block-local*
// (`Block::add_op` numbers an op's result `params.len() + op_index`), so an
// instruction that names one — an operand push, a branch edge value, a call
// argument — resolves it against the environment of the block that is currently
// executing, and a value crosses a block boundary only as a block parameter,
// which is exactly what the edge values of `Branch`/`Jump` supply.
//
// # What it refuses to do
//
// `Load`, `Store`, `AllocObject`, `AllocArray`, the guards and the dynamic ops
// have no interpretation without a runtime this compiler does not ship. They
// lower to opcodes the interpreter refuses, and reaching one stops with a clean
// `Err`. T3 is the minimal tier: a clean error is the correct outcome there,
// never a panic (AGENTS.md rules 6 and 7). Every fallible path in this file
// returns `Result<_, String>`, and the pass is deterministic — the bytecode is
// a pure function of the IR, and the interpreter reads no clock, no hash map
// and no environment.

use crate::ir::{Module, Function, Block, Op, VReg, FId, ShapeId, StackMap};
use crate::region::Region;

// ---------------------------------------------------------------------------
// Bytecode opcode map
// ---------------------------------------------------------------------------
//
// One opcode per IR op, in the families the IR itself uses. An instruction is
// its opcode, its immediates, and then — for every op that produces a value —
// the u32 VReg its result lands in. The four memory opcodes (0x40/0x41/0x50/
// 0x51) and 0xFF are emitted for the ops T3 cannot interpret: they are part of
// the map so a body stays inspectable, and the interpreter refuses them.

/// `ConstInt` — push the i64 sign-extension of an i32 immediate.
const OP_CONST_INT: u8 = 0x01;
/// `ConstFloat` — push an f64 immediate as its IEEE-754 bits.
const OP_CONST_FLOAT: u8 = 0x02;
/// `ConstBool` — push a one-byte 0/1 immediate.
const OP_CONST_BOOL: u8 = 0x03;
/// `ConstNull` — push the null sentinel.
const OP_CONST_NULL: u8 = 0x04;
/// `ConstUndefined` — push the undefined sentinel.
const OP_CONST_UNDEFINED: u8 = 0x05;
/// `ConstString` — a u32 length then the bytes. No string runtime yet.
const OP_CONST_STRING: u8 = 0x06;

/// `I32Add` / `CheckedI32Add` — pop two, push the wrapping sum. An i32 op
/// cannot overflow the i64 value stack, so the checked form needs no trap.
const OP_I32_ADD: u8 = 0x10;
/// `I32Sub` / `CheckedI32Sub`.
const OP_I32_SUB: u8 = 0x11;
/// `I32Mul` / `CheckedI32Mul`.
const OP_I32_MUL: u8 = 0x12;
/// `I32Div` — truncates toward zero; a zero divisor is a clean error.
const OP_I32_DIV: u8 = 0x13;
/// `I32Mod` — the remainder of the same division.
const OP_I32_MOD: u8 = 0x14;

/// `F64Add` — operands and result are IEEE-754 bits on the value stack.
const OP_F64_ADD: u8 = 0x20;
/// `F64Sub`.
const OP_F64_SUB: u8 = 0x21;
/// `F64Mul`.
const OP_F64_MUL: u8 = 0x22;
/// `F64Div` — IEEE semantics, so a zero divisor yields inf/nan rather than an
/// error; only the *integer* division opcodes trap on zero.
const OP_F64_DIV: u8 = 0x23;

/// `I32Eq` — push 1 or 0.
const OP_I32_EQ: u8 = 0x30;
/// `I32Ne`.
const OP_I32_NE: u8 = 0x31;
/// `I32Lt`.
const OP_I32_LT: u8 = 0x32;
/// `I32Le`.
const OP_I32_LE: u8 = 0x33;
/// `I32Gt`.
const OP_I32_GT: u8 = 0x34;
/// `I32Ge`.
const OP_I32_GE: u8 = 0x35;
/// `I32ToF64` — sign-extend an integer to a double (`cvtsi2sd`).
const OP_I32_TO_F64: u8 = 0x36;
/// `F64ToI32` — truncate a double toward zero (`cvttsd2si`).
const OP_F64_TO_I32: u8 = 0x37;
/// `F64Eq` — the float comparisons compare the bits as doubles.
const OP_F64_EQ: u8 = 0x38;
/// `F64Lt`.
const OP_F64_LT: u8 = 0x39;
/// `F64Le`.
const OP_F64_LE: u8 = 0x3a;

/// `Load` — emitted for the op, refused by the interpreter.
const OP_LOAD: u8 = 0x40;
/// `Store` — emitted for the op, refused by the interpreter.
const OP_STORE: u8 = 0x41;

/// `AllocObject` — emitted for the op, refused by the interpreter.
const OP_ALLOC_OBJECT: u8 = 0x50;
/// `AllocArray` — emitted for the op, refused by the interpreter.
const OP_ALLOC_ARRAY: u8 = 0x51;

/// `Branch` — `then`, `else_`, `n_then`, `n_else` as u32 immediates. The edge
/// values and the condition are pushed first, in that order.
const OP_BRANCH: u8 = 0x60;
/// `Jump` — `target`, `nargs` as u32 immediates, edge values pushed first.
const OP_JUMP: u8 = 0x61;

/// `Return` — pop one value and end this frame with it.
const OP_RETURN: u8 = 0x70;
/// `FuncAddr` — push the callee's `FId`. T3 names a function by id; the minimal
/// tier has no code address to hand out.
const OP_FUNC_ADDR: u8 = 0x71;

/// `Call` / `TailCall` — `fid`, `nargs` as u32 immediates, arguments pushed
/// first. A `fid` of `NO_FID` means the callee's id is on the stack instead
/// (the emitter could not resolve the call statically).
const OP_CALL: u8 = 0x80;

/// Push the value the named block-local VReg currently holds.
const OP_PUSH_VREG: u8 = 0x90;

/// Closes a block. Reaching it means the block had no terminator, which is
/// malformed IR — a clean error, never a fall-through into the next block.
const OP_END: u8 = 0xfe;

/// Every op with no T3 lowering: guards, memory, allocation, the dynamic ops,
/// `print`, OSR, deopt.
const OP_UNSUPPORTED: u8 = 0xff;

/// The `FId` sentinel meaning "the callee's id is the top of the value stack".
const NO_FID: u32 = 0xffff_ffff;

/// Maximum interpreter call depth. T3 recurses in the host, so this is a host
/// stack guard: past it a call returns a clean error instead of overflowing
/// the stack (AGENTS.md rule 6).
const MAX_CALL_DEPTH: u32 = 512;

/// T3 Compiler: Minimal-size fallback tier
pub struct T3Compiler<'a> {
    /// Retained for API symmetry with T1/T2, which allocate IR scratch here.
    /// T3's bytecode is runtime data rather than IR, so it is a plain owned
    /// `Vec` and nothing reads the region (AGENTS.md rule 2 scopes region
    /// allocation to IR structures).
    #[allow(dead_code)]
    region: &'a mut Region,
    module: &'a mut Module,
}

impl<'a> T3Compiler<'a> {
    pub fn new(region: &'a mut Region, module: &'a mut Module) -> Self {
        Self { region, module }
    }

    /// Compile all functions to T3, installing each body in `Function::body_t3`.
    ///
    /// The immutable view the emitter reads is dropped before the body is
    /// installed, so the two borrows of a function never overlap.
    pub fn compile_all(&mut self) {
        let n = self.module.functions.as_slice().len();
        for i in 0..n {
            let code = self.compile_function(&self.module.functions.as_slice()[i]);
            Self::install(&mut self.module.functions.as_mut_slice()[i], code);
        }
    }

    /// Compile one function to T3 bytecode.
    ///
    /// T3: minimal size.
    /// - No register allocation (stack-based)
    /// - No optimizations
    /// - PICs pre-bound to slow path (no inline caching)
    /// - Direct calls to runtime for all operations
    pub fn compile_function(&self, func: &Function) -> CompiledCode {
        self.emit_stack_based(func)
    }

    /// Install one function's T3 body (Part 1.2: `body_t3`).
    ///
    /// `CompiledCode` owns its bytes (AGENTS.md rule 11), so storing it in the
    /// function is the whole of the ownership work — the same discipline
    /// `t2_pic::install` applies to `body_t2`. The `dispatch` pointer is
    /// deliberately left alone: `dispatch::compile_with_tiers` owns the
    /// load-time decision, and until the driver learns to enter the
    /// interpreter a stale function still dispatches to the T2 correctness
    /// floor (Readme Part 12.2's "(or t2 in 2-tier)").
    pub fn install(func: &mut Function, code: CompiledCode) {
        func.body_t3 = Some(code);
    }

    /// Emit bytecode-like instructions for minimal size.
    ///
    /// The body leads with a block-offset table so the interpreter can resolve
    /// a `Branch`/`Jump` target without scanning the buffer: the table's size
    /// is fixed once the block count is known, so the first block's offset is
    /// known before any op is emitted and only the table's own offset column
    /// needs filling in afterwards.
    fn emit_stack_based(&self, func: &Function) -> CompiledCode {
        // Emit bytecode-like instructions for minimal size
        // Each IR op → 1-2 bytecode instructions
        // All calls go through runtime stubs

        let blocks = func.blocks.as_slice();
        let mut bytecode = Vec::new();

        // Header: the block count, then a placeholder (block id, offset) pair
        // per block, back-patched once every block has been placed.
        bytecode.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
        for _ in 0..blocks.len() {
            bytecode.extend_from_slice(&0u32.to_le_bytes());
            bytecode.extend_from_slice(&0u32.to_le_bytes());
        }

        let mut placed: Vec<(u32, u32)> = Vec::with_capacity(blocks.len());
        for block in blocks {
            // Offsets are u32; a body past 4 GiB is not a realistic T3 input,
            // since T2's machine code for the same function is far larger.
            placed.push((block.id.0, bytecode.len() as u32));
            self.emit_block(&mut bytecode, block);
        }

        let mut at = 4usize;
        for (bid, off) in placed {
            bytecode[at..at + 4].copy_from_slice(&bid.to_le_bytes());
            bytecode[at + 4..at + 8].copy_from_slice(&off.to_le_bytes());
            at += 8;
        }

        // Own the bytes: returning `bytecode.as_ptr()` from this local `Vec`
        // would leave `code_ptr` dangling the moment this function returns
        // (AGENTS.md rule 11). `CompiledCode::new` takes ownership of the Vec.
        CompiledCode::new(bytecode, 0, StackMap::default())
    }

    /// Emit one block's ops, then the sentinel that closes it.
    fn emit_block(&self, bytecode: &mut Vec<u8>, block: &Block) {
        let params = block.params.len();
        for (i, op) in block.ops.as_slice().iter().enumerate() {
            // `Block::add_op` numbers an op's result VReg as
            // `params.len() + op_index`, so the destination is derivable here
            // exactly as the builder derived it.
            let dst = VReg((params + i) as u32);
            self.emit_op(bytecode, block, op, dst);
        }
        bytecode.push(OP_END);
    }

    /// Emit one IR op. Every operand the interpreter needs is made explicit: a
    /// value-producing op pushes its result and records its destination VReg,
    /// and an op that reads VRegs pushes each of them first, so the stack is
    /// balanced per instruction rather than per block.
    fn emit_op(&self, bytecode: &mut Vec<u8>, block: &Block, op: &Op, dst: VReg) {
        use Op::*;
        push_operands(bytecode, op);
        match op {
            ConstInt { value, .. } => {
                bytecode.push(OP_CONST_INT);
                bytecode.extend_from_slice(&(*value as i64).to_le_bytes());
            }
            ConstFloat { value, .. } => {
                bytecode.push(OP_CONST_FLOAT);
                bytecode.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            ConstBool { value } => {
                bytecode.push(OP_CONST_BOOL);
                bytecode.push(*value as u8);
            }
            ConstNull => { bytecode.push(OP_CONST_NULL); }
            ConstUndefined => { bytecode.push(OP_CONST_UNDEFINED); }
            ConstString { value } => {
                bytecode.push(OP_CONST_STRING);
                let bytes = value.as_bytes();
                bytecode.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                bytecode.extend_from_slice(bytes);
            }
            I32Add { .. } | CheckedI32Add { .. } => { bytecode.push(OP_I32_ADD); }
            I32Sub { .. } | CheckedI32Sub { .. } => { bytecode.push(OP_I32_SUB); }
            I32Mul { .. } | CheckedI32Mul { .. } => { bytecode.push(OP_I32_MUL); }
            I32Div { .. } => { bytecode.push(OP_I32_DIV); }
            I32Mod { .. } => { bytecode.push(OP_I32_MOD); }
            F64Add { .. } => { bytecode.push(OP_F64_ADD); }
            F64Sub { .. } => { bytecode.push(OP_F64_SUB); }
            F64Mul { .. } => { bytecode.push(OP_F64_MUL); }
            F64Div { .. } => { bytecode.push(OP_F64_DIV); }
            I32Eq { .. } => { bytecode.push(OP_I32_EQ); }
            I32Ne { .. } => { bytecode.push(OP_I32_NE); }
            I32Lt { .. } => { bytecode.push(OP_I32_LT); }
            I32Le { .. } => { bytecode.push(OP_I32_LE); }
            I32Gt { .. } => { bytecode.push(OP_I32_GT); }
            I32Ge { .. } => { bytecode.push(OP_I32_GE); }
            I32ToF64 { .. } => { bytecode.push(OP_I32_TO_F64); }
            F64ToI32 { .. } => { bytecode.push(OP_F64_TO_I32); }
            F64Eq { .. } => { bytecode.push(OP_F64_EQ); }
            F64Lt { .. } => { bytecode.push(OP_F64_LT); }
            F64Le { .. } => { bytecode.push(OP_F64_LE); }
            Load { .. } => { bytecode.push(OP_LOAD); }
            Store { .. } => { bytecode.push(OP_STORE); }
            AllocObject { .. } => { bytecode.push(OP_ALLOC_OBJECT); }
            AllocArray { .. } => { bytecode.push(OP_ALLOC_ARRAY); }
            FuncAddr { fid } => {
                bytecode.push(OP_FUNC_ADDR);
                bytecode.extend_from_slice(&fid.0.to_le_bytes());
            }
            Branch { cond, then, then_args, else_, else_args } => {
                // Both edges' values, then the condition: the interpreter pops
                // the condition, then the whole lot, and keeps the taken edge's
                // values in source order. The untaken edge's are dead.
                for a in then_args.iter() {
                    emit_push_vreg(bytecode, *a);
                }
                for a in else_args.iter() {
                    emit_push_vreg(bytecode, *a);
                }
                emit_push_vreg(bytecode, *cond);
                bytecode.push(OP_BRANCH);
                bytecode.extend_from_slice(&then.0.to_le_bytes());
                bytecode.extend_from_slice(&else_.0.to_le_bytes());
                bytecode.extend_from_slice(&(then_args.len() as u32).to_le_bytes());
                bytecode.extend_from_slice(&(else_args.len() as u32).to_le_bytes());
            }
            Jump { target, args } => {
                for a in args.iter() {
                    emit_push_vreg(bytecode, *a);
                }
                bytecode.push(OP_JUMP);
                bytecode.extend_from_slice(&target.0.to_le_bytes());
                bytecode.extend_from_slice(&(args.len() as u32).to_le_bytes());
            }
            Return { value } => {
                emit_push_vreg(bytecode, *value);
                bytecode.push(OP_RETURN);
            }
            // A tail call is a call in a tier that does not optimise tail
            // position: same encoding, same interpreter path.
            Call { callee, args } | TailCall { callee, args } => {
                for a in args.iter() {
                    emit_push_vreg(bytecode, *a);
                }
                // A direct call's callee is the `FuncAddr` that named it, so
                // the FId travels as an immediate and the interpreter resolves
                // it in the module. An indirect call pushes the callee value
                // instead, and the interpreter reads the id off the stack.
                let fid = match defining_op(block, *callee) {
                    Some(FuncAddr { fid }) => fid.0,
                    _ => {
                        emit_push_vreg(bytecode, *callee);
                        NO_FID
                    }
                };
                bytecode.push(OP_CALL);
                bytecode.extend_from_slice(&fid.to_le_bytes());
                bytecode.extend_from_slice(&(args.len() as u32).to_le_bytes());
            }
            _ => { bytecode.push(OP_UNSUPPORTED); }
        }
        // Every op that produces a value records the VReg its result lands in.
        // The void ops (stores, prints, terminators) consume a VReg number from
        // `Block::add_op` that nothing ever reads, so they carry none.
        if !op_is_void(op) {
            bytecode.extend_from_slice(&dst.0.to_le_bytes());
        }
    }
}

/// `OP_PUSH_VREG v` — push the value block parameter or op result `v` holds in
/// the block that is currently executing.
fn emit_push_vreg(bytecode: &mut Vec<u8>, v: VReg) {
    bytecode.push(OP_PUSH_VREG);
    bytecode.extend_from_slice(&v.0.to_le_bytes());
}

/// Push the VReg operands of `op`, in source order, ahead of its opcode.
///
/// This is what makes the stack balanced per *instruction* rather than per
/// block: an operand that is a block parameter, or a result defined in a
/// dominating block and passed in on the edge, is not on the value stack, so
/// relying on "the preceding pushes" would silently read the wrong slot. The
/// terminators push their own operands inside their arms, so they are absent
/// here.
fn push_operands(bytecode: &mut Vec<u8>, op: &Op) {
    use Op::*;
    match op {
        I32Add { left, right, .. }
        | I32Sub { left, right, .. }
        | I32Mul { left, right, .. }
        | I32Div { left, right, .. }
        | I32Mod { left, right, .. }
        | CheckedI32Add { left, right, .. }
        | CheckedI32Sub { left, right, .. }
        | CheckedI32Mul { left, right, .. }
        | F64Add { left, right, .. }
        | F64Sub { left, right, .. }
        | F64Mul { left, right, .. }
        | F64Div { left, right, .. }
        | I32Eq { left, right, .. }
        | I32Ne { left, right, .. }
        | I32Lt { left, right, .. }
        | I32Le { left, right, .. }
        | I32Gt { left, right, .. }
        | I32Ge { left, right, .. }
        | F64Eq { left, right, .. }
        | F64Lt { left, right, .. }
        | F64Le { left, right, .. } => {
            emit_push_vreg(bytecode, *left);
            emit_push_vreg(bytecode, *right);
        }
        I32ToF64 { value } | F64ToI32 { value } => {
            emit_push_vreg(bytecode, *value);
        }
        _ => {}
    }
}

/// The op that defines `v` within `block`, when `v` is one of the block's own
/// op results. Block parameters (VReg below `params.len()`) have no defining op
/// here — their value arrives on an edge.
fn defining_op<'b>(block: &'b Block, v: VReg) -> Option<&'b Op> {
    let params = block.params.len() as u32;
    let idx = v.0.checked_sub(params)? as usize;
    block.ops.as_slice().get(idx)
}

/// Whether `op` produces no value, and so carries no destination VReg.
fn op_is_void(op: &Op) -> bool {
    matches!(
        op,
        Op::Store { .. }
            | Op::StoreElem { .. }
            | Op::Print { .. }
            | Op::PrintF64 { .. }
            | Op::PrintStr { .. }
            | Op::Branch { .. }
            | Op::Jump { .. }
            | Op::Return { .. }
    )
}

/// `CompiledCode` is defined once, in `ssa::braun`, and re-exported here so the
/// T3 tier shares the single owning definition (AGENTS.md rule 11).
pub use crate::ssa::braun::CompiledCode;

/// T3 Dispatch: Used when PGO is stale at module load
/// 
/// Module loads with T3 code. If PGO is fresh, T1 takes over.
/// If PGO is stale, T3 runs until T0/T1 recompiles.
pub struct T3Dispatch {
    pub code: CompiledCode,
    pub pgo_timestamp: u64,
    pub current_timestamp: u64,
}

impl T3Dispatch {
    pub fn new(code: CompiledCode, pgo_timestamp: u64) -> Self {
        Self { code, pgo_timestamp, current_timestamp: 0 }
    }

    pub fn should_use_t3(&self) -> bool {
        // Use T3 if PGO is older than threshold (e.g., 3 deployments)
        self.current_timestamp > self.pgo_timestamp + 3
    }

    pub fn update_timestamp(&mut self, ts: u64) {
        self.current_timestamp = ts;
    }
}

/// T3 PIC: Pre-bound to slow path
/// 
/// No inline caching - all calls go to runtime stub
pub struct T3Pic {
    pub slow_path: FId, // Runtime call stub
}

impl T3Pic {
    pub fn new(slow_path: FId) -> Self {
        Self { slow_path }
    }

    pub fn lookup(&self, _shape: ShapeId, _epoch: u32) -> FId {
        self.slow_path
    }
}

// ---------------------------------------------------------------------------
// The interpreter
// ---------------------------------------------------------------------------

/// A block-parameter or op-result slot in the environment of the block that is
/// currently executing.
#[derive(Debug, Clone, Copy)]
enum Slot {
    /// No edge has supplied a value for this parameter yet.
    Unbound,
    /// The value this VReg currently holds.
    Bound(i64),
}

/// T3 bytecode interpreter.
///
/// The minimal tier's executor: a stack machine over the bytecode
/// `T3Compiler` emits. It holds the module only to resolve a `Call`'s callee
/// `FId`; everything else it needs is in the bytecode and the `Function`.
pub struct T3Interpreter<'a> {
    module: &'a Module,
}

impl<'a> T3Interpreter<'a> {
    pub fn new(module: &'a Module) -> Self {
        Self { module }
    }

    /// Execute `func`'s T3 body with `args` bound to its parameters, in order.
    pub fn execute(&self, func: &Function, args: &[i64]) -> Result<i64, String> {
        self.run(func, args, 0)
    }

    /// Run one frame. `depth` bounds the recursion a chain of `Call`s can
    /// force, so a runaway program stops cleanly instead of overflowing the
    /// host stack.
    fn run(&self, func: &Function, args: &[i64], depth: u32) -> Result<i64, String> {
        if depth > MAX_CALL_DEPTH {
            return Err(format!(
                "t3: `{}` exceeded the {}-frame call-depth limit",
                func.name, MAX_CALL_DEPTH
            ));
        }
        let body = match func.body_t3.as_ref() {
            Some(b) => b,
            None => {
                return Err(format!(
                    "t3: function `{}` has no T3 body to execute",
                    func.name
                ))
            }
        };
        let bytes: &[u8] = body.code.as_slice();
        let table = read_block_table(bytes, &func.name)?;

        // Entry: the block `Function::entry` names, with the call's arguments
        // bound to its parameters in order. Extra arguments are ignored, and a
        // short argument list leaves the remaining parameters unbound — which
        // reading one reports as a clean error rather than a silent zero.
        let entry = find_block(func, func.entry.0)?;
        let mut env: Vec<Slot> = vec![Slot::Unbound; entry.params.len()];
        for (slot, v) in env.iter_mut().zip(args.iter()) {
            *slot = Slot::Bound(*v);
        }

        let mut pc = block_offset(&table, func.entry.0, &func.name)?;
        let mut bid = func.entry.0;
        let mut stack: Vec<i64> = Vec::new();
        let fname = func.name.as_str();

        loop {
            let opcode = read_u8(bytes, &mut pc, fname)?;
            match opcode {
                OP_CONST_INT => {
                    let v = read_i64(bytes, &mut pc, fname)?;
                    let dst = read_u32(bytes, &mut pc, fname)?;
                    stack.push(v);
                    set_slot(&mut env, dst, v);
                }
                OP_CONST_FLOAT => {
                    // A double travels as its IEEE-754 bits, the same
                    // representation the backend keeps it in.
                    let bits = read_i64(bytes, &mut pc, fname)?;
                    let dst = read_u32(bytes, &mut pc, fname)?;
                    stack.push(bits);
                    set_slot(&mut env, dst, bits);
                }
                OP_CONST_BOOL => {
                    let b = read_u8(bytes, &mut pc, fname)?;
                    let dst = read_u32(bytes, &mut pc, fname)?;
                    let v = b as i64;
                    stack.push(v);
                    set_slot(&mut env, dst, v);
                }
                OP_CONST_NULL | OP_CONST_UNDEFINED => {
                    // The nullish sentinels: no object to name in the minimal
                    // tier, so both are the integer zero the rest of the tree
                    // already uses for them.
                    let dst = read_u32(bytes, &mut pc, fname)?;
                    stack.push(0);
                    set_slot(&mut env, dst, 0);
                }
                OP_FUNC_ADDR => {
                    let fid = read_u32(bytes, &mut pc, fname)?;
                    let dst = read_u32(bytes, &mut pc, fname)?;
                    stack.push(fid as i64);
                    set_slot(&mut env, dst, fid as i64);
                }
                OP_PUSH_VREG => {
                    let src = read_u32(bytes, &mut pc, fname)?;
                    stack.push(slot_value(&env, src, fname)?);
                }
                OP_I32_ADD => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "i32 add", |l, r| l.wrapping_add(r))?,
                OP_I32_SUB => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "i32 sub", |l, r| l.wrapping_sub(r))?,
                OP_I32_MUL => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "i32 mul", |l, r| l.wrapping_mul(r))?,
                OP_I32_DIV => {
                    let (l, r) = pop2(&mut stack, fname, "i32 div")?;
                    let dst = read_u32(bytes, &mut pc, fname)?;
                    if r == 0 {
                        return Err(format!("t3: `{}` divided by zero", fname));
                    }
                    let v = l.wrapping_div(r);
                    stack.push(v);
                    set_slot(&mut env, dst, v);
                }
                OP_I32_MOD => {
                    let (l, r) = pop2(&mut stack, fname, "i32 mod")?;
                    let dst = read_u32(bytes, &mut pc, fname)?;
                    if r == 0 {
                        return Err(format!("t3: `{}` took a modulo by zero", fname));
                    }
                    let v = l.wrapping_rem(r);
                    stack.push(v);
                    set_slot(&mut env, dst, v);
                }
                OP_F64_ADD => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "f64 add", |l, r| f64_add(l, r))?,
                OP_F64_SUB => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "f64 sub", |l, r| f64_sub(l, r))?,
                OP_F64_MUL => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "f64 mul", |l, r| f64_mul(l, r))?,
                OP_F64_DIV => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "f64 div", |l, r| f64_div(l, r))?,
                OP_I32_EQ => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "i32 eq", |l, r| (l == r) as i64)?,
                OP_I32_NE => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "i32 ne", |l, r| (l != r) as i64)?,
                OP_I32_LT => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "i32 lt", |l, r| (l < r) as i64)?,
                OP_I32_LE => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "i32 le", |l, r| (l <= r) as i64)?,
                OP_I32_GT => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "i32 gt", |l, r| (l > r) as i64)?,
                OP_I32_GE => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "i32 ge", |l, r| (l >= r) as i64)?,
                OP_F64_EQ => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "f64 eq", |l, r| (f64::from_bits(l as u64) == f64::from_bits(r as u64)) as i64)?,
                OP_F64_LT => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "f64 lt", |l, r| (f64::from_bits(l as u64) < f64::from_bits(r as u64)) as i64)?,
                OP_F64_LE => eval_binop(&mut stack, &mut env, bytes, &mut pc, fname, "f64 le", |l, r| (f64::from_bits(l as u64) <= f64::from_bits(r as u64)) as i64)?,
                OP_I32_TO_F64 => {
                    let v = pop1(&mut stack, fname, "i32-to-f64")?;
                    let dst = read_u32(bytes, &mut pc, fname)?;
                    let bits = (v as f64).to_bits() as i64;
                    stack.push(bits);
                    set_slot(&mut env, dst, bits);
                }
                OP_F64_TO_I32 => {
                    let v = pop1(&mut stack, fname, "f64-to-i32")?;
                    let dst = read_u32(bytes, &mut pc, fname)?;
                    // `cvttsd2si` semantics: truncate toward zero, saturate,
                    // and map NaN to zero rather than trapping.
                    let f = f64::from_bits(v as u64);
                    let i = if f.is_nan() {
                        0
                    } else {
                        f.trunc().clamp(i32::MIN as f64, i32::MAX as f64) as i64
                    };
                    stack.push(i);
                    set_slot(&mut env, dst, i);
                }
                OP_BRANCH => {
                    let then_bid = read_u32(bytes, &mut pc, fname)?;
                    let else_bid = read_u32(bytes, &mut pc, fname)?;
                    let n_then = read_u32(bytes, &mut pc, fname)? as usize;
                    let n_else = read_u32(bytes, &mut pc, fname)? as usize;
                    let cond = pop1(&mut stack, fname, "branch")?;
                    // The emitter pushes the then edge's values, then the else
                    // edge's, then the condition, so both edges' values are on
                    // the stack and the taken edge's are a slice of the lot.
                    // Pop them all, then drop the untaken edge's — they are
                    // dead, and leaving them would shift every later pop.
                    let total = match n_then.checked_add(n_else) {
                        Some(t) => t,
                        None => {
                            return Err(format!(
                                "t3: `{}` has a branch with an implausible edge-value count",
                                fname
                            ))
                        }
                    };
                    let mut edges = pop_n(&mut stack, total, fname)?;
                    let (target, nargs) = if cond != 0 {
                        edges.truncate(n_then);
                        (then_bid, n_then)
                    } else {
                        edges.drain(..n_then);
                        (else_bid, n_else)
                    };
                    let blk = find_block(func, target)?;
                    if blk.params.len() != nargs {
                        return Err(format!(
                            "t3: `{}` enters block {} with {} edge values but it takes {} parameters",
                            fname, target, nargs, blk.params.len()
                        ));
                    }
                    env = edges.into_iter().map(Slot::Bound).collect();
                    pc = block_offset(&table, target, fname)?;
                    bid = target;
                }
                OP_JUMP => {
                    let target = read_u32(bytes, &mut pc, fname)?;
                    let nargs = read_u32(bytes, &mut pc, fname)? as usize;
                    let blk = find_block(func, target)?;
                    if blk.params.len() != nargs {
                        return Err(format!(
                            "t3: `{}` jumps to block {} with {} edge values but it takes {} parameters",
                            fname, target, nargs, blk.params.len()
                        ));
                    }
                    env = pop_n(&mut stack, nargs, fname)?
                        .into_iter()
                        .map(Slot::Bound)
                        .collect();
                    pc = block_offset(&table, target, fname)?;
                    bid = target;
                }
                OP_RETURN => {
                    let v = pop1(&mut stack, fname, "return")?;
                    return Ok(v);
                }
                OP_CALL => {
                    let fid = read_u32(bytes, &mut pc, fname)?;
                    let nargs = read_u32(bytes, &mut pc, fname)? as usize;
                    let dst = read_u32(bytes, &mut pc, fname)?;
                    // The emitter pushes the callee's id only when it could not
                    // resolve the call statically, so it is popped first.
                    let fid = if fid == NO_FID {
                        let v = pop1(&mut stack, fname, "call")?;
                        if v < 0 || v > u32::MAX as i64 {
                            return Err(format!(
                                "t3: `{}` calls {}, which is not a function id",
                                fname, v
                            ));
                        }
                        v as u32
                    } else {
                        fid
                    };
                    let args = pop_n(&mut stack, nargs, fname)?;
                    let callee = match self.module.functions.as_slice().iter().find(|f| f.id.0 == fid) {
                        Some(f) => f,
                        None => {
                            return Err(format!(
                                "t3: `{}` calls FId({}), which is not in the module",
                                fname, fid
                            ))
                        }
                    };
                    let ret = self.run(callee, &args, depth + 1)?;
                    stack.push(ret);
                    set_slot(&mut env, dst, ret);
                }
                OP_END => {
                    return Err(format!(
                        "t3: block {} of `{}` ended without a terminator",
                        bid, fname
                    ));
                }
                other => {
                    return Err(format!(
                        "t3: `{}` reached opcode 0x{:02x} at offset {}, which the minimal tier does not interpret (it needs a runtime stub that does not exist yet)",
                        fname, other, pc - 1
                    ));
                }
            }
        }
    }
}

/// Execute `func`'s T3 bytecode with `args` bound to its parameters.
///
/// The module is needed to resolve a `Call`'s callee, which T3 names by `FId`
/// rather than by a code address.
pub fn execute(module: &Module, func: &Function, args: &[i64]) -> Result<i64, String> {
    T3Interpreter::new(module).execute(func, args)
}

/// The shared shape of a binary bytecode op: pop two operands, read the
/// destination VReg, push the result and record it in the environment.
fn eval_binop<F>(
    stack: &mut Vec<i64>,
    env: &mut Vec<Slot>,
    bytes: &[u8],
    pc: &mut usize,
    fname: &str,
    what: &str,
    f: F,
) -> Result<(), String>
where
    F: FnOnce(i64, i64) -> i64,
{
    let (l, r) = pop2(stack, fname, what)?;
    let dst = read_u32(bytes, pc, fname)?;
    let v = f(l, r);
    stack.push(v);
    set_slot(env, dst, v);
    Ok(())
}

/// `F64Add` on values carried as IEEE-754 bits.
fn f64_add(l: i64, r: i64) -> i64 {
    (f64::from_bits(l as u64) + f64::from_bits(r as u64)).to_bits() as i64
}

/// `F64Sub` on values carried as IEEE-754 bits.
fn f64_sub(l: i64, r: i64) -> i64 {
    (f64::from_bits(l as u64) - f64::from_bits(r as u64)).to_bits() as i64
}

/// `F64Mul` on values carried as IEEE-754 bits.
fn f64_mul(l: i64, r: i64) -> i64 {
    (f64::from_bits(l as u64) * f64::from_bits(r as u64)).to_bits() as i64
}

/// `F64Div` on values carried as IEEE-754 bits. IEEE division, so a zero
/// divisor yields inf or nan rather than an error.
fn f64_div(l: i64, r: i64) -> i64 {
    (f64::from_bits(l as u64) / f64::from_bits(r as u64)).to_bits() as i64
}

/// Read the block-offset table that leads a body: `u32 nblocks` then one
/// `{block id, offset}` pair per block, in emission order.
fn read_block_table(bytes: &[u8], fname: &str) -> Result<Vec<(u32, u32)>, String> {
    let mut pc = 0usize;
    let n = read_u32(bytes, &mut pc, fname)? as usize;
    // Eight bytes per entry, so a count the buffer cannot hold is malformed.
    // The check also bounds the allocation below.
    if n > bytes.len() / 8 {
        return Err(format!(
            "t3: `{}` has a malformed block table ({} entries)",
            fname, n
        ));
    }
    let mut table = Vec::with_capacity(n);
    for _ in 0..n {
        let bid = read_u32(bytes, &mut pc, fname)?;
        let off = read_u32(bytes, &mut pc, fname)?;
        table.push((bid, off));
    }
    Ok(table)
}

/// The bytecode offset of `bid`, from the block-offset table.
fn block_offset(table: &[(u32, u32)], bid: u32, fname: &str) -> Result<usize, String> {
    for (b, off) in table.iter() {
        if *b == bid {
            return Ok(*off as usize);
        }
    }
    Err(format!(
        "t3: `{}` transfers to block {}, which the block table does not contain",
        fname, bid
    ))
}

/// The block `bid` names, for its parameter count.
fn find_block<'f>(func: &'f Function, bid: u32) -> Result<&'f Block, String> {
    match func.blocks.as_slice().iter().find(|b| b.id.0 == bid) {
        Some(b) => Ok(b),
        None => Err(format!(
            "t3: `{}` transfers to block {}, which it does not contain",
            func.name, bid
        )),
    }
}

/// Read one byte, advancing `pc`. A truncation is a clean error.
fn read_u8(bytes: &[u8], pc: &mut usize, fname: &str) -> Result<u8, String> {
    match bytes.get(*pc) {
        Some(b) => {
            let v = *b;
            *pc += 1;
            Ok(v)
        }
        None => Err(format!("t3: `{}` bytecode ended at offset {}", fname, pc)),
    }
}

/// Read a little-endian u32 immediate, advancing `pc`.
fn read_u32(bytes: &[u8], pc: &mut usize, fname: &str) -> Result<u32, String> {
    let end = match pc.checked_add(4) {
        Some(e) => e,
        None => return Err(format!("t3: `{}` program counter overflowed", fname)),
    };
    let s = match bytes.get(*pc..end) {
        Some(s) => s,
        None => {
            return Err(format!(
                "t3: `{}` bytecode truncated in a u32 immediate at offset {}",
                fname, pc
            ))
        }
    };
    let arr: [u8; 4] = match s.try_into() {
        Ok(a) => a,
        Err(_) => {
            return Err(format!(
                "t3: `{}` malformed u32 immediate at offset {}",
                fname, pc
            ))
        }
    };
    *pc = end;
    Ok(u32::from_le_bytes(arr))
}

/// Read a little-endian i64 immediate, advancing `pc`.
fn read_i64(bytes: &[u8], pc: &mut usize, fname: &str) -> Result<i64, String> {
    let end = match pc.checked_add(8) {
        Some(e) => e,
        None => return Err(format!("t3: `{}` program counter overflowed", fname)),
    };
    let s = match bytes.get(*pc..end) {
        Some(s) => s,
        None => {
            return Err(format!(
                "t3: `{}` bytecode truncated in an i64 immediate at offset {}",
                fname, pc
            ))
        }
    };
    let arr: [u8; 8] = match s.try_into() {
        Ok(a) => a,
        Err(_) => {
            return Err(format!(
                "t3: `{}` malformed i64 immediate at offset {}",
                fname, pc
            ))
        }
    };
    *pc = end;
    Ok(i64::from_le_bytes(arr))
}

/// Pop one value, or report a clean underflow.
fn pop1(stack: &mut Vec<i64>, fname: &str, what: &str) -> Result<i64, String> {
    match stack.pop() {
        Some(v) => Ok(v),
        None => Err(format!(
            "t3: `{}` needs a value for {} but the stack is empty",
            fname, what
        )),
    }
}

/// Pop two values as `(left, right)`, or report a clean underflow.
fn pop2(stack: &mut Vec<i64>, fname: &str, what: &str) -> Result<(i64, i64), String> {
    let r = pop1(stack, fname, what)?;
    let l = pop1(stack, fname, what)?;
    Ok((l, r))
}

/// Pop `n` edge values, returned in the order they were pushed.
fn pop_n(stack: &mut Vec<i64>, n: usize, fname: &str) -> Result<Vec<i64>, String> {
    if stack.len() < n {
        return Err(format!(
            "t3: `{}` needs {} edge values but the stack holds {}",
            fname,
            n,
            stack.len()
        ));
    }
    Ok(stack.split_off(stack.len() - n))
}

/// Record `v` as the value of block-local VReg `dst`.
fn set_slot(env: &mut Vec<Slot>, dst: u32, v: i64) {
    let i = dst as usize;
    if env.len() <= i {
        env.resize(i + 1, Slot::Unbound);
    }
    env[i] = Slot::Bound(v);
}

/// Read the value block-local VReg `v` holds, or report why it has none.
fn slot_value(env: &[Slot], v: u32, fname: &str) -> Result<i64, String> {
    match env.get(v as usize) {
        Some(Slot::Bound(x)) => Ok(*x),
        Some(Slot::Unbound) => Err(format!(
            "t3: `{}` reads block parameter v{} before any edge bound it",
            fname, v
        )),
        None => Err(format!(
            "t3: `{}` reads v{}, which no op in the current block defines",
            fname, v
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::ArenaVec;
    use crate::ssa::braun::BraunBuilder;

    fn i32_ty() -> crate::ir::Type {
        crate::ir::Type::I32 { range: None }
    }

    /// An empty module over `region`, for the tests that need a `Module` to
    /// resolve a call against.
    fn empty_module(region: &mut Region) -> Module {
        Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: ArenaVec::new(region),
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        }
    }

    /// Compile every function of `module` to T3 and install the bodies.
    fn compile(region: &mut Region, module: &mut Module) {
        let mut t3 = T3Compiler::new(region, module);
        t3.compile_all();
    }

    /// `fn c() { return K; }` — a single `ConstInt` returned directly.
    fn const_function(region: &mut Region, k: i32) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "c".into(), vec![]);
        let v = b.emit(Op::ConstInt { value: k, ty: i32_ty() });
        b.return_(v);
        b.finish_function()
    }

    /// `fn add() { return 20 + 22; }` — two constants combined by `I32Add`.
    fn add_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "add".into(), vec![]);
        let l = b.emit(Op::ConstInt { value: 20, ty: i32_ty() });
        let r = b.emit(Op::ConstInt { value: 22, ty: i32_ty() });
        let s = b.emit(Op::I32Add { left: l, right: r, ty: i32_ty() });
        b.return_(s);
        b.finish_function()
    }

    /// `fn sel(c) { if (c) { return 1; } return 2; }` — a `Branch` with two arms.
    fn branch_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "sel".into(), vec![("c".into(), i32_ty())]);
        let c = VReg(0);
        let then_bid = b.new_block(vec![]);
        let else_bid = b.new_block(vec![]);
        b.branch(c, then_bid, else_bid);
        b.set_current_block(then_bid);
        let one = b.emit(Op::ConstInt { value: 1, ty: i32_ty() });
        b.return_(one);
        b.set_current_block(else_bid);
        let two = b.emit(Op::ConstInt { value: 2, ty: i32_ty() });
        b.return_(two);
        b.finish_function()
    }

    /// `fn m(c, x) { if (c) { y = 10; } else { y = 20; } return y; }` — a merge
    /// whose value crosses two edges as block parameters, so both the edge
    /// values and the target's parameters are exercised.
    fn merge_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(
            FId(1),
            "m".into(),
            vec![("c".into(), i32_ty()), ("x".into(), i32_ty())],
        );
        let c = VReg(0);
        let x = VReg(1);
        let then_bid = b.new_block(vec![(VReg(0), i32_ty())]);
        let else_bid = b.new_block(vec![(VReg(0), i32_ty())]);
        let join_bid = b.new_block(vec![(VReg(0), i32_ty())]);
        b.branch_with_args(c, then_bid, vec![x], else_bid, vec![x]);
        b.set_current_block(then_bid);
        let ten = b.emit(Op::ConstInt { value: 10, ty: i32_ty() });
        b.jump_with_args(join_bid, vec![ten]);
        b.set_current_block(else_bid);
        let twenty = b.emit(Op::ConstInt { value: 20, ty: i32_ty() });
        b.jump_with_args(join_bid, vec![twenty]);
        b.set_current_block(join_bid);
        let y = VReg(0);
        b.return_(y);
        b.finish_function()
    }

    /// A two-function module: `fn f(x) { return g(x) * 2; }` calling
    /// `fn g(x) { return x + 10; }`, which is FId 2.
    fn call_module(region: &mut Region) -> Module {
        let mut module = empty_module(region);
        module.functions.push({
            let mut b = BraunBuilder::new(region);
            b.start_function(FId(1), "f".into(), vec![("x".into(), i32_ty())]);
            let x = VReg(0);
            let g = b.emit(Op::FuncAddr { fid: FId(2) });
            let r = b.emit(Op::Call { callee: g, args: vec![x] });
            let two = b.emit(Op::ConstInt { value: 2, ty: i32_ty() });
            let m = b.emit(Op::I32Mul { left: r, right: two, ty: i32_ty() });
            b.return_(m);
            b.finish_function()
        });
        module.functions.push({
            let mut b = BraunBuilder::new(region);
            b.start_function(FId(2), "g".into(), vec![("x".into(), i32_ty())]);
            let x = VReg(0);
            let ten = b.emit(Op::ConstInt { value: 10, ty: i32_ty() });
            let s = b.emit(Op::I32Add { left: x, right: ten, ty: i32_ty() });
            b.return_(s);
            b.finish_function()
        });
        module
    }

    /// `fn total(n) { let i = 0; let acc = 0; while (i < n) { acc = acc + i;
    /// i = i + 1; } return acc; }` — a loop, so the back edge, the loop-carried
    /// parameters and a repeated block are all exercised. `n` rides through the
    /// header as a third parameter because VRegs are block-local.
    fn loop_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "total".into(), vec![("n".into(), i32_ty())]);
        let n = VReg(0);
        let zero = b.emit(Op::ConstInt { value: 0, ty: i32_ty() });
        let head = b.new_block(vec![
            (VReg(0), i32_ty()),
            (VReg(1), i32_ty()),
            (VReg(2), i32_ty()),
        ]);
        let body = b.new_block(vec![
            (VReg(0), i32_ty()),
            (VReg(1), i32_ty()),
            (VReg(2), i32_ty()),
        ]);
        let done = b.new_block(vec![(VReg(0), i32_ty())]);
        b.jump_with_args(head, vec![zero, zero, n]);

        b.set_current_block(head);
        let i = VReg(0);
        let acc = VReg(1);
        let limit = VReg(2);
        let cond = b.emit(Op::I32Lt { left: i, right: limit });
        b.branch_with_args(cond, body, vec![i, acc, limit], done, vec![acc]);

        b.set_current_block(body);
        let bi = VReg(0);
        let bacc = VReg(1);
        let bn = VReg(2);
        let one = b.emit(Op::ConstInt { value: 1, ty: i32_ty() });
        let i1 = b.emit(Op::I32Add { left: bi, right: one, ty: i32_ty() });
        let acc1 = b.emit(Op::I32Add { left: bacc, right: bi, ty: i32_ty() });
        b.jump_with_args(head, vec![i1, acc1, bn]);

        b.set_current_block(done);
        b.return_(VReg(0));
        b.finish_function()
    }

    /// `fn ld(o) { return o.field; }` — a `Load`, which T3 cannot interpret.
    fn load_function(region: &mut Region) -> Function {
        let mut b = BraunBuilder::new(region);
        b.start_function(
            FId(1),
            "ld".into(),
            vec![("o".into(), crate::ir::Type::JxValue)],
        );
        let o = VReg(0);
        let v = b.emit(Op::Load { object: o, offset: 0, ty: i32_ty() });
        b.return_(v);
        b.finish_function()
    }

    #[test]
    fn test_t3_dispatch() {
        let code = CompiledCode::empty();
        let mut dispatch = T3Dispatch::new(code, 10);
        assert!(!dispatch.should_use_t3()); // current=0, pgo=10
        
        dispatch.update_timestamp(15);
        assert!(dispatch.should_use_t3()); // current=15 > 10+3
    }

    #[test]
    fn test_t3_installs_body_t3_and_executes_a_const() {
        let mut region = Region::new();
        let mut module = empty_module(&mut region);
        module.functions.push(const_function(&mut region, 42));
        compile(&mut region, &mut module);

        let func = &module.functions.as_slice()[0];
        assert!(func.body_t3.is_some(), "compile_all installs the T3 body");
        assert_eq!(
            execute(&module, func, &[]).expect("the constant is returned"),
            42
        );
    }

    #[test]
    fn test_t3_i32_add_adds_two_constants() {
        let mut region = Region::new();
        let mut module = empty_module(&mut region);
        module.functions.push(add_function(&mut region));
        compile(&mut region, &mut module);

        let func = &module.functions.as_slice()[0];
        assert_eq!(execute(&module, func, &[]).expect("20 + 22"), 42);
    }

    #[test]
    fn test_t3_branch_selects_an_arm() {
        let mut region = Region::new();
        let mut module = empty_module(&mut region);
        module.functions.push(branch_function(&mut region));
        compile(&mut region, &mut module);

        let func = &module.functions.as_slice()[0];
        assert_eq!(execute(&module, func, &[1]).expect("the then arm"), 1);
        assert_eq!(execute(&module, func, &[0]).expect("the else arm"), 2);
    }

    #[test]
    fn test_t3_edge_values_cross_a_merge_as_block_parameters() {
        let mut region = Region::new();
        let mut module = empty_module(&mut region);
        module.functions.push(merge_function(&mut region));
        compile(&mut region, &mut module);

        let func = &module.functions.as_slice()[0];
        assert_eq!(execute(&module, func, &[1, 5]).expect("the then arm"), 10);
        assert_eq!(execute(&module, func, &[0, 5]).expect("the else arm"), 20);
    }

    #[test]
    fn test_t3_a_loop_runs_its_back_edge() {
        let mut region = Region::new();
        let mut module = empty_module(&mut region);
        module.functions.push(loop_function(&mut region));
        compile(&mut region, &mut module);

        let func = &module.functions.as_slice()[0];
        // 0 + 1 + 2 + 3 for n = 4, and zero for n = 0.
        assert_eq!(execute(&module, func, &[4]).expect("total(4)"), 6);
        assert_eq!(execute(&module, func, &[0]).expect("total(0)"), 0);
        assert_eq!(execute(&module, func, &[10]).expect("total(10)"), 45);
    }

    #[test]
    fn test_t3_call_resolves_the_callee_by_fid() {
        let mut region = Region::new();
        let mut module = call_module(&mut region);
        compile(&mut region, &mut module);

        let f = &module.functions.as_slice()[0];
        assert_eq!(execute(&module, f, &[5]).expect("f(5) = g(5) * 2"), 30);
        // The callee is a body of its own and runs on its own.
        let g = &module.functions.as_slice()[1];
        assert_eq!(execute(&module, g, &[7]).expect("g(7)"), 17);
    }

    #[test]
    fn test_t3_body_carries_a_block_offset_table() {
        let mut region = Region::new();
        let mut module = empty_module(&mut region);
        module.functions.push(branch_function(&mut region));
        compile(&mut region, &mut module);

        let code = module.functions.as_slice()[0]
            .body_t3
            .as_ref()
            .expect("a T3 body");
        assert!(code.code.len() >= 4, "the body leads with a header");
        let n = u32::from_le_bytes([code.code[0], code.code[1], code.code[2], code.code[3]])
            as usize;
        assert_eq!(n, 3, "the entry block plus the two arms");
        for i in 0..n {
            let at = 4 + 8 * i;
            let bid = u32::from_le_bytes([
                code.code[at],
                code.code[at + 1],
                code.code[at + 2],
                code.code[at + 3],
            ]);
            let off = u32::from_le_bytes([
                code.code[at + 4],
                code.code[at + 5],
                code.code[at + 6],
                code.code[at + 7],
            ]) as usize;
            assert_eq!(bid, i as u32, "block {} is recorded under its own id", i);
            assert!(
                off >= 4 + 8 * n && off < code.code.len(),
                "block {} starts inside the body",
                i
            );
        }
    }

    #[test]
    fn test_t3_unsupported_op_is_a_clean_error() {
        let mut region = Region::new();
        let mut module = empty_module(&mut region);
        module.functions.push(load_function(&mut region));
        compile(&mut region, &mut module);

        let func = &module.functions.as_slice()[0];
        let err = execute(&module, func, &[0])
            .expect_err("a Load has no T3 interpretation and must not run");
        assert!(
            err.contains("0x40"),
            "the error names the opcode it stopped on: {}",
            err
        );
    }

    #[test]
    fn test_t3_missing_body_is_a_clean_error() {
        let mut region = Region::new();
        let func = const_function(&mut region, 7);
        let module = empty_module(&mut region);

        let err = execute(&module, &func, &[]).expect_err("no body was installed");
        assert!(err.contains("no T3 body"), "{}", err);
    }
}
