//! Common test utilities for M3 differential testing.

use jx_ir::vm::{Interpreter, BytecodeModule};
use jx_ir::backend::x86_64::{X86Codegen, make_executable};
use jx_ir::reference::interpreter::{Value};
use jx_ir::ssa::braun::{CompiledCode};
use jx_ir::region::Region;
use jx_ir::frontend;
use jx_ir::lower::{BytecodeLowerer, AstLowerer};

/// Result of running a function through either path.
#[derive(Debug, Clone, PartialEq)]
pub enum RunResult {
    ResultValue(Value),
    Error(String),
    Trap(u32),
}

/// MetalHarness — runs bytecode through both generic and native paths.
pub struct MetalHarness {
    /// The generic bytecode interpreter.
    pub vm: Interpreter,
    /// Compiled native function entry point (if compiled).
    pub native_func: Option<extern "C" fn(*mut u8, *mut u8) -> u64>,
    /// The compiled code object (kept alive for the executable mapping).
    pub compiled_code: Option<CompiledCode>,
    /// Function ID that was compiled.
    pub compiled_func_id: Option<u32>,
    /// Original bytecode module for generic execution.
    pub bytecode_module: Option<BytecodeModule>,
    /// Region for SSA compilation (must outlive compiled code).
    pub ssa_region: Option<Region>,
}

impl MetalHarness {
    /// Create a new harness with a fresh interpreter.
    pub fn new() -> Self {
        MetalHarness {
            vm: Interpreter::new(),
            native_func: None,
            compiled_code: None,
            compiled_func_id: None,
            bytecode_module: None,
            ssa_region: None,
        }
    }

    /// Load a source program, lowering to bytecode for generic execution.
    pub fn load_source(&mut self, src: &str) -> Result<(), String> {
        // Parse and lower to bytecode for generic execution
        let prog = frontend::parse(src)?;
        let lowered = BytecodeLowerer::lower_program(&prog)?;
        self.bytecode_module = Some(lowered.module);
        self.vm = Interpreter::new();
        Ok(())
    }

    /// Compile the entry function to native code using the x86-64 backend.
    pub fn compile_native(&mut self, src: &str) -> Result<(), String> {
        // Parse and lower to SSA for native execution
        let prog = frontend::parse(src)?;
        let mut region = Region::new();
        let lowered = AstLowerer::new(&mut region).lower_program(&prog)?;
        
        // Compile all functions
        let mut compiled = Vec::with_capacity(lowered.functions.len());
        for f in &lowered.functions {
            compiled.push(X86Codegen::new(&mut region, f).compile());
        }
        
        // Patch cross-function calls
        let entries: Vec<*const u8> =
            compiled.iter().map(|c| c.entry_ptr() as *const u8).collect();
        for code in &mut compiled {
            let patches = std::mem::take(&mut code.func_patches);
            for (offset, fid) in patches {
                let idx = (fid as usize).saturating_sub(1);
                if let Some(&target) = entries.get(idx) {
                    code.patch_func_addr(offset, target);
                }
            }
        }
        
        // Patch globals
        let globals: Vec<i64> = vec![0; lowered.global_slots.max(1)];
        let globals_base = Box::leak(globals.into_boxed_slice()).as_ptr() as *const u8;
        for code in &mut compiled {
            let patches = std::mem::take(&mut code.global_patches);
            for offset in patches {
                code.patch_global_addr(offset, globals_base);
            }
        }
        
        // The entry function is at index 0 (main)
        let entry_code = compiled.into_iter().next().ok_or("No functions compiled")?;
        let code_ptr = make_executable(&entry_code.code);
        if code_ptr.is_null() {
            return Err("Failed to make code executable".into());
        }

        let native_func: extern "C" fn(*mut u8, *mut u8) -> u64 = unsafe {
            std::mem::transmute(code_ptr)
        };

        self.native_func = Some(native_func);
        self.compiled_code = Some(entry_code);
        self.compiled_func_id = Some(0);
        self.ssa_region = Some(region);

        Ok(())
    }

    /// Run the entry function through the generic bytecode interpreter.
    pub fn run_generic(&mut self) -> Result<Value, String> {
        let module = self.bytecode_module.as_ref()
            .ok_or("No module loaded. Call load_source first.")?;
        self.vm.run(module)
    }

    /// Run the entry function through the native code path (integer return).
    pub fn run_native(&mut self) -> Result<Value, String> {
        let _native_func = self.native_func
            .ok_or("No native function compiled. Call compile_native first.")?;

        if let Some(ref compiled) = self.compiled_code {
            let result = unsafe { compiled.call_i64() };
            return Ok(u64_to_value(result as u64));
        }

        Err("Native call not supported".into())
    }

    /// Run the entry function through the native code path (float return).
    /// The x86-64 backend returns float values as raw bits in RAX (not XMM0 per ABI),
    /// so we call as i64 and reinterpret the bits.
    pub fn run_native_f64(&mut self) -> Result<Value, String> {
        if let Some(ref compiled) = self.compiled_code {
            let result = unsafe { compiled.call_i64() };
            let bits = result as u64;
            let f = f64::from_bits(bits);
            return Ok(Value::Float(f));
        }

        Err("Native call not supported".into())
    }

    /// Assert that generic and native execution produce identical results.
    pub fn assert_equal(&mut self) -> Result<(), String> {
        let generic_result = self.run_generic()?;
        let native_result = self.run_native()?;

        if !values_equal(&generic_result, &native_result) {
            return Err(format!(
                "Results differ: generic={:?}, native={:?}",
                generic_result, native_result
            ));
        }

        Ok(())
    }

    /// Assert that generic and native execution produce identical results (float return).
    pub fn assert_equal_f64(&mut self) -> Result<(), String> {
        let generic_result = self.run_generic()?;
        let native_result = self.run_native_f64()?;

        if !values_equal(&generic_result, &native_result) {
            return Err(format!(
                "Results differ: generic={:?}, native={:?}",
                generic_result, native_result
            ));
        }

        Ok(())
    }
}

impl Default for MetalHarness {
    fn default() -> Self {
        Self::new()
    }
}

/// Compare two Values for equality (handling NaN, -0.0, etc.)
pub fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::Float(a), Value::Float(b)) => {
            if a.is_nan() && b.is_nan() {
                true
            } else if *a == 0.0 && *b == 0.0 {
                a.signum() == b.signum()
            } else {
                a == b
            }
        }
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::String(a), Value::String(b)) => a == b,
        (Value::Null, Value::Null) => true,
        (Value::Undefined, Value::Undefined) => true,
        (Value::Object(a), Value::Object(b)) => a.0 == b.0,
        (Value::Closure { func: a, .. }, Value::Closure { func: b, .. }) => a == b,
        (Value::TdzSentinel, Value::TdzSentinel) => true,
        _ => false,
    }
}

/// Convert u64 to Value (for native return values).
fn u64_to_value(v: u64) -> Value {
    Value::Int(v as i32)
}

/// Build a simple test module for harness testing (legacy, kept for compatibility).
pub fn build_test_module() -> BytecodeModule {
    let func = jx_ir::vm::BytecodeFunction {
        name: "test".to_string(),
        param_count: 0,
        register_count: 1,
        constants: vec![jx_ir::vm::Constant::Int(42)],
        blocks: vec![jx_ir::vm::Block {
            instrs: vec![
                jx_ir::vm::opcodes::Instr::Const { dst: 0, k: 0 },
                jx_ir::vm::opcodes::Instr::Ret { val: 0 },
            ],
        }],
        handlers: Vec::new(),
        markers: vec![],
        src_map: Vec::new(),
    };

    BytecodeModule::new(vec![func], 0)
}

/// Build a test module with arithmetic (legacy, kept for compatibility).
pub fn build_arith_module() -> BytecodeModule {
    let func = jx_ir::vm::BytecodeFunction {
        name: "arith".to_string(),
        param_count: 0,
        register_count: 4,
        constants: vec![jx_ir::vm::Constant::Int(1), jx_ir::vm::Constant::Int(2), jx_ir::vm::Constant::Int(3)],
        blocks: vec![jx_ir::vm::Block {
            instrs: vec![
                jx_ir::vm::opcodes::Instr::Const { dst: 0, k: 0 },
                jx_ir::vm::opcodes::Instr::Const { dst: 1, k: 1 },
                jx_ir::vm::opcodes::Instr::Const { dst: 2, k: 2 },
                jx_ir::vm::opcodes::Instr::Mul { dst: 3, a: 1, b: 2 },
                jx_ir::vm::opcodes::Instr::Add { dst: 0, a: 0, b: 3 },
                jx_ir::vm::opcodes::Instr::Ret { val: 0 },
            ],
        }],
        handlers: Vec::new(),
        markers: vec![
            jx_ir::vm::Marker { pc: jx_ir::vm::Pc::new(0, 3), kind: jx_ir::vm::MarkerKind::Alloc },
            jx_ir::vm::Marker { pc: jx_ir::vm::Pc::new(0, 3), kind: jx_ir::vm::MarkerKind::Call },
            jx_ir::vm::Marker { pc: jx_ir::vm::Pc::new(0, 4), kind: jx_ir::vm::MarkerKind::Alloc },
            jx_ir::vm::Marker { pc: jx_ir::vm::Pc::new(0, 4), kind: jx_ir::vm::MarkerKind::Call },
        ],
        src_map: Vec::new(),
    };

    BytecodeModule::new(vec![func], 0)
}

/// Build a test module with a function call (legacy, kept for compatibility).
pub fn build_call_module() -> BytecodeModule {
    let callee = jx_ir::vm::BytecodeFunction {
        name: "callee".to_string(),
        param_count: 0,
        register_count: 1,
        constants: vec![jx_ir::vm::Constant::Int(42)],
        blocks: vec![jx_ir::vm::Block {
            instrs: vec![
                jx_ir::vm::opcodes::Instr::Const { dst: 0, k: 0 },
                jx_ir::vm::opcodes::Instr::Ret { val: 0 },
            ],
        }],
        handlers: Vec::new(),
        markers: vec![],
        src_map: Vec::new(),
    };

    let caller = jx_ir::vm::BytecodeFunction {
        name: "caller".to_string(),
        param_count: 0,
        register_count: 2,
        constants: vec![],
        blocks: vec![jx_ir::vm::Block {
            instrs: vec![
                jx_ir::vm::opcodes::Instr::Closure { dst: 0, fid: 0 },
                jx_ir::vm::opcodes::Instr::Call { callee: 0, args: vec![], dst: 1 },
                jx_ir::vm::opcodes::Instr::Ret { val: 1 },
            ],
        }],
        handlers: Vec::new(),
        markers: vec![
            jx_ir::vm::Marker { pc: jx_ir::vm::Pc::new(0, 0), kind: jx_ir::vm::MarkerKind::Alloc },
            jx_ir::vm::Marker { pc: jx_ir::vm::Pc::new(0, 1), kind: jx_ir::vm::MarkerKind::Alloc },
            jx_ir::vm::Marker { pc: jx_ir::vm::Pc::new(0, 1), kind: jx_ir::vm::MarkerKind::Call },
        ],
        src_map: Vec::new(),
    };

    BytecodeModule::new(vec![callee, caller], 1)
}