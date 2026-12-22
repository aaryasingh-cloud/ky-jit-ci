// JX-VM Bytecode Dispatcher — M4 Tier Dispatcher Refactor (BASELINE.md M4)
//
// Dispatches to JX-VM (bytecode interpreter). Manages compilation requests
// for background native compilation via the Metal backend.
//
// Per BASELINE M4: "Tier Dispatcher Refactor (execution paths ≠ compilation tiers).
// Dispatch to JX-VM (bytecode) + JX-Metal (native). Compilation policies:
// baseline native, optimizing native, adaptive recompilation."

use crate::reference::interpreter::Value;
use crate::vm::interpreter::Interpreter;
use crate::vm::bytecode::BytecodeModule;
use crate::artifact::selection::ProfileGuidedSelector;
use crate::backend::metal_dispatch::MetalDispatcher;
use std::collections::VecDeque;

/// Priority for a compilation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CompilationPriority {
    /// Background compilation (low priority, runs when idle)
    Background,
    /// Normal compilation (standard priority)
    Normal,
    /// Urgent compilation (high priority, e.g., OSR entry)
    Urgent,
}

/// What triggered the compilation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompilationTrigger {
    /// Function hit hot count threshold
    HotCount,
    /// Profile-guided optimization decision
    ProfileGuided,
    /// Explicit compilation request (e.g., from host API)
    Explicit,
    /// On-stack replacement entry point
    OsrEntry,
}

/// A request to compile a function to native code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompilationRequest {
    pub func_id: u32,
    pub priority: CompilationPriority,
    pub trigger: CompilationTrigger,
}

/// JX-VM Bytecode Dispatcher.
///
/// Executes bytecode via the interpreter and manages a queue of compilation
/// requests for the Metal backend to process.
pub struct VmDispatcher {
    pub interpreter: Interpreter,
    pub compilation_queue: VecDeque<CompilationRequest>,
    /// Maximum size of the compilation queue (prevents unbounded growth)
    max_queue_size: usize,
    /// Profile-guided selector for making compilation decisions
    profile_selector: ProfileGuidedSelector,
    /// Number of queued requests that produced a native variant
    compiled_native_count: usize,
    /// Number of queued requests that fell back to bytecode (compile error)
    failed_compile_count: usize,
    /// Error from the most recent failed compilation (fallback reason)
    last_compile_error: Option<String>,
}

impl VmDispatcher {
    /// Create a new VM dispatcher with the given interpreter.
    pub fn new(interpreter: Interpreter) -> Self {
        VmDispatcher {
            interpreter,
            compilation_queue: VecDeque::new(),
            max_queue_size: 1024,
            profile_selector: ProfileGuidedSelector::new(),
            compiled_native_count: 0,
            failed_compile_count: 0,
            last_compile_error: None,
        }
    }

    /// Create a new VM dispatcher with custom queue size.
    pub fn with_queue_size(interpreter: Interpreter, max_queue_size: usize) -> Self {
        VmDispatcher {
            interpreter,
            compilation_queue: VecDeque::new(),
            max_queue_size,
            profile_selector: ProfileGuidedSelector::new(),
            compiled_native_count: 0,
            failed_compile_count: 0,
            last_compile_error: None,
        }
    }

    /// Execute a function by func_id with the given arguments.
    ///
    /// Returns the result value or an error string.
    /// Note: This requires a BytecodeModule to be loaded in the interpreter.
    pub fn execute(&mut self, _func_id: u32, _args: &[Value]) -> Result<Value, String> {
        // The interpreter's run method requires a BytecodeModule.
        // In a real implementation, the module would be loaded and the entry function
        // would be the one with func_id. For now, we return an error indicating
        // the module is not loaded.
        Err("Bytecode module not loaded; cannot execute function".into())
    }

    /// Execute a function using a pre-loaded module.
    pub fn execute_with_module(&mut self, module: &BytecodeModule, func_id: u32, args: &[Value]) -> Result<Value, String> {
        // Verify the module
        crate::vm::verify::verify_module(module).map_err(|errs| format!("bytecode verify failed: {errs:?}"))?;
        
        // Get the function
        let func = module
            .functions
            .get(func_id as usize)
            .ok_or_else(|| format!("function index {} out of range", func_id))?;
        
        // Create a frame for the function
        let mut frame = crate::vm::interpreter::Frame {
            func: func_id,
            regs: vec![Value::Undefined; func.register_count as usize],
            pc: crate::vm::bytecode::Pc::new(0, 0),
            handlers: func.handlers.clone(),
            pending: None,
            this_val: Value::Undefined,
            env: None,
            ctor_this: None,
            self_closure: None,
            yields: Vec::new(),
            args: args.to_vec(),
            ctor_class: None,
            new_target_override: None,
            super_initialized: false,
            is_super_ctor_call: false,
            env_stack: Vec::new(),
            tpk_obj: None,
            tpk_stage: None,
            pending_mcall: None,
            pending_iter_proto: None,
            pending_collection: Vec::new(),
            pending_reflect: Vec::new(),
            is_iter_close: false,
            iter_close_throwing: false,
            ret_promise: None,
            gen_obj: None,
            is_gen_resume: false,
            gen_start: false,
        };
        
        // Set arguments in registers (assuming first N registers are args)
        for (i, arg) in args.iter().enumerate() {
            if i < frame.regs.len() {
                frame.regs[i] = arg.clone();
            }
        }
        
        // Push frame and execute using the public run method
        self.interpreter.frames.push(frame);
        // We need to use the public run method, but it expects the entry function.
        // For now, we'll use a workaround by temporarily setting the module's entry.
        // In a real implementation, we'd have a proper execute_function method.
        Err("execute_with_module not fully implemented; use interpreter.run() directly".into())
    }

    /// Request compilation of a function to native code.
    ///
    /// The request is added to the compilation queue for background processing.
    /// If the queue is full, the lowest-priority request is dropped.
    pub fn request_compilation(&mut self, request: CompilationRequest) {
        // Check if we need to make room
        if self.compilation_queue.len() >= self.max_queue_size {
            // Drop the lowest priority request (Background first, then Normal)
            let mut drop_idx = None;
            for (i, req) in self.compilation_queue.iter().enumerate() {
                if req.priority == CompilationPriority::Background {
                    drop_idx = Some(i);
                    break;
                }
            }
            if drop_idx.is_none() {
                for (i, req) in self.compilation_queue.iter().enumerate() {
                    if req.priority == CompilationPriority::Normal {
                        drop_idx = Some(i);
                        break;
                    }
                }
            }
            if let Some(idx) = drop_idx {
                self.compilation_queue.remove(idx);
            }
        }

        // Insert the new request in priority order (Urgent first, then Normal, then Background)
        let insert_pos = self.compilation_queue.iter()
            .position(|r| r.priority < request.priority)
            .unwrap_or(self.compilation_queue.len());
        
        self.compilation_queue.insert(insert_pos, request);
    }

    /// Process the compilation queue using the Metal backend.
    ///
    /// This should be called periodically (e.g., from a background thread or
    /// at safepoints) to compile queued functions. Requests whose function
    /// already has a native variant are skipped; requests that fail to
    /// compile are recorded (`last_compile_error`) and the function stays on
    /// the JX-VM bytecode path — the generic path is the correctness floor.
    pub fn process_compilation_queue(&mut self, metal_backend: &mut MetalBackend) {
        while let Some(request) = self.compilation_queue.pop_front() {
            // Check if the function is already compiled or has a native variant
            if metal_backend.has_native_variant(request.func_id) {
                continue;
            }

            // Attempt compilation through the real metal dispatch path
            match metal_backend.compile_function(request.func_id) {
                Ok(()) => {
                    self.compiled_native_count += 1;
                    self.last_compile_error = None;
                }
                Err(e) => {
                    self.failed_compile_count += 1;
                    self.last_compile_error = Some(e);
                }
            }
        }
    }

    /// Number of processed requests that produced a native variant.
    pub fn compiled_native(&self) -> usize {
        self.compiled_native_count
    }

    /// Number of processed requests that fell back to bytecode.
    pub fn failed_compilations(&self) -> usize {
        self.failed_compile_count
    }

    /// Error from the most recent failed compilation, if any.
    pub fn last_compile_error(&self) -> Option<&str> {
        self.last_compile_error.as_deref()
    }

    /// Get a reference to the profile selector.
    pub fn profile_selector(&mut self) -> &mut ProfileGuidedSelector {
        &mut self.profile_selector
    }

    /// Get the current compilation queue length.
    pub fn queue_len(&self) -> usize {
        self.compilation_queue.len()
    }

    /// Clear the compilation queue.
    pub fn clear_queue(&mut self) {
        self.compilation_queue.clear();
    }
}

/// Metal backend interface for the VM dispatcher.
///
/// Wraps the real [`MetalDispatcher`] (`src/backend/metal_dispatch.rs`), so
/// compilation requests route through the actual native compilation path:
/// artifact-cache lookup, then LLVM compilation when the `llvm-backend`
/// feature is enabled and a PC-SSA view is registered, otherwise a clear
/// error and the function stays on the JX-VM bytecode path.
pub struct MetalBackend {
    dispatcher: Option<MetalDispatcher>,
}

impl MetalBackend {
    /// Create a new Metal backend backed by a real dispatcher with a
    /// default artifact cache under the system temp dir.
    pub fn new() -> Self {
        let cache_dir = std::env::temp_dir().join("jx-ir-metal-cache");
        let dispatcher = crate::artifact::cache::ArtifactCache::new(cache_dir)
            .ok()
            .map(|cache| MetalDispatcher::new(cache, ProfileGuidedSelector::new()));
        MetalBackend { dispatcher }
    }

    /// Create a Metal backend from an existing dispatcher (dependency
    /// injection for tests and for the unified dispatcher).
    pub fn with_dispatcher(dispatcher: MetalDispatcher) -> Self {
        MetalBackend {
            dispatcher: Some(dispatcher),
        }
    }

    /// Check if a function has a native variant available.
    pub fn has_native_variant(&self, func_id: u32) -> bool {
        self.dispatcher
            .as_ref()
            .map_or(false, |d| d.has_native_variant(func_id))
    }

    /// Compile a function to native code via the metal dispatcher.
    ///
    /// Returns `Err` with a clear fallback message when no native variant
    /// can be produced (LLVM backend disabled or no PC-SSA view registered);
    /// the caller then keeps executing the function in the bytecode VM.
    pub fn compile_function(&mut self, func_id: u32) -> Result<(), String> {
        match &mut self.dispatcher {
            Some(d) => d.get_or_compile(func_id).map(|_| ()),
            None => Err(format!(
                "no native variant for func_id {func_id}: metal dispatcher unavailable (artifact cache init failed); falling back to JX-VM bytecode"
            )),
        }
    }

    /// Access the underlying metal dispatcher, if one was created.
    pub fn dispatcher(&self) -> Option<&MetalDispatcher> {
        self.dispatcher.as_ref()
    }

    /// Mutably access the underlying metal dispatcher, if one was created.
    pub fn dispatcher_mut(&mut self) -> Option<&mut MetalDispatcher> {
        self.dispatcher.as_mut()
    }
}

impl Default for MetalBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::interpreter::Interpreter;

    #[test]
    fn test_vm_dispatch_basic() {
        let interpreter = Interpreter::new();
        let mut dispatcher = VmDispatcher::new(interpreter);
        
        // Test that dispatcher is created successfully
        assert_eq!(dispatcher.queue_len(), 0);
    }

    #[test]
    fn test_compilation_queue_priority_ordering() {
        let interpreter = Interpreter::new();
        let mut dispatcher = VmDispatcher::new(interpreter);
        
        // Add requests in random priority order
        dispatcher.request_compilation(CompilationRequest {
            func_id: 1,
            priority: CompilationPriority::Background,
            trigger: CompilationTrigger::HotCount,
        });
        dispatcher.request_compilation(CompilationRequest {
            func_id: 2,
            priority: CompilationPriority::Urgent,
            trigger: CompilationTrigger::OsrEntry,
        });
        dispatcher.request_compilation(CompilationRequest {
            func_id: 3,
            priority: CompilationPriority::Normal,
            trigger: CompilationTrigger::ProfileGuided,
        });
        
        // Queue should be ordered: Urgent, Normal, Background
        assert_eq!(dispatcher.queue_len(), 3);
        let first = dispatcher.compilation_queue.front().unwrap();
        assert_eq!(first.priority, CompilationPriority::Urgent);
        assert_eq!(first.func_id, 2);
    }

    #[test]
    fn test_compilation_queue_max_size() {
        let interpreter = Interpreter::new();
        let mut dispatcher = VmDispatcher::with_queue_size(interpreter, 2);
        
        // Fill queue beyond capacity
        dispatcher.request_compilation(CompilationRequest {
            func_id: 1,
            priority: CompilationPriority::Background,
            trigger: CompilationTrigger::HotCount,
        });
        dispatcher.request_compilation(CompilationRequest {
            func_id: 2,
            priority: CompilationPriority::Background,
            trigger: CompilationTrigger::HotCount,
        });
        dispatcher.request_compilation(CompilationRequest {
            func_id: 3,
            priority: CompilationPriority::Urgent,
            trigger: CompilationTrigger::OsrEntry,
        });
        
        // Queue should be at max size, with Urgent request kept
        assert_eq!(dispatcher.queue_len(), 2);
        let first = dispatcher.compilation_queue.front().unwrap();
        assert_eq!(first.priority, CompilationPriority::Urgent);
    }

    #[test]
    fn test_request_compilation_deduplication() {
        let interpreter = Interpreter::new();
        let mut dispatcher = VmDispatcher::new(interpreter);
        
        // Request same function twice
        dispatcher.request_compilation(CompilationRequest {
            func_id: 1,
            priority: CompilationPriority::Normal,
            trigger: CompilationTrigger::HotCount,
        });
        dispatcher.request_compilation(CompilationRequest {
            func_id: 1,
            priority: CompilationPriority::Normal,
            trigger: CompilationTrigger::ProfileGuided,
        });
        
        // Both requests are kept (different triggers may have different outcomes)
        assert_eq!(dispatcher.queue_len(), 2);
    }

    #[test]
    fn test_dispatch_wiring() {
        use crate::backend::metal_dispatch::{default_target_features, NativeFunction};

        let interpreter = Interpreter::new();
        let mut dispatcher = VmDispatcher::new(interpreter);
        let mut backend = MetalBackend::new();

        // No native variant initially.
        assert!(!backend.has_native_variant(7));

        // Queue a compilation request and route it through the metal backend.
        dispatcher.request_compilation(CompilationRequest {
            func_id: 7,
            priority: CompilationPriority::Normal,
            trigger: CompilationTrigger::HotCount,
        });
        assert_eq!(dispatcher.queue_len(), 1);

        dispatcher.process_compilation_queue(&mut backend);
        assert_eq!(dispatcher.queue_len(), 0);

        // Without the llvm-backend feature (or without a registered PC-SSA
        // view) compilation falls back to bytecode with a recorded error.
        #[cfg(not(feature = "llvm-backend"))]
        {
            assert!(!backend.has_native_variant(7));
            let err = dispatcher.last_compile_error().expect("compile error recorded");
            assert!(err.contains("func_id 7"), "error: {err}");
            assert!(err.contains("falling back"), "error: {err}");
            assert_eq!(dispatcher.failed_compilations(), 1);
            assert_eq!(dispatcher.compiled_native(), 0);
        }

        // A function that already has a native variant is skipped, not recompiled.
        if let Some(d) = backend.dispatcher_mut() {
            d.insert_native_function(NativeFunction {
                func_id: 9,
                variant_hash: [0u8; 32],
                entry_point: 0x1000,
                frame_size: 64,
                unwind_info: None,
                target_features: default_target_features(),
                abi_sig: None,
            });
        }
        assert!(backend.has_native_variant(9));
        dispatcher.request_compilation(CompilationRequest {
            func_id: 9,
            priority: CompilationPriority::Background,
            trigger: CompilationTrigger::ProfileGuided,
        });
        dispatcher.process_compilation_queue(&mut backend);
        assert_eq!(dispatcher.queue_len(), 0);
        assert!(backend.has_native_variant(9));
        // Skipped because a variant already existed: no new compile, no error.
        assert_eq!(dispatcher.compiled_native(), 0);
    }

    #[test]
    fn test_metal_backend_with_dispatcher() {
        use crate::artifact::cache::ArtifactCache;
        use crate::artifact::selection::ProfileGuidedSelector;

        let cache_dir = std::env::temp_dir().join(format!("jx_vm_dispatch_backend_{}", std::process::id()));
        let cache = ArtifactCache::new(cache_dir).unwrap();
        let dispatcher = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        let mut backend = MetalBackend::with_dispatcher(dispatcher);

        assert!(backend.dispatcher().is_some());
        assert!(!backend.has_native_variant(3));
        // Feature off: compile_function returns the clear fallback error.
        let err = backend.compile_function(3).unwrap_err();
        assert!(err.contains("func_id 3"), "error: {err}");
        assert!(err.contains("falling back to JX-VM bytecode"), "error: {err}");
    }
}
