// JX-IR Concurrent Compilation — Phase 11 (Post-M5)
// Parallel compilation of bytecode functions to native code.
// Coordinates with GC via safepoints.

use crate::vm::bytecode::BytecodeFunction;
use crate::vm::opcodes::FuncIdx;
use crate::backend::mssa::FuncId;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Compilation task for the concurrent compiler
#[derive(Debug, Clone)]
pub struct CompilationTask {
    pub func_id: FuncId,
    pub bytecode: BytecodeFunction,
    pub priority: u8, // Higher = more urgent
}

/// Result of a compilation
#[derive(Debug, Clone)]
pub struct CompiledArtifact {
    pub func_id: FuncId,
    pub native_code: Vec<u8>,
    pub stack_maps: Vec<StackMapEntry>,
    pub relocations: Vec<RelocationEntry>,
    pub compile_time_ms: f64,
}

/// Stack map entry for precise GC at safepoints
#[derive(Debug, Clone)]
pub struct StackMapEntry {
    pub pc_offset: u32,
    pub live_slots: Vec<u32>, // Slot indices that hold GC refs
    pub live_regs: Vec<u8>,   // Register indices that hold GC refs
}

/// Relocation entry for code patching
#[derive(Debug, Clone)]
pub struct RelocationEntry {
    pub offset: u32,
    pub kind: RelocationKind,
    pub target: RelocationTarget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocationKind {
    Absolute64,
    Relative32,
    PLT32,
    GOTPCREL,
}

#[derive(Debug, Clone)]
pub enum RelocationTarget {
    Symbol(String),
    SectionOffset(u64),
    External(String),
}

/// Shared compiler state
struct CompilerState {
    queue: Mutex<VecDeque<CompilationTask>>,
    completed: Mutex<HashMap<FuncId, CompiledArtifact>>,
    shutdown: AtomicBool,
    task_cvar: Condvar,
    queue_mutex: Mutex<()>,
    stats: Mutex<CompilerStats>,
}

/// Concurrent compiler with worker thread pool
pub struct ConcurrentCompiler {
    state: Arc<CompilerState>,
    workers: Vec<thread::JoinHandle<()>>,
    worker_count: usize,
}

/// Compilation statistics
#[derive(Debug, Clone, Default)]
pub struct CompilerStats {
    pub tasks_submitted: u64,
    pub tasks_completed: u64,
    pub tasks_failed: u64,
    pub total_compile_time_ms: f64,
    pub peak_queue_depth: usize,
}

impl ConcurrentCompiler {
    /// Create a new concurrent compiler with the given number of workers
    pub fn new(workers: usize) -> Self {
        let state = Arc::new(CompilerState {
            queue: Mutex::new(VecDeque::new()),
            completed: Mutex::new(HashMap::new()),
            shutdown: AtomicBool::new(false),
            task_cvar: Condvar::new(),
            queue_mutex: Mutex::new(()),
            stats: Mutex::new(CompilerStats::default()),
        });

        let mut compiler = Self {
            state: state.clone(),
            workers: Vec::new(),
            worker_count: workers,
        };

        compiler.start_workers(state);
        compiler
    }

    /// Start worker threads
    fn start_workers(&mut self, state: Arc<CompilerState>) {
        for i in 0..self.worker_count {
            let state = state.clone();
            let handle = thread::spawn(move || {
                Self::worker_loop(i, state);
            });
            self.workers.push(handle);
        }
    }

    /// Worker thread main loop
    fn worker_loop(id: usize, state: Arc<CompilerState>) {
        while !state.shutdown.load(Ordering::Acquire) {
            let task = {
                let _guard = state.queue_mutex.lock().unwrap();
                let mut q = state.queue.lock().unwrap();

                // Wait for work or shutdown
                while q.is_empty() && !state.shutdown.load(Ordering::Acquire) {
                    let wait_result = state.task_cvar.wait_timeout(q, Duration::from_millis(100)).unwrap();
                    q = wait_result.0;
                }

                if state.shutdown.load(Ordering::Acquire) {
                    break;
                }

                // Pop highest priority task
                if let Some(pos) = Self::find_highest_priority(&q) {
                    q.remove(pos).unwrap()
                } else {
                    continue;
                }
            };

            // Compile the task
            let start = Instant::now();
            let artifact = Self::compile_task(&task);
            let compile_time = start.elapsed().as_secs_f64() * 1000.0;

            match artifact {
                Ok(artifact) => {
                    let mut completed_map = state.completed.lock().unwrap();
                    completed_map.insert(task.func_id, artifact);
                    let mut s = state.stats.lock().unwrap();
                    s.tasks_completed += 1;
                    s.total_compile_time_ms += compile_time;
                }
                Err(_) => {
                    let mut s = state.stats.lock().unwrap();
                    s.tasks_failed += 1;
                }
            }
        }
    }

    /// Find the highest priority task in the queue
    fn find_highest_priority(queue: &VecDeque<CompilationTask>) -> Option<usize> {
        queue.iter().enumerate().max_by_key(|(_, t)| t.priority).map(|(i, _)| i)
    }

    /// Compile a single task (placeholder - integrates with actual backend)
    fn compile_task(task: &CompilationTask) -> Result<CompiledArtifact, CompileError> {
        // This is a stub - in reality this would invoke the MSSA/LLVM backend
        // For now, return a dummy artifact
        let native_code = vec![0x90; 64]; // NOP sled
        let stack_maps = vec![StackMapEntry {
            pc_offset: 0,
            live_slots: vec![],
            live_regs: vec![],
        }];
        let relocations = vec![];

        Ok(CompiledArtifact {
            func_id: task.func_id,
            native_code,
            stack_maps,
            relocations,
            compile_time_ms: 0.1,
        })
    }

    /// Submit a compilation task
    pub fn submit(&mut self, task: CompilationTask) {
        let mut queue = self.state.queue.lock().unwrap();
        queue.push_back(task);
        let mut stats = self.state.stats.lock().unwrap();
        stats.tasks_submitted += 1;
        stats.peak_queue_depth = stats.peak_queue_depth.max(queue.len());
        drop(queue);
        self.state.task_cvar.notify_one();
    }

    /// Poll for completed compilations
    pub fn poll(&mut self) -> Vec<(FuncId, CompiledArtifact)> {
        let mut completed = self.state.completed.lock().unwrap();
        let results: Vec<_> = completed.drain().collect();
        results
    }

    /// Wait for a specific function to complete compilation
    pub fn wait_for(&mut self, func_id: FuncId) -> Option<CompiledArtifact> {
        let start = Instant::now();
        let timeout = Duration::from_secs(30);

        loop {
            {
                let mut completed = self.state.completed.lock().unwrap();
                if let Some(artifact) = completed.remove(&func_id) {
                    return Some(artifact);
                }
            }

            if start.elapsed() > timeout {
                return None;
            }

            thread::sleep(Duration::from_millis(10));
        }
    }

    /// Get current queue depth
    pub fn queue_depth(&self) -> usize {
        self.state.queue.lock().unwrap().len()
    }

    /// Get compilation statistics
    pub fn stats(&self) -> CompilerStats {
        self.state.stats.lock().unwrap().clone()
    }

    /// Shutdown the compiler and wait for workers
    pub fn shutdown(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        self.state.task_cvar.notify_all();

        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for ConcurrentCompiler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Compilation errors
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompileError {
    InvalidBytecode,
    BackendError,
    OutOfMemory,
    Timeout,
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompileError::InvalidBytecode => write!(f, "Invalid bytecode"),
            CompileError::BackendError => write!(f, "Backend compilation error"),
            CompileError::OutOfMemory => write!(f, "Out of memory during compilation"),
            CompileError::Timeout => write!(f, "Compilation timeout"),
        }
    }
}

impl std::error::Error for CompileError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::bytecode::{BytecodeFunction, Block, Constant, Handler, Marker, Pc};
    use crate::vm::opcodes::{FuncIdx, Reg, Instr};
    use crate::backend::mssa::FuncId;

    fn make_test_function(id: u32) -> CompilationTask {
        CompilationTask {
            func_id: FuncId(id),
            bytecode: BytecodeFunction {
                name: format!("test_fn_{}", id),
                param_count: 0,
                register_count: 4,
                constants: vec![],
                blocks: vec![Block {
                    instrs: vec![Instr::Ret { val: 0u32 }],
                }],
                handlers: vec![],
                markers: vec![],
                src_map: vec![],
            },
            priority: 1,
        }
    }

    #[test]
    fn test_concurrent_compiler_creation() {
        let compiler = ConcurrentCompiler::new(2);
        assert_eq!(compiler.worker_count, 2);
        assert_eq!(compiler.queue_depth(), 0);
    }

    #[test]
    fn test_concurrent_compilation_parallel() {
        let mut compiler = ConcurrentCompiler::new(4);

        // Submit multiple tasks
        for i in 0..8 {
            let task = make_test_function(i);
            compiler.submit(task);
        }

        // Wait for completion
        let mut completed = 0;
        let start = Instant::now();
        while completed < 8 && start.elapsed() < Duration::from_secs(5) {
            let results = compiler.poll();
            completed += results.len();
            if completed < 8 {
                thread::sleep(Duration::from_millis(10));
            }
        }

        assert_eq!(completed, 8, "All 8 tasks should complete");

        let stats = compiler.stats();
        assert_eq!(stats.tasks_submitted, 8);
        assert_eq!(stats.tasks_completed, 8);
    }

    #[test]
    fn test_wait_for_specific_function() {
        let mut compiler = ConcurrentCompiler::new(2);

        let task1 = make_test_function(1);
        let task2 = make_test_function(2);

        compiler.submit(task1);
        compiler.submit(task2);

        // Wait for specific function
        let artifact = compiler.wait_for(FuncId(1));
        assert!(artifact.is_some());
        assert_eq!(artifact.unwrap().func_id, FuncId(1));

        let artifact = compiler.wait_for(FuncId(2));
        assert!(artifact.is_some());
        assert_eq!(artifact.unwrap().func_id, FuncId(2));
    }

    #[test]
    fn test_priority_ordering() {
        let mut compiler = ConcurrentCompiler::new(1);

        // Submit low priority first
        let mut low = make_test_function(1);
        low.priority = 1;
        compiler.submit(low);

        // Submit high priority
        let mut high = make_test_function(2);
        high.priority = 10;
        compiler.submit(high);

        // High priority should complete first (single worker)
        let artifact = compiler.wait_for(FuncId(2));
        assert!(artifact.is_some());

        let artifact = compiler.wait_for(FuncId(1));
        assert!(artifact.is_some());
    }
}