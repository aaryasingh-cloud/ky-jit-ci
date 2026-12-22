// GPU kernel launch model.
//
// This is a deterministic launch CONFIGURATION validator + timing model —
// it does not touch a GPU. `launch` rejects configurations no real device
// would accept (empty name, zero grid/block dims, oversized block, excessive
// shared memory, nonexistent stream) so callers get a defined fallback
// (GpuError) instead of a crash, per the M5 freeze rule.

/// Fixed launch-overhead component of every modeled launch (ms).
const LAUNCH_OVERHEAD_MS: f64 = 0.002;
/// Max threads per block on current GPUs.
const MAX_THREADS_PER_BLOCK: u32 = 1024;
/// Default shared-memory budget per block (48 KiB).
const MAX_SHARED_MEM_BYTES: usize = 48 * 1024;
/// Number of modeled streams; stream ids beyond this are "no device".
const MAX_STREAMS: u32 = 16;
/// Modeled per-thread throughput: 1e6 bytes/ms (1 KB/ms) per thread.
const BYTES_PER_THREAD_PER_MS: f64 = 1.0e6;

/// Result alias used by all fallible GPU operations.
pub type GpuResult<T> = Result<T, GpuError>;

#[derive(Debug, Clone, PartialEq)]
pub enum GpuError {
    EmptyKernelName,
    InvalidGridSize,
    InvalidBlockSize,
    SharedMemoryExceedsLimit,
    NoDevice,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GpuArg {
    Buffer(GpuBuffer),
    Scalar(f64),
    Int(i64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuBuffer {
    pub ptr: u64,
    pub size_bytes: usize,
    pub device_ptr: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuKernel {
    pub name: String,
    pub grid_size: (u32, u32, u32),
    pub block_size: (u32, u32, u32),
    pub shared_mem_bytes: usize,
    pub args: Vec<GpuArg>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KernelLaunch {
    pub kernel: GpuKernel,
    pub launch_time_ms: f64,
    pub execution_time_ms: f64,
}

impl GpuKernel {
    pub fn new(name: &str) -> Self {
        GpuKernel {
            name: name.to_string(),
            grid_size: (1, 1, 1),
            block_size: (256, 1, 1),
            shared_mem_bytes: 0,
            args: Vec::new(),
        }
    }

    /// Total threads launched = grid volume × block volume.
    fn total_threads(&self) -> u64 {
        let g = self.grid_size.0 as u64 * self.grid_size.1 as u64 * self.grid_size.2 as u64;
        let b = self.block_size.0 as u64 * self.block_size.1 as u64 * self.block_size.2 as u64;
        g * b
    }

    /// Total input bytes across all buffer arguments.
    fn input_bytes(&self) -> usize {
        self.args
            .iter()
            .map(|a| match a {
                GpuArg::Buffer(buf) => buf.size_bytes,
                GpuArg::Scalar(_) | GpuArg::Int(_) => 0,
            })
            .sum()
    }

    /// Deterministic execution-time model: input bytes divided by aggregate
    /// thread throughput, plus the fixed launch overhead.
    pub fn estimate_time(&self, input_size: usize) -> f64 {
        let bytes_per_ms = self.total_threads() as f64 * BYTES_PER_THREAD_PER_MS;
        if bytes_per_ms > 0.0 {
            input_size as f64 / bytes_per_ms + LAUNCH_OVERHEAD_MS
        } else {
            LAUNCH_OVERHEAD_MS
        }
    }

    /// Validate the configuration and produce a deterministic launch record.
    /// Never panics; every rejection is a `GpuError` the caller can fall back from.
    pub fn launch(&self, stream: u32) -> GpuResult<KernelLaunch> {
        if self.name.is_empty() {
            return Err(GpuError::EmptyKernelName);
        }
        if self.grid_size.0 == 0 || self.grid_size.1 == 0 || self.grid_size.2 == 0 {
            return Err(GpuError::InvalidGridSize);
        }
        if self.block_size.0 == 0 || self.block_size.1 == 0 || self.block_size.2 == 0 {
            return Err(GpuError::InvalidBlockSize);
        }
        let block_threads =
            self.block_size.0 as u64 * self.block_size.1 as u64 * self.block_size.2 as u64;
        if block_threads > MAX_THREADS_PER_BLOCK as u64 {
            return Err(GpuError::InvalidBlockSize);
        }
        if self.shared_mem_bytes > MAX_SHARED_MEM_BYTES {
            return Err(GpuError::SharedMemoryExceedsLimit);
        }
        if stream >= MAX_STREAMS {
            return Err(GpuError::NoDevice);
        }
        Ok(KernelLaunch {
            kernel: self.clone(),
            launch_time_ms: LAUNCH_OVERHEAD_MS,
            execution_time_ms: self.estimate_time(self.input_bytes()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kernel_launch() {
        let mut k = GpuKernel::new("vector_add");
        k.grid_size = (4, 1, 1);
        k.block_size = (256, 1, 1);
        k.shared_mem_bytes = 1024;
        k.args.push(GpuArg::Buffer(GpuBuffer {
            ptr: 0x1000,
            size_bytes: 4096,
            device_ptr: Some(0xDEAD_0000),
        }));
        k.args.push(GpuArg::Scalar(1.5));
        k.args.push(GpuArg::Int(-3));

        let launch = k.launch(0).expect("valid config must launch");
        assert_eq!(launch.kernel.name, "vector_add");
        assert_eq!(launch.kernel.grid_size, (4, 1, 1));
        assert_eq!(launch.kernel.block_size, (256, 1, 1));
        assert_eq!(launch.kernel.args.len(), 3);
        assert!(launch.launch_time_ms > 0.0);
        assert!(launch.execution_time_ms > 0.0);
        // threads = 4 * 256 = 1024 → 1024e6 B/ms; 4096 B → 4096/1024e6 + 0.002
        let expected = k.estimate_time(4096);
        assert!((launch.execution_time_ms - expected).abs() < 1e-12);
        assert!((expected - (4096.0 / (1024.0 * 1.0e6) + LAUNCH_OVERHEAD_MS)).abs() < 1e-15);

        // Determinism: same config → same timings.
        let again = k.launch(0).expect("valid config must launch");
        assert_eq!(launch, again);

        // Invalid configurations are rejected, not panicked on.
        let mut bad_name = GpuKernel::new("");
        assert!(matches!(bad_name.launch(0), Err(GpuError::EmptyKernelName)));

        let mut bad_grid = GpuKernel::new("g");
        bad_grid.grid_size = (0, 1, 1);
        assert!(matches!(bad_grid.launch(0), Err(GpuError::InvalidGridSize)));

        let mut bad_block = GpuKernel::new("b");
        bad_block.block_size = (32, 32, 2); // 2048 threads > 1024
        assert!(matches!(bad_block.launch(0), Err(GpuError::InvalidBlockSize)));

        let mut bad_shared = GpuKernel::new("s");
        bad_shared.shared_mem_bytes = MAX_SHARED_MEM_BYTES + 1;
        assert!(matches!(bad_shared.launch(0), Err(GpuError::SharedMemoryExceedsLimit)));

        let ok_shared = GpuKernel::new("s2");
        let mut ok_shared = ok_shared;
        ok_shared.shared_mem_bytes = MAX_SHARED_MEM_BYTES;
        assert!(ok_shared.launch(0).is_ok());

        let no_dev = GpuKernel::new("d");
        assert!(matches!(no_dev.launch(MAX_STREAMS), Err(GpuError::NoDevice)));
    }
}
