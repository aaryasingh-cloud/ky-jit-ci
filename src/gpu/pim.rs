// Processing-in-memory (PIM) kernel model.
//
// Deterministic functional + cost model only: `execute` never dereferences
// `PimMemory::base_addr` (that would be a raw pointer read — SIGSEGV risk).
// Instead each `PimOp` produces a deterministic summary of the memory region,
// and timings/energy come from the analytic models below. This keeps the
// experiment safe to run anywhere while still exercising the
// admit/reject decision path (BASELINE Phase 11).

/// Max PIM banks in the model; bank ids beyond this are rejected.
const MAX_PIM_BANKS: u32 = 64;
/// Modeled per-bank PIM bandwidth: 1e9 B/ms (1 TB/s per bank).
const PIM_BYTES_PER_BANK_PER_MS: f64 = 1.0e9;
/// Fixed PIM launch overhead (ms).
const PIM_OVERHEAD_MS: f64 = 0.0005;
/// Fixed energy overhead per PIM operation (µJ).
const PIM_FIXED_ENERGY_UJ: f64 = 0.5;
/// Modeled energy per byte moved inside the memory (µJ/byte = 1 nJ/byte).
const PIM_ENERGY_PER_BYTE_UJ: f64 = 0.001;
/// Cap on modeled output size for element-wise ops (bytes).
const MAX_MODEL_OUTPUT_BYTES: usize = 4096;

#[derive(Debug, Clone, PartialEq)]
pub enum PimError {
    EmptyKernelName,
    EmptyMemoryRegion,
    InvalidBank,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PimOp {
    Reduce,
    Scan,
    Filter,
    Map,
    MatrixMul,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PimMemory {
    pub base_addr: u64,
    pub size_bytes: usize,
    pub bank_id: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PimKernel {
    pub name: String,
    pub memory_region: PimMemory,
    pub operation: PimOp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PimResult {
    pub output: Vec<u8>,
    pub execution_time_ms: f64,
    pub energy_uj: f64,
}

impl PimKernel {
    pub fn new(name: &str, region: PimMemory, op: PimOp) -> Self {
        PimKernel {
            name: name.to_string(),
            memory_region: region,
            operation: op,
        }
    }

    /// Deterministic execution-time model: region bytes over per-bank PIM
    /// bandwidth plus fixed overhead.
    pub fn estimate_time(&self, data_size: usize) -> f64 {
        data_size as f64 / PIM_BYTES_PER_BANK_PER_MS + PIM_OVERHEAD_MS
    }

    /// Deterministic energy model: fixed overhead + per-byte in-memory energy.
    pub fn estimate_energy(&self, data_size: usize) -> f64 {
        PIM_FIXED_ENERGY_UJ + data_size as f64 * PIM_ENERGY_PER_BYTE_UJ
    }

    /// Deterministic modeled output for each operation over a region of
    /// `size` bytes. The region contents are NOT read (no unsafe deref);
    /// each op summarizes the region size analytically:
    ///   Reduce    → 8-byte LE element count (size)
    ///   Scan      → 8-byte LE sum of 1..=size (wrapping, panic-free)
    ///   Filter    → 8-byte LE count of elements passing (size / 2)
    ///   Map       → min(size, cap) bytes of the mapped pattern 0xA5
    ///   MatrixMul → 8-byte LE size (modeled)
    fn model_output(&self, size: usize) -> Vec<u8> {
        match self.operation {
            PimOp::Reduce => (size as u64).to_le_bytes().to_vec(),
            PimOp::Scan => {
                let n = size as u64;
                let triangular = n.wrapping_mul(n.wrapping_add(1)) / 2;
                triangular.to_le_bytes().to_vec()
            }
            PimOp::Filter => ((size / 2) as u64).to_le_bytes().to_vec(),
            PimOp::Map => vec![0xA5u8; size.min(MAX_MODEL_OUTPUT_BYTES)],
            PimOp::MatrixMul => (size as u64).to_le_bytes().to_vec(),
        }
    }

    /// Validate and "execute" deterministically. Never panics; rejections are
    /// `PimError` values the caller can fall back from.
    pub fn execute(&self) -> Result<PimResult, PimError> {
        if self.name.is_empty() {
            return Err(PimError::EmptyKernelName);
        }
        if self.memory_region.size_bytes == 0 {
            return Err(PimError::EmptyMemoryRegion);
        }
        if self.memory_region.bank_id >= MAX_PIM_BANKS {
            return Err(PimError::InvalidBank);
        }
        let size = self.memory_region.size_bytes;
        Ok(PimResult {
            output: self.model_output(size),
            execution_time_ms: self.estimate_time(size),
            energy_uj: self.estimate_energy(size),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pim_reduce() {
        let region = PimMemory {
            base_addr: 0x1000_0000,
            size_bytes: 1024,
            bank_id: 3,
        };
        let k = PimKernel::new("reduce_sum", region, PimOp::Reduce);
        let r = k.execute().expect("valid PIM kernel must execute");
        // Reduce output = 8-byte LE element count of the region.
        assert_eq!(r.output, (1024u64).to_le_bytes().to_vec());
        assert!(r.execution_time_ms > 0.0);
        assert!(r.energy_uj > 0.0);
        // Determinism.
        let r2 = k.execute().expect("valid PIM kernel must execute");
        assert_eq!(r, r2);

        // Other ops produce their modeled summaries without panic.
        let scan = PimKernel::new("scan", region, PimOp::Scan).execute().unwrap();
        assert_eq!(scan.output, (1024u64 * 1025 / 2).to_le_bytes().to_vec());
        let filter = PimKernel::new("filter", region, PimOp::Filter).execute().unwrap();
        assert_eq!(filter.output, (512u64).to_le_bytes().to_vec());
        let map = PimKernel::new("map", region, PimOp::Map).execute().unwrap();
        assert_eq!(map.output.len(), 1024);
        assert!(map.output.iter().all(|&b| b == 0xA5));

        // Rejections are errors, not panics.
        let bad_name = PimKernel::new("", region, PimOp::Reduce);
        assert!(matches!(bad_name.execute(), Err(PimError::EmptyKernelName)));
        let empty_region = PimMemory { base_addr: 0, size_bytes: 0, bank_id: 0 };
        let bad_region = PimKernel::new("r", empty_region, PimOp::Reduce);
        assert!(matches!(bad_region.execute(), Err(PimError::EmptyMemoryRegion)));
        let bad_bank = PimMemory { base_addr: 0, size_bytes: 8, bank_id: MAX_PIM_BANKS };
        let bad = PimKernel::new("r", bad_bank, PimOp::Reduce);
        assert!(matches!(bad.execute(), Err(PimError::InvalidBank)));
    }

    #[test]
    fn test_pim_energy_estimate() {
        let region = PimMemory { base_addr: 0, size_bytes: 4096, bank_id: 0 };
        let k = PimKernel::new("e", region, PimOp::Map);

        let e1 = k.estimate_energy(1024);
        let e2 = k.estimate_energy(2048);
        let e0 = k.estimate_energy(0);
        // Positive, and zero-size still pays the fixed overhead.
        assert!(e0 > 0.0);
        assert!(e1 > e0);
        // Energy scales with data size (roughly linear).
        assert!(e2 > e1);
        assert!(e2 <= 2.0 * e1, "energy must not grow super-linearly");
        // Exact model: 0.5 µJ fixed + 0.001 µJ/byte.
        assert!((e1 - (0.5 + 1024.0 * 0.001)).abs() < 1e-12);
        assert!((e2 - (0.5 + 2048.0 * 0.001)).abs() < 1e-12);
    }
}
