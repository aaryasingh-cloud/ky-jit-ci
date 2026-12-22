// GPU host↔device transfer cost model and amortization analysis.
//
// The admission gate for any GPU path (BASELINE Phase 11): the one-time
// PCIe transfer overhead must be amortized by the per-iteration compute
// saving over the number of iterations the workload actually runs.

/// One-way transfer cost over a PCIe link of a given bandwidth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransferCost {
    pub data_size_bytes: usize,
    pub bandwidth_gbps: f64,
    /// One-way host→device time in milliseconds.
    pub one_way_time_ms: f64,
    /// Round-trip (H2D + D2H) time in milliseconds.
    pub round_trip_time_ms: f64,
}

impl TransferCost {
    pub fn new(data_size_bytes: usize, bandwidth_gbps: f64) -> Self {
        let bw = if bandwidth_gbps.is_finite() && bandwidth_gbps > 0.0 {
            bandwidth_gbps
        } else {
            0.0
        };
        // 1 GB/s = 1e9 B/s = 1e6 B/ms.
        let bytes_per_ms = bw * 1.0e6;
        let one_way_time_ms = if bytes_per_ms > 0.0 {
            data_size_bytes as f64 / bytes_per_ms
        } else {
            f64::INFINITY
        };
        TransferCost {
            data_size_bytes,
            bandwidth_gbps: bw,
            one_way_time_ms,
            round_trip_time_ms: 2.0 * one_way_time_ms,
        }
    }
}

/// A modeled GPU execution of a fixed workload: one transfer plus
/// `iterations` of compute that runs `speedup`× faster on the GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuTransfer {
    pub data_size_bytes: usize,
    pub transfer_time_ms: f64,
    /// CPU time for ONE iteration of the workload (host baseline).
    pub compute_time_ms: f64,
    /// GPU speedup factor over the CPU for one iteration.
    pub speedup: f64,
}

/// Result of amortizing the transfer overhead over `actual_iterations`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmortizationAnalysis {
    /// Smallest iteration count at which the GPU path wins (u64::MAX = never).
    pub min_iterations_to_amortize: u64,
    pub actual_iterations: u64,
    pub amortized: bool,
    /// total CPU time / total GPU time for `actual_iterations`.
    pub net_speedup: f64,
}

impl GpuTransfer {
    /// Model a transfer of `data_size` bytes over a PCIe link of
    /// `pcie_bandwidth_gbps` GB/s. `compute_time_ms` defaults to a 1 ms CPU
    /// baseline and `speedup` to 1.0 (unknown); both are public fields the
    /// caller sets from measured profile data before analyzing.
    pub fn new(data_size: usize, pcie_bandwidth_gbps: f64) -> Self {
        let cost = TransferCost::new(data_size, pcie_bandwidth_gbps);
        GpuTransfer {
            data_size_bytes: data_size,
            transfer_time_ms: cost.one_way_time_ms,
            compute_time_ms: 1.0,
            speedup: 1.0,
        }
    }

    /// Amortization analysis for a workload that runs `iterations` times with
    /// a GPU speedup of `gpu_speedup` over the per-iteration CPU time.
    ///
    /// Total CPU time  = iterations * compute_time_ms.
    /// Total GPU time  = round-trip transfer + iterations * compute_time_ms / speedup.
    /// The transfer is amortized at the smallest n with
    ///   n * compute * (1 - 1/speedup) > round_trip_transfer.
    pub fn analyze_amortization(&self, iterations: u64, gpu_speedup: f64) -> AmortizationAnalysis {
        let overhead_ms = 2.0 * self.transfer_time_ms; // H2D + D2H round trip
        let cpu_total = iterations as f64 * self.compute_time_ms;
        let safe_speedup = if gpu_speedup.is_finite() && gpu_speedup > 0.0 {
            gpu_speedup
        } else {
            f64::MIN_POSITIVE
        };
        let gpu_total = overhead_ms + iterations as f64 * self.compute_time_ms / safe_speedup;
        let saving_per_iter = self.compute_time_ms * (1.0 - 1.0 / safe_speedup);
        let min_iterations = if saving_per_iter > 0.0 {
            if overhead_ms <= 0.0 {
                1
            } else {
                // float→int casts saturate at u64::MAX; saturating_add keeps
                // the infinite-transfer case (bandwidth 0) panic-free.
                ((overhead_ms / saving_per_iter).floor() as u64).saturating_add(1)
            }
        } else {
            u64::MAX // no per-iteration saving: transfer never amortizes
        };
        let amortized = iterations > 0 && min_iterations != u64::MAX && iterations >= min_iterations;
        let net_speedup = if iterations == 0 {
            1.0
        } else if gpu_total > 0.0 {
            cpu_total / gpu_total
        } else {
            f64::INFINITY
        };
        AmortizationAnalysis {
            min_iterations_to_amortize: min_iterations,
            actual_iterations: iterations,
            amortized,
            net_speedup,
        }
    }

    /// Admission decision (BASELINE Phase 11 gate): use the GPU only when the
    /// transfer cost is amortized over the actual iteration count.
    pub fn should_use_gpu(&self, iterations: u64, gpu_speedup: f64) -> bool {
        self.analyze_amortization(iterations, gpu_speedup).amortized
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transfer_amortization() {
        // 16 GB/s PCIe: 1 GB = 1e9 B takes 1e9 / 16e6 = 62.5 ms one way.
        let mut t = GpuTransfer::new(1_000_000_000, 16.0);
        assert!((t.transfer_time_ms - 62.5).abs() < 1e-9);
        t.compute_time_ms = 10.0;
        t.speedup = 10.0;

        // Round trip = 125 ms; saving/iter = 10 * (1 - 1/10) = 9 ms
        // → min iterations = floor(125 / 9) + 1 = 14.
        let a = t.analyze_amortization(100, 10.0);
        assert_eq!(a.min_iterations_to_amortize, 14);
        assert!(a.amortized);
        assert!(a.net_speedup > 1.0);
        // net = 100*10 / (125 + 100*10/10) = 1000 / 225 ≈ 4.44
        assert!((a.net_speedup - 1000.0 / 225.0).abs() < 1e-9);

        // Below the threshold the transfer is NOT amortized.
        let b = t.analyze_amortization(5, 10.0);
        assert!(!b.amortized);
        assert!(b.net_speedup < 1.0); // 50 / (125 + 5) ≈ 0.385

        // Exactly at the threshold it amortizes (strict inequality in the model).
        let c = t.analyze_amortization(14, 10.0);
        assert!(c.amortized);
    }

    #[test]
    fn test_gpu_should_use() {
        // 1 MB over 16 GB/s → 0.0625 ms one way, 0.125 ms round trip.
        let mut t = GpuTransfer::new(1_000_000, 16.0);
        t.compute_time_ms = 1.0;
        // saving/iter = 1 * (1 - 1/8) = 0.875 → min = floor(0.125/0.875)+1 = 1
        assert!(t.should_use_gpu(10, 8.0));
        // No speedup → never amortizes, regardless of iterations.
        assert!(!t.should_use_gpu(10, 1.0));
        assert!(!t.should_use_gpu(1_000_000, 1.0));
        // Zero iterations → nothing to amortize over.
        assert!(!t.should_use_gpu(0, 8.0));
        // Degenerate bandwidth (0 GB/s) → infinite transfer → never.
        let dead = GpuTransfer::new(1_000_000, 0.0);
        assert!(!dead.should_use_gpu(1_000_000, 100.0));
    }
}
