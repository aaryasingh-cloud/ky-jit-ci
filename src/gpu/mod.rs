// Post-M5 (BASELINE Phase 11): GPU / PIM experiments — OPTIONAL RESEARCH.
//
// Per BASELINE.md Phase 11, GPU/PIM experiments are admitted only when the
// workload amortizes the host↔device transfer cost. This module is a
// deterministic COST MODEL only: it performs no hardware access, no FFI, and
// no unsafe pointer dereference. `GpuKernel::launch` / `PimKernel::execute`
// validate their configuration and return deterministic modeled timings, so
// the release path (JX-VM + JX-Metal) is never affected — a failed trial
// leaves the release path usable (M5 freeze rule).

pub mod transfer;
pub mod kernel;
pub mod pim;

pub use transfer::{GpuTransfer, TransferCost, AmortizationAnalysis};
pub use kernel::{GpuKernel, KernelLaunch, GpuResult, GpuArg, GpuBuffer, GpuError};
pub use pim::{PimKernel, PimMemory, PimResult, PimOp, PimError};
