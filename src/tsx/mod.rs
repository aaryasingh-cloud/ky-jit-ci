// Hardware TSX Lock Elision — Post-M5 (BASELINE Phase 11)
// Intel TSX (RTM/HLE) hardware transactional memory for lock elision.
// This is NOT the software STM system; it is hardware TSX lock elision.

pub mod elision;
pub mod fallback;
pub mod detector;

pub use elision::{TsxLockElision, ElisionStats, ElisionResult};
pub use fallback::{FallbackLock, FallbackStrategy, FallbackResult};
pub use detector::{TsxDetector, CpuFeatures, TsxSupport};