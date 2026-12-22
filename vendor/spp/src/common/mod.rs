//! SPP Common types and utilities

pub mod ipa;
pub mod points;

use serde::{Deserialize, Serialize};

use crate::layer1::{Layer1Config, DependenceAnalysis};

/// SPP configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SppConfig {
    pub layer1: Layer1Config,
    // pub layer2: Layer2Config,
    // pub layer3: Layer3Config,
    // pub layer4: Layer4Config,
    // pub layer5: Layer5Config,
}

impl Default for SppConfig {
    fn default() -> Self {
        Self {
            layer1: Layer1Config::default(),
        }
    }
}

/// SPP analysis result (combines all layers)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SppResult {
    pub layer1: DependenceAnalysis,
    // pub layer2: Layer2Result,
    // pub layer3: Layer3Result,
    // pub layer4: Layer4Result,
    // pub layer5: Layer5Result,
}

/// Error types
#[derive(Debug, thiserror::Error)]
pub enum SppError {
    #[error("Invalid loop: {0}")]
    InvalidLoop(String),
    #[error("Analysis failed: {0}")]
    AnalysisFailed(String),
    #[error("Certificate verification failed: {0}")]
    CertificateFailed(String),
    #[error("Configuration error: {0}")]
    ConfigError(String),
}

pub type Result<T> = std::result::Result<T, SppError>;

/// Loop stub for when SPP runs independently of UDDP
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopStub {
    pub depth: usize,
    pub hash: String,
}

impl LoopStub {
    pub fn new(depth: usize) -> Self {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(format!("loop_{}", depth).as_bytes());
        Self {
            depth,
            hash: format!("{:x}", h.finalize()),
        }
    }

    /// The degenerate loop this stub describes: `depth` induction variables
    /// over `[0, 8)` and an empty body.
    ///
    /// This exists for the compatibility shim
    /// ([`crate::layer1::spp_layer1_analyze_stub`]) only — a stub carries no
    /// accesses, so the loop it describes has none either. Its hash is *not*
    /// the stub's hash; the shim keeps the stub's placeholder identity.
    pub fn to_loop(&self) -> m0::ir::Loop {
        let ivs = (0..self.depth)
            .map(|k| m0::ir::IV::new(format!("i{}", k), 0, 8, 1))
            .collect();
        m0::ir::Loop {
            depth: self.depth,
            ivs,
            body: vec![],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::common::{LoopStub, SppConfig};

    #[test]
    fn test_config_default() {
        let config = SppConfig::default();
        assert!(config.layer1.enable_ipa);
    }

    #[test]
    fn test_loop_stub_to_loop() {
        let stub = LoopStub::new(2);
        let loop_ = stub.to_loop();
        assert_eq!(loop_.depth, 2);
        assert_eq!(loop_.ivs.len(), 2);
        assert!(loop_.body.is_empty());
        // The stub's hash is a placeholder identity, not the loop's hash.
        assert_ne!(loop_.hash(), stub.hash);
        assert!(loop_.validate().is_ok());
    }

    #[test]
    fn test_loop_stub_to_loop_depth_one() {
        let stub = LoopStub::new(1);
        let loop_ = stub.to_loop();
        assert_eq!(loop_.ivs.len(), 1);
        assert_eq!(loop_.ivs[0].name, "i0");
        assert_eq!(loop_.ivs[0].lower, 0);
        assert_eq!(loop_.ivs[0].upper, 8);
        assert_eq!(loop_.ivs[0].step, 1);
    }
}