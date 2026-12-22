//! SPP — Speculative Polyhedral Parallelization
//!
//! Layer 1: Dependence Engine
//! Layer 2: Parallel Version Generation
//! Layer 3: SPP-HX (Hierarchical Execution Optimizer)
//! Layer 4: Speculation Tiers
//! Layer 5: Acceleration

pub mod layer1;
pub mod layer2;
pub mod layer3;
pub mod layer4;
pub mod layer5;
pub mod common;

// Re-export layer1 types for public API
pub use layer1::{
    DependenceAnalysis, Layer1Config, LoopKind, EnumCaps, EffectSummary,
    DependenceType, Direction, ReductionKind, ScanType, NonAffineDependence,
    ParallelizationResult, MemoryOrder, AtomicOp, AliasInfo, ReductionInfo,
    RecurrenceInfo, CrossLoopDependence, DependenceEdge, RuntimeTest, OrderedDependence,
    spp_layer1_analyze, spp_layer1_analyze_with_certs, spp_layer1_analyze_with_program,
    spp_layer1_analyze_full, spp_layer1_analyze_stub, spp_layer1_analyze_cert_file,
    CertifiedAnalysis,
};

// Re-export the UDDP certificate-consumption surface (AGENTS.md §8 item 1).
pub use layer1::cert::{
    claims_to_edges, consume_certificates, parse_certificate_json, read_certificate_file,
    verify_loop_hash, CertBundle, CertConsumption, CertEntry, CertFacts,
};

// Re-export layer2 emit module, autotuner, runtime, and HardwareModel from layer3
pub use layer2::emit;
pub use layer2::autotuner;
pub use layer2::runtime;
pub use layer3::HardwareModel;

#[cfg(test)]
mod tests {
    use super::*;
    use m0::ir::{Access, AccessKind, IV, OffsetValue};

    /// `for (i = 0; i < 64; i++) { B[i] = A[i]; }` — distinct arrays.
    fn copy_loop() -> m0::ir::Loop {
        m0::ir::Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 64, 1)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "B".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: m0::ir::IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: m0::ir::IndexKind::Affine,
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        }
    }

    #[test]
    fn test_layer1_entry() {
        let loop_ = copy_loop();
        let config = Layer1Config::default();
        let analysis = spp_layer1_analyze(&loop_, &config);
        assert_eq!(analysis.loop_hash, loop_.hash());
        // Distinct arrays: the base-name alias pass proves independence, so
        // Doall is sound with no certificate in hand.
        assert_eq!(analysis.loop_kind, LoopKind::Doall);
    }

    #[test]
    fn test_layer1_entry_with_a_certificate() {
        use m0::certificate::{Claim, Witness};
        let loop_ = copy_loop();
        let cert = m0::certificate::Certificate {
            level: "M0".into(),
            loop_hash: loop_.hash(),
            pair: (0, 1),
            claim: Claim::None,
            witness: Witness::IntSolution { i: vec![0], j: vec![0] },
            checker: "m0-check".into(),
        };
        let analysis = spp_layer1_analyze_with_certs(&loop_, &[cert], &Layer1Config::default());
        assert_eq!(analysis.loop_kind, LoopKind::Doall);
        assert_eq!(analysis.edges.len(), 1);
        assert!(matches!(analysis.edges[0].dep_type, DependenceType::None));
    }
}
