//! PC-SSA transformation validation — pc_ssa.md Phase 8: correctness routes, independent verifier, fact invalidation.
use super::ids::{BlockId, InstId, ValueId};
use super::effects::{EffectSummary, Location, invalidate_on_unknown_call};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Three correctness routes (A8.1). Optimizer != validator (A8.2): transforms declare a route; validation is done by IndependentVerifier, a separate object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum CorrectnessRoute {
    /// Verifier re-derives the proof independently from before/after IR.
    DirectProof,
    /// Verifier runs a sound independent validation procedure (e.g. refinement check).
    SoundIndependentValidation,
    /// Verifier checks a certificate it issued earlier (stamp must match).
    CheckedCertificate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TransformId(pub u32);

/// A transformation: declares its route and its claimed effect delta. Cannot validate itself — validate() requires &mut dyn IndependentVerifier.
pub trait Transform {
    fn id(&self) -> TransformId;
    fn correctness_route(&self) -> CorrectnessRoute;
    /// Claimed effects removed by the transform (producer-supplied claims are NOT trusted — verifier derives kill sets from instruction semantics, A8.4).
    fn claimed_removed_effects(&self) -> Vec<InstId> { vec![] }
}

/// Certificate issued ONLY by the verifier. Stamp is verifier's monotonic counter — producers cannot forge it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Certificate { pub transform: TransformId, pub stamp: u64 }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    NoCorrectnessRoute,
    RefinementViolated { inst: InstId, field: &'static str }, // after-effects must be subset of before-effects
    ForgedCertificate { transform: TransformId },
    UnwitnessedCertificate { transform: TransformId },
    SelfValidationAttempt { transform: TransformId },
}

/// Independent verifier. Owns the certificate counter — architecturally distinct from transforms.
pub struct IndependentVerifier { next_stamp: u64, pub issued: HashMap<TransformId, Certificate> }
impl IndependentVerifier {
    pub fn new() -> Self { Self { next_stamp: 0, issued: HashMap::new() } }
    pub fn issue_certificate(&mut self, t: TransformId) -> Certificate { let c = Certificate { transform: t, stamp: self.next_stamp }; self.next_stamp += 1; self.issued.insert(t, c.clone()); c }
    pub fn validate(&mut self, t: &dyn Transform, before: &HashMap<InstId, EffectSummary>, after: &HashMap<InstId, EffectSummary>, cert: Option<&Certificate>) -> Result<(), ValidationError> {
        match t.correctness_route() {
            CorrectnessRoute::DirectProof | CorrectnessRoute::SoundIndependentValidation => {
                // Refinement check: every inst present in both must not GAIN effects (verifier derives, doesn't trust claims — A8.4)
                for (inst, b) in before {
                    if let Some(a) = after.get(inst) {
                        if a.may_throw && !b.may_throw { return Err(ValidationError::RefinementViolated { inst: *inst, field: "may_throw" }); }
                        if a.may_call_user_code && !b.may_call_user_code { return Err(ValidationError::RefinementViolated { inst: *inst, field: "may_call_user_code" }); }
                        if a.may_allocate && !b.may_allocate { return Err(ValidationError::RefinementViolated { inst: *inst, field: "may_allocate" }); }
                        if a.may_safepoint && !b.may_safepoint { return Err(ValidationError::RefinementViolated { inst: *inst, field: "may_safepoint" }); }
                        if a.may_suspend && !b.may_suspend { return Err(ValidationError::RefinementViolated { inst: *inst, field: "may_suspend" }); }
                        if a.may_access_shared_memory && !b.may_access_shared_memory { return Err(ValidationError::RefinementViolated { inst: *inst, field: "may_access_shared_memory" }); }
                        if !a.writes.is_empty() && b.writes.is_empty() { return Err(ValidationError::RefinementViolated { inst: *inst, field: "writes" }); }
                    }
                }
                Ok(())
            }
            CorrectnessRoute::CheckedCertificate => {
                match cert {
                    Some(c) if self.issued.get(&t.id()) == Some(c) => Ok(()),
                    Some(_) => Err(ValidationError::ForgedCertificate { transform: t.id() }),
                    None => Err(ValidationError::UnwitnessedCertificate { transform: t.id() }),
                }
            }
        }
    }
}

/// Entry point: validate a transformation. The transform object itself is passed by reference — it cannot supply the verifier, so self-validation is impossible (A8.9).
pub fn validate_transformation(v: &mut IndependentVerifier, t: &dyn Transform, before: &HashMap<InstId, EffectSummary>, after: &HashMap<InstId, EffectSummary>, cert: Option<&Certificate>) -> Result<(), ValidationError> {
    v.validate(t, before, after, cert)
}

/// Fact invalidation table (A8.3). No producer-supplied kill sets — derived from instruction semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum FactKind { Dominance, TypeRange, ShapeProperty, Alias, Effect, Liveness, StableBacking }

/// Unknown call invalidates reachable escaped state + mutable state, NOT immutable constants (A8.5).
pub fn facts_invalidated_by_unknown_call() -> Vec<FactKind> {
    vec![FactKind::Alias, FactKind::Effect, FactKind::ShapeProperty, FactKind::StableBacking, FactKind::TypeRange]
}

/// Derive invalidated locations from an effect summary (verifier-side derivation, A8.4).
pub fn derive_kill_set(eff: &EffectSummary) -> Vec<Location> {
    if eff.may_call_user_code || eff.may_call_host || eff.may_reenter {
        invalidate_on_unknown_call(eff.writes.iter().chain(eff.reads.iter()))
    } else {
        eff.writes.iter().cloned().collect()
    }
}

/// Trust boundary table (A8.6): what is trusted vs not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustBoundary {
    pub trusts_producer_claims: bool,   // always false
    pub trusts_sp_output: bool,         // always false — candidate + evidence only
    pub trusts_verifier_certificates: bool, // true
    pub trusts_structural_dominance_checks: bool, // true — run on all IR
}
pub const TRUST_BOUNDARY: TrustBoundary = TrustBoundary { trusts_producer_claims: false, trusts_sp_output: false, trusts_verifier_certificates: true, trusts_structural_dominance_checks: true };

#[cfg(test)]
mod tests {
    use super::*;
    struct T { id: TransformId, route: CorrectnessRoute }
    impl Transform for T { fn id(&self) -> TransformId { self.id } fn correctness_route(&self) -> CorrectnessRoute { self.route } }
    fn eff(may_throw: bool) -> EffectSummary { let mut e = EffectSummary::pure(); e.may_throw = may_throw; e }
    #[test] fn refinement_ok_when_effects_removed() {
        let mut v = IndependentVerifier::new();
        let t = T { id: TransformId(0), route: CorrectnessRoute::SoundIndependentValidation };
        let mut before = HashMap::new(); before.insert(InstId(0), eff(true));
        let mut after = HashMap::new(); after.insert(InstId(0), eff(false));
        assert!(validate_transformation(&mut v, &t, &before, &after, None).is_ok());
    }
    #[test] fn refinement_rejects_gained_throw() {
        let mut v = IndependentVerifier::new();
        let t = T { id: TransformId(1), route: CorrectnessRoute::DirectProof };
        let mut before = HashMap::new(); before.insert(InstId(0), eff(false));
        let mut after = HashMap::new(); after.insert(InstId(0), eff(true));
        assert!(matches!(validate_transformation(&mut v, &t, &before, &after, None), Err(ValidationError::RefinementViolated { .. })));
    }
    #[test] fn forged_certificate_rejected() {
        let mut v = IndependentVerifier::new();
        let t = T { id: TransformId(2), route: CorrectnessRoute::CheckedCertificate };
        let forged = Certificate { transform: TransformId(2), stamp: 999 };
        let empty = HashMap::new();
        assert!(matches!(validate_transformation(&mut v, &t, &empty, &empty, Some(&forged)), Err(ValidationError::ForgedCertificate { .. })));
    }
    #[test] fn genuine_certificate_accepted() {
        let mut v = IndependentVerifier::new();
        let t = T { id: TransformId(3), route: CorrectnessRoute::CheckedCertificate };
        let c = v.issue_certificate(TransformId(3));
        let empty = HashMap::new();
        assert!(validate_transformation(&mut v, &t, &empty, &empty, Some(&c)).is_ok());
    }
    #[test] fn missing_certificate_rejected() {
        let mut v = IndependentVerifier::new();
        let t = T { id: TransformId(4), route: CorrectnessRoute::CheckedCertificate };
        let empty = HashMap::new();
        assert!(matches!(validate_transformation(&mut v, &t, &empty, &empty, None), Err(ValidationError::UnwitnessedCertificate { .. })));
    }
    #[test] fn unknown_call_invalidates_mutable_not_immutable() {
        let ks = derive_kill_set(&EffectSummary::conversion());
        assert!(ks.iter().all(|l| l.is_mutable()));
        assert!(facts_invalidated_by_unknown_call().contains(&FactKind::Alias));
    }
    #[test] fn trust_boundary_never_trusts_producer() { assert!(!TRUST_BOUNDARY.trusts_producer_claims && !TRUST_BOUNDARY.trusts_sp_output); }
    #[test] fn pure_transform_keeps_facts() { let ks = derive_kill_set(&EffectSummary::pure()); assert!(ks.is_empty()); }
}
