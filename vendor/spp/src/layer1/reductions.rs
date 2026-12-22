//! SPP Layer 1 — Reduction Generalization
//!
//! Detects associative-commutative (AC) accumulations in the loop's scalar
//! statements and enables parallel reduction trees for them.
//!
//! Detection is SPP's own pattern match over the loop IR artifact
//! (`m0::ir::stmt::StmtKind::Assign` + `ScalarExpr`); it never calls into
//! `m0::decide`. A reduction that UDDP *certified* arrives through
//! [`crate::layer1::cert`] (`Claim::Reduction`) and is merged in by the
//! pipeline, so the two routes agree by construction rather than by trust.

use crate::layer1::types::ReductionKind;
use m0::ir::stmt::{ScalarExpr, StmtKind};
use m0::ir::Loop;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// A recognized reduction operation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reduction {
    pub var: usize,
    pub loop_level: usize,
    pub kind: ReductionKind,
    pub access_indices: Vec<usize>,
    pub identity: Option<String>,
    pub is_proven_ac: bool,
}

/// Binary operator representation
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryOp {
    pub lhs: String,
    pub rhs: String,
    pub result: String,
}

/// Proof that an identity element exists
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdentityProof {
    pub identity: String,
    pub left_identity: bool,
    pub right_identity: bool,
}

/// Proof of associativity
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssociativityProof {
    pub steps: Vec<String>,
    pub verified: bool,
}

/// Proof of commutativity
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommutativityProof {
    pub steps: Vec<String>,
    pub verified: bool,
}

/// The operators this build can prove associative and commutative. Anything
/// outside the table is *not* proven, however plausible it looks.
const AC_OPERATORS: &[&str] = &["add", "mul", "min", "max", "and", "or", "xor", "+", "*"];

/// Reduction detector: runs detection once over a loop and serves the result.
pub struct ReductionDetector {
    reductions: Vec<Reduction>,
}

impl ReductionDetector {
    pub fn new(loop_: &Loop) -> Self {
        Self {
            reductions: detect_reductions(loop_),
        }
    }

    /// Detect all reductions in the loop
    pub fn detect(&mut self) -> Vec<Reduction> {
        self.reductions.clone()
    }

    /// Verify that a user-defined operation is associative and commutative.
    ///
    /// The proof obligation is discharged only for the operators in
    /// [`AC_OPERATORS`], where the algebraic identity is stated explicitly. A
    /// user-defined operator is reported *unverified*: proving it needs the
    /// operation's semantics, which a name does not carry.
    pub fn verify_ac_properties(&self, op: &BinaryOp) -> (AssociativityProof, CommutativityProof) {
        let known = AC_OPERATORS.contains(&op.lhs.as_str())
            && op.lhs == op.rhs
            && op.rhs == op.result;
        if known {
            let name = &op.lhs;
            (
                AssociativityProof {
                    steps: vec![format!(
                        "(a {} b) {} c = a {} (b {} c): associativity of `{}` over the value type",
                        name, name, name, name, name
                    )],
                    verified: true,
                },
                CommutativityProof {
                    steps: vec![format!(
                        "a {} b = b {} a: commutativity of `{}` over the value type",
                        name, name, name
                    )],
                    verified: true,
                },
            )
        } else {
            let reason = format!(
                "no proof: `{}` is not in the AC operator table {:?}",
                op.lhs, AC_OPERATORS
            );
            (
                AssociativityProof {
                    steps: vec![reason.clone()],
                    verified: false,
                },
                CommutativityProof {
                    steps: vec![reason],
                    verified: false,
                },
            )
        }
    }
}

/// Entry point for reduction detection.
///
/// A statement `M := M <op> x` is a reduction when its right-hand side reads
/// `M` (the accumulator's previous value) under an AC operator. Only the
/// innermost loop level is reported: a `Loop`'s statement body *is* the
/// innermost body.
pub fn detect_reductions(loop_: &Loop) -> Vec<Reduction> {
    let loop_level = loop_.depth.saturating_sub(1);
    let Some(stmts) = loop_.stmts.as_ref() else {
        return Vec::new();
    };

    let mut out: Vec<Reduction> = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();
    for stmt in stmts {
        let StmtKind::Assign { target, expr } = &stmt.kind else {
            continue;
        };
        if seen.contains(target) {
            continue;
        }
        let Some(kind) = classify_ac_update(expr, *target) else {
            continue;
        };
        seen.insert(*target);
        let identity = identity_of(&kind);
        out.push(Reduction {
            var: *target,
            loop_level,
            kind,
            access_indices: contributing_accesses(loop_, expr, *target),
            identity,
            is_proven_ac: true,
        });
    }
    out
}

/// Classify `expr` as an AC accumulation of `target`, if it is one.
///
/// `M + x` (and `x + M`) is a sum; `M * x` a product. m0's `Count` — `M + 1`,
/// an occurrence count — is the *same operator* as summation with identity 0,
/// and SPP's vocabulary has no separate Count kind, so it maps to
/// [`ReductionKind::Sum`] rather than being invented as a new kind.
fn classify_ac_update(expr: &ScalarExpr, target: usize) -> Option<ReductionKind> {
    match expr {
        ScalarExpr::Add(..) => {
            let operands = flatten_operands(expr);
            if !operands.iter().any(|e| is_var(e, target)) {
                return None;
            }
            Some(ReductionKind::Sum)
        }
        ScalarExpr::Mul(..) => {
            let operands = flatten_operands(expr);
            if !operands.iter().any(|e| is_var(e, target)) {
                return None;
            }
            Some(ReductionKind::Product)
        }
        _ => None,
    }
}

/// Flatten a left/right-leaning `+`/`*` tree into its operands, so
/// `M + a + b` is recognized as well as `M + a`.
fn flatten_operands(expr: &ScalarExpr) -> Vec<&ScalarExpr> {
    match expr {
        ScalarExpr::Add(a, b) | ScalarExpr::Mul(a, b) => {
            let mut out = flatten_operands(a);
            out.extend(flatten_operands(b));
            out
        }
        other => vec![other],
    }
}

/// Does this expression read scalar variable `v`? `Iv(k)` and `Scalar(k)` name
/// the same variable space (m0 registers the IVs as scalars `0..depth`).
fn is_var(expr: &ScalarExpr, v: usize) -> bool {
    matches!(expr, ScalarExpr::Scalar(k) | ScalarExpr::Iv(k) if *k == v)
}

/// The accesses whose values flow into the accumulation: an operand that is a
/// `Load` (or a scalar) whose name matches one of the loop's access bases.
/// Empty when the addend cannot be attributed to an access — which is the
/// honest answer, not a guess.
fn contributing_accesses(loop_: &Loop, expr: &ScalarExpr, target: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for operand in flatten_operands(expr) {
        if is_var(operand, target) {
            continue;
        }
        let scalar_idx = match operand {
            ScalarExpr::Scalar(k) | ScalarExpr::Iv(k) => Some(*k),
            ScalarExpr::Load { base, .. } => Some(*base),
            _ => None,
        };
        let Some(k) = scalar_idx else { continue };
        let Some(name) = loop_.scalars.get(k).map(|s| &s.name) else {
            continue;
        };
        for (i, access) in loop_.body.iter().enumerate() {
            if &access.base == name && !out.contains(&i) {
                out.push(i);
            }
        }
    }
    out
}

fn identity_of(kind: &ReductionKind) -> Option<String> {
    match kind {
        ReductionKind::Sum => Some("0".to_string()),
        ReductionKind::Product => Some("1".to_string()),
        ReductionKind::Min => Some(i64::MIN.to_string()),
        ReductionKind::Max => Some(i64::MAX.to_string()),
        ReductionKind::And => Some("-1".to_string()),
        ReductionKind::Or | ReductionKind::Xor => Some("0".to_string()),
        ReductionKind::UserDefined { identity, .. } => Some(identity.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m0::ir::{Access, AccessKind, IV, OffsetValue, ScalarTy, ScalarVar};

    fn acc(kind: AccessKind, base: &str, index: i64) -> Access {
        Access {
    array_length: None,
            kind,
            base: base.into(),
            index: vec![index],
            elem_size: 8,
            offset: OffsetValue::Const(0),
            expr: None,
            indirect: None,
            guard: None,
            range: None,
            index_kind: m0::ir::IndexKind::Affine,
        }
    }

    /// `for (i = 0; i < 8; i++) { <target> := <expr>; }` with scalars
    /// `[i, s, A]` so an operand naming `A` attributes to the A accesses.
    fn loop_with(expr: ScalarExpr, target: usize) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 8, 1)],
            body: vec![
                acc(AccessKind::Write, "s", 0),
                acc(AccessKind::Read, "A", 1),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![
                ScalarVar { name: "i".into(), ty: ScalarTy::I64 },
                ScalarVar { name: "s".into(), ty: ScalarTy::I64 },
                ScalarVar { name: "A".into(), ty: ScalarTy::I64 },
            ],
            stmts: Some(vec![m0::ir::stmt::Stmt {
                id: 0,
                kind: StmtKind::Assign { target, expr },
            }]),
            atomics: vec![],
        }
    }

    fn scalar(k: usize) -> ScalarExpr {
        ScalarExpr::Scalar(k)
    }

    #[test]
    fn sum_is_detected() {
        // s := s + A[i]
        let l = loop_with(
            ScalarExpr::Add(Box::new(scalar(1)), Box::new(scalar(2))),
            1,
        );
        let r = detect_reductions(&l);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].var, 1);
        assert_eq!(r[0].kind, ReductionKind::Sum);
        assert_eq!(r[0].loop_level, 0);
        assert_eq!(r[0].identity.as_deref(), Some("0"));
        assert!(r[0].is_proven_ac);
        // The operand names scalar 2 = "A", which is the A accesses' base.
        assert_eq!(r[0].access_indices, vec![1]);
    }

    #[test]
    fn sum_is_detected_with_the_accumulator_on_the_right() {
        // s := A[i] + s
        let l = loop_with(
            ScalarExpr::Add(Box::new(scalar(2)), Box::new(scalar(1))),
            1,
        );
        let r = detect_reductions(&l);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].kind, ReductionKind::Sum);
    }

    #[test]
    fn a_flattened_chain_is_detected() {
        // s := s + A[i] + A[i]  (left-leaning Add tree)
        let l = loop_with(
            ScalarExpr::Add(
                Box::new(ScalarExpr::Add(Box::new(scalar(1)), Box::new(scalar(2)))),
                Box::new(scalar(2)),
            ),
            1,
        );
        let r = detect_reductions(&l);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].kind, ReductionKind::Sum);
    }

    #[test]
    fn product_is_detected() {
        // s := s * 2
        let l = loop_with(
            ScalarExpr::Mul(Box::new(scalar(1)), Box::new(ScalarExpr::Const(2))),
            1,
        );
        let r = detect_reductions(&l);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].kind, ReductionKind::Product);
        assert_eq!(r[0].identity.as_deref(), Some("1"));
    }

    #[test]
    fn a_count_is_a_sum_because_it_is_the_same_operator() {
        // s := s + 1 — m0 calls this Count; summation with identity 0 is the
        // same operator and SPP has no separate Count kind.
        let l = loop_with(
            ScalarExpr::Add(Box::new(scalar(1)), Box::new(ScalarExpr::Const(1))),
            1,
        );
        let r = detect_reductions(&l);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].kind, ReductionKind::Sum);
        assert_eq!(r[0].identity.as_deref(), Some("0"));
    }

    #[test]
    fn a_non_accumulating_assignment_is_not_a_reduction() {
        // s := 3
        let l = loop_with(ScalarExpr::Const(3), 1);
        assert!(detect_reductions(&l).is_empty());
    }

    #[test]
    fn an_update_of_another_variable_is_not_a_reduction_of_the_target() {
        // t := s + 1 — s accumulates nothing.
        let l = loop_with(
            ScalarExpr::Add(Box::new(scalar(1)), Box::new(ScalarExpr::Const(1))),
            2,
        );
        assert!(detect_reductions(&l).is_empty());
    }

    #[test]
    fn a_loop_without_statements_has_no_reductions() {
        let mut l = loop_with(ScalarExpr::Const(0), 1);
        l.stmts = None;
        assert!(detect_reductions(&l).is_empty());
    }

    #[test]
    fn the_detector_serves_what_detection_found() {
        let l = loop_with(
            ScalarExpr::Add(Box::new(scalar(1)), Box::new(scalar(2))),
            1,
        );
        let mut d = ReductionDetector::new(&l);
        let r = d.detect();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].kind, ReductionKind::Sum);
    }

    #[test]
    fn known_operators_are_proven_ac_and_unknown_ones_are_not() {
        let d = ReductionDetector::new(&loop_with(ScalarExpr::Const(0), 1));
        let op = BinaryOp {
            lhs: "add".into(),
            rhs: "add".into(),
            result: "add".into(),
        };
        let (assoc, comm) = d.verify_ac_properties(&op);
        assert!(assoc.verified);
        assert!(comm.verified);
        assert!(!assoc.steps.is_empty());

        let bogus = BinaryOp {
            lhs: "frobnicate".into(),
            rhs: "frobnicate".into(),
            result: "frobnicate".into(),
        };
        let (assoc, comm) = d.verify_ac_properties(&bogus);
        assert!(!assoc.verified);
        assert!(!comm.verified);
        assert!(assoc.steps[0].contains("no proof"));
    }

    #[test]
    fn a_mismatched_operator_triple_is_not_proven() {
        let d = ReductionDetector::new(&loop_with(ScalarExpr::Const(0), 1));
        let op = BinaryOp {
            lhs: "add".into(),
            rhs: "mul".into(),
            result: "add".into(),
        };
        let (assoc, _) = d.verify_ac_properties(&op);
        assert!(!assoc.verified);
    }
}
