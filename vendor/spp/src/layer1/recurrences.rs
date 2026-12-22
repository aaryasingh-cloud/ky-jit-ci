//! SPP Layer 1 — Recurrence Decomposition
//!
//! Recognizes first-order recurrences in the loop's scalar statements and
//! converts them to parallel scan operations.
//!
//! A *scan* needs the added sequence to be computable elementwise, so an
//! accumulator updated from an array load (`s := s + A[i]`) is left to
//! [`crate::layer1::reductions`] — it is a reduction, and a reduction tree is
//! the mechanism for it. `s := s + c`, `s := c + s` and `s := s * c` are
//! scans: the sequence is known, so a prefix scan computes the same values.

use crate::layer1::types::ScanType;
use m0::ir::stmt::{ScalarExpr, StmtKind};
use m0::ir::Loop;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// A recognized recurrence
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Recurrence {
    pub var: usize,
    pub loop_level: usize,
    pub scan_type: ScanType,
    pub recurrence_id: Option<String>,
    pub access_indices: Vec<usize>,
    pub is_parallelizable: bool,
}

/// Specification for a parallel scan operation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelScanSpec {
    pub scan_type: ScanType,
    pub loop_level: usize,
    pub identity: String,
    pub operator: String,
}

/// Recurrence detector: runs detection once over a loop and serves the result.
pub struct RecurrenceDetector {
    recurrences: Vec<Recurrence>,
}

impl RecurrenceDetector {
    pub fn new(loop_: &Loop) -> Self {
        Self {
            recurrences: detect_recurrences(loop_),
        }
    }

    /// Detect all recurrences in the loop
    pub fn detect(&mut self) -> Vec<Recurrence> {
        self.recurrences.clone()
    }

    /// Convert a recognized recurrence to a parallel scan specification.
    ///
    /// `Some` only for the shapes this build recognizes by name; anything else
    /// is `None` rather than a guessed identity or operator.
    pub fn to_parallel_scan(&self, rec: &Recurrence) -> Option<ParallelScanSpec> {
        let (identity, operator) = match rec.recurrence_id.as_deref()? {
            "sum" => ("0", "add"),
            "product" => ("1", "mul"),
            _ => return None,
        };
        Some(ParallelScanSpec {
            scan_type: rec.scan_type.clone(),
            loop_level: rec.loop_level,
            identity: identity.to_string(),
            operator: operator.to_string(),
        })
    }
}

/// Entry point for recurrence detection.
pub fn detect_recurrences(loop_: &Loop) -> Vec<Recurrence> {
    let loop_level = loop_.depth.saturating_sub(1);
    let Some(stmts) = loop_.stmts.as_ref() else {
        return Vec::new();
    };

    let mut out: Vec<Recurrence> = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();
    for stmt in stmts {
        let StmtKind::Assign { target, expr } = &stmt.kind else {
            continue;
        };
        if seen.contains(target) {
            continue;
        }
        let Some(operator) = scan_operator(expr, *target) else {
            continue;
        };
        seen.insert(*target);
        out.push(Recurrence {
            var: *target,
            loop_level,
            // After the update the accumulator holds the prefix value over
            // `0..=i`, which is the inclusive scan. An exclusive scan needs a
            // second statement capturing the pre-update value, which this IR
            // does not model, so Exclusive is never claimed.
            scan_type: ScanType::Inclusive,
            recurrence_id: Some(operator.to_string()),
            access_indices: contributing_accesses(loop_, expr, *target),
            is_parallelizable: true,
        });
    }
    out
}

/// The scan operator of `s := s <op> x`, or `None` when the update is not a
/// first-order recurrence over a computable sequence.
fn scan_operator(expr: &ScalarExpr, target: usize) -> Option<&'static str> {
    let (is_add, operands) = match expr {
        ScalarExpr::Add(..) => (true, flatten_operands(expr)),
        ScalarExpr::Mul(..) => (false, flatten_operands(expr)),
        _ => return None,
    };
    if !operands.iter().any(|e| is_var(e, target)) {
        return None;
    }
    let others: Vec<&&ScalarExpr> = operands.iter().filter(|e| !is_var(e, target)).collect();
    if others.is_empty() {
        // `s := s` carries no sequence.
        return None;
    }
    if others
        .iter()
        .any(|e| matches!(e, ScalarExpr::Load { .. }))
    {
        // An array element is not computable elementwise here: that shape is a
        // reduction, reported by reductions.rs.
        return None;
    }
    Some(if is_add { "sum" } else { "product" })
}

/// Flatten a left/right-leaning `+`/`*` tree into its operands.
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

/// The accesses whose values flow into the recurrence, attributed by name.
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

    /// `for (i = 0; i < 8; i++) { s := <expr>; }` with scalars `[i, s, A]`.
    fn loop_with(expr: ScalarExpr) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 8, 1)],
            body: vec![acc(AccessKind::Write, "s", 0), acc(AccessKind::Read, "A", 1)],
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
                kind: StmtKind::Assign { target: 1, expr },
            }]),
            atomics: vec![],
        }
    }

    fn scalar(k: usize) -> ScalarExpr {
        ScalarExpr::Scalar(k)
    }

    #[test]
    fn an_inclusive_sum_scan_is_detected() {
        // s := s + 1
        let l = loop_with(ScalarExpr::Add(Box::new(scalar(1)), Box::new(ScalarExpr::Const(1))));
        let r = detect_recurrences(&l);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].var, 1);
        assert_eq!(r[0].scan_type, ScanType::Inclusive);
        assert_eq!(r[0].recurrence_id.as_deref(), Some("sum"));
        assert_eq!(r[0].loop_level, 0);
        assert!(r[0].is_parallelizable);
    }

    #[test]
    fn the_constant_may_come_first() {
        // s := 1 + s
        let l = loop_with(ScalarExpr::Add(Box::new(ScalarExpr::Const(1)), Box::new(scalar(1))));
        let r = detect_recurrences(&l);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].recurrence_id.as_deref(), Some("sum"));
    }

    #[test]
    fn a_scan_over_the_iv_is_detected() {
        // s := s + i
        let l = loop_with(ScalarExpr::Add(Box::new(scalar(1)), Box::new(ScalarExpr::Iv(0))));
        let r = detect_recurrences(&l);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].recurrence_id.as_deref(), Some("sum"));
    }

    #[test]
    fn a_product_scan_is_detected() {
        // s := s * 3
        let l = loop_with(ScalarExpr::Mul(Box::new(scalar(1)), Box::new(ScalarExpr::Const(3))));
        let r = detect_recurrences(&l);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].recurrence_id.as_deref(), Some("product"));
    }

    #[test]
    fn an_array_addend_is_a_reduction_not_a_scan() {
        // s := s + A[i] — an array load, so the sequence is not computable
        // elementwise here; reductions.rs reports this shape instead.
        let l = loop_with(ScalarExpr::Add(
            Box::new(scalar(1)),
            Box::new(ScalarExpr::Load {
                base: 2,
                index: Box::new(ScalarExpr::Iv(0)),
            }),
        ));
        assert!(detect_recurrences(&l).is_empty());
        // The same shape *is* a reduction.
        let r = crate::layer1::reductions::detect_reductions(&l);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].kind, crate::layer1::types::ReductionKind::Sum);
        // The load's base scalar is named "A", which is the A accesses' base.
        assert_eq!(r[0].access_indices, vec![1]);
    }

    #[test]
    fn a_self_assignment_is_not_a_scan() {
        // s := s
        let l = loop_with(scalar(1));
        assert!(detect_recurrences(&l).is_empty());
    }

    #[test]
    fn an_unrelated_update_is_not_a_scan() {
        // t := t + 1 where the detector is asked about s — here the target is
        // 2 (A), so nothing accumulates.
        let l = loop_with(ScalarExpr::Add(Box::new(scalar(1)), Box::new(ScalarExpr::Const(1))));
        let mut l2 = l.clone();
        if let Some(m0::ir::stmt::StmtKind::Assign { target, .. }) =
            l2.stmts.as_mut().map(|s| &mut s[0].kind)
        {
            *target = 2;
        }
        assert!(detect_recurrences(&l2).is_empty());
    }

    #[test]
    fn a_loop_without_statements_has_no_recurrences() {
        let mut l = loop_with(ScalarExpr::Const(0));
        l.stmts = None;
        assert!(detect_recurrences(&l).is_empty());
    }

    #[test]
    fn to_parallel_scan_names_the_identity_and_operator() {
        let l = loop_with(ScalarExpr::Add(Box::new(scalar(1)), Box::new(ScalarExpr::Const(1))));
        let mut d = RecurrenceDetector::new(&l);
        let r = d.detect();
        let spec = d.to_parallel_scan(&r[0]).expect("a sum scan has a spec");
        assert_eq!(spec.identity, "0");
        assert_eq!(spec.operator, "add");
        assert_eq!(spec.scan_type, ScanType::Inclusive);
        assert_eq!(spec.loop_level, 0);
    }

    #[test]
    fn a_product_scan_gets_the_product_spec() {
        let l = loop_with(ScalarExpr::Mul(Box::new(scalar(1)), Box::new(ScalarExpr::Const(2))));
        let mut d = RecurrenceDetector::new(&l);
        let r = d.detect();
        let spec = d.to_parallel_scan(&r[0]).expect("a product scan has a spec");
        assert_eq!(spec.identity, "1");
        assert_eq!(spec.operator, "mul");
    }

    #[test]
    fn an_unrecognized_recurrence_has_no_scan_spec() {
        let mut d = RecurrenceDetector::new(&loop_with(ScalarExpr::Const(0)));
        let rec = Recurrence {
            var: 1,
            loop_level: 0,
            scan_type: ScanType::Inclusive,
            recurrence_id: Some("mystery".into()),
            access_indices: vec![],
            is_parallelizable: false,
        };
        assert!(d.to_parallel_scan(&rec).is_none());
        assert!(d.detect().is_empty());
    }
}
