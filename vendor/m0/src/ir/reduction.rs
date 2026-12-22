//! Phase 5 §5.1.8 — reduction detection (Wolfe §7.2.3, "idiom recognition").
//!
//! `sum += a[i]` is the most common loop idiom in real code, and once a loop's
//! accumulator is recognised as a *reduction* it is parallelisable even though
//! the scalar dependence (`sum` flows across iterations) would otherwise make
//! the loop sequential. This module recognises the idiom.
//!
//! ```text
//! procedure DetectReduction(cfg, chains, frud):
//!     for each scalar definition d of variable M:
//!         is M used on the RHS of its own definition?   (self-use)
//!         is the operation associative and commutative?
//!         classify: sum, product, max, min, count
//! ```
//!
//! ## Where the "self-use" comes from
//!
//! The spec reads the self-use out of `frud.def_to_use[d]`. In a φ-structured
//! CFG the use of `M` on the RHS of `M := M + x` is reached by the loop-header
//! φ (the previous iteration's value), a hop the *direct* FRUD relation does not
//! take — so a literal `frud` lookup misses the very idiom this module exists to
//! find. The authoritative operand list is the definition's own right-hand side,
//! so that is what decides `self-use` here; `frud` is still consulted and a
//! `frud` self-link is accepted as equivalent. The deviation is documented
//! because it changes what the analysis *can* see, not because it weakens it.
//!
//! ## Classification
//!
//! `ScalarRhs` carries the operator shape but **not** a callee's name, so a
//! `Call` (which is how `max`/`min`/`MaxWithIndex` would arrive) cannot be
//! classified into `Max`/`Min`/`MaxWithIndex` here: those need the function
//! name, which the scalar IR does not record. The kinds this module emits are
//! therefore `Sum`, `Product` and `Count`; the others are reachable by
//! extending `ScalarRhs::Call` to carry a name, and the module says so rather
//! than guessing a `Call` is a `Max`.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::fud::scalardd::find_loops;
use crate::fud::{compute_dominators, FudChains};
use crate::ir::cfg::CFG;
use crate::ir::scalar::{DefId, ScalarRhs};

/// The kind of reduction (Wolfe §7.2.3).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", tag = "kind")]
pub enum ReductionKind {
    /// `M := M + x` — a summation accumulator.
    Sum,
    /// `M := M * x` — a product accumulator.
    Product,
    /// `M := max(M, x)`.
    Max,
    /// `M := min(M, x)`.
    Min,
    /// `M := max(M, x)` with an index tie-break.
    MaxWithIndex,
    /// `M := M + 1` — an occurrence count.
    Count,
    /// User-defined associative-commutative reduction.
    /// The `name` identifies the operation (e.g., "custom_add", "bitwise_or").
    /// The `identity` is the identity element for the operation.
    /// The `is_ac` flag asserts the operation is associative and commutative.
    /// The checker MUST re-verify these properties.
    UserDefined {
        name: String,
        identity: i64,
        is_ac: bool,
    },
}

impl ReductionKind {
    pub fn as_str(&self) -> String {
        match self {
            ReductionKind::Sum => "sum".to_string(),
            ReductionKind::Product => "product".to_string(),
            ReductionKind::Max => "max".to_string(),
            ReductionKind::Min => "min".to_string(),
            ReductionKind::MaxWithIndex => "max-with-index".to_string(),
            ReductionKind::Count => "count".to_string(),
            ReductionKind::UserDefined { name, .. } => name.clone(),
        }
    }

    /// Is the underlying operator associative and commutative? Only such an
    /// operator can be re-associated across iterations.
    pub fn is_associative_commutative(&self) -> bool {
        match self {
            ReductionKind::UserDefined { is_ac, .. } => *is_ac,
            ReductionKind::MaxWithIndex => false,
            _ => true,
        }
    }

    /// Get the identity element for this reduction kind.
    pub fn identity(&self) -> Option<i64> {
        match self {
            ReductionKind::UserDefined { identity, .. } => Some(*identity),
            ReductionKind::Sum => Some(0),
            ReductionKind::Product => Some(1),
            ReductionKind::Max => Some(i64::MIN),
            ReductionKind::Min => Some(i64::MAX),
            ReductionKind::Count => Some(0),
            ReductionKind::MaxWithIndex => None,
        }
    }
}

/// A recognised reduction: `var` accumulates in loop `loop_` under `op`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reduction {
    /// The scalar variable being accumulated.
    pub var: usize,
    /// The operator, as a short stable string (`"add"`, `"mul"`).
    pub op: String,
    pub kind: ReductionKind,
    /// The header block of the loop the reduction lives in.
    pub loop_: usize,
    /// For user-defined reductions, the identity element.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<i64>,
}

// ============================================================================
// Item 4 — the checker-side re-proof of the reduction properties
// ============================================================================

/// The domain the re-proof enumerates.
///
/// It is deliberately small but *boundary-rich*: the consecutive run
/// `-8..=8` exercises every sign and equality pattern the lattice operations
/// distinguish, and the extreme values (`i64::MIN`, `i64::MAX`, the powers of
/// two and their midpoints) exercise the overflow paths of the partial
/// arithmetic operations. The extremes are what make the identity search
/// unambiguous: `max`'s identity can only be `i64::MIN` once `i64::MIN` is in
/// the domain, and `min`'s only `i64::MAX`.
const AC_DOMAIN: &[i64] = &[
    -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    i64::MIN, i64::MIN + 1, i64::MIN / 2, i64::MIN / 2 + 1,
    i64::MAX / 2, i64::MAX / 2 - 1, i64::MAX - 1, i64::MAX,
    -(1 << 62), 1 << 62, -(1 << 31), 1 << 31,
];

/// The candidate identity elements the re-proof searches.
///
/// Every built-in kind's identity is in this set, and the search requires the
/// winner to be *unique* over [`AC_DOMAIN`] — so a kind whose identity the set
/// does not pin down is refused rather than guessed.
const IDENTITY_CANDIDATES: &[i64] = &[0, 1, -1, i64::MIN, i64::MAX];

/// The checked binary operator a built-in reduction kind accumulates with.
///
/// `None` for the kinds that have no re-provable operator: `MaxWithIndex` is
/// not commutative (the index tie-break makes `max(M,x)` and `max(x,M)` record
/// different indices), and `UserDefined` has no definition in this IR to prove
/// anything about.
fn builtin_op(kind: &ReductionKind) -> Option<fn(i64, i64) -> Option<i64>> {
    match kind {
        // `Count` accumulates with `+ 1`, so its operator is addition.
        ReductionKind::Sum | ReductionKind::Count => Some(|a, b| a.checked_add(b)),
        ReductionKind::Product => Some(|a, b| a.checked_mul(b)),
        ReductionKind::Max => Some(|a, b| Some(a.max(b))),
        ReductionKind::Min => Some(|a, b| Some(a.min(b))),
        ReductionKind::MaxWithIndex | ReductionKind::UserDefined { .. } => None,
    }
}

/// Re-prove, from the operation's own definition, that `kind`'s operator is
/// associative and commutative and that `claimed_identity` is its identity.
///
/// Returns the independently re-derived identity on success. This is the
/// checker-side half of stubs.md §3 item 4: *"the checker MUST re-derive these
/// properties symbolically — either from a declared property table or by an
/// independent proof route. No 'trust me' that a user-supplied operator is AC."*
/// The proof route here is the independent one.
///
/// # What "associative and commutative" means for a *checked* operator
///
/// `Sum`/`Product` accumulate with checked `i64` arithmetic, which is a
/// **partial** operation: it is defined exactly when the true result is
/// representable, and undefined (the analyzer's fail-closed `Unknown`) when it
/// is not. So the property proved is:
///
/// * **commutativity** — for all `a, b` in the domain, whenever both
///   `op(a, b)` and `op(b, a)` are defined they are equal;
/// * **associativity** — for all `a, b, c`, whenever both associations are
///   defined they are equal.
///
/// That is AC *modulo the checked-arithmetic domain*, and the qualification is
/// load-bearing rather than a hedge: where an intermediate result would
/// overflow, the two associations can differ (one defined, one not), and a
/// parallel reduction that reaches such a point has no well-defined value to
/// re-associate. The discipline that makes this sound is the crate's existing
/// one — checked arithmetic everywhere that feeds a certificate, overflow ⇒
/// `Unknown` (stubs.md §1, H-2). A reduction whose accumulation would overflow
/// is refused by that rule before this proof is ever consulted, so the
/// certified claim is exactly: *on the domain where the operator is defined, it
/// is AC, and the reduction stays on that domain or degrades to Unknown*.
///
/// The enumeration over [`AC_DOMAIN`] is what makes the argument checkable
/// rather than asserted. For the total operators (`Max`/`Min`) the case
/// analysis is exhaustive in the strong sense: the outcome of `max(a, b)`
/// depends only on which of `a < b`, `a == b`, `a > b` holds, and the domain
/// contains instances of all three patterns in every combination the operator
/// can distinguish — so a violation anywhere in `i64` would be a violation of
/// the total-order axioms, and would appear here. For the partial operators
/// (`+`, `*`) the argument is: any counterexample *not* involving an overflow
/// would be a counterexample of exact integer arithmetic, which is
/// associative and commutative; and the overflow cases are exactly the ones the
/// checked-arithmetic discipline refuses. The domain's boundary values put both
/// halves of that argument under test.
///
/// # The identity
///
/// The identity is *derived*, not read off the kind: the re-proof searches
/// [`IDENTITY_CANDIDATES`] for the elements `e` with `op(e, x) == x` for every
/// `x` in the domain, requires the winner to be unique, and then requires
/// `claimed_identity` to equal it. A detector that reported the wrong identity
/// therefore produces a certificate its own checker rejects — which is what the
/// reduction fuzz's seeded-wrong-identity case exercises.
pub fn reprove_ac(kind: &ReductionKind, claimed_identity: Option<i64>) -> Result<i64, String> {
    let op = match builtin_op(kind) {
        Some(op) => op,
        None => {
            return Err(match kind {
                ReductionKind::MaxWithIndex => {
                    "MaxWithIndex is not commutative (the index tie-break records which \
                     operand won), so it cannot be re-associated across iterations"
                        .to_string()
                }
                ReductionKind::UserDefined { name, .. } => {
                    format!(
                        "user-defined operator {name:?} has no definition in this IR, so its \
                         associativity, commutativity and identity cannot be re-proved"
                    )
                }
                _ => unreachable!("every other kind has a built-in operator"),
            })
        }
    };

    // ---- commutativity ----
    for &a in AC_DOMAIN {
        for &b in AC_DOMAIN {
            match (op(a, b), op(b, a)) {
                (Some(x), Some(y)) => {
                    if x != y {
                        return Err(format!(
                            "operator for {kind:?} is not commutative: {a} op {b} = {x} but \
                             {b} op {a} = {y}"
                        ));
                    }
                }
                // One side defined and the other not: the operator is
                // undefined there, so no equality is claimed (see the module
                // comment on the checked-arithmetic domain).
                _ => {}
            }
        }
    }

    // ---- associativity ----
    for &a in AC_DOMAIN {
        for &b in AC_DOMAIN {
            for &c in AC_DOMAIN {
                let left = match op(a, b) {
                    Some(ab) => op(ab, c),
                    None => None,
                };
                let right = match op(b, c) {
                    Some(bc) => op(a, bc),
                    None => None,
                };
                match (left, right) {
                    (Some(x), Some(y)) => {
                        if x != y {
                            return Err(format!(
                                "operator for {kind:?} is not associative: ({a} op {b}) op {c} = \
                                 {x} but {a} op ({b} op {c}) = {y}"
                            ));
                        }
                    }
                    // Both undefined, or one undefined: nothing is claimed where
                    // the operator is undefined (see the module comment).
                    _ => {}
                }
            }
        }
    }

    // ---- identity: derived, then compared with the claim ----
    let mut derived: Option<i64> = None;
    for &e in IDENTITY_CANDIDATES {
        let is_identity = AC_DOMAIN.iter().all(|&x| match op(e, x) {
            Some(v) => v == x,
            // An identity must be defined on the whole domain; if it is not,
            // it is not this operator's identity.
            None => false,
        });
        if is_identity {
            if derived.is_some() {
                return Err(format!(
                    "the identity of {kind:?} is not uniquely determined over the proof domain"
                ));
            }
            derived = Some(e);
        }
    }
    let derived = derived.ok_or_else(|| {
        format!("no identity element for {kind:?} was found in the candidate set")
    })?;
    match claimed_identity {
        Some(id) if id == derived => Ok(derived),
        Some(id) => Err(format!(
            "claimed identity {id} but the operator's identity is {derived}"
        )),
        None => Err(format!(
            "a reduction claim must carry the identity element (derived: {derived})"
        )),
    }
}

/// Classify a right-hand side that has already been shown to read `M`.
///
/// `Some(Count)` for `M + 1`; `Some(Sum)` for any other `+`; `Some(Product)`
/// for `*`. `Call`/`Unknown`/a bare `Var`/a constant are `None` — not
/// associative-commutative accumulations this IR can name.
pub fn classify_rhs(rhs: &ScalarRhs) -> Option<(ReductionKind, &'static str)> {
    match rhs {
        ScalarRhs::Add(xs) => {
            // `M + 1` (a count) is a two-operand sum with a literal `1`.
            let has_one = xs.iter().any(|x| matches!(x, ScalarRhs::Const(1)));
            let has_complex = xs.iter().any(|x| {
                matches!(x, ScalarRhs::Var(_) | ScalarRhs::Add(_) | ScalarRhs::Mul(_))
            });
            if has_one && has_complex && xs.len() == 2 {
                Some((ReductionKind::Count, "add"))
            } else {
                Some((ReductionKind::Sum, "add"))
            }
        }
        ScalarRhs::Mul(_) => Some((ReductionKind::Product, "mul")),
        _ => None,
    }
}

/// The three-valued answer to "is `var`'s update under `rhs` a parallelisable
/// reduction?".
///
/// Item 4's soundness boundary lives here. The analyzer may certify a reduction
/// only when it can *re-prove* the operator's associativity, commutativity and
/// identity — so the answer is never a guess:
///
/// * [`ReductionAnswer::Recognized`] — a built-in operator whose properties the
///   checker re-proves from its definition ([`reprove_ac`]).
/// * [`ReductionAnswer::Unknown`] — an accumulation under an operator this IR
///   cannot certify. The loop is *not* claimed to be a reduction, and no
///   `Claim::Reduction` is emitted for it; the conservative answer is the safe
///   one (Invariant B: `Unknown` is always safe, a wrong reduction claim is
///   catastrophic).
/// * [`ReductionAnswer::NotAReduction`] — no self-referential accumulation at
///   all.
///
/// A user-defined operator arrives as [`ScalarRhs::Call`], which carries no
/// operator name in this IR — so it cannot be classified, and it is refused
/// rather than assumed AC. That is the whole of Item 4's "user-defined" story:
/// the vocabulary exists (`ReductionKind::UserDefined`) so a consumer can name
/// what it was told, but nothing in this analyzer produces or certifies it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReductionAnswer {
    /// A recognized built-in kind, with its operator string.
    Recognized(ReductionKind, &'static str),
    /// An accumulation this analyzer refuses to certify, with the reason.
    Unknown(String),
    /// Not a reduction: the right-hand side does not accumulate `var`.
    NotAReduction,
}

/// The three-valued classification of `rhs` as an update of `var`.
///
/// `var` must already have been shown to be read by `rhs` (the self-use that
/// makes an accumulation a reduction); this function answers what *kind* of
/// accumulation it is, or refuses.
pub fn classify_reduction_answer(rhs: &ScalarRhs, var: usize) -> ReductionAnswer {
    let mut read = Vec::new();
    rhs.collect_vars(&mut read);
    if !read.contains(&var) {
        // No self-use, so this is not an accumulation of `var` at all. (An
        // `Unknown` right-hand side reads nothing this IR can see, so it lands
        // here too — and the conservative answer, no claim, is the one it gets.)
        return ReductionAnswer::NotAReduction;
    }
    match classify_rhs(rhs) {
        Some((kind, op)) => ReductionAnswer::Recognized(kind, op),
        None => match rhs {
            // A call is the shape a user-defined operator arrives in. The IR
            // records no callee name at this level, so there is nothing to
            // re-prove AC against: refuse rather than guess.
            ScalarRhs::Call(_) => ReductionAnswer::Unknown(format!(
                "variable {var} accumulates under a user-defined operator, which this \
                 analyzer cannot prove associative or commutative"
            )),
            _ => ReductionAnswer::NotAReduction,
        },
    }
}

/// §5.1.8: the reductions in `cfg`.
///
/// A definition of variable `M` is a reduction update when its right-hand side
/// reads `M` (the accumulator's previous value) and applies an
/// associative-commutative operator. Only definitions inside a loop are
/// reported — a self-referencing assignment outside a loop is not a reduction —
/// and each `(var, loop_)` pair is reported once.
pub fn detect_reductions(cfg: &CFG, chains: &FudChains) -> Vec<Reduction> {
    let dom = compute_dominators(cfg);
    let loops = find_loops(cfg, &dom);
    let ix = cfg.index();
    let mut out = Vec::new();
    let mut seen: HashSet<(usize, usize)> = HashSet::new();

    for (d, site) in ix.defs.iter().enumerate() {
        let d = DefId(d);
        let var = site.var;
        // The definition's actual RHS, located by its block/statement/order.
        let rhs = cfg.blocks[site.block].stmts[site.stmt].defs[site.order].rhs.clone();
        let answer = classify_reduction_answer(&rhs, var);
        // FRUD self-link, accepted as an equivalent route to the same fact.
        let from_frud = chains.frud.uses_of(d).iter().any(|u| ix.uses[u.0].var == var);
        let (kind, op) = match answer {
            ReductionAnswer::Recognized(kind, op) => (kind, op),
            // An accumulation under an operator this analyzer cannot certify
            // (a user-defined call, an unmodelled operator) is *refused*: no
            // reduction is reported, so no `Claim::Reduction` can be emitted
            // for it. The FRUD route establishes self-use, never the operator's
            // properties, so it cannot rescue an uncertifiable operator.
            ReductionAnswer::Unknown(_) => continue,
            ReductionAnswer::NotAReduction if from_frud => match classify_rhs(&rhs) {
                Some(k) => k,
                None => continue,
            },
            ReductionAnswer::NotAReduction => continue,
        };
        // The innermost enclosing loop's header; a def outside every loop is
        // not a loop reduction and is not reported.
        let Some(header) = loops
            .iter()
            .filter(|l| l.body.contains(&site.block))
            .min_by_key(|l| l.body.len())
            .map(|l| l.header)
        else {
            continue;
        };
        if seen.insert((var, header)) {
            let identity = match &kind {
                ReductionKind::UserDefined { identity, .. } => Some(*identity),
                _ => kind.identity(),
            };
            out.push(Reduction { var, op: op.to_string(), kind, loop_: header, identity });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fud::{build_cfg_from_loop, build_fud_chains};
    use crate::ir::stmt::{ScalarExpr, Stmt as LoopStmt, StmtKind};
    use crate::ir::{Access, AccessKind, IndexKind, IV, Loop, OffsetValue, ScalarTy, ScalarVar};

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
            index_kind: IndexKind::Affine,
        }
    }

    /// `for (i = 0; i < 8; i++) { sum = <expr>; }` with one scalar statement.
    fn loop_with(expr: ScalarExpr) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 8, 1)],
            body: vec![acc(AccessKind::Write, "sum", 0), acc(AccessKind::Read, "A", 1)],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![
                ScalarVar { name: "i".into(), ty: ScalarTy::I64 },
                ScalarVar { name: "sum".into(), ty: ScalarTy::I64 },
                ScalarVar { name: "k".into(), ty: ScalarTy::I64 },
            ],
            stmts: Some(vec![LoopStmt { id: 0, kind: StmtKind::Assign { target: 1, expr } }]),
            atomics: vec![],
        }
    }

    fn reductions_of(l: &Loop) -> Vec<Reduction> {
        let cfg = build_cfg_from_loop(l).unwrap();
        let (_a, chains) = build_fud_chains(&cfg);
        detect_reductions(&cfg, &chains)
    }

    #[test]
    fn sum_is_detected() {
        // sum := sum + A[i]  (scalar 1 + scalar 2)
        let l = loop_with(ScalarExpr::Add(
            Box::new(ScalarExpr::Scalar(1)),
            Box::new(ScalarExpr::Scalar(2)),
        ));
        let r = reductions_of(&l);
        assert!(r.iter().any(|x| x.var == 1 && x.kind == ReductionKind::Sum), "{r:?}");
    }

    #[test]
    fn product_is_detected() {
        let l = loop_with(ScalarExpr::Mul(
            Box::new(ScalarExpr::Scalar(1)),
            Box::new(ScalarExpr::Const(2)),
        ));
        let r = reductions_of(&l);
        assert!(r.iter().any(|x| x.kind == ReductionKind::Product), "{r:?}");
    }

    #[test]
    fn count_is_detected() {
        let l = loop_with(ScalarExpr::Add(
            Box::new(ScalarExpr::Scalar(1)),
            Box::new(ScalarExpr::Const(1)),
        ));
        let r = reductions_of(&l);
        assert!(r.iter().any(|x| x.kind == ReductionKind::Count), "{r:?}");
    }

    #[test]
    fn a_non_accumulating_assignment_is_not_a_reduction() {
        let l = loop_with(ScalarExpr::Const(3));
        let r = reductions_of(&l);
        assert!(r.iter().all(|x| x.var != 1), "{r:?}");
    }

    #[test]
    fn reduction_kind_round_trips() {
        for k in [
            ReductionKind::Sum,
            ReductionKind::Product,
            ReductionKind::Max,
            ReductionKind::Min,
            ReductionKind::MaxWithIndex,
            ReductionKind::Count,
        ] {
            let s = serde_json::to_string(&k).unwrap();
            let back: ReductionKind = serde_json::from_str(&s).unwrap();
            assert_eq!(back, k);
        }
    }

    // -----------------------------------------------------------------------
    // Item 4 — the three-valued answer and the AC/identity re-proof
    // -----------------------------------------------------------------------

    #[test]
    fn a_user_defined_operator_is_refused_not_guessed() {
        // `sum := my_op(sum)` arrives as `Call(1)` — an arbitrary function
        // applied to the accumulator. There is no operator definition to
        // re-prove, so the answer is Unknown — never a Recognized kind the
        // checker could not stand behind.
        let rhs = ScalarRhs::Call(1);
        let answer = classify_reduction_answer(&rhs, 1);
        assert!(
            matches!(answer, ReductionAnswer::Unknown(ref r) if r.contains("user-defined")),
            "got {answer:?}"
        );
        // A call that does not read the accumulator is not an accumulation.
        assert_eq!(
            classify_reduction_answer(&ScalarRhs::Call(0), 1),
            ReductionAnswer::NotAReduction
        );
        // An unmodelled operator reads nothing this IR can see, so it is not an
        // accumulation — and it is certainly not a certified one.
        assert_eq!(
            classify_reduction_answer(&ScalarRhs::Unknown, 1),
            ReductionAnswer::NotAReduction
        );
        // A non-accumulating right-hand side is simply not a reduction.
        assert_eq!(
            classify_reduction_answer(&ScalarRhs::Const(3), 1),
            ReductionAnswer::NotAReduction
        );
        assert_eq!(
            classify_reduction_answer(&ScalarRhs::Var(0), 1),
            ReductionAnswer::NotAReduction
        );
    }

    #[test]
    fn the_builtin_kinds_are_recognized() {
        let add = ScalarRhs::Add(vec![ScalarRhs::Var(1), ScalarRhs::Var(2)]);
        assert_eq!(
            classify_reduction_answer(&add, 1),
            ReductionAnswer::Recognized(ReductionKind::Sum, "add")
        );
        let mul = ScalarRhs::Mul(vec![ScalarRhs::Var(1), ScalarRhs::Var(2)]);
        assert_eq!(
            classify_reduction_answer(&mul, 1),
            ReductionAnswer::Recognized(ReductionKind::Product, "mul")
        );
        let count = ScalarRhs::Add(vec![ScalarRhs::Var(1), ScalarRhs::Const(1)]);
        assert_eq!(
            classify_reduction_answer(&count, 1),
            ReductionAnswer::Recognized(ReductionKind::Count, "add")
        );
    }

    #[test]
    fn every_builtin_kind_re_proves_its_own_identity() {
        for kind in [
            ReductionKind::Sum,
            ReductionKind::Product,
            ReductionKind::Count,
            ReductionKind::Max,
            ReductionKind::Min,
        ] {
            let derived = reprove_ac(&kind, kind.identity())
                .unwrap_or_else(|e| panic!("{kind:?} must re-prove: {e}"));
            assert_eq!(derived, kind.identity().unwrap(), "{kind:?}");
        }
    }

    #[test]
    fn a_seeded_wrong_identity_is_rejected() {
        // The fuzz oracle's seeded case: Sum's identity is 0, not 1.
        let e = reprove_ac(&ReductionKind::Sum, Some(1)).unwrap_err();
        assert!(e.contains("claimed identity 1"), "{e}");
        // Product's identity is 1, not 0.
        let e = reprove_ac(&ReductionKind::Product, Some(0)).unwrap_err();
        assert!(e.contains("claimed identity 0"), "{e}");
        // Max's identity is i64::MIN, not 0.
        let e = reprove_ac(&ReductionKind::Max, Some(0)).unwrap_err();
        assert!(e.contains("claimed identity 0"), "{e}");
        // Min's identity is i64::MAX, not i64::MIN.
        let e = reprove_ac(&ReductionKind::Min, Some(i64::MIN)).unwrap_err();
        assert!(e.contains("claimed identity"), "{e}");
        // A missing identity is a rejection, not a default.
        let e = reprove_ac(&ReductionKind::Sum, None).unwrap_err();
        assert!(e.contains("must carry the identity"), "{e}");
    }

    #[test]
    fn the_uncertifiable_kinds_are_refused() {
        let e = reprove_ac(&ReductionKind::MaxWithIndex, None).unwrap_err();
        assert!(e.contains("not commutative"), "{e}");
        let user = ReductionKind::UserDefined {
            name: "custom_add".into(),
            identity: 0,
            is_ac: true,
        };
        let e = reprove_ac(&user, Some(0)).unwrap_err();
        assert!(e.contains("cannot be re-proved"), "{e}");
        // Even a kind that *asserts* it is AC is refused: the assertion is
        // exactly the "trust me" Invariant A forbids.
        let liar = ReductionKind::UserDefined {
            name: "liar".into(),
            identity: 0,
            is_ac: true,
        };
        assert!(reprove_ac(&liar, Some(0)).is_err());
    }

    #[test]
    fn the_checked_domain_boundary_is_exercised() {
        // The proof domain must contain the extremes that pin the identities
        // down and the overflow paths of the partial operators. A domain that
        // lost them would make the identity search ambiguous.
        assert!(AC_DOMAIN.contains(&i64::MIN));
        assert!(AC_DOMAIN.contains(&i64::MAX));
        assert!(AC_DOMAIN.contains(&0));
        assert!(AC_DOMAIN.iter().any(|&x| x < 0 && x > -8));
        // Associativity is only *claimed* where both associations are defined;
        // the domain contains triples where exactly one is.
        let op = builtin_op(&ReductionKind::Sum).unwrap();
        let one_sided = AC_DOMAIN.iter().any(|&a| {
            AC_DOMAIN.iter().any(|&b| {
                AC_DOMAIN.iter().any(|&c| {
                    let left = op(a, b).and_then(|ab| op(ab, c));
                    let right = op(b, c).and_then(|bc| op(a, bc));
                    left.is_some() != right.is_some()
                })
            })
        });
        assert!(one_sided, "the domain must exercise the partial-operator boundary");
    }

    /// Deterministic xorshift64, the convention used by the crate's fuzzers.
    fn xorshift_red(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Item 4's differential fuzz, with enumeration as the oracle.
    ///
    /// Two oracles, neither of which is the code under test:
    ///
    /// 1. **The detector's own output.** Every reduction the detector reports on
    ///    a generated loop must be re-proved by `reprove_ac` with the identity
    ///    the detector derived — the checker's arm does exactly this, so the
    ///    fuzz asserts the arm would accept every built-in kind the detector
    ///    recognizes.
    /// 2. **Brute-force enumeration of the operator.** For every built-in kind,
    ///    associativity and commutativity are re-enumerated over the proof
    ///    domain directly from the operator, and every *seeded wrong identity*
    ///    (each candidate that is not the derived one) must be rejected.
    #[test]
    fn fuzz_reduction_ac_reproof_against_enumeration() {
        let mut state: u64 = 0x1319_8a2e_0370_7344;
        let mut tested = 0u64;
        let mut bad = 0u64;
        let mut examples: Vec<String> = Vec::new();

        let builtins = [
            ReductionKind::Sum,
            ReductionKind::Product,
            ReductionKind::Count,
            ReductionKind::Max,
            ReductionKind::Min,
        ];

        // ---- Oracle 2: the operator, enumerated directly. ----
        for kind in &builtins {
            let op = builtin_op(kind).expect("a built-in kind has an operator");
            // Commutativity, brute-forced.
            for &a in AC_DOMAIN {
                for &b in AC_DOMAIN {
                    tested += 1;
                    if let (Some(x), Some(y)) = (op(a, b), op(b, a)) {
                        if x != y {
                            bad += 1;
                            examples.push(format!("{kind:?}: {a} op {b} != {b} op {a}"));
                        }
                    }
                }
            }
            // Associativity, brute-forced, only where both sides are defined.
            for &a in AC_DOMAIN {
                for &b in AC_DOMAIN {
                    for &c in AC_DOMAIN {
                        tested += 1;
                        let left = op(a, b).and_then(|ab| op(ab, c));
                        let right = op(b, c).and_then(|bc| op(a, bc));
                        if let (Some(x), Some(y)) = (left, right) {
                            if x != y {
                                bad += 1;
                                examples.push(format!(
                                    "{kind:?}: ({a} op {b}) op {c} != {a} op ({b} op {c})"
                                ));
                            }
                        }
                    }
                }
            }
            // The identity is derived independently of `ReductionKind::identity`:
            // it is the unique candidate the operator accepts. Every other
            // candidate is a seeded wrong identity and must be rejected.
            let derived = IDENTITY_CANDIDATES
                .iter()
                .copied()
                .find(|&c| reprove_ac(kind, Some(c)).is_ok());
            tested += 1;
            let Some(derived) = derived else {
                bad += 1;
                examples.push(format!("{kind:?}: no candidate identity verifies"));
                continue;
            };
            for &cand in IDENTITY_CANDIDATES {
                if cand == derived {
                    continue;
                }
                tested += 1;
                if reprove_ac(kind, Some(cand)).is_ok() {
                    bad += 1;
                    examples.push(format!("{kind:?}: wrong identity {cand} accepted"));
                }
            }
            // The kind's own declared identity must be the derived one — this is
            // the check a seeded `identity()` bug trips.
            tested += 1;
            if kind.identity() != Some(derived) {
                bad += 1;
                examples.push(format!(
                    "{kind:?}: declared identity {:?} but the operator's is {derived}",
                    kind.identity()
                ));
            }
        }

        // ---- Oracle 1: the detector's own output. ----
        // Random accumulator updates over the recognized shapes; whatever the
        // detector reports must be re-provable with its own identity, which is
        // exactly what the checker's arm requires.
        for _ in 0..2000 {
            let shape = xorshift_red(&mut state) % 3;
            let expr = match shape {
                0 => ScalarExpr::Add(
                    Box::new(ScalarExpr::Scalar(1)),
                    Box::new(ScalarExpr::Scalar(2)),
                ),
                1 => ScalarExpr::Mul(
                    Box::new(ScalarExpr::Scalar(1)),
                    Box::new(ScalarExpr::Const(2)),
                ),
                _ => ScalarExpr::Add(
                    Box::new(ScalarExpr::Scalar(1)),
                    Box::new(ScalarExpr::Const(1)),
                ),
            };
            let l = loop_with(expr);
            let cfg = build_cfg_from_loop(&l).unwrap();
            let (_a, chains) = build_fud_chains(&cfg);
            for r in detect_reductions(&cfg, &chains) {
                tested += 1;
                if let Err(e) = reprove_ac(&r.kind, r.identity) {
                    bad += 1;
                    if examples.len() < 5 {
                        examples.push(format!("detector reported {:?}: {e}", r.kind));
                    }
                }
            }
        }

        println!("reduction AC fuzz: tested={tested} bad={bad}");
        for ex in &examples {
            println!("  BAD {ex}");
        }
        assert_eq!(bad, 0, "reduction AC fuzz found {} violations", bad);
    }
}