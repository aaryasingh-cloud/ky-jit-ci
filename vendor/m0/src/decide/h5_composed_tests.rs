//! H-5: Composed interaction tests for multi-level firing precedence.

#[cfg(test)]
mod h5_composed_tests {
    use crate::decide::{self, Decision};
    use crate::ir::*;

    fn loop_with_accesses(ivs: Vec<IV>, body: Vec<Access>, chase: Option<PointerChase>, recursion: Option<Recursion>) -> Loop {
        Loop { depth: ivs.len(), ivs, body, recursion, chase, assertions: vec![], scalars: vec![], stmts: None, atomics: vec![], }
    }

    fn simple_access(base: &str, kind: AccessKind, index: Vec<i64>, offset: i64) -> Access {
        Access {
    array_length: None, base: base.to_string(), kind, index, index_kind: IndexKind::Affine, elem_size: 1, offset: OffsetValue::Const(offset), range: None, guard: None, indirect: None, expr: None }
    }

    fn guarded_access(base: &str, kind: AccessKind, index: Vec<i64>, offset: i64, guard: Guard) -> Access {
        Access {
    array_length: None, base: base.to_string(), kind, index, index_kind: IndexKind::Affine, elem_size: 1, offset: OffsetValue::Const(offset), range: None, guard: Some(guard), indirect: None, expr: None }
    }

    fn expr_access(base: &str, kind: AccessKind, expr: &str) -> Access {
        Access {
    array_length: None, base: base.to_string(), kind, index: vec![1], index_kind: IndexKind::Affine, elem_size: 1, offset: OffsetValue::Const(0), range: None, guard: None, indirect: None, expr: Some(expr.to_string()) }
    }

    fn indirect_access(base: &str, kind: AccessKind, ind: Indirect) -> Access {
        Access {
    array_length: None, base: base.to_string(), kind, index: vec![0], index_kind: IndexKind::Affine, elem_size: 1, offset: OffsetValue::Const(0), range: None, guard: None, indirect: Some(ind), expr: None }
    }

    fn make_guard(iv: usize, op: CmpOp, bound: i64) -> Guard {
        Guard { constraints: vec![Cmp { iv, op, bound }] }
    }

    #[test]
    fn h5_m5_before_m3() {
        let chase = PointerChase {
            var: "p".into(),
            init: 0,
            table: vec![1, 2, 3, 4],
            table_expr: None,
            max_steps: 4,
            accessed_base: "A".into(),
        };
        let recursion = Recursion {
            func: "f".into(),
            iv_name: "i".into(),
            iv_init: 0,
            iv_step: 1,
            iv_bound: 4,
            bound_op: CmpOp::Lt,
            companion: None, other_params: vec![],
        };
        let l = loop_with_accesses(
            vec![IV::new("i", 0, 4, 1)],
            vec![
                simple_access("A", AccessKind::Write, vec![1], 0),
                simple_access("A", AccessKind::Read, vec![1], 1),
            ],
            Some(chase),
            Some(recursion),
        );
        let (d, cert) = decide::decide(&l, 0, 1);
        assert!(matches!(d, Decision::Exact(_)), "M5 should fire for chase loop");
        if let Some(c) = cert {
            assert_eq!(c.level, "M5");
        }
    }

    #[test]
    fn h5_m3_before_m2g() {
        let recursion = Recursion {
            func: "f".into(),
            iv_name: "i".into(),
            iv_init: 0,
            iv_step: 1,
            iv_bound: 8,
            bound_op: CmpOp::Lt,
            companion: None, other_params: vec![],
        };
        let l = loop_with_accesses(
            vec![IV::new("i", 0, 8, 1)],
            vec![
                expr_access("A", AccessKind::Write, "i << 1"),
                expr_access("A", AccessKind::Read, "i + 2"),
            ],
            None,
            Some(recursion),
        );
        let (d, cert) = decide::decide(&l, 0, 1);
        // M3 still fires first — the precedence this test pins: a recursion
        // loop is M3's, and it normalizes the surface `expr` into the
        // subscripts the program really evaluates (`A[2i]` against `A[i+2]`)
        // before forwarding the pair to M0.
        //
        // The verdict this test used to pin was `Exact([0])`, and it was
        // unsound: M3 forwarded the *placeholder* `index`/`offset` of the
        // `expr` accesses (`A[i]` against `A[i]`, distance 0 at every
        // iteration), which is a subscript the program never evaluates. The
        // true colliding pairs are `2i == j + 2` for `i ∈ [1, 5)`, at four
        // distances {-1, 0, 1, 2} — non-unique, so F-1 declines and the
        // artifact carries the `CarriedDependence` existence claim instead.
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("not unique")),
            "M3 normalizes the exprs; the true distance set is non-unique, got {:?}",
            d
        );
        assert!(!matches!(d, Decision::Exact(_)), "must not certify a placeholder Exact");
        if let Some(c) = cert {
            assert_eq!(c.level, "M3");
            assert!(
                matches!(c.claim, crate::certificate::Claim::CarriedDependence),
                "the F-1 decline carries the existence claim, got {:?}",
                c.claim
            );
        } else {
            panic!("the F-1 decline carries a CarriedDependence cert, got None");
        }
    }

    #[test]
    fn h5_m2g_before_m2a() {
        let ind = Indirect {
            base: "B".into(),
            index: vec![1],
            offset: 0,
            table: None,
            domain_lo: 0,
            domain_hi: 8,
        };
        let l = loop_with_accesses(
            vec![IV::new("i", 0, 8, 1)],
            vec![
                expr_access("A", AccessKind::Write, "i * 2"),
                indirect_access("A", AccessKind::Read, ind),
            ],
            None,
            None,
        );
        let (d, cert) = decide::decide(&l, 0, 1);
        // F-1: M2g still fires first — it normalizes the surface `expr` so the
        // pair reaches M0 in its input language (the precedence this test pins).
        // But the normalized pair (write A[2i], read whose indirect M2g leaves
        // for M0 as the placeholder subscript 0) collides at eight distances
        // {0..7}, so the uniqueness gate declines. The honest verdict is Unknown
        // with the F-1 reason — never a single wrong Exact.
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("not unique")),
            "F-1: expected Unknown (non-unique distance), got {:?}", d
        );
        assert!(!matches!(d, Decision::Exact(_)), "F-1: must not certify a wrong Exact");
        // Per the recorded amendment (stubs.md §2026-10-19), the decline now
        // carries a CarriedDependence existence cert — never a distance cert.
        assert!(
            matches!(&cert, Some(c) if matches!(c.claim, crate::certificate::Claim::CarriedDependence)),
            "F-1 decline should carry a CarriedDependence cert, got {:?}", cert
        );
        assert!(
            !matches!(&cert, Some(c) if matches!(c.claim, crate::certificate::Claim::Exact(_) | crate::certificate::Claim::Direction(_))),
            "F-1 decline must not carry a distance cert, got {:?}", cert
        );
    }

    #[test]
    fn h5_m2a_before_m4() {
        let ind = Indirect {
            base: "B".into(),
            index: vec![2],
            offset: 1,
            table: None,
            domain_lo: 0,
            domain_hi: 8,
        };
        let l = loop_with_accesses(
            vec![IV::new("i", 0, 8, 1)],
            vec![
                indirect_access("A", AccessKind::Write, ind.clone()),
                indirect_access("A", AccessKind::Read, Indirect { base: "B".into(), index: vec![1], offset: 0, table: None, domain_lo: 0, domain_hi: 8 }),
            ],
            None,
            None,
        );
        let (d, cert) = decide::decide(&l, 0, 1);
        // F-1: M2a still fires first — it flattens the injective affine
        // indirection so the pair reaches M0 (the precedence this test pins).
        // But the flattened pair (write A[2i+1], read A[i]) collides at four
        // distances {1,2,3,4}, so the uniqueness gate declines. The honest
        // verdict is Unknown with the F-1 reason — never a single wrong Exact.
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("not unique")),
            "F-1: expected Unknown (non-unique distance), got {:?}", d
        );
        assert!(!matches!(d, Decision::Exact(_)), "F-1: must not certify a wrong Exact");
        // Per the recorded amendment (stubs.md §2026-10-19), the decline now
        // carries a CarriedDependence existence cert — never a distance cert.
        assert!(
            matches!(&cert, Some(c) if matches!(c.claim, crate::certificate::Claim::CarriedDependence)),
            "F-1 decline should carry a CarriedDependence cert, got {:?}", cert
        );
        assert!(
            !matches!(&cert, Some(c) if matches!(c.claim, crate::certificate::Claim::Exact(_) | crate::certificate::Claim::Direction(_))),
            "F-1 decline must not carry a distance cert, got {:?}", cert
        );
    }

    #[test]
    fn h5_m4_before_m2b() {
        let l = loop_with_accesses(
            vec![IV::new("i", 0, 8, 1)],
            vec![
                guarded_access("A", AccessKind::Write, vec![1], 0, make_guard(0, CmpOp::Lt, 4)),
                Access {
    array_length: None,
                    base: "A".into(),
                    kind: AccessKind::Read,
                    index: vec![1],
                    index_kind: IndexKind::Affine, elem_size: 1,
                    offset: OffsetValue::Const(0),
                    range: Some(RangeExpr::Mod { iv: 0, modulus: 4 }),
                    guard: None,
                    indirect: None,
                    expr: None,
                },
            ],
            None,
            None,
        );
        let (d, cert) = decide::decide(&l, 0, 1);
        // F-7: the read carries a `range`, so its `index`/`offset` are stale
        // placeholders and the pair is M2b's to decide. M4 still fires first —
        // the dispatcher's guard arm precedes its range arm, which is the
        // precedence this test pins — but it must not answer from the
        // placeholders: the true distance set is {0, 4} (write `i` for i < 4
        // against read `j % 4`), so the `Exact(0)` this test used to pin was
        // unsound. The sound verdict is Unknown, and the reason names the
        // range abstention rather than M2b's — evidence M4's arm ran.
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("range")),
            "M4 fires first but must abstain on a range subscript, got {:?}",
            d
        );
        assert!(cert.is_none(), "an abstention carries no certificate");
    }

    #[test]
    fn h5_m2b_before_m10() {
        let l = loop_with_accesses(
            vec![IV::new("i", 0, 8, 1)],
            vec![
                Access {
    array_length: None,
                    base: "A".into(),
                    kind: AccessKind::Write,
                    index: vec![1],
                    index_kind: IndexKind::FixedPoint(FixedPointTable { next: vec![] }), elem_size: 1,
                    offset: OffsetValue::Const(0),
                    range: Some(RangeExpr::Mod { iv: 0, modulus: 4 }),
                    guard: None,
                    indirect: None,
                    expr: None,
                },
                Access {
    array_length: None,
                    base: "A".into(),
                    kind: AccessKind::Read,
                    index: vec![1],
                    index_kind: IndexKind::Affine, elem_size: 1,
                    offset: OffsetValue::Const(0),
                    range: None,
                    guard: None,
                    indirect: None,
                    expr: None,
                },
            ],
            None,
            None,
        );
        let (d, cert) = decide::decide(&l, 0, 1);
        if let Some(c) = cert {
            assert_ne!(c.level, "M10", "M2b should fire before M10");
        }
    }

    #[test]
    fn h5_m2g_before_m4() {
        let l = loop_with_accesses(
            vec![IV::new("i", 0, 8, 1)],
            vec![
                expr_access("A", AccessKind::Write, "i + 3"),
                guarded_access("A", AccessKind::Read, vec![1], 0, make_guard(0, CmpOp::Lt, 4)),
            ],
            None,
            None,
        );
        let (d, cert) = decide::decide(&l, 0, 1);
        assert!(matches!(d, Decision::Exact(_)), "M2g should fire for expr loop");
        if let Some(c) = cert {
            assert_eq!(c.level, "M2g");
        }
    }

    #[test]
    fn h5_m3_before_m4() {
        let recursion = Recursion {
            func: "f".into(),
            iv_name: "i".into(),
            iv_init: 0,
            iv_step: 1,
            iv_bound: 8,
            bound_op: CmpOp::Lt,
            companion: None, other_params: vec![],
        };
        let l = loop_with_accesses(
            vec![IV::new("i", 0, 8, 1)],
            vec![
                simple_access("A", AccessKind::Write, vec![1], 0),
                simple_access("A", AccessKind::Read, vec![1], 2),
            ],
            None,
            Some(recursion),
        );
        let (d, cert) = decide::decide(&l, 0, 1);
        assert!(matches!(d, Decision::Exact(_)), "M3 should fire for recursion loop");
        if let Some(c) = cert {
            assert_eq!(c.level, "M3");
        }
    }

    #[test]
    fn h5_m5_before_m4() {
        let chase = PointerChase {
            var: "p".into(),
            init: 0,
            table: vec![1, 2, 3, 4],
            table_expr: None,
            max_steps: 4,
            accessed_base: "A".into(),
        };
        let l = loop_with_accesses(
            vec![IV::new("i", 0, 4, 1)],
            vec![
                guarded_access("A", AccessKind::Write, vec![1], 0, make_guard(0, CmpOp::Lt, 2)),
                simple_access("A", AccessKind::Read, vec![1], 1),
            ],
            Some(chase),
            None,
        );
        let (d, cert) = decide::decide(&l, 0, 1);
        assert!(matches!(d, Decision::Exact(_)), "M5 should fire for chase loop");
        if let Some(c) = cert {
            assert_eq!(c.level, "M5");
        }
    }

    #[test]
    fn h5_m2a5_before_m2a() {
        let ind_table = Indirect {
            base: "B".into(),
            index: vec![0],
            offset: 0,
            table: Some(vec![1, 3, 5, 7]),
            domain_lo: 0,
            domain_hi: 4,
        };
        let ind_affine = Indirect {
            base: "C".into(),
            index: vec![1],
            offset: 0,
            table: None,
            domain_lo: 0,
            domain_hi: 4,
        };
        let l = loop_with_accesses(
            vec![IV::new("i", 0, 4, 1)],
            vec![
                indirect_access("A", AccessKind::Write, ind_table),
                indirect_access("A", AccessKind::Read, ind_affine),
            ],
            None,
            None,
        );
        let (d, cert) = decide::decide(&l, 0, 1);
        if let Some(c) = cert {
            assert_eq!(c.level, "M2a5");
        }
    }
}
