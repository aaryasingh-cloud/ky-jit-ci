//! SPP Layer 1 — Dependence Polyhedra
//!
//! Multi-dimensional dependence analysis using polyhedral representation.
//! The polyhedra are built from the UDDP certificates SPP is handed: an
//! `Exact` claim is a polyhedron with an exact distance vector, a `Direction`
//! claim is one with per-level distance bounds, and a `None` claim is the
//! empty polyhedron.
//!
//! The claim mapper in [`crate::layer1::cert`] is the authority for which
//! edges a certificate produces; `polyhedra_to_edges` is the polyhedral-form
//! projection of the same facts, used for pairs the mapper left uncovered.

use crate::layer1::types::{DependenceEdge, DependenceType, Direction};
use m0::certificate::{Certificate, Claim, Dir};
use m0::ir::Loop;
use serde::{Deserialize, Serialize};

/// A dependence polyhedron represents the set of iteration pairs (i, j)
/// where access p at iteration i depends on access q at iteration j.
/// In the full implementation, this uses Presburger arithmetic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DependencePolyhedron {
    pub loop_depth: usize,
    pub source_access: usize,
    pub target_access: usize,
    // In the real implementation: constraints over 2*depth variables
    pub is_empty: bool,
    pub exact_distance: Option<Vec<i64>>,
    pub distance_bounds: Vec<(i64, i64)>,
    pub direction_vector: Vec<Direction>,
}

impl DependencePolyhedron {
    /// Create a dependence polyhedron from a UDDP certificate (JSON text, in
    /// either the single-object or the array shape `m0-decide` writes).
    ///
    /// `Some` for the claims that carry a depth of their own — `Exact` and
    /// `Direction`. A `None` claim needs the nest depth to say how deep the
    /// *empty* polyhedron is, which a bare certificate string does not carry;
    /// use [`build_dependence_polyhedra`] for that.
    pub fn from_certificate(cert: &str) -> Option<Self> {
        let bundle = crate::layer1::cert::parse_certificate_json(cert).ok()?;
        let first = bundle.certificates().into_iter().next()?;
        match &first.claim {
            Claim::Exact(d) => Some(exact_polyhedron(d.len(), first.pair.0, first.pair.1, d)),
            Claim::Direction(dirs) => Some(direction_polyhedron(
                dirs.len(),
                first.pair.0,
                first.pair.1,
                dirs,
            )),
            _ => None,
        }
    }

    /// Check if the dependence polyhedron is empty (no dependence)
    pub fn is_empty(&self) -> bool {
        self.is_empty
    }

    /// Compute the exact distance vector if it's constant
    pub fn exact_distance(&self) -> Option<Vec<i64>> {
        self.exact_distance.clone()
    }

    /// Get distance bounds: for each dimension, (min_dist, max_dist)
    pub fn distance_bounds(&self) -> Vec<(i64, i64)> {
        self.distance_bounds.clone()
    }
}

/// The polyhedron of an exact distance vector.
fn exact_polyhedron(
    loop_depth: usize,
    source_access: usize,
    target_access: usize,
    distance: &[i64],
) -> DependencePolyhedron {
    DependencePolyhedron {
        loop_depth,
        source_access,
        target_access,
        is_empty: false,
        exact_distance: Some(distance.to_vec()),
        distance_bounds: distance.iter().map(|&d| (d, d)).collect(),
        direction_vector: distance.iter().map(|&d| Direction::of_delta(d)).collect(),
    }
}

/// The polyhedron of a direction vector: the sign is certified, the magnitude
/// is not, so each level gets the widest bounds its direction allows.
fn direction_polyhedron(
    loop_depth: usize,
    source_access: usize,
    target_access: usize,
    dirs: &[Dir],
) -> DependencePolyhedron {
    DependencePolyhedron {
        loop_depth,
        source_access,
        target_access,
        is_empty: false,
        exact_distance: None,
        distance_bounds: dirs.iter().map(direction_bounds).collect(),
        direction_vector: dirs.iter().map(map_dir).collect(),
    }
}

/// The bounds a direction leaves open. `Eq` pins the distance to 0; `Lt`
/// bounds it above by -1; `Gt` bounds it below by 1; `Ne`/`Unknown` leave the
/// magnitude entirely open.
fn direction_bounds(d: &Dir) -> (i64, i64) {
    match d {
        Dir::Eq => (0, 0),
        Dir::Lt => (i64::MIN / 2, -1),
        Dir::Gt => (1, i64::MAX / 2),
        Dir::Ne | Dir::Unknown => (i64::MIN / 2, i64::MAX / 2),
    }
}

fn map_dir(d: &Dir) -> Direction {
    match d {
        Dir::Lt => Direction::Lt,
        Dir::Eq => Direction::Eq,
        Dir::Gt => Direction::Gt,
        Dir::Ne => Direction::Ne,
        Dir::Unknown => Direction::Unknown,
    }
}

/// Build dependence polyhedra for all access pairs a certificate speaks for.
///
/// Only certificates whose `loop_hash` equals `loop_.hash()` are read: a
/// certificate for another loop says nothing about this one.
pub fn build_dependence_polyhedra(loop_: &Loop, certs: &[Certificate]) -> Vec<DependencePolyhedron> {
    let expected = loop_.hash();
    let mut out = Vec::new();
    for cert in certs {
        if cert.loop_hash != expected {
            continue;
        }
        match &cert.claim {
            Claim::Exact(d) => out.push(exact_polyhedron(d.len(), cert.pair.0, cert.pair.1, d)),
            Claim::None => out.push(DependencePolyhedron {
                loop_depth: loop_.depth,
                source_access: cert.pair.0,
                target_access: cert.pair.1,
                is_empty: true,
                exact_distance: None,
                distance_bounds: vec![],
                direction_vector: vec![],
            }),
            Claim::Direction(dirs) => out.push(direction_polyhedron(
                dirs.len(),
                cert.pair.0,
                cert.pair.1,
                dirs,
            )),
            _ => {}
        }
    }
    out
}

/// Convert polyhedra to DependenceEdges for Layer 1 output.
pub fn polyhedra_to_edges(polys: &[DependencePolyhedron], loop_: &Loop) -> Vec<DependenceEdge> {
    polys.iter().map(|poly| {
        // An empty polyhedron is a proved-absent dependence.
        let dep_type = if poly.is_empty() {
            DependenceType::None
        } else if let Some(exact_dist) = poly.exact_distance() {
            DependenceType::Exact(exact_dist)
        } else {
            // `Bounded` means "distance at most d_max", so only the upper
            // bound has to be finite for the claim to be expressible.
            let bounds = poly.distance_bounds();
            let all_bounded_above = bounds.iter().all(|(_, max)| *max < i64::MAX / 2);
            if all_bounded_above {
                let max_dists: Vec<i64> = bounds.iter().map(|(_, max)| *max).collect();
                DependenceType::Bounded(max_dists)
            } else {
                DependenceType::Unknown
            }
        };

        DependenceEdge {
            src: poly.source_access,
            dst: poly.target_access,
            dep_type,
            level: carried_level(poly, loop_.depth),
            distance: poly.exact_distance().unwrap_or_else(|| vec![0; poly.loop_depth]),
            direction: poly.direction_vector.clone(),
        }
    }).collect()
}

/// The level that carries a polyhedron's dependence, derived exactly as
/// [`crate::layer1::cert::map_claim`] derives it for the same claim.
///
/// `DependencePolyhedron::loop_depth` is the distance vector's ARITY, not the
/// carrying level — reading it as the level makes `level < distance.len()`
/// always false, so every polyhedron-derived `Exact`/`Bounded` edge reads as
/// NOT carried and a carried dependence would classify `Doall`.
///
/// - an exact distance vector carries at the index of its first non-zero
///   component — m0's own `dependence_level`, reused rather than re-derived —
///   or at its arity when every component is zero;
/// - a direction vector carries at the index of its first non-`Eq`
///   component, or at its arity when every component is `Eq`;
/// - an empty polyhedron is loop-independent, so the level is the nest depth
///   and the edge is never read as carried.
fn carried_level(poly: &DependencePolyhedron, depth: usize) -> usize {
    if poly.is_empty() {
        return depth;
    }
    if let Some(d) = poly.exact_distance() {
        return m0::certificate::dependence_level(&d);
    }
    poly.direction_vector
        .iter()
        .position(|d| !matches!(d, Direction::Eq))
        .unwrap_or_else(|| poly.direction_vector.len())
}

#[cfg(test)]
mod tests {
    use super::{
        build_dependence_polyhedra, polyhedra_to_edges, DependencePolyhedron, Direction,
    };
    use crate::layer1::types::DependenceType;
    use m0::certificate::{Certificate, Claim, Dir, Witness};
    use m0::ir::{Access, AccessKind, IV, Loop, OffsetValue};

    fn loop_() -> Loop {
        Loop {
            depth: 2,
            ivs: vec![IV::new("i", 0, 8, 1), IV::new("j", 0, 8, 1)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "A".into(),
                    index: vec![1, 1],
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
                    index: vec![1, 1],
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

    fn cert(claim: Claim, pair: (usize, usize), loop_: &Loop) -> Certificate {
        Certificate {
            level: "M6".into(),
            loop_hash: loop_.hash(),
            pair,
            claim,
            witness: Witness::IntSolution { i: vec![0, 0], j: vec![1, 1] },
            checker: "m0-check".into(),
        }
    }

    #[test]
    fn test_polyhedron_stub() {
        let poly = DependencePolyhedron {
            loop_depth: 2,
            source_access: 0,
            target_access: 1,
            is_empty: false,
            exact_distance: Some(vec![0, 0]),
            distance_bounds: vec![(0, 0), (0, 0)],
            direction_vector: vec![Direction::Eq, Direction::Eq],
        };
        assert!(!poly.is_empty());
        assert_eq!(poly.exact_distance(), Some(vec![0, 0]));
    }

    #[test]
    fn an_exact_certificate_builds_an_exact_polyhedron() {
        let l = loop_();
        let certs = [cert(Claim::Exact(vec![0, 2]), (0, 1), &l)];
        let polys = build_dependence_polyhedra(&l, &certs);
        assert_eq!(polys.len(), 1);
        let p = &polys[0];
        assert!(!p.is_empty);
        assert_eq!(p.exact_distance(), Some(vec![0, 2]));
        assert_eq!(p.distance_bounds(), vec![(0, 0), (2, 2)]);
        assert_eq!(p.direction_vector, vec![Direction::Eq, Direction::Gt]);
        assert_eq!(p.loop_depth, 2);
        assert_eq!(p.source_access, 0);
        assert_eq!(p.target_access, 1);
    }

    #[test]
    fn a_none_certificate_builds_the_empty_polyhedron() {
        let l = loop_();
        let certs = [cert(Claim::None, (0, 1), &l)];
        let polys = build_dependence_polyhedra(&l, &certs);
        assert_eq!(polys.len(), 1);
        assert!(polys[0].is_empty());
        assert_eq!(polys[0].exact_distance(), None);
    }

    #[test]
    fn a_direction_certificate_builds_bounds() {
        let l = loop_();
        let certs = [cert(Claim::Direction(vec![Dir::Eq, Dir::Lt]), (0, 1), &l)];
        let polys = build_dependence_polyhedra(&l, &certs);
        let p = &polys[0];
        assert_eq!(p.exact_distance(), None);
        assert_eq!(p.distance_bounds()[0], (0, 0));
        assert_eq!(p.distance_bounds()[1], (i64::MIN / 2, -1));
        assert_eq!(p.direction_vector, vec![Direction::Eq, Direction::Lt]);
    }

    #[test]
    fn a_certificate_for_another_loop_builds_nothing() {
        let l = loop_();
        let other = loop_();
        let mut c = cert(Claim::Exact(vec![1, 1]), (0, 1), &other);
        c.loop_hash = "0".repeat(64);
        assert!(build_dependence_polyhedra(&l, &[c]).is_empty());
    }

    #[test]
    fn an_empty_polyhedron_becomes_a_none_edge() {
        let l = loop_();
        let polys = build_dependence_polyhedra(&l, &[cert(Claim::None, (0, 1), &l)]);
        let edges = polyhedra_to_edges(&polys, &l);
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].dep_type, DependenceType::None);
        assert_eq!(edges[0].src, 0);
        assert_eq!(edges[0].dst, 1);
    }

    #[test]
    fn an_exact_polyhedron_becomes_an_exact_edge() {
        let l = loop_();
        let polys = build_dependence_polyhedra(&l, &[cert(Claim::Exact(vec![0, 2]), (0, 1), &l)]);
        let edges = polyhedra_to_edges(&polys, &l);
        assert_eq!(edges[0].dep_type, DependenceType::Exact(vec![0, 2]));
        assert_eq!(edges[0].distance, vec![0, 2]);
        assert_eq!(edges[0].direction, vec![Direction::Eq, Direction::Gt]);
        // [0, 2] carries at level 1 — the first non-zero component, which is
        // what `cert::map_claim`'s `dependence_level` gives for the same
        // vector. (This assertion used to read `2`, the distance vector's
        // arity, which is the latent unsoundness: `level < distance.len()`
        // was then always false and the edge never read as carried.)
        assert_eq!(edges[0].level, 1);
    }

    #[test]
    fn a_polyhedron_edge_carries_the_claim_mappers_level() {
        // The level is derived the way `cert::map_claim` derives it for the
        // same claim, NOT from `loop_depth` (the distance vector's arity).
        // `level: poly.loop_depth` makes `level < distance.len()` always
        // false, so a carried dependence reads as not-carried and classifies
        // Doall — the unsound direction. The test calls
        // `polyhedra_to_edges` directly because the pipeline path is
        // unreachable today: the claim mapper emits an edge for every pair
        // the polyhedra path covers, so the supplement never adds one.
        let l = loop_();
        let poly = DependencePolyhedron {
            loop_depth: 2,
            source_access: 0,
            target_access: 1,
            is_empty: false,
            exact_distance: Some(vec![0, 1]),
            distance_bounds: vec![(0, 0), (1, 1)],
            direction_vector: vec![Direction::Eq, Direction::Gt],
        };
        let edges = polyhedra_to_edges(&[poly], &l);
        assert_eq!(edges.len(), 1);
        // First non-zero component of [0, 1] is index 1 — m0's
        // `dependence_level`, the rule `map_claim` reuses.
        assert_eq!(edges[0].level, 1);
        // ... and the edge therefore reads as CARRIED, which is the whole
        // point: `classify_loop_kind` rung 3 fires on `level < distance.len()`.
        assert!(edges[0].level < edges[0].distance.len());
        assert_eq!(edges[0].dep_type, DependenceType::Exact(vec![0, 1]));
    }

    #[test]
    fn the_carried_level_matches_the_claim_mapper_for_every_shape() {
        let l = loop_();

        // Exact, all-zero distance: the arity — `dependence_level`'s
        // all-zero case, and the same level-independent landing as `None`.
        let zero = DependencePolyhedron {
            loop_depth: 3,
            source_access: 0,
            target_access: 1,
            is_empty: false,
            exact_distance: Some(vec![0, 0, 0]),
            distance_bounds: vec![(0, 0), (0, 0), (0, 0)],
            direction_vector: vec![Direction::Eq, Direction::Eq, Direction::Eq],
        };
        let edges = polyhedra_to_edges(&[zero], &l);
        assert_eq!(edges[0].level, 3);

        // Exact, leading non-zero: level 0, like `dependence_level(&[2, 0])`.
        let leading = DependencePolyhedron {
            loop_depth: 2,
            source_access: 0,
            target_access: 1,
            is_empty: false,
            exact_distance: Some(vec![2, 0]),
            distance_bounds: vec![(2, 2), (0, 0)],
            direction_vector: vec![Direction::Gt, Direction::Eq],
        };
        let edges = polyhedra_to_edges(&[leading], &l);
        assert_eq!(edges[0].level, 0);

        // Direction, first non-Eq at index 1: the `map_claim` Direction arm.
        let dirs = DependencePolyhedron {
            loop_depth: 2,
            source_access: 0,
            target_access: 1,
            is_empty: false,
            exact_distance: None,
            distance_bounds: vec![(0, 0), (i64::MIN / 2, -1)],
            direction_vector: vec![Direction::Eq, Direction::Lt],
        };
        let edges = polyhedra_to_edges(&[dirs], &l);
        assert_eq!(edges[0].level, 1);

        // Direction, all Eq: the arity — nothing carries.
        let all_eq = DependencePolyhedron {
            loop_depth: 2,
            source_access: 0,
            target_access: 1,
            is_empty: false,
            exact_distance: None,
            distance_bounds: vec![(0, 0), (0, 0)],
            direction_vector: vec![Direction::Eq, Direction::Eq],
        };
        let edges = polyhedra_to_edges(&[all_eq], &l);
        assert_eq!(edges[0].level, 2);

        // Empty polyhedron: the nest depth, so the edge is never carried.
        let empty = DependencePolyhedron {
            loop_depth: 2,
            source_access: 0,
            target_access: 1,
            is_empty: true,
            exact_distance: None,
            distance_bounds: vec![],
            direction_vector: vec![],
        };
        let edges = polyhedra_to_edges(&[empty], &l);
        assert_eq!(edges[0].level, l.depth);
        assert_eq!(edges[0].level, 2);
    }

    #[test]
    fn a_backward_direction_becomes_a_bounded_edge() {
        // `Lt` bounds the distance above by -1, which Bounded can express.
        let l = loop_();
        let polys = build_dependence_polyhedra(&l, &[cert(Claim::Direction(vec![Dir::Lt]), (0, 1), &l)]);
        let edges = polyhedra_to_edges(&polys, &l);
        assert_eq!(edges[0].dep_type, DependenceType::Bounded(vec![-1]));
    }

    #[test]
    fn an_open_direction_becomes_unknown() {
        let l = loop_();
        let polys = build_dependence_polyhedra(&l, &[cert(Claim::Direction(vec![Dir::Gt]), (0, 1), &l)]);
        let edges = polyhedra_to_edges(&polys, &l);
        assert_eq!(edges[0].dep_type, DependenceType::Unknown);
    }

    #[test]
    fn from_certificate_parses_json() {
        let json = r#"{"level":"M6","loop_hash":"h","pair":[0,1],
            "claim":{"kind":"Exact","value":[0,2]},
            "witness":{"type":"IntSolution","i":[0,0],"j":[0,2]},
            "checker":"m0-check"}"#;
        let poly = DependencePolyhedron::from_certificate(json).expect("an Exact certificate");
        assert_eq!(poly.exact_distance(), Some(vec![0, 2]));
        assert_eq!(poly.source_access, 0);
        assert_eq!(poly.target_access, 1);
    }

    #[test]
    fn from_certificate_parses_a_direction_certificate() {
        let json = r#"{"level":"M1","loop_hash":"h","pair":[1,0],
            "claim":{"kind":"Direction","value":["Eq","Lt"]},
            "witness":{"type":"IntSolution","i":[0,0],"j":[0,-1]},
            "checker":"m0-check"}"#;
        let poly = DependencePolyhedron::from_certificate(json).expect("a Direction certificate");
        assert_eq!(poly.direction_vector, vec![Direction::Eq, Direction::Lt]);
    }

    #[test]
    fn from_certificate_refuses_what_it_cannot_depth() {
        // A None claim needs the nest depth, which a bare string lacks.
        let json = r#"{"level":"M0","loop_hash":"h","pair":[0,1],
            "claim":{"kind":"None","value":null},
            "witness":{"type":"IntSolution","i":[0],"j":[0]},
            "checker":"m0-check"}"#;
        assert!(DependencePolyhedron::from_certificate(json).is_none());
        assert!(DependencePolyhedron::from_certificate("garbage").is_none());
    }
}
