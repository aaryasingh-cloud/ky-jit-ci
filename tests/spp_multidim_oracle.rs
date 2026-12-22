//! Independent, bounded brute-force oracle for the public affine dependence
//! certificate boundary. This is not a runtime or native-execution admission.
use jx_ir::opt::spp_affine_math::{self, AffineByteAccess, AffineRegion};
use jx_ir::verify::spp_affine;

fn access(offset: i128, coefficients: &[i128], write: bool) -> AffineByteAccess {
    AffineByteAccess {
        backing: 7,
        offset,
        coefficients: coefficients.to_vec(),
        width: 4,
        write,
        backing_bytes: 4096,
    }
}

#[derive(Clone, Debug)]
struct Event {
    iteration: Vec<u64>,
    backing: u64,
    lo: i128,
    hi: i128, // exclusive
    write: bool,
}

fn events(region: &AffineRegion) -> Vec<Event> {
    fn visit(region: &AffineRegion, axis: usize, point: &mut Vec<u64>, out: &mut Vec<Event>) {
        if axis == region.trip_counts.len() {
            for a in &region.accesses {
                let address = a
                    .coefficients
                    .iter()
                    .zip(point.iter())
                    .fold(a.offset, |acc, (stride, iteration)| {
                        acc + stride * i128::from(*iteration)
                    });
                out.push(Event {
                    iteration: point.clone(),
                    backing: a.backing,
                    lo: address,
                    hi: address + i128::from(a.width),
                    write: a.write,
                });
            }
            return;
        }
        for i in 0..region.trip_counts[axis] {
            point.push(i);
            visit(region, axis + 1, point, out);
            point.pop();
        }
    }

    let mut out = Vec::new();
    visit(region, 0, &mut Vec::new(), &mut out);
    out
}

/// RAW, WAR, WAW and self-WAW are all checked; intra-iteration overlap
/// is not a loop-carried dependence.
fn has_loop_carried_dependence(region: &AffineRegion) -> bool {
    let all = events(region);
    for (i, a) in all.iter().enumerate() {
        for b in all.iter().skip(i + 1) {
            if a.iteration == b.iteration || a.backing != b.backing || !(a.write || b.write) {
                continue;
            }
            if a.lo < b.hi && b.lo < a.hi {
                return true;
            }
        }
    }
    false
}

fn must_certify(region: AffineRegion) {
    assert!(
        !has_loop_carried_dependence(&region),
        "bad fixture: {region:?}"
    );
    let certificate = spp_affine_math::propose(&region, &[])
        .expect("known independent affine region should certify");
    spp_affine::verify(&region, &certificate, &[])
        .expect("independent verifier must replay the certificate");
}

#[test]
fn four_dimensional_disjoint_stores_are_replayable() {
    must_certify(AffineRegion {
        trip_counts: vec![2, 2, 2, 2],
        accesses: vec![
            access(0, &[512, 256, 128, 8], true),
            access(4, &[512, 256, 128, 8], true),
        ],
    });
}

#[test]
fn negative_outer_stride_and_positive_inner_stride_are_replayable() {
    must_certify(AffineRegion {
        trip_counts: vec![3, 4],
        accesses: vec![access(512, &[-128, 8], true), access(516, &[-128, 8], true)],
    });
}

#[test]
fn shared_cells_and_noninjective_multidimensional_index_refuse() {
    for region in [
        AffineRegion {
            trip_counts: vec![4, 4],
            accesses: vec![access(0, &[4, 4], true)],
        },
        AffineRegion {
            trip_counts: vec![16],
            accesses: vec![access(4, &[4], true), access(0, &[4], false)],
        },
        AffineRegion {
            trip_counts: vec![3, 3, 3],
            accesses: vec![access(128, &[4, 4, 4], true)],
        },
    ] {
        assert!(
            has_loop_carried_dependence(&region),
            "bad fixture: {region:?}"
        );
        assert!(
            spp_affine_math::propose(&region, &[]).is_err(),
            "dependence may not be certified: {region:?}"
        );
    }
}

#[test]
fn randomized_one_to_four_dimensional_certificates_match_exhaustive_oracle() {
    let mut state = 0x3f7a_f29d_480e_630bu64;
    let mut random = |modulus: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) % modulus
    };
    let mut certified = 0usize;
    for _ in 0..3000 {
        let dims = 1 + random(4) as usize;
        let trips = (0..dims).map(|_| 1 + random(3)).collect::<Vec<_>>();
        let count = 1 + random(3) as usize;
        let mut accesses = Vec::with_capacity(count);
        for _ in 0..count {
            accesses.push(AffineByteAccess {
                backing: if random(3) == 0 { 8 } else { 7 },
                offset: 256 + i128::from(random(128)),
                coefficients: (0..dims).map(|_| i128::from(random(33)) - 16).collect(),
                width: 1 + random(8) as u32,
                write: random(2) != 0,
                backing_bytes: 4096,
            });
        }
        let region = AffineRegion {
            trip_counts: trips,
            accesses,
        };
        if let Ok(certificate) = spp_affine_math::propose(&region, &[]) {
            spp_affine::verify(&region, &certificate, &[])
                .expect("independent verifier refused optimizer certificate");
            assert!(
                !has_loop_carried_dependence(&region),
                "false multidimensional certification: {region:?}"
            );
            certified += 1;
        }
    }
    assert!(certified > 30, "too few certified samples: {certified}");
}

#[test]
fn certificate_cannot_be_reused_after_mutating_the_source_region() {
    let region = AffineRegion {
        trip_counts: vec![8],
        accesses: vec![access(0, &[8], true), access(4, &[8], true)],
    };
    let mut certificate = spp_affine_math::propose(&region, &[]).unwrap();
    certificate.region.accesses[0].offset += 4;
    assert!(spp_affine::verify(&region, &certificate, &[]).is_err());
}
