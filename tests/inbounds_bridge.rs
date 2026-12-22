//! The bridge's length channel: `m0::ir::Access::array_length`.
//!
//! The recognizer already resolves a base's element count when it is a
//! compile-time constant — `const_array_len` reads an `AllocArray` whose length
//! operand is a `ConstInt`, and the recognizer's own `in_bounds` gate refuses a
//! loop whose writes would run past it. What it did *not* do is carry that fact
//! into the artifact IR, so the prover was handed a loop whose bases had no
//! stated length and had to fall back on a convention (the product of the IV
//! uppers) to say anything about containment. `build_m0_loop`/`build_m0_loop2`
//! now populate `array_length` from the recognizer's `base_len`, and the real
//! compiler's real lengths reach the prover.
//!
//! What is pinned here:
//!
//! 1. **A constant-length array carries its count** — depth-1 and depth-2, and
//!    each base carries *its own* count rather than one shared number.
//! 2. **An unestablishable length stays `None`** — a parameter base, whose
//!    count is only known at run time, is `None` and not a guess. `None` is the
//!    honest "unknown", which the prover now correctly refuses to prove
//!    against.
//! 3. **The populated length admits the containment the `InBounds` claim
//!    asserts** — for every access of every recognised loop, the region
//!    machinery's derived index range sits inside `[0, array_length)`. That is
//!    the claim's statement, re-derived from the artifact IR with m0's own
//!    machinery, so the fact the producer needs is present and true.
//! 4. **The containment is not vacuous** — an out-of-bounds loop is refused by
//!    the recognizer's `base_len` gate before it ever reaches the artifact IR,
//!    so assertion 3 never passes by having nothing to check.
//!
//! Nothing here flips `JX_SPP_OFF`, so no lock is needed: each `tests/` file is
//! its own binary, and a bridge-off test in another file cannot reach this
//! process.

use std::path::PathBuf;
use std::process::Command;

use jx_ir::frontend;
use jx_ir::lower::AstLowerer;
use jx_ir::region::Region;
use jx_ir::ssa::braun::Function;
use m0::certificate::Claim;

/// Lower `src` and hand the bridge every function it produced.
fn analyse(src: &str) -> Vec<jx_ir::spp_bridge::AnalysedLoop> {
    let program = frontend::parse(src).expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    let mut out = Vec::new();
    for f in &lowered.functions {
        out.extend(jx_ir::spp_bridge::analyse_function(f));
    }
    out
}

/// The one recognised loop of `src`, or a panic naming what the bridge saw.
fn one_loop(src: &str) -> jx_ir::spp_bridge::AnalysedLoop {
    let all = analyse(src);
    assert_eq!(
        all.len(),
        1,
        "expected exactly one recognised loop, got {}: {:?}",
        all.len(),
        all.iter()
            .map(|a| format!("{:?} depth={}", a.verdict.kind, a.shape.depth))
            .collect::<Vec<_>>()
    );
    all.into_iter().next().unwrap()
}

/// `(base, array_length)` for every access of the recognised loop.
fn lengths(src: &str) -> Vec<(String, Option<i64>)> {
    one_loop(src)
        .verdict
        .m0_loop
        .body
        .iter()
        .map(|a| (a.base.clone(), a.array_length))
        .collect()
}

// ---------------------------------------------------------------------------
// 1. A constant-length array carries its count
// ---------------------------------------------------------------------------

#[test]
fn constant_length_arrays_carry_their_element_count() {
    // `b[i] = a[i]` over two 4-element arrays: both bases are `AllocArray`s
    // with a `ConstInt` length, so both counts cross into the artifact IR.
    let got = lengths("let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);");
    assert_eq!(got.len(), 2);
    for (base, len) in &got {
        assert_eq!(
            len,
            &Some(4),
            "base {base} should carry its 4-element count"
        );
    }
}

#[test]
fn each_base_carries_its_own_length() {
    // A strided read off an 8-element array into a 4-element one: the two
    // counts differ, so a single shared number would be wrong for one of them.
    let got = lengths("let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i*2]; } print(b[3]);");
    assert_eq!(got.len(), 2);
    let mut sorted = got;
    sorted.sort();
    assert_eq!(
        sorted,
        vec![
            (String::from("alloc0_1"), Some(8)),
            (String::from("alloc0_19"), Some(4)),
        ]
    );
}

#[test]
fn a_depth_2_nest_carries_its_element_count() {
    // `build_m0_loop2` populates the same field: a two-level nest over two
    // 4-element arrays, each access carrying one coefficient per IV.
    let got = lengths(
        "let a=[1,2,3,4]; let b=[0,0,0,0]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { b[i*2+j]=a[i*2+j]; } } \
         print(b[3]);",
    );
    assert_eq!(got.len(), 2);
    for (base, len) in &got {
        assert_eq!(len, &Some(4), "base {base} should carry its 4-element count");
    }
    // And the loop really is the depth-2 nest, so the assertion above is about
    // `build_m0_loop2` and not the depth-1 builder.
    let a = one_loop(
        "let a=[1,2,3,4]; let b=[0,0,0,0]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { b[i*2+j]=a[i*2+j]; } } \
         print(b[3]);",
    );
    assert_eq!(a.shape.depth, 2);
    assert_eq!(a.verdict.m0_loop.depth, 2);
    for acc in &a.verdict.m0_loop.body {
        assert_eq!(acc.index.len(), 2, "one coefficient per IV");
    }
}

// ---------------------------------------------------------------------------
// 2. An unestablishable length stays `None`
// ---------------------------------------------------------------------------

#[test]
fn a_length_nobody_could_establish_stays_none() {
    // A base that is a function parameter: its element count is a run-time
    // fact, so `const_array_len` cannot resolve it and the artifact IR says
    // `None` rather than inventing a number.
    let got = lengths(
        "function f(a,n) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*2+1; } return a[3]; } \
         let a=[1,2,3,4]; print(f(a,4));",
    );
    assert_eq!(got.len(), 2);
    for (base, len) in &got {
        assert_eq!(
            len,
            &None,
            "base {base} is a parameter, so its length is unknown and must stay None"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. The populated length admits the InBounds containment
// ---------------------------------------------------------------------------

#[test]
fn the_populated_length_admits_the_in_bounds_containment() {
    // For every access of every recognised loop whose length the bridge
    // established, m0's own region machinery derives an index range that sits
    // inside `[0, array_length)`. That is exactly the statement
    // `Claim::InBounds` makes, re-derived here from the artifact IR — so the
    // fact the producer needs is present, and it is true.
    let programs = [
        "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);",
        "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i*2]; } print(b[3]);",
        "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { a[i]=a[i]*2+1; } print(a[3]);",
        "let a=[1,2,3,4]; let b=[0,0,0,0]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { b[i*2+j]=a[i*2+j]; } } \
         print(b[3]);",
        // An inclusive bound: the iteration space is its exclusive upper, so
        // the derived range still has to fit the stated length.
        "let a=[1,2,3,4,5]; let b=[0,0,0,0,0]; for (let i=0;i<=4;i=i+1) { b[i]=a[i]; } print(b[4]);",
    ];
    let mut checked = 0usize;
    for src in programs {
        for a in analyse(src) {
            let loop_ = &a.verdict.m0_loop;
            for acc in &loop_.body {
                let Some(len) = acc.array_length else {
                    continue;
                };
                let Some(r) = m0::region::region_of_access(acc, loop_) else {
                    continue;
                };
                assert_eq!(r.arity(), 1, "the machinery models a flat location");
                assert!(
                    r.is_subset_of(&m0::region::Region::span(0, len - 1)),
                    "{}[{}] over [{},{}) sweeps {}, outside [0,{})",
                    acc.base,
                    acc.index
                        .iter()
                        .map(|c| c.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                    loop_.ivs[0].lower,
                    loop_.ivs[0].upper,
                    r.to_string_repr(),
                    len
                );
                checked += 1;
            }
        }
    }
    assert!(
        checked >= 8,
        "too few length-carrying accesses were checked: {checked}"
    );
}

// ---------------------------------------------------------------------------
// 4. The containment is not vacuous
// ---------------------------------------------------------------------------

#[test]
fn an_out_of_bounds_loop_is_never_recognised() {
    // The recognizer's `in_bounds` gate refuses a loop whose writes run past a
    // base whose length it knows — `b` has 4 elements and the loop writes
    // `b[0..5]`. It never reaches the artifact IR, which is why assertion 3
    // above never passes by having nothing to check: the same `base_len` fact
    // gates recognition here and populates `array_length` there.
    let all = analyse("let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<6;i=i+1) { b[i]=a[i]; } print(b[3]);");
    assert!(
        all.is_empty(),
        "an out-of-bounds loop must not be recognised, got {} loops",
        all.len()
    );

    // The same loop with a bound the base can hold IS recognised, and carries
    // the length — so the refusal above is the bound, not the shape.
    let ok = one_loop("let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);");
    assert_eq!(ok.shape.hi, 4);
    for acc in &ok.verdict.m0_loop.body {
        assert_eq!(acc.array_length, Some(4));
    }
}

// ---------------------------------------------------------------------------
// 5. The claim flows, and the checker accepts it
// ---------------------------------------------------------------------------

/// The `InBounds` claims m0's producer emits for the bridge's loop.
fn in_bounds_claims(src: &str) -> Vec<(usize, Vec<i64>, Vec<i64>)> {
    let mut out = Vec::new();
    for a in analyse(src) {
        for c in m0::decide::inbounds::in_bounds_certificates(&a.verdict.m0_loop) {
            if let Claim::InBounds {
                access,
                iter_lo,
                iter_hi,
            } = c.claim
            {
                out.push((access, iter_lo, iter_hi));
            }
        }
    }
    out
}

#[test]
fn the_populated_length_lets_the_in_bounds_claim_flow() {
    // The producer measures containment against the length the IR *states* —
    // `Access::array_length` — so a base whose count the recognizer resolved
    // gets a claim and one it could not resolve gets none. This is the end of
    // the channel: the recognizer's `base_len` reaches the prover, and the
    // prover proves against it.
    let got = in_bounds_claims(
        "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);",
    );
    assert_eq!(
        got,
        vec![(0, vec![0], vec![4]), (1, vec![0], vec![4])],
        "both length-carrying accesses should be certified in bounds"
    );

    // A depth-2 nest: one claim per access, over the nest's full box.
    let got = in_bounds_claims(
        "let a=[1,2,3,4]; let b=[0,0,0,0]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { b[i*2+j]=a[i*2+j]; } } \
         print(b[3]);",
    );
    assert_eq!(
        got,
        vec![(0, vec![0, 0], vec![2, 2]), (1, vec![0, 0], vec![2, 2])]
    );

    // A base whose length nobody could establish emits nothing — the honest
    // refusal, not a claim proved against a convention.
    let got = in_bounds_claims(
        "function f(a,n) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*2+1; } return a[3]; } \
         let a=[1,2,3,4]; print(f(a,4));",
    );
    assert!(
        got.is_empty(),
        "a base with no stated length must not be certified, got {got:?}"
    );
}

#[test]
fn the_populated_length_certifies_what_the_convention_would_refuse() {
    // `a[i*2]` over `[0,4)` sweeps `[0,6]`. The old convention measured that
    // against the product of the IV uppers (4) and refused; the real length
    // the recognizer resolved is 8, and the claim is true against it. This is
    // the case the channel exists for.
    let got = in_bounds_claims(
        "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i*2]; } print(b[3]);",
    );
    assert_eq!(
        got,
        vec![(0, vec![0], vec![4]), (1, vec![0], vec![4])],
        "the strided read off the 8-element base should be certified against its real length"
    );
}

/// The `m0-check` binary, or `None` when it has not been built. The suite
/// prints `SKIP` rather than failing when it is absent, the convention every
/// binary-dependent suite in this tree follows.
fn m0_check() -> Option<PathBuf> {
    let p = PathBuf::from("/home/azureuser/build/data/m-ky/m0/target/release/m0-check");
    if p.is_file() {
        Some(p)
    } else {
        println!("SKIP: m0-check not found at {}", p.display());
        None
    }
}

/// Replay `cert` against `loop_` with the real `m0-check` binary.
fn check(loop_: &m0::ir::Loop, cert: &m0::certificate::Certificate) -> Option<String> {
    let bin = m0_check()?;
    let dir = std::env::temp_dir().join(format!("m0-jx-inbounds-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let lp = dir.join("loop.json");
    let cp = dir.join("cert.json");
    std::fs::write(&lp, loop_.canonical_json()).ok()?;
    std::fs::write(&cp, serde_json::to_string(cert).ok()?).ok()?;
    let out = Command::new(&bin).arg(&lp).arg(&cp).output().ok()?;
    std::fs::remove_dir_all(&dir).ok();
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
    Some(if text.is_empty() { err } else { text })
}

#[test]
fn the_in_bounds_claim_is_checker_accepted() {
    // The claim is not just produced: the independent checker re-derives the
    // range over the stated box from the loop on disk and re-reads the base's
    // length, and it ACCEPTs. A tampered box (widened past the base) is
    // REJECTed, which is the control that proves the acceptance is not vacuous.
    // Binary-dependent suite convention (see `m0_check` docs above): when the
    // external checker binary is absent, print SKIP and pass rather than fail.
    if m0_check().is_none() {
        return;
    }
    let src = "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);";
    let Some(a) = analyse(src).into_iter().next() else {
        println!("SKIP: no recognised loop");
        return;
    };
    let loop_ = a.verdict.m0_loop;
    let certs = m0::decide::inbounds::in_bounds_certificates(&loop_);
    assert_eq!(certs.len(), 2, "one claim per length-carrying access");
    for c in &certs {
        let verdict = check(&loop_, c).unwrap_or_else(|| "SKIP: m0-check unavailable".to_string());
        assert!(
            verdict.starts_with("ACCEPT"),
            "checker said: {verdict}"
        );
    }

    // The negative control: widen the box past the base's stated length and the
    // checker must refuse, because the re-derived range no longer fits.
    let mut tampered = certs[0].clone();
    if let Claim::InBounds {
        ref mut iter_hi, ..
    } = tampered.claim
    {
        iter_hi[0] = 8;
    }
    let verdict = check(&loop_, &tampered).unwrap_or_else(|| "SKIP: m0-check unavailable".to_string());
    assert!(
        verdict.starts_with("REJECT"),
        "a box widened past the base must be rejected, checker said: {verdict}"
    );
}
