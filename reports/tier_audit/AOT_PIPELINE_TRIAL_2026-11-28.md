# LLVM scalar leaf pipeline trial — 2026-11-28

Scope: src/backend/llvm/pipeline.rs only. Other agents' compiler changes untouched.
Before modifying main, compared its file byte-for-byte against the baseline
copy. The old full default<O2> and new narrow default<O1> selection were
compiled against LLVM 21.1.8 and inkwell 0.11.0 in an isolated Rust harness.

Admission: default optimization level only; no globals; exactly one
parameterless, single-block function; only unused allocas followed by a
literal scalar i64/f64 return. Verify module before the reduced pipeline.
All other functions retain their requested pipeline. No fast-math, changed
numeric behavior, changed execution dispatch, or expanded native admission.

Rejected trial: DCE-only removed dead allocas but changed emitted object
metadata (unwind sections); not integrated.

Accepted trial: O1 retains attribute inference. Six integer and eight
floating-point test objects byte-identical to O2, including signed zero,
infinity, NaN and extreme integer values. Two negative admission controls
(parameter and used stack) passed. Eight isolated Rust tests passed
(three baseline, five candidate). Main source now identical to tested
candidate. Full engine rebuild and production library recheck pending;
do not claim end-to-end speedup.

Alternating A/B/B/A, 14 batch measurements per side, 500 modules per batch:
median IR construction + optimization + verification 216.224 us (O2)
vs 177.105 us (guarded O1), 18.1% lower time; approximately 1.22x speed.
This is a microbenchmark, not full JS execution or library throughput.
VPS shared with active agents; measurements are indicative.

Evidence: /mnt/temp/jx-aot-production-20261128/pipeline-trial/
(candidate-tests.log, candidate-final.log, src/main.rs, src/baseline.rs,
src/candidate.rs). No release executable replaced.
