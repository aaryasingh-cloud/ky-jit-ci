# Canonical strict Test262 baseline — 2026-11-25

Use the frozen completion-witness assessor from the independently reconciled
audit for future conformance claims. The legacy eshost audit is diagnostic
only, not a release compatibility score.

- Audit: /mnt/temp/jx-trusted-release-20261125/full
- Suite: /mnt/temp/jx-trusted-release-20261125/suite
- Assessor SHA-256: 020f277261ec826c68df06eb74d5121cbc2e10286a5077194646b36cff3d5984
- Suite SHA-256: f6f647a064e72031d6e8894690ee4de1140f6f73d4d756d60bd6120332cbfcef
- Baseline binary SHA-256: 096d78a0ba476507ab73692448a2c5f1c7bea76716c704c60ae21ac43b12a8ec
- Strict verified: 95,225 / 104,193 (91.39%); fail 6,433; unverified 2,535.
- 95% gate: at least 98,984 verified passes on a complete candidate ledger.
- Preserve original source bytes, scenario metadata, host protocol, timeout,
  original+completion witness execution and conservative unverified status.
  Do not count unverified scenarios as passes, suppress assertion failures,
  weaken bytecode verification, or sum deltas across differing binaries.
- For targeted work use strict_compare.py with --prefix / --nonpass-only.
  It imports and hash-verifies the frozen assessor, and compares exact
  scenario IDs and original hashes. Only --full certifies a new global score.
- Keep existing numerical checksums and WeakMap benchmark assertions.

### 2026-11-25 strict campaign checkpoint

Candidate 3: 1,053 recovered passes from 8,968 baseline nonpasses; candidate 4: 1,257 recovered passes, 4,096 fail, 3,615 unverified, on the same complete baseline nonpass selection. Candidate 4 emits zero undefined-register/bytecode-verification diagnostics in that selection, versus 4,611 in the original ledger. This does not certify remaining semantics or preservation of original passes. Candidate 5 full audit uses frozen binary SHA256 540c8f91a323e2de5e55ab3cf14b4898ead8681403b85abd9c40fc6defdce752. Its standalone parameter instantiation, collection prototype and counted-loop guards pass; WeakMap gate median 5ms versus Node 8ms; numerical checksums fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902. Candidate 6 includes generator intrinsic/prototype/brand and dynamic constructor changes, ICU4X duration constructor repair, and native metadata/property naming work; validation pending. Do not promote an incomplete full audit or unverified scenarios. Legacy controller PID 2252809 was paused to prevent further legacy-harness rounds. Class and module workers are scoped separately.
