# JX Test262 Round — Native host recovery (2026-12-08)

## Result and scope

**The next 500 recovery target is exceeded in targeted strict replays, not a new 104,193-scenario full-suite sign-off.**

- Previous round, separate previously failed cases: **550 verified VM executions** (436 detached-buffer filename cases plus 114 other host-detachment cases).
- This round, separate from all 584 previously inspected scenarios: **766 newly verified passing cases** from 1,022 relevant previously failing scenarios.
- Of this round's passes: **736 have verified VM entry and completion**, and **30 are legitimate frontend parse-negative passes**. Never label the latter as VM execution.
- This round's other statuses: 234 fail, 22 unverified.
- Total distinct verified VM recoveries across the two targeted rounds: **1,286**; this is **not** an adjusted official full-suite pass count.
- Under an **identical corrected host adapter** on the same 766 cases, the older frozen engine passes 550 (520 VM + 30 frontend), and the current frozen engine passes 766 (736 VM + 30 frontend): **216 genuine engine-result gains**. The remaining 550 had already been supported by the older engine but were masked by an old Test262 host shim.

## Root cause and change

The previous Test262 runner's synthetic `$262` object always installed a throwing `createRealm` stub, and omitted the native `$262.agent`. A separate old runner stubbed `detachArrayBuffer`. These stubs hid capabilities that JX already implements.

New **opt-in verifier**:
`/root/extraction/dataset/data/ky-jit/ir/reports/t262_verify/native_host_strict_replay_20261208.py`

It preserves the VM's **real** `$262.createRealm` method (or emits the existing unsupported-host marker if not implemented), preserves `$262.agent`, and retains the existing real-or-unsupported `detachArrayBuffer` handling. The upstream independent trusted verifier source, test files, and byte-exact provenance checks are unchanged. Strict `--tier=vm-only` is used; neither reference-interpreter nor AST fallback earns credit.

- New verifier script SHA-256: `9cac07fac528c3155e2eeb2ff6437aab8c666f4538737f9ddb4ac284675fd0de`
- Corrected host-adapter bytes SHA-256: `8931dc45002f8f068ca202c8958941780ea10dff500231f790c49540dd8506d8`
- Old engine SHA-256: `3a1149ea19b6ec3ad345af87e869eec611a97bf5de65a622466897af1a583910`
- Current engine SHA-256: `7842faf71452758eee02cf1de66a456aa45279bffbc08ed9272e5e41554e4a9f`
- Test262 commit: `2e58f87d8350ad51224617a041c6e041d52f8444`

## Safeguards

- 8/8 strict-tier verifier controls passed.
- Replayed the exact protected 902-scenario list with the corrected adapter. All **871/871 previously passing scenarios remained passing**; zero previously passing losses. Twelve prior unverified scenarios became passes. Four other unverified scenarios now execute and fail; two remain unverified. The prior 13 failing scenarios remain failing.
- Each paired replay asserts binary SHA-256 invariance, test-source SHA-256 invariance, and a frozen host-adapter checksum.
- The complete 766-case **independent second replay** produced 736 verified VM execution passes and 30 frontend parse-negative passes, with zero non-passes.
- The main Rust engine sources were **not changed** during this particular recovery pass. A new standalone verifier file was placed into the live repository working directory; it is **not committed** (numerous unrelated agent changes remain in progress).

## Evidence locations (on Vultr)

Base: `/mnt/kyvelix-builds/jx-test262-next500-20261208`

- `stable-passes-final.json` — exact 766-case selection
- `hostrealm-all-results.jsonl` — corrected host real-world realm replays
- `typed_arrays-all-results.jsonl`, `hostagent-all-results.jsonl`, `modules-all-results.jsonl`
- `paired-old650/` and `paired-old116/` — same-adapter older-engine comparison on all 766 cases
- `retest766/` — independent current-engine second replay, file-hash manifest and summary
- `protected902-host/` — strict VM regression evidence
- `verify_selected.py` — reproducible CLI for strict VM cases with native host preservation

Example:

```bash
python3 reports/t262_verify/native_host_strict_replay_20261208.py \
  --binary /mnt/kyvelix-builds/jx-test262-next400-20261208/jx-target-frozen \
  --cases /mnt/kyvelix-builds/jx-test262-next500-20261208/stable-passes-final.json \
  --out /mnt/kyvelix-builds/another-fresh-rerun
```

## Full-suite caveat

The last independently completed **full** 104,193-scenario sign-off in the preceding agents' records was **100,318 passes / 104,193 (96.28%)**, using a different runtime/harness setup. It **must not** be arithmetically increased by the targeted recoveries above. A matched full-suite run using the corrected host adapter is still necessary to certify the new worldwide pass rate.
