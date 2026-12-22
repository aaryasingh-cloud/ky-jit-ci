#!/usr/bin/env python3
"""Build the fixed regression sample `regression_list.txt` (seed 42).

Pass set derivation: all .js files under test/language/{expressions,statements}
minus the latest failed lists (a FRESH expressions+statements run of
t262_verify_run.py into /tmp — see regression_list.meta.txt), minus flag-skipped
(module/async/raw) tests. Positives = tests without `negative:` frontmatter.

Composition (seed 42):
  ~700 currently-passing positives  (sampled from pass set)
  ~300 currently-failing positives  (sampled from the failed lists)
  ~100 negatives                    (sampled from passing negatives)

Usage:
  python3 make_regression_list.py \
      --expr-failed /tmp/t262_gate/expr_failed.txt \
      --stmt-failed /tmp/t262_gate/stmt_failed.txt
Writes regression_list.txt + regression_list.meta.txt next to this script.
"""
import argparse, hashlib, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t262_verify_run as H  # build_source, SKIP_FLAGS

DEFAULT_ROOT = "/home/azureuser/dataset/test262"
DEFAULT_JX = "/mnt/temp/cargo-target/debug/jx"
DIRS = ["test/language/expressions", "test/language/statements"]

N_PASS, N_FAIL, N_NEG = 700, 300, 100
SEED = 42


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--jx", default=DEFAULT_JX)
    ap.add_argument("--expr-failed", default="/tmp/t262_gate/expr_failed.txt")
    ap.add_argument("--stmt-failed", default="/tmp/t262_gate/stmt_failed.txt")
    ap.add_argument("--out", default=os.path.join(HERE, "regression_list.txt"))
    ap.add_argument("--meta", default=os.path.join(HERE, "regression_list.meta.txt"))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    harness = os.path.join(args.root, "harness")
    failed = set()
    for p in (args.expr_failed, args.stmt_failed):
        if os.path.exists(p):
            for line in open(p):
                if line.strip():
                    failed.add(line.split("\t")[0])

    all_files = []
    for d in DIRS:
        for dp, _, fns in os.walk(os.path.join(args.root, d)):
            for fn in fns:
                if fn.endswith(".js"):
                    all_files.append(os.path.join(dp, fn))
    all_files.sort()

    t0 = time.time()
    passing_pos, failing_pos, neg_all, neg_pass, n_skip = [], [], [], [], 0
    for f in all_files:
        _, skip, fm = H.build_source(f, harness)
        neg = "negative" in fm
        if skip:
            n_skip += 1
            continue
        if neg:
            neg_all.append(f)
            if f not in failed:
                neg_pass.append(f)
        elif f in failed:
            failing_pos.append(f)
        else:
            passing_pos.append(f)

    rng = random.Random(args.seed)
    s_pass = rng.sample(passing_pos, min(N_PASS, len(passing_pos)))
    s_fail = rng.sample(failing_pos, min(N_FAIL, len(failing_pos)))
    neg_pool = neg_pass if len(neg_pass) >= N_NEG else neg_all
    s_neg = rng.sample(neg_pool, min(N_NEG, len(neg_pool)))
    combined = sorted(s_pass + s_fail + s_neg)

    with open(args.out, "w") as fh:
        for f in combined:
            fh.write(f + "\n")

    sha = sha256_file(args.jx) if os.path.exists(args.jx) else "MISSING"
    meta = "\n".join([
        "seed: %d" % args.seed,
        "generated_utc: %s" % time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "jx: %s" % args.jx,
        "jx_sha256: %s" % sha,
        "test262_root: %s" % args.root,
        "source_dirs: %s" % ", ".join(DIRS),
        "failed_lists: %s, %s" % (args.expr_failed, args.stmt_failed),
        "failed_list_note: fresh t262_verify_run.py run-mode sweep of expressions+statements on %s (sha256 %s)" % (time.strftime("%Y-%m-%d", time.gmtime()), sha),
        "all_files: %d  skipped(module/async/raw): %d" % (len(all_files), n_skip),
        "passing_positives: %d  failing_positives: %d  negatives: %d (passing: %d)"
        % (len(passing_pos), len(failing_pos), len(neg_all), len(neg_pass)),
        "composition: %d passing positives + %d failing positives + %d negatives = %d lines"
        % (len(s_pass), len(s_fail), len(s_neg), len(combined)),
        "list: %s" % args.out,
        "build_seconds: %.1f" % (time.time() - t0),
        "",
    ])
    with open(args.meta, "w") as fh:
        fh.write(meta)

    print("wrote %s (%d lines) and %s" % (args.out, len(combined), args.meta))
    print("  passing_pos pool=%d -> sampled %d" % (len(passing_pos), len(s_pass)))
    print("  failing_pos pool=%d -> sampled %d" % (len(failing_pos), len(s_fail)))
    print("  negatives pool=%d (passing %d) -> sampled %d" % (len(neg_all), len(neg_pass), len(s_neg)))
    print("  seed=%d jx_sha256=%s" % (args.seed, sha))


if __name__ == "__main__":
    main()
