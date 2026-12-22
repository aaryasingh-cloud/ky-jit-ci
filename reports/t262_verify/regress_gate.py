#!/usr/bin/env python3
"""Persistent, fast (<70s) test262 regression gate for the jx binary.

Reads a fixed regression list (regression_list.txt — one absolute test262 path
per line, seed 42; see regression_list.meta.txt), builds each test's source with
the shared harness (t262_verify_run.build_source), runs `jx` on it
(24 workers, 10s timeout), and classifies with the same rules as
t262_verify_run.classify: positive test passes iff rc==0, negative test passes
iff rc!=0. Additionally checks the 5 kernel checksums by running
bench/jx/{fib,mandelbrot,spectral,fannkuch,nbody}.js from the ir root
(fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902).

Baseline: the first run (or any run with --write-baseline) writes
regression_baseline.txt. Later runs diff against it and print per-file deltas:
  newly-passing  (baseline FAIL -> now PASS)   informational
  newly-failing  (baseline non-FAIL -> now FAIL)  REGRESSION
  kernel mismatch                                REGRESSION
and end with `VERDICT: OK` (exit 0) or `VERDICT: REGRESSION` (exit 1).

Every run also rewrites regression_last_results.txt (canonical, sorted,
timestamp-free result lines) so repeated runs can be diffed for determinism.

Usage:
  python3 reports/t262_verify/regress_gate.py                 # gate vs baseline
  python3 reports/t262_verify/regress_gate.py --write-baseline # (re)write baseline
"""
import argparse, concurrent.futures, hashlib, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t262_verify_run as H  # build_source, classify, clean_stderr, SKIP_FLAGS

DEFAULT_JX = "/mnt/temp/cargo-target/debug/jx"
DEFAULT_ROOT = "/home/azureuser/dataset/test262"
DEFAULT_IR = "/home/azureuser/dataset/data/ky-jit/ir"
DEFAULT_LIST = os.path.join(HERE, "regression_list.txt")
DEFAULT_BASELINE = os.path.join(HERE, "regression_baseline.txt")
DEFAULT_RESULTS = os.path.join(HERE, "regression_last_results.txt")

# kernel -> expected checksum (AGENTS.md hard constraint: MUST NOT CHANGE)
KERNELS = [("fib", "832040"), ("mandelbrot", "97350000"), ("spectral", "0"),
           ("fannkuch", "-29539"), ("nbody", "-5902")]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_one(task):
    idx, path, jx, harness_dir, tmpdir, timeout = task
    try:
        src, skip, fm = H.build_source(path, harness_dir)
        negative = "negative" in fm
        if skip:
            return (path, "SKIP", "skip-module")
        p = os.path.join(tmpdir, "t%05d.js" % idx)
        with open(p, "w") as fh:
            fh.write(src)
        r = subprocess.run([jx, p], capture_output=True, timeout=timeout)
        res, cat = H.classify(r.returncode, r.stderr.decode(errors="replace"), negative)
        return (path, res, cat or "")
    except subprocess.TimeoutExpired:
        return (path, "FAIL", "timeout")
    except Exception as e:
        return (path, "FAIL", "harness-error:" + str(e)[:80])


def run_kernel(jx, ir_root, name, expect, timeout):
    try:
        r = subprocess.run([jx, os.path.join("bench", "jx", name + ".js")],
                           cwd=ir_root, capture_output=True, timeout=timeout)
        got = r.stdout.decode(errors="replace").strip()
        ok = (r.returncode == 0 and got == expect)
        return (name, expect, got if ok else "MISMATCH(got=%r want=%s rc=%d)" % (got, expect, r.returncode), ok)
    except subprocess.TimeoutExpired:
        return (name, expect, "TIMEOUT", False)
    except Exception as e:
        return (name, expect, "ERROR:" + str(e)[:80], False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jx", default=DEFAULT_JX)
    ap.add_argument("--root", default=DEFAULT_ROOT, help="test262 root (contains test/ and harness/)")
    ap.add_argument("--ir-root", default=DEFAULT_IR, help="ir crate root for bench/jx kernels")
    ap.add_argument("--list", default=DEFAULT_LIST)
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    ap.add_argument("--results-out", default=DEFAULT_RESULTS)
    ap.add_argument("--write-baseline", action="store_true",
                    help="(re)write the baseline from this run, then exit 0")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=10)
    ap.add_argument("--kernel-timeout", type=int, default=30)
    args = ap.parse_args()

    t0 = time.time()
    if not os.path.exists(args.jx):
        print("ERROR: jx binary missing: %s" % args.jx)
        return 2
    sha_start = sha256_file(args.jx)

    paths = [ln.strip() for ln in open(args.list) if ln.strip() and not ln.lstrip().startswith("#")]
    harness_dir = os.path.join(args.root, "harness")
    tmpdir = "/tmp/t262_gate_run_%d" % os.getpid()
    os.makedirs(tmpdir, exist_ok=True)
    try:
        tasks = [(i, p, args.jx, harness_dir, tmpdir, args.timeout) for i, p in enumerate(paths)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(check_one, tasks))
        res.sort(key=lambda r: r[0])

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(KERNELS)) as ex:
            kres = list(ex.map(lambda t: run_kernel(args.jx, args.ir_root, t[0], t[1], args.kernel_timeout), KERNELS))
        kres.sort(key=lambda r: r[0])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    sha_end = sha256_file(args.jx)
    wall = time.time() - t0

    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    for _, r, _ in res:
        counts[r] = counts.get(r, 0) + 1
    run_n = counts["PASS"] + counts["FAIL"]
    pass_pct = round(100.0 * counts["PASS"] / max(1, run_n), 2)

    # canonical result lines (sorted, no timestamps -> diffable across runs)
    lines = ["%s\t%s\t%s" % (p, r, c) for p, r, c in res]
    for name, expect, got, ok in kres:
        lines.append("KERNEL\t%s\t%s" % (name, got if ok else got))
    with open(args.results_out, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print("== jx test262 regression gate ==")
    print("jx: %s" % args.jx)
    print("sha256 start: %s" % sha_start)
    print("sha256 end:   %s%s" % (sha_end, "  (CHANGED MID-RUN)" if sha_end != sha_start else ""))
    print("list: %s (%d tests)" % (args.list, len(paths)))
    print("results: PASS=%d FAIL=%d SKIP=%d  pass-rate=%.2f%% (of %d run)"
          % (counts["PASS"], counts["FAIL"], counts["SKIP"], pass_pct, run_n))
    for name, expect, got, ok in kres:
        print("kernel %-10s expected=%-9s got=%-9s %s" % (name, expect, got, "OK" if ok else "MISMATCH"))
    print("wall: %.1fs" % wall)

    write_baseline = args.write_baseline or not os.path.exists(args.baseline)
    if write_baseline:
        with open(args.baseline, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print("BASELINE WRITTEN -> %s (%d lines)" % (args.baseline, len(lines)))
        print("VERDICT: OK (baseline established)")
        return 0

    # ---- diff against baseline ----
    base = {}
    for line in open(args.baseline):
        line = line.rstrip("\n")
        if not line:
            continue
        parts = line.split("\t")
        if parts[0] == "KERNEL":
            base["KERNEL\t" + parts[1]] = parts[2]
        else:
            base[parts[0]] = (parts[1], parts[2] if len(parts) > 2 else "")

    now = {p: (r, c) for p, r, c in res}
    newly_passing, newly_failing, missing = [], [], []
    for p in paths:
        b = base.get(p)
        n = now.get(p, ("ABSENT", ""))
        if b is None:
            missing.append(p)
            if n[0] == "FAIL":
                newly_failing.append((p, "not-in-baseline", n[1]))
            continue
        if b[0] == "FAIL" and n[0] != "FAIL":
            newly_passing.append((p, b[1], n[0]))
        elif b[0] != "FAIL" and n[0] == "FAIL":
            newly_failing.append((p, b[0], n[1]))

    kernel_bad = []
    for name, expect, got, ok in kres:
        bk = base.get("KERNEL\t" + name)
        if not ok or (bk is not None and bk != got):
            kernel_bad.append((name, expect, got, bk))

    print("-- delta vs baseline %s --" % args.baseline)
    print("newly-passing: %d" % len(newly_passing))
    for p, bcat, nres in newly_passing[:50]:
        print("  + %s  (was FAIL/%s, now %s)" % (p, bcat, nres))
    print("newly-failing: %d" % len(newly_failing))
    for p, bres, ncat in newly_failing[:50]:
        print("  - %s  (was %s, now FAIL/%s)" % (p, bres, ncat))
    if missing:
        print("not-in-baseline: %d" % len(missing))
    print("kernel mismatches: %d" % len(kernel_bad))
    for name, expect, got, bk in kernel_bad:
        print("  ! %s expected=%s got=%s baseline=%s" % (name, expect, got, bk))

    if newly_failing or kernel_bad:
        print("VERDICT: REGRESSION")
        return 1
    print("VERDICT: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
