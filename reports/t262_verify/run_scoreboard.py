#!/usr/bin/env python3
"""Driver: runs the full verification scoreboard with the specified release binary.

Usage: python3 run_scoreboard.py
Writes logs + machine-readable JSON into this directory.
"""
import json, os, subprocess, sys, time, random, concurrent.futures

HERE = os.path.dirname(os.path.abspath(__file__))
JX = "/mnt/sharedata/cargo-target/release/jx"
T262 = "/home/kumarr/extraction/dataset/test262"
LANG = os.path.join(T262, "test", "language")
RUNNER = os.path.join(HERE, "t262_verify_run.py")
LOG = open(os.path.join(HERE, "scoreboard_log.txt"), "w")


def log(s):
    print(s)
    LOG.write(s + "\n")
    LOG.flush()


def run_dir(d, check=False):
    name = os.path.basename(d)
    out = os.path.join(HERE, "v2_%s" % ("check" if check else "run") + "_" + name)
    cmd = [sys.executable, RUNNER, "--jx", JX, "--root", T262, "--dir", d, "--out", out]
    if check:
        cmd.append("--check")
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    try:
        return json.loads(r.stdout.decode())
    except Exception:
        log("ERROR running %s: %s" % (d, r.stderr.decode()[-300:]))
        return None


def main():
    log("=== verification scoreboard ===")
    log("jx: %s" % JX)
    h = subprocess.run(["sha256sum", JX], capture_output=True).stdout.decode().strip()
    log("sha256: %s" % h)
    log("expected: 0455d3494dc86368e3e8a044e695374be1a7a889d34f878e16071bcd34f364c5")
    log("test262: %s" % T262)
    log("started: %s" % time.strftime("%Y-%m-%d %H:%M:%S"))

    dirs = sorted(os.path.join(LANG, d) for d in os.listdir(LANG)
                  if os.path.isdir(os.path.join(LANG, d)))
    log("language dirs: %d" % len(dirs))

    results = {}
    for d in dirs:
        name = os.path.basename(d)
        t0 = time.time()
        res = run_dir(d)
        if res:
            results[name] = res
            log("%-28s total=%-6d run=%-6d passed=%-6d overall=%.2f%% pos=%.2f%% (%d/%d) neg=%.2f%% (%.1fs)"
                % (name, res["total"], res["run"], res["passed"], res["overall_pct"],
                   res["positive"]["pct"], res["positive"]["passed"], res["positive"]["run"],
                   res["negative"]["pct"], time.time() - t0))

    # language/ totals
    tot = sum(r["total"] for r in results.values())
    skp = sum(r["skipped"] for r in results.values())
    run = sum(r["run"] for r in results.values())
    pas = sum(r["passed"] for r in results.values())
    prun = sum(r["positive"]["run"] for r in results.values())
    ppas = sum(r["positive"]["passed"] for r in results.values())
    nrun = sum(r["negative"]["run"] for r in results.values())
    npas = sum(r["negative"]["passed"] for r in results.values())
    lang_total = {
        "total": tot, "skipped": skp, "run": run, "passed": pas,
        "overall_pct": round(100.0 * pas / max(1, run), 2),
        "positive": {"run": prun, "passed": ppas, "pct": round(100.0 * ppas / max(1, prun), 2)},
        "negative": {"run": nrun, "passed": npas, "pct": round(100.0 * npas / max(1, nrun), 2)},
    }
    log("LANGUAGE TOTAL: %s" % json.dumps(lang_total))
    results["__LANGUAGE_TOTAL__"] = lang_total

    # --check on expressions (original scoreboard item)
    chk = run_dir(os.path.join(LANG, "expressions"), check=True)
    if chk:
        results["__CHECK_expressions__"] = chk
        log("--check expressions: passed=%d/%d = %.2f%%" % (chk["passed"], chk["total"], 100.0 * chk["passed"] / chk["total"]))

    # kernels: checksums + timing vs node (best-of-3)
    bench = os.path.join(os.path.dirname(HERE), "..", "..", "bench", "jx")
    bench = os.path.abspath(bench)
    kernels = {}
    expected = {"fib": "832040", "mandelbrot": "97350000", "spectral": "0", "fannkuch": "-29539", "nbody": "-5902"}
    for k in ["fib", "mandelbrot", "spectral", "fannkuch", "nbody"]:
        f = os.path.join(bench, k + ".js")
        r = subprocess.run([JX, f], capture_output=True, timeout=120)
        out = r.stdout.decode().strip().splitlines()
        checksum = out[-1] if out else ""
        tj = min(min((subprocess.run(["bash", "-c", "TIMEFORMAT=%R; time %s %s >/dev/null 2>&1" % (JX, f)],
                                     capture_output=True).stderr.decode().strip() for _ in range(3)), key=float)
                 for _ in [0]) if False else None
        # simpler timing loop
        tj = None; tn = None
        for _ in range(3):
            t = subprocess.run(["bash", "-c", "TIMEFORMAT=%R; time %s %s >/dev/null 2>&1" % (JX, f)],
                               capture_output=True)
            v = float(t.stderr.decode().strip())
            tj = v if tj is None else min(tj, v)
            t = subprocess.run(["bash", "-c", "TIMEFORMAT=%R; time node %s >/dev/null 2>&1" % f],
                               capture_output=True)
            v = float(t.stderr.decode().strip())
            tn = v if tn is None else min(tn, v)
        kernels[k] = {"checksum": checksum, "expected": expected[k], "ok": checksum == expected[k],
                      "jx_s": round(tj, 3), "node_s": round(tn, 3), "jx_over_node": round(tj / tn, 3)}
        log("kernel %-10s checksum=%s (%s) jx=%.3fs node=%.3fs ratio=%.3f"
            % (k, checksum, "OK" if checksum == expected[k] else "MISMATCH", tj, tn, tj / tn))
    results["__KERNELS__"] = kernels

    # false-pass audit (reconstruction): sample 600 passing positives from expressions+statements
    sys.path.insert(0, HERE)
    import t262_verify_run as R
    passing = []
    for d in ["expressions", "statements"]:
        p = os.path.join(HERE, "v2_run_%s_failed.txt" % d)
        allf = []
        for dp, _, fns in os.walk(os.path.join(LANG, d)):
            for fn in fns:
                if fn.endswith(".js"):
                    allf.append(os.path.join(dp, fn))
        failed = set()
        if os.path.exists(p):
            for line in open(p):
                failed.add(line.split("\t")[0])
        for f in allf:
            if f not in failed:
                src, skip, fm = R.build_source(f, os.path.join(T262, "harness"))
                if not skip and "negative" not in fm:
                    passing.append(f)
    random.seed(42)
    sample = random.sample(passing, min(600, len(passing)))
    tmpd = "/tmp/t262_audit_%d" % os.getpid()
    os.makedirs(tmpd, exist_ok=True)

    def audit(f):
        src, skip, fm = R.build_source(f, os.path.join(T262, "harness"))
        p = os.path.join(tmpd, "a%d.js" % (abs(hash(f)) % 10 ** 12))
        open(p, "w").write(src)
        rj = subprocess.run([JX, p], capture_output=True, timeout=10)
        rn = subprocess.run(["node", p], capture_output=True, timeout=10)
        return f, rj.returncode, rn.returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        ares = list(ex.map(audit, sample))
    fp = [(f, rj, rn) for f, rj, rn in ares if rj == 0 and rn != 0]
    rev = [(f, rj, rn) for f, rj, rn in ares if rj != 0 and rn == 0]
    audit_res = {"sampled": len(sample), "false_pass": len(fp), "reverse": len(rev),
                 "false_pass_pct": round(100.0 * len(fp) / max(1, len(sample)), 2),
                 "false_pass_files": [f for f, _, _ in fp]}
    log("false-pass audit: sampled=%d false_pass=%d (%.2f%%) reverse=%d"
        % (len(sample), len(fp), audit_res["false_pass_pct"], len(rev)))
    results["__FALSE_PASS_AUDIT__"] = {k: v for k, v in audit_res.items() if k != "false_pass_files"}

    with open(os.path.join(HERE, "scoreboard_results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    log("done: %s" % time.strftime("%Y-%m-%d %H:%M:%S"))
    log("results -> %s" % os.path.join(HERE, "scoreboard_results.json"))


if __name__ == "__main__":
    main()
