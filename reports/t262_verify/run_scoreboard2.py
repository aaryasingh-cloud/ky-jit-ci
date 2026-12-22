#!/usr/bin/env python3
"""Verification scoreboard driver v2 (fixed): full language sweep + --check +
kernels + false-pass audit, against a specified jx binary and test262 root.
Hashes the binary at start and end. Writes scoreboard_results.json + logs here.
"""
import concurrent.futures, hashlib, json, os, random, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
JX = "/mnt/sharedata/cargo-target/release/jx"
T262 = "/home/kumarr/extraction/dataset/test262"
LANG = os.path.join(T262, "test", "language")
RUNNER = os.path.join(HERE, "t262_verify_run.py")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(s, fh):
    print(s, flush=True)
    fh.write(s + "\n")
    fh.flush()


def run_dir(d, check=False):
    name = os.path.basename(d)
    out = os.path.join(HERE, "v2_%s_%s" % ("check" if check else "run", name))
    cmd = [sys.executable, RUNNER, "--jx", JX, "--root", T262, "--dir", d, "--out", out]
    if check:
        cmd.append("--check")
    r = subprocess.run(cmd, capture_output=True, timeout=900)
    try:
        return json.loads(r.stdout.decode())
    except Exception:
        return {"error": r.stderr.decode()[-300:], "dir": d}


def timed(cmd, reps=3):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        subprocess.run(cmd, capture_output=True, timeout=180)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def main():
    fh = open(os.path.join(HERE, "scoreboard_log2.txt"), "w")
    log("=== verification scoreboard v2 ===", fh)
    log("started: %s" % time.strftime("%Y-%m-%d %H:%M:%S %Z"), fh)
    log("jx path: %s" % JX, fh)
    h0 = sha(JX)
    log("jx sha256 at start: %s" % h0, fh)
    log("required sha256:    0455d3494dc86368e3e8a044e695374be1a7a889d34f878e16071bcd34f364c5", fh)
    log("match: %s" % (h0 == "0455d3494dc86368e3e8a044e695374be1a7a889d34f878e16071bcd34f364c5"), fh)
    log("test262: %s" % T262, fh)

    dirs = sorted(os.path.join(LANG, d) for d in os.listdir(LANG) if os.path.isdir(os.path.join(LANG, d)))
    log("language dirs: %d" % len(dirs), fh)
    results = {}
    for d in dirs:
        name = os.path.basename(d)
        res = run_dir(d)
        results[name] = res
        if "error" in res:
            log("ERROR %s: %s" % (name, res["error"]), fh)
        else:
            log("%-26s total=%-6d run=%-6d passed=%-6d overall=%.2f%% pos=%.2f%% (%d/%d) neg=%.2f%%"
                % (name, res["total"], res["run"], res["passed"], res["overall_pct"],
                   res["positive"]["pct"], res["positive"]["passed"], res["positive"]["run"], res["negative"]["pct"]), fh)

    tot = sum(r.get("total", 0) for r in results.values())
    skp = sum(r.get("skipped", 0) for r in results.values())
    run = sum(r.get("run", 0) for r in results.values())
    pas = sum(r.get("passed", 0) for r in results.values())
    prun = sum(r.get("positive", {}).get("run", 0) for r in results.values())
    ppas = sum(r.get("positive", {}).get("passed", 0) for r in results.values())
    nrun = sum(r.get("negative", {}).get("run", 0) for r in results.values())
    npas = sum(r.get("negative", {}).get("passed", 0) for r in results.values())
    lang = {"total": tot, "skipped": skp, "run": run, "passed": pas,
            "overall_pct": round(100.0 * pas / max(1, run), 2),
            "positive": {"run": prun, "passed": ppas, "pct": round(100.0 * ppas / max(1, prun), 2)},
            "negative": {"run": nrun, "passed": npas, "pct": round(100.0 * npas / max(1, nrun), 2)}}
    results["__LANGUAGE_TOTAL__"] = lang
    log("LANGUAGE TOTAL: %s" % json.dumps(lang), fh)

    chk = run_dir(os.path.join(LANG, "expressions"), check=True)
    results["__CHECK_expressions__"] = chk
    if "error" not in chk:
        log("--check expressions: %d/%d = %.2f%%" % (chk["passed"], chk["total"], 100.0 * chk["passed"] / chk["total"]), fh)

    # kernels
    bench = os.path.abspath(os.path.join(HERE, "..", "..", "bench", "jx"))
    expected = {"fib": "832040", "mandelbrot": "97350000", "spectral": "0", "fannkuch": "-29539", "nbody": "-5902"}
    kernels = {}
    for k in ["fib", "mandelbrot", "spectral", "fannkuch", "nbody"]:
        f = os.path.join(bench, k + ".js")
        r = subprocess.run([JX, f], capture_output=True, timeout=180)
        out = r.stdout.decode().strip().splitlines()
        checksum = out[-1] if out else ""
        tj = timed([JX, f])
        tn = timed(["node", f])
        kernels[k] = {"checksum": checksum, "expected": expected[k], "ok": checksum == expected[k],
                      "jx_s": round(tj, 3), "node_s": round(tn, 3), "jx_over_node": round(tj / tn, 3)}
        log("kernel %-10s checksum=%-9s %-8s jx=%.3fs node=%.3fs ratio=%.3f"
            % (k, checksum, "OK" if checksum == expected[k] else "MISMATCH", tj, tn, tj / tn), fh)
    results["__KERNELS__"] = kernels

    # false-pass audit: sample 600 passing positives from expressions+statements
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
                _, skip, fm = R.build_source(f, os.path.join(T262, "harness"))
                if not skip and "negative" not in fm:
                    passing.append(f)
    random.seed(42)
    sample = random.sample(passing, min(600, len(passing)))
    tmpd = "/tmp/t262_audit2_%d" % os.getpid()
    os.makedirs(tmpd, exist_ok=True)

    def audit(f):
        src, _, _ = R.build_source(f, os.path.join(T262, "harness"))
        p = os.path.join(tmpd, "a%d.js" % (abs(hash(f)) % 10 ** 12))
        open(p, "w").write(src)
        rj = subprocess.run([JX, p], capture_output=True, timeout=15)
        rn = subprocess.run(["node", p], capture_output=True, timeout=15)
        return f, rj.returncode, rn.returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        ares = list(ex.map(audit, sample))
    fp = [f for f, rj, rn in ares if rj == 0 and rn != 0]
    rev = [f for f, rj, rn in ares if rj != 0 and rn == 0]
    audit_res = {"sampled": len(sample), "false_pass": len(fp), "reverse": len(rev),
                 "false_pass_pct": round(100.0 * len(fp) / max(1, len(sample)), 2),
                 "false_pass_files": fp[:50]}
    log("false-pass audit: sampled=%d false_pass=%d (%.2f%%) reverse=%d" % (len(sample), len(fp), audit_res["false_pass_pct"], len(rev)), fh)
    results["__FALSE_PASS_AUDIT__"] = audit_res

    h1 = sha(JX)
    log("jx sha256 at end: %s (changed during run: %s)" % (h1, h0 != h1), fh)
    log("finished: %s" % time.strftime("%Y-%m-%d %H:%M:%S %Z"), fh)
    with open(os.path.join(HERE, "scoreboard_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    log("results -> scoreboard_results.json", fh)


if __name__ == "__main__":
    main()
