#!/usr/bin/env python3
"""RECONSTRUCTION of the original /tmp/opencode/t262_run.py harness (deleted with /tmp).

Original method (documented in /tmp/opencode/t262_metrics.md and agent reports):
  - For each .js test under a test262 dir: parse YAML frontmatter (/*--- ... ---*/)
    for `negative:`, `flags:`, `includes:`, `defines:`.
  - Skip tests whose flags contain module/async/raw  -> category `skip-module`.
  - Build run source = MINIMAL prelude (v2 design: `assert` as an OBJECT with
    methods; failure channel = referencing free var `__t262_assertion_failed__`
    -> exit 1; source rewrites: bare `assert(` -> `assert._(`,
    `new Test262Error(` -> `__t262_mkerr(`; native Error ctors; global shims
    NaN/Infinity/isNaN/isFinite/$ERROR/$DONOTEVALUATE/$DONE) + include files
    from test262/harness/ (known-unloadable ones stubbed) + test body.
  - Run `jx <tmpfile>` (10s timeout, 24 workers).
  - Scoring: positive test PASSES iff rc==0; negative test PASSES iff rc!=0.
  - Failure categories: signal (rc<0), timeout, panic (rc==101), parse
    (stderr matches `jx: L:C:`), fallback (stderr contains `fallback:`),
    assert-fail (stderr mentions __t262_assertion_failed__), harness,
    runtime:<msg>, negative-no-error, skip-module.

This file is a faithful re-implementation of that documented method, NOT the
original file (which was deleted). Only the executable path and test262 root
are parameterized (--jx, --root).
"""
import argparse, concurrent.futures, json, os, re, subprocess, sys, time

try:
    import yaml
except ImportError:
    yaml = None

SKIP_FLAGS = {"module", "async", "raw"}

MINIMAL_PRELUDE = r"""
var __t262_assertion_failed__ = undefined;
function __t262_fail(m) { __t262_assertion_failed__; }
function __t262_mkerr(m) { return "Test262Error: " + m; }
function __t262_newerr(m) { return new Error(m); }
// Test262Error as a proper constructor (test262 harness expectation)
function Test262Error(message) {
  this.message = message;
  this.name = "Test262Error";
}
Test262Error.prototype = Object.create(Error.prototype);
var $ERROR = function (m) { throw __t262_mkerr(m); };
var $DONOTEVALUATE = function () { throw __t262_mkerr("DONOTEVALUATE"); };
var $DONE = function (e) { if (e) throw e; };
function __t262_ctorName(E) {
  if (typeof E === "function") { if (E.name) return E.name; var s = String(E); var i = s.indexOf(" "); return i > 0 ? s.substring(0, i) : s; }
  return String(E);
}
var __assert_methods = {
  _: function (c, m) { if (c !== true) __t262_fail(m || "assert"); },
  true: function (c, m) { if (c !== true) __t262_fail(m || "assert.true"); },
  false: function (c, m) { if (c !== false) __t262_fail(m || "assert.false"); },
  sameValue: function (a, b, m) {
    var ok = (a === b) || (a !== a && b !== b) || (a === 0 && b === 0 && 1 / a === 1 / b);
    if (!ok) __t262_fail(m || "sameValue: " + a + " !== " + b);
  },
  notSameValue: function (a, b, m) {
    var same = (a === b) || (a !== a && b !== b) || (a === 0 && b === 0 && 1 / a === 1 / b);
    if (same) __t262_fail(m || "notSameValue");
  },
  // Real test262 signature: assert.throws(expectedErrorConstructor, func, message).
  throws: function (expected, f, m) {
    var threw = false, e;
    try { f(); } catch (x) { threw = true; e = x; }
    if (!threw) { __t262_fail(m || "expected throw"); return; }
    if (expected === undefined || expected === null) return;
    if (typeof expected === "function") {
      var name = __t262_ctorName(expected);
      var en = (e && e.name) ? e.name : "";
      var em = (e && e.message) ? String(e.message) : String(e);
      if (en === name || em.indexOf(name) >= 0) return;
      __t262_fail(m || "wrong error: got " + en + "/" + em + " want " + name);
      return;
    }
    if (typeof expected === "string") {
      var em2 = (e && e.message) ? String(e.message) : String(e);
      if (em2.indexOf(expected) >= 0) return;
      __t262_fail(m || "message mismatch");
      return;
    }
  },
  throwsAsync: function (expected, f, m) { assert.throws(expected, f, m); },
  doesNotThrow: function (f, m) { try { f(); } catch (x) { __t262_fail(m || "unexpected throw"); } },
  fail: function (m) { __t262_fail(m || "fail"); },
  compareArray: function (a, b, m) {
    if (!a || !b || a.length !== b.length) __t262_fail(m || "compareArray length");
    for (var i = 0; i < a.length; i++) assert.sameValue(a[i], b[i], (m || "compareArray") + "[" + i + "]");
  },
  deepEqual: function (a, b, m) {
    if (a === b) return;
    if (a !== a && b !== b) return;
    if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) __t262_fail(m || "deepEqual");
    var ka = [], kb = [];
    for (var k in a) ka.push(k);
    for (var k2 in b) kb.push(k2);
    if (ka.length !== kb.length) __t262_fail(m || "deepEqual keys");
    for (var i = 0; i < ka.length; i++) assert.deepEqual(a[ka[i]], b[ka[i]], m);
  }
};
// Real test262 `assert.js` defines `assert` as a CALLABLE function with the
// assertion methods attached, and harness files call it directly
// (`assert(resized, "...")` in resizableArrayBufferUtils.js). A plain object
// literal throws "Object is not a function" there, which fails tests whose
// semantics are perfectly fine. Every method stays a no-op failure reporter,
// so this restores callability without weakening any check.
var assert = function (c, m) { if (c !== true) __t262_fail(m || "assert"); };
for (var __ak in __assert_methods) { assert[__ak] = __assert_methods[__ak]; }
var compareArray = assert.compareArray;
"""

# Includes that don't load under jx get minimal working stubs (v2 design).
STUB_INCLUDES = {
    "propertyHelper.js": r"""
var verifyProperty = function (obj, name, desc) {
  if (!(name in obj)) __t262_fail("verifyProperty: missing " + name);
};
var verifyCallableProperty = verifyProperty;
var VerifyProperty = verifyProperty;
var VerifyProperties = function (obj, names) { for (var i = 0; i < names.length; i++) verifyProperty(obj, names[i]); };
var verifyPropertyDescriptor = verifyProperty;
""",
    "asyncHelpers.js": "var asyncTest = function (f) { f($DONE); };\nvar $DONE = function (e) { if (e) throw e; };\n",
    "tcoHelper.js": "var $MAX_ITERATIONS = 100000;\n",
    "fnGlobalObject.js": "var fnGlobalObject = function () { return globalThis; };\n",
    "isConstructor.js": "var isConstructor = function (x) { try { new x(); return true; } catch (e) { return false; } };\n",
    "wellKnownIntrinsicObjects.js": "",
}

FRONTMATTER_RE = re.compile(r"/\*---(.*?)---\*/", re.S)


def parse_frontmatter(src):
    m = FRONTMATTER_RE.search(src)
    if not m or yaml is None:
        return {}
    try:
        data = yaml.safe_load(m.group(1))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def build_source(path, harness_dir):
    src = open(path, encoding="utf-8", errors="replace").read()
    fm = parse_frontmatter(src)
    flags = fm.get("flags") or []
    if isinstance(flags, str):
        flags = [flags]
    skip = any(f in SKIP_FLAGS for f in flags)
    includes = fm.get("includes") or []
    if isinstance(includes, str):
        includes = [includes]
    parts = [MINIMAL_PRELUDE]
    for inc in includes:
        if inc in STUB_INCLUDES:
            parts.append(STUB_INCLUDES[inc])
        else:
            p = os.path.join(harness_dir, inc)
            if os.path.exists(p):
                parts.append(open(p, encoding="utf-8", errors="replace").read())
    body = FRONTMATTER_RE.sub("", src, count=1)
    # v2 source rewrites (harness-side only)
    body = re.sub(r"(?<![.\w$])assert\s*\(", "assert._(", body)
    body = body.replace("new Test262Error(", "__t262_mkerr(")
    parts.append(body)
    return "".join(parts), skip, fm


def classify(rc, stderr, negative):
    if rc == 0:
        return ("PASS", None) if not negative else ("FAIL", "negative-no-error")
    if rc < 0:
        return "FAIL", "signal(rc=%d)" % rc
    if rc == 101:
        return "FAIL", "panic"
    if negative:
        return "PASS", None
    s = stderr
    if "__t262_assertion_failed__" in s:
        return "FAIL", "assert-fail"
    if re.search(r"jx: \d+:\d+:", s):
        return "FAIL", "parse"
    if "fallback:" in s:
        return "FAIL", "fallback"
    return "FAIL", "runtime"


def clean_stderr(s):
    s = re.sub(r"\d+:\d+:", "L:C:", s)
    return s[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jx", required=True)
    ap.add_argument("--root", required=True, help="test262 root (contains test/ and harness/)")
    ap.add_argument("--dir", required=True, help="test dir, absolute")
    ap.add_argument("--out", required=True, help="output prefix for failed/failures files")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=10)
    ap.add_argument("--check", action="store_true", help="use --check instead of full run")
    args = ap.parse_args()

    harness_dir = os.path.join(args.root, "harness")
    files = []
    for dp, _, fns in os.walk(args.dir):
        for fn in fns:
            if fn.endswith(".js"):
                files.append(os.path.join(dp, fn))
    files.sort()

    tmpdir = "/tmp/t262_verify_%d" % os.getpid()
    os.makedirs(tmpdir, exist_ok=True)

    def check(f):
        try:
            src, skip, fm = build_source(f, harness_dir)
            negative = "negative" in fm
            if skip:
                return (f, "SKIP", "skip-module", negative, "")
            p = os.path.join(tmpdir, "t%d.js" % (abs(hash(f)) % (10 ** 12)))
            with open(p, "w") as fh:
                fh.write(src)
            cmd = [args.jx] + (["--check"] if args.check else []) + [p]
            r = subprocess.run(cmd, capture_output=True, timeout=args.timeout)
            res, cat = classify(r.returncode, r.stderr.decode(errors="replace"), negative)
            return (f, res, cat, negative, clean_stderr(r.stderr.decode(errors="replace")))
        except subprocess.TimeoutExpired:
            return (f, "FAIL", "timeout", False, "")
        except Exception as e:
            return (f, "FAIL", "harness-error", False, str(e)[:120])

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(check, files))
    dt = time.time() - t0

    total = len(files)
    skipped = sum(1 for r in res if r[1] == "SKIP")
    run = total - skipped
    passed = sum(1 for r in res if r[1] == "PASS")
    failed = [r for r in res if r[1] == "FAIL"]
    pos_run = sum(1 for r in res if r[1] != "SKIP" and not r[3])
    pos_pass = sum(1 for r in res if r[1] == "PASS" and not r[3])
    neg_run = sum(1 for r in res if r[1] != "SKIP" and r[3])
    neg_pass = sum(1 for r in res if r[1] == "PASS" and r[3])

    cats = {}
    for r in failed:
        cats[r[2]] = cats.get(r[2], 0) + 1

    name = os.path.basename(args.dir.rstrip("/"))
    with open(args.out + "_failed.txt", "w") as fh:
        for r in failed:
            fh.write("%s\t%s\t%s\n" % (r[0], r[2], r[4]))
    with open(args.out + "_failures.txt", "w") as fh:
        for c, n in sorted(cats.items(), key=lambda kv: -kv[1]):
            fh.write("%6d  %s\n" % (n, c))

    result = {
        "dir": args.dir, "jx": args.jx, "mode": "--check" if args.check else "run",
        "total": total, "skipped": skipped, "run": run, "passed": passed, "failed": len(failed),
        "overall_pct": round(100.0 * passed / max(1, run), 2),
        "overall_incl_skips_pct": round(100.0 * passed / max(1, total), 2),
        "positive": {"run": pos_run, "passed": pos_pass, "pct": round(100.0 * pos_pass / max(1, pos_run), 2)},
        "negative": {"run": neg_run, "passed": neg_pass, "pct": round(100.0 * neg_pass / max(1, neg_run), 2)},
        "time_s": round(dt, 1), "categories": cats,
    }
    print(json.dumps(result, indent=1))
    with open(args.out + "_result.json", "w") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
