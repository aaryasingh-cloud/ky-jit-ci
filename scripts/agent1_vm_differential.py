#!/usr/bin/env python3
"""Deterministic JX strict-VM vs Node differential smoke/fuzz gate.

Generated cases are reproducible from (seed, count), written outside the
repository, and each executed in a fresh VM process. A mismatch in an already
failing baseline is reported, not attributed to the candidate. A previously
Node-matching case that fails or changes output is a candidate regression.

Usage:
  python3 scripts/agent1_vm_differential.py \
    --baseline /path/to/frozen/jx --candidate /path/to/new/jx \
    --out /mnt/kyvelix-builds/agent1-differential.json --cases 400
"""
import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path


TEMPLATES = [
    # Arithmetic, signed zero, arithmetic and comparisons.
    """
var a = $A, b = $B, c = $C;
var result = [a + b, a - b, a * c, a / (b || 1), a % (c || 1),
              a > b, a === b, 1 / -0, Number.isNaN(NaN)];
print(JSON.stringify(result));
""",
    # Stable own-property reads, overwrites, deletes and inherited property.
    """
var base = { p: $A }, o = Object.create(base);
o.q = $B; o.r = $C;
var start = [o.p, o.q, o.r];
o.q += 3; delete o.r; o.p = $B;
print(JSON.stringify([start, o.p, o.q, 'r' in o, Object.keys(o).sort()]));
""",
    # Plain method calls, reassignment and prototype method resolution.
    """
var o = { x: $A, f: function(k) { return this.x + k; } };
var total = 0;
for (var i = 0; i < 120; i++) total += o.f($B);
o.f = function(k) { return this.x * k; };
var proto = { m: function(k) { return this.x - k; } };
var child = Object.create(proto); child.x = $C;
print(JSON.stringify([total, o.f(3), child.m(7)]));
""",
    # Getter/setter and observable redefinition.
    """
var n = 0;
var o = { x: $A };
Object.defineProperty(o, 'm', {
  configurable: true,
  get: function() { n++; return function(k) { return this.x + k; }; }
});
var v = o.m($B);
Object.defineProperty(o, 'm', { configurable:true, value:function(k) { return k * this.x; } });
print(JSON.stringify([v, n, o.m($C)]));
""",
    # Proxy property and receiver semantics.
    """
var events = 0;
var target = { x: $A, f: function(k) { return this.x + k; } };
var proxy = new Proxy(target, {
  get: function(obj, key, receiver) {
    events++;
    return Reflect.get(obj, key, receiver);
  }
});
print(JSON.stringify([proxy.f($B), events, proxy.x, events]));
""",
    # Closure capture, nested invocation and changing surrounding binding.
    """
function outer(start) {
  var v = start;
  return { add: function(n) { v += n; return v; },
           read: function() { return v; } };
}
var a = outer($A);
print(JSON.stringify([a.add($B), a.add($C), a.read()]));
""",
    # Array elements, holes, push, splice, slice and iteration.
    """
var ar = [$A, , $B, $C];
ar.push($A);
var old = ar.splice(1, 1, $C);
var total = 0;
for (var i = 0; i < ar.length; i++) {
  if (i in ar) total += ar[i];
}
print(JSON.stringify([ar.length, old.length, total, ar.slice(0, 3)]));
""",
    # UTF-16, astral code points, isolated surrogates and substrings.
    """
var s = 'hello-' + String.fromCharCode(0xd800) + '-' + String.fromCodePoint(0x1f600);
var t = s.slice($A % 5);
print(JSON.stringify([s.length, t.length, s.charCodeAt(6), s.indexOf('-'), t === s]));
""",
    # Recursive function frames and returns.
    """
function f(n) {
  if (n <= 1) return n;
  return f(n - 1) + f(n - 2);
}
var x = f(9 + $A % 5);
print(JSON.stringify([x, x > 10]));
""",
    # Strict and sloppy receiver handling.
    """
function sloppy() { return this === globalThis; }
function strict() { 'use strict'; return this; }
var obj = { x: $A, g: function() { return this.x; } };
print(JSON.stringify([sloppy(), strict.call(null) === null,
                      strict.call(obj) === obj, obj.g()]));
""",
    # Typed-array reads, writes, fill and slices.
    """
var arr = new Int32Array(10);
arr.fill($A);
arr[$B % 10] = $C;
var sum = 0;
for (var i = 0; i < arr.length; i++) sum += arr[i];
print(JSON.stringify([sum, arr[0], arr[9], arr.slice(2, 5).length]));
""",
    # Exception completion and finally order.
    """
var calls = 0;
function run(a) {
  try {
    if (a % 2) throw new Error('expected');
    return a + $B;
  } catch (e) {
    return $A + 2;
  } finally {
    calls++;
  }
}
print(JSON.stringify([run($A), run($C), calls]));
""",
    # Negative completion: callable and property access errors.
    """
var obj = null;
obj.m($A);
""",
    # RangeError from the Array constructor's length validation.
    """
var ar = new Array(-1);
print(ar.length);
""",
    # ReferenceError for an unresolved binding.
    """
function f() { return absolutelyUndeclaredForVmFuzz + $A; }
print(f());
""",
    # Syntax error: invalid declaration initializer.
    """
let invalidDeclaration = ;
""",
    # Strict-mode assignment to a non-writable property.
    """
'use strict';
var frozen = Object.freeze({ x: $A });
frozen.x = $B;
""",
]


ERROR_CLASS_RE = re.compile(r"\b(TypeError|ReferenceError|SyntaxError|RangeError|URIError|EvalError|Error)\b")


def error_class(result):
    if result["rc"] in (0, -999, -998):
        return None
    match = ERROR_CLASS_RE.search(result["stderr"])
    if match:
        return match.group(1)
    # Top-level parser rejection happens before a guest SyntaxError object
    # exists. JX's CLI prints the precise source position and parser message
    # (`jx: 2:26: unexpected token ...`) rather than a runtime class.
    # Restrict this equivalence to the unambiguous location-prefixed form;
    # unrelated nonzero exits must not count as successful negative tests.
    if re.search(r"^jx:\s+\d+:\d+:\s+", result["stderr"], re.MULTILINE):
        return "SyntaxError"
    return None


def run(cmd, timeout):
    try:
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
        rc = p.returncode
        # A successful JX execution must explicitly attest that it ran in
        # the requested strict VM tier. A silent alternate-tier success is
        # not a conformance witness, even if its stdout happens to match.
        if rc == 0 and "--tier=vm-only" in cmd and "JX-TIER: vm" not in p.stderr:
            rc = -998
        return {"rc": rc, "stdout": p.stdout, "stderr": p.stderr[-1200:]}
    except subprocess.TimeoutExpired:
        return {"rc": -999, "stdout": "", "stderr": "timeout"}


def matches(a, b):
    # Successful results require exact stdout. For abrupt completions,
    # compare the ECMAScript error class instead of implementation-specific
    # stack traces or wording. Timeouts never match.
    if a["rc"] == 0 or b["rc"] == 0:
        return a["rc"] == 0 and b["rc"] == 0 and a["stdout"] == b["stdout"]
    return (error_class(a) is not None
            and error_class(a) == error_class(b)
            and a["stdout"] == b["stdout"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--seed", type=int, default=262)
    ap.add_argument("--timeout", type=float, default=6)
    ap.add_argument("--node", default="node")
    args = ap.parse_args()
    if not 1 <= args.cases <= 5000:
        ap.error("--cases must be in [1,5000]")
    baseline = Path(args.baseline).resolve()
    candidate = Path(args.candidate).resolve() if args.candidate else None
    if not baseline.is_file() or (candidate and not candidate.is_file()):
        ap.error("missing executable")
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    corpus = out.with_suffix("").with_name(out.stem + "-cases")
    corpus.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    for i in range(args.cases):
        a, b, c = (rng.randrange(-37, 64) for _ in range(3))
        text = TEMPLATES[i % len(TEMPLATES)]
        text = text.replace("$A", str(a)).replace("$B", str(b)).replace("$C", str(c))
        path = corpus / ("%04d.js" % i)
        path.write_text(text, encoding="utf-8")
        node = run([args.node, "-e", "globalThis.print=console.log;require(process.argv[1])", str(path)], args.timeout)
        before = run([str(baseline), "--tier=vm-only", str(path)], args.timeout)
        after = run([str(candidate), "--tier=vm-only", str(path)], args.timeout) if candidate else None
        valid_oracle = node["rc"] == 0 or error_class(node) is not None
        old_pass = valid_oracle and matches(before, node)
        new_pass = valid_oracle and after is not None and matches(after, node)
        rows.append({
            "id": i, "template": i % len(TEMPLATES), "path": str(path),
            "oracle_ok": valid_oracle, "baseline_match": old_pass,
            "candidate_match": new_pass if candidate else None,
            "regression": bool(candidate and old_pass and not new_pass),
            "recovered": bool(candidate and not old_pass and new_pass),
            "oracle_stdout": node["stdout"].strip()[:250],
            "oracle_error_class": error_class(node),
            "baseline_error_class": error_class(before),
            "candidate_error_class": error_class(after) if after else None,
            "baseline_status": before["rc"], "candidate_status": after["rc"] if after else None,
            "baseline_stdout": before["stdout"].strip()[:250],
            "candidate_stdout": after["stdout"].strip()[:250] if after else None,
            "candidate_error": after["stderr"][-400:] if after and after["rc"] else "",
        })
        if (i + 1) % 50 == 0:
            print("differential progress", i + 1, "/", args.cases, flush=True)
    summary = {
        "generated": len(rows),
        "node_oracle_ok": sum(r["oracle_ok"] for r in rows),
        "baseline_matched_node": sum(r["baseline_match"] for r in rows),
        "candidate_matched_node": sum(r["candidate_match"] is True for r in rows),
        "candidate_regressions": sum(r["regression"] for r in rows),
        "candidate_recoveries": sum(r["recovered"] for r in rows)
    }
    report = {
        "seed": args.seed, "template_count": len(TEMPLATES),
        "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest() if candidate else None,
        "mode": "strict-vm-only", "summary": summary, "cases": rows
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, sort_keys=True))
    print("report:", out)
    return 1 if summary["candidate_regressions"] else 0


if __name__ == "__main__":
    sys.exit(main())
