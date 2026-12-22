#!/usr/bin/env python3
"""Standalone semantic gates. A zero exit with missing assertions is failure."""
import os, pathlib, subprocess, sys
root = pathlib.Path(__file__).resolve().parent
binary = pathlib.Path(sys.argv[1]).resolve()
env = dict(os.environ, JX_STRICT_UNHANDLED_REJECTIONS="1", JX_STRICT_ASYNC="1")
cases = [
    ("torture_semantic_gate.js", 0, "TORTURE_COMPLETE checks=16"),
    ("torture_surrogate_gate.js", 0, "SURROGATE_COMPLETE"),
    ("torture_unhandled_rejection.js", 1, "unhandled rejection gate"),
    ("torture_handled_rejection.js", 0, "HANDLED_COMPLETE"),
]
bad = 0
for filename, expected_exit, marker in cases:
    try:
        result = subprocess.run([str(binary), str(root / filename)],
                                env=env, capture_output=True, text=True, timeout=30)
        if expected_exit == 0:
            ok = result.returncode == 0 and marker in result.stdout.splitlines()
        else:
            ok = result.returncode > 0 and marker in result.stderr
        print(("PASS" if ok else "FAIL"), filename, "exit", result.returncode)
        if not ok:
            print(result.stdout, result.stderr, sep="\n")
    except subprocess.TimeoutExpired:
        ok = False
        print("FAIL", filename, "timeout")
    bad += not ok
sys.exit(bool(bad))
